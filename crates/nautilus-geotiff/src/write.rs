//! Cloud-Optimized GeoTIFF (COG) sink: writes a 2-D single- or multi-band tiled, Deflate-compressed
//! GeoTIFF with front-loaded IFD, full GeoTIFF CRS & affine transform tags, and blob-store-first
//! streaming upload (`s3://` or local disk).

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::RecordBatch;
use bytes::Bytes;
use libdeflater::{CompressionLvl, Compressor, Decompressor};
use nautilus_core::{
    BlobWriter, BlockGrid, Column, Encoded, Encoder, Error, Result, ResultData, ResultPart, Sink, SpatialRef,
    ValueType, Values,
};

/// Deflate compression level for COG tiles (fast and compact).
const DEFLATE_LEVEL: i32 = 4;

/// Default COG tile edge length in pixels (multiple of 16, standard COG size).
const DEFAULT_TILE: u64 = 256;

/// Classic TIFF 32-bit offset ceiling before switching to BigTIFF (version 43).
const CLASSIC_TIFF_LIMIT: u64 = 3_500_000_000;

/// Writes a 2-D multi-band Cloud-Optimized GeoTIFF (planar Deflate tiles, IFD at the front,
/// optional EPSG + affine geotransform GeoKeys, and NaN nodata for floats).
pub struct GeoTiffWriter {
    target: String,
    writer: Arc<dyn BlobWriter>,
    grid: Arc<BlockGrid>,
    /// Output image `[height, width]`.
    shape: [u64; 2],
    /// Output COG tile `[tile_height, tile_width]` (each a positive multiple of 16).
    tile: [u64; 2],
    /// Number of tiles `[tiles_y, tiles_x]`.
    tiles: [usize; 2],
    /// Band names and common pixel type.
    bands: Vec<String>,
    value_type: ValueType,
    spatial: Option<SpatialRef>,
    /// In-progress uncompressed tiles waiting for all overlapping input blocks:
    /// `(band, ty, tx) -> (padded_tile_bytes, filled_pixels)`.
    pending: HashMap<(usize, usize, usize), (Vec<u8>, usize)>,
    /// Completed Deflate-compressed tile payloads indexed by `band * (tiles_y * tiles_x) + ty * tiles_x + tx`.
    compressed: Vec<Option<Vec<u8>>>,
    compressor: Compressor,
    decompressor: Decompressor,
    bytes_written: u64,
    is_open: bool,
}

impl std::fmt::Debug for GeoTiffWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GeoTiffWriter({}: {}x{}, {} bands)", self.target, self.shape[0], self.shape[1], self.bands.len())
    }
}

fn result_dimensions(grid: &BlockGrid) -> Vec<usize> {
    (0..grid.axes.len()).filter(|&at| Some(at) != grid.item_axis).collect()
}

/// Picks a valid TIFF tile edge (multiple of 16, at least 16, at most `DEFAULT_TILE`).
fn choose_tile(extent: u64) -> u64 {
    if extent >= DEFAULT_TILE { DEFAULT_TILE } else { extent.div_ceil(16).max(1) * 16 }
}

impl GeoTiffWriter {
    /// Creates a new Cloud-Optimized GeoTIFF writer for a 2-D output grid.
    pub fn new(
        target: impl Into<String>,
        writer: Arc<dyn BlobWriter>,
        grid: &Arc<BlockGrid>,
        bands: &[(String, ValueType)],
        spatial: Option<SpatialRef>,
    ) -> Result<GeoTiffWriter> {
        let target = target.into();
        if bands.is_empty() {
            return Err(Error::invalid(format!("{target}: write_geotiff needs at least one band")));
        }
        let dims = result_dimensions(grid);
        if dims.len() != 2 {
            return Err(Error::invalid(format!(
                "{target}: write_geotiff requires a 2-D (y, x) array, got {} dimensions; use write_zarr",
                dims.len()
            )));
        }
        let value_type = bands[0].1;
        if value_type == ValueType::Bool {
            return Err(Error::unsupported(format!(
                "{target}: write_geotiff does not support 1-bit bool bands; cast to uint8 first"
            )));
        }
        if let Some((other_name, other_vt)) = bands.iter().find(|(_, vt)| *vt != value_type) {
            return Err(Error::unsupported(format!(
                "{target}: write_geotiff requires all bands to have one data type; {} is {} beside {} ({})",
                other_name,
                other_vt.name(),
                bands[0].0,
                value_type.name()
            )));
        }
        let height = *grid.axes[dims[0]].starts.last().unwrap_or(&0);
        let width = *grid.axes[dims[1]].starts.last().unwrap_or(&0);
        if height == 0 || width == 0 {
            return Err(Error::invalid(format!("{target}: cannot write an empty {height}x{width} GeoTIFF")));
        }
        let tile = [choose_tile(height), choose_tile(width)];
        let tiles = [height.div_ceil(tile[0]) as usize, width.div_ceil(tile[1]) as usize];
        let total_tiles = bands.len() * tiles[0] * tiles[1];
        let lvl = CompressionLvl::new(DEFLATE_LEVEL).map_err(|e| Error::internal(format!("deflate level: {e:?}")))?;
        Ok(GeoTiffWriter {
            target,
            writer,
            grid: grid.clone(),
            shape: [height, width],
            tile,
            tiles,
            bands: bands.iter().map(|(n, _)| n.clone()).collect(),
            value_type,
            spatial,
            pending: HashMap::new(),
            compressed: vec![None; total_tiles],
            compressor: Compressor::new(lvl),
            decompressor: Decompressor::new(),
            bytes_written: 0,
            is_open: false,
        })
    }

    fn tile_bytes(&self) -> usize {
        (self.tile[0] * self.tile[1]) as usize * self.value_type.size()
    }

    fn tile_index(&self, band: usize, ty: usize, tx: usize) -> usize {
        band * (self.tiles[0] * self.tiles[1]) + ty * self.tiles[1] + tx
    }

    fn compress_tile(&mut self, raw: &[u8]) -> Result<Vec<u8>> {
        let max_len = self.compressor.zlib_compress_bound(raw.len());
        let mut out = vec![0u8; max_len];
        let n = self
            .compressor
            .zlib_compress(raw, &mut out)
            .map_err(|e| Error::internal(format!("deflate tile compression failed: {e:?}")))?;
        out.truncate(n);
        Ok(out)
    }

    fn scatter_block(&mut self, band: usize, block: u32, raw_cells: &[u8]) -> Result<()> {
        let dims = result_dimensions(&self.grid);
        let origin = self.grid.origin(0, block);
        let shape = self.grid.shape(0, block);
        let (y0, x0) = (origin[dims[0]], origin[dims[1]]);
        let (bh, bw) = (shape[dims[0]] as u64, shape[dims[1]] as u64);
        let elem = self.value_type.size();
        let expected = (bh * bw) as usize * elem;
        if raw_cells.len() != expected {
            return Err(Error::internal(format!("GeoTIFF block has {} bytes, expected {expected}", raw_cells.len())));
        }

        let ty_start = (y0 / self.tile[0]) as usize;
        let ty_end = ((y0 + bh - 1) / self.tile[0]) as usize;
        let tx_start = (x0 / self.tile[1]) as usize;
        let tx_end = ((x0 + bw - 1) / self.tile[1]) as usize;
        let tile_bytes = self.tile_bytes();

        for ty in ty_start..=ty_end {
            let tile_y0 = ty as u64 * self.tile[0];
            let tile_y1 = (tile_y0 + self.tile[0]).min(self.shape[0]);
            let oy0 = y0.max(tile_y0);
            let oy1 = (y0 + bh).min(tile_y1);
            for tx in tx_start..=tx_end {
                let tile_x0 = tx as u64 * self.tile[1];
                let tile_x1 = (tile_x0 + self.tile[1]).min(self.shape[1]);
                let ox0 = x0.max(tile_x0);
                let ox1 = (x0 + bw).min(tile_x1);

                let actual_pixels = ((tile_y1 - tile_y0) * (tile_x1 - tile_x0)) as usize;
                let key = (band, ty, tx);
                let (buf, filled) =
                    self.pending.entry(key).or_insert_with(|| (fill_tile_buffer(self.value_type, tile_bytes), 0));

                let copy_cols = (ox1 - ox0) as usize;
                let copy_bytes = copy_cols * elem;
                for gy in oy0..oy1 {
                    let src_row = (gy - y0) as usize;
                    let src_col = (ox0 - x0) as usize;
                    let dst_row = (gy - tile_y0) as usize;
                    let dst_col = (ox0 - tile_x0) as usize;
                    let src_off = (src_row * bw as usize + src_col) * elem;
                    let dst_off = (dst_row * self.tile[1] as usize + dst_col) * elem;
                    buf[dst_off..dst_off + copy_bytes].copy_from_slice(&raw_cells[src_off..src_off + copy_bytes]);
                }
                *filled += (oy1 - oy0) as usize * copy_cols;
                if *filled >= actual_pixels {
                    let (done, _) = self.pending.remove(&key).unwrap();
                    let comp = self.compress_tile(&done)?;
                    let idx = self.tile_index(band, ty, tx);
                    self.compressed[idx] = Some(comp);
                }
            }
        }
        Ok(())
    }
}

fn fill_tile_buffer(vt: ValueType, tile_bytes: usize) -> Vec<u8> {
    match vt {
        ValueType::Float32 => {
            let pat = f32::NAN.to_le_bytes();
            let mut v = vec![0u8; tile_bytes];
            for cell in v.as_chunks_mut::<4>().0 {
                cell.copy_from_slice(&pat);
            }
            v
        }
        ValueType::Float64 => {
            let pat = f64::NAN.to_le_bytes();
            let mut v = vec![0u8; tile_bytes];
            for cell in v.as_chunks_mut::<8>().0 {
                cell.copy_from_slice(&pat);
            }
            v
        }
        _ => vec![0u8; tile_bytes],
    }
}

impl Sink for GeoTiffWriter {
    fn open(&mut self) -> Result<()> {
        self.writer.check_writable(&self.target)?;
        if self.writer.exists(&self.target)? {
            return Err(Error::invalid(format!("{} exists already", self.target)));
        }
        self.is_open = true;
        Ok(())
    }

    fn encoder(&self) -> Result<Box<dyn Encoder>> {
        let lvl = CompressionLvl::new(DEFLATE_LEVEL).map_err(|e| Error::internal(format!("deflate level: {e:?}")))?;
        Ok(Box::new(BlockPassEncoder {
            grid: self.grid.clone(),
            bands: self.bands.clone(),
            value_type: self.value_type,
            compressor: Compressor::new(lvl),
        }))
    }

    fn encoder_elsewhere(&self) -> Result<Box<dyn Encoder>> {
        self.encoder()
    }

    fn encoder_bytes(&self) -> u64 {
        (self.tile_bytes() * self.bands.len()) as u64
    }

    fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    fn add(&mut self, part: Encoded) -> Result<()> {
        let Encoded::Files { name, files, .. } = part else {
            return Err(Error::unsupported("writing a non-array result as GeoTIFF; write it as Parquet"));
        };
        let block: u32 = name.parse().map_err(|_| Error::internal(format!("bad GeoTIFF block id {name:?}")))?;
        let dims = result_dimensions(&self.grid);
        let shape = self.grid.shape(0, block);
        let raw_len = (shape[dims[0]] as usize) * (shape[dims[1]] as usize) * self.value_type.size();
        for (band_str, comp_bytes) in files {
            let band: usize = band_str.parse().map_err(|_| Error::internal(format!("bad GeoTIFF band {band_str}")))?;
            let mut raw = vec![0u8; raw_len];
            let n = self
                .decompressor
                .zlib_decompress(&comp_bytes, &mut raw)
                .map_err(|e| Error::data(format!("GeoTIFF block decompress failed: {e:?}")))?;
            if n != raw_len {
                return Err(Error::internal(format!("GeoTIFF block had {n} bytes, expected {raw_len}")));
            }
            self.scatter_block(band, block, &raw)?;
        }
        Ok(())
    }

    fn commit(&mut self) -> Result<Option<RecordBatch>> {
        // Flush any partial edge tiles.
        let leftover: Vec<_> = self.pending.drain().collect();
        for ((band, ty, tx), (buf, _)) in leftover {
            let comp = self.compress_tile(&buf)?;
            let idx = self.tile_index(band, ty, tx);
            self.compressed[idx] = Some(comp);
        }
        // Any untouched tile gets a compressed fill tile (so TileOffsets/TileByteCounts are complete).
        let mut empty_tile: Option<Vec<u8>> = None;
        let tile_bytes = self.tile_bytes();
        let vt = self.value_type;
        let mut tiles: Vec<Vec<u8>> = Vec::with_capacity(self.compressed.len());
        let slots = std::mem::take(&mut self.compressed);
        for slot in slots {
            if let Some(data) = slot {
                tiles.push(data);
            } else {
                let fallback = match &empty_tile {
                    Some(b) => b.clone(),
                    None => {
                        let raw = fill_tile_buffer(vt, tile_bytes);
                        let c = self.compress_tile(&raw)?;
                        empty_tile = Some(c.clone());
                        c
                    }
                };
                tiles.push(fallback);
            }
        }

        let cog_header =
            build_cog_header(self.shape, self.tile, self.bands.len() as u16, self.value_type, self.spatial, &tiles)?;
        let mut upload = self.writer.start_upload(&self.target)?;
        upload.write_all(&cog_header)?;
        let mut total = cog_header.len() as u64;
        for tile in &tiles {
            upload.write_all(tile)?;
            total += tile.len() as u64;
        }
        upload.finish()?;
        self.bytes_written += total;
        self.is_open = false;
        Ok(None)
    }
}

/// Passes each 2-D block (Deflate-compressed per band) to process 0's `GeoTiffWriter::add`.
struct BlockPassEncoder {
    grid: Arc<BlockGrid>,
    bands: Vec<String>,
    value_type: ValueType,
    compressor: Compressor,
}

impl Encoder for BlockPassEncoder {
    fn encode(&mut self, part: ResultPart) -> Result<Encoded> {
        let ResultData::Block { block, columns, .. } = part.data else {
            return Err(Error::unsupported("writing a table as GeoTIFF; write it as Parquet"));
        };
        let dims = result_dimensions(&self.grid);
        let shape = self.grid.shape(0, block);
        let cells = (shape[dims[0]] as usize) * (shape[dims[1]] as usize);
        let mut files = Vec::with_capacity(self.bands.len());
        for (idx, (band_name, mut col)) in self.bands.iter().zip(columns).enumerate() {
            if col.values.value_type() != self.value_type || col.values.len() != cells {
                return Err(Error::internal(format!(
                    "{band_name}: {} cells of {} for GeoTIFF block {block} ({cells} cells)",
                    col.values.len(),
                    col.values.value_type().name()
                )));
            }
            apply_missing_mask(band_name, &mut col)?;
            let raw = col.values.as_bytes();
            let mut out = vec![0u8; self.compressor.zlib_compress_bound(raw.len())];
            let n = self
                .compressor
                .zlib_compress(raw, &mut out)
                .map_err(|e| Error::internal(format!("deflate block failed: {e:?}")))?;
            out.truncate(n);
            files.push((idx.to_string(), Bytes::from(out)));
        }
        Ok(Encoded::Files { name: block.to_string(), files, cells: cells as u64 })
    }

    fn store(&mut self, part: Encoded) -> Result<Encoded> {
        Ok(part)
    }
}

fn apply_missing_mask(band: &str, column: &mut Column<'static>) -> Result<()> {
    if let Some(valid) = &column.valid {
        match &mut column.values {
            Values::Float32(cells) => {
                cells.to_mut().iter_mut().zip(valid.iter()).for_each(|(c, &v)| {
                    if v == 0 {
                        *c = f32::NAN;
                    }
                });
            }
            Values::Float64(cells) => {
                cells.to_mut().iter_mut().zip(valid.iter()).for_each(|(c, &v)| {
                    if v == 0 {
                        *c = f64::NAN;
                    }
                });
            }
            other if valid.contains(&0) => {
                return Err(Error::unsupported(format!(
                    "{band}: a missing cell of type {} in GeoTIFF; cast to float32 or float64",
                    other.value_type().name()
                )));
            }
            _ => {}
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Cloud-Optimized GeoTIFF Header + IFD Encoder (Classic TIFF LE & BigTIFF LE)
// ---------------------------------------------------------------------------

enum TiffVal {
    Short(Vec<u16>),
    Long(Vec<u32>),
    Long8(Vec<u64>),
    Double(Vec<f64>),
    Ascii(Vec<u8>),
}

impl TiffVal {
    fn type_id(&self) -> u16 {
        match self {
            TiffVal::Ascii(_) => 2,
            TiffVal::Short(_) => 3,
            TiffVal::Long(_) => 4,
            TiffVal::Double(_) => 12,
            TiffVal::Long8(_) => 16,
        }
    }

    fn count(&self) -> u64 {
        match self {
            TiffVal::Ascii(v) => v.len() as u64,
            TiffVal::Short(v) => v.len() as u64,
            TiffVal::Long(v) => v.len() as u64,
            TiffVal::Double(v) => v.len() as u64,
            TiffVal::Long8(v) => v.len() as u64,
        }
    }

    fn to_le_bytes(&self) -> Vec<u8> {
        match self {
            TiffVal::Ascii(v) => v.clone(),
            TiffVal::Short(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            TiffVal::Long(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            TiffVal::Double(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            TiffVal::Long8(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }
}

/// Builds the complete front-loaded COG header (TIFF/BigTIFF header + IFD 0 + out-of-line tag values),
/// with `TileOffsets` pointing immediately after the header in exact tile order.
fn build_cog_header(
    shape: [u64; 2],
    tile: [u64; 2],
    samples: u16,
    value_type: ValueType,
    spatial: Option<SpatialRef>,
    tiles: &[Vec<u8>],
) -> Result<Vec<u8>> {
    let total_tile_bytes: u64 = tiles.iter().map(|t| t.len() as u64).sum();
    let is_big = total_tile_bytes + (tiles.len() as u64 * 16) + 4096 >= CLASSIC_TIFF_LIMIT;

    let bits = (value_type.size() * 8) as u16;
    let sample_fmt: u16 = match value_type {
        ValueType::UInt8 | ValueType::UInt16 | ValueType::UInt32 | ValueType::UInt64 | ValueType::Bool => 1,
        ValueType::Int8 | ValueType::Int16 | ValueType::Int32 | ValueType::Int64 => 2,
        ValueType::Float32 | ValueType::Float64 => 3,
    };

    // Build tags (will be sorted by ascending tag ID).
    let mut tags: Vec<(u16, TiffVal)> = vec![
        (256, TiffVal::Long(vec![shape[1] as u32])),
        (257, TiffVal::Long(vec![shape[0] as u32])),
        (258, TiffVal::Short(vec![bits; samples as usize])),
        (259, TiffVal::Short(vec![8])), // Deflate (zlib)
        (262, TiffVal::Short(vec![1])), // MinIsBlack
        (277, TiffVal::Short(vec![samples])),
        (284, TiffVal::Short(vec![2])), // PlanarConfiguration = Planar
        (322, TiffVal::Long(vec![tile[1] as u32])),
        (323, TiffVal::Long(vec![tile[0] as u32])),
        // Placeholder for 324 (TileOffsets), filled once header length is known:
        (324, if is_big { TiffVal::Long8(vec![0; tiles.len()]) } else { TiffVal::Long(vec![0; tiles.len()]) }),
        (
            325,
            if is_big {
                TiffVal::Long8(tiles.iter().map(|t| t.len() as u64).collect())
            } else {
                TiffVal::Long(tiles.iter().map(|t| t.len() as u32).collect())
            },
        ),
        (339, TiffVal::Short(vec![sample_fmt; samples as usize])),
    ];

    if let Some(sp) = spatial {
        let [a, b, c, d, e, f] = sp.transform;
        if b == 0.0 && d == 0.0 && a > 0.0 && e < 0.0 {
            tags.push((33550, TiffVal::Double(vec![a, -e, 0.0])));
            tags.push((33922, TiffVal::Double(vec![0.0, 0.0, 0.0, c, f, 0.0])));
        } else {
            tags.push((
                34264,
                TiffVal::Double(vec![a, b, 0.0, c, d, e, 0.0, f, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
            ));
        }
        let mut geokeys: Vec<u16> = vec![1, 1, 0, 0]; // version=1, rev=1.0, num_keys filled below
        let mut num_keys = 0u16;
        // GTRasterTypeGeoKey (1025) = RasterPixelIsArea (1)
        geokeys.extend_from_slice(&[1025, 0, 1, 1]);
        num_keys += 1;
        if let Some(epsg) = sp.epsg {
            if (4000..5000).contains(&epsg) {
                geokeys.extend_from_slice(&[1024, 0, 1, 2]); // Geographic
                geokeys.extend_from_slice(&[2048, 0, 1, epsg]); // GeographicTypeGeoKey
            } else {
                geokeys.extend_from_slice(&[1024, 0, 1, 1]); // Projected
                geokeys.extend_from_slice(&[3072, 0, 1, epsg]); // ProjectedCSTypeGeoKey
            }
            num_keys += 2;
        }
        geokeys[3] = num_keys;
        // GeoKeys must be sorted by key ID after the 4-short header.
        let key_entries = &mut geokeys[4..];
        let mut pairs: Vec<[u16; 4]> = key_entries.as_chunks::<4>().0.to_vec();
        pairs.sort_by_key(|k| k[0]);
        for (dst, src) in key_entries.as_chunks_mut::<4>().0.iter_mut().zip(pairs) {
            dst.copy_from_slice(&src);
        }
        tags.push((34735, TiffVal::Short(geokeys)));
    }

    if matches!(value_type, ValueType::Float32 | ValueType::Float64) {
        tags.push((42113, TiffVal::Ascii(b"nan\0".to_vec())));
    }

    tags.sort_by_key(|(id, _)| *id);

    // Two-pass layout: compute header size first, then fill exact TileOffsets pointing right after the header.
    let inline_limit = if is_big { 8usize } else { 4usize };
    let header_size = if is_big { 16usize } else { 8usize };
    let ifd_size = if is_big { 8 + tags.len() * 20 + 8 } else { 2 + tags.len() * 12 + 4 };
    let mut ool_size = 0usize;
    for (_, val) in &tags {
        let raw = val.to_le_bytes();
        if raw.len() > inline_limit {
            ool_size += raw.len() + (raw.len() % 2);
        }
    }
    let data_start = (header_size + ifd_size + ool_size) as u64;

    // Populate exact TileOffsets (tag 324).
    let mut cur = data_start;
    let mut offsets_u64 = Vec::with_capacity(tiles.len());
    for tile in tiles {
        offsets_u64.push(cur);
        cur += tile.len() as u64;
    }
    for (id, val) in &mut tags {
        if *id == 324 {
            *val = if is_big {
                TiffVal::Long8(offsets_u64.clone())
            } else {
                TiffVal::Long(offsets_u64.iter().map(|&o| o as u32).collect())
            };
        }
    }

    // Serialize header + IFD + out-of-line tag values.
    let mut out = Vec::with_capacity(data_start as usize);
    if is_big {
        out.extend_from_slice(b"II");
        out.extend_from_slice(&43u16.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&16u64.to_le_bytes());
        out.extend_from_slice(&(tags.len() as u64).to_le_bytes());
    } else {
        out.extend_from_slice(b"II");
        out.extend_from_slice(&42u16.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(tags.len() as u16).to_le_bytes());
    }

    let mut ool_buf: Vec<u8> = Vec::with_capacity(ool_size);
    let ool_base = (header_size + ifd_size) as u64;
    for (id, val) in &tags {
        let raw = val.to_le_bytes();
        out.extend_from_slice(&id.to_le_bytes());
        out.extend_from_slice(&val.type_id().to_le_bytes());
        if is_big {
            out.extend_from_slice(&val.count().to_le_bytes());
            if raw.len() <= 8 {
                let mut padded = [0u8; 8];
                padded[..raw.len()].copy_from_slice(&raw);
                out.extend_from_slice(&padded);
            } else {
                let off = ool_base + ool_buf.len() as u64;
                out.extend_from_slice(&off.to_le_bytes());
                ool_buf.extend_from_slice(&raw);
                if raw.len() % 2 != 0 {
                    ool_buf.push(0);
                }
            }
        } else {
            out.extend_from_slice(&(val.count() as u32).to_le_bytes());
            if raw.len() <= 4 {
                let mut padded = [0u8; 4];
                padded[..raw.len()].copy_from_slice(&raw);
                out.extend_from_slice(&padded);
            } else {
                let off = (ool_base + ool_buf.len() as u64) as u32;
                out.extend_from_slice(&off.to_le_bytes());
                ool_buf.extend_from_slice(&raw);
                if raw.len() % 2 != 0 {
                    ool_buf.push(0);
                }
            }
        }
    }
    // Next IFD offset = 0 (single image).
    if is_big {
        out.extend_from_slice(&0u64.to_le_bytes());
    } else {
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    out.extend_from_slice(&ool_buf);
    debug_assert_eq!(out.len() as u64, data_start);
    Ok(out)
}
