//! A reduction or ungrouped array output as a Zarr v3 group with one array per output column,
//! optional 1-D coordinate arrays, optional CF/GeoZarr spatial metadata, optional Zarr v3
//! `sharding_indexed` sharding, and automatic re-chunking for non-block-aligned windows.
//!
//! Blob-store-first design:
//!
//! - On shared blob stores (`s3://`) when blocks are aligned and unsharded (the common fast path),
//!   every process writes its compressed chunks directly to `<target>/<array>/c/<coords>` via
//!   [`BlobWriter::put_batch`] and sends only an [`Encoded::Written`] receipt back to process 0.
//! - When writing sharded Zarr v3 (`shard_shape`) or re-chunking a non-block-aligned window,
//!   encoders send encoded chunks to process 0's `GroupWriter::add`, which assembles uniform chunks
//!   and/or complete shards and writes each completed object immediately to the blob store or local
//!   staging folder.
//! - On [`Sink::commit`], process 0 writes any 1-D coordinate arrays, each array's `zarr.json`, and
//!   then the root `zarr.json` (with inline `consolidated_metadata`, group keys, and spatial
//!   attributes) last as the publication point.

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array,
    RecordBatch, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use bytes::Bytes;
use nautilus_core::{
    BlobWriter, BlockGrid, Encoded, Encoder, Error, LocalBlobWriter, Result, ResultData, ResultPart, Shape, Sink,
    SpatialRef, ValueType, Values,
};
use serde_json::{Map, Value, json};

use crate::codecs::{ChunkCodec, crc32c};
use crate::metadata::{ArrayInfo, ChunkKeyEncoding, ShardSpec};

/// Level 3 costs three times the thread time of level 1 on NDVI, for 2% fewer bytes.
const LEVEL: i32 = 1;

/// Marker object written at `open()` on shared blob stores so a subsequent run can distinguish
/// a killed Nautilus write from unrelated bucket objects.
const WRITING_MARKER: &str = ".nautilus-writing";

/// One 1-D coordinate array written alongside the data arrays of a Zarr v3 group.
#[derive(Clone, Debug)]
pub struct Coordinate {
    /// Dimension and array name (e.g. `"latitude"`, `"longitude"`, `"y"`, `"x"`).
    pub name: String,
    /// Values along this dimension (length must match the output dimension extent).
    pub values: ArrayRef,
    /// Optional CF/GeoZarr attributes attached to this coordinate array.
    pub attributes: Map<String, Value>,
}

/// Writes one Zarr v3 array per output column, with optional 1-D coordinate arrays, spatial reference
/// metadata, Zarr v3 `sharding_indexed` sharding, and automatic re-chunking for non-aligned windows.
pub struct GroupWriter {
    target: String,
    /// `target` without a trailing `/`.
    base: String,
    writer: Arc<dyn BlobWriter>,
    /// Whether the target lives in a shared blob store (`s3://`, etc.) reachable directly by every worker.
    is_shared: bool,
    /// Local staging directory (`<target>.partial`), populated on `open()` when `!is_shared`.
    staged: Option<PathBuf>,
    keys: Vec<(String, ArrayRef)>,
    /// Input block grid (may have a shorter first block on non-corner windows).
    grid: Arc<BlockGrid>,
    /// True when input block sizes are not uniform (triggers re-chunking in `add()`).
    rechunk: bool,
    /// Uniform output chunk shape (matching `arrays[i].1.chunk`).
    out_chunk: Vec<u64>,
    /// Output array shape (matching `arrays[i].1.shape`).
    out_shape: Vec<u64>,
    arrays: Vec<(String, ArrayInfo)>,
    coordinates: Vec<Coordinate>,
    spatial: Option<SpatialRef>,
    /// Buffered cells for incomplete output chunks during re-chunking:
    /// `(array_idx, out_chunk_coords) -> (raw_cells_padded_to_chunk, filled_cells)`.
    pending_rechunk: HashMap<(usize, Vec<u64>), (Vec<u8>, usize)>,
    /// Buffered compressed inner chunks for incomplete shards:
    /// `(array_idx, shard_coords) -> (inner_flat -> compressed_bytes)`.
    pending_shards: HashMap<(usize, Vec<u64>), HashMap<usize, Bytes>>,
    /// Reusable zstd compressor for `add()` / `commit()` when re-chunking or writing coordinates.
    zstd: zstd::bulk::Compressor<'static>,
    /// Bytes written inside `GroupWriter` (for `Sink::bytes_written`).
    written_bytes: u64,
    is_open: bool,
}

impl std::fmt::Debug for GroupWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names: Vec<_> = self.arrays.iter().map(|(name, _)| name.as_str()).collect();
        write!(f, "GroupWriter({}: {})", self.target, names.join(", "))
    }
}

/// The dimensions of the cells that a result has: not the one along which the items follow each other.
fn result_dimensions(grid: &BlockGrid) -> impl Iterator<Item = usize> + use<> {
    let items = grid.item_axis;
    (0..grid.axes.len()).filter(move |at| Some(*at) != items)
}

impl GroupWriter {
    /// `keys` are the keys of the groups with one value per group, `grid` and `dimensions` the blocks of the source and
    /// the names of its dimensions, and `arrays` the output columns in order.
    ///
    /// If `grid` has non-uniform block sizes along a dimension (for example, a GeoTIFF window that starts inside a
    /// tile), the writer automatically re-chunks blocks onto a uniform output chunk grid.
    pub fn new(
        target: impl Into<String>,
        writer: Arc<dyn BlobWriter>,
        keys: &[(String, ArrayRef)],
        groups: u32,
        grid: &Arc<BlockGrid>,
        dimensions: &[String],
        arrays: &[(String, ValueType)],
    ) -> Result<GroupWriter> {
        let target = target.into();
        let (mut shape, mut chunk, mut names) = (vec![], vec![], vec![]);
        let mut rechunk = false;
        if !keys.is_empty() {
            shape.push(groups as u64);
            chunk.push(1);
            names.push(keys.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>().join("_"));
        }
        for at in result_dimensions(grid) {
            let sizes: Vec<_> = grid.axes[at].starts.windows(2).map(|pair| pair[1] - pair[0]).collect();
            let total: u64 = sizes.iter().sum();
            let (first, last) = (sizes.first().copied().unwrap_or(1), sizes.last().copied().unwrap_or(1));
            let is_uniform = last <= first && sizes[..sizes.len().saturating_sub(1)].iter().all(|&s| s == first);
            let chosen = if is_uniform {
                first
            } else {
                rechunk = true;
                if sizes.len() >= 3 { sizes[1] } else { sizes.iter().copied().max().unwrap_or(1).next_power_of_two() }
            };
            shape.push(total);
            chunk.push(chosen.max(1));
            names.push(dimensions[at].clone());
        }
        let info = |value_type| ArrayInfo {
            shape: shape.clone(),
            chunk: chunk.clone(),
            value_type,
            dimensions: names.clone(),
            fill: vec![],
            codec: ChunkCodec::ZstdLe,
            chunk_key: ChunkKeyEncoding::Default { separator: '/' },
            shard: None,
            missing: Values::zeros(value_type, 0),
            attributes: Map::new(),
        };
        let is_shared = writer.is_shared(&target);
        let base = target.trim_end_matches('/').to_string();
        let staged =
            (!is_shared).then(|| LocalBlobWriter::local_path(&target).ok().map(nautilus_core::staged_path)).flatten();
        let built_arrays: Vec<_> = arrays.iter().map(|(name, value_type)| (name.clone(), info(*value_type))).collect();
        Ok(GroupWriter {
            target,
            base,
            writer,
            is_shared,
            staged,
            keys: keys.to_vec(),
            grid: grid.clone(),
            rechunk,
            out_chunk: chunk,
            out_shape: shape,
            arrays: built_arrays,
            coordinates: vec![],
            spatial: None,
            pending_rechunk: HashMap::new(),
            pending_shards: HashMap::new(),
            zstd: zstd::bulk::Compressor::new(LEVEL)?,
            written_bytes: 0,
            is_open: false,
        })
    }

    /// Attaches 1-D coordinate arrays to write alongside the data arrays on commit.
    pub fn with_coordinates(mut self, coordinates: Vec<Coordinate>) -> Self {
        self.coordinates = coordinates;
        self
    }

    /// Attaches CF/GeoZarr spatial reference metadata (CRS + affine transform) to the group.
    pub fn with_spatial_ref(mut self, spatial: Option<SpatialRef>) -> Self {
        self.spatial = spatial;
        self
    }

    /// Overrides the output spatial chunk shape (forcing re-chunking), e.g., to preserve a GeoTIFF's
    /// natural tile size when a window does not begin on a tile corner.
    pub fn with_chunk_shape(mut self, spatial_chunks: Option<Vec<u64>>) -> Self {
        let Some(spatial_chunks) = spatial_chunks else { return self };
        let offset = usize::from(!self.keys.is_empty());
        if self.out_chunk.len() == offset + spatial_chunks.len() {
            for (d, c) in spatial_chunks.into_iter().enumerate() {
                let c = c.max(1);
                self.out_chunk[offset + d] = c;
            }
            for (_, info) in &mut self.arrays {
                info.chunk.clone_from(&self.out_chunk);
            }
            self.rechunk = true;
        }
        self
    }

    /// Enables Zarr v3 `sharding_indexed` output with the given shard shape.
    /// Every dimension must be a positive multiple of the output chunk shape.
    pub fn with_shard_shape(mut self, shard_shape: Option<Vec<u64>>) -> Result<Self> {
        let Some(shard_shape) = shard_shape else { return Ok(self) };
        if shard_shape.len() != self.out_chunk.len() {
            return Err(Error::invalid(format!(
                "{}: shard_shape {shard_shape:?} has {} dimensions, expected {} ({:?})",
                self.target,
                shard_shape.len(),
                self.out_chunk.len(),
                self.arrays.first().map(|(_, i)| &i.dimensions)
            )));
        }
        let mut chunks_per_shard = Vec::with_capacity(shard_shape.len());
        for (d, (&s, &c)) in shard_shape.iter().zip(&self.out_chunk).enumerate() {
            if s == 0 || s % c != 0 {
                return Err(Error::invalid(format!(
                    "{}: shard_shape[{d}] = {s} must be a positive multiple of chunk size {c}",
                    self.target
                )));
            }
            chunks_per_shard.push(s / c);
        }
        let spec = ShardSpec { shard_shape, chunks_per_shard, index_crc32c: true, index_at_start: false };
        for (_, info) in &mut self.arrays {
            info.shard = Some(spec.clone());
        }
        Ok(self)
    }

    /// Whether chunks must flow through `GroupWriter::add` on process 0 (re-chunking or sharding).
    fn needs_sink_assembly(&self) -> bool {
        self.rechunk || self.arrays.first().is_some_and(|(_, i)| i.shard.is_some())
    }

    fn failed(&self, error: io::Error) -> Error {
        Error::io(format!("{}: {error}", self.target))
    }

    fn prefix(&self) -> String {
        format!("{}/", self.base)
    }

    fn marker(&self) -> String {
        format!("{}/{WRITING_MARKER}", self.base)
    }

    fn root_doc(&self) -> String {
        format!("{}/zarr.json", self.base)
    }

    fn compress(&self) -> Result<Compress> {
        Ok(Compress {
            grid: self.grid.clone(),
            is_grouped: !self.keys.is_empty(),
            arrays: self.arrays.clone(),
            zstd: zstd::bulk::Compressor::new(LEVEL)?,
            whole: vec![],
            buffer: vec![],
        })
    }

    /// Writes a completed compressed uniform chunk (either into a pending shard or directly to storage).
    fn emit_compressed_chunk(&mut self, array_idx: usize, out_coords: Vec<u64>, compressed: Bytes) -> Result<()> {
        let shard_spec = self.arrays[array_idx].1.shard.clone();
        if let Some(spec) = shard_spec {
            let shard_coords: Vec<u64> =
                out_coords.iter().zip(&spec.chunks_per_shard).map(|(&c, &cps)| c / cps).collect();
            let inner_coords: Vec<u64> =
                out_coords.iter().zip(&spec.chunks_per_shard).map(|(&c, &cps)| c % cps).collect();
            let inner_flat =
                inner_coords.iter().zip(&spec.chunks_per_shard).fold(0usize, |a, (&c, &d)| a * d as usize + c as usize);
            let expected = expected_inner_chunks(&self.out_shape, &self.out_chunk, &spec, &shard_coords);
            let key = (array_idx, shard_coords.clone());
            let entry = self.pending_shards.entry(key.clone()).or_default();
            entry.insert(inner_flat, compressed);
            if entry.len() >= expected {
                let chunks = self.pending_shards.remove(&key).unwrap();
                self.write_shard(array_idx, &shard_coords, &spec, chunks)?;
            }
            return Ok(());
        }
        let coords_str: Vec<_> = out_coords.iter().map(u64::to_string).collect();
        let rel = format!("{}/c/{}", self.arrays[array_idx].0, coords_str.join("/"));
        self.write_object(&rel, compressed)
    }

    fn write_shard(
        &mut self,
        array_idx: usize,
        shard_coords: &[u64],
        spec: &ShardSpec,
        chunks: HashMap<usize, Bytes>,
    ) -> Result<()> {
        let entries = spec.index_entries();
        let data_bytes: usize = chunks.values().map(Bytes::len).sum();
        let mut buf = Vec::with_capacity(data_bytes + spec.index_bytes() as usize);
        let mut index = vec![(u64::MAX, u64::MAX); entries];
        let mut ordered: Vec<(usize, Bytes)> = chunks.into_iter().collect();
        ordered.sort_by_key(|(idx, _)| *idx);
        for (inner_idx, data) in ordered {
            let off = buf.len() as u64;
            let len = data.len() as u64;
            buf.extend_from_slice(&data);
            index[inner_idx] = (off, len);
        }
        let idx_start = buf.len();
        for (off, len) in index {
            buf.extend_from_slice(&off.to_le_bytes());
            buf.extend_from_slice(&len.to_le_bytes());
        }
        if spec.index_crc32c {
            let crc = crc32c(&buf[idx_start..]);
            buf.extend_from_slice(&crc.to_le_bytes());
        }
        let coords_str: Vec<_> = shard_coords.iter().map(u64::to_string).collect();
        let rel = format!("{}/c/{}", self.arrays[array_idx].0, coords_str.join("/"));
        self.write_object(&rel, Bytes::from(buf))
    }

    fn write_object(&mut self, rel_path: &str, bytes: Bytes) -> Result<()> {
        let len = bytes.len() as u64;
        if self.is_shared {
            self.writer.put(&format!("{}/{rel_path}", self.base), bytes)?;
        } else {
            let staged = self
                .staged
                .as_ref()
                .ok_or_else(|| Error::internal(format!("{}: local staging folder is not open", self.target)))?;
            write_local(staged, rel_path, &bytes)?;
        }
        self.written_bytes += len;
        Ok(())
    }

    /// Scatters one incoming (non-aligned) block's raw cells for `array_idx` into the overlapping uniform output chunks,
    /// compressing and emitting any output chunk that becomes complete.
    fn scatter_rechunk_block(&mut self, array_idx: usize, group: u32, in_block: u32, raw_cells: &[u8]) -> Result<()> {
        let vt = self.arrays[array_idx].1.value_type;
        let elem = vt.size();
        let is_grouped = !self.keys.is_empty();
        let in_origin = self.grid.origin(0, in_block);
        let in_shape = self.grid.shape(0, in_block);

        // Build per-output-dimension origin and extent of this incoming block.
        let mut blk_origin: Vec<u64> = Vec::with_capacity(self.out_shape.len());
        let mut blk_extent: Vec<u64> = Vec::with_capacity(self.out_shape.len());
        if is_grouped {
            blk_origin.push(group as u64);
            blk_extent.push(1);
        }
        for at in result_dimensions(&self.grid) {
            blk_origin.push(in_origin[at]);
            blk_extent.push(in_shape[at] as u64);
        }
        let ndim = blk_origin.len();
        let expected_bytes = blk_extent.iter().product::<u64>() as usize * elem;
        if raw_cells.len() != expected_bytes {
            return Err(Error::internal(format!(
                "rechunk block has {} bytes, expected {expected_bytes}",
                raw_cells.len()
            )));
        }

        // Enumerate overlapping output chunk coordinates along each dimension.
        let mut ranges: Vec<std::ops::Range<u64>> = Vec::with_capacity(ndim);
        for d in 0..ndim {
            let first = blk_origin[d] / self.out_chunk[d];
            let last = (blk_origin[d] + blk_extent[d] - 1) / self.out_chunk[d];
            ranges.push(first..last + 1);
        }
        let counts: Vec<u64> = ranges.iter().map(|r| r.end - r.start).collect();
        let combos: usize = counts.iter().product::<u64>() as usize;
        let chunk_bytes = self.arrays[array_idx].1.chunk_bytes();

        for combo in 0..combos {
            let mut rem = combo;
            let mut out_coords = vec![0u64; ndim];
            for d in (0..ndim).rev() {
                let c = counts[d] as usize;
                out_coords[d] = ranges[d].start + (rem % c) as u64;
                rem /= c;
            }
            // Overlap rectangle in global output coordinates.
            let mut ov_start = vec![0u64; ndim];
            let mut ov_len = vec![0u64; ndim];
            let mut out_actual_cells = 1usize;
            for d in 0..ndim {
                let c_start = out_coords[d] * self.out_chunk[d];
                let c_end = (c_start + self.out_chunk[d]).min(self.out_shape[d]);
                out_actual_cells *= (c_end - c_start) as usize;
                let s = blk_origin[d].max(c_start);
                let e = (blk_origin[d] + blk_extent[d]).min(c_end);
                ov_start[d] = s;
                ov_len[d] = e - s;
            }
            let key = (array_idx, out_coords.clone());
            let (dst_buf, filled) =
                self.pending_rechunk.entry(key.clone()).or_insert_with(|| (vec![0u8; chunk_bytes], 0));

            // Copy row-by-row (along the fastest dimension `ndim - 1`).
            let row_elems = ov_len[ndim - 1] as usize;
            let outer_rows: usize = ov_len[..ndim - 1].iter().product::<u64>() as usize;
            for r in 0..outer_rows {
                let mut tmp = r;
                let mut src_idx = 0usize;
                let mut dst_idx = 0usize;
                for d in (0..ndim - 1).rev() {
                    let len = ov_len[d] as usize;
                    let off = (tmp % len) as u64;
                    tmp /= len;
                    let g = ov_start[d] + off;
                    let s_coord = (g - blk_origin[d]) as usize;
                    let d_coord = (g - out_coords[d] * self.out_chunk[d]) as usize;
                    let s_stride: usize = blk_extent[d + 1..].iter().product::<u64>() as usize;
                    let d_stride: usize = self.out_chunk[d + 1..].iter().product::<u64>() as usize;
                    src_idx += s_coord * s_stride;
                    dst_idx += d_coord * d_stride;
                }
                src_idx += (ov_start[ndim - 1] - blk_origin[ndim - 1]) as usize;
                dst_idx += (ov_start[ndim - 1] - out_coords[ndim - 1] * self.out_chunk[ndim - 1]) as usize;
                let nbytes = row_elems * elem;
                dst_buf[dst_idx * elem..dst_idx * elem + nbytes]
                    .copy_from_slice(&raw_cells[src_idx * elem..src_idx * elem + nbytes]);
            }
            *filled += outer_rows * row_elems;
            if *filled >= out_actual_cells {
                let (done_buf, _) = self.pending_rechunk.remove(&key).unwrap();
                let mut comp = vec![0u8; zstd::zstd_safe::compress_bound(done_buf.len())];
                let n = self.zstd.compress_to_buffer(&done_buf, &mut comp[..])?;
                comp.truncate(n);
                self.emit_compressed_chunk(array_idx, out_coords, Bytes::from(comp))?;
            }
        }
        Ok(())
    }

    /// Writes 1-D coordinate arrays and returns their `(name, zarr.json)` entries for consolidated metadata.
    fn write_coordinates(&mut self) -> Result<Vec<(String, Value)>> {
        let coords = std::mem::take(&mut self.coordinates);
        let mut docs = Vec::with_capacity(coords.len());
        let mut batch_objects: Vec<(String, Bytes)> = vec![];
        for coord in coords {
            // Avoid clobbering a data array of the same name.
            if self.arrays.iter().any(|(name, _)| name == &coord.name) {
                continue;
            }
            let Some(vt) = ValueType::from_arrow(coord.values.data_type()) else { continue };
            let len = coord.values.len() as u64;
            if len == 0 {
                continue;
            }
            let raw = arrow_to_raw_bytes(&coord.values, vt)?;
            let mut comp = vec![0u8; zstd::zstd_safe::compress_bound(raw.len())];
            let n = self.zstd.compress_to_buffer(&raw, &mut comp[..])?;
            comp.truncate(n);
            let info = ArrayInfo {
                shape: vec![len],
                chunk: vec![len],
                value_type: vt,
                dimensions: vec![coord.name.clone()],
                fill: vec![],
                codec: ChunkCodec::ZstdLe,
                chunk_key: ChunkKeyEncoding::Default { separator: '/' },
                shard: None,
                missing: Values::zeros(vt, 0),
                attributes: coord.attributes,
            };
            let doc = info.document(LEVEL);
            let chunk_rel = format!("{}/c/0", coord.name);
            let chunk_bytes = Bytes::from(comp);
            self.written_bytes += chunk_bytes.len() as u64;
            if self.is_shared {
                batch_objects.push((format!("{}/{chunk_rel}", self.base), chunk_bytes));
            } else {
                let staged = self.staged.as_ref().unwrap();
                write_local(staged, &chunk_rel, &chunk_bytes)?;
            }
            docs.push((coord.name, doc));
        }
        if !batch_objects.is_empty() {
            self.writer.put_batch(batch_objects)?;
        }
        Ok(docs)
    }

    /// Builds each array's `zarr.json` and the root group `zarr.json` (with Zarr v3 `consolidated_metadata`,
    /// group keys, and optional CF/GeoZarr spatial reference attributes).
    fn metadata_documents(&self, extra_docs: Vec<(String, Value)>) -> Result<(Vec<(String, Value)>, Value)> {
        let mut array_docs = Vec::with_capacity(self.arrays.len() + extra_docs.len());
        let mut consolidated = Map::new();
        for (name, info) in &self.arrays {
            let doc = info.document(LEVEL);
            consolidated.insert(name.clone(), doc.clone());
            array_docs.push((name.clone(), doc));
        }
        for (name, doc) in extra_docs {
            consolidated.insert(name.clone(), doc.clone());
            array_docs.push((name, doc));
        }
        let mut attributes = Map::new();
        for (name, values) in &self.keys {
            attributes.insert(name.clone(), arrow_key_values_to_json(values)?);
        }
        if let Some(spatial) = self.spatial {
            attributes.insert("geo:transform".into(), json!(spatial.transform));
            if let Some(epsg) = spatial.epsg {
                attributes.insert("proj:code".into(), json!(format!("EPSG:{epsg}")));
            }
        }
        let group = json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": attributes,
            "consolidated_metadata": {
                "kind": "inline",
                "must_understand": false,
                "metadata": consolidated,
            },
        });
        Ok((array_docs, group))
    }
}

fn expected_inner_chunks(shape: &[u64], chunk: &[u64], spec: &ShardSpec, shard_coords: &[u64]) -> usize {
    let mut total = 1usize;
    for d in 0..shape.len() {
        let total_chunks_d = shape[d].div_ceil(chunk[d]);
        let start = shard_coords[d] * spec.chunks_per_shard[d];
        let count = total_chunks_d.saturating_sub(start).min(spec.chunks_per_shard[d]);
        total *= count as usize;
    }
    total
}

impl Sink for GroupWriter {
    fn open(&mut self) -> Result<()> {
        self.writer.check_writable(&self.target)?;
        if self.is_shared {
            if self.writer.exists(&self.root_doc())? {
                return Err(Error::invalid(format!("{} exists already", self.target)));
            }
            if self.writer.has_prefix(&self.prefix())? {
                if self.writer.exists(&self.marker())? {
                    self.writer.delete_prefix(&self.prefix())?;
                } else {
                    return Err(Error::invalid(format!("{} exists already", self.target)));
                }
            }
            self.writer.put(&self.marker(), Bytes::new())?;
            self.is_open = true;
            return Ok(());
        }
        let local = LocalBlobWriter::local_path(&self.target)?;
        if local.exists() {
            return Err(Error::invalid(format!("{} exists already", self.target)));
        }
        let staged = self.staged.clone().unwrap_or_else(|| nautilus_core::staged_path(local));
        match fs::remove_dir_all(&staged) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(self.failed(error)),
            _ => {}
        }
        fs::create_dir_all(&staged).map_err(|e| self.failed(e))?;
        self.staged = Some(staged);
        self.is_open = true;
        Ok(())
    }

    fn encoder(&self) -> Result<Box<dyn Encoder>> {
        if self.rechunk {
            return Ok(Box::new(RechunkEncoder {
                grid: self.grid.clone(),
                arrays: self.arrays.clone(),
                zstd: zstd::bulk::Compressor::new(LEVEL)?,
                buffer: vec![],
            }));
        }
        if self.needs_sink_assembly() {
            return Ok(Box::new(SinkPassEncoder { compress: self.compress()? }));
        }
        if self.is_shared {
            return Ok(Box::new(BlobChunks {
                base: self.base.clone(),
                writer: self.writer.clone(),
                compress: self.compress()?,
            }));
        }
        let staged = self
            .staged
            .clone()
            .ok_or_else(|| Error::internal(format!("{}: local staging folder is not set", self.target)))?;
        Ok(Box::new(LocalChunks { root: staged, compress: self.compress()? }))
    }

    fn encoder_elsewhere(&self) -> Result<Box<dyn Encoder>> {
        if self.rechunk {
            return Ok(Box::new(RechunkEncoder {
                grid: self.grid.clone(),
                arrays: self.arrays.clone(),
                zstd: zstd::bulk::Compressor::new(LEVEL)?,
                buffer: vec![],
            }));
        }
        if self.needs_sink_assembly() {
            return Ok(Box::new(SinkPassEncoder { compress: self.compress()? }));
        }
        if self.is_shared {
            return Ok(Box::new(BlobChunks {
                base: self.base.clone(),
                writer: self.writer.clone(),
                compress: self.compress()?,
            }));
        }
        Ok(Box::new(ChunksElsewhere { compress: self.compress()? }))
    }

    fn encoder_bytes(&self) -> u64 {
        let largest = self.arrays.iter().map(|(_, info)| info.chunk_bytes()).max().unwrap_or(0);
        let is_cut =
            |(_, info): &(String, ArrayInfo)| info.shape.iter().zip(&info.chunk).any(|(all, one)| all % one != 0);
        let whole = if self.arrays.iter().any(is_cut) { largest } else { 0 };
        (zstd::zstd_safe::compress_bound(largest) + whole) as u64
    }

    fn bytes_written(&self) -> u64 {
        self.written_bytes
    }

    fn add(&mut self, part: Encoded) -> Result<()> {
        match part {
            Encoded::Written { .. } => Ok(()),
            Encoded::Table(_) => Err(Error::unsupported("writing a table as Zarr; write it as Parquet")),
            Encoded::Files { name, files, .. } if self.rechunk => {
                // `name` is `"{group}:{block}"`; each file is `("{array_idx}", zstd_compressed_block_cells)`.
                let Some((g_str, b_str)) = name.split_once(':') else {
                    return Err(Error::internal(format!("invalid rechunk block tag {name:?}")));
                };
                let group: u32 = g_str.parse().map_err(|_| Error::internal(format!("bad rechunk group {g_str}")))?;
                let in_block: u32 = b_str.parse().map_err(|_| Error::internal(format!("bad rechunk block {b_str}")))?;
                let mut decomp = zstd::bulk::Decompressor::new()?;
                for (arr_tag, comp_bytes) in files {
                    let array_idx: usize =
                        arr_tag.parse().map_err(|_| Error::internal(format!("bad rechunk array {arr_tag}")))?;
                    let shape = self.grid.shape(0, in_block);
                    let cells: usize = result_dimensions(&self.grid).map(|d| shape[d] as usize).product();
                    let raw_len = cells * self.arrays[array_idx].1.value_type.size();
                    let mut raw = vec![0u8; raw_len];
                    let n = decomp
                        .decompress_to_buffer(&comp_bytes, &mut raw)
                        .map_err(|e| Error::data(format!("rechunk decompress failed: {e}")))?;
                    if n != raw_len {
                        return Err(Error::internal(format!("rechunk block had {n} bytes, expected {raw_len}")));
                    }
                    self.scatter_rechunk_block(array_idx, group, in_block, &raw)?;
                }
                Ok(())
            }
            Encoded::Files { files, .. } if self.needs_sink_assembly() => {
                // Sharded aligned path: each file path is `"{array_name}/c/{c0}/{c1}/..."`.
                for (path, bytes) in files {
                    let Some((arr_name, rest)) = path.split_once("/c/") else {
                        return Err(Error::internal(format!("unexpected sharded chunk path {path:?}")));
                    };
                    let array_idx = self
                        .arrays
                        .iter()
                        .position(|(n, _)| n == arr_name)
                        .ok_or_else(|| Error::internal(format!("unknown Zarr array {arr_name}")))?;
                    let coords: Vec<u64> = rest
                        .split('/')
                        .map(|s| s.parse::<u64>().map_err(|_| Error::internal(format!("bad chunk coord {s}"))))
                        .collect::<Result<_>>()?;
                    self.emit_compressed_chunk(array_idx, coords, bytes)?;
                }
                Ok(())
            }
            Encoded::Files { name, .. } => Err(Error::internal(format!(
                "{}: the chunks of block {name} came from another process and were not stored",
                self.target
            ))),
        }
    }

    fn commit(&mut self) -> Result<Option<RecordBatch>> {
        // Flush any remaining partial rechunk buffers (e.g. if an input group had empty blocks).
        let leftover_rechunk: Vec<_> = self.pending_rechunk.drain().collect();
        for ((array_idx, out_coords), (buf, _)) in leftover_rechunk {
            let mut comp = vec![0u8; zstd::zstd_safe::compress_bound(buf.len())];
            let n = self.zstd.compress_to_buffer(&buf, &mut comp[..])?;
            comp.truncate(n);
            self.emit_compressed_chunk(array_idx, out_coords, Bytes::from(comp))?;
        }
        // Flush any remaining open shards.
        let leftover_shards: Vec<_> = self.pending_shards.drain().collect();
        for ((array_idx, shard_coords), chunks) in leftover_shards {
            if let Some(spec) = self.arrays[array_idx].1.shard.clone() {
                self.write_shard(array_idx, &shard_coords, &spec, chunks)?;
            }
        }
        let coord_docs = self.write_coordinates()?;
        let (array_docs, group) = self.metadata_documents(coord_docs)?;
        if self.is_shared {
            let objects: Vec<_> = array_docs
                .into_iter()
                .map(|(name, doc)| (format!("{}/{name}/zarr.json", self.base), Bytes::from(doc.to_string())))
                .collect();
            self.writer.put_batch(objects)?;
            self.writer.put(&self.root_doc(), Bytes::from(group.to_string()))?;
            let _ = self.writer.delete(&self.marker());
            self.is_open = false;
            return Ok(None);
        }
        let local = LocalBlobWriter::local_path(&self.target)?;
        let staged = self
            .staged
            .as_ref()
            .ok_or_else(|| Error::internal(format!("{}: local staging folder is not open", self.target)))?;
        let write = |to: PathBuf, document: Value| fs::write(to, document.to_string()).map_err(|e| self.failed(e));
        for (name, doc) in array_docs {
            fs::create_dir_all(staged.join(&name)).map_err(|e| self.failed(e))?;
            write(staged.join(&name).join("zarr.json"), doc)?;
        }
        write(staged.join("zarr.json"), group)?;
        fs::rename(staged, local).map_err(|e| self.failed(e))?;
        self.is_open = false;
        Ok(None)
    }
}

impl Drop for GroupWriter {
    fn drop(&mut self) {
        if self.is_open {
            if self.is_shared {
                let _ = self.writer.delete_prefix(&self.prefix());
            } else if let Some(staged) = &self.staged {
                let _ = fs::remove_dir_all(staged);
            }
        }
    }
}

/// Encoder used when `GroupWriter` assembles shards on process 0: compresses inner chunks and passes `Encoded::Files`
/// through `store()` directly to `GroupWriter::add`.
struct SinkPassEncoder {
    compress: Compress,
}

impl Encoder for SinkPassEncoder {
    fn encode(&mut self, part: ResultPart) -> Result<Encoded> {
        let mut files = Vec::with_capacity(self.compress.arrays.len());
        let (name, cells) = self.compress.chunks(part, |path, bytes| {
            files.push((path, Bytes::copy_from_slice(bytes)));
            Ok(())
        })?;
        Ok(Encoded::Files { name, files, cells })
    }

    fn store(&mut self, part: Encoded) -> Result<Encoded> {
        Ok(part)
    }
}

/// Encoder used when re-chunking a non-block-aligned window: compresses each input block's raw cells and passes them
/// to `GroupWriter::add` on process 0 to scatter into uniform output chunks.
struct RechunkEncoder {
    grid: Arc<BlockGrid>,
    arrays: Vec<(String, ArrayInfo)>,
    zstd: zstd::bulk::Compressor<'static>,
    buffer: Vec<u8>,
}

impl Encoder for RechunkEncoder {
    fn encode(&mut self, part: ResultPart) -> Result<Encoded> {
        let ResultData::Block { group, block, columns, .. } = part.data else {
            return Err(Error::unsupported("writing a table as Zarr; write it as Parquet"));
        };
        let block_shape = self.grid.shape(0, block);
        let shape: Vec<_> = result_dimensions(&self.grid).map(|at| block_shape[at]).collect();
        let cells = shape.iter().map(|&n| n as usize).product::<usize>();
        let mut files = Vec::with_capacity(self.arrays.len());
        for (idx, ((array, info), mut column)) in self.arrays.iter().zip(columns).enumerate() {
            if column.values.value_type() != info.value_type || column.values.len() != cells {
                return Err(Error::internal(format!(
                    "{array}: {} cells of {} for rechunk block {block} ({cells} cells)",
                    column.values.len(),
                    column.values.value_type().name()
                )));
            }
            apply_missing_mask(array, &mut column)?;
            let raw = column.values.as_bytes();
            self.buffer.resize(zstd::zstd_safe::compress_bound(raw.len()), 0);
            let n = self.zstd.compress_to_buffer(raw, &mut self.buffer[..])?;
            files.push((idx.to_string(), Bytes::copy_from_slice(&self.buffer[..n])));
        }
        Ok(Encoded::Files { name: format!("{group}:{block}"), files, cells: cells as u64 })
    }

    fn store(&mut self, part: Encoded) -> Result<Encoded> {
        Ok(part)
    }
}

/// Primary encoder for shared blob stores (`s3://`) on aligned, unsharded outputs.
struct BlobChunks {
    base: String,
    writer: Arc<dyn BlobWriter>,
    compress: Compress,
}

impl Encoder for BlobChunks {
    fn encode(&mut self, part: ResultPart) -> Result<Encoded> {
        let mut objects = Vec::with_capacity(self.compress.arrays.len());
        let mut written = 0u64;
        let (name, cells) = self.compress.chunks(part, |path, bytes| {
            written += bytes.len() as u64;
            objects.push((format!("{}/{path}", self.base), Bytes::copy_from_slice(bytes)));
            Ok(())
        })?;
        self.writer.put_batch(objects)?;
        Ok(Encoded::Written { name, bytes: written, cells })
    }

    fn store(&mut self, part: Encoded) -> Result<Encoded> {
        match part {
            Encoded::Written { .. } => Ok(part),
            Encoded::Files { name, files, cells } => {
                if let Some((path, _)) = files.iter().find(|(path, _)| !stays_below(path)) {
                    let message = format!("a chunk of block {name} from another process has the path {path:?}");
                    return Err(Error::internal(format!("{message}, which does not lie below the output")));
                }
                let mut written = 0u64;
                let mut objects = Vec::with_capacity(files.len());
                for (path, bytes) in files {
                    written += bytes.len() as u64;
                    objects.push((format!("{}/{path}", self.base), bytes));
                }
                self.writer.put_batch(objects)?;
                Ok(Encoded::Written { name, bytes: written, cells })
            }
            Encoded::Table(_) => {
                Err(Error::internal("a Zarr group got a part from another process that is not compressed chunks"))
            }
        }
    }
}

/// Secondary encoder for local paths on the process that owns the sink.
struct LocalChunks {
    root: PathBuf,
    compress: Compress,
}

impl Encoder for LocalChunks {
    fn encode(&mut self, part: ResultPart) -> Result<Encoded> {
        let (root, mut written) = (&self.root, 0);
        let (name, cells) = self.compress.chunks(part, |path, bytes| {
            written += bytes.len() as u64;
            write_local(root, &path, bytes)
        })?;
        Ok(Encoded::Written { name, bytes: written, cells })
    }

    fn store(&mut self, part: Encoded) -> Result<Encoded> {
        let Encoded::Files { name, files, cells } = part else {
            return Err(Error::internal("a Zarr group got a part from another process that is not compressed chunks"));
        };
        if let Some((path, _)) = files.iter().find(|(path, _)| !stays_below(path)) {
            let message = format!("a chunk of block {name} from another process has the path {path:?}");
            return Err(Error::internal(format!("{message}, which does not lie below the output")));
        }
        let mut written = 0;
        for (path, bytes) in &files {
            write_local(&self.root, path, bytes)?;
            written += bytes.len() as u64;
        }
        Ok(Encoded::Written { name, bytes: written, cells })
    }
}

/// Secondary encoder for local paths on a worker process without access to process 0's local disk.
struct ChunksElsewhere {
    compress: Compress,
}

impl Encoder for ChunksElsewhere {
    fn encode(&mut self, part: ResultPart) -> Result<Encoded> {
        let mut files = Vec::with_capacity(self.compress.arrays.len());
        let (name, cells) = self.compress.chunks(part, |path, bytes| {
            files.push((path, Bytes::copy_from_slice(bytes)));
            Ok(())
        })?;
        Ok(Encoded::Files { name, files, cells })
    }

    fn store(&mut self, _part: Encoded) -> Result<Encoded> {
        Err(Error::internal("a process without the sink of a Zarr group was asked to store a part of it"))
    }
}

fn write_local(root: &Path, path: &str, bytes: &[u8]) -> Result<()> {
    let path = root.join(path);
    let failed = |e: io::Error| Error::io(format!("{}: {e}", path.display()));
    if let Some(folder) = path.parent() {
        fs::create_dir_all(folder).map_err(failed)?;
    }
    fs::write(&path, bytes).map_err(failed)
}

fn stays_below(path: &str) -> bool {
    let is_name = |name: &str| !matches!(name, "" | "." | "..");
    path.split('/').all(is_name) && Path::new(path).components().all(|part| matches!(part, Component::Normal(_)))
}

struct Compress {
    grid: Arc<BlockGrid>,
    is_grouped: bool,
    arrays: Vec<(String, ArrayInfo)>,
    zstd: zstd::bulk::Compressor<'static>,
    whole: Vec<u8>,
    buffer: Vec<u8>,
}

impl Compress {
    fn chunks(
        &mut self,
        part: ResultPart,
        mut on_chunk: impl FnMut(String, &[u8]) -> Result<()>,
    ) -> Result<(String, u64)> {
        let ResultData::Block { group, block, columns, .. } = part.data else {
            return Err(Error::unsupported("writing a table as Zarr; write it as Parquet"));
        };
        let (place, block_shape) = (self.grid.place(0, block), self.grid.shape(0, block));
        let mut name = if self.is_grouped { vec![group.to_string()] } else { vec![] };
        name.extend(result_dimensions(&self.grid).map(|at| place[at].to_string()));
        let shape: Vec<_> = result_dimensions(&self.grid).map(|at| block_shape[at]).collect();
        let (shape, name) = (Shape::new(&shape), name.join("/"));
        for ((array, info), mut column) in self.arrays.iter().zip(columns) {
            if column.values.value_type() != info.value_type || column.values.len() != shape.cells() {
                let (cells, value_type) = (column.values.len(), column.values.value_type().name());
                let message = format!("{array}: {cells} cells of {value_type} for the block {name} of {shape:?}");
                return Err(Error::internal(message));
            }
            apply_missing_mask(array, &mut column)?;
            let mut cells = column.values.as_bytes();
            if cells.len() != info.chunk_bytes() {
                fill_up(cells, shape, info, &mut self.whole);
                cells = &self.whole;
            }
            self.buffer.resize(zstd::zstd_safe::compress_bound(cells.len()), 0);
            let bytes = self.zstd.compress_to_buffer(cells, &mut self.buffer[..])?;
            on_chunk(format!("{array}/c/{name}"), &self.buffer[..bytes])?;
        }
        Ok((name, shape.cells() as u64))
    }
}

fn apply_missing_mask(array: &str, column: &mut nautilus_core::Column<'static>) -> Result<()> {
    if let Some(valid) = &column.valid {
        match &mut column.values {
            Values::Float32(cells) => hide(cells.to_mut(), valid, f32::NAN),
            Values::Float64(cells) => hide(cells.to_mut(), valid, f64::NAN),
            other if valid.contains(&0) => {
                let name = other.value_type().name();
                return Err(Error::unsupported(format!("{array}: a missing cell of type {name} in Zarr")));
            }
            _ => {}
        }
    }
    Ok(())
}

fn fill_up(cells: &[u8], shape: Shape, info: &ArrayInfo, whole: &mut Vec<u8>) {
    let (size, row) = (info.value_type.size(), shape.row());
    let chunk = &info.chunk[info.chunk.len() - shape.len()..];
    whole.clear();
    whole.resize(info.chunk_bytes(), 0);
    for (at, from) in cells.chunks_exact(row * size).enumerate() {
        let place = shape.place(at * row);
        let to = place.iter().zip(chunk).fold(0, |all, (at, whole)| all * *whole as usize + *at as usize) * size;
        whole[to..to + from.len()].copy_from_slice(from);
    }
}

fn hide<T: Copy>(cells: &mut [T], valid: &[u8], missing: T) {
    cells.iter_mut().zip(valid).for_each(|(cell, &valid)| *cell = if valid != 0 { *cell } else { missing });
}

fn arrow_to_raw_bytes(values: &ArrayRef, vt: ValueType) -> Result<Vec<u8>> {
    macro_rules! prim_bytes {
        ($arr:ty) => {{
            let arr = values.as_any().downcast_ref::<$arr>().ok_or_else(|| Error::internal("coord array downcast"))?;
            let mut out = Vec::with_capacity(arr.len() * vt.size());
            for i in 0..arr.len() {
                out.extend_from_slice(&arr.value(i).to_le_bytes());
            }
            Ok(out)
        }};
    }
    match vt {
        ValueType::Bool => {
            let arr = values.as_boolean();
            Ok((0..arr.len()).map(|i| arr.value(i) as u8).collect())
        }
        ValueType::Int8 => prim_bytes!(Int8Array),
        ValueType::Int16 => prim_bytes!(Int16Array),
        ValueType::Int32 => prim_bytes!(Int32Array),
        ValueType::Int64 => prim_bytes!(Int64Array),
        ValueType::UInt8 => prim_bytes!(UInt8Array),
        ValueType::UInt16 => prim_bytes!(UInt16Array),
        ValueType::UInt32 => prim_bytes!(UInt32Array),
        ValueType::UInt64 => prim_bytes!(UInt64Array),
        ValueType::Float32 => prim_bytes!(Float32Array),
        ValueType::Float64 => prim_bytes!(Float64Array),
    }
}

fn arrow_key_values_to_json(values: &ArrayRef) -> Result<Value> {
    macro_rules! prim {
        ($arr:ty) => {{
            let arr = values.as_any().downcast_ref::<$arr>().ok_or_else(|| Error::internal("key array downcast"))?;
            Ok(arr.iter().map(|v| json!(v)).collect())
        }};
    }
    match values.data_type() {
        DataType::Boolean => prim!(BooleanArray),
        DataType::Int8 => prim!(Int8Array),
        DataType::Int16 => prim!(Int16Array),
        DataType::Int32 => prim!(Int32Array),
        DataType::Int64 => prim!(Int64Array),
        DataType::UInt8 => prim!(UInt8Array),
        DataType::UInt16 => prim!(UInt16Array),
        DataType::UInt32 => prim!(UInt32Array),
        DataType::UInt64 => prim!(UInt64Array),
        DataType::Float32 => prim!(Float32Array),
        DataType::Float64 => prim!(Float64Array),
        _ => {
            let text = cast(values, &DataType::Utf8)?;
            Ok(text.as_string::<i32>().iter().map(|v| json!(v)).collect())
        }
    }
}
