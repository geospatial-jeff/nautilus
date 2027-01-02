//! One image: what its header says of its pixels, its tiles and the ground it shows, and how a tile is decoded.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, PoisonError};

use async_tiff::decoder::{Decoder, DecoderRegistry};
use async_tiff::error::{AsyncTiffError, AsyncTiffResult};
use async_tiff::metadata::TiffMetadataReader;
use async_tiff::reader::{AsyncFileReader, Endianness};
use async_tiff::tags::{Compression, PhotometricInterpretation, PlanarConfiguration, Predictor, SampleFormat, Tag};
use async_tiff::{ImageFileDirectory, TagValue, TypedArray};
use bytes::Bytes;
use futures::FutureExt;
use nautilus_core::{Error, Result, ValueType, Values};

use crate::MOST_CELLS;
use crate::header::{Known, Tags, damaged, guarded};

/// How many directories of a file are looked at. No file has more than a few dozen overviews, but the directories of a
/// damaged one can lead in a circle.
const DIRECTORIES: usize = 64;

/// The numbers of three tags.
const NEW_SUBFILE_TYPE: u16 = 254;
const FILL_ORDER: u16 = 266;
const PREDICTOR: u16 = 317;

/// The bit of NewSubfileType that says that a directory is the mask of another.
const IS_MASK: u64 = 4;

/// What the header of an image says. Lengths are rows and columns of pixels.
#[derive(Debug)]
pub(crate) struct Image {
    pub object: Arc<str>,
    pub size: [u64; 2],
    /// Those of a tile. A strip is a tile as wide as the image.
    pub tile: [u64; 2],
    pub is_striped: bool,
    pub samples: u16,
    pub value_type: ValueType,
    /// The value that marks a missing pixel, as the file writes it.
    pub nodata: Option<String>,
    /// `None` if the file does not say it.
    pub place: Option<Place>,
    /// Whether the tiles hold the difference of each sample to that of the pixel on its left (predictor 2).
    has_differences: bool,
    /// What is stored apart from the rest: all samples of the pixels together, or one plane for each sample.
    planes: Vec<Plane>,
}

/// One plane as an image of its own, which has nothing but chunky tiles: `async-tiff` 0.4 has no way to decode strips.
/// It is not told of predictor 2, because it would undo the differences byte by byte, which takes half as long again as
/// all the rest of decoding a tile.
#[derive(Debug)]
struct Plane {
    tiles: ImageFileDirectory,
    /// The last strip if it has fewer rows than the others.
    last: Option<ImageFileDirectory>,
}

/// Where an image lies: its affine transform and its coordinate system, as the tags of GeoTIFF give them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Place {
    /// The EPSG code. `None` too if the file describes a system that has no code.
    pub system: Option<u16>,
    /// x and y of the outer corner of the first pixel.
    pub corner: [f64; 2],
    /// What a step to the next column adds to x and y, and what one to the next row adds.
    pub(crate) steps: [[f64; 2]; 2],
}

impl Place {
    /// Tie points alone, without a scale, give no transform.
    fn of(directory: &ImageFileDirectory) -> Option<Place> {
        let tags = [directory.model_pixel_scale(), directory.model_tiepoint(), directory.model_transformation()];
        let (mut corner, steps) = match tags.map(|tag| tag.unwrap_or_default()) {
            [&[width, height, ..], &[column, row, _, x, y, ..], _] if width != 0. && height != 0. => {
                ([x - column * width, y + row * height], [[width, 0.], [0., -height]])
            }
            [_, _, &[a, b, _, x, d, e, _, y, ..]] => ([x, y], [[a, d], [b, e]]),
            _ => return None,
        };
        let keys = directory.geo_key_directory();
        // The coordinates are those of the middle of a pixel.
        if keys.and_then(|keys| keys.raster_type) == Some(2) {
            for (axis, corner) in corner.iter_mut().enumerate() {
                *corner -= (steps[0][axis] + steps[1][axis]) / 2.;
            }
        }
        // The projected system, or the geographic one of an image that has no other. 32767 is one without a code.
        let system = keys.and_then(|keys| keys.projected_type.or(keys.geographic_type));
        Some(Place { system: system.filter(|&code| code != 32_767), corner, steps })
    }

    /// The coordinates of a point, given in pixels of which `repeat` are as long as one of the image.
    pub(crate) fn at(&self, [row, column]: [f64; 2], repeat: [u64; 2]) -> [f64; 2] {
        let (row, column) = (row / repeat[0] as f64, column / repeat[1] as f64);
        [0, 1].map(|axis| self.corner[axis] + column * self.steps[0][axis] + row * self.steps[1][axis])
    }

    /// Whether the pixels of two images cover the same ground. `repeat` and `other_repeat` say how many pixels of a common
    /// grid one of their pixels is long, and `size` how many of them the images have. A tenth of a pixel of that grid is
    /// allowed for, because writers round.
    pub(crate) fn is_that_of(&self, repeat: [u64; 2], other: &Place, other_repeat: [u64; 2], size: [u64; 2]) -> bool {
        if self.system.zip(other.system).is_some_and(|(one, two)| one != two) {
            return false;
        }
        let [height, width] = size.map(|side| side as f64);
        let pixel = self.steps[0][0].hypot(self.steps[0][1]) / repeat[1] as f64;
        [[0., 0.], [0., width], [height, 0.]].into_iter().all(|point| {
            let (one, two) = (self.at(point, repeat), other.at(point, other_repeat));
            (one[0] - two[0]).hypot(one[1] - two[1]) <= pixel / 10.
        })
    }
}

impl std::fmt::Display for Place {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "x {}, y {}", self.corner[0], self.corner[1])?;
        self.system.map_or(Ok(()), |code| write!(f, " in EPSG:{code}"))
    }
}

impl Image {
    /// Reads the header of a file.
    pub(crate) async fn read(object: &Arc<str>, file: &Known) -> Result<Image> {
        let mut directories = TiffMetadataReader::try_open(file).await.map_err(damaged)?;
        let (is_big, order) = (directories.bigtiff(), directories.endianness());
        let at = directories.next_ifd_offset().unwrap_or(0);
        let tags = Tags::read(file, at, is_big, order).await?;
        tags.fetch(file).await?;
        // `async-tiff` passes over these two, and the pixels would be wrong.
        if tags.number(file, FILL_ORDER).await?.is_some_and(|order| order != 1) {
            return Err(Error::unsupported("bytes whose lowest bit comes first (FillOrder 2)"));
        }
        if let Some(predictor) = tags.number(file, PREDICTOR).await?.filter(|predictor| !(1..=3).contains(predictor)) {
            return Err(Error::unsupported(format!("the predictor {predictor}")));
        }
        let first = directories.read_next_ifd(file).await.map_err(damaged)?;
        let first = first.ok_or_else(|| Error::data("a TIFF file without an image"))?;
        // The others are overviews, which nobody needs, or a mask, without which missing pixels would count as values.
        let mut next = tags.next;
        for _ in 1..DIRECTORIES {
            let Some(at) = next else { break };
            let tags = Tags::read(file, at, is_big, order).await?;
            if tags.number(file, NEW_SUBFILE_TYPE).await?.is_some_and(|kind| kind & IS_MASK != 0) {
                return Err(Error::unsupported(
                    "a mask stored beside the image; only a nodata value can mark missing pixels",
                ));
            }
            next = tags.next;
        }
        Image::of(object.clone(), &first, order)
    }

    fn of(object: Arc<str>, directory: &ImageFileDirectory, order: Endianness) -> Result<Image> {
        let refuse = |what: String| Err(Error::unsupported(what));
        let size = [directory.image_height(), directory.image_width()].map(u64::from);
        let tiled = directory.tile_height().zip(directory.tile_width());
        let is_striped = tiled.is_none();
        let (tile, offsets, counts) = match tiled {
            Some((height, width)) => {
                ([height, width].map(u64::from), directory.tile_offsets(), directory.tile_byte_counts())
            }
            None => {
                let rows = directory.rows_per_strip().map_or(size[0], u64::from).min(size[0]);
                ([rows, size[1]], directory.strip_offsets(), directory.strip_byte_counts())
            }
        };
        if size.contains(&0) || tile.contains(&0) {
            return Err(Error::data(format!("{size:?} pixels in tiles of {tile:?}")));
        }
        if tile[0] * tile[1] > MOST_CELLS {
            return refuse(format!("tiles of {} x {} pixels, more than {MOST_CELLS}", tile[0], tile[1]));
        }
        let (bits, format) = (directory.bits_per_sample(), directory.sample_format());
        let (Some(&of_bits), Some(&of_format)) = (bits.first(), format.first()) else {
            return Err(Error::data("the header does not say what a pixel is"));
        };
        if bits.iter().any(|&bits| bits != of_bits) || format.iter().any(|&format| format != of_format) {
            return refuse("samples of several types in one image".into());
        }
        let value_type = match (of_format, of_bits) {
            (SampleFormat::Uint, 1) if tile[1] % 8 == 0 => ValueType::Bool,
            (SampleFormat::Uint, 8) => ValueType::UInt8,
            (SampleFormat::Uint, 16) => ValueType::UInt16,
            (SampleFormat::Uint, 32) => ValueType::UInt32,
            (SampleFormat::Uint, 64) => ValueType::UInt64,
            (SampleFormat::Int, 8) => ValueType::Int8,
            (SampleFormat::Int, 16) => ValueType::Int16,
            (SampleFormat::Int, 32) => ValueType::Int32,
            (SampleFormat::Int, 64) => ValueType::Int64,
            (SampleFormat::Float, 32) => ValueType::Float32,
            (SampleFormat::Float, 64) => ValueType::Float64,
            _ => return refuse(format!("samples of type {of_format:?} with {of_bits} bits")),
        };
        static SUPPORTED: std::sync::OnceLock<DecoderRegistry> = std::sync::OnceLock::new();
        let supported = SUPPORTED.get_or_init(|| Decoders::new().registry);
        if !supported.as_ref().contains_key(&directory.compression()) {
            return refuse(format!("the compression {:?}", directory.compression()));
        }
        let has_differences = directory.predictor() == Some(Predictor::Horizontal);
        if has_differences && value_type == ValueType::Bool {
            return refuse("differences of samples with 1 bit".into());
        }
        let samples = directory.samples_per_pixel();
        let is_planar = samples > 1 && directory.planar_configuration() == PlanarConfiguration::Planar;
        let (planes, of_plane) = if is_planar { (samples as usize, 1) } else { (1, samples) };
        let Some(tiles) =
            size[0].div_ceil(tile[0]).checked_mul(size[1].div_ceil(tile[1])).and_then(|n| usize::try_from(n).ok())
        else {
            return Err(Error::data("the tile count overflows usize"));
        };
        let Some(total_tiles) = planes.checked_mul(tiles) else {
            return Err(Error::data("the plane and tile count overflows usize"));
        };
        let (offsets, counts) = (offsets.unwrap_or_default(), counts.unwrap_or_default());
        if samples == 0 || offsets.len() != total_tiles || counts.len() != total_tiles {
            let what = format!("{} tiles in the index, {tiles} in each of {planes} planes", offsets.len());
            return Err(Error::data(what));
        }
        if offsets.iter().zip(counts).any(|(offset, bytes)| offset.checked_add(*bytes).is_none()) {
            return Err(Error::data("a tile beyond the end of any file"));
        }
        let plane = |at: usize| {
            let range = at * tiles..(at + 1) * tiles;
            let part = |size, tile, tiles: Range<usize>| {
                plane_of((directory, order), of_plane, size, tile, &offsets[tiles.clone()], &counts[tiles])
            };
            let rest = size[0] % tile[0];
            let last = (is_striped && rest != 0)
                .then(|| part([rest, size[1]], [rest, size[1]], range.end - 1..range.end))
                .transpose()?;
            Ok(Plane { tiles: part(size, tile, range)?, last })
        };
        Ok(Image {
            object,
            size,
            tile,
            is_striped,
            samples,
            value_type,
            nodata: directory.gdal_nodata().map(|text| text.trim_matches(['\0', ' ']).to_string()),
            place: Place::of(directory),
            has_differences,
            planes: (0..planes).map(plane).collect::<Result<_>>()?,
        })
    }

    /// The plane that has a sample, and the place of the sample among those of a pixel there. Both count from 0.
    pub(crate) fn plane_of(&self, sample: u16) -> (usize, usize) {
        if self.planes.len() > 1 { (sample as usize, 0) } else { (0, sample as usize) }
    }

    /// Samples of a pixel that a plane has.
    pub(crate) fn samples_of_plane(&self) -> usize {
        self.samples as usize / self.planes.len()
    }

    /// Bytes of a decoded tile of one plane.
    pub(crate) fn tile_bytes(&self) -> u64 {
        self.tile[0] * self.tile[1] * (self.samples_of_plane() * self.value_type.size()) as u64
    }

    /// Where a tile is in the file. Without bytes for one that was never written.
    pub(crate) fn range(&self, plane: usize, tile: [u64; 2]) -> Result<Range<u64>> {
        let (directory, [row, column]) = self.planes[plane].holding(tile);
        match directory.tile_byte_range(column as usize, row as usize) {
            Some(async_tiff::TileByteRange::Chunky(range)) => Ok(range),
            _ => Err(Error::internal("a plane without tiles")),
        }
    }

    /// The samples of a tile, pixel after pixel and row after row. The last strip has only the rows that the image has.
    pub(crate) fn decode(
        &self,
        decoders: &Decoders,
        plane: usize,
        tile: [u64; 2],
        bytes: &Bytes,
    ) -> Result<TypedArray> {
        let (directory, [row, column]) = self.planes[plane].holding(tile);
        let sides = [directory.tile_height(), directory.tile_width()].map(|side| side.unwrap_or(0) as usize);
        let bits = self.samples_of_plane() * directory.bits_per_sample()[0] as usize;
        decoders.bytes.store(sides[0] * (sides[1] * bits).div_ceil(8), Relaxed);
        guarded(|| {
            let bytes = Arrived(bytes.clone());
            let tile = directory.fetch_tile(column as usize, row as usize, &bytes).now_or_never();
            let tile = tile.ok_or_else(|| Error::internal("a tile that has arrived is waited for"))?;
            let mut pixels = tile.and_then(|tile| tile.decode(&decoders.registry)).map_err(damaged)?.into_inner().0;
            if self.has_differences {
                undo_differences(&mut pixels, sides[1], self.samples_of_plane());
            }
            Ok(pixels)
        })
    }
}

impl Plane {
    /// The directory with a tile, and the tile's place there.
    fn holding(&self, tile: [u64; 2]) -> (&ImageFileDirectory, [u64; 2]) {
        let strips = self.tiles.image_height().div_ceil(self.tiles.tile_height().unwrap_or(1));
        match &self.last {
            Some(last) if tile[0] + 1 == u64::from(strips) => (last, [0, 0]),
            _ => (&self.tiles, tile),
        }
    }
}

/// A directory for tiles of `samples` samples a pixel that are stored as those of `of`, in its order of the bytes.
fn plane_of(
    (of, order): (&ImageFileDirectory, Endianness),
    samples: u16,
    size: [u64; 2],
    tile: [u64; 2],
    offsets: &[u64],
    counts: &[u64],
) -> Result<ImageFileDirectory> {
    let short = |values: Vec<u16>| TagValue::List(values.into_iter().map(TagValue::Short).collect());
    let long = |values: &[u64]| TagValue::List(values.iter().copied().map(TagValue::UnsignedBig).collect());
    // The colours of separate samples have no meaning for a decoder.
    let colours = match samples == of.samples_per_pixel() {
        true => of.photometric_interpretation(),
        false => PhotometricInterpretation::BlackIsZero,
    };
    let mut tags = HashMap::from([
        (Tag::ImageLength, TagValue::UnsignedBig(size[0])),
        (Tag::ImageWidth, TagValue::UnsignedBig(size[1])),
        (Tag::TileLength, TagValue::UnsignedBig(tile[0])),
        (Tag::TileWidth, TagValue::UnsignedBig(tile[1])),
        (Tag::TileOffsets, long(offsets)),
        (Tag::TileByteCounts, long(counts)),
        (Tag::SamplesPerPixel, TagValue::Short(samples)),
        (Tag::BitsPerSample, short(of.bits_per_sample()[..1].repeat(samples as usize))),
        (Tag::SampleFormat, short(vec![of.sample_format()[0].to_u16(); samples as usize])),
        (Tag::Compression, TagValue::Short(of.compression().to_u16())),
        (Tag::PhotometricInterpretation, TagValue::Short(colours.to_u16())),
        (Tag::PlanarConfiguration, TagValue::Short(PlanarConfiguration::Chunky.to_u16())),
    ]);
    let predictor = of.predictor().filter(|predictor| *predictor != Predictor::Horizontal);
    tags.extend(predictor.map(|predictor| (Tag::Predictor, TagValue::Short(predictor.to_u16()))));
    let tables = |tables: &[u8]| TagValue::List(tables.iter().copied().map(TagValue::Byte).collect());
    tags.extend(of.jpeg_tables().map(|bytes| (Tag::JPEGTables, tables(bytes))));
    ImageFileDirectory::from_tags(tags, order).map_err(|e| Error::data(e.to_string()))
}

/// Turns the differences of predictor 2 into values, row by row of `width` pixels. Those of floats are differences of
/// their bits.
fn undo_differences(pixels: &mut TypedArray, width: usize, samples: usize) {
    fn undo<T: Copy>(pixels: &mut [T], width: usize, samples: usize, add: impl Fn(T, T) -> T) {
        for row in pixels.chunks_exact_mut(width * samples) {
            if samples == 1 {
                // The sum stays in a register, which the loop below cannot do.
                let mut left = row[0];
                for value in &mut row[1..] {
                    left = add(left, *value);
                    *value = left;
                }
            } else {
                (samples..row.len()).for_each(|at| row[at] = add(row[at - samples], row[at]));
            }
        }
    }
    match pixels {
        TypedArray::Bool(_) => {}
        TypedArray::UInt8(of) => undo(of, width, samples, u8::wrapping_add),
        TypedArray::UInt16(of) => undo(of, width, samples, u16::wrapping_add),
        TypedArray::UInt32(of) => undo(of, width, samples, u32::wrapping_add),
        TypedArray::UInt64(of) => undo(of, width, samples, u64::wrapping_add),
        TypedArray::Int8(of) => undo(of, width, samples, i8::wrapping_add),
        TypedArray::Int16(of) => undo(of, width, samples, i16::wrapping_add),
        TypedArray::Int32(of) => undo(of, width, samples, i32::wrapping_add),
        TypedArray::Int64(of) => undo(of, width, samples, i64::wrapping_add),
        TypedArray::Float32(of) => {
            undo(of, width, samples, |a, b| f32::from_bits(a.to_bits().wrapping_add(b.to_bits())));
        }
        TypedArray::Float64(of) => {
            undo(of, width, samples, |a, b| f64::from_bits(a.to_bits().wrapping_add(b.to_bits())));
        }
    }
}

/// The bytes of one tile, which `async-tiff` asks for by their place in the file.
#[derive(Debug)]
struct Arrived(Bytes);

#[async_trait::async_trait]
impl AsyncFileReader for Arrived {
    async fn get_bytes(&self, range: Range<u64>) -> AsyncTiffResult<Bytes> {
        if self.0.len() as u64 == range.end - range.start {
            Ok(self.0.clone())
        } else {
            Err(AsyncTiffError::General(format!("{} of the {} bytes of a tile", self.0.len(), range.end - range.start)))
        }
    }
}

/// The decoders of `async-tiff`, with one of our own for Deflate. One per instance of the scan.
/// Explicitly `!Sync` because `bytes` is a single-caller side-channel for the active tile decode.
pub(crate) struct Decoders {
    registry: DecoderRegistry,
    /// See [`Inflate::bytes`].
    bytes: Arc<AtomicUsize>,
    _not_sync: std::marker::PhantomData<std::cell::Cell<()>>,
}

impl Decoders {
    pub(crate) fn new() -> Decoders {
        let (mut registry, bytes) = (DecoderRegistry::default(), Arc::<AtomicUsize>::default());
        for method in [Compression::Deflate, Compression::OldDeflate] {
            let inflater = Mutex::new(libdeflater::Decompressor::new());
            registry.as_mut().insert(method, Box::new(Inflate { inflater, bytes: bytes.clone() }));
        }
        Decoders { registry, bytes, _not_sync: std::marker::PhantomData }
    }
}

/// Inflates with libdeflate in place of flate2: most satellite images use Deflate, and inflating is most of the work of
/// a run over them.
struct Inflate {
    inflater: Mutex<libdeflater::Decompressor>,
    /// The size of the tile that is decoded next, which libdeflate has to know and `async-tiff` does not pass on.
    bytes: Arc<AtomicUsize>,
}

impl std::fmt::Debug for Inflate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Inflate")
    }
}

impl Decoder for Inflate {
    fn decode_tile(
        &self,
        buffer: Bytes,
        _: PhotometricInterpretation,
        _: Option<&[u8]>,
        _: u16,
        _: u16,
        _: Option<&[u32]>,
    ) -> AsyncTiffResult<Vec<u8>> {
        let mut tile = vec![0; self.bytes.load(Relaxed)];
        let mut inflater = self.inflater.lock().unwrap_or_else(PoisonError::into_inner);
        let wrong = |what: String| Err(AsyncTiffError::General(what));
        match inflater.zlib_decompress(&buffer, &mut tile) {
            Ok(bytes) if bytes == tile.len() => Ok(tile),
            Ok(bytes) => wrong(format!("a tile has {bytes} bytes in place of {}", tile.len())),
            Err(error) => wrong(format!("a tile cannot be inflated: {error}")),
        }
    }
}

/// The value that a text of a header names, as one cell. `None` if no pixel of this type can have it, such as -9999 or
/// nan in an image of uint16: it then marks none, as in GDAL.
pub(crate) fn nodata(text: &str, value_type: ValueType) -> Result<Option<Values<'static>>> {
    let scalar = nautilus_core::Scalar::parse(text);
    let scalar = scalar.ok_or_else(|| Error::data(format!("the nodata value {text:?} is no number")))?;
    Ok(value_type.cell(scalar))
}
