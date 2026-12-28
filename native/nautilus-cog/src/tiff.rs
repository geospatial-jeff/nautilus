//! The part of TIFF that tiled images use: the first directory, its tile index, and the tiles.

use std::ops::Range;

use nautilus_core::{Error, Result, ValueType};

/// What the header of an image says. Lengths are in pixels; tiles are square.
#[derive(Debug)]
pub(crate) struct Image {
    pub width: u64,
    pub height: u64,
    pub tile: u64,
    pub value_type: ValueType,
    offsets: Vec<u64>,
    sizes: Vec<u64>,
}

/// Reads numbers from a header, which may be cut off or wrong.
struct Header<'a>(&'a [u8]);

impl Header<'_> {
    fn number(&self, at: u64, bytes: usize) -> Result<u64> {
        let all = usize::try_from(at).ok().and_then(|at| self.0.get(at..at.checked_add(bytes)?));
        let all = all.ok_or_else(|| {
            Error::unsupported(format!("the header needs bytes from {at} on, beyond the first {}", self.0.len()))
        })?;
        Ok(all.iter().rev().fold(0, |number, byte| number << 8 | *byte as u64))
    }
}

impl Image {
    pub(crate) fn parse(header: &[u8]) -> Result<Image> {
        let head = Header(header);
        if header.get(..4) != Some(b"II*\0") {
            let what = match header.get(..4) {
                Some(b"MM\0*" | b"MM\0+") => "a big-endian TIFF",
                Some(b"II+\0") => "a BigTIFF",
                _ => return Err(Error::data("not a TIFF file")),
            };
            return Err(Error::unsupported(what));
        }
        let mut image =
            Image { width: 0, height: 0, tile: 0, value_type: ValueType::UInt8, offsets: vec![], sizes: vec![] };
        let (mut bits, mut format, mut compression, mut predictor, mut samples, mut tile_height) = (1, 1, 1, 1, 1, 0);
        let directory = head.number(4, 4)?;
        for entry in 0..head.number(directory, 2)? {
            let entry = directory + 2 + 12 * entry;
            let (tag, kind, count) = (head.number(entry, 2)?, head.number(entry + 2, 2)?, head.number(entry + 4, 4)?);
            let size = match kind {
                1 | 2 => 1,
                3 => 2,
                4 => 4,
                16 => 8,
                // Types that no tag below has.
                _ => continue,
            };
            let start = if count * size <= 4 { entry + 8 } else { head.number(entry + 8, 4)? };
            let get = |at: u64| head.number(start + at * size, size as usize);
            match tag {
                256 => image.width = get(0)?,
                257 => image.height = get(0)?,
                258 => bits = get(0)?,
                259 => compression = get(0)?,
                277 => samples = get(0)?,
                317 => predictor = get(0)?,
                322 => image.tile = get(0)?,
                323 => tile_height = get(0)?,
                324 => image.offsets = (0..count).map(get).collect::<Result<_>>()?,
                325 => image.sizes = (0..count).map(get).collect::<Result<_>>()?,
                339 => format = get(0)?,
                _ => {}
            }
        }
        let refuse = |what: String| Err(Error::unsupported(what));
        if image.tile == 0 {
            return refuse("an image in strips; it must be tiled".into());
        }
        if tile_height != image.tile {
            return refuse(format!("tiles of {tile_height} x {} pixels", image.tile));
        }
        if samples != 1 {
            return refuse(format!("{samples} samples per pixel"));
        }
        // 8 is the number of the standard, 32946 an older one for the same.
        if !matches!(compression, 8 | 32946) {
            return refuse(format!("TIFF compression {compression}; only deflate can be read"));
        }
        if predictor != 2 {
            return refuse(format!("TIFF predictor {predictor}; only 2 can be read"));
        }
        image.value_type = match (format, bits) {
            (1, 8) => ValueType::UInt8,
            (1, 16) => ValueType::UInt16,
            _ => return refuse(format!("samples of format {format} with {bits} bits")),
        };
        let tiles = image.width.div_ceil(image.tile) * image.height.div_ceil(image.tile);
        if image.offsets.len() as u64 != tiles || image.sizes.len() as u64 != tiles {
            return Err(Error::data(format!("{} tiles in the index, {tiles} in the image", image.offsets.len())));
        }
        Ok(image)
    }

    /// The bytes of the tile that holds this pixel.
    pub(crate) fn tile_at(&self, row: u64, column: u64) -> Result<Range<u64>> {
        let at = (row / self.tile * self.width.div_ceil(self.tile) + column / self.tile) as usize;
        match (self.offsets[at], self.sizes[at]) {
            (_, 0) => Err(Error::unsupported("tiles that were never written")),
            (offset, size) => Ok(offset..offset + size),
        }
    }
}

pub(crate) fn inflate(inflater: &mut libdeflater::Decompressor, from: &[u8], to: &mut [u8]) -> Result<()> {
    match inflater.zlib_decompress(from, to) {
        Ok(bytes) if bytes == to.len() => Ok(()),
        Ok(bytes) => Err(Error::data(format!("a tile has {bytes} bytes in place of {}", to.len()))),
        Err(error) => Err(Error::data(format!("a tile cannot be inflated: {error}"))),
    }
}

/// Predictor 2 stores the difference to the pixel on the left.
pub(crate) fn undo_differences<T: Copy + Default>(cells: &mut [T], width: usize, add: impl Fn(T, T) -> T) {
    for row in cells.chunks_exact_mut(width) {
        row.iter_mut().fold(T::default(), |left, cell| {
            *cell = add(left, *cell);
            *cell
        });
    }
}
