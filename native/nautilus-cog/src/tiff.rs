//! The part of TIFF that tiled images use: the first directory, its tile index, and the tiles.

use std::ops::Range;

use nautilus_core::{Error, Result, ValueType};

/// What is read of a file to find its directories and its tile index. Enough for an image of 46,000 x 46,000 pixels in
/// tiles of 512; a header that goes on beyond it is refused.
pub(crate) const HEADER_BYTES: u64 = 65_536;

/// What the header of an image says. Lengths are in pixels; tiles are square.
#[derive(Debug)]
pub(crate) struct Image {
    pub width: u64,
    pub height: u64,
    pub tile: u64,
    pub value_type: ValueType,
    /// The value that marks a missing pixel. `None` too if the file names one that no pixel of this type can have.
    pub nodata: Option<u16>,
    /// Whether the tiles hold the difference to the pixel on the left (predictor 2).
    pub differences: bool,
    /// `None` if the file does not say it.
    pub place: Option<Place>,
    offsets: Vec<u64>,
    sizes: Vec<u64>,
}

/// Where an image lies: its affine transform and its coordinate system, as the tags of GeoTIFF give them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Place {
    /// The EPSG code. `None` too if the file describes a system that has no code.
    pub system: Option<u64>,
    /// x and y of the outer corner of the first pixel.
    pub corner: [f64; 2],
    /// What a step to the next column adds to x and y, and what one to the next row adds.
    steps: [[f64; 2]; 2],
}

impl Place {
    /// `scale`, `tie` and `matrix` are the values of ModelPixelScale, ModelTiepoint and ModelTransformation, empty for a
    /// tag that is absent, and `keys` those of the GeoKeyDirectory. Tie points alone, without a scale, give no transform.
    fn new(scale: &[f64], tie: &[f64], matrix: &[f64], keys: &[u64]) -> Option<Place> {
        let (mut corner, steps) = match (scale, tie, matrix) {
            (&[width, height, ..], &[column, row, _, x, y, ..], _) if width != 0. && height != 0. => {
                ([x - column * width, y + row * height], [[width, 0.], [0., -height]])
            }
            (_, _, &[a, b, _, x, d, e, _, y, ..]) => ([x, y], [[a, d], [b, e]]),
            _ => return None,
        };
        // A key that is stored in another tag, which none of these is, has the number of that tag in second place.
        let key = |id| keys.as_chunks::<4>().0.iter().skip(1).find(|key| key[0] == id && key[1] == 0).map(|key| key[3]);
        // GTRasterType 2: the coordinates are those of the middle of a pixel.
        if key(1025) == Some(2) {
            for (axis, corner) in corner.iter_mut().enumerate() {
                *corner -= (steps[0][axis] + steps[1][axis]) / 2.;
            }
        }
        // The projected system, or the geographic one of an image that has no other. 32767 is one without a code.
        let system = key(3072).or_else(|| key(2048)).filter(|&code| code != 32_767);
        Some(Place { system, corner, steps })
    }

    fn at(&self, row: f64, column: f64) -> [f64; 2] {
        [0, 1].map(|axis| self.corner[axis] + column * self.steps[0][axis] + row * self.steps[1][axis])
    }

    /// Whether the pixels of two images cover the same ground. `repeat` and `other_repeat` say how many pixels of a common
    /// grid one of their pixels is long, and `side` how many of them the images are wide. A tenth of a pixel of that grid
    /// is allowed for, because writers round.
    pub(crate) fn is_that_of(&self, repeat: u64, other: &Place, other_repeat: u64, side: u64) -> bool {
        if self.system.zip(other.system).is_some_and(|(one, two)| one != two) {
            return false;
        }
        let side = side as f64;
        let pixel = self.steps[0][0].hypot(self.steps[0][1]) / repeat as f64;
        [(0., 0.), (0., side), (side, 0.)].iter().all(|(row, column)| {
            let one = self.at(row / repeat as f64, column / repeat as f64);
            let two = other.at(row / other_repeat as f64, column / other_repeat as f64);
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

/// Reads numbers from the start of a file, which may be cut off or wrong.
struct Header<'a>(&'a [u8]);

/// One entry of a directory: the tag, and where its values are.
struct Entry {
    tag: u64,
    size: u64,
    count: u64,
    start: u64,
}

impl Header<'_> {
    fn bytes(&self, at: u64, bytes: u64) -> Result<&[u8]> {
        let range = usize::try_from(at).ok().zip(usize::try_from(at.saturating_add(bytes)).ok());
        range.and_then(|(from, to)| self.0.get(from..to)).ok_or_else(|| {
            let held = self.0.len();
            if (held as u64) < HEADER_BYTES {
                Error::data(format!("the file ends after {held} bytes, and its header points to byte {at}"))
            } else {
                Error::unsupported(format!("a header that needs byte {at}, beyond the first {held} of the file"))
            }
        })
    }

    fn number(&self, at: u64, bytes: u64) -> Result<u64> {
        Ok(self.bytes(at, bytes)?.iter().rev().fold(0, |number, byte| number << 8 | *byte as u64))
    }

    /// The entries of the directory at `at` whose values are text, unsigned integers or doubles, and the place of the
    /// next directory, which is 0 after the last. No tag that is looked at here has values of another type.
    fn directory(&self, at: u64) -> Result<(Vec<Entry>, u64)> {
        let (count, mut entries) = (self.number(at, 2)?, vec![]);
        for entry in (0..count).map(|number| at + 2 + 12 * number) {
            let size = match self.number(entry + 2, 2)? {
                1 | 2 => 1,
                3 => 2,
                4 => 4,
                12 | 16 => 8,
                _ => continue,
            };
            let (tag, count) = (self.number(entry, 2)?, self.number(entry + 4, 4)?);
            let start = if count * size <= 4 { entry + 8 } else { self.number(entry + 8, 4)? };
            entries.push(Entry { tag, size, count, start });
        }
        Ok((entries, self.number(at + 2 + 12 * count, 4)?))
    }

    fn value(&self, entry: &Entry, at: u64) -> Result<u64> {
        self.number(entry.start + at * entry.size, entry.size)
    }

    fn values(&self, entry: &Entry) -> Result<Vec<u64>> {
        (0..entry.count).map(|at| self.value(entry, at)).collect()
    }

    fn doubles(&self, entry: &Entry) -> Result<Vec<f64>> {
        Ok(self.values(entry)?.into_iter().map(f64::from_bits).collect())
    }
}

impl Image {
    /// Reads the header of a file from its first [`HEADER_BYTES`], or all of a shorter one.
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
        let mut image = Image {
            width: 0,
            height: 0,
            tile: 0,
            value_type: ValueType::UInt8,
            nodata: None,
            differences: false,
            place: None,
            offsets: vec![],
            sizes: vec![],
        };
        let (mut bits, mut format, mut compression, mut predictor, mut samples, mut tile_height) = (1, 1, 1, 1, 1, 0);
        let mut nodata = None;
        let (mut scale, mut tie, mut matrix, mut keys) = (vec![], vec![], vec![], vec![]);
        let (entries, mut next) = head.directory(head.number(4, 4)?)?;
        for entry in &entries {
            let first = || head.value(entry, 0);
            match entry.tag {
                256 => image.width = first()?,
                257 => image.height = first()?,
                258 => bits = first()?,
                259 => compression = first()?,
                277 => samples = first()?,
                317 => predictor = first()?,
                322 => image.tile = first()?,
                323 => tile_height = first()?,
                324 => image.offsets = head.values(entry)?,
                325 => image.sizes = head.values(entry)?,
                339 => format = first()?,
                33550 => scale = head.doubles(entry)?,
                33922 => tie = head.doubles(entry)?,
                34264 => matrix = head.doubles(entry)?,
                34735 => keys = head.values(entry)?,
                // GDAL_NODATA: the number as text that ends with a zero byte.
                42113 => nodata = Some(head.bytes(entry.start, entry.count)?),
                _ => {}
            }
        }
        image.place = Place::new(&scale, &tie, &matrix, &keys);
        let refuse = |what: String| Err(Error::unsupported(what));
        if image.tile == 0 {
            return refuse("an image in strips; it must be tiled".into());
        }
        if tile_height != image.tile {
            return refuse(format!("tiles of {tile_height} x {} pixels; they must be square", image.tile));
        }
        if samples != 1 {
            return refuse(format!("{samples} samples per pixel; only 1 can be read"));
        }
        // 8 is the number of the standard, 32946 an older one for the same.
        if !matches!(compression, 8 | 32946) {
            let name = match compression {
                1 => "none",
                5 => "LZW",
                6 | 7 => "JPEG",
                32773 => "PackBits",
                34887 => "LERC",
                34925 => "LZMA",
                50000 => "Zstandard",
                50001 => "WebP",
                50002 => "JPEG XL",
                _ => "unknown",
            };
            return refuse(format!("TIFF compression {compression} ({name}); only deflate can be read"));
        }
        image.differences = match predictor {
            1 => false,
            2 => true,
            _ => return refuse(format!("TIFF predictor {predictor}; only 1 and 2 can be read")),
        };
        image.value_type = match (format, bits) {
            (1, 8) => ValueType::UInt8,
            (1, 16) => ValueType::UInt16,
            _ => {
                let kind = ["unsigned integers", "integers", "floats"].get((format as usize).wrapping_sub(1));
                let kind = kind.copied().unwrap_or("samples of an unknown type");
                return refuse(format!("pixels that are {kind} of {bits} bits; only uint8 and uint16 can be read"));
            }
        };
        // The other directories are overviews, which nobody needs, or a mask, without which missing pixels would
        // count as values. One bit of tag 254 says which. No file has more than a few dozen overviews, but a damaged
        // one can lead in a circle.
        for _ in 0..64 {
            if next == 0 {
                break;
            }
            let (entries, after) = head.directory(next)?;
            if let Some(kind) = entries.iter().find(|entry| entry.tag == 254)
                && head.value(kind, 0)? & 4 != 0
            {
                return refuse("a mask stored beside the image; only a nodata value can mark missing pixels".into());
            }
            next = after;
        }
        let tiles = image.width.div_ceil(image.tile) * image.height.div_ceil(image.tile);
        if image.offsets.len() as u64 != tiles || image.sizes.len() as u64 != tiles {
            return Err(Error::data(format!("{} tiles in the index, {tiles} in the image", image.offsets.len())));
        }
        if let Some(text) = nodata {
            image.nodata = parse_nodata(text, image.value_type)?;
        }
        Ok(image)
    }

    /// The bytes of the tile that holds this pixel.
    pub(crate) fn tile_at(&self, row: u64, column: u64) -> Result<Range<u64>> {
        let at = (row / self.tile * self.width.div_ceil(self.tile) + column / self.tile) as usize;
        match (self.offsets[at], self.sizes[at]) {
            (_, 0) => Err(Error::unsupported("tiles that were never written")),
            (offset, size) => Ok(offset..offset.saturating_add(size)),
        }
    }
}

/// A nodata value that no pixel can have, such as -9999 or nan in an image of uint16, marks none, as in GDAL.
fn parse_nodata(text: &[u8], value_type: ValueType) -> Result<Option<u16>> {
    let text = String::from_utf8_lossy(text);
    let text = text.trim_end_matches('\0').trim();
    let value: f64 = text.parse().map_err(|_| Error::data(format!("the nodata value {text:?} is no number")))?;
    let largest = if value_type == ValueType::UInt8 { u8::MAX as f64 } else { u16::MAX as f64 };
    Ok((value.fract() == 0. && (0. ..=largest).contains(&value)).then_some(value as u16))
}

pub(crate) fn inflate(inflater: &mut libdeflater::Decompressor, from: &[u8], to: &mut [u8]) -> Result<()> {
    match inflater.zlib_decompress(from, to) {
        Ok(bytes) if bytes == to.len() => Ok(()),
        Ok(bytes) => Err(Error::data(format!("a tile has {bytes} bytes in place of {}", to.len()))),
        Err(error) => Err(Error::data(format!("a tile cannot be inflated: {error}"))),
    }
}

/// Turns the differences of predictor 2 into values.
pub(crate) fn undo_differences<T: Copy + Default>(cells: &mut [T], width: usize, add: impl Fn(T, T) -> T) {
    for row in cells.chunks_exact_mut(width) {
        row.iter_mut().fold(T::default(), |left, cell| {
            *cell = add(left, *cell);
            *cell
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nautilus_core::ErrorKind;

    /// Written by GDAL's COG driver: uint16, deflate with predictor 2, nodata 0, two overviews.
    const RED: &[u8] = include_bytes!("../tests/data/0-red.tif");

    /// The file with other values in one tag of its directory number `number`.
    fn with(number: usize, tag: u16, value: u32) -> Vec<u8> {
        let mut file = RED.to_vec();
        let at = |file: &[u8], at: usize| u32::from_le_bytes(file[at..at + 4].try_into().unwrap()) as usize;
        let entries =
            |file: &[u8], directory: usize| u16::from_le_bytes([file[directory], file[directory + 1]]) as usize;
        let mut directory = at(&file, 4);
        for _ in 0..number {
            directory = at(&file, directory + 2 + 12 * entries(&file, directory));
        }
        let mut places = (0..entries(&file, directory)).map(|entry| directory + 2 + 12 * entry);
        let place = places.find(|&place| file[place..place + 2] == tag.to_le_bytes()).unwrap();
        // As one number of 32 bits.
        file[place + 2..place + 8].copy_from_slice(&[4, 0, 1, 0, 0, 0]);
        file[place + 8..place + 12].copy_from_slice(&value.to_le_bytes());
        file
    }

    #[test]
    fn what_cannot_be_read_is_refused_by_name() {
        let refused = |file: &[u8]| {
            let error = Image::parse(file).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
            error.message
        };
        for (number, name) in [(1, "none"), (5, "LZW"), (7, "JPEG"), (34887, "LERC"), (50000, "Zstandard")] {
            assert!(refused(&with(0, 259, number)).contains(&format!("compression {number} ({name})")));
        }
        assert!(refused(&with(0, 317, 3)).contains("predictor 3"));
        assert!(refused(&with(0, 339, 3)).contains("floats of 16 bits"));
        assert!(refused(&with(0, 339, 2)).contains("integers of 16 bits"));
        assert!(refused(&with(0, 258, 12)).contains("unsigned integers of 12 bits"));
        assert!(refused(&with(0, 277, 3)).contains("3 samples per pixel"));
        assert!(refused(&with(0, 323, 32)).contains("tiles of 32 x 64"));
        assert!(refused(&with(0, 322, 0)).contains("strips"));
        assert!(refused(&with(1, 254, 4)).contains("a mask"));
        assert!(refused(b"II+\0\x08\0\0\0").contains("BigTIFF"));
        assert!(refused(b"MM\0*\0\0\0\x08").contains("big-endian"));
        let mut far = [b"II*\0", &70_000u32.to_le_bytes()[..]].concat();
        far.resize(HEADER_BYTES as usize, 0);
        assert!(refused(&far).contains("byte 70000, beyond the first 65536"));
    }

    #[test]
    fn nodata_marks_only_what_a_pixel_can_be() {
        let parse = |text: &str, value_type| parse_nodata(text.as_bytes(), value_type).unwrap();
        assert_eq!(parse("0\0", ValueType::UInt8), Some(0));
        assert_eq!(parse("255.0\0", ValueType::UInt8), Some(255));
        assert_eq!(parse("65535", ValueType::UInt16), Some(65_535));
        for (text, value_type) in [
            ("256", ValueType::UInt8),
            ("-9999", ValueType::UInt16),
            ("nan", ValueType::UInt16),
            ("0.5", ValueType::UInt8),
        ] {
            assert_eq!(parse(text, value_type), None, "{text}");
        }
        assert!(parse_nodata(b"none\0", ValueType::UInt8).is_err());
    }

    #[test]
    fn a_place_comes_from_the_tags_of_geotiff() {
        let (scale, tie) = ([10., 20., 0.], [2., 1., 0., 500., 800., 0.]);
        let key = |id, value| [id, 0, 1, value];
        let keys = |list: &[[u64; 4]]| [&[[1, 1, 0, list.len() as u64]], list].concat().concat();
        let area = Place::new(&scale, &tie, &[], &keys(&[key(1025, 1), key(3072, 32613)])).unwrap();
        // The tie point is the corner of the pixel in row 1 and column 2.
        assert_eq!((area.corner, area.at(1., 2.), area.system), ([480., 820.], [500., 800.], Some(32613)));
        let point = Place::new(&scale, &tie, &[], &keys(&[key(1025, 2), key(2048, 4326), key(3072, 32767)])).unwrap();
        assert_eq!((point.corner, point.system), ([475., 830.], None));
        let matrix = [10., 0., 0., 480., 0., -20., 0., 820., 0., 0., 0., 0., 0., 0., 0., 1.];
        let same = Place::new(&[], &[], &matrix, &[]).unwrap();
        assert!(same.is_that_of(1, &area, 1, 1000) && !same.is_that_of(1, &point, 1, 1000));
        // Control points without a scale, or nothing at all.
        assert!(
            Place::new(&[], &tie, &[], &keys(&[key(3072, 32613)])).is_none()
                && Place::new(&[], &[], &[], &[]).is_none()
        );
    }

    #[test]
    fn a_damaged_header_is_an_error_and_never_a_panic() {
        for end in 0..2000 {
            let _ = Image::parse(&RED[..end]);
        }
        assert_eq!(Image::parse(&RED[..100]).unwrap_err().kind, ErrorKind::Data);
        for (at, value) in (0..2000).flat_map(|at| [0, 1, 127, 255].map(|value| (at, value))) {
            let mut file = RED.to_vec();
            file[at] = value;
            let _ = Image::parse(&file);
        }
    }
}
