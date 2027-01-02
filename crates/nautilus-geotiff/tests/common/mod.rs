//! Images on disk and in memory, what `data/make.py` says that rasterio reads from them, and the pixels that a stack
//! gives.

#![allow(dead_code)] // each test file compiles this module for itself

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use arrow::array::{ArrayRef, RecordBatch, StringArray};
use bytes::Bytes;
use nautilus_core::plan::{ImageBand, Window};
use nautilus_core::{Chunk, Column, Error, Fetch, ReadRange, Result, Source, Split, Wanted};
use nautilus_geotiff::Stack;

/// Reads local files.
pub struct Files;

impl Fetch for Files {
    fn read(&self, reads: &[ReadRange]) -> Result<Vec<Bytes>> {
        use std::os::unix::fs::FileExt;
        let read = |read: &ReadRange| {
            let (file, range) = (std::fs::File::open(&*read.object)?, read.range.clone().unwrap());
            let end = range.end.min(file.metadata()?.len());
            let mut bytes = vec![0; end.saturating_sub(range.start) as usize];
            file.read_exact_at(&mut bytes, range.start)?;
            Ok(bytes.into())
        };
        reads.iter().map(read).collect()
    }
    fn list(&self, _: &str) -> Result<Vec<(String, u64)>> {
        Err(Error::unsupported("listing"))
    }
}

/// Files in memory. It notes what is read, and panics when a header takes more rounds than any sound one needs.
#[derive(Default)]
pub struct Memory {
    pub files: HashMap<String, Bytes>,
    /// What each call has asked for.
    pub calls: Mutex<Vec<Vec<ReadRange>>>,
}

impl Memory {
    pub fn new<T: Into<Bytes>>(files: impl IntoIterator<Item = (&'static str, T)>) -> Memory {
        let files = files.into_iter().map(|(name, bytes)| (name.to_string(), bytes.into()));
        Memory { files: files.collect(), calls: Mutex::default() }
    }

    /// The names that each call has asked for since the last time.
    pub fn take_calls(&self) -> Vec<Vec<String>> {
        let calls = std::mem::take(&mut *self.calls.lock().unwrap());
        calls.iter().map(|reads| reads.iter().map(|read| read.object.to_string()).collect()).collect()
    }
}

impl Fetch for Memory {
    fn read(&self, reads: &[ReadRange]) -> Result<Vec<Bytes>> {
        let mut calls = self.calls.lock().unwrap();
        calls.push(reads.to_vec());
        assert!(calls.len() < 1000, "the reads have no end");
        let read = |read: &ReadRange| {
            let (file, range) = (&self.files[&*read.object], read.range.clone().unwrap());
            let [start, end] = [range.start, range.end].map(|at| at.min(file.len() as u64) as usize);
            file.slice(start..end)
        };
        Ok(reads.iter().map(read).collect())
    }
    fn list(&self, _: &str) -> Result<Vec<(String, u64)>> {
        Err(Error::unsupported("listing"))
    }
}

/// Numbers that look random and are the same in every run.
pub struct Random(pub u64);

impl Random {
    pub fn below(&mut self, end: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % end
    }
    /// A window of at least one pixel within `size` pixels.
    pub fn window(&mut self, size: [u64; 2]) -> Window {
        let [(row, height), (column, width)] = size.map(|size| {
            let first = self.below(size);
            (first, 1 + self.below(size - first))
        });
        Window { row, column, height, width }
    }
}

/// The window of all pixels of an image.
pub fn all_of(size: [u64; 2]) -> Window {
    Window { row: 0, column: 0, height: size[0], width: size[1] }
}

pub fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}

/// The address of an image of the test data.
pub fn address(name: &str) -> String {
    data(&format!("{name}.tif")).to_str().unwrap().to_string()
}

/// A row for each item, with one column of addresses for each name.
pub fn table(addresses: &[(&str, Vec<String>)]) -> RecordBatch {
    let column = |(name, values): &(&str, Vec<String>)| {
        (name.to_string(), Arc::new(StringArray::from(values.clone())) as ArrayRef)
    };
    RecordBatch::try_from_iter(addresses.iter().map(column)).unwrap()
}

/// A band that is the first sample of the images in the column of its name.
pub fn band(name: &str) -> ImageBand {
    ImageBand { name: name.into(), image: name.into(), sample: 1, missing: None }
}

/// The first `count` samples of the images in the column `image`, as bands of the names `1`, `2` and so on.
pub fn samples(count: usize) -> Vec<ImageBand> {
    let sample = |sample: u16| ImageBand { name: sample.to_string(), image: "image".into(), sample, missing: None };
    (1..=count as u16).map(sample).collect()
}

/// All of these bands.
pub fn wanted(bands: &[ImageBand]) -> Wanted {
    Wanted { columns: bands.iter().map(|band| band.name.clone()).collect(), ..Wanted::default() }
}

/// The pixels of a band, and which of them are there.
#[derive(Clone, Debug)]
pub struct Pixels {
    /// The bytes of each, as the lowest of a number.
    pub values: Vec<u64>,
    pub valid: Vec<bool>,
}

impl Pixels {
    /// `values` has the pixels one after the other, little-endian and of `bytes` bytes each, and `valid` one byte for
    /// each of them.
    pub fn new(values: &[u8], bytes: usize, valid: &[u8]) -> Pixels {
        let value = |value: &[u8]| value.iter().rev().fold(0, |all, &byte| all << 8 | byte as u64);
        Pixels {
            values: values.chunks_exact(bytes).map(value).collect(),
            valid: valid.iter().map(|&byte| byte != 0).collect(),
        }
    }

    /// The pixels of a window, if these are an image that is `width` wide. One of its pixels covers `repeat` rows and
    /// columns of the grid that the window counts.
    pub fn cut(&self, width: u64, repeat: u64, window: Window) -> Pixels {
        let rows = window.row..window.row + window.height;
        let places =
            rows.flat_map(|row| (window.column..window.column + window.width).map(move |column| (row, column)));
        let places: Vec<_> = places.map(|(row, column)| (row / repeat * width + column / repeat) as usize).collect();
        Pixels {
            values: places.iter().map(|&at| self.values[at]).collect(),
            valid: places.iter().map(|&at| self.valid[at]).collect(),
        }
    }

    /// A pixel, `None` for a missing one: nobody may look at its value.
    pub fn at(&self, place: usize) -> Option<u64> {
        self.valid[place].then_some(self.values[place])
    }
}

/// What rasterio reads of each band of an image of the test data. It has `size` rows and columns, and a value has
/// `bytes` bytes.
pub fn expected(name: &str, size: [u64; 2], bytes: usize) -> Vec<Pixels> {
    let packed = std::fs::read(data(&format!("{name}.bin"))).unwrap();
    let mut all = vec![0; 1 << 20];
    let found = libdeflater::Decompressor::new().zlib_decompress(&packed, &mut all).unwrap();
    let cells = (size[0] * size[1]) as usize;
    let bands = found / (cells * (bytes + 1));
    assert!(bands > 0 && bands * cells * (bytes + 1) == found, "{name}: {found} bytes");
    let (values, valid) = all[..found].split_at(bands * cells * bytes);
    values.chunks_exact(cells * bytes).zip(valid.chunks_exact(cells)).map(|(v, m)| Pixels::new(v, bytes, m)).collect()
}

/// The values of a column as they are stored, one for each `repeat` cells.
fn stored(column: &Column<'_>) -> Pixels {
    let valid = column.valid.as_ref().map_or(vec![1; column.values.len()], |valid| valid.to_vec());
    Pixels::new(column.values.as_bytes(), column.values.value_type().size(), &valid)
}

/// Opens all items, as the only process of a run does.
pub fn open(fetch: &dyn Fetch, items: &RecordBatch, bands: &[ImageBand], window: Window) -> Result<Stack> {
    let mut stack = Stack::open(fetch, items, bands, Some(window))?;
    stack.load(fetch, &(0..items.num_rows() as u32).collect::<Vec<_>>())?;
    Ok(stack)
}

/// The splits of all blocks of all items.
pub fn splits(stack: &Stack, wanted: &Wanted) -> Vec<Split> {
    stack.splits(wanted, &stack.outline(wanted).unwrap()).unwrap()
}

/// All pixels of the window, per band and item, put together from the chunks. Checks that the chunks cover the window
/// once, that the buffers stay within what the decoder said, and that a mask is there only if something is missing.
pub fn read(fetch: &dyn Fetch, items: &RecordBatch, bands: &[ImageBand], window: Window) -> Result<Vec<Vec<Pixels>>> {
    let (stack, wanted) = (open(fetch, items, bands, window)?, wanted(bands));
    let (cells, width) = ((window.height * window.width) as usize, window.width as usize);
    let empty = Pixels { values: vec![0; cells], valid: vec![false; cells] };
    let mut found = vec![vec![empty; items.num_rows()]; bands.len()];
    let mut seen = vec![0; items.num_rows() * cells];
    let mut decoder = stack.decoder(&wanted)?;
    for split in splits(&stack, &wanted) {
        let bytes = fetch.read(&split.reads)?;
        let mut arrived = 0;
        let mut each = |chunk: &Chunk<'_>| {
            let origin = stack.grid().origin(chunk.item, chunk.block);
            assert_eq!(chunk.shape, stack.grid().shape(chunk.item, chunk.block));
            for (column, found) in chunk.columns.iter().zip(&mut found) {
                let (values, pixels) = (stored(column), &mut found[chunk.item as usize]);
                let stored_width = chunk.shape[1] / column.repeat[1];
                for cell in 0..chunk.shape.cells() {
                    let place = chunk.shape.place(cell);
                    let to = (origin[0] as usize + place[0] as usize) * width + origin[1] as usize + place[1] as usize;
                    let from = place[0] / column.repeat[0] * stored_width + place[1] / column.repeat[1];
                    pixels.values[to] = values.values[from as usize];
                    pixels.valid[to] = values.valid[from as usize];
                    seen[chunk.item as usize * cells + to] += 1;
                }
                let mask = column.valid.as_ref();
                assert!(mask.is_none_or(|valid| valid.contains(&0) && valid.len() == column.values.len()));
                arrived += column.values.bytes();
            }
            Ok(())
        };
        for index in 0..split.blocks.len() {
            decoder.decode(&split, index, &bytes[split.reads_of(index)], &mut each)?;
        }
        assert!(arrived <= split.decoded_bytes && split.decoded_bytes <= stack.decoder_bytes(&wanted));
    }
    assert!(seen.iter().all(|&times| times == bands.len()), "a pixel of the window arrives once for each band");
    Ok(found)
}

pub fn assert_equal(found: &Pixels, expected: &Pixels, what: &str) {
    assert_eq!(found.values.len(), expected.values.len());
    let differs = (0..found.values.len()).find(|&at| found.at(at) != expected.at(at));
    let differs = differs.map(|at| (at, found.at(at), expected.at(at)));
    assert_eq!(differs, None, "{what}: the first pixel that differs, as found and as expected");
}

/// The tags of a directory, each with the number of its type and its values: those of a double as its bits, those of a
/// text as its bytes.
pub type Tags = BTreeMap<u16, (u16, Vec<u64>)>;

/// Types of a tag.
pub const TEXT: u16 = 2;
pub const SHORT: u16 = 3;
pub const LONG: u16 = 4;
pub const DOUBLE: u16 = 12;

/// An image of uint16 in square tiles that were never written.
pub fn unwritten(size: [u64; 2], tile: u64) -> Tags {
    let tiles = (size[0].div_ceil(tile) * size[1].div_ceil(tile)) as usize;
    BTreeMap::from([
        (256, (LONG, vec![size[1]])),
        (257, (LONG, vec![size[0]])),
        (258, (SHORT, vec![16])),
        (259, (SHORT, vec![8])),
        (262, (SHORT, vec![1])),
        (277, (SHORT, vec![1])),
        (322, (LONG, vec![tile])),
        (323, (LONG, vec![tile])),
        (324, (LONG, vec![0; tiles])),
        (325, (LONG, vec![0; tiles])),
        (339, (SHORT, vec![1])),
    ])
}

/// A little-endian TIFF file of nothing but one directory, which begins `gap` bytes later than it could.
pub fn tiff(tags: &Tags, gap: usize) -> Vec<u8> {
    let long = |value: usize| (value as u32).to_le_bytes();
    let directory = 8 + gap;
    let values_at = directory + 2 + 12 * tags.len() + 4;
    let mut file = [&b"II*\0"[..], &long(directory), &vec![0; gap], &(tags.len() as u16).to_le_bytes()].concat();
    let mut after: Vec<u8> = vec![];
    for (tag, (kind, values)) in tags {
        let size = match *kind {
            TEXT => 1,
            SHORT => 2,
            LONG => 4,
            DOUBLE => 8,
            other => panic!("type {other}"),
        };
        let mut bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes().into_iter().take(size)).collect();
        if bytes.len() > 4 {
            let at = values_at + after.len();
            after.extend(bytes);
            bytes = long(at).to_vec();
        }
        bytes.resize(4, 0);
        file.extend([&tag.to_le_bytes()[..], &kind.to_le_bytes(), &long(values.len()), &bytes].concat());
    }
    file.extend([0; 4]);
    file.extend(after);
    file
}
