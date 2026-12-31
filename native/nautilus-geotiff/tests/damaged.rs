//! Files with wrong bytes in them. Whatever they hold, the answer is an error or pixels: never a panic, a read without
//! end, or an amount of memory that ends the process.

mod common;

use common::{Memory, Random, all_of, data, open, read, samples, splits, table, wanted};
use nautilus_core::{ErrorKind, Result};

const IMAGE: [u64; 2] = [26, 40];

/// The images of the test data of this size, each with the samples of a pixel.
const KINDS: [(&str, usize); 17] = [
    ("uncompressed", 1),
    ("lzw", 1),
    ("zstd", 1),
    ("int16", 1),
    ("float32", 1),
    ("bigtiff", 1),
    ("big-endian", 1),
    ("big-endian-plain", 1),
    ("big-endian-float64", 1),
    ("chunky", 3),
    ("chunky-predictor", 3),
    ("planar", 3),
    ("planar-predictor", 3),
    ("strips", 1),
    ("strips-planar", 3),
    ("bits", 1),
    ("jpeg", 1),
];

fn file(name: &str) -> Vec<u8> {
    std::fs::read(data(&format!("{name}.tif"))).unwrap()
}

/// Reads all pixels of a file.
fn read_all(file: Vec<u8>, count: usize) -> Result<()> {
    let items = table(&[("image", vec!["a.tif".into()])]);
    read(&Memory::new([("a.tif", file)]), &items, &samples(count), all_of(IMAGE)).map(drop)
}

/// Where the tiles of a file are.
fn tiles(file: &[u8], count: usize) -> Vec<std::ops::Range<usize>> {
    let (items, bands) = (table(&[("image", vec!["a.tif".into()])]), samples(count));
    let stack = open(&Memory::new([("a.tif", file.to_vec())]), &items, &bands, all_of(IMAGE)).unwrap();
    let splits = splits(&stack, &wanted(&bands));
    let ranges = splits.iter().flat_map(|split| &split.reads).map(|read| read.range.clone().unwrap());
    ranges.map(|range| range.start as usize..range.end as usize).collect()
}

/// A tile beyond the end of the file must not pass for one that was never written.
#[test]
fn a_file_that_is_cut_short_is_an_error() {
    for (name, count) in KINDS {
        let whole = file(name);
        let end = tiles(&whole, count).iter().map(|tile| tile.end).max().unwrap();
        for length in (0..end).step_by(11).chain([end - 1]) {
            let error = read_all(whole[..length].to_vec(), count);
            let error = error.expect_err(&format!("{name} with {length} of its {end} bytes"));
            assert_eq!(error.kind, ErrorKind::Data, "{name} with {length} bytes: {error}");
        }
    }
}

#[test]
fn wrong_bytes_anywhere_do_no_harm() {
    let mut random = Random(17);
    for (name, count) in KINDS {
        let (whole, mut errors) = (file(name), 0);
        for case in 0..400 {
            let mut damaged = whole.clone();
            // In every other case in the header, which these files have at the front.
            let end = if case % 2 == 0 { whole.len().min(400) } else { whole.len() };
            for _ in 0..1 + random.below(3) {
                damaged[random.below(end as u64) as usize] = random.below(256) as u8;
            }
            errors += read_all(damaged, count).is_err() as usize;
        }
        assert!(errors > 20, "{name}: {errors} errors");
    }
}

/// Deflate has a sum of the bytes at the end of each tile.
#[test]
fn a_wrong_byte_in_a_tile_of_deflate_is_an_error() {
    let mut damaged = file("chunky");
    let tile = tiles(&damaged, 3).swap_remove(2);
    damaged[(tile.start + tile.end) / 2] ^= 1;
    let error = read_all(damaged, 3).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Data);
    assert!(error.message.starts_with("a.tif: ") && error.message.contains("a tile "), "{error}");
}

/// The place in a little-endian BigTIFF of the entry of a tag in the first directory.
fn entry(file: &[u8], tag: u16) -> usize {
    let first = number(file, 8);
    let mut entries = (0..number(file, first)).map(|at| first + 8 + 20 * at);
    entries.find(|&at| file[at..at + 2] == tag.to_le_bytes()).unwrap()
}

fn number(file: &[u8], at: usize) -> usize {
    u64::from_le_bytes(file[at..at + 8].try_into().unwrap()) as usize
}

/// The numbers of a BigTIFF have 64 bits, which is more than a file, the memory and a sum can hold.
#[test]
fn numbers_that_no_file_can_have_are_an_error() {
    let whole = file("bigtiff");
    let (directory, offsets) = (number(&whole, 8), entry(&whole, 324));
    let first_offset = number(&whole, offsets + 12);
    for (what, at) in [
        ("the place of the directory", 8),
        ("the tags of the directory", directory),
        ("the number of the tiles", offsets + 4),
        ("the place of the list of the tiles", offsets + 12),
        ("the place of a tile", first_offset),
    ] {
        for value in [1 << 33, 1 << 40, 1 << 50, u64::MAX / 16, u64::MAX - 4, u64::MAX] {
            let mut damaged = whole.clone();
            damaged[at..at + 8].copy_from_slice(&value.to_le_bytes());
            let error = read_all(damaged, 1).expect_err(&format!("{what} is {value}"));
            assert_eq!(error.kind, ErrorKind::Data, "{what} is {value}: {error}");
        }
    }
}
