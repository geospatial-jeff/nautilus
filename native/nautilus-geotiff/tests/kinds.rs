//! One small image for each way to store pixels, against what rasterio reads. `data/make.py` made both.

mod common;

use std::collections::BTreeSet;

use common::{
    Files, Random, address, all_of, assert_equal, band, expected, open, read, samples, splits, table, wanted,
};
use nautilus_core::ValueType::{self, *};
use nautilus_core::plan::{ImageBand, Literal};
use nautilus_core::{Source, Split};

const IMAGE: [u64; 2] = [26, 40];

/// The images, each with the type of its pixels, how many samples a pixel has, and whether some are missing.
const KINDS: [(&str, ValueType, usize, bool); 18] = [
    ("uncompressed", Int8, 1, false),
    ("lzw", UInt16, 1, false),
    ("zstd", Int32, 1, false),
    ("int16", Int16, 1, true),
    ("float32", Float32, 1, true),
    ("bigtiff", UInt64, 1, false),
    ("big-endian", UInt32, 1, false),
    ("big-endian-plain", Int64, 1, false),
    ("big-endian-float64", Float64, 1, true),
    ("chunky", UInt16, 3, false),
    ("chunky-predictor", UInt16, 3, true),
    ("planar", UInt16, 3, false),
    ("planar-predictor", UInt16, 3, true),
    ("strips", UInt8, 1, true),
    ("strips-planar", UInt16, 3, false),
    ("bits", Bool, 1, false),
    ("sparse", UInt16, 1, true),
    ("sparse-zero", UInt16, 1, false),
];

#[test]
fn every_way_to_store_pixels_gives_what_rasterio_reads() {
    let mut random = Random(3);
    for (name, value_type, count, has_missing) in KINDS {
        let images = expected(name, IMAGE, value_type.size());
        assert_eq!(images.len(), count, "{name}");
        assert_eq!(images[0].valid.contains(&false), has_missing, "{name}");
        let (items, bands) = (table(&[("image", vec![address(name)])]), samples(count));
        let stack = open(&Files, &items, &bands, all_of(IMAGE)).unwrap();
        for column in &stack.schema().columns {
            assert_eq!(column.data_type, value_type.arrow(), "{name}");
        }
        let windows = (0..10).map(|_| random.window(IMAGE));
        for window in windows.chain([all_of(IMAGE)]) {
            let found = read(&Files, &items, &bands, window).unwrap_or_else(|error| panic!("{name}: {error}"));
            for (sample, (found, image)) in found.iter().zip(&images).enumerate() {
                assert_equal(
                    &found[0],
                    &image.cut(IMAGE[1], 1, window),
                    &format!("{name}, sample {sample}, {window:?}"),
                );
            }
        }
    }
}

/// JPEG leaves it to the decoder how it rounds.
#[test]
fn a_jpeg_is_nearly_what_rasterio_reads() {
    let image = expected("jpeg", IMAGE, 1).remove(0);
    let items = table(&[("image", vec![address("jpeg")])]);
    let found = read(&Files, &items, &samples(1), all_of(IMAGE)).unwrap().remove(0).remove(0);
    let differs = found.values.iter().zip(&image.values).map(|(one, two)| one.abs_diff(*two)).max();
    assert!(differs <= Some(2), "{differs:?}");
    assert!(!found.valid.contains(&false));
}

/// The tiles of the first two bands end at different pixels. The third also has pixels three times as long, of which
/// the last ones reach beyond the image.
#[test]
fn a_block_is_the_smallest_ground_of_whole_tiles_in_every_band() {
    let images = [("lzw", 1, 2), ("int16", 1, 2), ("thirds", 3, 1)].map(|(name, repeat, bytes)| {
        let size = IMAGE.map(|side| side.div_ceil(repeat));
        (name, repeat, size[1], expected(name, size, bytes).remove(0))
    });
    let items = table(&images.each_ref().map(|(name, ..)| (*name, vec![address(name)])));
    let bands = images.each_ref().map(|(name, ..)| band(name));
    for (count, block, reads) in [(2, [48, 32], vec![4 + 1, 2 + 1]), (3, [48, 96], vec![6 + 2 + 1])] {
        let (bands, mut random) = (&bands[..count], Random(5));
        let stack = open(&Files, &items, bands, all_of(IMAGE)).unwrap();
        assert_eq!(stack.block(), block);
        let splits = splits(&stack, &wanted(bands));
        assert_eq!(splits.iter().map(|split| split.reads.len()).collect::<Vec<_>>(), reads);
        for window in (0..30).map(|_| random.window(IMAGE)).chain([all_of(IMAGE)]) {
            let found = read(&Files, &items, bands, window).unwrap();
            for (found, (name, repeat, width, image)) in found.iter().zip(&images) {
                assert_equal(&found[0], &image.cut(*width, *repeat, window), &format!("{name}, {window:?}"));
            }
        }
    }
}

/// A strip can be a single row, and a block of one strip would be a request for each.
#[test]
fn a_block_of_strips_is_many_of_them() {
    let items = table(&[("image", vec![address("strips-planar")])]);
    let stack = open(&Files, &items, &samples(3), all_of(IMAGE)).unwrap();
    let [rows, columns] = stack.block();
    assert!(rows % 7 == 0 && columns == 40 && rows * columns > 200_000, "{rows} x {columns}");
    let splits = splits(&stack, &wanted(&samples(3)));
    // 26 rows are 4 strips in each plane.
    assert_eq!(splits.iter().map(|split| split.reads.len()).collect::<Vec<_>>(), [3 * 4]);
}

#[test]
fn a_tile_is_read_once_for_all_bands_that_are_in_it() {
    let ranges = |splits: &[Split]| {
        let reads: Vec<_> = splits.iter().flat_map(|split| &split.reads).collect();
        let different: BTreeSet<_> = reads.iter().map(|read| read.range.clone().unwrap().start).collect();
        assert_eq!(different.len(), reads.len(), "a range is read twice");
        reads.len()
    };
    for (name, of_one, of_two) in [("chunky", 6, 6), ("planar", 6, 12)] {
        let items = table(&[("image", vec![address(name)])]);
        let bands = samples(3);
        let stack = open(&Files, &items, &bands, all_of(IMAGE)).unwrap();
        let reads = |bands: &[ImageBand]| ranges(&splits(&stack, &wanted(bands)));
        assert_eq!((reads(&bands[1..2]), reads(&bands[1..])), (of_one, of_two), "{name}");
        // The order of the bands is that in which they are asked for, whatever that of the reads is.
        let turned: Vec<_> = bands.iter().rev().cloned().collect();
        let (found, images) = (read(&Files, &items, &turned, all_of(IMAGE)).unwrap(), expected(name, IMAGE, 2));
        for (found, image) in found.iter().zip(images.iter().rev()) {
            assert_equal(&found[0], image, name);
        }
    }
}

#[test]
fn a_tile_that_was_never_written_needs_no_bytes() {
    for name in ["sparse", "sparse-zero"] {
        let items = table(&[("image", vec![address(name)])]);
        let stack = open(&Files, &items, &samples(1), all_of(IMAGE)).unwrap();
        let splits = splits(&stack, &wanted(&samples(1)));
        let empty = splits.iter().filter(|split| split.reads.iter().all(|read| read.size == 0));
        assert_eq!(empty.map(|split| split.blocks[0]).collect::<Vec<_>>(), [1], "{name}");
    }
}

/// Pixels of one bit are the numbers 0 and 1 to whoever writes the file or the plan, though they arrive as bools.
#[test]
fn a_pixel_of_one_bit_can_be_missing() {
    let mut image = expected("bits", IMAGE, 1).remove(0);
    image.valid.iter_mut().zip(&image.values).for_each(|(valid, value)| *valid = *value != 0);
    assert!(image.valid.contains(&false) && image.valid.contains(&true));
    let items = table(&[("image", vec![address("bits")])]);
    let bands = [ImageBand { missing: Some(Literal::Int(0)), ..samples(1).remove(0) }];
    let found = read(&Files, &items, &bands, all_of(IMAGE)).unwrap();
    assert_equal(&found[0][0], &image, "0 is missing");
}
