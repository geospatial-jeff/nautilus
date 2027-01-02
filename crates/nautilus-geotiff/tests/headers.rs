//! What is made of headers: how they are read, what they say of missing pixels and of the place of an image, and which
//! are refused. The tiles of these images were never written, so a file is nothing but its header.

mod common;

use common::{
    DOUBLE, Files, LONG, Memory, Pixels, SHORT, TEXT, Tags, address, all_of, assert_equal, band, read, samples, table,
    tiff, unwritten,
};
use nautilus_core::{Error, ErrorKind, Fetch, ReadRange, Result, Source};
use nautilus_geotiff::{FIRST_BYTES, Stack};

/// Opens images that are the items of one band, all pixels of them.
fn open(files: &Memory, size: [u64; 2], items: &[&str]) -> Result<Stack> {
    let items = table(&[("image", items.iter().map(|name| name.to_string()).collect())]);
    common::open(files, &items, &samples(1), all_of(size))
}

/// Opens one image of 32 x 32 pixels.
fn open_one(tags: &Tags) -> Result<Stack> {
    open(&Memory::new([("a.tif", tiff(tags, 0))]), [32; 2], &["a.tif"])
}

#[test]
fn what_the_first_read_lacks_is_read_in_one_more_round_for_all_images_of_the_items() {
    let (fine, coarse) = ([896; 2], [448; 2]);
    let long = tiff(&unwritten(fine, 16), 0);
    let short = tiff(&unwritten(coarse, 16), 0);
    assert!(short.len() < FIRST_BYTES as usize && FIRST_BYTES as usize * 3 / 2 < long.len());
    // Its header is short, but far from the beginning.
    let far = tiff(&unwritten(coarse, 16), 100_000);
    let files = Memory::new([("long", long.clone()), ("other", long), ("short", short), ("far", far)]);
    let column = |names: [&str; 3]| names.map(String::from).to_vec();
    let items = table(&[("fine", column(["long", "long", "other"])), ("coarse", column(["short", "far", "short"]))]);
    let rounds = || {
        let mut calls = files.take_calls();
        calls.iter_mut().for_each(|call| call.sort());
        calls
    };
    let mut stack = Stack::open(&files, &items, &["fine", "coarse"].map(band), Some(all_of(fine))).unwrap();
    assert_eq!(rounds(), [vec!["long", "short"], vec!["long"]], "the first item says what the images are like");
    stack.load(&files, &[1]).unwrap();
    assert_eq!(rounds(), [["far"], ["far"]], "an image that another item has too is not read again");
    stack.load(&files, &[0, 2]).unwrap();
    assert_eq!(rounds(), [["other"], ["other"]]);
}

#[test]
fn a_nodata_value_that_no_pixel_can_have_marks_none() {
    let with = |text: &str| {
        let mut tags = unwritten([32; 2], 16);
        tags.insert(42113, (TEXT, text.bytes().chain([0]).map(u64::from).collect()));
        tags
    };
    // A pixel that was never written has the nodata value, or 0 where the type has no such value.
    for (text, value) in [("7", None), (" 7.0 ", None), ("-9999", Some(0)), ("nan", Some(0)), ("0.5", Some(0))] {
        let files = Memory::new([("a.tif", tiff(&with(text), 0))]);
        let items = table(&[("image", vec!["a.tif".into()])]);
        let found = read(&files, &items, &samples(1), all_of([32; 2])).unwrap().remove(0).remove(0);
        let cells = 32 * 32;
        let expected = Pixels { values: vec![value.unwrap_or(7); cells], valid: vec![value.is_some(); cells] };
        assert_equal(&found, &expected, text);
    }
    let error = open_one(&with("none")).unwrap_err();
    assert_eq!((error.kind, &error.message[..]), (ErrorKind::Data, "a.tif: the nodata value \"none\" is no number"));
}

/// Pixels of `side` metres, the outer corner of the first at x and y, in the system of an EPSG code.
fn placed(size: [u64; 2], side: f64, [x, y]: [f64; 2], code: u64) -> Tags {
    let mut tags = unwritten(size, 16);
    tags.insert(33550, (DOUBLE, [side, side, 0.].map(f64::to_bits).to_vec()));
    tags.insert(33922, (DOUBLE, [0., 0., 0., x, y, 0.].map(f64::to_bits).to_vec()));
    tags.insert(34735, geo_keys(1, code));
    tags
}

/// The keys of GeoTIFF for a projected system. `raster` is 1 if a tie point is the corner of a pixel, 2 if its middle.
fn geo_keys(raster: u64, code: u64) -> (u16, Vec<u64>) {
    (SHORT, [[1, 1, 0, 3], [1024, 0, 1, 1], [1025, 0, 1, raster], [3072, 0, 1, code]].concat())
}

#[test]
fn images_of_other_places_are_refused() {
    let (size, corner) = ([32; 2], [500_000., 4_000_000.]);
    let [x, y] = corner;
    let first = placed(size, 10., corner, 32631);
    let with = |changes: &[(u16, (u16, Vec<u64>))]| {
        let mut tags = first.clone();
        tags.extend(changes.iter().cloned());
        tags
    };
    let doubles = |values: &[f64]| (DOUBLE, values.iter().map(|value| value.to_bits()).collect::<Vec<_>>());
    let tie = |column, row, x, y| (33922, doubles(&[column, row, 0., x, y, 0.]));
    let matrix = [10., 0., 0., x, 0., -10., 0., y, 0., 0., 0., 0., 0., 0., 0., 1.];
    let mut by_matrix = with(&[(34264, doubles(&matrix))]);
    by_matrix.retain(|tag, _| ![33550, 33922].contains(tag));
    let mut turned = by_matrix.clone();
    turned.insert(34264, doubles(&[0., 10., 0., x, 10., 0., 0., y, 0., 0., 0., 0., 0., 0., 0., 1.]));
    let cases = [
        (true, "it says the same", first.clone()),
        (true, "it says nothing", unwritten(size, 16)),
        (true, "a writer has rounded", placed(size, 10., [x + 0.5, y], 32631)),
        (true, "the system has no code", placed(size, 10., corner, 32767)),
        (true, "the tie point is another pixel", with(&[tie(2., 1., x + 20., y - 10.)])),
        (true, "it is the middle of a pixel", with(&[tie(0., 0., x + 5., y - 5.), (34735, geo_keys(2, 32631))])),
        (true, "it has a matrix", by_matrix),
        (false, "a pixel to the right", placed(size, 10., [x + 10., y], 32631)),
        (false, "half a pixel by its tie point", with(&[(34735, geo_keys(2, 32631))])),
        (false, "larger pixels", placed(size, 11., corner, 32631)),
        (false, "another system", placed(size, 10., corner, 32632)),
        (false, "rows for columns", turned),
    ];
    for (fits, what, tags) in cases {
        let files = Memory::new([("a.tif", tiff(&first, 0)), ("b.tif", tiff(&tags, 0))]);
        match open(&files, size, &["a.tif", "b.tif"]) {
            Ok(_) => assert!(fits, "{what}"),
            Err(error) => {
                assert!(!fits, "{what}: {error}");
                assert_eq!(error.kind, ErrorKind::Unsupported);
                assert!(error.message.starts_with("b.tif begins at x "), "{what}: {error}");
                assert!(error.message.contains("and a.tif at x 500000, y 4000000 in EPSG:32631"), "{what}: {error}");
            }
        }
    }

    // The bands of an item are compared by the ground, not by the numbers in their headers.
    let half = [16; 2];
    for (side, corner, fits) in [(20., corner, true), (20., [x + 10., y], false), (10., corner, false)] {
        let coarse = tiff(&placed(half, side, corner, 32631), 0);
        let files = Memory::new([("fine", tiff(&first, 0)), ("coarse", coarse)]);
        let items = table(&[("fine", vec!["fine".into()]), ("coarse", vec!["coarse".into()])]);
        let stack = Stack::open(&files, &items, &["fine", "coarse"].map(band), Some(all_of(size)));
        assert_eq!(stack.is_ok(), fits, "{side} at {corner:?}: {stack:?}");
    }
}

#[test]
fn what_cannot_be_decoded_is_refused_by_name() {
    /// Tags with their types and values, in place of those of a sound image.
    type Changes<'a> = &'a [(u16, u16, &'a [u64])];
    let refused = |changes: Changes<'_>| {
        let mut tags = unwritten([32; 2], 16);
        tags.extend(changes.iter().map(|(tag, kind, values)| (*tag, (*kind, values.to_vec()))));
        let error = open_one(&tags).unwrap_err();
        (error.kind, error.message)
    };
    let cases: [(Changes<'_>, &str); 9] = [
        (&[(258, SHORT, &[12])], "samples of type Uint with 12 bits"),
        (&[(339, SHORT, &[3])], "samples of type Float with 16 bits"),
        (&[(277, SHORT, &[2]), (258, SHORT, &[16, 8]), (339, SHORT, &[1, 1])], "samples of several types in one image"),
        (
            &[(277, SHORT, &[2]), (258, SHORT, &[16, 16]), (339, SHORT, &[1, 2])],
            "samples of several types in one image",
        ),
        (&[(259, SHORT, &[4])], "the compression Fax4"),
        (&[(259, SHORT, &[34887])], "the compression LERC"),
        (&[(259, SHORT, &[50001])], "the compression WebP"),
        (&[(259, SHORT, &[12345])], "the compression Unknown(12345)"),
        (&[(322, LONG, &[16384]), (323, LONG, &[8192])], "tiles of 8192 x 16384 pixels, more than 67108864"),
    ];
    for (changes, message) in cases {
        assert_eq!(refused(changes), (ErrorKind::Unsupported, format!("a.tif: {message}")));
    }
    let cases: [(Changes<'_>, &str); 2] = [
        (&[(324, LONG, &[0; 3])], "3 tiles in the index, 4 in each of 1 planes"),
        (&[(256, LONG, &[0])], "[32, 0] pixels in tiles of [16, 16]"),
    ];
    for (changes, message) in cases {
        assert_eq!(refused(changes), (ErrorKind::Data, format!("a.tif: {message}")));
    }

    let items = table(&[("image", vec![address("mask")])]);
    let error = Stack::open(&Files, &items, &samples(1), Some(all_of([16; 2]))).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert!(error.message.contains("mask.tif: a mask stored beside the image"), "{error}");
}

#[test]
fn what_is_no_tiff_file_is_an_error_of_the_input() {
    for text in ["", "II", "no image at all"] {
        let files = Memory::new([("a.txt", text.as_bytes().to_vec())]);
        let error = open(&files, [1; 2], &["a.txt"]).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Data);
        assert!(error.message.starts_with("a.txt: "), "{error}");
    }
}

/// An error of the store is passed on as it is, not as one of the file.
#[test]
fn a_file_that_cannot_be_read_is_an_error_of_the_store() {
    struct Broken;
    impl Fetch for Broken {
        fn read(&self, _: &[ReadRange]) -> Result<Vec<bytes::Bytes>> {
            Err(Error::io("the server is gone"))
        }
        fn list(&self, _: &str) -> Result<Vec<(String, u64)>> {
            Err(Error::unsupported("listing"))
        }
    }
    let items = table(&[("image", vec!["a.tif".into()])]);
    let error = Stack::open(&Broken, &items, &samples(1), Some(all_of([1; 2]))).unwrap_err();
    assert_eq!((error.kind, &error.message[..]), (ErrorKind::Io, "the server is gone"));
}
