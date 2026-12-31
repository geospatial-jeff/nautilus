//! Windows of a fine and a coarse band, as the archives of satellite images store them, against the pixels that
//! rasterio reads. `data/make.py` made both.

mod common;

use std::path::Path;
use std::process::Command;

use common::{
    Files, Pixels, Random, address, all_of, assert_equal, band, expected, read, samples, splits, table, wanted,
};
use nautilus_core::ErrorKind;
use nautilus_core::plan::{ImageBand, Literal, Window};

const IMAGE: [u64; 2] = [200, 264];
const TILE: u64 = 64;

/// The images of some items, in the columns red and coarse.
fn addresses(items: std::ops::Range<usize>) -> [(&'static str, Vec<String>); 2] {
    ["red", "coarse"].map(|band| (band, items.clone().map(|item| address(&format!("{item}-{band}"))).collect()))
}

#[test]
fn random_windows_equal_what_rasterio_reads() {
    let image = |item: usize, band: &str| match band {
        "red" => expected(&format!("{item}-red"), IMAGE, 2).remove(0),
        _ => expected(&format!("{item}-coarse"), IMAGE.map(|side| side / 2), 1).remove(0),
    };
    let images = ["red", "coarse"].map(|band| [0, 1, 2].map(|item| image(item, band)));
    assert!(images[0][0].valid.contains(&false) && images[0][1].valid.contains(&false));
    assert!(!images[0][2].valid.contains(&false) && images[1][0].valid.contains(&false));
    let mut random = Random(7);
    let mut windows: Vec<_> = (0..40).map(|_| random.window(IMAGE)).collect();
    // The whole image, one that cuts no tile, and one that begins and ends inside a pixel of the coarse band.
    windows.push(all_of(IMAGE));
    windows.push(Window { row: TILE, column: TILE, height: TILE, width: 2 * TILE });
    windows.push(Window { row: 63, column: 127, height: 3, width: 1 });
    // As many cells as a tile of the coarse band has pixels, but not its pixels.
    windows.push(Window { row: 1, column: 1, height: TILE / 2, width: TILE / 2 });
    let bands = ["red", "coarse"].map(band);
    for window in windows {
        let found = read(&Files, &table(&addresses(0..3)), &bands, window).unwrap();
        for (band, of_items) in images.iter().enumerate() {
            let repeat = 1 + band as u64;
            for (item, image) in of_items.iter().enumerate() {
                let expected = image.cut(IMAGE[1] / repeat, repeat, window);
                assert_equal(&found[band][item], &expected, &format!("{window:?} of band {band}, item {item}"));
            }
        }
    }
}

/// Item 1 has the nodata value 65535 in red, and item 2 has none.
#[test]
fn a_value_that_the_plan_gives_means_missing_beside_that_of_the_file() {
    let images = [1, 2].map(|item| expected(&format!("{item}-red"), IMAGE, 2).remove(0));
    let given = images[1].values[0];
    let red = |missing| ImageBand { missing: Some(missing), ..band("red") };
    let found = |missing| {
        let bands = [red(missing), band("coarse")];
        read(&Files, &table(&addresses(1..3)), &bands, all_of(IMAGE)).unwrap().remove(0)
    };
    for (found, mut image) in found(Literal::Int(given as i64)).iter().zip(images.clone()) {
        image.valid.iter_mut().zip(&image.values).for_each(|(valid, value)| *valid &= *value != given);
        assert!(image.valid.contains(&false) && image.valid.contains(&true));
        assert_equal(found, &image, "with a value from the plan");
    }
    // No pixel of uint16 can have these.
    for missing in [Literal::Int(-1), Literal::Float(0.5), Literal::Float(f64::NAN)] {
        for (found, image) in found(missing).iter().zip(&images) {
            assert_equal(found, image, "with a value that marks nothing");
        }
    }
}

#[test]
fn a_window_reads_only_the_tiles_it_touches() {
    let window = Window { row: 60, column: 130, height: 10, width: 60 };
    let bands = ["red", "coarse"].map(band);
    let stack = common::open(&Files, &table(&addresses(0..3)), &bands, window).unwrap();
    assert_eq!(stack.block(), [TILE; 2]);
    let splits = splits(&stack, &wanted(&bands[..1]));
    assert_eq!(splits.len(), 3 * 2);
    assert!(splits.iter().all(|split| split.reads.len() == 1));
}

#[test]
fn what_does_not_fit_together_is_refused_before_a_tile_is_read() {
    let bands = ["red", "coarse"].map(band);
    let window = Window { row: 0, column: 0, height: 10, width: 10 };
    let open = |bands: &[ImageBand], window| {
        let error = common::open(&Files, &table(&addresses(0..2)), bands, window).unwrap_err();
        (error.kind, error.message)
    };
    for beyond in
        [Window { height: 201, ..window }, Window { column: 255, ..window }, Window { row: u64::MAX, ..window }]
    {
        let (kind, message) = open(&bands, beyond);
        assert_eq!(kind, ErrorKind::Invalid);
        assert!(message.contains("0-red.tif") && message.contains("200 x 264"), "{message}");
    }
    assert!(open(&bands, Window { width: 0, ..window }).1.ends_with("the window is empty"));
    assert_eq!(open(&[band("nir")], window), (ErrorKind::Invalid, "the items have no column nir".into()));
    for sample in [0, 2] {
        let (kind, message) = open(&[ImageBand { sample, ..band("red") }], window);
        assert_eq!(kind, ErrorKind::Invalid);
        assert!(message.ends_with(&format!("0-red.tif: red is sample {sample}, and a pixel has 1")), "{message}");
    }

    let refused = |images: &[&str]| {
        let items = table(&[("image", images.iter().map(|name| address(name)).collect())]);
        let error = common::open(&Files, &items, &samples(1), window).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
        error.message
    };
    let message = refused(&["0-red", "0-coarse"]);
    assert!(message.contains("0-coarse.tif: 100 x 132 pixels beside 200 x 264 in "), "{message}");
    let message = refused(&["lzw", "int16"]);
    assert!(message.contains("int16.tif: int16 pixels beside uint16 in "), "{message}");
    // 26 x 40 pixels beside 200 x 264.
    let items = table(&[("red", vec![address("0-red")]), ("odd", vec![address("lzw")])]);
    let error = common::open(&Files, &items, &["red", "odd"].map(band), window).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert!(error.message.contains("a pixel must be a whole number of times as large"), "{error}");
}

/// Real files: 20 random windows of the season's scenes, each read by rasterio in a window of its own.
#[test]
#[ignore = "needs TARGETS_DATA with the season's files, and PYO3_PYTHON, a Python with rasterio"]
fn random_windows_of_real_scenes_equal_what_rasterio_reads() {
    const SCRIPT: &str = "
import sys, numpy, rasterio
from rasterio.windows import Window
row, column, height, width = map(int, sys.argv[2:])
with rasterio.open(sys.argv[1]) as image:
    window = Window(column, row, width, height)
    sys.stdout.buffer.write(image.read(1, window=window).astype('uint16').tobytes())
    sys.stdout.buffer.write((image.dataset_mask(window=window) != 0).tobytes())
";
    let (python, folder) = (std::env::var("PYO3_PYTHON").unwrap(), std::env::var("TARGETS_DATA").unwrap());
    let folder = Path::new(&folder).join("s2");
    let manifest = std::fs::read(folder.join("manifest-S.json")).unwrap();
    let manifest: serde_json::Value = serde_json::from_slice(&manifest).unwrap();
    let scenes = manifest["scenes"].as_array().unwrap();
    let mut random = Random(11);
    let mut missing = 0;
    for number in 0..20 {
        // The mirror has only the tiles of the job's window, which begins at 4096 and has 6144 pixels.
        let mut window = random.window([1500, 1500]);
        window.row += 4096 + random.below(4600);
        window.column += 4096 + random.below(4600);
        let scene = &scenes[random.below(scenes.len() as u64) as usize];
        let address = |band: &str| {
            let key = scene["bands"][band]["key"].as_str().unwrap();
            vec![folder.join("mirror").join(key).to_str().unwrap().to_string()]
        };
        let bands = [("red", address("red")), ("nir", address("nir"))];
        let found = read(&Files, &table(&bands), &["red", "nir"].map(band), window).unwrap();
        for (found, (_, files)) in found.iter().zip(&bands) {
            let arguments = [window.row, window.column, window.height, window.width].map(|number| number.to_string());
            let output = Command::new(&python).args(["-c", SCRIPT, &files[0]]).args(arguments).output().unwrap();
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
            let cells = (window.height * window.width) as usize;
            assert_eq!(output.stdout.len(), 3 * cells);
            let (values, valid) = output.stdout.split_at(2 * cells);
            let expected = Pixels::new(values, 2, valid);
            missing += expected.valid.iter().filter(|valid| !**valid).count();
            assert_equal(&found[0], &expected, &format!("window {number}, {window:?} of {}", files[0]));
        }
    }
    println!("20 windows equal, {missing} missing pixels among them");
}
