//! Windows of images that GDAL wrote, against the pixels that rasterio reads from them. `data/make.py` made both.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use arrow::array::{ArrayRef, RecordBatch, StringArray};
use bytes::Bytes;
use nautilus_cog::Stack;
use nautilus_core::plan::Window;
use nautilus_core::{Column, Error, ErrorKind, Fetch, ReadRange, Result, Source, Values, Wanted};

const IMAGE: [u64; 2] = [200, 264];
const TILE: u64 = 64;

/// Reads local files.
struct Files;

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

/// Numbers that look random and are the same in every run.
struct Random(u64);

impl Random {
    fn below(&mut self, end: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % end
    }
    /// A window of at least one pixel within `size` pixels.
    fn window(&mut self, size: [u64; 2]) -> Window {
        let [(row, height), (column, width)] = size.map(|size| {
            let first = self.below(size);
            (first, 1 + self.below(size - first))
        });
        Window { row, column, height, width }
    }
}

/// Pixels, and which of them are there.
#[derive(Clone)]
struct Pixels {
    values: Vec<u16>,
    valid: Vec<bool>,
}

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}

/// The value at `index` of a column as it is stored.
fn stored(column: &Column<'_>, index: usize) -> (u16, bool) {
    let value = match &column.values {
        Values::UInt8(values) => values[index] as u16,
        Values::UInt16(values) => values[index],
        _ => panic!("another type"),
    };
    (value, column.valid.as_ref().is_none_or(|valid| valid[index] != 0))
}

fn table(addresses: &[(&str, Vec<String>)]) -> RecordBatch {
    let column = |(name, values): &(&str, Vec<String>)| {
        (name.to_string(), Arc::new(StringArray::from(values.clone())) as ArrayRef)
    };
    RecordBatch::try_from_iter(addresses.iter().map(column)).unwrap()
}

/// All pixels of the window, per band and item, put together from the chunks. Checks that the chunks cover the window
/// once, that the buffers stay within what the decoder said, and that a mask is there only if something is missing.
fn read(addresses: &[(&str, Vec<String>)], window: Window) -> Vec<Vec<Pixels>> {
    let bands: Vec<String> = addresses.iter().map(|(name, _)| name.to_string()).collect();
    let stack = Stack::open(&Files, &table(addresses), &bands, window, "red").unwrap();
    let wanted = Wanted { columns: bands };
    let (height, width) = (window.height as usize, window.width as usize);
    let empty = Pixels { values: vec![0; height * width], valid: vec![false; height * width] };
    let mut found = vec![vec![empty; addresses[0].1.len()]; addresses.len()];
    let mut seen = vec![0; addresses[0].1.len() * height * width];
    let mut decoder = stack.decoder(&wanted).unwrap();
    for split in stack.splits(&wanted).unwrap() {
        let bytes = Files.read(&split.reads).unwrap();
        let mut arrived = 0;
        let each = &mut |chunk: &nautilus_core::Chunk<'_>| {
            let origin = stack.grid().origin(chunk.item, chunk.block);
            assert_eq!(chunk.shape, stack.grid().shape(chunk.item, chunk.block));
            for cell in 0..chunk.shape.cells() {
                let place = chunk.shape.place(cell);
                let to = (origin[0] as usize + place[0] as usize) * width + origin[1] as usize + place[1] as usize;
                seen[chunk.item as usize * height * width + to] += 1;
                for (column, found) in chunk.columns.iter().zip(&mut found) {
                    let stored_width = chunk.shape[1] / column.repeat[1];
                    let index = place[0] / column.repeat[0] * stored_width + place[1] / column.repeat[1];
                    let (value, valid) = stored(column, index as usize);
                    let pixels = &mut found[chunk.item as usize];
                    (pixels.values[to], pixels.valid[to]) = (value, valid);
                }
            }
            for column in &chunk.columns {
                let mask = column.valid.as_ref();
                assert!(mask.is_none_or(|valid| valid.contains(&0) && valid.len() == column.values.len()));
                arrived += column.values.bytes();
            }
            Ok(())
        };
        decoder.decode(&split, &bytes, each).unwrap();
        assert!(arrived <= split.decoded_bytes && split.decoded_bytes <= 2 * stack.decoder_bytes(&wanted));
    }
    assert!(seen.iter().all(|&times| times == 1), "a pixel of the window arrives once");
    found
}

/// Compares only what is there: nobody may look at a missing value.
fn assert_equal(found: &Pixels, expected: &Pixels, what: &str) {
    assert_eq!(found.values.len(), expected.values.len());
    let pixel = |of: &Pixels, at: usize| of.valid[at].then_some(of.values[at]);
    let differs = (0..found.values.len()).find(|&at| pixel(found, at) != pixel(expected, at));
    let differs = differs.map(|at| (at, pixel(found, at), pixel(expected, at)));
    assert_eq!(differs, None, "{what}: the first pixel that differs, as found and as expected");
}

/// What rasterio read of a whole image of the test data.
fn expected(item: usize, band: &str) -> Pixels {
    let (cells, bytes) = if band == "red" { (200 * 264, 2) } else { (100 * 132, 1) };
    let packed = std::fs::read(data(&format!("{item}-{band}.bin"))).unwrap();
    let mut all = vec![0; cells * (bytes + 1)];
    assert_eq!(libdeflater::Decompressor::new().zlib_decompress(&packed, &mut all).unwrap(), all.len());
    let (values, valid) = all.split_at(cells * bytes);
    let value = |value: &[u8]| value.iter().rev().fold(0, |all, &byte| all << 8 | byte as u16);
    Pixels { values: values.chunks_exact(bytes).map(value).collect(), valid: valid.iter().map(|&v| v != 0).collect() }
}

fn addresses(items: std::ops::Range<usize>) -> [(&'static str, Vec<String>); 2] {
    ["red", "scl"].map(|band| {
        (band, items.clone().map(|item| data(&format!("{item}-{band}.tif")).to_str().unwrap().to_string()).collect())
    })
}

#[test]
fn random_windows_equal_what_rasterio_reads() {
    let images = ["red", "scl"].map(|band| [0, 1, 2].map(|item| expected(item, band)));
    assert!(images[0][0].valid.contains(&false) && images[0][1].valid.contains(&false));
    assert!(!images[0][2].valid.contains(&false) && images[1][0].valid.contains(&false));
    let mut random = Random(7);
    let mut windows: Vec<_> = (0..40).map(|_| random.window(IMAGE)).collect();
    // The whole image, one that cuts no tile, and one that begins and ends inside a pixel of scl.
    windows.push(Window { row: 0, column: 0, height: 200, width: 264 });
    windows.push(Window { row: TILE, column: TILE, height: TILE, width: 2 * TILE });
    windows.push(Window { row: 63, column: 127, height: 3, width: 1 });
    // As many cells as a tile of scl has pixels, but not its pixels.
    windows.push(Window { row: 1, column: 1, height: TILE / 2, width: TILE / 2 });
    for window in windows {
        let found = read(&addresses(0..3), window);
        for (band, of_items) in images.iter().enumerate() {
            let repeat = 1 + band as u64;
            for (item, image) in of_items.iter().enumerate() {
                let places = (window.row..window.row + window.height)
                    .flat_map(|row| (window.column..window.column + window.width).map(move |column| (row, column)));
                let places: Vec<_> = places
                    .map(|(row, column)| (row / repeat * (IMAGE[1] / repeat) + column / repeat) as usize)
                    .collect();
                let expected = Pixels {
                    values: places.iter().map(|&at| image.values[at]).collect(),
                    valid: places.iter().map(|&at| image.valid[at]).collect(),
                };
                assert_equal(&found[band][item], &expected, &format!("{window:?} of band {band}, item {item}"));
            }
        }
    }
}

#[test]
fn a_window_reads_only_the_tiles_it_touches() {
    let window = Window { row: 60, column: 130, height: 10, width: 60 };
    let bands = ["red".to_string(), "scl".to_string()];
    let stack = Stack::open(&Files, &table(&addresses(0..3)), &bands, window, "red").unwrap();
    let splits = stack.splits(&Wanted { columns: vec!["red".into()] }).unwrap();
    assert_eq!(splits.len(), 3 * 2);
    assert!(splits.iter().all(|split| split.reads.len() == 1));
}

#[test]
fn what_does_not_fit_together_is_refused_before_a_tile_is_read() {
    let bands = ["red".to_string(), "scl".to_string()];
    let window = Window { row: 0, column: 0, height: 10, width: 10 };
    let open = |addresses: &[(&str, Vec<String>)], window, align_to| {
        Stack::open(&Files, &table(addresses), &bands, window, align_to).unwrap_err()
    };
    for beyond in
        [Window { height: 201, ..window }, Window { column: 255, ..window }, Window { row: u64::MAX, ..window }]
    {
        let error = open(&addresses(0..2), beyond, "red");
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert!(error.message.contains("0-red.tif") && error.message.contains("200 x 264"), "{error}");
    }
    assert!(open(&addresses(0..1), Window { width: 0, ..window }, "red").message.ends_with("the window is empty"));
    assert!(open(&addresses(0..1), window, "nir").message.contains("no band nir"));
    // red is finer than the grid it is to be put on.
    let error = open(&addresses(0..1), window, "scl");
    assert!(
        error.message.contains("0-red.tif: 264 pixels in tiles of 64 beside scl with 132 in tiles of 32"),
        "{error}"
    );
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
        let bands = [("red", address("red")), ("nir", address("nir")), ("scl", address("scl"))];
        let found = read(&bands, window);
        for (band, (name, files)) in bands.iter().enumerate() {
            let repeat = if *name == "scl" { 2 } else { 1 };
            // The pixels of the file that the window touches.
            let (top, left) = (window.row / repeat, window.column / repeat);
            let rows = (window.row + window.height).div_ceil(repeat) - top;
            let columns = (window.column + window.width).div_ceil(repeat) - left;
            let arguments = [top, left, rows, columns].map(|number| number.to_string());
            let output = Command::new(&python).args(["-c", SCRIPT, &files[0]]).args(arguments).output().unwrap();
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
            let (values, valid) = output.stdout.split_at((rows * columns * 2) as usize);
            assert_eq!(valid.len(), (rows * columns) as usize);
            let places: Vec<_> = (window.row..window.row + window.height)
                .flat_map(|row| (window.column..window.column + window.width).map(move |column| (row, column)))
                .map(|(row, column)| ((row / repeat - top) * columns + column / repeat - left) as usize)
                .collect();
            let expected = Pixels {
                values: places.iter().map(|at| u16::from_le_bytes([values[2 * at], values[2 * at + 1]])).collect(),
                valid: places.iter().map(|&at| valid[at] != 0).collect(),
            };
            missing += expected.valid.iter().filter(|valid| !**valid).count();
            assert_equal(&found[band][0], &expected, &format!("window {number}, {window:?} of {}", files[0]));
        }
    }
    println!("20 windows equal, {missing} missing pixels among them");
}
