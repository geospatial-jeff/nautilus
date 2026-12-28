//! The season on small images, from the files to the files, against a loop over all pixels.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray, Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{Float64Type, Int32Type, Int64Type};
use nautilus_core::physical::Labels;
use nautilus_core::plan::Constant;
use nautilus_engine::{Options, run_hand_built};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

/// Tiles of red and nir; those of scl are half as wide.
const TILE: usize = 32;
/// The images are 4 x 3 tiles, and the window leaves out the first row and the first and last column of tiles.
const IMAGE: [usize; 2] = [4 * TILE, 3 * TILE + 6];
const WINDOW: [usize; 4] = [TILE, TILE, 2 * TILE, 2 * TILE];

/// Numbers that look random and are the same in every run.
struct Random(u64);

impl Random {
    fn below(&mut self, end: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % end
    }
}

/// Writes a tiled TIFF with deflate and predictor 2, as the season's files are.
fn write_tiff(path: &Path, pixels: &[u16], [height, width]: [usize; 2], tile: usize, bytes: usize) {
    let (mut offsets, mut sizes, mut tiles) = (vec![], vec![], vec![]);
    let index = 8;
    let count = height.div_ceil(tile) * width.div_ceil(tile);
    let data = index + 8 * count;
    for (top, left) in (0..height).step_by(tile).flat_map(|top| (0..width).step_by(tile).map(move |left| (top, left))) {
        let mut raw = vec![];
        for row in top..top + tile {
            let mut before = 0u16;
            for column in left..left + tile {
                let value = if row < height && column < width { pixels[row * width + column] } else { 0 };
                raw.extend(&value.wrapping_sub(before).to_le_bytes()[..bytes]);
                before = value;
            }
        }
        let mut deflate = libdeflater::Compressor::new(libdeflater::CompressionLvl::default());
        let mut packed = vec![0; deflate.zlib_compress_bound(raw.len())];
        let size = deflate.zlib_compress(&raw, &mut packed).unwrap();
        packed.truncate(size);
        offsets.push((data + tiles.len()) as u32);
        sizes.push(packed.len() as u32);
        tiles.extend(packed);
    }
    // The index of the tiles, the tiles, and then the directory.
    let mut file = b"II*\0".to_vec();
    file.extend(((data + tiles.len()) as u32).to_le_bytes());
    file.extend(offsets.iter().chain(&sizes).flat_map(|v| v.to_le_bytes()));
    file.extend(tiles);
    let long = |v: usize| (4u16, 1u32, v as u32);
    let entries = [
        (256u16, long(width)),
        (257, long(height)),
        (258, long(8 * bytes)),
        (259, long(8)),
        (317, long(2)),
        (322, long(tile)),
        (323, long(tile)),
        (324, (4, count as u32, index as u32)),
        (325, (4, count as u32, (index + 4 * count) as u32)),
    ];
    file.extend((entries.len() as u16).to_le_bytes());
    for (tag, (kind, count, value)) in entries {
        file.extend(tag.to_le_bytes().into_iter().chain(kind.to_le_bytes()));
        file.extend(count.to_le_bytes().into_iter().chain(value.to_le_bytes()));
    }
    file.extend([0; 4]);
    fs::write(path, file).unwrap();
}

/// The bytes of a chunk of an output.
fn chunk(group: &Path, array: &str, month: usize, [row, column]: [usize; 2], bytes: usize) -> Vec<u8> {
    let stored = fs::read(group.join(format!("{array}/c/{month}/{row}/{column}"))).unwrap();
    zstd::bulk::decompress(&stored, bytes).unwrap()
}

#[test]
fn equals_a_loop_over_all_pixels() {
    let folder = tempfile::tempdir().unwrap();
    let [row_off, col_off, rows, columns] = WINDOW;
    let mut random = Random(1);
    let fields: Vec<i32> =
        (0..rows * columns).map(|at| ((at / columns / 7 * 5 + at % columns / 11) % 9) as i32).collect();
    // Scenes of both months in turns, so that the planned order is not the order of the list.
    let scenes: Vec<(&str, i64)> =
        vec![("2023-05", 18), ("2023-06", 22), ("2023-05", 22), ("2023-05", 18), ("2023-06", 23)];
    let mut addresses = vec![vec![]; 3];
    let mut monthly = BTreeMap::new();
    let mut weekly = BTreeMap::<(i64, i32), (f64, i64)>::new();
    for (scene, (month, week)) in scenes.iter().enumerate() {
        let half = IMAGE.map(|cells| cells.div_ceil(2));
        let mut image = |size: [usize; 2], end: u64| -> Vec<u16> {
            (0..size[0] * size[1]).map(|_| random.below(end) as u16).collect()
        };
        // Small enough that both bands are 0 in some places.
        let (red, nir, scl) = (image(IMAGE, 40), image(IMAGE, 40), image(half, 12));
        for (band, (name, pixels, size, tile, bytes)) in
            [("red", &red, IMAGE, TILE, 2), ("nir", &nir, IMAGE, TILE, 2), ("scl", &scl, half, TILE / 2, 1)]
                .into_iter()
                .enumerate()
        {
            let path = folder.path().join(format!("{scene}-{name}.tif"));
            write_tiff(&path, pixels, size, tile, bytes);
            addresses[band].push(path.to_str().unwrap().to_string());
        }
        let cells = monthly.entry(*month).or_insert_with(|| vec![(f32::NAN, 0u16); rows * columns]);
        for (at, cell) in cells.iter_mut().enumerate() {
            let (row, column) = (row_off + at / columns, col_off + at % columns);
            let (r, n) = (red[row * IMAGE[1] + column] as f32, nir[row * IMAGE[1] + column] as f32);
            if r == 0. || n == 0. || ![4, 5, 6, 7, 11].contains(&scl[row / 2 * half[1] + column / 2]) {
                continue;
            }
            let ndvi = (n - r) / (n + r);
            *cell = (cell.0.max(ndvi), cell.1 + 1);
            if fields[at] != 0 {
                let sum = weekly.entry((*week, fields[at])).or_default();
                *sum = (sum.0 + ndvi as f64, sum.1 + 1);
            }
        }
    }

    let months: ArrayRef = Arc::new(StringArray::from_iter_values(scenes.iter().map(|scene| scene.0)));
    let weeks: ArrayRef = Arc::new(Int64Array::from_iter_values(scenes.iter().map(|scene| scene.1)));
    let years: ArrayRef = Arc::new(Int64Array::from(vec![2023; scenes.len()]));
    let mut table = vec![("month", months), ("iso_year", years), ("iso_week", weeks)];
    for (name, addresses) in ["red", "nir", "scl"].into_iter().zip(addresses) {
        table.push((name, Arc::new(StringArray::from(addresses))));
    }
    let constants = [
        Constant::Table(RecordBatch::try_from_iter(table).unwrap()),
        Constant::Raster(Arc::new(Labels::new(&fields, [rows, columns], Some(0)).unwrap())),
    ];

    for threads in [1, 3, 8] {
        let out = tempfile::tempdir().unwrap();
        let (group, file) = (out.path().join("monthly.zarr"), out.path().join("weekly.parquet"));
        let window = serde_json::json!({"row": row_off, "column": col_off, "height": rows, "width": columns});
        let arguments = serde_json::json!({"window": window, "monthly": group, "weekly": file}).to_string();
        let options = Options { threads: Some(threads), memory: None };
        let report = run_hand_built("season", &arguments, &constants, options, &mut || false).unwrap();
        assert_eq!(report.unreturned_bytes, 0);

        let attributes: serde_json::Value =
            serde_json::from_slice(&fs::read(group.join("zarr.json")).unwrap()).unwrap();
        for (month, name) in attributes["attributes"]["month"].as_array().unwrap().iter().enumerate() {
            let expected = &monthly[name.as_str().unwrap()];
            for place in [[0, 0], [0, 1], [1, 0], [1, 1]] {
                let largest = chunk(&group, "ndvi_max", month, place, TILE * TILE * 4);
                let count = chunk(&group, "clear_count", month, place, TILE * TILE * 2);
                for at in 0..TILE * TILE {
                    let cell = (place[0] * TILE + at / TILE) * columns + place[1] * TILE + at % TILE;
                    let largest = f32::from_le_bytes(largest[4 * at..][..4].try_into().unwrap());
                    let count = u16::from_le_bytes(count[2 * at..][..2].try_into().unwrap());
                    assert_eq!(
                        (largest.to_bits(), count),
                        (expected[cell].0.to_bits(), expected[cell].1),
                        "{name} {cell}"
                    );
                }
            }
        }

        let mut found = BTreeMap::new();
        let reader = ParquetRecordBatchReaderBuilder::try_new(fs::File::open(&file).unwrap()).unwrap().build().unwrap();
        for table in reader.map(Result::unwrap) {
            for row in 0..table.num_rows() {
                let week = table["iso_week"].as_primitive::<Int64Type>().value(row);
                let field = table["field_id"].as_primitive::<Int32Type>().value(row);
                let mean = table["mean_ndvi"].as_primitive::<Float64Type>().value(row);
                let count = table["n_clear"].as_primitive::<Int64Type>().value(row);
                assert!(found.insert((week, field), (mean, count)).is_none());
            }
        }
        assert!(found.keys().eq(weekly.keys()));
        for (key, (sum, count)) in &weekly {
            assert_eq!(found[key].1, *count);
            assert!((found[key].0 - sum / *count as f64).abs() < 1e-12, "{key:?}");
        }
        assert_eq!(fs::read_dir(out.path()).unwrap().count(), 2, "only the two outputs are left");
    }
}
