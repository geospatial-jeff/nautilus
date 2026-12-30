//! The season on small images, from the files to the files, against a loop over all pixels.

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray, Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{Float64Type, Int32Type, Int64Type};
use nautilus_core::physical::Labels;
use nautilus_core::plan::Constant;
use nautilus_engine::{Figures, Options, Snapshot, run, run_on};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use common::cluster::Daemons;
use common::{Random, document, registry, tiff};

/// Tiles of red and nir; those of scl are half as wide.
const TILE: usize = 32;
/// The images are 4 x 3 tiles, and the window leaves out the first row and the first and last column of tiles.
const IMAGE: [usize; 2] = [4 * TILE, 3 * TILE + 6];
const WINDOW: [usize; 4] = [TILE, TILE, 2 * TILE, 2 * TILE];

/// The bytes of a chunk of an output.
fn chunk(group: &Path, array: &str, month: usize, [row, column]: [usize; 2], bytes: usize) -> Vec<u8> {
    let stored = fs::read(group.join(format!("{array}/c/{month}/{row}/{column}"))).unwrap();
    zstd::bulk::decompress(&stored, bytes).unwrap()
}

/// The sums of a counter over the instances of a stage, for each of the two outputs.
fn of_outputs(record: &Snapshot, stage: &str, name: &str) -> [u64; 2] {
    let counters = || record.of(stage).flat_map(|of| &of.counters).filter(|(found, ..)| *found == name);
    ["0", "1"].map(|output| counters().filter(|(_, labels, _)| labels[0].1 == output).map(|(.., value)| value).sum())
}

/// The cells that the scan of a worker daemon has read.
fn rows_in(figures: &Figures) -> u64 {
    let counters = figures.instances.iter().filter(|row| row.operator_id == "scan").flat_map(|row| &row.counters);
    counters.filter(|(name, ..)| name == "operator.rows_in").map(|(.., value)| value).sum()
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
            fs::write(&path, tiff(pixels, size, tile, bytes)).unwrap();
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

    // On one process, and on one that has one or two worker daemons beside it.
    for (threads, others) in [(1, 0), (3, 0), (8, 0), (2, 1), (2, 2)] {
        let daemons = Daemons::start(others);
        let cluster = daemons.cluster();
        let out = tempfile::tempdir().unwrap();
        let (group, file) = (out.path().join("monthly.zarr"), out.path().join("weekly.parquet"));
        let mut plan = document("season");
        plan["nodes"][0]["read_cog"]["window"] =
            serde_json::json!({"row": row_off, "column": col_off, "height": rows, "width": columns});
        plan["outputs"][0]["sink"]["write_zarr"]["path"] = group.to_str().into();
        plan["outputs"][1]["sink"]["write_parquet"]["path"] = file.to_str().into();
        let options = Options { threads: Some(threads), memory: None };
        let registry = registry();
        run_on(&plan.to_string(), &constants, options, &cluster, &registry, &mut || false).unwrap();
        let record = registry.snapshot();
        // Every split is read by one process, whichever it is dealt to.
        let workers = cluster.figures.read();
        assert!(workers.iter().all(|figures| figures.status == "completed"), "{others} daemons");
        let read = record.counter("scan", "operator.rows_in") + workers.iter().map(rows_in).sum::<u64>();
        assert_eq!(read, (scenes.len() * rows * columns) as u64, "{others} daemons");
        // The calling process records its own part. Alone, that is the whole run.
        if others == 0 {
            let last = |name| record.gauge("run", name).unwrap().last;
            assert_eq!((last("memory.unreturned_bytes"), last("state.groups_open")), (0, 0));
            // The number of groups is per block for the months.
            let (months, cells) = (monthly.len() as u64, (rows * columns) as u64);
            // The filter of both outputs is the same. That some pixels are in no field shows only in the groups.
            let kept: u64 = monthly.values().flatten().map(|cell| cell.1 as u64).sum();
            assert_eq!(of_outputs(&record, "scan", "output.rows_kept"), [kept; 2]);
            assert_eq!(of_outputs(&record, "sink", "output.rows_written"), [months * cells, weekly.len() as u64]);
            let weeks = scenes.iter().map(|scene| scene.1).collect::<std::collections::BTreeSet<_>>().len() as u64;
            assert_eq!(of_outputs(&record, "state", "output.groups_closed"), [months * 4, weeks]);
            let files = fs::metadata(&file).unwrap().len();
            assert_eq!(of_outputs(&record, "sink", "output.bytes_written")[1], files);
        }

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

/// The place of a group in an array follows from its keys, and not from the order in which the scenes are listed.
#[test]
fn groups_are_in_rising_order_although_the_newest_scene_is_listed_first() {
    let folder = tempfile::tempdir().unwrap();
    // As text, 10 would come before 9. The scene without a month belongs to no group.
    let scenes = [(2024, Some(1)), (2023, Some(10)), (2023, None), (2024, Some(1)), (2023, Some(9))];
    let mut addresses = vec![];
    for scene in 0..scenes.len() {
        let path = folder.path().join(format!("{scene}.tif"));
        fs::write(&path, tiff(&vec![100 + scene as u16; TILE * TILE], [TILE; 2], TILE, 2)).unwrap();
        addresses.push(path.to_str().unwrap().to_string());
    }
    let years: ArrayRef = Arc::new(Int64Array::from_iter_values(scenes.iter().map(|scene| scene.0)));
    let months: ArrayRef = Arc::new(Int64Array::from_iter(scenes.iter().map(|scene| scene.1)));
    let red: ArrayRef = Arc::new(StringArray::from(addresses));
    let table = RecordBatch::try_from_iter([("year", years), ("month", months), ("red", red)]).unwrap();

    let group = folder.path().join("out.zarr");
    let plan = serde_json::json!({
        "version": 1,
        "nodes": [
            {"read_cog": {"items": 0, "bands": ["red"], "align_to": "red",
                "window": {"row": 0, "column": 0, "height": TILE, "width": TILE}}},
            {"group_by": {"input": 0, "keys": ["year", "month", "y", "x"], "aggregates": [
                {"name": "most", "function": "max", "value": {"column": "red"}},
                {"name": "n", "function": "count"}]}}
        ],
        "outputs": [{"input": 1, "sink": {"write_zarr": {"path": group}}}]
    });
    let options = Options { threads: Some(4), memory: None };
    run(&plan.to_string(), &[Constant::Table(table)], options, &registry(), &mut || false).unwrap();

    let metadata: serde_json::Value = serde_json::from_slice(&fs::read(group.join("zarr.json")).unwrap()).unwrap();
    assert_eq!(metadata["attributes"]["year"], serde_json::json!([2023, 2023, 2024]));
    assert_eq!(metadata["attributes"]["month"], serde_json::json!([9, 10, 1]));
    for (place, (most, n)) in [(104u16, 1i64), (101, 1), (103, 2)].into_iter().enumerate() {
        assert_eq!(chunk(&group, "most", place, [0, 0], TILE * TILE * 2), most.to_le_bytes().repeat(TILE * TILE));
        assert_eq!(chunk(&group, "n", place, [0, 0], TILE * TILE * 8), n.to_le_bytes().repeat(TILE * TILE));
    }
}
