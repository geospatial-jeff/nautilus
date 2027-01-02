//! Reading what zarr-python writes, compared with what zarr-python and numpy read, and the other way round.

mod common;

use std::path::Path;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, StringArray};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type};
use common::{Disk, assert_equal, names, python, read_all};
use nautilus_core::plan::Literal;
use nautilus_core::{
    Axis, BlockGrid, Column, ErrorKind, Lease, LocalBlobWriter, ResultData, ResultPart, Sink, Source, ValueType,
    Values, Varies, Wanted, each_type,
};
use nautilus_zarr::{Group, GroupWriter};
use serde_json::{Value, json};

fn mean(values: &Values<'_>, valid: &[u8]) -> Option<f64> {
    let cells = cast(&values.to_arrow(None), &DataType::Float64).unwrap();
    let cells = cells.as_primitive::<Float64Type>().values().iter().zip(valid).filter(|(_, valid)| **valid != 0);
    let (sum, count) = cells.fold((0.0, 0), |(sum, count), (cell, _)| (sum + cell, count + 1));
    (count > 0).then_some(sum / count as f64)
}

fn check(folder: &Path, case: &Value, disk: &Disk) {
    let what = format!("{case}");
    let path = folder.join(case["group"].as_str().unwrap()).display().to_string();
    let arrays = names(&case["arrays"]);
    let axes: Vec<String> = case["axes"].as_object().unwrap().keys().cloned().collect();
    let missing: Option<Literal> = serde_json::from_value(case["missing"].clone()).unwrap();
    let used: Vec<_> = axes.iter().chain(&arrays).cloned().collect();
    let group = Group::open_for(disk, &path, &used, missing).unwrap_or_else(|e| panic!("{what}: {e}"));

    let declared = names(&case["has_missing"]);
    for (array, whole) in arrays.iter().zip(read_all(&group, disk, &arrays).unwrap()) {
        let place = format!("{}-{array}", case["name"].as_str().unwrap());
        assert_equal(&whole, &folder.join(place), &format!("{array} of {what}"));
        let (found, expected) = (mean(&whole.values, &whole.valid), case["means"][array].as_f64());
        match (found, expected) {
            (Some(found), Some(expected)) => {
                assert!(found.is_nan() && expected.is_nan() || (found - expected).abs() <= expected.abs() * 1e-12);
            }
            // JSON of Python writes NaN, which is none.
            (found, expected) => assert!(found.is_none_or(f64::is_nan) && expected.is_none(), "{array} of {what}"),
        }
        assert_eq!(group.schema().column(array).unwrap().missing, declared.contains(array), "{array} of {what}");
    }
    for axis in &axes {
        let column = group.schema().column(axis).unwrap();
        let Varies::Axis { values, .. } = &column.varies else { panic!("expected axis: {column:?}") };
        let values = cast(values, &DataType::Float64).unwrap();
        let expected: Vec<f64> = serde_json::from_value(case["axes"][axis].clone()).unwrap();
        assert_eq!(values.as_primitive::<Float64Type>().values()[..], expected[..], "{axis} of {what}");
        assert_eq!(values.null_count(), 0);
    }
}

#[test]
fn reads_what_zarr_python_writes() {
    let folder = tempfile::tempdir().unwrap();
    python("store.py", &["write".as_ref(), folder.path()]);
    let text = std::fs::read_to_string(folder.path().join("cases.json")).unwrap();
    let text = text.replace("NaN,", "null,").replace("NaN}", "null}");
    let cases: Vec<Value> = serde_json::from_str(&text).unwrap();
    assert!(cases.len() > 60);
    for case in &cases {
        // `missing` is the text "NaN", of which the lines above take nothing.
        check(folder.path(), case, &Disk::default());
        if matches!(case["group"].as_str(), Some("consolidated" | "sharded_start")) {
            check(folder.path(), case, &Disk { is_remote: true, ..Disk::default() });
        }
    }
    refuses(folder.path());
}

fn refuses(folder: &Path) {
    let open = |group: &str, used: &[&str], is_remote| {
        let used: Vec<_> = used.iter().map(|name| name.to_string()).collect();
        let path = folder.join(group).display().to_string();
        Group::open_for(&Disk { is_remote, ..Disk::default() }, &path, &used, None)
    };
    let refused = |group: &str, used: &[&str], kind, parts: &[&str]| {
        let error = open(group, used, false).unwrap_err();
        assert_eq!(error.kind, kind, "{error}");
        parts.iter().for_each(|part| assert!(error.message.contains(part), "{error}: no {part}"));
    };
    // What cannot be read does not matter as long as it is not used.
    let good = open("refused", &["good", "y"], false).unwrap();
    assert_eq!(good.schema().columns.len(), 1);
    use ErrorKind::{Invalid, Unsupported};
    refused("refused", &["good", "gzip"], Unsupported, &["gzip"]);
    refused("refused", &["blosc"], Unsupported, &["blosc"]);
    // Sharded Zarr v3 arrays are supported!
    let sharded = open("refused", &["sharded"], false).unwrap();
    assert_eq!(sharded.schema().columns.len(), 1);
    refused("refused", &["big"], Unsupported, &["big-endian"]);
    refused("refused", &["time"], Unsupported, &["numpy.datetime64"]);
    refused("refused", &["packed"], Unsupported, &["scale_factor"]);
    refused("refused", &["good", "other_chunks"], Unsupported, &["good", "other_chunks", "[2, 3]", "[4, 3]"]);
    refused("refused", &["good", "other_shape"], Unsupported, &["other_shape", "z", "y, x"]);
    let unknown = open("refused", &["god", "y"], false).unwrap();
    assert!(unknown.schema().columns.is_empty());
    let known = ["big", "blosc", "good", "gzip", "other_chunks", "packed", "sharded", "time", "y", "x"];
    assert_eq!(unknown.names(), known);
    refused("format2", &["t"], Unsupported, &["Zarr format 2"]);
    refused("single", &["t"], Invalid, &["single array"]);
    refused("empty", &["t"], Invalid, &["no array"]);
    refused("absent", &["t"], Invalid, &["zarr.json"]);
    let error = open("refused", &["good"], true).unwrap_err();
    assert!(error.message.contains("consolidated metadata"), "{error}");
}

#[test]
fn a_count_of_rows_reads_nothing() {
    let folder = tempfile::tempdir().unwrap();
    python("store.py", &["write".as_ref(), folder.path(), "declared".as_ref()]);
    let (disk, path) = (Disk::default(), folder.path().join("declared").display().to_string());
    let group = Group::open_for(&disk, &path, &["latitude".into()], None).unwrap();
    let mut cells = 0;
    for split in common::splits(&group, &Wanted::default()).unwrap() {
        assert!(split.reads.is_empty());
        let mut decoder = group.decoder(&Wanted::default()).unwrap();
        let mut count = |chunk: &nautilus_core::Chunk<'_>| {
            cells += chunk.shape.cells();
            Ok(())
        };
        decoder.decode(&split, 0, &[], &mut count).unwrap();
    }
    assert_eq!(cells, 5 * 9 * 8);
}

#[test]
fn a_damaged_chunk_is_an_error_that_names_it() {
    let folder = tempfile::tempdir().unwrap();
    python("store.py", &["write".as_ref(), folder.path(), "consolidated".as_ref()]);
    let path = folder.path().join("consolidated");
    let chunk = path.join("t/c/0/0");
    let whole = std::fs::read(&chunk).unwrap();
    let smaller = zstd::bulk::compress(&[0; 8], 1).unwrap();
    for damaged in [&whole[..whole.len() - 3], b"no zstd", &smaller] {
        std::fs::write(&chunk, damaged).unwrap();
        let disk = Disk::default();
        let group = Group::open(&disk, &path.display().to_string(), &["t".into()]).unwrap();
        let error = read_all(&group, &disk, &["t".into()]).err().unwrap();
        assert_eq!(error.kind, ErrorKind::Data, "{error}");
        assert!(error.message.contains("t/c/0/0"), "{error}");
    }
}

/// The cell at `place` in an array of this shape holds its row-major number, modulo 251 in integers; every seventh
/// cell of floats is missing. `store.py check` expects the same.
fn part(grid: &BlockGrid, groups: usize, group: u32, block: u32, arrays: &[(String, ValueType)]) -> ResultPart {
    let (window, mut shape) = (grid.window(), grid.shape(0, block));
    let origin = grid.origin(0, block);
    if let Some(items) = grid.item_axis {
        shape[items] = 1;
    }
    let number = |cell: usize| {
        let place = shape.place(cell);
        let dimensions = (0..window.len()).filter(|at| Some(*at) != grid.item_axis);
        let first = if groups > 0 { group as u64 } else { 0 };
        dimensions.fold(first, |all, at| all * window[at] + origin[at] + place[at] as u64)
    };
    let numbers: Vec<_> = (0..shape.cells()).map(number).collect();
    let column = |(_, value_type): &(String, ValueType)| {
        let is_float = matches!(value_type, ValueType::Float32 | ValueType::Float64);
        let cell = |n: &u64| if is_float && n % 7 != 3 { *n } else { n % 251 };
        let cells: ArrayRef = Arc::new(arrow::array::UInt64Array::from_iter_values(numbers.iter().map(cell)));
        let cells = cast(&cells, &value_type.arrow()).unwrap();
        let mut values = Values::zeros(*value_type, cells.len());
        let bytes = values.as_bytes_mut();
        bytes.copy_from_slice(&cells.to_data().buffers()[0].as_slice()[..bytes.len()]);
        let valid = is_float.then(|| numbers.iter().map(|n| (n % 7 != 3) as u8).collect::<Vec<_>>().into());
        Column { valid, ..Column::dense(values, shape.len()) }
    };
    let columns = arrays.iter().map(column).collect();
    ResultPart { data: ResultData::Block { group, block, shape, columns }, lease: Lease::none() }
}

fn axis(cells: u64, block: u64) -> Axis {
    Axis { starts: (0..cells.div_ceil(block)).map(|at| at * block).chain([cells]).collect() }
}

fn arrays() -> Vec<(String, ValueType)> {
    use ValueType::*;
    [Float32, UInt16, Float64, Int64].iter().map(|of| (format!("a_{}", of.name()), *of)).collect()
}

#[test]
fn zarr_python_reads_what_is_written() {
    let folder = tempfile::tempdir().unwrap();
    let months: ArrayRef = Arc::new(StringArray::from(vec!["2023-05", "2023-06", "2023-07"]));
    let years: ArrayRef = Arc::new(arrow::array::Int32Array::from(vec![2023, 2023, 2024]));
    // Blocks that the end of the window cuts along one, both and no dimension; and those of a Zarr array, whose first
    // dimension is not one of the result.
    let grids = [
        (vec![axis(20, 8), axis(30, 10)], None),
        (vec![axis(20, 8), axis(33, 10)], None),
        (vec![axis(16, 8), axis(30, 10)], None),
        (vec![axis(10, 4), axis(20, 8), axis(33, 10)], Some(0)),
        (vec![axis(5, 8), axis(7, 10)], None),
    ];
    for (at, (axes, item_axis)) in grids.into_iter().enumerate() {
        for keys in [vec![], vec![("month", &months)], vec![("month", &months), ("year", &years)]] {
            let grid = Arc::new(BlockGrid { axes: axes.clone(), item_axis });
            let groups = if keys.is_empty() { 1 } else { 3 };
            let target = folder.path().join(format!("{at}-{}.zarr", keys.len()));
            let dimensions: Vec<_> = ["time", "y", "x"][3 - axes.len()..].iter().map(|d| d.to_string()).collect();
            let keys: Vec<_> = keys.iter().map(|(name, values)| (name.to_string(), (*values).clone())).collect();
            let mut writer = GroupWriter::new(
                target.display().to_string(),
                LocalBlobWriter::arc(),
                &keys,
                groups,
                &grid,
                &dimensions,
                &arrays(),
            )
            .unwrap();
            writer.open().unwrap();
            let mut encoder = writer.encoder().unwrap();
            for group in 0..groups {
                for block in 0..grid.blocks() {
                    writer.add(encoder.encode(part(&grid, keys.len(), group, block, &arrays())).unwrap()).unwrap();
                }
            }
            assert!(!target.exists(), "visible before the commit");
            assert!(writer.commit().unwrap().is_none());

            let first = if keys.is_empty() { vec![] } else { vec![3] };
            let cells = axes[axes.len() - 2..].iter();
            let shape: Vec<u64> =
                first.iter().copied().chain(cells.clone().map(|a| *a.starts.last().unwrap())).collect();
            let chunks: Vec<u64> = first.iter().map(|_| 1).chain(cells.map(|a| a.starts[1])).collect();
            let name = keys.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>().join("_");
            let mut names = vec!["y", "x"];
            if !keys.is_empty() {
                names.insert(0, &name);
            }
            let attributes = match keys.len() {
                0 => json!({}),
                1 => json!({"month": ["2023-05", "2023-06", "2023-07"]}),
                _ => json!({"month": ["2023-05", "2023-06", "2023-07"], "year": [2023, 2023, 2024]}),
            };
            let types: serde_json::Map<_, _> = arrays().iter().map(|(name, of)| (name.clone(), json!(of))).collect();
            let expected = json!({
                "attributes": attributes, "arrays": types, "shape": shape, "chunks": chunks, "dimensions": names,
            });
            std::fs::write(folder.path().join(format!("{at}-{}.zarr.json", keys.len())), expected.to_string()).unwrap();
            python("store.py", &["check".as_ref(), &target]);

            // This crate reads it back, both locally and via inline consolidated metadata (remote mode).
            let used = ["a_float32".to_string(), "a_uint16".to_string()];
            for is_remote in [false, true] {
                let disk = Disk { is_remote, ..Disk::default() };
                let group = Group::open_for(&disk, &target.display().to_string(), &used, None).unwrap();
                let whole = read_all(&group, &disk, &used).unwrap();
                let is_valid = |at: usize| (at % 7 != 3) as u8;
                assert!(whole[0].valid.iter().enumerate().all(|(at, valid)| *valid == is_valid(at)));
                assert!(whole[1].valid.iter().all(|valid| *valid == 1));
            }
        }
    }
}

#[test]
fn what_cannot_be_written_is_refused() {
    let folder = tempfile::tempdir().unwrap();
    let names = ["y".to_string(), "x".to_string()];
    let new = |target: &str, axes: Vec<Axis>| {
        let grid = Arc::new(BlockGrid { axes, item_axis: None });
        GroupWriter::new(target, LocalBlobWriter::arc(), &[], 1, &grid, &names, &arrays()).map(|writer| (writer, grid))
    };
    // A window that begins inside a block is rechunked cleanly instead of refused.
    let shifted = Axis { starts: vec![0, 3, 11] };
    assert!(new(&folder.path().join("a").display().to_string(), vec![axis(8, 4), shifted]).is_ok());

    // A shard shape that is not a multiple of the chunk shape is refused.
    let (writer, _) =
        new(&folder.path().join("bad_shard").display().to_string(), vec![axis(8, 4), axis(8, 4)]).unwrap();
    let error = writer.with_shard_shape(Some(vec![6, 8])).err().unwrap();
    assert!(error.message.contains("multiple"), "{error}");

    let (mut writer, _) = new("http://example.com/a.zarr", vec![axis(8, 4), axis(8, 4)]).unwrap();
    assert!(writer.open().unwrap_err().message.contains("only local files"));

    let (mut writer, _) = new(&folder.path().display().to_string(), vec![axis(8, 4), axis(8, 4)]).unwrap();
    assert!(writer.open().unwrap_err().message.contains("exists already"));

    // A missing integer cannot be told from a number.
    let target = folder.path().join("b").display().to_string();
    let (mut writer, grid) = new(&target, vec![axis(8, 4), axis(8, 4)]).unwrap();
    writer.open().unwrap();
    let mut missing = part(&grid, 0, 0, 0, &arrays());
    let ResultData::Block { columns, .. } = &mut missing.data else { unreachable!() };
    let cells = each_type!(&columns[1].values, cells => cells.len());
    columns[1].valid = Some(vec![0; cells].into());
    let error = writer.encoder().unwrap().encode(missing).unwrap_err();
    assert!(error.message.contains("a_uint16"), "{error}");
    // A sink that is dropped leaves nothing.
    drop(writer);
    assert_eq!(folder.path().read_dir().unwrap().count(), 0);
}

#[test]
fn coordinates_are_fetched_in_one_parallel_read_call() {
    use std::sync::Mutex;

    struct CountingDisk {
        inner: Disk,
        batches: Mutex<Vec<Vec<String>>>,
    }
    impl nautilus_core::Fetch for CountingDisk {
        fn read(&self, reads: &[nautilus_core::ReadRange]) -> nautilus_core::Result<Vec<bytes::Bytes>> {
            self.batches.lock().unwrap().push(reads.iter().map(|r| r.object.to_string()).collect());
            self.inner.read(reads)
        }
        fn list(&self, address: &str) -> nautilus_core::Result<Vec<(String, u64)>> {
            self.inner.list(address)
        }
        fn list_recursive(&self, address: &str) -> nautilus_core::Result<Vec<(String, u64)>> {
            self.inner.list_recursive(address)
        }
        fn folders(&self, address: &str) -> nautilus_core::Result<Vec<String>> {
            self.inner.folders(address)
        }
    }

    let folder = tempfile::tempdir().unwrap();
    python("store.py", &["write".as_ref(), folder.path(), "declared".as_ref()]);
    let path = folder.path().join("declared").display().to_string();
    let disk = CountingDisk { inner: Disk::default(), batches: Mutex::new(vec![]) };
    let used = ["time".to_string(), "latitude".to_string(), "longitude".to_string(), "neither".to_string()];
    let _group = Group::open_for(&disk, &path, &used, None).unwrap();

    // Every 1-D coordinate chunk across all 3 axes (`time`, `latitude`, `longitude`) must arrive in a single batched `read`.
    let batches = disk.batches.lock().unwrap();
    let coord_batches: Vec<&Vec<String>> = batches
        .iter()
        .filter(|b| {
            b.iter()
                .any(|obj| obj.contains("/time/c/") || obj.contains("/latitude/c/") || obj.contains("/longitude/c/"))
        })
        .collect();
    assert_eq!(coord_batches.len(), 1, "expected 1 batched read for all 3 coordinates, got: {coord_batches:?}");
    let batch = coord_batches[0];
    assert!(batch.iter().any(|o| o.contains("/time/c/")), "{batch:?}");
    assert!(batch.iter().any(|o| o.contains("/latitude/c/")), "{batch:?}");
    assert!(batch.iter().any(|o| o.contains("/longitude/c/")), "{batch:?}");
}
