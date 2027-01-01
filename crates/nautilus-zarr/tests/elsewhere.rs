//! Chunks that a process without the sink compresses, and what the process of the sink makes of them.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{ArrayRef, RecordBatch, StringArray};
use arrow::datatypes::Schema;
use bytes::Bytes;
use nautilus_core::{
    Axis, BlockGrid, Column, Encoded, ErrorKind, Lease, LocalBlobWriter, ResultData, ResultPart, Sink, ValueType,
    Values,
};
use nautilus_zarr::GroupWriter;

fn axis(cells: u64, block: u64) -> Axis {
    Axis { starts: (0..cells.div_ceil(block)).map(|at| at * block).chain([cells]).collect() }
}

/// A float array, which says a missing cell as NaN, and an integer array.
fn arrays() -> Vec<(String, ValueType)> {
    vec![("mean".to_string(), ValueType::Float32), ("count".to_string(), ValueType::Int64)]
}

/// The part of one group and block. Its cells count up from a number of its own, so that no two chunks are equal,
/// and every fifth mean is missing.
fn part(grid: &BlockGrid, group: u32, block: u32) -> ResultPart {
    let mut shape = grid.shape(0, block);
    if let Some(items) = grid.item_axis {
        shape[items] = 1;
    }
    let first = (group * grid.blocks() + block) as usize * 1000;
    let numbers = first..first + shape.cells();
    let mean: Vec<f32> = numbers.clone().map(|number| number as f32 / 8.0).collect();
    let valid: Vec<u8> = numbers.clone().map(|number| (number % 5 != 2) as u8).collect();
    let count: Vec<i64> = numbers.map(|number| number as i64).collect();
    let columns = vec![
        Column { valid: Some(valid.into()), ..Column::dense(Values::Float32(mean.into()), shape.len()) },
        Column::dense(Values::Int64(count.into()), shape.len()),
    ];
    ResultPart { data: ResultData::Block { group, block, shape, columns }, lease: Lease::none() }
}

/// The name, the bytes and the cells of a part that is written.
fn report(part: &Encoded) -> (&str, u64, u64) {
    let Encoded::Written { name, bytes, cells } = part else { panic!("{part:?} is not written") };
    (name.as_str(), *bytes, *cells)
}

/// A part as another process sends it, with a chunk at each of these paths.
fn sent(paths: &[&str]) -> Encoded {
    let chunks = paths.iter().map(|path| (path.to_string(), Bytes::from_static(b"chunk"))).collect();
    Encoded::Files { name: "0/0".to_string(), files: chunks, cells: 80 }
}

/// Every file below `root`, by its path from there.
fn files(root: &Path) -> BTreeMap<String, Vec<u8>> {
    let (mut found, mut folders) = (BTreeMap::new(), vec![root.to_owned()]);
    while let Some(folder) = folders.pop() {
        for entry in folder.read_dir().unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
            } else {
                found.insert(path.strip_prefix(root).unwrap().display().to_string(), std::fs::read(&path).unwrap());
            }
        }
    }
    found
}

#[test]
fn chunks_of_another_process_are_stored_as_those_that_are_encoded_here() {
    let folder = tempfile::tempdir().unwrap();
    let months: ArrayRef = Arc::new(StringArray::from(vec!["2023-05", "2023-06"]));
    // Chunks that the end of the arrays cuts along both dimensions, and blocks of a source whose first dimension is
    // not one of the result. With each, the place of the last block.
    let grids =
        [(vec![axis(20, 8), axis(33, 10)], None, "2/3"), (vec![axis(3, 1), axis(16, 8), axis(30, 10)], Some(0), "1/2")];
    for (at, (axes, item_axis, last)) in grids.into_iter().enumerate() {
        for keys in [vec![], vec![("month".to_string(), months.clone())]] {
            let groups = if keys.is_empty() { 1 } else { 2 };
            let dimensions: Vec<_> = ["time", "y", "x"][3 - axes.len()..].iter().map(|d| d.to_string()).collect();
            let grid = Arc::new(BlockGrid { axes: axes.clone(), item_axis });
            let new = |name: &str| {
                let target = folder.path().join(format!("{at}-{}-{name}.zarr", keys.len()));
                let uri = target.display().to_string();
                (
                    GroupWriter::new(uri, LocalBlobWriter::arc(), &keys, groups, &grid, &dimensions, &arrays())
                        .unwrap(),
                    target,
                )
            };
            let ((mut here, here_target), (mut there, there_target)) = (new("here"), new("there"));
            here.open().unwrap();
            there.open().unwrap();
            // The sink as another process has it: made from the same plan and never opened.
            let (unopened, _) = new("there");
            let (mut encoder, mut storer) = (here.encoder().unwrap(), there.encoder().unwrap());
            let mut elsewhere = unopened.encoder_elsewhere().unwrap();
            let mut reported = 0;
            for group in 0..groups {
                for block in 0..grid.blocks() {
                    let written = encoder.encode(part(&grid, group, block)).unwrap();
                    let crossing = elsewhere.encode(part(&grid, group, block)).unwrap();
                    let Encoded::Files { name, files: chunks, .. } = &crossing else {
                        panic!("{crossing:?} has no files")
                    };
                    let paths: Vec<_> = chunks.iter().map(|(path, _)| path.clone()).collect();
                    let expected: Vec<_> = arrays().iter().map(|(array, _)| format!("{array}/c/{name}")).collect();
                    assert_eq!(paths, expected);
                    let stored = storer.store(crossing).unwrap();
                    assert_eq!(report(&stored), report(&written));
                    reported += report(&stored).1;
                    here.add(written).unwrap();
                    there.add(stored).unwrap();
                }
            }
            here.commit().unwrap();
            there.commit().unwrap();

            let (here, there) = (files(&here_target), files(&there_target));
            assert_eq!(here.keys().collect::<Vec<_>>(), there.keys().collect::<Vec<_>>());
            for (path, bytes) in &here {
                assert!(there[path] == *bytes, "{path} of grid {at} with {} keys differs", keys.len());
            }
            let last = if keys.is_empty() { last.to_string() } else { format!("1/{last}") };
            assert!(there.contains_key(&format!("count/c/{last}")), "{:?}", there.keys());
            let chunks = there.iter().filter(|(path, _)| path.contains("/c/"));
            assert_eq!(reported, chunks.map(|(_, bytes)| bytes.len() as u64).sum::<u64>());
            assert_eq!(folder.path().read_dir().unwrap().count(), 2 * (1 + at * 2 + keys.len()), "only the outputs");
        }
    }
}

#[test]
fn an_encoder_elsewhere_needs_no_open_sink_and_touches_no_file() {
    let folder = tempfile::tempdir().unwrap();
    let grid = Arc::new(BlockGrid { axes: vec![axis(16, 8), axis(20, 10)], item_axis: None });
    let dimensions = ["y".to_string(), "x".to_string()];
    let target = folder.path().join("out.zarr");
    let writer =
        GroupWriter::new(target.display().to_string(), LocalBlobWriter::arc(), &[], 1, &grid, &dimensions, &arrays())
            .unwrap();
    let mut elsewhere = writer.encoder_elsewhere().unwrap();
    for block in 0..grid.blocks() {
        let encoded = elsewhere.encode(part(&grid, 0, block)).unwrap();
        assert!(matches!(&encoded, Encoded::Files { files, cells: 80, .. } if files.len() == 2), "{encoded:?}");
    }
    // It has no place to write what another process sends, and does not pass it on as if it were written.
    assert_eq!(elsewhere.store(sent(&["mean/c/0/0"])).unwrap_err().kind, ErrorKind::Internal);
    drop((elsewhere, writer));
    assert_eq!(folder.path().read_dir().unwrap().count(), 0);

    // A target that exists is for the process of the sink to refuse.
    std::fs::write(&target, "mine").unwrap();
    let writer =
        GroupWriter::new(target.display().to_string(), LocalBlobWriter::arc(), &[], 1, &grid, &dimensions, &arrays())
            .unwrap();
    writer.encoder_elsewhere().unwrap().encode(part(&grid, 0, 0)).unwrap();
    drop(writer);
    assert_eq!(std::fs::read(&target).unwrap(), b"mine");
    assert_eq!(folder.path().read_dir().unwrap().count(), 1);
}

#[test]
fn a_path_that_leaves_the_output_is_refused_before_anything_is_written() {
    let folder = tempfile::tempdir().unwrap();
    let grid = Arc::new(BlockGrid { axes: vec![axis(16, 8), axis(20, 10)], item_axis: None });
    let dimensions = ["y".to_string(), "x".to_string()];
    let (target, staged) = (folder.path().join("out.zarr"), folder.path().join("out.zarr.partial"));
    let mut writer =
        GroupWriter::new(target.display().to_string(), LocalBlobWriter::arc(), &[], 1, &grid, &dimensions, &arrays())
            .unwrap();
    writer.open().unwrap();
    let mut encoder = writer.encoder().unwrap();

    // An absolute path inside the folder of the test, so that a check that fails writes nowhere else.
    let outside = folder.path().join("o").display().to_string();
    for bad in [outside.as_str(), "../o", "mean/../../o", "mean/c//0", "mean/c/0/", "", "./mean/c/0", "mean/./0"] {
        // The chunk in front of it is a good one, and is not written either.
        let error = encoder.store(sent(&["mean/c/0/0", bad])).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Internal, "{bad:?}: {error}");
        assert!(error.message.contains(&format!("{bad:?}")), "{bad:?}: {error}");
        assert_eq!(staged.read_dir().unwrap().count(), 0, "{bad:?}");
        assert_eq!(folder.path().read_dir().unwrap().count(), 1, "{bad:?}");
    }

    // Only chunks can be stored, and the sink takes none in that is not.
    let table = Encoded::Table(RecordBatch::new_empty(Arc::new(Schema::empty())));
    assert_eq!(encoder.store(table).unwrap_err().kind, ErrorKind::Internal);
    let stored_already = Encoded::Written { name: "0/0".to_string(), bytes: 5, cells: 80 };
    assert_eq!(encoder.store(stored_already).unwrap_err().kind, ErrorKind::Internal);
    assert_eq!(writer.add(sent(&["mean/c/0/0"])).unwrap_err().kind, ErrorKind::Internal);
    assert_eq!(staged.read_dir().unwrap().count(), 0);

    let stored = encoder.store(sent(&["mean/c/0/0", "count/c/0/0"])).unwrap();
    assert_eq!(report(&stored), ("0/0", 10, 80));
    assert_eq!(std::fs::read(staged.join("mean/c/0/0")).unwrap(), b"chunk");
    assert_eq!(std::fs::read(staged.join("count/c/0/0")).unwrap(), b"chunk");
    writer.add(stored).unwrap();
}
