//! A process that dies while it writes a file.

#[path = "../../nautilus-zarr/tests/common/mod.rs"]
mod common;

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use arrow::array::{Int64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use common::{Disk, Random, killed_after, read_all, step, target_of_child};
use nautilus_core::{Lease, Result, ResultData, ResultPart, Sink, Source, Values};
use nautilus_parquet::{FileWriter, Files};

const PARTS: i64 = 60;
/// Two parts are more than the writer puts together, so that it writes before the end.
const ROWS: i64 = 40_000;

/// Writes the numbers from 0 on.
fn write(target: &Path, step: fn()) -> Result<()> {
    let schema = Arc::new(Schema::new(vec![Field::new("n", DataType::Int64, false)]));
    let mut writer = FileWriter::new(target, schema.clone());
    writer.open()?;
    let mut encoder = writer.encoder()?;
    step();
    for part in 0..PARTS {
        let numbers = Int64Array::from_iter_values(part * ROWS..(part + 1) * ROWS);
        let data = ResultData::Table(RecordBatch::try_new(schema.clone(), vec![Arc::new(numbers)])?);
        writer.add(encoder.encode(ResultPart { data, lease: Lease::none() })?)?;
        step();
    }
    writer.commit()?;
    step();
    Ok(())
}

fn assert_whole(target: &Path) {
    let disk = Disk::default();
    let mut files = Files::open(&disk, &target.display().to_string()).unwrap();
    files.load(&disk, &[0]).unwrap();
    let whole = read_all(&files, &disk, &["n".into()]).unwrap();
    let Values::Int64(cells) = &whole[0].values else { panic!() };
    assert_eq!(cells.len() as i64, PARTS * ROWS);
    assert!(cells.iter().enumerate().all(|(at, cell)| *cell == at as i64));
}

/// Does nothing unless [`killed_after`] has started this process.
#[test]
fn child() {
    if let Some(target) = target_of_child() {
        write(&target, step).unwrap();
    }
}

#[test]
fn a_killed_run_leaves_nothing_that_opens_and_the_next_one_is_right() {
    let folder = tempfile::tempdir().unwrap();
    let target = folder.path().join("out.parquet");
    let steps = PARTS as usize + 2;
    let mut random = Random(6);
    let mut remains = 0;
    for round in 0..40 {
        // Every fourth time in the commit or right before or after it.
        let at = if round % 4 == 0 { steps - 1 } else { 1 + random.below(steps as u64) as usize };
        killed_after("child", &target, at, Duration::from_micros(random.below(1500)));
        if target.exists() {
            // It died after the commit, or was not fast enough to die before it.
            assert_whole(&target);
        } else {
            remains += 1;
            assert_eq!(folder.path().read_dir().unwrap().count(), 1);
            // Whoever reads the folder finds no Parquet file in it.
            let found = Files::open(&Disk::default(), &folder.path().display().to_string());
            assert!(found.unwrap_err().message.contains("no *.parquet files"));
            write(&target, || ()).unwrap();
            assert_whole(&target);
            assert_eq!(folder.path().read_dir().unwrap().count(), 1, "the remains are still there");
        }
        std::fs::remove_file(&target).unwrap();
    }
    assert!(remains > 5, "only {remains} of 40 processes died before the end");
}
