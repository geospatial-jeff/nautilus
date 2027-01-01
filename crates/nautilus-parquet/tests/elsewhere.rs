//! Tables that a process without the sink encodes, and what the process of the sink makes of them.

use std::sync::Arc;

use arrow::array::{Float64Array, Int64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use nautilus_core::{Encoded, ErrorKind, Lease, LocalBlobWriter, ResultData, ResultPart, Shape, Sink};
use nautilus_parquet::FileWriter;

/// Rows with the keys from `first` on. Every third mean is missing.
fn table(first: i64, rows: i64) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int64, false),
        Field::new("mean", DataType::Float64, true),
    ]));
    let keys = Int64Array::from_iter_values(first..first + rows);
    let means = Float64Array::from_iter((first..first + rows).map(|row| (row % 3 != 1).then_some(row as f64 / 4.0)));
    RecordBatch::try_new(schema, vec![Arc::new(keys) as _, Arc::new(means) as _]).unwrap()
}

fn part(first: i64, rows: i64) -> ResultPart {
    ResultPart { data: ResultData::Table(table(first, rows)), lease: Lease::none() }
}

#[test]
fn tables_of_another_process_are_written_as_those_that_are_encoded_here() {
    let folder = tempfile::tempdir().unwrap();
    let (here_target, there_target) = (folder.path().join("here.parquet"), folder.path().join("there.parquet"));
    let (mut here, mut there) = (
        FileWriter::new(here_target.display().to_string(), LocalBlobWriter::arc()),
        FileWriter::new(there_target.display().to_string(), LocalBlobWriter::arc()),
    );
    here.open().unwrap();
    there.open().unwrap();
    // The sink as another process has it: never opened.
    let unopened = FileWriter::new(there_target.display().to_string(), LocalBlobWriter::arc());
    let (mut encoder, mut storer) = (here.encoder().unwrap(), there.encoder().unwrap());
    let mut elsewhere = unopened.encoder_elsewhere().unwrap();
    // Parts of any size, one of them without rows.
    for (first, rows) in [(0, 3), (3, 0), (3, 5)] {
        here.add(encoder.encode(part(first, rows)).unwrap()).unwrap();
        let crossing = elsewhere.encode(part(first, rows)).unwrap();
        let stored = storer.store(crossing).unwrap();
        assert!(matches!(&stored, Encoded::Table(found) if *found == table(first, rows)), "{stored:?}");
        there.add(stored).unwrap();
    }
    here.commit().unwrap();
    there.commit().unwrap();
    assert!(std::fs::read(&here_target).unwrap() == std::fs::read(&there_target).unwrap());
    assert_eq!(folder.path().read_dir().unwrap().count(), 2, "only the outputs");
}

#[test]
fn an_encoder_elsewhere_needs_no_open_sink_and_touches_no_file() {
    let folder = tempfile::tempdir().unwrap();
    let writer = FileWriter::new(folder.path().join("out.parquet").display().to_string(), LocalBlobWriter::arc());
    let mut elsewhere = writer.encoder_elsewhere().unwrap();
    let encoded = elsewhere.encode(part(0, 4)).unwrap();
    assert!(matches!(&encoded, Encoded::Table(found) if *found == table(0, 4)), "{encoded:?}");

    // What is no table is refused where it is made, before it is sent to the sink.
    let data = ResultData::Block { group: 0, block: 0, shape: Shape::new(&[1]), columns: vec![] };
    let error = elsewhere.encode(ResultPart { data, lease: Lease::none() }).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(error.message.contains("use Zarr"), "{error}");

    drop((elsewhere, writer));
    assert_eq!(folder.path().read_dir().unwrap().count(), 0);
}
