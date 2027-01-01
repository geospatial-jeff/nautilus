//! Tables that a process without the sink encodes, and what the process of the sink makes of them.

use std::path::Path;
use std::sync::Arc;

use arrow::array::{Float64Array, Int64Array, RecordBatch};
use arrow::compute::{concat_batches, sort_to_indices, take_record_batch};
use arrow::datatypes::{DataType, Field, Schema};
use bytes::Bytes;
use nautilus_core::{Encoded, ErrorKind, Lease, ResultData, ResultPart, Shape, Sink};
use nautilus_parquet::FileWriter;
use parquet::arrow::arrow_reader::{ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
use parquet::file::metadata::PageIndexPolicy;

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

/// The file that the sink makes of these parts, each a first key and a number of rows, if `elsewhere` tells which of them
/// another process encodes.
fn written(target: &Path, parts: &[(i64, i64)], elsewhere: impl Fn(usize) -> bool) -> Bytes {
    let mut sink = FileWriter::new(target, table(0, 0).schema());
    sink.open().unwrap();
    // The sink as another process has it: never opened.
    let unopened = FileWriter::new(target, table(0, 0).schema());
    let (mut here, mut there) = (sink.encoder().unwrap(), unopened.encoder_elsewhere().unwrap());
    let mut by_encoders = 0;
    for (at, &(first, rows)) in parts.iter().enumerate() {
        let encoded = match elsewhere(at) {
            true => here.store(there.encode(part(first, rows)).unwrap()),
            false => here.encode(part(first, rows)),
        };
        let encoded = encoded.unwrap();
        let Encoded::Written { bytes, cells, .. } = &encoded else { panic!("{encoded:?} is not written") };
        assert_eq!(*cells, rows as u64);
        by_encoders += bytes;
        sink.add(encoded).unwrap();
    }
    assert!(!target.exists(), "visible before the commit");
    sink.commit().unwrap();
    let bytes = std::fs::read(target).unwrap();
    assert_eq!(by_encoders + sink.bytes_written(), bytes.len() as u64);
    bytes.into()
}

/// Parts of any size: some are a row group or more of their own, the others are put together, and one has no rows.
#[test]
fn a_file_is_the_same_whichever_process_encodes_a_part() {
    let folder = tempfile::tempdir().unwrap();
    let sizes = [3, 200_000, 0, 40_000, 30_000, 61_440, 1_100_000, 7];
    let mut first = 0;
    let parts = sizes.map(|rows| {
        first += rows;
        (first - rows, rows)
    });
    let here = written(&folder.path().join("here.parquet"), &parts, |_| false);
    let mixed = written(&folder.path().join("mixed.parquet"), &parts, |at| at % 2 == 1);
    assert!(here == written(&folder.path().join("there.parquet"), &parts, |_| true) && here == mixed);
    assert_eq!(folder.path().read_dir().unwrap().count(), 3, "only the outputs");

    let options = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Required);
    let reader = ParquetRecordBatchReaderBuilder::try_new_with_options(here, options).unwrap();
    assert_eq!(*reader.schema(), table(0, 0).schema());
    let groups: Vec<_> = reader.metadata().row_groups().iter().map(|group| group.num_rows()).collect();
    // The small parts up to the one that fills a group, and the rest at the end. No group has more than 2^20 rows.
    assert_eq!(groups, [200_000, 70_003, 61_440, 1 << 20, 1_100_000 - (1 << 20), 7]);
    let found: Vec<_> = reader.build().unwrap().map(|batch| batch.unwrap()).collect();
    let found = concat_batches(&table(0, 0).schema(), &found).unwrap();
    let order = sort_to_indices(found.column(0), None, None).unwrap();
    assert!(take_record_batch(&found, &order).unwrap() == table(0, first));
}

#[test]
fn a_result_without_rows_is_a_file_with_its_columns() {
    let folder = tempfile::tempdir().unwrap();
    let file = written(&folder.path().join("out.parquet"), &[], |_| false);
    let reader = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
    assert_eq!((reader.schema(), reader.metadata().num_row_groups()), (&table(0, 0).schema(), 0));
}

/// The process of the sink keeps room for a part as it is in memory, see `deal::largest_payload`.
#[test]
fn a_part_that_cannot_be_compressed_takes_no_more_room_than_its_cells() {
    const ROWS: i64 = 150_000;
    let mixed = |row: i64| (row as u64 ^ 0x5bd1_e995).wrapping_mul(0xff51_afd7_ed55_8ccd).rotate_left(31) as i64;
    let keys = Int64Array::from_iter_values((0..ROWS).map(mixed));
    let means = Float64Array::from_iter((0..ROWS).map(|row| (row % 3 != 1).then_some(mixed(row) as f64)));
    let cells = RecordBatch::try_new(table(0, 0).schema(), vec![Arc::new(keys) as _, Arc::new(means) as _]).unwrap();
    let writer = FileWriter::new("out.parquet".as_ref(), table(0, 0).schema());
    let part = ResultPart { data: ResultData::Table(cells), lease: Lease::none() };
    let Encoded::Rows { rows, bytes } = writer.encoder_elsewhere().unwrap().encode(part).unwrap() else { panic!() };
    assert_eq!(rows, ROWS as u64);
    // A cell of eight bytes and the entry of its mask, in two columns.
    assert!(bytes.len() as i64 <= 2 * 9 * ROWS, "{} bytes", bytes.len());
}

#[test]
fn what_is_no_row_group_of_this_file_is_an_error() {
    let folder = tempfile::tempdir().unwrap();
    let mut sink = FileWriter::new(&folder.path().join("out.parquet"), table(0, 0).schema());
    sink.open().unwrap();
    let mut encoder = sink.encoder().unwrap();
    let wrong = || Encoded::Rows { rows: 1, bytes: Bytes::from_static(b"PAR1 no file PAR1") };
    let error = encoder.store(wrong()).unwrap_err();
    assert!(error.message.contains("out.parquet: "), "{error}");
    let other =
        RecordBatch::try_from_iter([("other", Arc::new(Int64Array::from_iter_values(0..70_000)) as _)]).unwrap();
    let made = encoder.encode(ResultPart { data: ResultData::Table(other), lease: Lease::none() });
    assert!(made.unwrap_err().message.contains("column descriptor mismatch"));
    // Only what an encoder has written is for the sink.
    assert_eq!(sink.add(wrong()).unwrap_err().kind, ErrorKind::Internal);
    drop((encoder, sink));
    assert_eq!(folder.path().read_dir().unwrap().count(), 0);
}

#[test]
fn an_encoder_elsewhere_needs_no_open_sink_and_touches_no_file() {
    let folder = tempfile::tempdir().unwrap();
    let writer = FileWriter::new(&folder.path().join("out.parquet"), table(0, 0).schema());
    let mut elsewhere = writer.encoder_elsewhere().unwrap();
    let encoded = elsewhere.encode(part(0, 4)).unwrap();
    assert!(matches!(&encoded, Encoded::Table(found) if *found == table(0, 4)), "{encoded:?}");

    // What is no table is refused where it is made, before it is sent to the sink.
    let data = ResultData::Block { group: 0, block: 0, shape: Shape::new(&[1]), columns: vec![] };
    let error = elsewhere.encode(ResultPart { data, lease: Lease::none() }).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(error.message.contains("use Zarr"), "{error}");

    assert_eq!(elsewhere.store(encoded).unwrap_err().kind, ErrorKind::Internal);

    drop((elsewhere, writer));
    assert_eq!(folder.path().read_dir().unwrap().count(), 0);
}
