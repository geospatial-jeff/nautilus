//! Reading what pyarrow writes, compared with what pyarrow reads, and the other way round.

#[path = "../../nautilus-zarr/tests/common/mod.rs"]
mod common;

use std::path::Path;
use std::sync::Arc;

use arrow::array::{Float64Array, Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use common::{Disk, assert_equal, names, python, read_all, splits};
use nautilus_core::{Encoded, ErrorKind, Lease, LocalBlobWriter, ResultData, ResultPart, Sink, Source, Wanted};
use nautilus_parquet::{FileWriter, Files};
use serde_json::{Value, json};

fn open(disk: &Disk, folder: &Path, name: &str) -> nautilus_core::Result<Files> {
    let mut files = Files::open(disk, &folder.join(name).display().to_string())?;
    let all: Vec<_> = (0..files.schema().items as u32).collect();
    files.load(disk, &all)?;
    Ok(files)
}

#[test]
fn reads_what_pyarrow_writes() {
    let folder = tempfile::tempdir().unwrap();
    python("files.py", &["write".as_ref(), folder.path()]);
    let text = std::fs::read(folder.path().join("cases.json")).unwrap();
    let cases: Vec<Value> = serde_json::from_slice(&text).unwrap();
    for case in &cases {
        let (name, columns, disk) = (case["name"].as_str().unwrap(), names(&case["columns"]), Disk::default());
        let files = open(&disk, folder.path(), name).unwrap();
        assert_eq!(files.grid().window(), [case["rows"].as_u64().unwrap()]);
        for column in &columns {
            let known = files.schema().column(column).unwrap();
            let range: Option<(i64, i64)> = serde_json::from_value(case["ranges"][column].clone()).unwrap();
            assert_eq!(known.range, range, "{column} of {name}");
            assert_eq!(known.missing, case["nulls"][column] != 0, "{column} of {name}");
        }
        // In another order than that of the file.
        let turned: Vec<_> = columns.iter().rev().cloned().collect();
        for (column, whole) in turned.iter().zip(read_all(&files, &disk, &turned).unwrap()) {
            assert_equal(&whole, &folder.path().join(format!("{name}-{column}")), &format!("{column} of {name}"));
        }
    }
    reads_only_what_is_used(folder.path());
    refuses(folder.path());
}

fn reads_only_what_is_used(folder: &Path) {
    let disk = Disk::default();
    let files = open(&disk, folder, "types0").unwrap();
    let footers: u64 = disk.reads.lock().unwrap().drain(..).map(|read| read.size).sum();
    assert!(footers <= 2 * 65_536, "{footers} bytes to open two files");

    let wanted = Wanted { columns: vec!["float64".into(), "int32".into()], ..Wanted::default() };
    let of_two = splits(&files, &wanted).unwrap();
    // What pyarrow says of the places of the column chunks, by way of the footers.
    let mut expected = vec![];
    for part in ["0.parquet", "1.parquet"] {
        let path = folder.join("types0").join(part);
        let file = std::fs::File::open(&path).unwrap();
        let metadata = parquet::file::metadata::ParquetMetaDataReader::new().parse_and_finish(&file).unwrap();
        for group in metadata.row_groups() {
            for name in &wanted.columns {
                let chunk = group.columns().iter().find(|chunk| chunk.column_path().string() == *name).unwrap();
                let (start, length) = chunk.byte_range();
                expected.push((path.display().to_string(), start..start + length));
            }
        }
    }
    let reads = of_two.iter().flat_map(|split| &split.reads);
    let reads: Vec<_> = reads.map(|read| (read.object.to_string(), read.range.clone().unwrap())).collect();
    assert_eq!(reads, expected);
    // The decoder needs nothing else: it gets only these bytes, and `Fetched` refuses any other.
    read_all(&files, &disk, &wanted.columns).unwrap();
    assert_eq!(disk.reads.lock().unwrap().len(), expected.len());

    // A count of rows needs no column.
    let mut rows = 0;
    for split in splits(&files, &Wanted::default()).unwrap() {
        assert!(split.reads.is_empty());
        let mut count = |chunk: &nautilus_core::Chunk<'_>| {
            rows += chunk.shape.cells() as u64;
            Ok(())
        };
        files.decoder(&Wanted::default()).unwrap().decode(&split, 0, &[], &mut count).unwrap();
    }
    assert_eq!([rows], files.grid().window()[..]);
}

fn refuses(folder: &Path) {
    let disk = Disk::default();
    let used = |name: &str| Wanted { columns: vec![name.into()], ..Wanted::default() };
    let refused = |error: nautilus_core::Error, kind, parts: &[&str]| {
        assert_eq!(error.kind, kind, "{error}");
        parts.iter().for_each(|part| assert!(error.message.contains(part), "{error}: no {part}"));
    };
    let odd = open(&disk, folder, "odd").unwrap();
    refused(splits(&odd, &used("list")).unwrap_err(), ErrorKind::Unsupported, &["nested", "list"]);
    refused(splits(&odd, &used("kei")).unwrap_err(), ErrorKind::Invalid, &["kei"]);
    let gzip = open(&disk, folder, "gzip.parquet").unwrap();
    refused(splits(&gzip, &used("key")).unwrap_err(), ErrorKind::Unsupported, &["gzip.parquet", "GZIP", "key"]);
    let differ = open(&disk, folder, "differ").unwrap();
    let names: Vec<_> = differ.schema().columns.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["key", "text", "other"]);
    assert!(differ.schema().column("text").unwrap().missing);
    assert!(differ.schema().column("other").unwrap().missing);
    refused(open(&disk, folder, "conflict").unwrap_err(), ErrorKind::Unsupported, &["a.parquet", "b.parquet", "key"]);
    refused(open(&disk, folder, "none").unwrap_err(), ErrorKind::Invalid, &["no *.parquet files"]);

    // A file that does not state a range has none. Any range is true of an empty one, and 0 to 0 the smallest.
    let silent = open(&disk, folder, "silent.parquet").unwrap();
    assert_eq!(silent.schema().column("key").unwrap().range, None);
    assert!(silent.schema().column("key").unwrap().missing, "nothing says that it has no nulls");
    let empty = open(&disk, folder, "empty.parquet").unwrap();
    assert_eq!((empty.grid().window(), empty.schema().column("key").unwrap().range), (vec![0], Some((0, 0))));
    read_all(&empty, &disk, &["key".into()]).unwrap();

    // A file that was cut while it was copied.
    let whole = std::fs::read(folder.join("silent.parquet")).unwrap();
    std::fs::write(folder.join("cut.parquet"), &whole[..whole.len() - 9]).unwrap();
    refused(open(&disk, folder, "cut.parquet").unwrap_err(), ErrorKind::Data, &["cut.parquet"]);
}

#[test]
fn pyarrow_reads_what_is_written() {
    let folder = tempfile::tempdir().unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("month", DataType::Utf8, true),
        Field::new("key", DataType::Int64, false),
        Field::new("mean", DataType::Float64, true),
    ]));
    let part = |month: &str, rows: i64| {
        let month = StringArray::from(vec![month; rows as usize]);
        let mean = Float64Array::from_iter((0..rows).map(|row| (row % 3 != 1).then_some(row as f64 / 4.0)));
        let columns =
            vec![Arc::new(month) as _, Arc::new(Int64Array::from_iter_values(0..rows)) as _, Arc::new(mean) as _];
        RecordBatch::try_new(schema.clone(), columns).unwrap()
    };
    // Parts of any size, and a result without rows, which arrives as one part.
    for (at, sizes) in [vec![3, 0, 5], vec![0]].into_iter().enumerate() {
        let target = folder.path().join(format!("{at}.parquet"));
        let mut writer = FileWriter::new(target.display().to_string(), LocalBlobWriter::arc());
        writer.open().unwrap();
        let (mut months, mut keys, mut means) = (vec![], vec![], vec![]);
        for (number, &rows) in sizes.iter().enumerate() {
            let month = format!("2023-0{number}");
            let data = ResultData::Table(part(&month, rows));
            let encoded = writer.encoder().unwrap().encode(ResultPart { data, lease: Lease::none() }).unwrap();
            writer.add(encoded).unwrap();
            months.extend((0..rows).map(|_| json!(month)));
            keys.extend((0..rows).map(|row| json!(row)));
            means.extend((0..rows).map(|row| if row % 3 != 1 { json!(row as f64 / 4.0) } else { Value::Null }));
        }
        assert!(!target.exists(), "visible before the commit");
        writer.commit().unwrap();
        let expected = json!({
            "types": {"month": "string", "key": "int64", "mean": "double"},
            "columns": {"month": months, "key": keys, "mean": means},
        });
        std::fs::write(target.with_extension("json"), expected.to_string()).unwrap();
        python("files.py", &["check".as_ref(), &target]);
    }
}

#[test]
fn a_sink_replaces_nothing_and_leaves_nothing() {
    let folder = tempfile::tempdir().unwrap();
    let target = folder.path().join("out.parquet");
    let mut writer = FileWriter::new(target.display().to_string(), LocalBlobWriter::arc());
    writer.open().unwrap();
    writer.add(Encoded::Table(RecordBatch::new_empty(Arc::new(Schema::empty())))).unwrap();
    drop(writer);
    assert_eq!(folder.path().read_dir().unwrap().count(), 0);

    std::fs::write(&target, "mine").unwrap();
    assert!(
        FileWriter::new(target.display().to_string(), LocalBlobWriter::arc())
            .open()
            .unwrap_err()
            .message
            .contains("exists already")
    );
    assert_eq!(std::fs::read(&target).unwrap(), b"mine");
    let error = FileWriter::new("http://example.com/out.parquet", LocalBlobWriter::arc()).open().unwrap_err();
    assert!(error.message.contains("only local files"), "{error}");
}
