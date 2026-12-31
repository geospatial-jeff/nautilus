//! The decoder against the loop of the probe that this engine was designed after: Arrow's reader on the file, one row
//! group and two columns at a time. `cargo bench -p nautilus-parquet` fails if the decoder takes more than 1.1 times
//! the thread time.
//!
//! The file is like those of `benchmarks/targets/parquet`: 1,000 keys, values in quarters, a column that is not used.

#[path = "../../nautilus-zarr/benches/common/mod.rs"]
mod common;

use std::fs::File;
use std::hint::black_box;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray, Float64Array, Int64Array, RecordBatch};
use arrow::datatypes::{Float64Type, Int64Type};
use bytes::Bytes;
use common::{compare, fetch};
use nautilus_core::{Fetch, ReadRange, Result, Source, Values, Wanted};
use nautilus_parquet::Files;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

const GROUPS: usize = 4;
const GROUP_ROWS: usize = 1 << 20;

struct Disk;

impl Fetch for Disk {
    fn read(&self, reads: &[ReadRange]) -> Result<Vec<Bytes>> {
        let part = |read: &ReadRange| {
            let all = std::fs::read(&*read.object)?;
            let range = read.range.clone().unwrap_or(0..all.len() as u64);
            Ok(Bytes::from(all).slice(range.start as usize..range.end as usize))
        };
        reads.iter().map(part).collect()
    }
    fn list(&self, address: &str) -> Result<Vec<(String, u64)>> {
        Ok(vec![(address.to_string(), std::fs::metadata(address)?.len())])
    }
}

fn write(path: &Path) {
    let mut state = 1u64;
    let mut random = |end: u64| {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) % end) as i64
    };
    let mut writer = None;
    for _ in 0..GROUPS {
        let key: ArrayRef = Arc::new(Int64Array::from_iter_values((0..GROUP_ROWS).map(|_| random(1000))));
        let value = Float64Array::from_iter_values((0..GROUP_ROWS).map(|_| random(10_000) as f64 / 4.0));
        let unused = Int64Array::from_iter_values((0..GROUP_ROWS).map(|_| random(1 << 30)));
        let columns = [("key", key), ("value", Arc::new(value) as _), ("unused", Arc::new(unused) as _)];
        let table = RecordBatch::try_from_iter(columns).unwrap();
        let writer = writer.get_or_insert_with(|| {
            let how = WriterProperties::builder().set_compression(Compression::SNAPPY);
            let how = how.set_max_row_group_row_count(Some(GROUP_ROWS)).build();
            ArrowWriter::try_new(File::create(path).unwrap(), table.schema(), Some(how)).unwrap()
        });
        writer.write(&table).unwrap();
    }
    writer.unwrap().close().unwrap();
}

fn main() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("input.parquet");
    write(&path);
    let wanted = Wanted { columns: vec!["key".into(), "value".into()] };
    let mut files = Files::open(&Disk, &path.display().to_string()).unwrap();
    files.load(&Disk, &[0]).unwrap();
    let splits = files.splits(&wanted, &files.outline(&wanted).unwrap()).unwrap();
    let mut decoder = files.decoder(&wanted).unwrap();
    let ours = |piece: usize| {
        let mut each = |chunk: &nautilus_core::Chunk<'_>| {
            let [key, value] = &chunk.columns[..] else { panic!() };
            assert!(key.valid.is_none() && value.valid.is_none());
            assert!(matches!((&key.values, &value.values), (Values::Int64(_), Values::Float64(_))));
            black_box((&key.values, &value.values));
            Ok(())
        };
        decoder.decode(&splits[piece], 0, &fetch(&splits[piece]), &mut each).unwrap();
    };
    let footer = ArrowReaderMetadata::load(&File::open(&path).unwrap(), ArrowReaderOptions::new()).unwrap();
    let the_loop = |piece: usize| {
        let file = File::open(&path).unwrap();
        let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(file, footer.clone());
        let mask = ProjectionMask::leaves(builder.parquet_schema(), [0, 1]);
        let builder = builder.with_projection(mask).with_row_groups(vec![piece]).with_batch_size(65_536);
        for batch in builder.build().unwrap() {
            let batch = batch.unwrap();
            let (key, value) = (batch.column(0), batch.column(1));
            assert!(key.null_count() == 0 && value.null_count() == 0);
            black_box((key.as_primitive::<Int64Type>().values(), value.as_primitive::<Float64Type>().values()));
        }
    };
    compare(splits.len(), GROUPS * GROUP_ROWS, 1.1, ours, the_loop);
}
