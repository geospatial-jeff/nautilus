//! A key with more different values than fit into the memory limit, from the file to the result, on one process and on
//! several. In a file of its own, because another test in the same process would change how much fits.

mod common;

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{AsArray, Int64Array, RecordBatch};
use arrow::datatypes::Int64Type;
use common::cluster::Daemons;
use common::registry;
use nautilus_engine::{Figures, Options, Security, run_on};
use nautilus_runtime::memory::resident_bytes;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::file::properties::WriterProperties;
use serde_json::{Value, json};

/// The rows of the input, and how many different values its key has: half a million of them come twice.
const ROWS: i64 = 5_000_000;
const KEYS: i64 = 4_500_000;
/// Spreads the keys over all 64-bit integers, and the inverse of that.
const SPREAD: i64 = 0x9e37_79b9_7f4a_7c15_u64 as i64;
const BACK: i64 = 0xf1de_83e1_9937_733d_u64 as i64;
/// Room for a part of the values, beside what the process of the test holds.
const TIGHT: u64 = 150 << 20;

/// `id` and `v`, where the rows with the same `id` are far apart.
fn input(path: &Path) {
    let id = Int64Array::from_iter_values((0..ROWS).map(|row| (row % KEYS).wrapping_mul(SPREAD)));
    let v = Int64Array::from_iter_values(0..ROWS);
    let table = RecordBatch::try_from_iter([("id", Arc::new(id) as _), ("v", Arc::new(v) as _)]).unwrap();
    let groups = WriterProperties::builder().set_max_row_group_row_count(Some(250_000)).build();
    let mut writer = ArrowWriter::try_new(File::create(path).unwrap(), table.schema(), Some(groups)).unwrap();
    writer.write(&table).unwrap();
    writer.close().unwrap();
}

fn document(folder: &Path, sink: Value) -> String {
    let aggregates = json!([
        {"name": "total", "function": "sum", "value": {"column": "v"}},
        {"name": "n", "function": "count", "value": {"column": "v"}}
    ]);
    let nodes = json!([
        {"read_parquet": {"path": folder.join("input.parquet")}},
        {"group_by": {"input": 0, "keys": ["id"], "aggregates": aggregates}}
    ]);
    json!({"version": 2, "nodes": nodes, "outputs": [{"input": 1, "sink": sink}]}).to_string()
}

/// Whether the file has every key once, with its sum and its count. It keeps no copy of the rows, because what the
/// process holds is taken from the limit of the next run.
fn is_right(path: &Path) -> bool {
    let mut seen = vec![false; KEYS as usize];
    for batch in ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap()).unwrap().build().unwrap() {
        let batch = batch.unwrap();
        let [id, total, n] = [0, 1, 2].map(|at| batch.column(at).as_primitive::<Int64Type>().values());
        for at in 0..batch.num_rows() {
            let first = id[at].wrapping_mul(BACK);
            // The second row with this key, if there is one.
            let second = (first + KEYS < ROWS).then_some(first + KEYS);
            let expected = (first + second.unwrap_or(0), 1 + i64::from(second.is_some()));
            let is_new = !std::mem::replace(&mut seen[first as usize], true);
            if !is_new || (total[at], n[at]) != expected {
                return false;
            }
        }
    }
    seen.iter().all(|seen| *seen)
}

fn spilled(figures: &Figures) -> [u64; 2] {
    ["spill.bytes_written", "spill.bytes_read"].map(|name| {
        let all = figures.instances.iter().flat_map(|row| &row.counters);
        all.filter(|(found, ..)| found == name).map(|(.., value)| value).sum()
    })
}

#[test]
fn more_values_than_fit_into_memory_give_the_same_file_through_the_spill_folder() {
    let folder = tempfile::tempdir().unwrap();
    let spill = tempfile::tempdir().unwrap();
    input(&folder.path().join("input.parquet"));
    let options = |memory| Options {
        threads: Some(2),
        memory: Some(memory),
        cache: Some(0),
        spill: Some(spill.path().to_str().unwrap().into()),
    };
    // One process without room for all, three without, and one with.
    for (name, others, room) in [("one", 0, TIGHT), ("three", 2, TIGHT), ("roomy", 0, 4 << 30)] {
        let memory = resident_bytes() + room;
        let out = folder.path().join(format!("{name}.parquet"));
        let daemons = Daemons::with(&vec![options(memory); others], Security::default());
        let (cluster, record) = (daemons.cluster(), registry());
        let job = document(folder.path(), json!({"write_parquet": {"path": out}}));
        run_on(&job, &[], options(memory), &cluster, &record, &mut || false).unwrap();
        assert!(is_right(&out), "{name}");

        let mut processes = vec![Figures::of(&record.snapshot(), "local")];
        processes.extend(cluster.figures.read().iter().cloned());
        assert_eq!(processes.len(), 1 + others);
        for figures in &processes {
            let [written, read] = spilled(figures);
            assert_eq!(written > 0, room == TIGHT, "{name}, {}: {written} bytes", figures.node);
            assert_eq!(written, read, "{name}, {}: each byte is merged once", figures.node);
        }
        assert_eq!(spill.path().read_dir().unwrap().count(), 0, "{name}");
    }
}
