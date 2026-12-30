//! One run on several processes: the calling process and worker daemons on this machine give what one process
//! gives, and a run that cannot go on ends in every one of them.
//!
//! No test here may wait for ever: a run that a test holds back is let go after [`LONG`], so that the test fails on
//! what the run returns then.

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow::array::{ArrayRef, AsArray, Int64Array, RecordBatch, StringArray};
use arrow::compute::concat_batches;
use arrow::datatypes::{DataType, Float64Type};
use common::cluster::{Daemons, Server};
use common::{Files, Random, document, measurements, registry, tiff, zarr};
use nautilus_core::plan::Constant;
use nautilus_core::{ErrorKind, Result};
use nautilus_engine::{Cluster, Options, Security, Status, explain_on, healthcheck, run_on};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{Value, json};

/// Longer than anything here takes on a machine that works.
const LONG: Duration = Duration::from_secs(60);

/// A table as a test compares it: per group the values, by the keys of the group. A key counts in quarters, so that
/// it has an order.
type Rows = BTreeMap<Vec<i64>, Vec<f64>>;

/// What the calling process may use.
fn options() -> Options {
    Options { threads: Some(2), memory: None }
}

/// The first `count` daemons as the other processes of a run.
fn first(daemons: &Daemons, count: usize) -> Cluster {
    Cluster { daemons: daemons.roster()[..count].to_vec(), ..daemons.cluster() }
}

fn rows(table: &RecordBatch, keys: &[&str], values: &[&str]) -> Rows {
    let column = |name: &&str| {
        let floats = arrow::compute::cast(table.column_by_name(name).unwrap(), &DataType::Float64).unwrap();
        floats.as_primitive::<Float64Type>().values().to_vec()
    };
    let (keys, values): (Vec<_>, Vec<_>) = (keys.iter().map(column).collect(), values.iter().map(column).collect());
    let key = |at: usize| -> Vec<i64> { keys.iter().map(|key| (key[at] * 4.0) as i64).collect() };
    let row = |at: usize| -> (Vec<i64>, Vec<f64>) { (key(at), values.iter().map(|value| value[at]).collect()) };
    let found: Rows = (0..table.num_rows()).map(row).collect();
    assert_eq!(found.len(), table.num_rows(), "a group occurs twice");
    found
}

/// The same groups, and the same values up to the last digits: processes add the parts of a sum in another order.
fn assert_close(found: &Rows, expected: &Rows, what: &str) {
    assert!(found.keys().eq(expected.keys()), "{what}: the groups {:?} and {:?}", found.keys(), expected.keys());
    for (key, values) in expected {
        for (found, expected) in found[key].iter().zip(values) {
            let allowed = 1e-9 * expected.abs().max(1.0);
            assert!((found - expected).abs() <= allowed, "{what}, group {key:?}: {found} and {expected}");
        }
    }
}

fn read_parquet(path: &Path) -> RecordBatch {
    let reader = ParquetRecordBatchReaderBuilder::try_new(fs::File::open(path).unwrap()).unwrap();
    let (schema, reader) = (reader.schema().clone(), reader.build().unwrap());
    concat_batches(&schema, &reader.map(|batch| batch.unwrap()).collect::<Vec<_>>()).unwrap()
}

/// What a caller is told by a daemon that has the job of another.
const BUSY: &str = "this daemon takes part in another run, and in one at a time";

/// Runs on daemons whose last job may have been cut short. Such a daemon gives itself up a moment after its caller
/// has returned, and refuses every other caller until then.
fn run_when_free(document: &str, constants: &[Constant], cluster: &Cluster) -> Result<Vec<Option<RecordBatch>>> {
    let start = Instant::now();
    loop {
        match run_on(document, constants, options(), cluster, &registry(), &mut || false) {
            Err(error) if error.message.ends_with(BUSY) && start.elapsed() < LONG => {
                std::thread::sleep(Duration::from_millis(20));
            }
            result => return result,
        }
    }
}

/// Writes files that a test has made in memory into a folder.
fn on_disk(files: &Files) -> tempfile::TempDir {
    let folder = tempfile::tempdir().unwrap();
    for (name, bytes) in &files.files {
        let path = folder.path().join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }
    folder
}

/// Time, latitude and longitude of [`Weather`].
const SHAPE: [usize; 3] = [6, 4, 5];

/// `temperature` over time, latitude and longitude on disk, with small integers as cells, one chunk per time step,
/// a coordinate for each dimension, and `month` along time.
struct Weather {
    folder: tempfile::TempDir,
    cells: Vec<f32>,
    /// Per coordinate its dimension and its values.
    along: BTreeMap<&'static str, (usize, Vec<f64>)>,
}

impl Weather {
    fn new() -> Weather {
        let mut random = Random(5);
        let count: usize = SHAPE.iter().product();
        let cells: Vec<f32> = (0..count).map(|_| random.below(100) as f32).collect();
        let along = BTreeMap::from([
            ("time", (0, (1..=6).map(f64::from).collect())),
            ("month", (0, vec![5.0, 5.0, 6.0, 6.0, 5.0, 5.0])),
            ("latitude", (1, vec![60.0, 59.75, 59.5, 59.25])),
            ("longitude", (2, (0..5).map(f64::from).collect())),
        ]);
        let names = ["time", "latitude", "longitude"];
        let (shape, step) = (SHAPE.map(|cells| cells as u64), SHAPE[1] * SHAPE[2]);
        let mut files = Files::default();
        zarr(&mut files, "input.zarr/temperature", &shape, &[1, shape[1], shape[2]], "float32", &names, &[]);
        for (time, chunk) in cells.chunks(step).enumerate() {
            let bytes: Vec<u8> = chunk.iter().flat_map(|cell| cell.to_le_bytes()).collect();
            let path = format!("input.zarr/temperature/c/{time}/0/0");
            files.files.insert(path, zstd::bulk::compress(&bytes, 0).unwrap());
        }
        for (name, (axis, values)) in &along {
            let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
            let size = [values.len() as u64];
            zarr(&mut files, &format!("input.zarr/{name}"), &size, &size, "float64", &[names[*axis]], &bytes);
        }
        let group = json!({"zarr_format": 3, "node_type": "group", "attributes": {}});
        files.files.insert("input.zarr/zarr.json".into(), group.to_string().into_bytes());
        Weather { folder: on_disk(&files), cells, along }
    }

    /// The sum and the count of the cells per value of the keys, to this sink.
    fn sums(&self, keys: &[&str], sink: Value) -> String {
        let aggregates = json!([
            {"name": "total", "function": "sum", "value": {"column": "temperature"}},
            {"name": "n", "function": "count", "value": {"column": "temperature"}}
        ]);
        let nodes = json!([
            {"read_zarr": {"path": self.folder.path().join("input.zarr")}},
            {"group_by": {"input": 0, "keys": keys, "aggregates": aggregates}}
        ]);
        json!({"version": 1, "nodes": nodes, "outputs": [{"input": 1, "sink": sink}]}).to_string()
    }

    /// Per value of the keys the sum, the count and the mean of the cells, from a loop over all of them.
    fn expected(&self, keys: &[&str]) -> Rows {
        let mut found = Rows::new();
        for (at, cell) in self.cells.iter().enumerate() {
            let place = [at / SHAPE[1] / SHAPE[2], at / SHAPE[2] % SHAPE[1], at % SHAPE[2]];
            let key = |key: &&str| (self.along[key].1[place[self.along[key].0]] * 4.0) as i64;
            let of = found.entry(keys.iter().map(key).collect()).or_insert_with(|| vec![0.0; 3]);
            (of[0], of[1]) = (of[0] + f64::from(*cell), of[1] + 1.0);
            of[2] = of[0] / of[1];
        }
        found
    }
}

/// Tiles of the images of [`Scenes`], which have two in each direction.
const TILE: usize = 32;
const SIDE: usize = 2 * TILE;

/// Images of the band `red` on a web server, each with the month that it is of.
struct Scenes {
    server: Server,
    /// The table of the scenes.
    constants: Vec<Constant>,
    /// The mean and the count of all cells per month.
    expected: Rows,
}

impl Scenes {
    /// This many images. Their months take turns, so that every process has scenes of both.
    fn new(count: usize) -> Scenes {
        let server = Server::start();
        let mut random = Random(3);
        let (mut addresses, mut months, mut sums) = (vec![], vec![], BTreeMap::<i64, (f64, f64)>::new());
        for scene in 0..count {
            let pixels: Vec<u16> = (0..SIDE * SIDE).map(|_| 1 + random.below(999) as u16).collect();
            let month = 5 + (scene % 2) as i64;
            let of = sums.entry(month).or_default();
            *of = (of.0 + pixels.iter().map(|&pixel| f64::from(pixel)).sum::<f64>(), of.1 + pixels.len() as f64);
            addresses.push(server.put(&format!("{scene}.tif"), tiff(&pixels, [SIDE; 2], TILE, 2)));
            months.push(month);
        }
        let months: ArrayRef = Arc::new(Int64Array::from(months));
        let table = [("month", months), ("red", Arc::new(StringArray::from(addresses)) as ArrayRef)];
        let expected = sums.into_iter().map(|(month, (sum, count))| (vec![4 * month], vec![sum / count, count]));
        let constants = vec![Constant::Table(RecordBatch::try_from_iter(table).unwrap())];
        Scenes { server, constants, expected: expected.collect() }
    }

    /// The mean and the count of the band per month, to this sink.
    fn per_month(sink: Value) -> String {
        let window = json!({"row": 0, "column": 0, "height": SIDE, "width": SIDE});
        let aggregates = json!([
            {"name": "mean", "function": "mean", "value": {"column": "red"}},
            {"name": "n", "function": "count"}
        ]);
        let nodes = json!([
            {"read_cog": {"items": 0, "bands": ["red"], "align_to": "red", "window": window}},
            {"group_by": {"input": 0, "keys": ["month"], "aggregates": aggregates}}
        ]);
        json!({"version": 1, "nodes": nodes, "outputs": [{"input": 1, "sink": sink}]}).to_string()
    }

    /// Whether a table is what [`Scenes::per_month`] must give.
    fn check(&self, table: &RecordBatch, what: &str) {
        assert_close(&rows(table, &["month"], &["mean", "n"]), &self.expected, what);
    }
}

/// With no keys there is one group, of which every process has a part whatever the deal is. The other keys give
/// groups that lie in one process and groups that are cut.
#[test]
fn tables_are_the_same_on_one_two_and_three_processes() {
    let weather = Weather::new();
    let daemons = Daemons::start(2);
    for keys in [&["month"][..], &["time"], &["latitude"], &["latitude", "month"], &[]] {
        let document = weather.sums(keys, json!("collect"));
        for others in 0..=2 {
            let cluster = first(&daemons, others);
            let tables = run_on(&document, &[], options(), &cluster, &registry(), &mut || false).unwrap();
            let found = rows(tables[0].as_ref().unwrap(), keys, &["total", "n"]);
            assert_close(&found, &weather.expected(keys), &format!("{keys:?} on {} processes", others + 1));

            // The last figures of every daemon have arrived when the run returns.
            let figures = cluster.figures.read();
            let nodes: Vec<_> = figures.iter().map(|figures| (figures.node.clone(), &*figures.status)).collect();
            let workers = (0..others).map(|worker| (format!("worker-{worker}@127.0.0.1"), "completed"));
            assert_eq!(nodes, workers.collect::<Vec<_>>());
        }
    }
}

#[test]
fn the_mean_per_latitude_is_the_same_on_several_processes() {
    let weather = Weather::new();
    let daemons = Daemons::start(2);
    let mut plan = document("zarr");
    plan["nodes"][0]["read_zarr"]["path"] = json!(weather.folder.path().join("input.zarr"));
    let expected: Rows = weather.expected(&["latitude"]).into_iter().map(|(key, of)| (key, vec![of[2]])).collect();
    for others in 0..=2 {
        let cluster = first(&daemons, others);
        let tables = run_on(&plan.to_string(), &[], options(), &cluster, &registry(), &mut || false).unwrap();
        let found = rows(tables[0].as_ref().unwrap(), &["latitude"], &["mean"]);
        assert_close(&found, &expected, &format!("{} processes", others + 1));
    }
}

#[test]
fn the_totals_per_key_are_the_same_on_several_processes() {
    let mut files = Files::default();
    measurements(&mut files);
    let folder = on_disk(&files);
    let mut plan = document("parquet");
    plan["nodes"][0]["read_parquet"]["path"] = json!(folder.path().join("input"));
    // As `measurements` writes them.
    let mut expected = Rows::new();
    for (file, row) in (0..2i64).flat_map(|file| (0..40i64).map(move |row| (file, row))) {
        let of = expected.entry(vec![4 * ((row * 7 + file) % 30 - 5)]).or_insert_with(|| vec![0.0; 2]);
        (of[0], of[1]) = (of[0] + 0.25, of[1] + 1.0);
    }
    let daemons = Daemons::start(2);
    for others in 0..=2 {
        let cluster = first(&daemons, others);
        let tables = run_on(&plan.to_string(), &[], options(), &cluster, &registry(), &mut || false).unwrap();
        let found = rows(tables[0].as_ref().unwrap(), &["key"], &["total", "n"]);
        assert_close(&found, &expected, &format!("{} processes", others + 1));
    }
}

#[test]
fn images_from_a_server_give_the_same_file_on_three_processes() {
    let scenes = Scenes::new(6);
    let daemons = Daemons::start(2);
    let out = tempfile::tempdir().unwrap();
    for others in [0, 2] {
        let target = out.path().join(format!("{others}.parquet"));
        let document = Scenes::per_month(json!({"write_parquet": {"path": target}}));
        let cluster = first(&daemons, others);
        run_on(&document, &scenes.constants, options(), &cluster, &registry(), &mut || false).unwrap();
        scenes.check(&read_parquet(&target), &format!("{} processes", others + 1));
    }
    assert_eq!(fs::read_dir(out.path()).unwrap().count(), 2, "only the two outputs are left");
}

/// A probe connects and says nothing, and `explain` asks the daemons only what they bring.
#[test]
fn a_probe_and_an_explain_leave_the_daemons_free() {
    let weather = Weather::new();
    let mut daemons = Daemons::start(2);
    let roster = daemons.roster();
    let patience = Duration::from_secs(2);
    assert!(roster.iter().all(|(host, port)| healthcheck(host, *port, patience)));

    let document = weather.sums(&[], json!("collect"));
    let text = explain_on(&document, &[], options(), &daemons.cluster(), &mut || false).unwrap();
    for name in ["local", "worker-0@127.0.0.1", "worker-1@127.0.0.1"] {
        assert!(text.contains(name), "{name} is not in:\n{text}");
    }
    let tables = run_when_free(&document, &[], &daemons.cluster()).unwrap();
    let found = rows(tables[0].as_ref().unwrap(), &[], &["total", "n"]);
    assert_close(&found, &weather.expected(&[]), "after the probe and the explain");

    daemons.stop(1).unwrap().unwrap();
    assert!(!healthcheck(&roster[1].0, roster[1].1, patience), "a daemon that has stopped listens no more");
}

/// The daemon is the second process that plans, and the server gives it an image whose tiles lie elsewhere.
#[test]
fn a_daemon_that_reads_other_inputs_is_refused() {
    let scenes = Scenes::new(1);
    // Equal cells pack to far fewer bytes than the random ones of the first image.
    scenes.server.put_later("0.tif", tiff(&vec![7; SIDE * SIDE], [SIDE; 2], TILE, 2));
    let daemons = Daemons::start(1);
    let document = Scenes::per_month(json!("collect"));
    let run = run_on(&document, &scenes.constants, options(), &daemons.cluster(), &registry(), &mut || false);
    let error = run.unwrap_err();
    let differ = "worker-0@127.0.0.1: this process reads other inputs than the calling process: the splits differ";
    assert_eq!((error.kind, &*error.message), (ErrorKind::Data, differ));
}

#[test]
fn a_daemon_with_too_little_memory_refuses_with_its_sizes() {
    let weather = Weather::new();
    let out = tempfile::tempdir().unwrap();
    let target = out.path().join("sums.parquet");
    let document = weather.sums(&["month"], json!({"write_parquet": {"path": target}}));
    let small = Options { threads: Some(2), memory: Some(1 << 20) };
    let daemons = Daemons::with(&[options(), small], Security::default());

    let error = run_on(&document, &[], options(), &daemons.cluster(), &registry(), &mut || false).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Memory, "{error}");
    assert!(error.message.starts_with("worker-1@127.0.0.1: the run needs at least "), "{error}");
    assert!(error.message.contains(", and the limit is 1.0 MB: "), "{error}");
    assert_eq!(fs::read_dir(out.path()).unwrap().count(), 0, "the refused run left something");

    // The daemon that was ready has learned that there is no run.
    run_when_free(&document, &[], &first(&daemons, 1)).unwrap();
    let found = rows(&read_parquet(&target), &["month"], &["total", "n"]);
    assert_close(&found, &weather.expected(&["month"]), "without the small daemon");
}

/// The server answers no request for cells, so the run cannot end before the daemon is stopped.
#[test]
fn a_daemon_that_is_stopped_during_the_run_fails_it_and_leaves_no_output() {
    let scenes = Scenes::new(4);
    let out = tempfile::tempdir().unwrap();
    let target = out.path().join("months.parquet");
    let document = Scenes::per_month(json!({"write_parquet": {"path": target}}));
    let daemons = Daemons::start(2);
    let cluster = daemons.cluster();
    scenes.server.hold();
    let (start, mut is_told) = (Instant::now(), false);
    let run = run_on(&document, &scenes.constants, options(), &cluster, &registry(), &mut || {
        // Both daemons have sent figures, so both have begun their parts.
        if !is_told && cluster.figures.read().len() == 2 {
            daemons.stop_later(1);
            is_told = true;
        }
        if start.elapsed() > LONG {
            scenes.server.release();
        }
        false
    });
    let error = run.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Lost, "{error}");
    assert_eq!(fs::read_dir(out.path()).unwrap().count(), 0, "the failed run left something");

    // The daemon that is left serves the next caller.
    scenes.server.release();
    run_when_free(&document, &scenes.constants, &first(&daemons, 1)).unwrap();
    scenes.check(&read_parquet(&target), "after a daemon was lost");
}

#[test]
fn a_cancel_in_the_caller_stops_the_daemons_which_serve_the_next_job() {
    let scenes = Scenes::new(4);
    let out = tempfile::tempdir().unwrap();
    let target = out.path().join("months.parquet");
    let document = Scenes::per_month(json!({"write_parquet": {"path": target}}));
    let daemons = Daemons::start(2);
    let cluster = daemons.cluster();
    scenes.server.hold();
    let start = Instant::now();
    let run = run_on(&document, &scenes.constants, options(), &cluster, &registry(), &mut || {
        if start.elapsed() > LONG {
            scenes.server.release();
            return false;
        }
        // Not before both daemons have begun their parts.
        cluster.figures.read().len() == 2
    });
    let error = run.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Cancelled, "{error}");
    assert_eq!(fs::read_dir(out.path()).unwrap().count(), 0, "the cancelled run left something");

    scenes.server.release();
    run_when_free(&document, &scenes.constants, &daemons.cluster()).unwrap();
    scenes.check(&read_parquet(&target), "after the cancelled run");
}

#[test]
fn a_caller_with_another_secret_is_refused() {
    let weather = Weather::new();
    let secret = |text: &str| Security { secret: Some(text.as_bytes().to_vec()), tls: None };
    let daemons = Daemons::with(&[options()], secret("the secret of this cluster"));
    let document = weather.sums(&["month"], json!("collect"));

    let stranger = Cluster { security: secret("the secret of another one"), ..daemons.cluster() };
    let error = run_on(&document, &[], options(), &stranger, &registry(), &mut || false).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid, "{error}");

    let tables = run_on(&document, &[], options(), &daemons.cluster(), &registry(), &mut || false).unwrap();
    let found = rows(tables[0].as_ref().unwrap(), &["month"], &["total", "n"]);
    assert_close(&found, &weather.expected(&["month"]), "with the secret of the daemon");
}

/// The first run cannot end, because the server holds its cells back, so the daemon has a job when the second
/// caller comes.
#[test]
fn a_second_caller_is_refused_and_the_first_is_not_disturbed() {
    let scenes = Scenes::new(2);
    let daemons = Daemons::start(1);
    let document = Scenes::per_month(json!("collect"));
    let (cluster, record) = (daemons.cluster(), registry());
    scenes.server.hold();
    std::thread::scope(|scope| {
        let running = scope.spawn(|| run_on(&document, &scenes.constants, options(), &cluster, &record, &mut || false));
        // The first caller runs once every daemon is ready, so the daemon is its own by then.
        let start = Instant::now();
        while record.snapshot().status != Status::Running && !running.is_finished() && start.elapsed() < LONG {
            std::thread::sleep(Duration::from_millis(10));
        }
        let again = daemons.cluster();
        let second = run_on(&document, &scenes.constants, options(), &again, &registry(), &mut || false);
        // Before anything can fail here: the first caller is waited for in any case.
        scenes.server.release();
        let error = second.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Lost);
        assert!(error.message.starts_with("worker 0 at ") && error.message.ends_with(BUSY), "{error}");
        let tables = running.join().unwrap().unwrap();
        scenes.check(tables[0].as_ref().unwrap(), "the first caller");
    });
}
