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
use nautilus_engine::{Cluster, Figures, Options, Security, Status, explain_on, healthcheck, run_on};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{Value, json};

/// Longer than anything here takes on a machine that works.
const LONG: Duration = Duration::from_secs(60);

/// A table as a test compares it: per group the values, by the keys of the group. A key counts in quarters, so that
/// it has an order.
type Rows = BTreeMap<Vec<i64>, Vec<f64>>;

/// What the calling process may use.
fn options() -> Options {
    Options { threads: Some(2), ..Options::default() }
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
        json!({"version": 2, "nodes": nodes, "outputs": [{"input": 1, "sink": sink}]}).to_string()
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
            {"read_geotiff": {"items": 0, "bands": common::bands(&["red"]), "window": window}},
            {"group_by": {"input": 0, "keys": ["month"], "aggregates": aggregates}}
        ]);
        json!({"version": 2, "nodes": nodes, "outputs": [{"input": 1, "sink": sink}]}).to_string()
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

/// The number in a field of the one event with this name that a process has recorded.
fn number(figures: &Figures, event: &str, field: &str) -> u64 {
    let mut events = figures.events.iter().filter(|recorded| recorded.name == event);
    let (Some(recorded), None) = (events.next(), events.next()) else {
        panic!("{} has not recorded {event} once", figures.node)
    };
    match recorded.fields.iter().find(|(name, _)| name == field) {
        Some((_, nautilus_engine::figures::Field::Int(number))) => *number,
        other => panic!("{event} of {} has {other:?} as {field}", figures.node),
    }
}

#[test]
fn every_process_records_when_it_is_connected_and_the_caller_when_its_connections_are_closed() {
    let weather = Weather::new();
    let daemons = Daemons::start(2);
    let (cluster, record) = (daemons.cluster(), registry());
    let document = weather.sums(&["month"], json!("collect"));
    run_on(&document, &[], options(), &cluster, &record, &mut || false).unwrap();

    let local = Figures::of(&record.snapshot(), "local");
    let names: Vec<_> = local.events.iter().map(|event| &*event.name).filter(|name| name.starts_with("run.")).collect();
    // The runtime records the plan when it starts, which is after every daemon is ready.
    assert_eq!(names, ["run.connected", "run.ready", "run.planned", "run.closed"]);
    assert_eq!(number(&local, "run.connected", "connections"), 2);
    assert_eq!(number(&local, "run.closed", "finished"), 2, "both daemons have said that they have finished");
    // The time to the plan counts from the beginning of the run to the start of the runtime, and both waits lie
    // in it.
    let (connected, ready) = (number(&local, "run.connected", "micros"), number(&local, "run.ready", "micros"));
    assert!(connected + ready <= number(&local, "run.planned", "plan_micros"));
    assert!(number(&local, "run.closed", "micros") < LONG.as_micros() as u64);

    let others = cluster.figures.read();
    assert_eq!(others.len(), 2);
    for figures in &others {
        // To the other daemon. The connection to the caller is the one on which the job came.
        assert_eq!(number(figures, "run.connected", "connections"), 1, "{}", figures.node);
        assert!(number(figures, "run.connected", "micros") < LONG.as_micros() as u64, "{}", figures.node);
    }
}

/// The sum of a counter over the rows of a process, of all its labels or of one value.
fn sum(figures: &Figures, name: &str, label: Option<&str>) -> u64 {
    let all = figures.instances.iter().flat_map(|row| &row.counters).filter(|(found, ..)| found == name);
    all.filter(|(_, labels, _)| label.is_none_or(|of| labels[0].1 == of)).map(|(.., value)| value).sum()
}

/// The plan, the calls of the stages, reading local files and the waits are all that the compute threads have time
/// for, in every process of a run.
#[test]
fn the_times_of_every_process_add_up_to_its_wall_time() {
    let scenes = Scenes::new(6);
    let daemons = Daemons::start(2);
    let document = Scenes::per_month(json!("collect"));
    for others in [0, 2] {
        let (cluster, record) = (first(&daemons, others), registry());
        scenes.server.hold();
        std::thread::scope(|scope| {
            // Long beside all that is not timed.
            let answering = scope.spawn(|| {
                let start = Instant::now();
                while scenes.server.held() == 0 && start.elapsed() < LONG {
                    std::thread::sleep(Duration::from_millis(5));
                }
                std::thread::sleep(Duration::from_millis(500));
                scenes.server.release();
            });
            run_on(&document, &scenes.constants, options(), &cluster, &record, &mut || false).unwrap();
            answering.join().unwrap();
        });
        let mut all = vec![Figures::of(&record.snapshot(), "local")];
        all.extend(cluster.figures.read());
        assert_eq!(all.len(), others + 1);
        for figures in &all {
            let (wall, plan) = (sum(figures, "run.wall_micros", None), sum(figures, "run.plan_micros", None));
            let had = figures.threads * (wall - plan);
            let names = ["runtime.step_micros", "io.wait_micros", "runtime.idle_micros"];
            let told: u64 = names.iter().map(|name| sum(figures, name, None)).sum();
            let what = format!("{} of {}: {told} of {had}", figures.node, others + 1);
            // A thread can start a moment before the plan counts as made, and it takes a moment to end.
            assert!(told.abs_diff(had) <= had / 20 + 20_000, "{what}");
            // The cells were held back for that long, and no thread had anything else to do.
            assert!(sum(figures, "runtime.idle_micros", Some("store")) >= 400_000, "{what}");
            assert!(sum(figures, "run.plan_micros", Some("store")) > 0, "{what}");
            let waited = sum(figures, "run.plan_micros", Some("process"));
            assert_eq!(waited > 0, others > 0, "{what}");
        }
    }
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

/// What is read of an image, header or cells, crosses the network from the store once, whichever processes need it.
#[test]
fn the_processes_of_a_run_read_every_byte_from_the_store_once() {
    // Fewer images than processes, as many, and more.
    for count in [1, 3, 7] {
        let scenes = Scenes::new(count);
        let document = Scenes::per_month(json!("collect"));
        let mut requests = vec![];
        for others in [0, 2] {
            let daemons = Daemons::start(others);
            let tables =
                run_on(&document, &scenes.constants, options(), &daemons.cluster(), &registry(), &mut || false);
            scenes.check(tables.unwrap()[0].as_ref().unwrap(), &format!("{count} images"));
            requests.push(scenes.server.take_requests());
        }
        assert_eq!(requests[1][0], count as u64, "headers");
        assert_eq!(requests[1], requests[0], "{count} images on three processes and on one");
    }
}

/// The daemons keep what they have read, and the caller does not outlive its run. A header is read again by every run,
/// because its answer says whether the image is still the one that was kept.
#[test]
fn the_next_run_finds_what_the_daemons_have_kept_unless_the_image_was_replaced() {
    let mut scenes = Scenes::new(7);
    let daemons = Daemons::start(2);
    let document = Scenes::per_month(json!("collect"));
    let run = |scenes: &Scenes, what: &str| {
        let tables = run_when_free(&document, &scenes.constants, &daemons.cluster()).unwrap();
        scenes.check(tables[0].as_ref().unwrap(), what);
        scenes.server.take_requests()
    };
    let first = run(&scenes, "the first run");
    let second = run(&scenes, "the second run");
    assert_eq!(second[0], first[0]);
    assert!(second[1] < first[1], "{second:?} requests after {first:?}");

    // Every image shows something else at the same address.
    let pixels = vec![7u16; SIDE * SIDE];
    for scene in 0..7 {
        scenes.server.put(&format!("{scene}.tif"), tiff(&pixels, [SIDE; 2], TILE, 2));
    }
    scenes.expected.values_mut().for_each(|of| of[0] = 7.0);
    run(&scenes, "after the images were replaced");
}

/// Whichever process has the header to read, its error is that of the run, and the others end too.
#[test]
fn a_header_that_one_process_cannot_read_fails_the_run_with_its_address() {
    let daemons = Daemons::start(2);
    // Those that read the other headers are still at it when the third process has failed, or are not.
    for (bad, delay) in (0..3).flat_map(|bad| [(bad, 0), (bad, 300)]) {
        let scenes = Scenes::new(3);
        scenes.server.remove(&format!("{bad}.tif"));
        scenes.server.delay(Duration::from_millis(delay));
        let document = Scenes::per_month(json!("collect"));
        let run = || run_when_free(&document, &scenes.constants, &daemons.cluster());
        let start = Instant::now();
        let error = run().unwrap_err();
        assert_eq!(error.kind, ErrorKind::Io, "{error}");
        assert!(error.message.contains(&format!("/{bad}.tif: ")), "{error}");
        assert!(start.elapsed() < Duration::from_secs(5), "{bad}: the others waited for {:?}", start.elapsed());
    }
}

#[test]
fn a_daemon_with_too_little_memory_refuses_with_its_sizes() {
    let weather = Weather::new();
    let out = tempfile::tempdir().unwrap();
    let target = out.path().join("sums.parquet");
    let document = weather.sums(&["month"], json!({"write_parquet": {"path": target}}));
    let small = Options { threads: Some(2), memory: Some(1 << 20), ..Options::default() };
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
