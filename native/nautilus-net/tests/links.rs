//! A run on two processes that are threads of the test. Each has its own threads of the net and its own `Links`,
//! the connection between them is a real one over loopback, and each runs a graph of the runtime with the five
//! stages of such a run.
//!
//! Both processes fold their splits to a sum, and at the end each makes one part per group: a column of cells.
//! Process 0 merges every group, so the parts of process 1 cross the connection, one frame each, and the total of
//! all cells reaches the sink of process 0. A total that is right says that every part crossed whole and once; the
//! merge checks that the parts of process 1 came in the order in which they were sent.

mod common;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::thread::{JoinHandle, sleep, spawn};
use std::time::{Duration, Instant};

use arrow::array::{ArrayRef, RecordBatch, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use common::{PATIENCE, Proxy, SECRET, lock, net, operator, pair, pair_through, text, wait_until};
use crossbeam_channel::{Receiver, unbounded};
use nautilus_cache::Cache;
use nautilus_core::physical::{Place, StateCost};
use nautilus_core::telemetry::{Tier, TransportRecorder};
use nautilus_core::{Error, ErrorKind, Lease, Native, Operator, Payload, Result, Split, Stage, State, To, Values};
use nautilus_net::{Connection, Control, Links, LinksConfig, Net};
use nautilus_runtime::{Graph, GraphOutput, Limits, Peers, RecorderRegistry, Remote, Snapshot};
use nautilus_store::Store;

const STATE: usize = 1;
const MERGE: usize = 2;
const ENCODE: usize = 3;
const SINK: usize = 4;
/// What the reader of a process pays for each group.
const SHARE: u64 = 100;
/// A room in which the parts of most tests fit all at once.
const ROOM: u64 = 1 << 20;
const LIMITS: Limits = Limits { threads: 3, memory: 10_000_000 };

type Tables = Vec<Option<RecordBatch>>;

/// A part: the process that made it, and its cells.
fn part(process: usize, group: u32, cells: Vec<u64>, lease: Lease) -> Payload {
    let columns = vec![u64::values(vec![process as u64]), u64::values(cells)];
    Payload::State(State { group, place: Place::Whole, columns, keys: None, lease })
}

/// The group of a part, the process that made it, and its cells.
fn read(payload: &Payload) -> Result<(u32, u64, &[u64])> {
    match payload {
        Payload::State(State { group, columns, .. }) => match &columns[..] {
            [Values::UInt64(from), Values::UInt64(cells)] if from.len() == 1 => Ok((*group, from[0], &cells[..])),
            _ => Err(Error::internal("a part of another kind")),
        },
        _ => Err(Error::internal("a payload of another stage")),
    }
}

/// What is different from run to run.
#[derive(Clone)]
struct Job {
    /// How many splits process 0 and process 1 have, at least one each. Their items are numbered through both.
    splits: [usize; 2],
    /// Groups. Each process makes one part of each.
    groups: u32,
    /// Cells of a part.
    cells: usize,
    /// How long a scan takes for a split.
    delay: Duration,
    /// The item at which the scan fails, in whichever process has it.
    bad_item: Option<u32>,
}

impl Job {
    fn new(groups: u32, cells: usize) -> Job {
        Job { splits: [2, 3], groups, cells, delay: Duration::ZERO, bad_item: None }
    }

    /// The total that the sink publishes: every cell of the part that a process makes of a group holds the sum of
    /// the items of that process plus the number of the group.
    fn expected(&self) -> u64 {
        let items = (self.splits[0] + self.splits[1]) as u64;
        let (groups, cells) = (self.groups as u64, self.cells as u64);
        cells * (groups * items * (items - 1) / 2 + groups * (groups - 1))
    }

    fn graph(&self, process: usize, links: &Arc<Links>) -> Graph {
        let job = self.clone();
        let splits = self.splits[process];
        let end = splits as u64;
        let scan = || {
            let job = job.clone();
            operator(
                move |payload, out| {
                    let Payload::Block(fetched) = payload else { return Err(Error::internal("no block")) };
                    sleep(job.delay);
                    if job.bad_item == Some(fetched.split.item) {
                        return Err(Error::data("a bad tile"));
                    }
                    let item = part(process, 0, vec![fetched.split.item as u64], Lease::none());
                    out.send(To::Instance { stage: STATE, instance: 0 }, 0, item)
                },
                |_, _| Ok(()),
            )
        };
        let state = {
            let sum = Arc::new(AtomicU64::new(0));
            let (add, job) = (sum.clone(), job.clone());
            operator(
                move |payload, _| {
                    let (_, _, cells) = read(&payload)?;
                    add.fetch_add(cells.iter().sum::<u64>(), SeqCst);
                    Ok(())
                },
                move |mark, out| {
                    if mark < end {
                        return Ok(());
                    }
                    let to = To::Instance { stage: MERGE, instance: 0 };
                    for group in 0..job.groups {
                        let lease = out.lease(SHARE);
                        let cells = vec![sum.load(SeqCst) + group as u64; job.cells];
                        match process {
                            0 => out.send(to, 0, part(0, group, cells, lease))?,
                            _ => out.send_away(0, to, 0, part(process, group, cells, Lease::none()), lease)?,
                        }
                    }
                    Ok(())
                },
            )
        };
        let merge = {
            let (parts, cells_of_part) = (2 * self.groups as usize, self.cells);
            let (mut got, mut total, mut due) = (0, 0u64, 0u32);
            let unfinished = Arc::new(AtomicBool::new(true));
            let finished = unfinished.clone();
            operator(
                move |payload, out| {
                    let (group, from, cells) = read(&payload)?;
                    if cells.len() != cells_of_part {
                        return Err(Error::internal(format!("a part of {} cells arrived", cells.len())));
                    }
                    if from == 1 {
                        if group != due {
                            let wrong = format!("part {group} of process 1 arrived when part {due} was due");
                            return Err(Error::internal(wrong));
                        }
                        due += 1;
                    }
                    total += cells.iter().sum::<u64>();
                    got += 1;
                    if got < parts {
                        return Ok(());
                    }
                    finished.store(false, SeqCst);
                    out.send(To::Any { stage: ENCODE }, 0, part(0, 0, vec![total], Lease::none()))
                },
                // The other process says that all its parts are sent only behind the parts.
                move |mark, _| match mark >= end && unfinished.load(SeqCst) {
                    true => Err(Error::internal("the end was told before every part had arrived")),
                    false => Ok(()),
                },
            )
        };
        let encode = || {
            operator(
                move |payload, out| match process {
                    0 => out.send(To::Instance { stage: SINK, instance: 0 }, 0, payload),
                    _ => out.send_away(0, To::Any { stage: ENCODE }, 0, payload, Lease::none()),
                },
                |_, _| Ok(()),
            )
        };
        let sink = {
            let got = Arc::new(Mutex::new(vec![]));
            let add = got.clone();
            operator(
                move |payload, _| {
                    let (_, _, cells) = read(&payload)?;
                    lock(&add).extend_from_slice(cells);
                    Ok(())
                },
                move |mark, out| {
                    if mark < end {
                        return Ok(());
                    }
                    match lock(&got)[..] {
                        [total] => {
                            let schema = Schema::new(vec![Field::new("total", DataType::UInt64, false)]);
                            let column: ArrayRef = Arc::new(UInt64Array::from(vec![total]));
                            out.publish(0, RecordBatch::try_new(Arc::new(schema), vec![column])?);
                            Ok(())
                        }
                        _ => Err(Error::internal("the sink has no total, or more than one")),
                    }
                },
            )
        };
        let stage =
            |name, keyed, instances: Vec<Box<dyn Operator>>| Stage { name, op_class: "Calls", keyed, instances };
        let mut stages = vec![
            stage("scan", false, vec![scan(), scan()]),
            stage("state", true, vec![state]),
            stage("merge", true, if process == 0 { vec![merge] } else { vec![] }),
            stage("encode", false, vec![encode(), encode()]),
        ];
        if process == 0 {
            stages.push(stage("sink", true, vec![sink]));
        }
        let first = if process == 0 { 0 } else { self.splits[0] };
        let split = |at: usize| Split { item: (first + at) as u32, blocks: vec![0], reads: vec![], decoded_bytes: 1 };
        let attach = links.clone();
        Graph {
            splits: (0..splits).map(split).collect(),
            stages,
            closes: Default::default(),
            state: (0..self.groups).map(|_| StateCost { opens: 0, closes: end, bytes: SHARE }).collect(),
            fixed_bytes: 0,
            outputs: if process == 0 { vec![GraphOutput::default()] } else { vec![] },
            cache: Cache::alone(Store::new(1)),
            remote: Some(Remote {
                others: 1,
                gathers: MERGE,
                commits: process == 0,
                peers: links.clone(),
                attach: Box::new(move |inbound| attach.attach(inbound)),
            }),
        }
    }
}

/// The names of the two processes, as the engine gives them.
fn names() -> Vec<String> {
    vec!["local".to_string(), "worker-0@127.0.0.1".to_string()]
}

fn config(
    process: usize,
    connections: Vec<Option<Connection>>,
    room: u64,
    recorder: Option<Arc<TransportRecorder>>,
    on_control: impl Fn(usize, Control) + Send + Sync + 'static,
) -> LinksConfig {
    LinksConfig { process, names: names(), connections, room, recorder, on_control: Box::new(on_control) }
}

/// One process of a run.
struct Process {
    number: usize,
    links: Arc<Links>,
    registry: Arc<RecorderRegistry>,
    /// What the links count.
    traffic: Arc<TransportRecorder>,
    /// What `on_control` was given, with the process it came from.
    controls: Receiver<(usize, Control)>,
    /// The threads that serve its connections, which end when this is dropped.
    _net: Net,
}

impl Process {
    /// Puts the process on its connections; `room` is what it may hold of payloads that its run has not taken in.
    fn start(net: Net, number: usize, connections: Vec<Option<Connection>>, room: u64) -> Process {
        let registry = RecorderRegistry::new(Tier::Counters, 10);
        let traffic = registry.transport(&names()).expect("a registry that records");
        let (told, controls) = unbounded();
        let on_control = move |from: usize, control: Control| {
            let _ = told.send((from, control));
        };
        let links = Links::start(&net, config(number, connections, room, Some(traffic.clone()), on_control));
        Process { number, links, registry, traffic, controls, _net: net }
    }

    /// Runs the process's part of a job on a thread of its own, and does what the engine does around it: process 0
    /// ends the other when its run has ended well, and each closes its connections when its run is over.
    fn run(&self, job: &Job) -> JoinHandle<Result<Tables>> {
        let (graph, links, registry, number) =
            (job.graph(self.number, &self.links), self.links.clone(), self.registry.clone(), self.number);
        spawn(move || {
            let result = nautilus_runtime::run(graph, LIMITS, &registry, &mut || false);
            if number == 0 && result.is_ok() {
                links.end();
            }
            links.shutdown(PATIENCE);
            result
        })
    }

    /// What the reader of the process has paid and not got back.
    fn paid(&self) -> u64 {
        paid(&self.registry.snapshot())
    }
}

fn paid(snapshot: &Snapshot) -> u64 {
    snapshot.gauge("run", "memory.paid_bytes").map_or(0, |paid| paid.last)
}

/// Process 0 and process 1, connected: process 1 listens, as a daemon does, and process 0 dials it, through a proxy
/// if `proxied`. `rooms` is the room of each.
fn two(rooms: [u64; 2], proxied: bool) -> ([Process; 2], Option<Proxy>) {
    two_on([net(Some(SECRET)), net(Some(SECRET))], rooms, proxied)
}

/// As [`two`], on the threads of `nets`: those of process 0 and those of process 1.
fn two_on(nets: [Net; 2], rooms: [u64; 2], proxied: bool) -> ([Process; 2], Option<Proxy>) {
    let [dialing, listening] = nets;
    let listener = listening.listen("127.0.0.1", 0).expect("a listener");
    let proxy = proxied.then(|| Proxy::to(listener.port()));
    let port = proxy.as_ref().map_or(listener.port(), |proxy| proxy.port);
    let (dialed, accepted) = pair_through(&dialing, &listener, port);
    let caller = Process::start(dialing, 0, vec![None, Some(dialed)], rooms[0]);
    let daemon = Process::start(listening, 1, vec![Some(accepted), None], rooms[1]);
    ([caller, daemon], proxy)
}

fn ended(run: JoinHandle<Result<Tables>>) -> Result<Tables> {
    run.join().expect("a run panicked")
}

fn published(tables: &Tables) -> Option<u64> {
    let table = tables.first()?.as_ref()?;
    let totals = table.column(0).as_any().downcast_ref::<UInt64Array>().expect("a column of totals");
    assert_eq!(totals.len(), 1);
    Some(totals.value(0))
}

#[test]
fn what_a_process_sends_arrives_whole_once_and_in_its_order() {
    // Parts without a cell, many small parts, and parts that are larger than what is read from the system at a
    // time and do not all fit into the room at once.
    for (groups, cells) in [(1, 0), (300, 1), (40, 20_000)] {
        // Several times, because the threads meet in another order each time.
        for _ in 0..3 {
            let job = Job::new(groups, cells);
            let ([caller, daemon], _) = two([ROOM; 2], false);
            let runs = [daemon.run(&job), caller.run(&job)];
            let [other, tables] = runs.map(ended);
            let tables = tables.unwrap_or_else(|error| panic!("{groups} parts of {cells} cells: {error}"));
            assert_eq!(published(&tables), Some(job.expected()), "{groups} parts of {cells} cells");
            assert!(other.expect("the process without sinks ended well").is_empty());

            // Both ends count the same traffic: every part is a frame, and so is every word.
            let (sent, received) = (&daemon.traffic.peers[0], &caller.traffic.peers[1]);
            assert!(sent.frames_sent.value() > groups as u64, "{} frames", sent.frames_sent.value());
            assert_eq!(sent.frames_sent.value(), received.frames_received.value());
            assert_eq!(sent.bytes_sent.value(), received.bytes_received.value());
            assert_eq!(sent.waiting_bytes.value(), 0);
            assert_eq!((caller.paid(), daemon.paid()), (0, 0), "a reader has not got its bytes back");
        }
    }
}

#[test]
fn what_is_sent_stays_paid_for_until_the_other_process_has_taken_it_in() {
    let job = Job::new(8, 100);
    let ([caller, daemon], _) = two([ROOM; 2], false);
    let other = daemon.run(&job);
    // The run of process 0 has not begun: the parts of the other arrive there, and nobody takes them in.
    let all = job.groups as u64 * SHARE;
    wait_until("the parts are sent", || {
        let snapshot = daemon.registry.snapshot();
        snapshot.counter("run", "run.splits_done") == job.splits[1] as u64 && paid(&snapshot) == all
    });
    wait_until("the parts have arrived", || caller.traffic.peers[1].frames_received.value() >= job.groups as u64);
    sleep(Duration::from_millis(100));
    assert_eq!(daemon.paid(), all, "the bytes came back before the parts were taken in");
    assert!(daemon.traffic.peers[0].waiting_bytes.value() > 0);

    let tables = ended(caller.run(&job)).expect("the run ended well");
    assert_eq!(published(&tables), Some(job.expected()));
    assert!(ended(other).expect("the process without sinks ended well").is_empty());
    assert_eq!(daemon.paid(), 0);
    assert_eq!(daemon.traffic.peers[0].waiting_bytes.value(), 0);
}

#[test]
fn a_payload_stays_on_the_connection_until_the_receiver_has_room_for_it() {
    // The body of a part has 8 bytes for the process that made it and 8 for each cell: 8000 here.
    let job = Job::new(10, 999);
    // Of a room for two parts and a half, and of one that is smaller than a part, which then takes one at a time.
    for (room, fit) in [(20_000, 2), (100, 1)] {
        let ([caller, daemon], _) = two([room, ROOM], false);
        let other = daemon.run(&job);
        let arrived = || caller.traffic.peers[1].frames_received.value();
        wait_until("the room is full", || arrived() == fit);
        sleep(Duration::from_millis(300));
        assert_eq!(arrived(), fit, "a room of {room} bytes has taken more than fits into it");

        // The run takes the parts in, and each that it has taken in makes room for the next.
        let tables = ended(caller.run(&job)).expect("the run ended well");
        assert_eq!(published(&tables), Some(job.expected()), "a room of {room} bytes");
        assert!(ended(other).expect("the process without sinks ended well").is_empty());
    }
}

#[test]
fn a_receiver_that_waits_for_room_longer_than_the_silence_keeps_its_connection() {
    let silence = Duration::from_secs(2);
    let quick = || net(Some(SECRET)).with_times(Duration::from_millis(50), silence);
    let job = Job::new(10, 999);
    // A room that is smaller than a part: process 0 takes the first part off the connection and waits for room with
    // the second, for as long as its run has not begun. It does not read meanwhile, and that is no silence.
    let ([caller, daemon], _) = two_on([quick(), quick()], [100, ROOM], false);
    let other = daemon.run(&job);
    wait_until("the room is full", || caller.traffic.peers[1].frames_received.value() >= 1);
    sleep(2 * silence);

    let tables = ended(caller.run(&job)).expect("the run ended well");
    assert_eq!(published(&tables), Some(job.expected()));
    assert!(ended(other).expect("the process without sinks ended well").is_empty());
}

#[test]
fn a_connection_that_is_cut_fails_the_run_on_both_sides() {
    let job = Job { splits: [400, 400], delay: Duration::from_millis(5), ..Job::new(4, 10) };
    let ([caller, daemon], proxy) = two([ROOM; 2], true);
    let runs = [caller.run(&job), daemon.run(&job)];
    sleep(Duration::from_millis(100));
    let start = Instant::now();
    proxy.expect("a proxy").cut();
    let [here, there] = runs.map(|run| ended(run).expect_err("a run without its connection ended well"));
    assert!(start.elapsed() < Duration::from_secs(5), "the runs took {:?} to end", start.elapsed());
    assert_eq!(here.kind, ErrorKind::Lost, "{here}");
    // Process 0 says of a daemon what the Python engine said.
    let gone = "worker-0@127.0.0.1 is gone: worker 0 control connection closed before reporting Done";
    assert!(here.message.starts_with(gone), "{here}");
    assert_eq!(there.kind, ErrorKind::Lost, "{there}");
    assert!(there.message.starts_with("local is gone: "), "{there}");
}

#[test]
fn an_error_of_one_process_fails_the_other_with_the_name_of_the_first() {
    // Item 3 is a split of process 1, item 1 one of process 0.
    let cases = [(3, ["worker-0@127.0.0.1: a bad tile", "a bad tile"]), (1, ["a bad tile", "local: a bad tile"])];
    for (bad_item, messages) in cases {
        let job = Job { bad_item: Some(bad_item), ..Job::new(4, 10) };
        let ([caller, daemon], _) = two([ROOM; 2], false);
        let runs = [caller.run(&job), daemon.run(&job)];
        let errors = runs.map(|run| ended(run).expect_err("a run with a bad tile ended well"));
        for (process, (error, message)) in errors.into_iter().zip(messages).enumerate() {
            assert_eq!((error.kind, &*error.message), (ErrorKind::Data, message), "process {process}");
        }
    }
}

#[test]
fn a_process_that_went_before_the_run_began_fails_the_run_when_it_begins() {
    let job = Job::new(2, 10);
    let ([caller, daemon], _) = two([ROOM; 2], false);
    drop(daemon);
    let error = ended(caller.run(&job)).expect_err("a run without its other process ended well");
    assert_eq!(error.kind, ErrorKind::Lost, "{error}");
    assert!(error.message.starts_with("worker-0@127.0.0.1 is gone: "), "{error}");
}

#[test]
fn a_failure_before_the_run_of_a_process_began_reaches_the_other() {
    let job = Job::new(2, 10);
    let ([caller, daemon], _) = two([ROOM; 2], false);
    let other = daemon.run(&job);
    // What the engine does when it cannot start the run of its process.
    caller.links.failed(&Error::invalid("no such column"));
    caller.links.shutdown(PATIENCE);
    let error = ended(other).expect_err("a run whose other process had failed ended well");
    assert_eq!((error.kind, &*error.message), (ErrorKind::Invalid, "local: no such column"));
}

#[test]
fn controls_cross_before_the_run_has_attached_and_after_it_is_over() {
    let (dialing, listening) = (net(Some(SECRET)), net(Some(SECRET)));
    let listener = listening.listen("127.0.0.1", 0).expect("a listener");
    let (dialed, accepted) = pair(&dialing, &listener);
    // Sent before a run has the connection and not asked for by the engine: the run is given them first.
    dialed.send(&text("one")).expect("the control is written");
    dialed.send(&text("two")).expect("the control is written");
    let caller = Process::start(dialing, 0, vec![None, Some(dialed)], ROOM);
    let daemon = Process::start(listening, 1, vec![Some(accepted), None], ROOM);
    let large = Control { text: "three".to_string(), bytes: (0..2_000_000).map(|at| at as u8).collect() };
    caller.links.control(1, large.clone()).expect("the control is in line");
    for due in [text("one"), text("two"), large] {
        let (from, control) = daemon.controls.recv_timeout(PATIENCE).expect("a control");
        assert!(from == 0 && control == due, "{:?} of process {from} came when {:?} was due", control.text, due.text);
    }
    daemon.links.control(0, text("back")).expect("the control is in line");
    assert_eq!(caller.controls.recv_timeout(PATIENCE).expect("a control"), (1, text("back")));

    // A process has no connection to itself, and none to a process that the run does not have.
    for nobody in [0, 2] {
        let error = caller.links.control(nobody, text("anybody?")).expect_err("a control without a connection");
        assert_eq!(error.kind, ErrorKind::Internal, "{error}");
    }

    // The run of process 0 is over, as when the runtime has ended there.
    caller.links.close();
    caller.links.control(1, text("after the run")).expect("the control is in line");
    assert_eq!(daemon.controls.recv_timeout(PATIENCE).expect("a control"), (0, text("after the run")));
    daemon.links.control(0, text("heard")).expect("the control is in line");
    assert_eq!(caller.controls.recv_timeout(PATIENCE).expect("a control"), (1, text("heard")));

    // What is in line is written before the connections close, and nothing is taken afterwards. A shutdown waits
    // for the other side to close too, so process 0 closes when it has the last control.
    daemon.links.control(0, text("finished")).expect("the control is in line");
    let links = daemon.links.clone();
    let closing = spawn(move || links.shutdown(PATIENCE));
    assert_eq!(caller.controls.recv_timeout(PATIENCE).expect("a control"), (1, text("finished")));
    let start = Instant::now();
    caller.links.shutdown(PATIENCE);
    closing.join().expect("a shutdown panicked");
    assert!(start.elapsed() < Duration::from_secs(5), "two sides that both close took {:?}", start.elapsed());
    assert!(daemon.links.control(0, text("too late")).is_err());
}

#[test]
fn a_call_that_waits_is_refused_on_the_thread_that_hands_over_a_control() {
    let (dialing, listening) = (net(Some(SECRET)), net(Some(SECRET)));
    let listener = listening.listen("127.0.0.1", 0).expect("a listener");
    let (dialed, accepted) = pair(&dialing, &listener);
    let (told, answers) = unbounded();
    let waits = move |_: usize, _: Control| {
        let _ = told.send(listener.accept(Duration::ZERO).err().map(|error| error.kind));
    };
    let _daemon = Links::start(&listening, config(1, vec![Some(accepted), None], ROOM, None, waits));
    let caller = Links::start(&dialing, config(0, vec![None, Some(dialed)], ROOM, None, |_, _| {}));
    caller.control(1, text("wait for me")).expect("the control is in line");
    assert_eq!(answers.recv_timeout(PATIENCE).expect("an answer"), Some(ErrorKind::Internal));
}
