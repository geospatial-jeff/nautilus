//! Runs on several processes, as far as the runtime is concerned: each process is a graph of its own, and the graphs
//! are joined by a [`Peers`] that this file implements in memory. All "processes" are threads of the test.
//!
//! Process 0 has the five stages of such a run, and the others all but the sinks. One group has splits in all processes: each folds its splits to a
//! sum, sends the sum as its part to the process that merges the group, and the merged sum reaches the sink of
//! process 0. So a result that is right says that every part arrived once and before the end was told.

mod common;

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{JoinHandle, sleep, spawn};
use std::time::{Duration, Instant};

use arrow::array::{ArrayRef, RecordBatch, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use common::{Tables, operator};
use nautilus_cache::Cache;
use nautilus_core::physical::{Place, StateCost};
use nautilus_core::telemetry::Tier;
use nautilus_core::{Error, ErrorKind, Lease, Operator, Payload, Result, Split, Stage, State, To, Values};
use nautilus_runtime::{Graph, GraphOutput, Held, Inbound, Limits, Peers, RecorderRegistry, Remote, Snapshot};
use nautilus_store::Store;

const STATE: usize = 1;
const MERGE: usize = 2;
const ENCODE: usize = 3;
const SINK: usize = 4;
/// What the reader of a process pays for the one group.
const SHARE: u64 = 100;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

enum Message {
    Payload { to: To, output: usize, payload: Payload, id: u64 },
    Closed,
    Done,
    Failed(Error),
    End,
}

/// What the threads that deliver share with the ports.
struct Ways {
    /// Per process its way in, from `attach` until `Peers::close`.
    inbound: Vec<Mutex<Option<Inbound>>>,
    /// Per process whether its run is over, so that nobody waits for it to attach.
    over: Vec<AtomicBool>,
    /// Per process what it has sent and the receiver has not taken in.
    held: Vec<Arc<Mutex<HashMap<u64, Held>>>>,
}

/// The connections of a run, in memory. One line per receiving process keeps what every sender sent it in order.
struct Wire {
    ways: Arc<Ways>,
    lines: Vec<Sender<(usize, Message)>>,
    next: AtomicU64,
}

impl Wire {
    /// The wire of `processes` processes and the threads that deliver on it, which end when the wire is dropped.
    fn new(processes: usize) -> (Arc<Wire>, Vec<JoinHandle<()>>) {
        let ways = Arc::new(Ways {
            inbound: (0..processes).map(|_| Mutex::default()).collect(),
            over: (0..processes).map(|_| AtomicBool::new(false)).collect(),
            held: (0..processes).map(|_| Arc::default()).collect(),
        });
        let (lines, pumps): (Vec<_>, Vec<_>) = (0..processes)
            .map(|to| {
                let (line, arrives) = channel();
                let ways = ways.clone();
                (line, spawn(move || deliver(&ways, to, arrives)))
            })
            .unzip();
        (Arc::new(Wire { ways, lines, next: AtomicU64::new(0) }), pumps)
    }

    fn attach(&self, process: usize, inbound: Inbound) {
        *lock(&self.ways.inbound[process]) = Some(inbound);
    }

    fn tell(&self, from: usize, message: impl Fn() -> Message) {
        for (to, line) in self.lines.iter().enumerate() {
            if to != from {
                let _ = line.send((from, message()));
            }
        }
    }

    /// What process 0 does when its run has ended well.
    fn end(&self) {
        self.tell(0, || Message::End);
    }
}

/// Hands process `to` what arrives for it, in order, and only once it has attached.
fn deliver(ways: &Ways, to: usize, arrives: Receiver<(usize, Message)>) {
    for (from, message) in arrives {
        let slot = loop {
            let slot = lock(&ways.inbound[to]);
            if slot.is_some() || ways.over[to].load(SeqCst) {
                break slot;
            }
            drop(slot);
            sleep(Duration::from_millis(1));
        };
        // The lock is held during the call, which is how `Peers::close` knows that none is under way.
        let Some(inbound) = &*slot else { continue };
        match message {
            Message::Payload { to, output, payload, id } => {
                let held = ways.held[from].clone();
                let _ = inbound.deliver(to, output, payload, move || drop(lock(&held).remove(&id)));
            }
            Message::Closed => inbound.closed(),
            Message::Done => inbound.done(),
            Message::Failed(error) => inbound.fail(error, false),
            Message::End => inbound.end(),
        }
    }
}

/// One process's end of the wire.
struct Port {
    wire: Arc<Wire>,
    process: usize,
}

impl Peers for Port {
    fn send(&self, process: usize, to: To, output: usize, payload: Payload, held: Held) -> Result<()> {
        let id = self.wire.next.fetch_add(1, SeqCst);
        lock(&self.wire.ways.held[self.process]).insert(id, held);
        let line = self.wire.lines.get(process).ok_or_else(|| Error::internal("no such process"))?;
        let _ = line.send((self.process, Message::Payload { to, output, payload, id }));
        Ok(())
    }
    fn closed(&self) {
        self.wire.tell(self.process, || Message::Closed);
    }
    fn done(&self) {
        self.wire.tell(self.process, || Message::Done);
    }
    fn failed(&self, error: &Error) {
        self.wire.tell(self.process, || Message::Failed(error.clone()));
    }
    fn close(&self) {
        self.wire.ways.over[self.process].store(true, SeqCst);
        *lock(&self.wire.ways.inbound[self.process]) = None;
        lock(&self.wire.ways.held[self.process]).clear();
    }
}

fn part(sum: u64, lease: Lease) -> Payload {
    Payload::State(State {
        group: 0,
        place: Place::Whole,
        columns: vec![Values::UInt64(Cow::Owned(vec![sum]))],
        keys: None,
        lease,
    })
}

/// The sum that a part brings, `None` for a process that had no split.
fn sum_of(payload: &Payload) -> Result<Option<u64>> {
    match payload {
        Payload::State(State { columns, .. }) => match &columns[..] {
            [Values::UInt64(sum)] => Ok(Some(sum[0])),
            _ => Err(Error::internal("a part of another kind")),
        },
        Payload::EndOfPart { .. } => Ok(None),
        _ => Err(Error::internal("a payload of another stage")),
    }
}

/// What is different from run to run.
#[derive(Clone)]
struct Job {
    /// How many splits each process has. Their items are numbered through all processes.
    shares: Vec<usize>,
    /// The process that merges the group.
    home: usize,
    /// How long a scan takes for a split.
    delay: Duration,
    /// The item at which the scan fails, in whichever process has it.
    bad_item: Option<u32>,
}

impl Job {
    fn new(shares: &[usize], home: usize) -> Job {
        Job { shares: shares.to_vec(), home, delay: Duration::ZERO, bad_item: None }
    }

    fn processes(&self) -> usize {
        self.shares.len()
    }

    fn first_item(&self, process: usize) -> usize {
        self.shares[..process].iter().sum()
    }

    /// The sum of all items, `None` if there is none.
    fn expected(&self) -> Option<u64> {
        let items = self.shares.iter().sum::<usize>() as u64;
        (items > 0).then(|| items * (items - 1) / 2)
    }

    fn graph(&self, process: usize, wire: &Arc<Wire>) -> Graph {
        let job = self.clone();
        let (splits, home, processes) = (self.shares[process], self.home, self.processes());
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
                    out.send(
                        To::Instance { stage: STATE, instance: 0 },
                        0,
                        part(fetched.split.item as u64, Lease::none()),
                    )
                },
                |_, _| Ok(()),
            )
        };
        let state = {
            let sum = Arc::new(AtomicU64::new(0));
            let add = sum.clone();
            operator(
                move |payload, _| {
                    add.fetch_add(sum_of(&payload)?.unwrap_or(0), SeqCst);
                    Ok(())
                },
                move |mark, out| {
                    if mark < end {
                        return Ok(());
                    }
                    let to = To::Instance { stage: MERGE, instance: 0 };
                    // A process without a split has paid for nothing and has no part.
                    let lease = if splits > 0 { out.lease(SHARE) } else { Lease::none() };
                    match (splits > 0, home == process) {
                        (true, true) => out.send(to, 0, part(sum.load(SeqCst), lease)),
                        (true, false) => out.send_away(home, to, 0, part(sum.load(SeqCst), Lease::none()), lease),
                        (false, true) => out.send(to, 0, Payload::EndOfPart { group: 0, pieces: 0 }),
                        (false, false) => out.send_away(home, to, 0, Payload::EndOfPart { group: 0, pieces: 0 }, lease),
                    }
                },
            )
        };
        let merge = {
            let (mut left, mut total) = (processes, None::<u64>);
            let unfinished = Arc::new(AtomicBool::new(true));
            let finished = unfinished.clone();
            operator(
                move |payload, out| {
                    if let Some(sum) = sum_of(&payload)? {
                        total = Some(total.unwrap_or(0) + sum);
                    }
                    left = left.checked_sub(1).ok_or_else(|| Error::internal("a part too many"))?;
                    if left > 0 {
                        return Ok(());
                    }
                    finished.store(false, SeqCst);
                    total.map_or(Ok(()), |total| out.send(To::Any { stage: ENCODE }, 0, part(total, Lease::none())))
                },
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
                    lock(&add).push(sum_of(&payload)?.ok_or_else(|| Error::internal("no sum"))?);
                    Ok(())
                },
                move |mark, out| {
                    if mark < end {
                        return Ok(());
                    }
                    match lock(&got)[..] {
                        [] => {}
                        [sum] => {
                            let schema = Schema::new(vec![Field::new("sum", DataType::UInt64, false)]);
                            let column: ArrayRef = Arc::new(UInt64Array::from(vec![sum]));
                            out.publish(0, RecordBatch::try_new(Arc::new(schema), vec![column])?);
                        }
                        _ => return Err(Error::internal("the group was finished twice")),
                    }
                    Ok(())
                },
            )
        };
        let stage =
            |name, keyed, instances: Vec<Box<dyn Operator>>| Stage { name, op_class: "Calls", keyed, instances };
        let mut stages = vec![
            stage("scan", false, vec![scan(), scan()]),
            stage("state", true, vec![state]),
            stage("merge", true, if home == process { vec![merge] } else { vec![] }),
            stage("encode", false, vec![encode(), encode()]),
        ];
        if process == 0 {
            stages.push(stage("sink", true, vec![sink]));
        }
        let first = self.first_item(process);
        let split = |at| Split { item: (first + at) as u32, blocks: vec![0], reads: vec![], decoded_bytes: 1 };
        let (port, attach) = (Port { wire: wire.clone(), process }, wire.clone());
        Graph {
            splits: (0..splits).map(split).collect(),
            stages,
            closes: Default::default(),
            state: (splits > 0).then_some(StateCost { opens: 0, closes: end, bytes: SHARE }).into_iter().collect(),
            fixed_bytes: 0,
            outputs: if process == 0 { vec![GraphOutput::default()] } else { vec![] },
            cache: Cache::alone(Store::new(1)),
            remote: Some(Remote {
                others: processes - 1,
                gathers: MERGE,
                commits: process == 0,
                peers: Arc::new(port),
                attach: Box::new(move |inbound| attach.attach(process, inbound)),
            }),
        }
    }
}

const LIMITS: Limits = Limits { threads: 3, memory: 10_000 };

/// One process of a run, on a thread of its own.
struct Process {
    run: JoinHandle<Result<Tables>>,
    registry: Arc<RecorderRegistry>,
}

impl Process {
    /// Starts a process. `stop` is asked like the `cancel` of [`nautilus_runtime::run`]. Process 0 ends the others
    /// when it has ended well.
    fn start(job: &Job, process: usize, wire: &Arc<Wire>, stop: Arc<AtomicBool>) -> Process {
        let registry = RecorderRegistry::new(Tier::Counters, 10);
        let (graph, wire, recorders) = (job.graph(process, wire), wire.clone(), registry.clone());
        let run = spawn(move || {
            let result = nautilus_runtime::run(graph, LIMITS, &recorders, &mut || stop.load(SeqCst));
            if process == 0 && result.is_ok() {
                wire.end();
            }
            result
        });
        Process { run, registry }
    }

    fn end(self) -> (Result<Tables>, Snapshot) {
        let result = self.run.join().expect("a run panicked");
        (result, self.registry.snapshot())
    }
}

/// Runs all processes of a job to their end.
fn run(job: &Job, stop: &Arc<AtomicBool>) -> Vec<(Result<Tables>, Snapshot)> {
    let (wire, pumps) = Wire::new(job.processes());
    let processes: Vec<_> = (0..job.processes()).map(|p| Process::start(job, p, &wire, stop.clone())).collect();
    let ended = processes.into_iter().map(Process::end).collect();
    drop(wire);
    pumps.into_iter().for_each(|pump| pump.join().expect("a delivering thread panicked"));
    ended
}

fn published(tables: &Tables) -> Option<u64> {
    let table = tables[0].as_ref()?;
    let sums = table.column(0).as_any().downcast_ref::<UInt64Array>().expect("a column of sums");
    assert_eq!(sums.len(), 1);
    Some(sums.value(0))
}

fn paid(snapshot: &Snapshot) -> u64 {
    snapshot.gauge("run", "memory.paid_bytes").map_or(0, |paid| paid.last)
}

#[test]
fn every_part_is_merged_once_wherever_the_group_is_merged() {
    let shares: [&[usize]; 9] =
        [&[6], &[5, 7], &[0, 4], &[3, 0], &[0, 0], &[4, 4, 4], &[0, 0, 3], &[9, 0, 1], &[1, 2, 3, 4]];
    for shares in shares {
        for home in 0..shares.len() {
            // Several times, because the threads meet in another order each time.
            for _ in 0..20 {
                let job = Job::new(shares, home);
                let ended = run(&job, &Arc::default());
                for (process, (result, snapshot)) in ended.iter().enumerate() {
                    let tables = result.as_ref().unwrap_or_else(|error| panic!("{shares:?} home {home}: {error}"));
                    assert_eq!(paid(snapshot), 0, "process {process} of {shares:?} has not got its bytes back");
                    match process {
                        0 => assert_eq!(published(tables), job.expected(), "{shares:?} home {home}"),
                        _ => assert!(tables.is_empty()),
                    }
                }
            }
        }
    }
}

#[test]
fn an_error_in_one_process_ends_all_with_that_error() {
    for (bad_item, home) in [(0, 0), (5, 1), (9, 2), (11, 0)] {
        let job = Job { bad_item: Some(bad_item), ..Job::new(&[4, 4, 4], home) };
        for (process, (result, _)) in run(&job, &Arc::default()).into_iter().enumerate() {
            let error = result.expect_err("a run with a bad tile ended well");
            assert_eq!((error.kind, &*error.message), (ErrorKind::Data, "a bad tile"), "process {process}");
        }
    }
}

#[test]
fn a_process_that_refuses_its_graph_ends_the_others() {
    let job = Job::new(&[3, 3], 0);
    let (wire, pumps) = Wire::new(2);
    let other = Process::start(&job, 0, &wire, Arc::default());
    let registry = RecorderRegistry::new(Tier::Counters, 10);
    // Less than the state of its group, so no thread of this process ever starts.
    let limits = Limits { threads: 3, memory: SHARE - 1 };
    let refused = nautilus_runtime::run(job.graph(1, &wire), limits, &registry, &mut || false).unwrap_err();
    let error = other.end().0.expect_err("a run ended well though one process had refused its part");
    assert_eq!((error.kind, error.message), (refused.kind, refused.message));
    drop(wire);
    pumps.into_iter().for_each(|pump| pump.join().unwrap());
}

#[test]
fn a_request_to_stop_in_one_process_ends_all() {
    for stopped in 0..2 {
        let job = Job { delay: Duration::from_millis(5), ..Job::new(&[400, 400], 1) };
        let (wire, pumps) = Wire::new(2);
        let stops: Vec<Arc<AtomicBool>> = (0..2).map(|_| Arc::default()).collect();
        let processes: Vec<_> = (0..2).map(|p| Process::start(&job, p, &wire, stops[p].clone())).collect();
        sleep(Duration::from_millis(50));
        stops[stopped].store(true, SeqCst);
        let start = Instant::now();
        for (result, _) in processes.into_iter().map(Process::end) {
            assert_eq!(result.expect_err("a stopped run ended well").kind, ErrorKind::Cancelled);
        }
        assert!(start.elapsed() < Duration::from_secs(1), "the runs took {:?} to stop", start.elapsed());
        drop(wire);
        pumps.into_iter().for_each(|pump| pump.join().unwrap());
    }
}

#[test]
fn a_process_without_sinks_ends_only_when_it_is_told() {
    let job = Job::new(&[3, 3], 1);
    let (wire, pumps) = Wire::new(2);
    // Process 0 does not end the other here.
    let registry = RecorderRegistry::new(Tier::Counters, 10);
    let other = Process::start(&job, 1, &wire, Arc::default());
    let tables = nautilus_runtime::run(job.graph(0, &wire), LIMITS, &registry, &mut || false).unwrap();
    assert_eq!(published(&tables), job.expected());
    sleep(Duration::from_millis(300));
    assert!(!other.run.is_finished(), "the process ended though nobody had told it that the outputs are complete");
    wire.end();
    assert!(other.end().0.unwrap().is_empty());
    drop(wire);
    pumps.into_iter().for_each(|pump| pump.join().unwrap());
}

#[test]
fn ending_a_process_that_has_not_sent_everything_is_an_error() {
    let job = Job::new(&[3, 3], 0);
    let (wire, pumps) = Wire::new(2);
    // Process 0 never runs, so the other waits for its word and cannot be done.
    let other = Process::start(&job, 1, &wire, Arc::default());
    sleep(Duration::from_millis(50));
    wire.end();
    let error = other.end().0.expect_err("a run that was ended early ended well");
    assert_eq!(error.kind, ErrorKind::Internal, "{error}");
    // Nobody will attach for process 0, and the thread that delivers to it must not wait for that.
    wire.ways.over[0].store(true, SeqCst);
    drop(wire);
    pumps.into_iter().for_each(|pump| pump.join().unwrap());
}

#[test]
fn what_is_sent_away_stays_paid_for_until_it_is_taken_in() {
    let job = Job::new(&[2, 5], 0);
    let (wire, pumps) = Wire::new(2);
    let other = Process::start(&job, 1, &wire, Arc::default());
    // Process 0 has not started, so the part of the other is in line and nobody takes it in.
    let start = Instant::now();
    while other.registry.snapshot().counter("run", "run.splits_done") < 5 || paid(&other.registry.snapshot()) != SHARE {
        assert!(start.elapsed() < Duration::from_secs(5), "the part was given back or never closed");
        sleep(Duration::from_millis(1));
    }
    sleep(Duration::from_millis(100));
    assert_eq!(paid(&other.registry.snapshot()), SHARE, "the bytes came back before the part was taken in");
    let (tables, _) = Process::start(&job, 0, &wire, Arc::default()).end();
    assert_eq!(published(&tables.unwrap()), job.expected());
    let (ended, snapshot) = other.end();
    assert!(ended.unwrap().is_empty());
    assert_eq!(paid(&snapshot), 0);
    drop(wire);
    pumps.into_iter().for_each(|pump| pump.join().unwrap());
}
