//! The queues, the compute threads and the reader.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{Builder, JoinHandle};
use std::time::{Duration, Instant};

use arrow::array::RecordBatch;
use crossbeam_channel::{Receiver, Sender, unbounded};
use nautilus_core::physical::StateCost;
use nautilus_core::{Error, FetchedSplit, Lease, Operator, Out, Payload, Rank, Result, Split, To};
use nautilus_store::Store;

use crate::budget::{Budget, Credit};
use crate::track::{Cause, Track};
use crate::{Graph, Limits, Report, StageReport};

/// Frames that an instance with a key handles before others get the thread. Its frames are short, and changing the
/// instance costs the cells it has in the cache.
const FRAMES_PER_TURN: usize = 4;

/// Panics are caught where operators are called, so a poisoned lock means nothing here.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

enum Work {
    Data {
        output: usize,
        payload: Payload,
    },
    /// A split of local files, which the thread that decodes it reads: there is no wait to hide.
    ReadLocal(Arc<Split>),
    Advance(Rank),
}

struct Frame {
    work: Work,
    ticket: Arc<Ticket>,
}

/// Held by every frame that a split or an advance has caused.
struct Ticket {
    cause: Cause,
    shared: Arc<Shared>,
    _credit: Option<Credit>,
}
impl Drop for Ticket {
    fn drop(&mut self) {
        self.shared.finished(self.cause);
    }
}

struct Instance {
    inbox: Mutex<VecDeque<Frame>>,
    /// Set while the instance is in `ready` or has the thread.
    scheduled: AtomicBool,
    operator: Mutex<Box<dyn Operator>>,
}

struct StageQueues {
    name: &'static str,
    instances: Vec<Instance>,
    /// What any free instance may take, in a stage without a key. Advances go to every inbox all the same.
    shared: Option<Mutex<VecDeque<Frame>>>,
    busy: AtomicU64,
}

/// An instance that has a frame waiting, or `None` for a thread to end.
type Turn = Option<(usize, usize)>;

struct Shared {
    stages: Vec<StageQueues>,
    ready: Sender<Turn>,
    track: Mutex<Track>,
    advances: AtomicU64,
    budget: Arc<Budget>,
    failed: AtomicBool,
    error: Mutex<Option<Error>>,
    over: Sender<()>,
    tables: Mutex<Vec<Option<RecordBatch>>>,
}

impl Shared {
    /// Must be called before the ticket of what failed is dropped. Only the first error is kept: the others are
    /// often its consequence.
    fn fail(&self, error: Error) {
        lock(&self.error).get_or_insert(error);
        self.failed.store(true, SeqCst);
        self.budget.close();
        let _ = self.over.send(());
    }

    fn has_failed(&self) -> bool {
        self.failed.load(SeqCst)
    }

    fn ticket(self: &Arc<Self>, cause: Cause, credit: Option<Credit>) -> Arc<Ticket> {
        Arc::new(Ticket { cause, shared: self.clone(), _credit: credit })
    }

    fn put(&self, stage: usize, instance: usize, frame: Frame) {
        let to = &self.stages[stage].instances[instance];
        lock(&to.inbox).push_back(frame);
        self.schedule(stage, instance);
    }

    fn schedule(&self, stage: usize, instance: usize) -> bool {
        let first = !self.stages[stage].instances[instance].scheduled.swap(true, SeqCst);
        if first {
            let _ = self.ready.send(Some((stage, instance)));
        }
        first
    }

    fn put_any(&self, stage: usize, queue: &Mutex<VecDeque<Frame>>, frame: Frame) {
        lock(queue).push_back(frame);
        // If all instances are at work, the frame is not lost: each looks at the queue again after its turn.
        let _ = (0..self.stages[stage].instances.len()).any(|at| self.schedule(stage, at));
    }

    /// Gives a split to the scan.
    fn deliver(self: &Arc<Self>, rank: Rank, work: Work, credit: Credit) {
        let ticket = self.ticket(Cause::Split(rank), Some(credit));
        if let Some(queue) = &self.stages[0].shared {
            self.put_any(0, queue, Frame { work, ticket });
        }
    }

    fn finished(self: &Arc<Self>, cause: Cause) {
        if self.has_failed() {
            return;
        }
        let mut track = lock(&self.track);
        track.finished(cause);
        drop(track);
        self.progress();
    }

    /// Tells the stages what they are ready for.
    fn progress(self: &Arc<Self>) {
        let mut track = lock(&self.track);
        let (waves, over) = (track.waves(), track.is_over());
        drop(track);
        for (stage, mark) in waves {
            self.advances.fetch_add(1, Relaxed);
            let ticket = self.ticket(Cause::Advance { stage, mark }, None);
            for instance in 0..self.stages[stage].instances.len() {
                self.put(stage, instance, Frame { work: Work::Advance(mark), ticket: ticket.clone() });
            }
        }
        if over {
            let _ = self.over.send(());
        }
    }

    fn next(&self, stage: &StageQueues, instance: &Instance) -> Option<Frame> {
        let own = lock(&instance.inbox).pop_front();
        own.or_else(|| stage.shared.as_ref().and_then(|queue| lock(queue).pop_front()))
    }

    fn turn(self: &Arc<Self>, stage_number: usize, number: usize, store: &Store) {
        let stage = &self.stages[stage_number];
        let instance = &stage.instances[number];
        let start = Instant::now();
        let mut operator = lock(&instance.operator);
        for _ in 0..if stage.shared.is_some() { 1 } else { FRAMES_PER_TURN } {
            let Some(Frame { work, ticket }) = self.next(stage, instance) else { break };
            if self.has_failed() {
                break;
            }
            let out = Call { shared: self, ticket: &ticket, stage: stage_number };
            let handled = catch_unwind(AssertUnwindSafe(|| match work {
                Work::Data { output, payload } => operator.on_data(output, payload, &out),
                Work::ReadLocal(split) => {
                    let bytes = store.read_local(&split.reads)?;
                    operator.on_data(0, Payload::Split(FetchedSplit { split, bytes }), &out)
                }
                Work::Advance(mark) => operator.on_advance(mark, &out),
            }));
            match handled {
                Ok(Ok(())) => {}
                Ok(Err(error)) => self.fail(error),
                Err(panic) => {
                    let text = panic.downcast_ref::<String>().map(String::as_str);
                    let text = text.or(panic.downcast_ref::<&str>().copied()).unwrap_or("no message");
                    self.fail(Error::internal(format!("panic in stage {}: {text}", stage.name)));
                }
            }
            // The ticket goes only now: the run is marked as failed if it has to be, and all that was sent has its own.
            drop(ticket);
        }
        drop(operator);
        stage.busy.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        // First free, then look: a frame that came in between finds the instance free or is seen here.
        instance.scheduled.store(false, SeqCst);
        let waiting = !lock(&instance.inbox).is_empty() || stage.shared.as_ref().is_some_and(|q| !lock(q).is_empty());
        if waiting {
            self.schedule(stage_number, number);
        }
    }

    /// Admits the splits in rank order, each when its bytes and the state it opens are paid for.
    fn read(self: &Arc<Self>, splits: Vec<Split>, mut state: Vec<StateCost>, store: &Store) -> Result<()> {
        state.sort_by_key(|s| s.opens);
        let mut state = state.into_iter().peekable();
        for (rank, split) in splits.into_iter().enumerate() {
            let rank = rank as Rank;
            let mut opened = 0;
            while let Some(cost) = state.next_if(|s| s.opens == rank) {
                opened += cost.bytes;
            }
            let cost = split.cost();
            if !self.budget.pay(opened) || !self.budget.pay(cost) {
                return Ok(());
            }
            let credit = self.budget.credit(cost);
            if split.reads.iter().all(|r| Store::is_local(&r.object)) {
                self.deliver(rank, Work::ReadLocal(Arc::new(split)), credit);
                continue;
            }
            let shared = self.clone();
            store.start(split.reads.clone(), move |answer| match answer {
                Ok(bytes) => {
                    let payload = Payload::Split(FetchedSplit { split: Arc::new(split), bytes });
                    shared.deliver(rank, Work::Data { output: 0, payload }, credit);
                }
                Err(error) => shared.fail(error),
            })?;
        }
        Ok(())
    }
}

/// The [`Out`] of one call.
struct Call<'a> {
    shared: &'a Arc<Shared>,
    ticket: &'a Arc<Ticket>,
    stage: usize,
}

impl Out for Call<'_> {
    fn send(&self, to: To, output: usize, payload: Payload) -> Result<()> {
        let (To::Instance { stage, .. } | To::Any { stage }) = to;
        let wrong = || Error::internal(format!("stage {} cannot send to {to:?}", self.shared.stages[self.stage].name));
        let target = self.shared.stages.get(stage).filter(|_| stage > self.stage).ok_or_else(wrong)?;
        let frame = Frame { work: Work::Data { output, payload }, ticket: self.ticket.clone() };
        match (to, &target.shared) {
            (To::Any { .. }, Some(queue)) => self.shared.put_any(stage, queue, frame),
            (To::Instance { instance, .. }, None) if instance < target.instances.len() => {
                self.shared.put(stage, instance, frame);
            }
            _ => {
                // The frame's ticket must outlive the failure, see `Shared::fail`; the caller's ticket does.
                return Err(wrong());
            }
        }
        Ok(())
    }
    fn lease(&self, bytes: u64) -> Lease {
        Lease::new(bytes, self.shared.budget.clone())
    }
    fn publish(&self, output: usize, table: RecordBatch) {
        lock(&self.shared.tables)[output] = Some(table);
    }
}

/// All threads of a run.
pub(crate) struct Threads {
    shared: Arc<Shared>,
    store: Arc<Store>,
    over: Receiver<()>,
    workers: Vec<JoinHandle<()>>,
    reader: Option<JoinHandle<()>>,
}

impl Threads {
    pub(crate) fn start(graph: Graph, limits: Limits) -> Result<Threads> {
        let (ready, turns) = unbounded::<Turn>();
        let (over, is_over) = unbounded();
        let count = graph.stages.len();
        let stages = graph.stages.into_iter().map(|stage| StageQueues {
            name: stage.name,
            shared: (!stage.keyed).then(Mutex::default),
            busy: AtomicU64::new(0),
            instances: stage
                .instances
                .into_iter()
                .map(|operator| Instance {
                    inbox: Mutex::default(),
                    scheduled: AtomicBool::new(false),
                    operator: Mutex::new(operator),
                })
                .collect(),
        });
        let shared = Arc::new(Shared {
            stages: stages.collect(),
            ready,
            track: Mutex::new(Track::new(graph.splits.len() as Rank, graph.closes, count)),
            advances: AtomicU64::new(0),
            budget: Budget::new(limits.memory, graph.fixed_bytes),
            failed: AtomicBool::new(false),
            error: Mutex::new(None),
            over,
            tables: Mutex::new((0..graph.outputs).map(|_| None).collect()),
        });
        let store = Arc::new(graph.store);
        let mut threads = Threads { shared, store, over: is_over, workers: vec![], reader: None };
        for _ in 0..limits.threads {
            let (shared, store, turns) = (threads.shared.clone(), threads.store.clone(), turns.clone());
            let work = move || {
                for turn in turns.iter() {
                    let Some((stage, instance)) = turn else { return };
                    // Operators' panics are caught closer to them. This is for faults of the runtime, which would
                    // otherwise leave the run waiting for a frame that nobody handles.
                    if catch_unwind(AssertUnwindSafe(|| shared.turn(stage, instance, &store))).is_err() {
                        shared.fail(Error::internal("panic in the runtime"));
                    }
                }
            };
            match Builder::new().name("nautilus-compute".into()).spawn(work) {
                Ok(worker) => threads.workers.push(worker),
                Err(error) => {
                    threads.fail(error.into());
                    return threads.finish().map(|_| unreachable!("the run has failed"));
                }
            }
        }
        // Ends an empty run, which has no ticket whose drop could do it.
        if graph.splits.is_empty() {
            threads.shared.progress();
        }
        let (shared, store) = (threads.shared.clone(), threads.store.clone());
        let read = move || {
            if let Err(error) = shared.read(graph.splits, graph.state, &store) {
                shared.fail(error);
            }
        };
        match Builder::new().name("nautilus-reader".into()).spawn(read) {
            Ok(reader) => threads.reader = Some(reader),
            Err(error) => threads.fail(error.into()),
        }
        Ok(threads)
    }

    pub(crate) fn fail(&self, error: Error) {
        self.shared.fail(error);
    }

    /// Waits up to `time` for the end of the run or its first error.
    pub(crate) fn wait(&self, time: Duration) -> bool {
        self.over.recv_timeout(time).is_ok()
    }

    /// Ends all threads and frees everything the run holds, then returns its error or its report.
    pub(crate) fn finish(self) -> Result<Report> {
        let Threads { shared, store, workers, reader, .. } = self;
        for _ in &workers {
            let _ = shared.ready.send(None);
        }
        for thread in workers.into_iter().chain(reader) {
            if thread.join().is_err() {
                shared.fail(Error::internal("a thread of the runtime panicked"));
            }
        }
        let traffic = store.traffic();
        // The last owner: this ends the io threads, and with them requests that hold tickets.
        drop(store);
        // After a failure frames are left, whose tickets hold `shared`. They are taken out first, so that no lock is
        // held while they are dropped.
        for stage in &shared.stages {
            let left = stage.instances.iter().map(|i| &i.inbox).chain(&stage.shared);
            drop(left.map(|queue| std::mem::take(&mut *lock(queue))).collect::<Vec<_>>());
        }
        if let Some(error) = lock(&shared.error).take() {
            return Err(error);
        }
        let (unreturned, peak) = shared.budget.paid();
        Ok(Report {
            tables: std::mem::take(&mut *lock(&shared.tables)),
            advances: shared.advances.load(Relaxed),
            waited_for_memory_seconds: shared.budget.waited_seconds(),
            requests: traffic.requests,
            bytes_read: traffic.bytes,
            peak_paid_bytes: peak,
            unreturned_bytes: unreturned,
            stages: shared
                .stages
                .iter()
                .map(|stage| StageReport {
                    name: stage.name,
                    instances: stage.instances.len(),
                    busy_seconds: stage.busy.load(Relaxed) as f64 / 1e9,
                })
                .collect(),
            ..Report::default()
        })
    }
}
