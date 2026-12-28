//! The queues, the compute threads and the reader.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{Builder, JoinHandle};
use std::time::{Duration, Instant};

use arrow::array::RecordBatch;
use bytes::Bytes;
use crossbeam_channel::{Receiver, Sender, unbounded};
use nautilus_core::physical::StateCost;
use nautilus_core::{Error, FetchedSplit, Lease, Operator, Out, Payload, Rank, Result, Split, To};
use nautilus_store::{Store, Traffic};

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
    credit: Option<Credit>,
}
impl Drop for Ticket {
    fn drop(&mut self) {
        // First, so that a split that counts as finished has given back its bytes: `Budget::pay` relies on it.
        drop(self.credit.take());
        self.shared.finished(self.cause);
    }
}

/// A split whose requests are under way.
///
/// If the store drops it instead of answering, the run fails. No ticket exists yet, so nobody else would miss the
/// split, and the run would wait for it for ever.
struct Awaited {
    shared: Arc<Shared>,
    split: Option<(Rank, Arc<Split>, Credit)>,
}
impl Awaited {
    fn answer(mut self, bytes: Result<Vec<Bytes>>) {
        let Some((rank, split, credit)) = self.split.take() else { return };
        match bytes {
            Ok(bytes) => {
                let payload = Payload::Split(FetchedSplit { split, bytes });
                self.shared.deliver(rank, Work::Data { output: 0, payload }, credit);
            }
            Err(error) => self.shared.fail(error),
        }
    }
}
impl Drop for Awaited {
    fn drop(&mut self) {
        if let Some((rank, ..)) = &self.split {
            self.shared.fail(Error::internal(format!("the store has dropped the requests of split {rank}")));
        }
    }
}

struct Instance {
    inbox: Mutex<VecDeque<Frame>>,
    /// Set while the instance is in `ready` or has the thread.
    scheduled: AtomicBool,
    operator: Mutex<Box<dyn Operator>>,
    calls: AtomicU64,
    busy: AtomicU64,
}

struct StageQueues {
    name: &'static str,
    instances: Vec<Instance>,
    /// What any free instance may take, in a stage without a key. Advances go to every inbox all the same.
    shared: Option<Mutex<VecDeque<Frame>>>,
}

/// An instance that has a frame waiting, or `None` for a thread to end.
type Turn = Option<(usize, usize)>;

struct Shared {
    stages: Vec<StageQueues>,
    ready: Sender<Turn>,
    track: Mutex<Track>,
    advances: AtomicU64,
    /// Nanoseconds that compute threads have spent in `Store::read_local`.
    reading: AtomicU64,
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

    /// Ends the run, unless the sinks are already committing: then a part of the outputs would be left behind.
    fn cancel(&self) {
        let track = lock(&self.track);
        if !track.is_committing() {
            self.fail(Error::cancelled("the run was cancelled"));
        }
    }

    fn has_failed(&self) -> bool {
        self.failed.load(SeqCst)
    }

    fn ticket(self: &Arc<Self>, cause: Cause, credit: Option<Credit>) -> Arc<Ticket> {
        Arc::new(Ticket { cause, shared: self.clone(), credit })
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
        self.progress(|track| track.finished(cause));
    }

    /// Changes what is known about the run, and tells the stages what they are ready for because of it.
    fn progress(self: &Arc<Self>, change: impl FnOnce(&mut Track)) {
        let mut track = lock(&self.track);
        // Behind the lock, so that a run which `cancel` has ended does not commit.
        if self.has_failed() {
            return;
        }
        change(&mut track);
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
        let mut operator = lock(&instance.operator);
        for _ in 0..if stage.shared.is_some() { 1 } else { FRAMES_PER_TURN } {
            let Some(Frame { work, ticket }) = self.next(stage, instance) else { break };
            if self.has_failed() {
                break;
            }
            let out = Call { shared: self, ticket: &ticket, stage: stage_number };
            let mut start = Instant::now();
            let handled = catch_unwind(AssertUnwindSafe(|| match work {
                Work::Data { output, payload } => operator.on_data(output, payload, &out),
                Work::ReadLocal(split) => {
                    let bytes = store.read_local(&split.reads);
                    self.reading.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
                    start = Instant::now();
                    operator.on_data(0, Payload::Split(FetchedSplit { split, bytes: bytes? }), &out)
                }
                Work::Advance(mark) => operator.on_advance(mark, &out),
            }));
            instance.busy.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
            instance.calls.fetch_add(1, Relaxed);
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
            let is_idle = || lock(&self.track).is_idle(rank);
            let Some(credit) = self.budget.pay(split.cost(), opened, is_idle)? else { return Ok(()) };
            if split.reads.iter().all(|r| Store::is_local(&r.object)) {
                self.deliver(rank, Work::ReadLocal(Arc::new(split)), credit);
                continue;
            }
            let reads = split.reads.clone();
            let awaited = Awaited { shared: self.clone(), split: Some((rank, Arc::new(split), credit)) };
            store.start(reads, move |bytes| awaited.answer(bytes))?;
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
        if self.shared.has_failed() {
            // Lets a long call end here. The error itself is not seen, because the run has one already.
            return Err(Error::cancelled("the run has failed"));
        }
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
        self.shared.budget.lease(bytes).unwrap_or_else(|| {
            let stage = self.shared.stages[self.stage].name;
            self.shared.fail(Error::internal(format!("stage {stage} takes over {bytes} bytes; fewer were paid for")));
            Lease::none()
        })
    }
    fn publish(&self, output: usize, table: RecordBatch) {
        lock(&self.shared.tables)[output] = Some(table);
    }
}

/// Runs what a thread of the runtime does. Operators' panics are caught closer to them; this is for faults of the
/// runtime, which would otherwise leave the run waiting for what that thread was to do.
fn guard(shared: &Shared, work: impl FnOnce()) {
    if catch_unwind(AssertUnwindSafe(work)).is_err() {
        shared.fail(Error::internal("panic in the runtime"));
    }
}

/// All threads of a run. Dropping it ends them.
pub(crate) struct Threads {
    shared: Arc<Shared>,
    /// Until [`Threads::end`].
    store: Option<Arc<Store>>,
    over: Receiver<()>,
    workers: Vec<JoinHandle<()>>,
    reader: Option<JoinHandle<()>>,
}

impl Threads {
    pub(crate) fn start(graph: Graph, limits: Limits) -> Threads {
        let (ready, turns) = unbounded::<Turn>();
        let (over, is_over) = unbounded();
        let count = graph.stages.len();
        let stages = graph.stages.into_iter().map(|stage| StageQueues {
            name: stage.name,
            shared: (!stage.keyed).then(Mutex::default),
            instances: stage
                .instances
                .into_iter()
                .map(|operator| Instance {
                    inbox: Mutex::default(),
                    scheduled: AtomicBool::new(false),
                    operator: Mutex::new(operator),
                    calls: AtomicU64::new(0),
                    busy: AtomicU64::new(0),
                })
                .collect(),
        });
        let shared = Arc::new(Shared {
            stages: stages.collect(),
            ready,
            track: Mutex::new(Track::new(graph.splits.len() as Rank, graph.closes, count)),
            advances: AtomicU64::new(0),
            reading: AtomicU64::new(0),
            budget: Budget::new(limits.memory, graph.fixed_bytes),
            failed: AtomicBool::new(false),
            error: Mutex::new(None),
            over,
            tables: Mutex::new((0..graph.outputs).map(|_| None).collect()),
        });
        let store = Arc::new(graph.store);
        let mut threads = Threads {
            shared: shared.clone(),
            store: Some(store.clone()),
            over: is_over,
            workers: vec![],
            reader: None,
        };
        for _ in 0..limits.threads {
            let (shared, store, turns) = (shared.clone(), store.clone(), turns.clone());
            let work = move || {
                while let Ok(Some((stage, instance))) = turns.recv() {
                    guard(&shared, || shared.turn(stage, instance, &store));
                }
            };
            match Builder::new().name("nautilus-compute".into()).spawn(work) {
                Ok(worker) => threads.workers.push(worker),
                Err(error) => {
                    threads.shared.fail(error.into());
                    return threads;
                }
            }
        }
        // Ends an empty run, which has no ticket whose drop could do it.
        if graph.splits.is_empty() {
            shared.progress(|_| {});
        }
        let read = {
            let shared = shared.clone();
            move || {
                guard(&shared, || {
                    if let Err(error) = shared.read(graph.splits, graph.state, &store) {
                        shared.fail(error);
                    }
                })
            }
        };
        match Builder::new().name("nautilus-reader".into()).spawn(read) {
            Ok(reader) => threads.reader = Some(reader),
            Err(error) => shared.fail(error.into()),
        }
        threads
    }

    /// Asks the run to end. Without effect once the sinks commit.
    pub(crate) fn cancel(&self) {
        self.shared.cancel();
    }

    /// Waits up to `time` for the end of the run or its first error.
    pub(crate) fn wait(&self, time: Duration) -> bool {
        self.over.recv_timeout(time).is_ok()
    }

    /// Ends all threads, those of the store too, and drops every frame and every request.
    fn end(&mut self) -> Traffic {
        for _ in &self.workers {
            let _ = self.shared.ready.send(None);
        }
        for thread in self.workers.drain(..).chain(self.reader.take()) {
            if thread.join().is_err() {
                self.shared.fail(Error::internal("a thread of the runtime panicked"));
            }
        }
        let store = self.store.take();
        let traffic = store.as_ref().map(|store| store.traffic()).unwrap_or_default();
        // The last owner: this ends the io threads, and with them the requests that are still open.
        drop(store);
        // After a failure frames are left, whose tickets hold `shared`. They are taken out first, so that no lock is
        // held while they are dropped.
        for stage in &self.shared.stages {
            let left = stage.instances.iter().map(|i| &i.inbox).chain(&stage.shared);
            drop(left.map(|queue| std::mem::take(&mut *lock(queue))).collect::<Vec<_>>());
        }
        traffic
    }

    /// Ends all threads and frees everything the run holds, then returns its error or its report.
    pub(crate) fn finish(mut self) -> Result<Report> {
        let traffic = self.end();
        let shared = &self.shared;
        debug_assert_eq!(Arc::strong_count(shared), 1, "a frame, a request or a thread is left");
        let budget = shared.budget.clone();
        let stage = |stage: &StageQueues| {
            let busy = || stage.instances.iter().map(|instance| instance.busy.load(Relaxed));
            StageReport {
                name: stage.name,
                instances: stage.instances.len(),
                calls: stage.instances.iter().map(|instance| instance.calls.load(Relaxed)).sum(),
                busy_seconds: busy().sum::<u64>() as f64 / 1e9,
                busiest_seconds: busy().max().unwrap_or(0) as f64 / 1e9,
            }
        };
        let result = match lock(&shared.error).take() {
            Some(error) => Err(error),
            None => Ok(Report {
                tables: std::mem::take(&mut *lock(&shared.tables)),
                stages: shared.stages.iter().map(stage).collect(),
                advances: shared.advances.load(Relaxed),
                reading_seconds: shared.reading.load(Relaxed) as f64 / 1e9,
                waited_for_memory_seconds: budget.waited_seconds(),
                requests: traffic.requests,
                repeated_requests: traffic.repeated,
                bytes_read: traffic.bytes,
                peak_paid_bytes: budget.peak(),
                unreturned_bytes: budget.outstanding().0,
                ..Report::default()
            }),
        };
        // The operators go with the last owner, and with them the leases they hold.
        drop(self);
        let (paid, state) = budget.outstanding();
        debug_assert_eq!(paid, state, "a ticket or a lease has not given back its bytes");
        result
    }
}

impl Drop for Threads {
    fn drop(&mut self) {
        // Not after `finish`: this is for a panic of the caller, who then no longer waits for the run.
        if self.store.is_some() {
            self.shared.fail(Error::cancelled("the caller has panicked"));
            self.end();
        }
    }
}
