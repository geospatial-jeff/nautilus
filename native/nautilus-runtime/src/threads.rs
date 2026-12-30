//! The queues, the compute threads and the reader, and the way in for what other processes send.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::thread::{Builder, JoinHandle};
use std::time::Duration;

use arrow::array::RecordBatch;
use bytes::Bytes;
use crossbeam_channel::{Receiver, Sender, unbounded};
use nautilus_core::physical::StateCost;
use nautilus_core::telemetry::{InstanceRecorder, RunRecorder, Tier};
use nautilus_core::{Error, FetchedSplit, Lease, Operator, Out, Payload, Rank, Result, Split, To};
use nautilus_store::Store;

use crate::budget::{Budget, Credit};
use crate::registry::Place;
use crate::track::{Cause, Track};
use crate::{Graph, Held, Limits, Peers, RecorderRegistry};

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

/// Held by every frame that a split, an advance or a payload of another process has caused.
struct Ticket {
    cause: Cause,
    shared: Arc<Shared>,
    credit: Option<Credit>,
    /// For a payload of another process: tells the sender that it has been taken in, see [`Inbound::deliver`].
    taken: Option<Taken>,
}
type Taken = Box<dyn FnOnce() + Send + Sync>;
impl Drop for Ticket {
    fn drop(&mut self) {
        // First, so that a split that counts as finished has given back its bytes: `Budget::pay` relies on it.
        drop(self.credit.take());
        // Before the run takes note: what this process says because of it then follows in line. Not after a failure,
        // when the payload may not have been handled.
        if let Some(taken) = self.taken.take()
            && !self.shared.has_failed()
        {
            taken();
        }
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
            Err(error) => {
                self.shared.fail_at(Place { phase: "read", split: Some(rank), ..Place::default() }, error);
            }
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
    budget: Arc<Budget>,
    /// `None` if the run records nothing.
    recorder: Option<Arc<RunRecorder>>,
    registry: Arc<RecorderRegistry>,
    failed: AtomicBool,
    error: Mutex<Option<Error>>,
    over: Sender<()>,
    tables: Mutex<Vec<Option<RecordBatch>>>,
    /// `None` in a run on one process.
    peers: Option<Arc<dyn Peers>>,
    /// Payloads in line for other processes that still hold what the reader paid for them.
    away: Arc<AtomicU64>,
}

impl Shared {
    /// Must be called before the ticket of what failed is dropped. Only the first error is kept: the others are
    /// often its consequence.
    fn fail(&self, error: Error) {
        self.fail_at(Place::default(), error);
    }

    fn fail_at(&self, place: Place, error: Error) {
        self.fail_and_tell(place, error, true);
    }

    /// `tell` is false for an error that another process has told all the others itself.
    fn fail_and_tell(&self, place: Place, error: Error, tell: bool) {
        let mut first = lock(&self.error);
        let is_first = first.is_none();
        if is_first {
            // Behind the lock, so that the record names the error that the run returns.
            self.registry.failed(place, &error);
            *first = Some(error.clone());
        }
        drop(first);
        self.failed.store(true, SeqCst);
        self.budget.close();
        let _ = self.over.send(());
        if let (true, true, Some(peers)) = (is_first, tell, &self.peers) {
            peers.failed(&error);
        }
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
        Arc::new(Ticket { cause, shared: self.clone(), credit, taken: None })
    }

    fn put(&self, stage: usize, instance: usize, frame: Frame) {
        let to = &self.stages[stage].instances[instance];
        self.waits(stage);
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

    /// Counts a frame that is about to wait for a stage. Before it is in the queue, because it may be taken out at once.
    fn waits(&self, stage: usize) {
        if let Some(recorder) = &self.recorder {
            recorder.stages[stage].queue_depth.add(1);
        }
    }

    fn put_any(&self, stage: usize, queue: &Mutex<VecDeque<Frame>>, frame: Frame) {
        self.waits(stage);
        lock(queue).push_back(frame);
        // If all instances are at work, the frame is not lost: each looks at the queue again after its turn.
        let _ = (0..self.stages[stage].instances.len()).any(|at| self.schedule(stage, at));
    }

    /// Gives a frame to whom `to` names. `None`, and the frame is dropped, if there is no such stage or instance, or
    /// if the stage is addressed in the way of the other kind.
    fn put_to(&self, to: To, frame: Frame) -> Option<()> {
        let (To::Instance { stage, .. } | To::Any { stage }) = to;
        let target = self.stages.get(stage)?;
        match (to, &target.shared) {
            (To::Instance { instance, .. }, None) if instance < target.instances.len() => {
                self.put(stage, instance, frame);
            }
            (To::Any { .. }, Some(queue)) => self.put_any(stage, queue, frame),
            _ => return None,
        }
        Some(())
    }

    /// Gives a split to the scan.
    fn deliver(self: &Arc<Self>, rank: Rank, work: Work, credit: Credit) {
        let ticket = self.ticket(Cause::Split(rank), Some(credit));
        if let Some(queue) = &self.stages[0].shared {
            self.put_any(0, queue, Frame { work, ticket });
        }
    }

    fn finished(self: &Arc<Self>, cause: Cause) {
        self.progress(|track| {
            track.finished(cause);
            if let (Cause::Split(rank), Some(recorder)) = (cause, &self.recorder) {
                recorder.splits_done.add(1);
                recorder.event(Tier::Full, "split.finished", || vec![("split", rank.into())]);
            }
        });
    }

    /// Changes what is known about the run, and tells the stages, and the other processes, what follows from it.
    fn progress(self: &Arc<Self>, change: impl FnOnce(&mut Track)) {
        let mut track = lock(&self.track);
        // Behind the lock, so that a run which `cancel` has ended does not commit.
        if self.has_failed() {
            return;
        }
        change(&mut track);
        let (waves, over, says) = (track.waves(), track.is_over(), track.says());
        drop(track);
        // Whoever dropped the last ticket has put in line before this all that the ticket made it send away.
        if let Some(peers) = &self.peers {
            if says.closed {
                peers.closed();
            }
            if says.done {
                peers.done();
            }
        }
        for (stage, mark) in waves {
            if let Some(recorder) = &self.recorder {
                recorder.advances.add(1);
            }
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
        let of_stage = self.recorder.as_ref().map(|recorder| &recorder.stages[stage_number]);
        let recorder = of_stage.map(|stage| &stage.instances[number]);
        for _ in 0..if stage.shared.is_some() { 1 } else { FRAMES_PER_TURN } {
            let Some(Frame { work, ticket }) = self.next(stage, instance) else { break };
            if let Some(of_stage) = of_stage {
                of_stage.queue_depth.sub(1);
            }
            if self.has_failed() {
                break;
            }
            let out = Call { shared: self, ticket: &ticket, stage: stage_number, instance: number, recorder };
            let is_advance = matches!(work, Work::Advance(_));
            let mut timer = recorder.map(InstanceRecorder::start);
            let handled = catch_unwind(AssertUnwindSafe(|| match work {
                Work::Data { output, payload } => {
                    out.received(&payload);
                    operator.on_data(output, payload, &out)
                }
                Work::ReadLocal(split) => {
                    let bytes = store.read_local(&split.reads);
                    if let Some(timer) = &mut timer {
                        timer.has_read();
                    }
                    let payload = Payload::Split(FetchedSplit { split, bytes: bytes? });
                    out.received(&payload);
                    operator.on_data(0, payload, &out)
                }
                Work::Advance(mark) => operator.on_advance(mark, &out),
            }));
            let rows = timer.map(|timer| timer.end(is_advance));
            let error = match handled {
                Ok(Ok(())) => None,
                Ok(Err(error)) => Some(error),
                Err(panic) => {
                    let text = panic.downcast_ref::<String>().map(String::as_str);
                    let text = text.or(panic.downcast_ref::<&str>().copied()).unwrap_or("no message");
                    Some(Error::internal(format!("panic in stage {}: {text}", stage.name)))
                }
            };
            if let Some(error) = error {
                let place = Place {
                    instance: Some((stage_number, number)),
                    phase: if is_advance { "on_advance" } else { "process" },
                    split: if let Cause::Split(rank) = ticket.cause { Some(rank) } else { None },
                    rows: rows.filter(|_| !is_advance),
                };
                self.fail_at(place, error);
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
            let (mut opened, mut groups) = (0, 0);
            while let Some(cost) = state.next_if(|s| s.opens == rank) {
                opened += cost.bytes;
                groups += 1;
            }
            // What is in line for another process gives its bytes back without any thread of this one.
            let is_idle = || lock(&self.track).is_idle(rank) && self.away.load(SeqCst) == 0;
            let Some(credit) = self.budget.pay(rank, split.cost(), opened, is_idle)? else { return Ok(()) };
            if let Some(recorder) = &self.recorder {
                recorder.splits_admitted.add(1);
                recorder.groups_open.add(groups);
            }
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
    instance: usize,
    recorder: Option<&'a InstanceRecorder>,
}

impl Call<'_> {
    fn received(&self, payload: &Payload) {
        if let Some(recorder) = self.recorder {
            recorder.batches_in.add(1);
            recorder.rows_in.add(payload.rows());
            if recorder.counts_bytes() {
                recorder.bytes_in.add(payload.bytes());
            }
        }
    }

    fn sends(&self, payload: &Payload) {
        if let Some(recorder) = self.recorder {
            recorder.batches_out.add(1);
            recorder.rows_out.add(payload.rows());
            if recorder.counts_bytes() {
                recorder.bytes_out.add(payload.bytes());
            }
        }
    }
}

impl Out for Call<'_> {
    fn send(&self, to: To, output: usize, payload: Payload) -> Result<()> {
        if self.shared.has_failed() {
            // Lets a long call end here. The error itself is not seen, because the run has one already.
            return Err(Error::cancelled("the run has failed"));
        }
        let (To::Instance { stage, .. } | To::Any { stage }) = to;
        let wrong = || Error::internal(format!("stage {} cannot send to {to:?}", self.shared.stages[self.stage].name));
        if stage <= self.stage {
            return Err(wrong());
        }
        self.sends(&payload);
        let frame = Frame { work: Work::Data { output, payload }, ticket: self.ticket.clone() };
        self.shared.put_to(to, frame).ok_or_else(wrong)
    }
    fn send_away(&self, process: usize, to: To, output: usize, payload: Payload, lease: Lease) -> Result<()> {
        if self.shared.has_failed() {
            return Err(Error::cancelled("the run has failed"));
        }
        let (To::Instance { stage, .. } | To::Any { stage }) = to;
        let name = self.shared.stages[self.stage].name;
        let Some(peers) = self.shared.peers.as_ref().filter(|_| stage >= self.stage) else {
            return Err(Error::internal(format!("stage {name} cannot send to {to:?} of process {process}")));
        };
        self.sends(&payload);
        self.shared.away.fetch_add(1, SeqCst);
        peers.send(process, to, output, payload, Held::new(lease, self.shared.away.clone()))
    }
    fn lease(&self, bytes: u64) -> Lease {
        self.shared.budget.lease(bytes).unwrap_or_else(|| {
            let stage = self.shared.stages[self.stage].name;
            let error = Error::internal(format!("stage {stage} takes over {bytes} bytes; fewer were paid for"));
            let instance = Some((self.stage, self.instance));
            self.shared.fail_at(Place { instance, phase: "on_advance", ..Place::default() }, error);
            Lease::none()
        })
    }
    fn publish(&self, output: usize, table: RecordBatch) {
        lock(&self.shared.tables)[output] = Some(table);
    }
    fn recorder(&self) -> Option<&InstanceRecorder> {
        self.recorder
    }
}

/// The way into a run for what the other processes send and say. It does not keep the run alive: once the run is
/// over, every call does nothing or returns an error.
///
/// No call waits, so the thread that reads a connection may make it. What one process sends and says must arrive here
/// in the order in which it was sent: the run relies on a payload being in its inbox before the word that follows it.
/// A panic in a call fails the run and is not passed on, because the thread that calls belongs to somebody else.
#[derive(Clone)]
pub struct Inbound(Weak<Shared>);

impl Inbound {
    /// Hands a payload of another process to an instance of this one. `taken` is called when the instance has handled
    /// it and everything that it sent on because of it is handled too: the sender may then give back what it paid
    /// for the payload, and send the next. It is dropped without a call if the run fails first.
    ///
    /// An error if there is no such instance, and when the run is over.
    pub fn deliver(
        &self,
        to: To,
        output: usize,
        payload: Payload,
        taken: impl FnOnce() + Send + Sync + 'static,
    ) -> Result<()> {
        let Some(shared) = self.0.upgrade().filter(|shared| !shared.has_failed()) else {
            return Err(Error::cancelled("the run is over"));
        };
        let mut delivered = Err(Error::internal("panic in the runtime"));
        guard(&shared, || {
            // Before the frame is in a queue: its ticket may be gone at once.
            lock(&shared.track).arrives();
            let taken: Option<Taken> = Some(Box::new(taken));
            let ticket = Ticket { cause: Cause::Remote, shared: shared.clone(), credit: None, taken };
            let frame = Frame { work: Work::Data { output, payload }, ticket: Arc::new(ticket) };
            let wrong = || Error::internal(format!("another process has sent a payload to {to:?}, which is not there"));
            // The frame is dropped if nobody takes it, and its ticket then says so to the run.
            delivered = shared.put_to(to, frame).ok_or_else(wrong);
        });
        delivered
    }

    /// Another process says that it has sent all its parts.
    pub fn closed(&self) {
        if let Some(shared) = self.0.upgrade() {
            guard(&shared, || shared.progress(|track| track.peer_closed()));
        }
    }

    /// Another process says that it has sent everything.
    pub fn done(&self) {
        if let Some(shared) = self.0.upgrade() {
            guard(&shared, || shared.progress(|track| track.peer_done()));
        }
    }

    /// Fails the run with the error of another process, or with that of a connection. `tell` says whether the other
    /// processes have to be told: not if the one that failed has told them itself.
    ///
    /// Without effect once the sinks commit, as [`run`](crate::run) says of a request to stop: every other process
    /// has sent everything by then, so its failure takes nothing from the outputs.
    pub fn fail(&self, error: Error, tell: bool) {
        let Some(shared) = self.0.upgrade() else { return };
        let track = lock(&shared.track);
        if !track.is_committing() {
            shared.fail_and_tell(Place::default(), error, tell);
        }
    }

    /// Ends the run of a process that has no sinks: the process that has them says that the outputs are complete.
    /// It is an error if this process has not sent everything yet, because the outputs then lack a part.
    pub fn end(&self) {
        let Some(shared) = self.0.upgrade() else { return };
        if lock(&shared.track).has_said_done() {
            let _ = shared.over.send(());
        } else {
            shared.fail(Error::internal("the run was ended before this process had sent everything"));
        }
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
    pub(crate) fn start(graph: Graph, limits: Limits, registry: &Arc<RecorderRegistry>) -> Threads {
        let recorder = registry.start(&graph);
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
                })
                .collect(),
        });
        let mut track = Track::new(graph.splits.len() as Rank, graph.closes, count);
        let (mut peers, mut attach) = (None, None);
        if let Some(remote) = graph.remote {
            track = track.with_others(remote.others, remote.gathers, remote.commits);
            (peers, attach) = (Some(remote.peers), Some(remote.attach));
        }
        let shared = Arc::new(Shared {
            stages: stages.collect(),
            ready,
            track: Mutex::new(track),
            budget: Budget::new(limits.memory, graph.fixed_bytes, recorder.clone()),
            recorder,
            registry: registry.clone(),
            failed: AtomicBool::new(false),
            error: Mutex::new(None),
            over,
            tables: Mutex::new(graph.outputs.iter().map(|_| None).collect()),
            peers,
            away: Arc::default(),
        });
        // Before the first split is read, so that nothing this process sends can be answered too early.
        if let Some(attach) = attach {
            attach(Inbound(Arc::downgrade(&shared)));
        }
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
    fn end(&mut self) {
        for _ in &self.workers {
            let _ = self.shared.ready.send(None);
        }
        for thread in self.workers.drain(..).chain(self.reader.take()) {
            if thread.join().is_err() {
                self.shared.fail(Error::internal("a thread of the runtime panicked"));
            }
        }
        // The last owner: this ends the io threads, and with them the requests that are still open.
        drop(self.store.take());
        // What is still in line for another process holds bytes of the reader, and a call of another process that is
        // under way holds `shared`. `finish` counts both.
        if let Some(peers) = &self.shared.peers {
            peers.close();
        }
        // After a failure frames are left, whose tickets hold `shared`. They are taken out first, so that no lock is
        // held while they are dropped.
        for stage in &self.shared.stages {
            let left = stage.instances.iter().map(|i| &i.inbox).chain(&stage.shared);
            drop(left.map(|queue| std::mem::take(&mut *lock(queue))).collect::<Vec<_>>());
        }
    }

    /// Ends all threads and frees everything the run holds, then returns its error or its tables.
    pub(crate) fn finish(mut self) -> Result<Vec<Option<RecordBatch>>> {
        self.end();
        let shared = &self.shared;
        debug_assert_eq!(Arc::strong_count(shared), 1, "a frame, a request or a thread is left");
        let budget = shared.budget.clone();
        if let Some(recorder) = &shared.recorder {
            recorder.unreturned_bytes.set(budget.outstanding().0);
        }
        let result = match lock(&shared.error).take() {
            Some(error) => Err(error),
            None => Ok(std::mem::take(&mut *lock(&shared.tables))),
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
            let error = Error::cancelled("the caller has panicked");
            self.shared.fail(error.clone());
            self.end();
            self.shared.registry.finish(Some(&error));
        }
    }
}
