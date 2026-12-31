// Owner: package 1 (runtime and memory).
//! Runs a graph of operators on threads that share memory.
//!
//! The calling thread waits and looks for a request to stop. One thread, the reader, admits splits in rank order as
//! the memory limit allows and starts their requests. Compute threads take turns with whichever instance has a frame
//! waiting; no thread belongs to an operator.
//!
//! What must not be broken here:
//!
//! - **A split is finished when its last ticket is gone** (`track`). So a frame is handled before its ticket is
//!   dropped, and what it sends holds a clone.
//! - **A run is marked as failed before the ticket of the failing frame is dropped.** From then on no frame is
//!   handled, no split counts as finished and nothing advances, so no group closes with part of its input.
//! - **An advance is told to one stage after the other,** and to the next only when its ticket is gone in the one
//!   before, because until then that stage may still send what belongs to the groups that close.
//! - **Only the reader waits for memory** (`budget`). A compute thread that waited could hold what others need to
//!   finish. The reader itself waits only while something is under way that can give bytes back.
//! - **A split that was admitted reaches the scan or fails the run,** whatever becomes of its request: until the scan
//!   has it there is no ticket, so nothing else would notice that it is missing.
//! - **When [`run`] returns, its threads have ended** and every payload, request and byte is given back, also after an
//!   error. Debug builds check this at the end of every run. The io threads are not the run's: they belong to the
//!   process (`nautilus_store`), and closing the cache waits until they hold nothing of the run.
//! - **What a run records changes nothing in it.** The threads write to recorders that they find once
//!   (`nautilus_core::telemetry`), and no thread ever reads one to decide something.
//!
//! # Several processes
//!
//! A run on several processes is one such graph in each of them, with its own splits, ranks, marks and memory limit.
//! The processes know of each other only what [`Remote`] holds: a way out ([`Peers`]), on which an operator sends a
//! payload to an instance of another process, and a way in ([`Inbound`]). This crate sends nothing itself and knows no
//! connection. What it adds to the rules above:
//!
//! - **A payload of another process has a ticket of its own,** which belongs to no split and no advance of this
//!   process. When it is gone, the sender is told that the payload has been taken in.
//! - **Only the last mark waits for other processes** (`track`). Before it a process closes its groups by its own
//!   mark alone, so one that is slow, or that waits for memory, holds up nobody else's groups.
//! - **Sending to another process never waits, and neither does taking in what one has sent.** The bytes that the
//!   reader paid for a payload stay paid until the other process has taken it in ([`Held`]), so the reader of the
//!   sender waits, and no thread that another process needs.
//! - **Only the process with the sinks ends by itself.** The others end when it tells them that the outputs are
//!   complete ([`Inbound::end`]), or with the first error of any process.
//!
//! Not built yet: checkpoints. They need `Operator::save`, a rank from on which arrived splits are held back, and
//! nothing else here.

pub mod allocator;
mod budget;
pub mod memory;
mod registry;
mod threads;
mod track;

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::time::Duration;

use arrow::array::RecordBatch;
use nautilus_cache::Cache;
use nautilus_core::physical::StateCost;
use nautilus_core::{Error, Lease, Payload, Rank, Result, Split, Stage, To};

pub use registry::{EVENT_LOG_CAPACITY, RecorderRegistry, Snapshot, Status};
pub use threads::Inbound;

/// What to run.
pub struct Graph {
    /// In rank order.
    pub splits: Vec<Split>,
    /// The stages in the order in which payloads pass them. The first receives the splits and must not be keyed.
    pub stages: Vec<Stage>,
    /// The ranks at which a group closes, in any output. The end of the input need not be among them.
    pub closes: BTreeSet<Rank>,
    /// State to pay for.
    pub state: Vec<StateCost>,
    /// Bytes to set aside before the first read, those that the process already holds included.
    pub fixed_bytes: u64,
    /// The outputs, in the order in which their tables are returned.
    pub outputs: Vec<GraphOutput>,
    /// Where the bytes come from. It is closed at the end of the run, which ends the reads that are still open.
    pub cache: Cache,
    /// The other processes of the run, or `None` if this is the only one.
    pub remote: Option<Remote>,
}

/// What makes a graph one process's part of a run on several. The crate's documentation says what changes with it.
pub struct Remote {
    /// How many other processes the run has.
    pub others: usize,
    /// The first stage whose instances receive payloads of other processes; not the first stage of the graph. Its
    /// instances must not wait for a mark to send on what they receive: they are told only the marks of this process
    /// and, when every process has sent its parts, the last.
    pub gathers: usize,
    /// Whether this process has the sinks, as the last stage. Exactly one process of a run does.
    pub commits: bool,
    /// The way out.
    pub peers: Arc<dyn Peers>,
    /// Called once with the way in, before the first split is read and before anything is sent. Not called for a
    /// graph that [`run`] refuses: the other processes are then told by `peers` alone.
    pub attach: Box<dyn FnOnce(Inbound) + Send>,
}

/// The way out of a run to its other processes. Whoever holds the connections implements it.
///
/// No call but [`close`](Peers::close) may wait, because compute threads make them, and none may call [`Inbound`]
/// before it returns. What one process is sent and told must reach its `Inbound` in the order of the calls here.
pub trait Peers: Send + Sync {
    /// Puts a payload in line for an instance of process `process`, which gets it by [`Inbound::deliver`]. `held` is
    /// dropped when that process says that it has taken the payload in, and not before.
    fn send(&self, process: usize, to: To, output: usize, payload: Payload, held: Held) -> Result<()>;
    /// Tells every other process that this one has sent all its parts ([`Inbound::closed`]).
    fn closed(&self);
    /// Tells every other process that this one has sent everything ([`Inbound::done`]).
    fn done(&self);
    /// Tells every other process that the run has failed here ([`Inbound::fail`], which is then not to tell anybody).
    fn failed(&self, error: &Error);
    /// The run is over in this process. Drops every [`Held`] that is left. When this returns, no call to the
    /// `Inbound` of the run is under way and none follows, so it waits for one that is. The thread that called
    /// [`run`] makes this call.
    fn close(&self);
}

/// What the reader paid for a payload that is in line for another process. Dropping it gives the bytes back.
pub struct Held {
    lease: Option<Lease>,
    away: Arc<AtomicU64>,
}

impl Held {
    fn new(lease: Lease, away: Arc<AtomicU64>) -> Held {
        Held { lease: Some(lease), away }
    }

    /// The bytes it stands for.
    pub fn bytes(&self) -> u64 {
        self.lease.as_ref().map_or(0, Lease::bytes)
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        // First the bytes: a reader that finds nothing in line any more must find them back, see `Shared::read`.
        drop(self.lease.take());
        self.away.fetch_sub(1, SeqCst);
    }
}

/// What a run may use.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Compute threads. The reader, the io threads and the calling thread come on top; they hardly compute.
    pub threads: usize,
    /// Bytes for the whole process.
    pub memory: u64,
}

/// What telemetry says about an output.
#[derive(Clone, Debug, Default)]
pub struct GraphOutput {
    /// Its place, or `collect`.
    pub name: String,
    /// How many groups will close, each counted in every place where its state is held.
    pub groups: u64,
}

/// How often the calling thread looks whether it should stop.
const LOOK: Duration = Duration::from_millis(100);

/// Runs a graph to its end, and returns per output what its sink published. `registry` says what the run did, also when
/// this returns an error. Its status is the last thing to change.
///
/// `cancel` is called on this thread a few times a second, until it returns true. The run then ends with an error of
/// kind `Cancelled`. Only if the last stage has been told the last mark already does it go on to its end, because its
/// instances make the outputs visible one by one, and stopping between two would leave a part of them.
///
/// Refuses a graph whose state cannot fit into the limit. After an error or a panic of an operator no instance is
/// called again, so the last stage is not told the last mark. If it is the last stage that fails then, what its
/// other instances have made visible stays.
pub fn run(
    graph: Graph,
    limits: Limits,
    registry: &Arc<RecorderRegistry>,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<Vec<Option<RecordBatch>>> {
    let result = run_graph(graph, limits, registry, cancel);
    registry.finish(result.as_ref().err());
    result
}

fn run_graph(
    graph: Graph,
    limits: Limits,
    registry: &Arc<RecorderRegistry>,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<Vec<Option<RecordBatch>>> {
    if let Err(error) = accept(&graph, limits) {
        // No thread will tell them, and they would wait for this process for ever.
        if let Some(remote) = &graph.remote {
            remote.peers.failed(&error);
            remote.peers.close();
        }
        return Err(error);
    }
    allocator::reset_peak();
    // `accept` has made sure that the limit is the larger one. Dropped after the threads and all that they hold.
    let _keeping = allocator::keep_within(limits.memory - graph.fixed_bytes);
    let threads = threads::Threads::start(graph, limits, registry);
    let mut is_cancelled = false;
    while !threads.wait(LOOK) {
        if !is_cancelled && cancel() {
            is_cancelled = true;
            threads.cancel();
        }
    }
    threads.finish()
}

/// Refuses a graph that cannot run, before any thread is started.
fn accept(graph: &Graph, limits: Limits) -> Result<()> {
    if limits.threads == 0 || graph.stages.first().is_none_or(|stage| stage.keyed) {
        return Err(Error::internal("a graph needs a thread and a first stage without a key"));
    }
    // A process of several may be the home of no group, and its stage that merges is then empty.
    let may_be_empty = |stage: &Stage| stage.keyed && graph.remote.is_some();
    if let Some(stage) = graph.stages.iter().find(|stage| stage.instances.is_empty() && !may_be_empty(stage)) {
        return Err(Error::internal(format!("stage {} has no instance", stage.name)));
    }
    if graph.remote.as_ref().is_some_and(|remote| remote.gathers == 0 || remote.gathers >= graph.stages.len()) {
        return Err(Error::internal("the stage that receives from other processes is not a later stage of the graph"));
    }
    budget::check(graph, limits.memory)
}
