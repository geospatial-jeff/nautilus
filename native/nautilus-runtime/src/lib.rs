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
//!   error. Debug builds check this at the end of every run.
//!
//! Not built yet: checkpoints. They need `Operator::save`, a rank from on which arrived splits are held back, and
//! nothing else here.

pub mod allocator;
mod budget;
pub mod memory;
mod threads;
mod track;

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use arrow::array::RecordBatch;
use nautilus_core::physical::StateCost;
use nautilus_core::{Error, Rank, Result, Split, Stage};
use nautilus_store::Store;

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
    /// Number of outputs, which is the length of [`Report::tables`].
    pub outputs: usize,
    /// Where the bytes come from. It is closed at the end of the run.
    pub store: Store,
}

/// What a run may use.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Compute threads. The reader, the io threads and the calling thread come on top; they hardly compute.
    pub threads: usize,
    /// Bytes for the whole process.
    pub memory: u64,
}

/// What a run did.
#[derive(Debug, Default)]
pub struct Report {
    /// Per output what its sink published.
    pub tables: Vec<Option<RecordBatch>>,
    /// From the call of [`run`] to its end.
    pub seconds: f64,
    /// [`Limits::threads`].
    pub threads: usize,
    /// In the order of [`Graph::stages`]. What is left of `threads` times `seconds` is time in which a thread read
    /// local files or had nothing to do.
    pub stages: Vec<StageReport>,
    /// Time that compute threads spent reading local files, together.
    pub reading_seconds: f64,
    /// Splits read.
    pub splits: usize,
    /// How often a stage was told to advance.
    pub advances: u64,
    /// How long the reader waited because the next split did not fit into the limit. Much of it is normal: a store
    /// delivers faster than the splits can be computed, and the limit is what holds it back.
    pub waited_for_memory_seconds: f64,
    /// Requests to a server since the store was made, those for headers and those that were sent again included.
    pub requests: u64,
    /// How many of them were sent again because the attempt before had failed.
    pub repeated_requests: u64,
    /// Bytes read since the store was made.
    pub bytes_read: u64,
    /// The most that was paid for at one time, the fixed bytes included.
    pub peak_paid_bytes: u64,
    /// The most that the process had allocated at one time of the run in blocks of 64 KiB and more; 0 unless
    /// [`allocator::Allocator`] is its allocator.
    pub peak_live_bytes: u64,
    /// The largest resident size that the process ever had, which can be from before the run. See
    /// [`memory::peak_resident_bytes`] for how far it can be trusted.
    pub peak_resident_bytes: u64,
    /// Bytes that were paid for and never given back. Anything but 0 is a fault of an operator.
    pub unreturned_bytes: u64,
}

/// The operators of one stage, in a [`Report`].
#[derive(Clone, Debug)]
pub struct StageReport {
    /// [`Stage::name`].
    pub name: &'static str,
    /// Number of instances.
    pub instances: usize,
    /// How many payloads and advances they have handled.
    pub calls: u64,
    /// Time that threads spent in them, together.
    pub busy_seconds: f64,
    /// Time spent in the one that took most. An instance works on one thread at a time, so where this comes near the
    /// seconds of the run, more threads cannot make it faster.
    pub busiest_seconds: f64,
}

/// How often the calling thread looks whether it should stop.
const LOOK: Duration = Duration::from_millis(100);

/// Runs a graph to its end.
///
/// `cancel` is called on this thread a few times a second, until it returns true. The run then ends with an error of
/// kind `Cancelled`. Only if the last stage has been told the last mark already does it go on to its end, because its
/// instances make the outputs visible one by one, and stopping between two would leave a part of them.
///
/// Refuses a graph whose state cannot fit into the limit. After an error or a panic of an operator no instance is
/// called again, so the last stage is not told the last mark. If it is the last stage that fails then, what its
/// other instances have made visible stays.
pub fn run(graph: Graph, limits: Limits, cancel: &mut dyn FnMut() -> bool) -> Result<Report> {
    let start = Instant::now();
    if limits.threads == 0 || graph.stages.first().is_none_or(|stage| stage.keyed) {
        return Err(Error::internal("a graph needs a thread and a first stage without a key"));
    }
    if let Some(stage) = graph.stages.iter().find(|stage| stage.instances.is_empty()) {
        return Err(Error::internal(format!("stage {} has no instance", stage.name)));
    }
    budget::check(&graph, limits.memory)?;
    allocator::reset_peak();
    let splits = graph.splits.len();
    let threads = threads::Threads::start(graph, limits);
    let mut is_cancelled = false;
    while !threads.wait(LOOK) {
        if !is_cancelled && cancel() {
            is_cancelled = true;
            threads.cancel();
        }
    }
    let mut report = threads.finish()?;
    report.splits = splits;
    report.threads = limits.threads;
    report.peak_live_bytes = allocator::peak();
    report.peak_resident_bytes = memory::peak_resident_bytes();
    report.seconds = start.elapsed().as_secs_f64();
    Ok(report)
}
