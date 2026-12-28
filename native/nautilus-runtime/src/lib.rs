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
//! - **Only the reader waits for memory.** A compute thread that waited could hold what others need to finish.
//! - **When [`run`] returns, its threads have ended,** also after an error.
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

pub use budget::Budget;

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
    /// In the order of [`Graph::stages`].
    pub stages: Vec<StageReport>,
    /// Splits read.
    pub splits: usize,
    /// How often a stage was told to advance.
    pub advances: u64,
    /// How long the reader waited for memory.
    pub waited_for_memory_seconds: f64,
    /// Requests to a server since the store was made, those for headers included.
    pub requests: u64,
    /// Bytes read since the store was made.
    pub bytes_read: u64,
    /// The most that was paid for at one time, the fixed bytes included.
    pub peak_paid_bytes: u64,
    /// The most that was allocated at one time in blocks of 64 KiB and more, if [`allocator::Allocator`] is in use.
    pub peak_live_bytes: u64,
    /// The largest resident size of the process so far.
    pub peak_resident_bytes: u64,
    /// Bytes that were paid for and never given back. Anything but 0 is a fault of an operator.
    pub unreturned_bytes: u64,
}

/// One stage of a [`Report`].
#[derive(Debug)]
pub struct StageReport {
    /// [`Stage::name`].
    pub name: &'static str,
    /// Number of instances.
    pub instances: usize,
    /// Time that threads spent in the operators of this stage, together.
    pub busy_seconds: f64,
}

/// How often the calling thread looks whether it should stop.
const LOOK: Duration = Duration::from_millis(100);

/// Runs a graph to its end. `cancel` is called on this thread a few times a second; when it returns true the run
/// ends with an error of kind `Cancelled`.
///
/// Refuses a graph whose state cannot fit into the limit. After an error or a panic of an operator nothing is
/// committed that was not already.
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
    let (splits, fixed) = (graph.splits.len(), graph.fixed_bytes);
    let threads = threads::Threads::start(graph, limits)?;
    while !threads.wait(LOOK) {
        if cancel() {
            threads.fail(Error::cancelled("the run was cancelled"));
        }
    }
    let mut report = threads.finish()?;
    report.splits = splits;
    report.unreturned_bytes -= fixed;
    report.peak_live_bytes = allocator::peak();
    report.peak_resident_bytes = memory::peak_resident_bytes();
    report.seconds = start.elapsed().as_secs_f64();
    Ok(report)
}
