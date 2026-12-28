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
//! - **What a run records changes nothing in it.** The threads write to recorders that they find once
//!   (`nautilus_core::telemetry`), and no thread ever reads one to decide something.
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
use std::time::Duration;

use arrow::array::RecordBatch;
use nautilus_core::physical::StateCost;
use nautilus_core::{Error, Rank, Result, Split, Stage};
use nautilus_store::Store;

pub use registry::{EVENT_LOG_CAPACITY, RecorderRegistry, Snapshot, Status};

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
    if limits.threads == 0 || graph.stages.first().is_none_or(|stage| stage.keyed) {
        return Err(Error::internal("a graph needs a thread and a first stage without a key"));
    }
    if let Some(stage) = graph.stages.iter().find(|stage| stage.instances.is_empty()) {
        return Err(Error::internal(format!("stage {} has no instance", stage.name)));
    }
    budget::check(&graph, limits.memory)?;
    allocator::reset_peak();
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
