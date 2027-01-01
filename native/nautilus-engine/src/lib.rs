// Owner: package 3 (planner and explain).
//! From a plan to its results: [`run`] plans, opens the sinks, builds the stages and hands them to the runtime.
//!
//! The planner ([`planner`]) takes all decisions, and everything that can be wrong with a computation is an error
//! there, before the first split is read and before an output is created. What comes after it only carries out the
//! [`PhysicalPlan`]. [`explain_with_cancel`] prints the same plan and stops there.
//!
//! [`run_on`] is the same run on several processes: the one that calls it, which has the sinks, and worker daemons,
//! each of them a process inside [`serve`]. The calling process divides the run ([`deal`]), and every process plans
//! its own part and runs a graph of its own over it. What they read comes from the cache that they share
//! (`nautilus_cache`), whose connections are in `peers`. What the processes tell each other before the first
//! split is read, and in which order they end, is the work of the modules `caller` and `daemon`, in the words of
//! `protocol`. The connections themselves are `nautilus_net`'s.

mod caller;
mod connections;
mod daemon;
pub mod deal;
pub mod explain;
pub mod figures;
mod memory;
mod names;
pub mod order;
mod peers;
pub mod planner;
mod protocol;

use std::sync::Arc;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

use arrow::array::RecordBatch;
use nautilus_cache::Cache;
use nautilus_core::physical::{PhysicalOutput, PhysicalPlan, Share};
use nautilus_core::plan::{Constant, Plan};
use nautilus_core::telemetry::Tier;
use nautilus_core::{Error, Result, Spill};
use nautilus_runtime::{Graph, GraphOutput};
use nautilus_store::Store;

pub use caller::{Cluster, explain_on, run_on};
pub use daemon::{Daemon, healthcheck, serve};
pub use figures::{Figures, Others};
pub use nautilus_core::telemetry;
pub use nautilus_net::{Security, TlsFiles, is_loopback, must_have_secret};
pub use nautilus_runtime::{EVENT_LOG_CAPACITY, Limits, RecorderRegistry, Snapshot, Status};

use planner::Planned;

/// Requests that are open at one time. A distant store answers each after its delay, however many there are.
const REQUESTS: usize = 96;

/// How often a thread that waits looks whether it should stop.
const LOOK: Duration = Duration::from_millis(100);

/// What the user can set for a run.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Compute threads; one per core if not set.
    pub threads: Option<usize>,
    /// Bytes for the whole process; half of the machine's memory if not set.
    pub memory: Option<u64>,
    /// Bytes of `memory` for the cache that the processes of a run share; an eighth of it if not set. A run on one
    /// process has no cache.
    pub cache: Option<u64>,
    /// The folder for state that does not fit into `memory`; that of the system for temporary files if not set.
    pub spill: Option<String>,
}

impl Options {
    fn limits(&self) -> Result<Limits> {
        let cores = || std::thread::available_parallelism().map_or(1, usize::from);
        let threads = self.threads.unwrap_or_else(cores);
        if threads == 0 {
            return Err(Error::invalid("a run needs at least one thread"));
        }
        let machine = || nautilus_runtime::memory::machine_bytes() / 2;
        Ok(Limits { threads, memory: self.memory.unwrap_or_else(machine) })
    }

    /// Where a run that is recorded in `registry` writes state that does not fit into memory. An error if there is no such
    /// folder.
    fn spill(&self, registry: &RecorderRegistry) -> Result<Arc<dyn Spill>> {
        nautilus_store::spill(self.spill.as_deref(), registry.store())
    }

    /// See [`Options::cache`].
    fn cache_bytes(&self, limits: Limits) -> u64 {
        self.cache.unwrap_or(limits.memory / 8)
    }
}

/// Runs a plan document in this process and returns the table of each output that is collected. `cancel` is called
/// on this thread a few times a second, while headers are read and during the run. Once it has returned true it is
/// not called again, and `run` returns an error of kind `Cancelled` with no output created.
///
/// `registry` says what the run does and did, from the first header on, also when this returns an error. It must not
/// have served another run.
pub fn run(
    document: &str,
    constants: &[Constant],
    options: Options,
    registry: &Arc<RecorderRegistry>,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<Vec<Option<RecordBatch>>> {
    let (limits, spill) = (options.limits()?, options.spill(registry)?);
    registry.begin(limits)?;
    let cache = Cache::alone(Store::with_recorder(REQUESTS, registry.store()));
    let planned = plan(document, constants, &cache, limits.threads, cancel);
    let result = planned.and_then(|planned| execute(planned, cache, limits, &spill, registry, cancel));
    // The runtime has said so already if it was reached.
    registry.finish(result.as_ref().err());
    result
}

/// What [`run`] would do with the same arguments, as text. Reads headers and footers but no data, and creates no
/// output. A limit that is too small is no error here, because the text says what the run needs.
///
/// `cancel` works as in [`run`].
pub fn explain_with_cancel(
    document: &str,
    constants: &[Constant],
    options: Options,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<String> {
    let limits = options.limits()?;
    let recorder = RecorderRegistry::new(Tier::Counters, 0).store();
    let cache = Cache::alone(Store::with_recorder(REQUESTS, recorder.clone()));
    let mut planned = plan(document, constants, &cache, limits.threads, cancel)?;
    memory::fit(&mut planned.physical, None, limits.memory)?;
    explain::explain(&planned.physical, planned.leader, limits, headers(recorder.as_deref()))
}

/// Requests that this process has sent for headers, if the run has not begun.
fn headers(recorder: Option<&telemetry::StoreRecorder>) -> u64 {
    recorder.map_or(0, |recorder| recorder.requests.value())
}

fn plan(
    document: &str,
    constants: &[Constant],
    cache: &Cache,
    instances: usize,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<Planned> {
    let plan = Plan::from_json(document)?;
    attended(cache, cancel, || planner::plan(&plan, constants, cache, instances))
}

/// Does `work`, which reads headers through `cache`, on a second thread, so that this one can call it back from a
/// server that does not answer. `cancel` is called on this thread every [`LOOK`], until it returns true or the work is
/// done.
fn attended<T: Send>(
    cache: &Cache,
    cancel: &mut dyn FnMut() -> bool,
    work: impl FnOnce() -> Result<T> + Send,
) -> Result<T> {
    let (send, receive) = channel();
    std::thread::scope(|scope| {
        let planning = scope.spawn(move || {
            // Nobody listens any more if the run was cancelled.
            let _ = send.send(work());
        });
        let outcome = loop {
            match receive.recv_timeout(LOOK) {
                Ok(done) => break done,
                Err(RecvTimeoutError::Timeout) if cancel() => {
                    cache.stop();
                    break Err(Error::cancelled("the run was cancelled"));
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break Err(Error::internal("the planner ended without a plan")),
            }
        };
        planning.join().map_err(|_| Error::internal("the planner panicked"))?;
        outcome
    })
}

fn execute(
    planned: Planned,
    cache: Cache,
    limits: Limits,
    spill: &Arc<dyn Spill>,
    registry: &Arc<RecorderRegistry>,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<Vec<Option<RecordBatch>>> {
    let mut plan = planned.physical;
    // Measured now, so that the headers that were read and the plan itself are in it.
    let need = memory::fit(&mut plan, None, limits.memory)?;
    need.check(limits.memory)?;
    registry.opens(|| explain::explain(&plan, planned.leader, limits, headers(registry.store().as_deref())))?;
    for output in &mut plan.outputs {
        output.sink.open()?;
    }
    nautilus_runtime::run(graph(plan, need.fixed(), cache, spill)?, limits, registry, cancel)
}

/// The graph that runs a plan, with `fixed_bytes` set aside before the first read. The sinks must be open, unless the
/// plan is the part of a process that has none.
///
/// The graph is that of one process by itself. For a part of a run on several, the caller of this adds
/// [`Graph::remote`], which this leaves empty: the stages can fail to build, and a process that fails before it has
/// connections to the others has nobody to tell.
fn graph(plan: PhysicalPlan, fixed_bytes: u64, cache: Cache, spill: &Arc<dyn Spill>) -> Result<Graph> {
    let output = |(number, output): (usize, &PhysicalOutput)| GraphOutput {
        name: output.name.clone(),
        groups: nautilus_operators::groups(output) + merged(plan.share.as_ref(), number),
    };
    let outputs = plan.outputs.iter().enumerate().map(output).collect();
    let closes = nautilus_operators::closing_ranks(&plan.outputs);
    let stages = nautilus_operators::stages(
        &plan.source,
        &plan.wanted,
        plan.outputs,
        plan.instances,
        plan.splits.len(),
        plan.share.as_ref(),
        spill,
    )?;
    Ok(Graph { splits: plan.splits, stages, closes, state: plan.state, fixed_bytes, outputs, cache, remote: None })
}

/// How many groups of an output the mergers of this process finish. Telemetry counts each of them as a group that
/// closes here, beside those that close in the state stage.
fn merged(share: Option<&Share>, output: usize) -> u64 {
    let mergers = share.into_iter().flat_map(|share| &share.mergers).filter(|merger| merger.output == output);
    mergers.map(|merger| merger.parts.iter().filter(|parts| **parts > 0).count() as u64).sum()
}
