// Owner: package 3 (planner and explain).
//! From a plan to its results: [`run`] plans, opens the sinks, builds the stages and hands them to the runtime.
//!
//! The planner ([`planner`]) takes all decisions, and everything that can be wrong with a computation is an error
//! there, before the first split is read and before an output is created. What comes after it only carries out the
//! [`PhysicalPlan`](nautilus_core::physical::PhysicalPlan). [`explain`] prints the same plan and stops there.
//!
//! [`hand_built`] has the plans of two target jobs, with which the planner's are compared.

mod explain;
pub mod hand_built;
mod memory;
mod names;
mod old_order;
pub mod order;
pub mod planner;
mod until;

use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

use nautilus_core::plan::{Constant, Plan};
use nautilus_core::{Error, Result};
use nautilus_runtime::Graph;
use nautilus_store::Store;

pub use nautilus_runtime::{Limits, Report, StageReport};

use memory::Need;
use planner::Planned;

/// Requests that are open at one time. A distant store answers each after its delay, however many there are.
const REQUESTS: usize = 96;

/// How often the calling thread looks whether it should stop while a source is opened.
const LOOK: Duration = Duration::from_millis(100);

/// What the user can set for a run.
#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    /// Compute threads; one per core if not set.
    pub threads: Option<usize>,
    /// Bytes for the whole process; half of the machine's memory if not set.
    pub memory: Option<u64>,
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
}

/// Runs a plan document. `cancel` is called on this thread a few times a second, while headers are read and during the
/// run. Once it has returned true it is not called again, and `run` returns an error of kind `Cancelled` with no output
/// created.
pub fn run(
    document: &str,
    constants: &[Constant],
    options: Options,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<Report> {
    let (store, limits) = (Store::new(REQUESTS), options.limits()?);
    let planned = plan(document, constants, &store, limits, cancel)?;
    execute(planned, store, limits, cancel)
}

/// Runs a job of [`hand_built`]. `arguments` is a JSON object, which the job describes.
pub fn run_hand_built(
    job: &str,
    arguments: &str,
    constants: &[Constant],
    options: Options,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<Report> {
    let (store, limits) = (Store::new(REQUESTS), options.limits()?);
    let physical = hand_built::plan(job, arguments, constants, &store, limits.threads)?;
    execute(Planned { physical, leader: order::Leader::Source }, store, limits, cancel)
}

/// What [`run`] would do with the same arguments, as text. Reads headers and footers but no data, and creates no
/// output. A limit that is too small is no error here, because the text says what the run needs.
pub fn explain(
    document: &str,
    constants: &[Constant],
    options: Options,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<String> {
    let (store, limits) = (Store::new(REQUESTS), options.limits()?);
    let planned = plan(document, constants, &store, limits, cancel)?;
    explain::explain(&planned.physical, planned.leader, limits, store.traffic().requests)
}

/// Plans on a second thread, so that this one can call the first back from a server that does not answer.
fn plan(
    document: &str,
    constants: &[Constant],
    store: &Store,
    limits: Limits,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<Planned> {
    let plan = Plan::from_json(document)?;
    let (send, receive) = channel();
    std::thread::scope(|scope| {
        let planning = scope.spawn(move || {
            // Nobody listens any more if the run was cancelled.
            let _ = send.send(planner::plan(&plan, constants, store, limits.threads));
        });
        let outcome = loop {
            match receive.recv_timeout(LOOK) {
                Ok(planned) => break planned,
                Err(RecvTimeoutError::Timeout) if cancel() => {
                    store.stop();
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

fn execute(planned: Planned, store: Store, limits: Limits, cancel: &mut dyn FnMut() -> bool) -> Result<Report> {
    let mut plan = planned.physical;
    // Measured now, so that the headers that were read and the plan itself are in it.
    let need = Need::of(&plan)?;
    need.check(limits.memory)?;
    for output in &mut plan.outputs {
        output.sink.open()?;
    }
    let (outputs, closes) = (plan.outputs.len(), nautilus_operators::closing_ranks(&plan.outputs));
    let stages =
        nautilus_operators::stages(&plan.source, &plan.wanted, plan.outputs, plan.instances, plan.splits.len())?;
    let graph =
        Graph { splits: plan.splits, stages, closes, state: plan.state, fixed_bytes: need.fixed(), outputs, store };
    nautilus_runtime::run(graph, limits, cancel)
}
