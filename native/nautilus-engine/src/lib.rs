// Owner: package 3 (planner and explain).
//! From a plan to its results: [`run`] plans, opens the sinks, builds the stages and hands them to the runtime.
//!
//! The planner ([`planner`]) takes all decisions, and everything that can be wrong with a computation is an error
//! there, before the first split is read. What comes after it only carries out the [`PhysicalPlan`].
//!
//! [`hand_built`] has the plans of two target jobs that the planner cannot make yet. They go the same way from there
//! on.

pub mod hand_built;
mod names;
mod old_order;
pub mod order;
pub mod planner;
mod until;

use nautilus_core::physical::{HeldBy, PhysicalPlan};
use nautilus_core::plan::{Constant, Plan};
use nautilus_core::{Error, Result};
use nautilus_runtime::{Graph, Limits, memory};
use nautilus_store::{BYTES_PER_REQUEST, Store};

pub use nautilus_runtime::{Report, StageReport};

/// Requests that are open at one time. A distant store answers each after its delay, however many there are.
const REQUESTS: usize = 96;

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
        Ok(Limits { threads, memory: self.memory.unwrap_or_else(|| memory::machine_bytes() / 2) })
    }
}

/// Runs a plan document. `cancel` is as in [`nautilus_runtime::run`].
pub fn run(
    document: &str,
    constants: &[Constant],
    options: Options,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<Report> {
    let (store, limits) = (Store::new(REQUESTS), options.limits()?);
    let plan = planner::plan(&Plan::from_json(document)?, constants, &store, limits.threads)?;
    execute(plan, store, limits, cancel)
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
    let plan = hand_built::plan(job, arguments, constants, &store, limits.threads)?;
    execute(plan, store, limits, cancel)
}

/// What the planner decided, as text. Reads headers and footers but no data, and creates no output.
pub fn explain(document: &str, constants: &[Constant], options: Options) -> Result<String> {
    let (store, limits) = (Store::new(REQUESTS), options.limits()?);
    let plan = planner::plan(&Plan::from_json(document)?, constants, &store, limits.threads)?;
    let mut text = format!("read {:?}\n  columns {}\n", plan.source, plan.wanted.columns.join(", "));
    text += &format!("  {} splits, {} threads\n", plan.splits.len(), plan.instances);
    for output in &plan.outputs {
        let spec = &output.reduction;
        let held = match &output.held {
            HeldBy::Scan { .. } => "by every thread, merged at the end of each group".to_string(),
            HeldBy::Owners { closes } => format!("by {} owners, one per block", closes.len()),
        };
        text += &format!(
            "{} -> {:?}\n  {} groups of splits, keys {:?}\n",
            output.name, output.sink, spec.groups, spec.keys
        );
        text += &format!("  aggregates {:?}\n  state held {held}\n", spec.aggregates);
    }
    let state: u64 = plan.state.iter().map(|cost| cost.bytes).sum();
    text += &format!("memory: {} bytes of buffers, {state} bytes of state in all groups together\n", plan.fixed_bytes);
    Ok(text)
}

fn execute(mut plan: PhysicalPlan, store: Store, limits: Limits, cancel: &mut dyn FnMut() -> bool) -> Result<Report> {
    for output in &mut plan.outputs {
        output.sink.open()?;
    }
    let is_remote = plan.splits.iter().flat_map(|split| &split.reads).any(|read| !Store::is_local(&read.object));
    let connections = if is_remote { REQUESTS as u64 * BYTES_PER_REQUEST } else { 0 };
    let (outputs, closes) = (plan.outputs.len(), nautilus_operators::closing_ranks(&plan.outputs));
    let stages =
        nautilus_operators::stages(&plan.source, &plan.wanted, plan.outputs, plan.instances, plan.splits.len())?;
    let graph = Graph {
        splits: plan.splits,
        stages,
        closes,
        state: plan.state,
        // Measured last, so that the headers that were read and the plan itself are in it.
        fixed_bytes: memory::resident_bytes() + plan.fixed_bytes + connections,
        outputs,
        store,
    };
    nautilus_runtime::run(graph, limits, cancel)
}
