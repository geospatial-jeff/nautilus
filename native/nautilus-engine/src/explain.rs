//! What the planner decided, as text.
//!
//! It shows decisions and the numbers that led to them, because a slow run is more often a wrong decision than a slow
//! kernel. The numbers come from the plan that would run. Two kinds are less than exact: what the process holds is
//! measured now and may be more by the time of the run, and what each process of several reads is the estimate by which
//! the parts were dealt, because no process opens the items of another.
//!
//! The documentation quotes the text of a run on one process, and tests compare it. So what a run on several adds
//! must not change it: a line that is only true of one process of several is written only for a plan with a share.

use std::fmt::Write;

use nautilus_cache::Kept;
use nautilus_core::physical::{Aggregate, HeldBy, KeyLayout, PhysicalOutput, PhysicalPlan, Route, Share};
use nautilus_core::plan::{BinaryOp, Expr, Literal};
use nautilus_core::{Error, Rank, Result};
use nautilus_store::Store;

use crate::Limits;
use crate::deal::Deal;
use crate::memory::{self, Need, mb};
use crate::order::{self, Leader};

/// The text for a plan. `headers` is the number of requests that planning has sent.
///
/// A plan that is one process's part of a run on several is described as that part alone; [`explain_several`] adds
/// the run as a whole.
pub fn explain(plan: &PhysicalPlan, leader: Leader, limits: Limits, headers: u64) -> Result<String> {
    let mut text = String::new();
    // Writing to a string cannot fail.
    let _ = write(&mut text, plan, leader, limits, headers, &Need::of(plan, None)?, None);
    Ok(text)
}

/// The processes of a run on several, for [`explain_several`]. Every list has one entry per process, in their order,
/// the calling process first.
#[derive(Clone, Copy, Debug)]
pub struct Processes<'a> {
    /// What each is called in messages.
    pub names: &'a [String],
    /// The compute threads of each.
    pub threads: &'a [usize],
    /// The memory limit of each, in bytes.
    pub memory: &'a [u64],
    /// The parts of the run and who has which.
    pub deal: &'a Deal,
}

/// The text for the plan of one process of a run on several.
///
/// How the run is divided is said of all processes, with one line for each. The rest is that of the process whose plan
/// this is, and so are `limits` and `kept`.
///
/// An error of kind `Internal` if the plan has no share, or if `processes` does not fit it.
pub fn explain_several(
    plan: &PhysicalPlan,
    leader: Leader,
    limits: Limits,
    headers: u64,
    processes: &Processes<'_>,
    kept: &Kept,
) -> Result<String> {
    let Some(share) = &plan.share else {
        return Err(Error::internal("the plan of a run on one process, explained as one of several"));
    };
    let Processes { names, threads, memory, deal } = *processes;
    let counts = [names.len(), threads.len(), memory.len(), deal.ranges.len()];
    if counts != [share.processes; 4] || share.process >= share.processes {
        let of = format!("process {} of {}", share.process, share.processes);
        return Err(Error::internal(format!("{counts:?} names, thread counts, limits and ranges for {of}")));
    }
    let run = Several { processes, process: share.process };
    let mut text = String::new();
    // Writing to a string cannot fail.
    let _ = write(&mut text, plan, leader, limits, headers, &Need::of(plan, Some(kept))?, Some(&run));
    Ok(text)
}

/// What only [`explain_several`] is told: the run as a whole. [`explain_several`] has checked that the lists fit.
struct Several<'a> {
    processes: &'a Processes<'a>,
    /// The process whose plan is explained.
    process: usize,
}

impl Several<'_> {
    fn name(&self) -> &str {
        &self.processes.names[self.process]
    }

    /// One line per process: what it may use, and which parts it has. They are numbered from 1, as everywhere in the
    /// text.
    fn lines(&self, to: &mut String) -> std::fmt::Result {
        let Processes { names, threads, memory, deal } = *self.processes;
        let count = names.len();
        writeln!(
            to,
            "run on {count} processes, each with a range of the {} in proportion to its threads",
            many(deal.parts.len(), "part")
        )?;
        let width = names.iter().map(|name| name.chars().count()).max().unwrap_or(0);
        for (((name, threads), memory), range) in names.iter().zip(threads).zip(memory).zip(&deal.ranges) {
            let own = &deal.parts[range.start as usize..range.end as usize];
            let bytes = mb(own.iter().map(|part| part.cost).fold(0, u64::saturating_add));
            let parts = match own.len() {
                0 => "no part".to_string(),
                1 => format!("part {}, about {bytes}", range.end),
                _ => format!("parts {} to {}, together about {bytes}", range.start + 1, range.end),
            };
            writeln!(to, "  {name:<width$}  {}, limit {}: {parts}", many(*threads, "thread"), mb(*memory))?;
        }
        Ok(())
    }
}

fn write(
    to: &mut String,
    plan: &PhysicalPlan,
    leader: Leader,
    limits: Limits,
    headers: u64,
    need: &Need,
    run: Option<&Several<'_>>,
) -> std::fmt::Result {
    let splits = plan.splits.len();
    let all = &plan.splits;
    writeln!(to, "read {:?}", plan.source)?;
    if let Some(run) = run {
        run.lines(to)?;
        writeln!(to, "of these {} reads", run.name())?;
    }
    let columns = if plan.wanted.columns.is_empty() { "none".into() } else { plan.wanted.columns.join(", ") };
    writeln!(to, "  columns   {columns}")?;
    let blocks = all.iter().map(|split| split.blocks.len()).max().unwrap_or(0);
    writeln!(to, "  parts     {}, each of 1 item and at most {}", many(all.len(), "split"), many(blocks, "block"))?;
    let bytes = all.iter().flat_map(|split| &split.reads).map(|read| read.size).fold(0, u64::saturating_add);
    let is_local = all.iter().flat_map(|split| &split.reads).all(|read| Store::is_local(&read.object));
    if is_local {
        writeln!(to, "  requests  none; at most {} from local files", mb(bytes))?;
    } else {
        let requests: usize = all.iter().map(|split| nautilus_store::requests(&split.reads)).sum();
        writeln!(to, "  requests  {requests} for at most {}, and {headers} for headers before", mb(bytes))?;
    }
    match leader {
        Leader::Source => writeln!(to, "  order     item after item")?,
        Leader::Output(at) => {
            let output = &plan.outputs[at];
            let keys: Vec<_> = output.reduction.group_keys.iter().map(|(name, _)| name.as_str()).collect();
            let groups = if keys.is_empty() { String::new() } else { format!("{} after {0}, ", keys.join(" and ")) };
            let name = memory::short(&output.name);
            writeln!(to, "  order     {groups}row after row of blocks, so that {name} has little open")?;
        }
    }

    let of = run.map_or(String::new(), |run| format!(" of {}", run.name()));
    writeln!(to, "stages{of} on {}", many(limits.threads, "thread"))?;
    let folds = plan.outputs.iter().any(|output| matches!(output.held, HeldBy::Scan { .. }));
    let owners = |output: &PhysicalOutput| match &output.held {
        HeldBy::Scan { .. } => output.reduction.kept_at().len(),
        HeldBy::Owners { closes } => closes.len(),
    };
    let work = if folds { "decode, filter, compute, fold small state" } else { "decode, filter, compute" };
    let instances = |count| many(count, "instance");
    writeln!(to, "  scan      {}: {work}", instances(plan.instances))?;
    let owned = plan.outputs.iter().map(owners).sum();
    writeln!(to, "  state     {}: fold what the scan sends, or merge what it folded", instances(owned))?;
    if let Some(share) = &plan.share {
        let (here, away) = merged(share);
        let (mergers, here, away) = (instances(share.mergers.len()), many(here, "group"), many(away, "group"));
        writeln!(to, "  merge     {mergers}: merge what several processes have folded of a group")?;
        writeln!(to, "            {here} merged here, {away} sent to another process")?;
    }
    let (compress, has_sinks) = match &plan.share {
        None => ("compress", true),
        Some(share) if share.process == 0 => ("compress, and store what other processes have compressed", true),
        Some(_) => ("compress, and send to the process that called the run", false),
    };
    writeln!(to, "  encode    {}: {compress}", instances(plan.instances))?;
    if has_sinks {
        writeln!(to, "  sink      {}: write, and make an output visible at the end", instances(plan.outputs.len()))?;
    }

    for output in 0..plan.outputs.len() {
        describe(to, plan, output)?;
    }

    let largest = need.largest;
    writeln!(to, "memory{of} at least {} of the limit of {}", mb(need.total()), mb(limits.memory))?;
    writeln!(to, "  process   {} now", mb(need.process))?;
    writeln!(to, "  buffers   {} for decoders and encoders", mb(need.buffers))?;
    writeln!(to, "  requests  {} for {} open at a time", mb(need.connections), need.requests)?;
    if plan.share.is_some() {
        writeln!(to, "  mergers   {} for the groups that this process merges for others", mb(need.mergers))?;
        writeln!(to, "  cache     {} for what it keeps", mb(need.cache))?;
        writeln!(to, "  room      {} for what other processes send it", mb(need.room()))?;
    }
    // The splits of a process of several are counted from its own first.
    let its = if plan.share.is_some() { "its " } else { "" };
    let when =
        if splits == 0 { String::new() } else { format!(", when split {} of {its}{splits} is read", largest.rank + 1) };
    writeln!(to, "  state     {} open at once{when}{}", mb(largest.state), need.shares())?;
    writeln!(to, "  split     {} for that split", mb(largest.split))
}

/// How many groups this process merges for others, and how many it sends to another process to be merged. A group
/// counts once in every place where its state is held.
fn merged(share: &Share) -> (usize, usize) {
    let here = share.mergers.iter().flat_map(|merger| merger.parts.iter()).filter(|parts| **parts > 0).count();
    let goes_away = |route: &&Route| match route {
        Route::Merger { process, .. } => *process as usize != share.process,
        Route::Here => false,
    };
    let away = share.routes.iter().flatten().flat_map(|routes| routes.iter()).filter(goes_away).count();
    (here, away)
}

fn describe(to: &mut String, plan: &PhysicalPlan, number: usize) -> std::fmt::Result {
    let output = &plan.outputs[number];
    let spec = &output.reduction;
    writeln!(to, "output {}", output.name)?;
    if let Some(filter) = &output.columns.filter {
        writeln!(to, "  filter    {}", expression(filter))?;
    }
    for (name, _) in &spec.group_keys {
        writeln!(to, "  key       {name}: constant within an item, so each value has a state of its own")?;
    }
    if !spec.group_keys.is_empty() {
        let groups = many(spec.groups as usize, "group");
        writeln!(to, "            {groups} of these keys, each closed after its last split")?;
    }
    for (name, layout) in &spec.keys {
        let how = match layout {
            KeyLayout::Cell { .. } => "the place in a block".to_string(),
            KeyLayout::Axis { values, .. } => format!("the place along an axis, {} values", values.len()),
            KeyLayout::Raster(labels) => format!("a raster of {} labels", labels.values.len()),
            KeyLayout::Range { low, len, .. } => {
                format!("an array indexed by value, from {low} to {}", low + i64::from(*len) - 1)
            }
            KeyLayout::Hashed { buckets, most, .. } => {
                format!(
                    "a hash table in {buckets} buckets, with room for about {} values in memory",
                    most * *buckets as usize
                )
            }
        };
        writeln!(to, "  key       {name}: {how}")?;
    }
    for Aggregate { name, function, column, result } in &spec.aggregates {
        let of = column.map_or("rows".into(), |at| expression(&output.columns.columns[at]));
        let function = format!("{function:?}").to_lowercase();
        writeln!(to, "  compute   {name}: {function} of {of}, as {}", result.name())?;
    }
    let state = memory::costs_of(plan, number).unwrap_or_default();
    let each = mb(state.iter().map(|cost| cost.bytes).max().unwrap_or(0));
    let open = order::open_state(plan.splits.len(), &state).into_iter().max().unwrap_or(0);
    match &output.held {
        HeldBy::Scan { .. } => {
            let (instances, is_hashed) = (plan.instances, spec.kept_at().len() > 1);
            let copies = match (is_hashed, &plan.share) {
                (false, _) => format!("{} copies, one per instance and a merged one", instances + 1),
                (true, None) => format!("{} copies, one per instance and a merged one in buckets", instances + 1),
                (true, Some(_)) => {
                    format!(
                        "{}, one per instance; the processes merge them, each its buckets",
                        many(instances, "table")
                    )
                }
            };
            writeln!(to, "  state     held by the scan: {each} a group for {copies}")?;
        }
        HeldBy::Owners { closes } => {
            writeln!(
                to,
                "  state     held by {}, one per block: at most {each} a group and block",
                many(closes.len(), "owner")
            )?;
        }
    }
    let closes: Vec<Rank> = state.iter().map(|cost| cost.closes).collect();
    let early = closes.iter().filter(|rank| **rank < plan.splits.len() as Rank).count();
    writeln!(to, "            at most {} open; {early} of {} close before the end", mb(open), closes.len())
}

/// `1 block`, `2 blocks`.
fn many(count: usize, what: &str) -> String {
    format!("{count} {what}{}", if count == 1 { "" } else { "s" })
}

/// An expression as Python writes it.
fn expression(expr: &Expr) -> String {
    match expr {
        Expr::Column(name) => name.clone(),
        Expr::Literal(literal) => number(literal),
        Expr::Cast { value, to } => format!("{}.cast('{}')", operand(value), to.name()),
        Expr::Not(value) => format!("~{}", operand(value)),
        Expr::IsIn { value, values } => {
            let values: Vec<_> = values.iter().map(number).collect();
            format!("{}.is_in([{}])", operand(value), values.join(", "))
        }
        Expr::Binary { op, left, right } => {
            let sign = match op {
                BinaryOp::Add => "+",
                BinaryOp::Subtract => "-",
                BinaryOp::Multiply => "*",
                BinaryOp::Divide => "/",
                BinaryOp::Equal => "==",
                BinaryOp::NotEqual => "!=",
                BinaryOp::Less => "<",
                BinaryOp::LessEqual => "<=",
                BinaryOp::Greater => ">",
                BinaryOp::GreaterEqual => ">=",
                BinaryOp::And => "&",
                BinaryOp::Or => "|",
            };
            format!("{} {sign} {}", operand(left), operand(right))
        }
    }
}

fn operand(expr: &Expr) -> String {
    match expr {
        Expr::Binary { .. } | Expr::Not(_) => format!("({})", expression(expr)),
        _ => expression(expr),
    }
}

fn number(literal: &Literal) -> String {
    match literal {
        Literal::Bool(true) => "True".into(),
        Literal::Bool(false) => "False".into(),
        Literal::Int(number) => number.to_string(),
        Literal::Float(number) => format!("{number:?}"),
    }
}
