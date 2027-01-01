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
use nautilus_core::plan::{BinaryOp, Expr, Literal, UnaryOp};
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
    write(&mut text, plan, leader, limits, headers, &Need::of(plan, None)?, None)?;
    Ok(text)
}

/// One process of a multi-process run, for [`explain_several`].
#[derive(Clone, Debug)]
pub struct ProcessInfo {
    /// What this process is called in messages.
    pub name: String,
    /// Its compute threads.
    pub threads: usize,
    /// Its memory limit, in bytes.
    pub memory: u64,
}

/// The processes of a run on several, for [`explain_several`]. `list` has one entry per process, in their order,
/// the calling process first.
#[derive(Clone, Copy, Debug)]
pub struct Processes<'a> {
    /// Each process in the run, calling process first.
    pub list: &'a [ProcessInfo],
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
    let Processes { list, deal } = *processes;
    if list.len() != share.processes || deal.ranges.len() != share.processes || share.process >= share.processes {
        let of = format!("process {} of {}", share.process, share.processes);
        return Err(Error::internal(format!("{} processes and {} ranges for {of}", list.len(), deal.ranges.len())));
    }
    let run = Several { processes, process: share.process };
    let mut text = String::new();
    write(&mut text, plan, leader, limits, headers, &Need::of(plan, Some(kept))?, Some(&run))?;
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
        &self.processes.list[self.process].name
    }

    /// One line per process: what it may use, and which parts it has. They are numbered from 1, as everywhere in the
    /// text.
    fn lines(&self, to: &mut String) -> std::fmt::Result {
        let Processes { list, deal } = *self.processes;
        let count = list.len();
        writeln!(
            to,
            "run on {count} processes, each with a range of the {} in proportion to its threads",
            many(deal.parts.len(), "part")
        )?;
        let width = list.iter().map(|process| process.name.chars().count()).max().unwrap_or(0);
        for (process, range) in list.iter().zip(&deal.ranges) {
            let own = &deal.parts[range.start as usize..range.end as usize];
            let bytes = mb(own.iter().map(|part| part.cost).fold(0, u64::saturating_add));
            let parts = match own.len() {
                0 => "no part".to_string(),
                1 => format!("part {}, about {bytes}", range.end),
                _ => format!("parts {} to {}, together about {bytes}", range.start + 1, range.end),
            };
            let name = &process.name;
            writeln!(
                to,
                "  {name:<width$}  {}, limit {}: {parts}",
                many(process.threads, "thread"),
                mb(process.memory)
            )?;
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
) -> Result<()> {
    let splits = plan.splits.len();
    let all = &plan.splits;
    let _ = writeln!(to, "read {:?}", plan.source);
    if let Some(run) = run {
        let _ = run.lines(to);
        let _ = writeln!(to, "of these {} reads", run.name());
    }
    let all_cols: Vec<&str> = plan.wanted.columns.iter().chain(&plan.wanted.extra).map(String::as_str).collect();
    let columns = if all_cols.is_empty() { "none".into() } else { all_cols.join(", ") };
    let _ = writeln!(to, "  columns   {columns}");
    let blocks = all.iter().map(|split| split.blocks.len()).max().unwrap_or(0);
    let _ =
        writeln!(to, "  parts     {}, each of 1 item and at most {}", many(all.len(), "split"), many(blocks, "block"));
    let bytes = all.iter().flat_map(|split| &split.reads).map(|read| read.size).fold(0, u64::saturating_add);
    let is_local = all.iter().flat_map(|split| &split.reads).all(|read| Store::is_local(&read.object));
    if is_local {
        let _ = writeln!(to, "  requests  none; at most {} from local files", mb(bytes));
    } else {
        let requests: usize = all.iter().map(|split| nautilus_store::requests(&split.reads)).sum();
        let _ = writeln!(to, "  requests  {requests} for at most {}, and {headers} for headers before", mb(bytes));
    }
    match leader {
        Leader::Source => {
            let _ = writeln!(to, "  order     item after item");
        }
        Leader::Output(at) => {
            let output = &plan.outputs[at];
            let keys: Vec<_> = output.reduction.group_keys.iter().map(|(name, _)| name.as_str()).collect();
            let groups = if keys.is_empty() { String::new() } else { format!("{} after {0}, ", keys.join(" and ")) };
            let name = memory::short(&output.name);
            let _ = writeln!(to, "  order     {groups}row after row of blocks, so that {name} has little open");
        }
    }

    let of = run.map_or(String::new(), |run| format!(" of {}", run.name()));
    let _ = writeln!(to, "stages{of} on {}", many(limits.threads, "thread"));
    let folds = plan.outputs.iter().any(|output| matches!(output.held, HeldBy::Scan { .. }));
    let owners = |output: &PhysicalOutput| match &output.held {
        HeldBy::Scan { .. } => 1,
        HeldBy::Owners { closes } => closes.len(),
        HeldBy::Stream(_) => 0,
    };
    let work = if folds { "decode, filter, compute, fold small state" } else { "decode, filter, compute" };
    let instances = |count| many(count, "instance");
    let _ = writeln!(to, "  scan      {}: {work}", instances(plan.instances));
    let owned = plan.outputs.iter().map(owners).sum();
    let _ = writeln!(to, "  state     {}: fold what the scan sends, or merge what it folded", instances(owned));
    if let Some(share) = &plan.share {
        let (here, away) = merged(share);
        let (mergers, here, away) = (instances(share.mergers.len()), many(here, "group"), many(away, "group"));
        let _ = writeln!(to, "  merge     {mergers}: merge what several processes have folded of a group");
        let _ = writeln!(to, "            {here} merged here, {away} sent to another process");
    }
    let (compress, has_sinks) = match &plan.share {
        None => ("compress", true),
        Some(share) if share.process == 0 => ("compress, and store what other processes have compressed", true),
        Some(_) => ("compress, and send to the process that called the run", false),
    };
    let _ = writeln!(to, "  encode    {}: {compress}", instances(plan.instances));
    if has_sinks {
        let _ =
            writeln!(to, "  sink      {}: write, and make an output visible at the end", instances(plan.outputs.len()));
    }

    for output in &plan.outputs {
        describe(to, plan, output)?;
    }

    let largest = need.largest;
    let _ = writeln!(to, "memory{of} at least {} of the limit of {}", mb(need.total()), mb(limits.memory));
    let _ = writeln!(to, "  process   {} now", mb(need.process));
    let _ = writeln!(to, "  buffers   {} for decoders and encoders", mb(need.buffers));
    let _ = writeln!(to, "  requests  {} for {} open at a time", mb(need.connections), need.requests);
    if plan.share.is_some() {
        let _ = writeln!(to, "  mergers   {} for the groups that this process merges for others", mb(need.mergers));
        let _ = writeln!(to, "  cache     {} for what it keeps", mb(need.cache));
        let _ = writeln!(to, "  room      {} for what other processes send it", mb(need.room()));
    }
    // The splits of a process of several are counted from its own first.
    let its = if plan.share.is_some() { "its " } else { "" };
    let when =
        if splits == 0 { String::new() } else { format!(", when split {} of {its}{splits} is read", largest.rank + 1) };
    let _ = writeln!(to, "  state     {} open at once{when}{}", mb(largest.state), need.shares());
    let _ = writeln!(to, "  split     {} for that split", mb(largest.split));
    Ok(())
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

fn describe(to: &mut String, plan: &PhysicalPlan, output: &PhysicalOutput) -> Result<()> {
    let spec = &output.reduction;
    let _ = writeln!(to, "output {}", output.name);
    if let Some(filter) = &output.columns.filter {
        let _ = writeln!(to, "  filter    {}", expression(filter));
    }
    for (name, _) in &spec.group_keys {
        let _ = writeln!(to, "  key       {name}: constant within an item, so each value has a state of its own");
    }
    if !spec.group_keys.is_empty() {
        let groups = many(spec.groups as usize, "group");
        let _ = writeln!(to, "            {groups} of these keys, each closed after its last split");
    }
    for (name, layout) in &spec.keys {
        let how = match layout {
            KeyLayout::Cell { .. } => "the place in a block".to_string(),
            KeyLayout::Axis { values, .. } => format!("the place along an axis, {} values", values.len()),
            KeyLayout::Raster(labels) => format!("a raster of {} labels", labels.values.len()),
            KeyLayout::Range { low, len, .. } => {
                format!("an array indexed by value, from {low} to {}", low + i64::from(*len) - 1)
            }
            KeyLayout::Hash(_) => "a hash table".to_string(),
        };
        let _ = writeln!(to, "  key       {name}: {how}");
    }
    for Aggregate { name, function, column, result } in &spec.aggregates {
        let of = column.map_or("rows".into(), |at| expression(&output.columns.columns[at]));
        let function = format!("{function:?}").to_lowercase();
        let _ = writeln!(to, "  compute   {name}: {function} of {of}, as {}", result.name());
    }
    let state = nautilus_operators::state_costs(std::slice::from_ref(output), &plan.splits, plan.instances)?;
    let each = mb(state.iter().map(|cost| cost.bytes).max().unwrap_or(0));
    let open = order::open_state(plan.splits.len(), &state).into_iter().max().unwrap_or(0);
    match &output.held {
        HeldBy::Scan { .. } => {
            let copies = plan.instances + 1;
            let _ = writeln!(
                to,
                "  state     held by the scan: {each} a group for {copies} copies, one per instance and a merged one"
            );
        }
        HeldBy::Owners { closes } => {
            let _ = writeln!(
                to,
                "  state     held by {}, one per block: at most {each} a group and block",
                many(closes.len(), "owner")
            );
        }
        HeldBy::Stream(_) => {
            let _ = writeln!(to, "  state     none (streamed directly to encode)");
            return Ok(());
        }
    }
    let closes: Vec<Rank> = state.iter().map(|cost| cost.closes).collect();
    let early = closes.iter().filter(|rank| **rank < plan.splits.len() as Rank).count();
    let _ = writeln!(to, "            at most {} open; {early} of {} close before the end", mb(open), closes.len());
    Ok(())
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
        Expr::Unary { op, value } => match op {
            UnaryOp::Neg => format!("-{}", operand(value)),
            UnaryOp::Abs => format!("{}.abs()", operand(value)),
            UnaryOp::Sqrt => format!("{}.sqrt()", operand(value)),
            UnaryOp::Ln => format!("{}.log()", operand(value)),
            UnaryOp::IsNull => format!("{}.is_null()", operand(value)),
            UnaryOp::IsNotNull => format!("{}.is_not_null()", operand(value)),
        },
        Expr::When { condition, then, otherwise } => {
            format!("when({}).then({}).otherwise({})", expression(condition), expression(then), expression(otherwise))
        }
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
                BinaryOp::Remainder => "%",
                BinaryOp::Power => "**",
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
