//! What the planner decided, as text.
//!
//! It shows decisions and the numbers that led to them, because a slow run is more often a wrong decision than a slow
//! kernel. Every number comes from the plan that would run, and none is an estimate, except that what the process
//! holds is measured now and may be more by the time of the run.

use std::fmt::Write;

use nautilus_core::physical::{Aggregate, HeldBy, KeyLayout, PhysicalOutput, PhysicalPlan};
use nautilus_core::plan::{BinaryOp, Expr, Literal};
use nautilus_core::{Rank, Result};
use nautilus_store::Store;

use crate::Limits;
use crate::memory::{self, Need, mb};
use crate::order::{self, Leader};

/// The text for a plan. `headers` is the number of requests that planning has sent.
pub fn explain(plan: &PhysicalPlan, leader: Leader, limits: Limits, headers: u64) -> Result<String> {
    let mut text = String::new();
    // Writing to a string cannot fail.
    let _ = write(&mut text, plan, leader, limits, headers, &Need::of(plan)?);
    Ok(text)
}

fn write(
    to: &mut String,
    plan: &PhysicalPlan,
    leader: Leader,
    limits: Limits,
    headers: u64,
    need: &Need,
) -> std::fmt::Result {
    let splits = plan.splits.len();
    writeln!(to, "read {:?}", plan.source)?;
    let columns = if plan.wanted.columns.is_empty() { "none".into() } else { plan.wanted.columns.join(", ") };
    writeln!(to, "  columns   {columns}")?;
    let blocks = plan.splits.iter().map(|split| split.blocks.len()).max().unwrap_or(0);
    writeln!(to, "  parts     {}, each of 1 item and at most {}", many(splits, "split"), many(blocks, "block"))?;
    let bytes = plan.splits.iter().flat_map(|split| &split.reads).map(|read| read.size).sum();
    let is_local = plan.splits.iter().flat_map(|split| &split.reads).all(|read| Store::is_local(&read.object));
    if is_local {
        writeln!(to, "  requests  none; at most {} from local files", mb(bytes))?;
    } else {
        let requests: usize = plan.splits.iter().map(|split| nautilus_store::requests(&split.reads)).sum();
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

    writeln!(to, "stages on {}", many(limits.threads, "thread"))?;
    let folds = plan.outputs.iter().any(|output| matches!(output.held, HeldBy::Scan { .. }));
    let owners = |output: &PhysicalOutput| match &output.held {
        HeldBy::Scan { .. } => 1,
        HeldBy::Owners { closes } => closes.len(),
    };
    let work = if folds { "decode, filter, compute, fold small state" } else { "decode, filter, compute" };
    let instances = |count| many(count, "instance");
    writeln!(to, "  scan      {}: {work}", instances(plan.instances))?;
    let owned = plan.outputs.iter().map(owners).sum();
    writeln!(to, "  state     {}: fold what the scan sends, or merge what it folded", instances(owned))?;
    writeln!(to, "  encode    {}: compress", instances(plan.instances))?;
    writeln!(to, "  sink      {}: write, and make an output visible at the end", instances(plan.outputs.len()))?;

    for output in &plan.outputs {
        describe(to, plan, output)?;
    }

    let largest = need.largest;
    writeln!(to, "memory at least {} of the limit of {}", mb(need.total()), mb(limits.memory))?;
    writeln!(to, "  process   {} now", mb(need.process))?;
    writeln!(to, "  buffers   {} for decoders and encoders", mb(need.buffers))?;
    writeln!(to, "  requests  {} for {} open at a time", mb(need.connections), need.requests)?;
    let when =
        if splits == 0 { String::new() } else { format!(", when split {} of {splits} is read", largest.rank + 1) };
    writeln!(to, "  state     {} open at once{when}{}", mb(largest.state), need.shares())?;
    writeln!(to, "  split     {} for that split", mb(largest.split))
}

fn describe(to: &mut String, plan: &PhysicalPlan, output: &PhysicalOutput) -> std::fmt::Result {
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
        };
        writeln!(to, "  key       {name}: {how}")?;
    }
    for Aggregate { name, function, column, result } in &spec.aggregates {
        let of = column.map_or("rows".into(), |at| expression(&output.columns.columns[at]));
        let function = format!("{function:?}").to_lowercase();
        writeln!(to, "  compute   {name}: {function} of {of}, as {}", result.name())?;
    }
    let state = nautilus_operators::state_costs(std::slice::from_ref(output), &plan.splits, plan.instances);
    let state = state.unwrap_or_default();
    let each = mb(state.iter().map(|cost| cost.bytes).max().unwrap_or(0));
    let open = order::open_state(plan.splits.len(), &state).into_iter().max().unwrap_or(0);
    match &output.held {
        HeldBy::Scan { .. } => {
            let copies = plan.instances + 1;
            writeln!(
                to,
                "  state     held by the scan: {each} a group for {copies} copies, one per instance and a merged one"
            )?;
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
