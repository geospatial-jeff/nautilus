// Owner: package 4 (operators and contracts).
//! Turns a physical plan into the instances of its stages: scan, state, encode and sink, and between state and encode
//! the merge stage of a run on several processes.
//!
//! The operators here only pass things on. What a cell means is known to the program and the reductions, what a file
//! looks like to the source and the sinks, and what a thread does next to the runtime. What is left is who gets what,
//! and three duties that are easy to break:
//!
//! **Every byte that [`state_costs`] lists is leased exactly once.** The reader pays for the state of a group in every
//! place where it can be, before anybody knows whether a cell will get there. So when a group closes, each place
//! leases its share even if it holds nothing (`Shares::close`). A share that nobody leases is never given back, and
//! the run fails.
//!
//! **Every process that has splits of a group sends the group's merger exactly one part.** A `Merger` counts parts
//! and looks at no mark, so a keeper whose group closes with nothing in it still sends a part that says so
//! ([`Payload::NoState`]). A part too few or one too many fails the run.
//!
//! **Every owner hears of every block of its group, also of one of which the filter keeps no cell.** Its owner still
//! gets a cell of it, a dropped one: the block has to be in the result, with counts of 0.
//!
//! The operators also record what the runtime cannot see from the payloads (`Out::recorder`). The scan counts per strip
//! what a filter keeps, while the strip's mask is in the first cache, and adds it up once per block. Nobody counts it
//! again: a piece that goes to an owner carries the number.

mod collect;
mod encode;
mod scan;
mod state;

use std::collections::BTreeSet;
use std::sync::Arc;

use arrow::array::RecordBatch;
use nautilus_core::physical::{HeldBy, MergerSpec, NEVER, PhysicalOutput, Place, Route, Share, StateCost};
use nautilus_core::{Error, Operator, Rank, Result, Source, Split, Stage, ValueType, Wanted};

pub use collect::Collect;
use encode::{CompiledPost, LocalEncode, RemoteEncode, Write};
use scan::{Pixels, Scan, StreamEmitter, Use};
use state::{BlockOwner, FoldKeeper, Merger, Shares, StateHolder};

pub(crate) const STATE: usize = 1;
/// The number of the merge stage in a run on several processes, which the runtime is told as the first stage that
/// receives from other processes.
pub const MERGE: usize = 2;

/// The state that the reader has to pay for, given the splits in rank order.
///
/// `outputs` must have the closing ranks of these same splits. For one process of several they are its own splits: a
/// group that has none of them never closes there and costs nothing.
pub fn state_costs(outputs: &[PhysicalOutput], splits: &[Split], instances: usize) -> Result<Vec<StateCost>> {
    let mut costs = vec![];
    for output in outputs {
        let spec = &output.reduction;
        // One copy per instance of the scan, and one for the keeper that adds them up.
        let copies = if matches!(output.held, HeldBy::Scan { .. }) { instances as u64 + 1 } else { 1 };
        let places: Vec<_> = places(&output.held).collect();
        let mut opens = vec![vec![NEVER; spec.groups as usize]; places.len()];
        for (rank, split) in splits.iter().enumerate() {
            let group = spec.group_of_item[split.item as usize] as usize;
            let mut open = |place: usize| opens[place][group] = opens[place][group].min(rank as Rank);
            match output.held {
                HeldBy::Scan { .. } => open(0),
                HeldBy::Owners { .. } => split.blocks.iter().for_each(|&block| open(block as usize)),
                HeldBy::Stream(_) => {}
            }
        }
        for ((place, closes), opens) in places.into_iter().zip(opens) {
            let bytes = nautilus_reduce::state_bytes(spec, place)? * copies;
            for (&closes, opens) in closes.iter().zip(opens) {
                match (opens, closes) {
                    (NEVER, NEVER) => {}
                    (NEVER, _) => return Err(Error::internal("a group closes that no split belongs to")),
                    (_, NEVER) => return Err(Error::internal("a group with splits never closes")),
                    _ => costs.push(StateCost { opens, closes, bytes }),
                }
            }
        }
    }
    Ok(costs)
}

/// Every place where finished groups of an output come together, with the closing ranks there. The instances of the
/// state stage follow this order, and so do the routes of a [`Share`].
fn places(held: &HeldBy) -> impl Iterator<Item = (Place, &Arc<[Rank]>)> {
    let (whole, blocks) = match held {
        HeldBy::Scan { closes } => (Some((Place::Whole, closes)), &[][..]),
        HeldBy::Owners { closes } => (None, &closes[..]),
        HeldBy::Stream(_) => (None, &[][..]),
    };
    whole.into_iter().chain((0..).map(Place::Block).zip(blocks))
}

/// The ranks at which a group of any output closes.
pub fn closing_ranks(outputs: &[PhysicalOutput]) -> BTreeSet<Rank> {
    let all = outputs.iter().flat_map(|output| places(&output.held));
    all.flat_map(|(_, closes)| closes.iter().copied()).filter(|rank| *rank != NEVER).collect()
}

/// How many groups of an output will close, each counted in every place where its state comes together: a month of the
/// season closes once per block.
pub fn groups(output: &PhysicalOutput) -> u64 {
    places(&output.held).map(|(_, closes)| closes.iter().filter(|rank| **rank != NEVER).count() as u64).sum()
}

/// Builds all instances. `splits` is the number of splits of this process, which is its last mark.
///
/// `share` is `None` for a run on one process: four stages, and the sinks must be open. With a share there are five
/// stages (scan, state, merge, encode, sink) in process 0, whose sinks must be open, and four (no sink stage) in every
/// other process, whose sinks are not opened and only asked for `Sink::encoder_elsewhere`.
pub fn stages(
    source: &Arc<dyn Source>,
    wanted: &Wanted,
    outputs: Vec<PhysicalOutput>,
    instances: usize,
    splits: usize,
    share: Option<&Share>,
) -> Result<Vec<Stage>> {
    let mut columns = vec![];
    for name in &wanted.columns {
        let column = source.schema().column(name).and_then(|c| ValueType::from_arrow(&c.data_type));
        let value_type = column.ok_or_else(|| Error::invalid(format!("{name} is no column of cells")))?;
        columns.push((name.clone(), value_type));
    }
    let expressions: Vec<_> = outputs.iter().map(|output| output.columns.clone()).collect();
    if let Some(share) = share {
        check_share(share, &outputs)?;
    }
    let end = splits as Rank;
    // The merge stage, where there is one, lies before the encode stage and moves it one number up.
    let encode = if share.is_some() { MERGE + 1 } else { STATE + 1 };
    let has_sinks = share.is_none_or(|share| share.process == 0);

    // The state stage has the owners or the keeper of the first output, then those of the second, and so on.
    let mut keepers: Vec<Box<dyn Operator>> = vec![];
    let mut first = vec![];
    for (number, output) in outputs.iter().enumerate() {
        first.push(keepers.len());
        let is_owners = matches!(output.held, HeldBy::Owners { .. });
        for (index, (place, closes)) in places(&output.held).enumerate() {
            let holder = StateHolder {
                output: number,
                shares: Shares::new(output, place, closes)?,
                spec: output.reduction.clone(),
                place,
                routes: share.map(|share| share.routes[number][index].clone()),
                process: share.map_or(0, |share| share.process),
                encode,
            };
            let operator: Box<dyn Operator> =
                if is_owners { Box::new(BlockOwner(holder)) } else { Box::new(FoldKeeper(holder)) };
            keepers.push(operator);
        }
    }
    let grid = Arc::new(source.grid().clone());
    let scan = |_| -> Result<Box<dyn Operator>> {
        let uses = outputs.iter().zip(&first).map(|(output, &first)| match &output.held {
            HeldBy::Scan { closes } => Ok(Use::Fold(Shares::new(output, Place::Whole, closes)?, first)),
            HeldBy::Owners { .. } => Ok(Use::PassOn(Pixels::default(), first)),
            HeldBy::Stream(stream) => Ok(Use::Stream(StreamEmitter::new(stream.clone()), encode)),
        });
        Ok(Box::new(Scan {
            grid: grid.clone(),
            decoder: source.decoder(wanted)?,
            program: nautilus_expr::compile(&columns, &expressions)?,
            uses: uses.collect::<Result<_>>()?,
            kept: vec![],
        }))
    };
    let merger = |of: &MergerSpec| -> Result<Box<dyn Operator>> {
        let output = &outputs[of.output];
        // No mark closes a group of a merger: each leaves when its last part has arrived.
        let never = vec![NEVER; output.reduction.groups as usize].into();
        Ok(Box::new(Merger {
            output: of.output,
            name: output.name.clone(),
            reduction: nautilus_reduce::build(&output.reduction, of.place, never)?,
            spec: output.reduction.clone(),
            place: of.place,
            left: of.parts.to_vec(),
            encode,
            end,
        }))
    };
    let encoder = |_| -> Result<Box<dyn Operator>> {
        let posts: Vec<_> = outputs
            .iter()
            .map(|output| output.post.as_ref().map(CompiledPost::new).transpose())
            .collect::<Result<_>>()?;
        if has_sinks {
            let encoders = outputs.iter().map(|output| output.sink.encoder()).collect::<Result<_>>()?;
            Ok(Box::new(LocalEncode { encoders, posts, sink_stage: encode + 1 }))
        } else {
            let encoders = outputs.iter().map(|output| output.sink.encoder_elsewhere()).collect::<Result<_>>()?;
            Ok(Box::new(RemoteEncode { encoders, posts, encode_stage: encode }))
        }
    };
    if keepers.is_empty() {
        keepers.push(Box::new(Noop));
    }
    let stage = |name, op_class, keyed, instances| Stage { name, op_class, keyed, instances };
    let scans = stage("scan", "Scan", false, (0..instances).map(scan).collect::<Result<_>>()?);
    let mergers = share.map(|share| share.mergers.iter().map(merger).collect::<Result<Vec<_>>>()).transpose()?;
    let encoders = stage("encode", "Encode", false, (0..instances).map(encoder).collect::<Result<_>>()?);
    let mut stages = vec![scans, stage("state", "Keeper", true, keepers)];
    stages.extend(mergers.map(|mergers| stage("merge", "Merger", true, mergers)));
    stages.push(encoders);
    if has_sinks {
        let sinks = outputs.into_iter().enumerate();
        let sinks = sinks.map(|(output, planned)| {
            let no_rows = planned.output_schema().map(RecordBatch::new_empty);
            Box::new(Write { output, name: planned.name, sink: planned.sink, no_rows, end, rows: 0, bytes: 0 }) as _
        });
        stages.push(stage("sink", "Write", true, sinks.collect()));
    }
    Ok(stages)
}

/// Refuses a share that does not fit the outputs. The planner makes both, in another crate, and what does not fit
/// would otherwise show only as a group that waits for a part until the end of the run, or as the state of one
/// reduction merged into another.
fn check_share(share: &Share, outputs: &[PhysicalOutput]) -> Result<()> {
    let wrong = |what: &str| Err(Error::internal(format!("the share of the plan does not fit its outputs: {what}")));
    if share.process >= share.processes || share.routes.len() != outputs.len() {
        return wrong("its processes, or the number of outputs");
    }
    for (number, (output, routes)) in outputs.iter().zip(&share.routes).enumerate() {
        let groups = output.reduction.groups as usize;
        let places: Vec<_> = places(&output.held).map(|(place, _)| place).collect();
        if routes.len() != places.len() || routes.iter().any(|of_group| of_group.len() != groups) {
            return wrong("the places or the groups of an output");
        }
        for (place, of_group) in places.iter().zip(routes) {
            for (group, route) in of_group.iter().enumerate() {
                let Route::Merger { process, instance } = *route else { continue };
                // A merger of this process must be that of the output and the place, and wait for a part of the group.
                let waits = |merger: &MergerSpec| {
                    let is_home = (merger.output, merger.place) == (number, *place);
                    is_home && merger.parts.get(group).is_some_and(|parts| *parts > 0)
                };
                let is_known = match process as usize == share.process {
                    true => share.mergers.get(instance as usize).is_some_and(waits),
                    false => (process as usize) < share.processes,
                };
                if !is_known {
                    return wrong("a route to a merger");
                }
            }
        }
    }
    for merger in &share.mergers {
        let fits = outputs.get(merger.output).is_some_and(|output| {
            let has_place = match (&output.held, merger.place) {
                (HeldBy::Scan { .. }, Place::Whole) => true,
                (HeldBy::Owners { closes }, Place::Block(block)) => (block as usize) < closes.len(),
                _ => false,
            };
            has_place && merger.parts.len() == output.reduction.groups as usize
        });
        if !fits {
            return wrong("the output, the place or the groups of a merger");
        }
    }
    Ok(())
}

pub(crate) fn unexpected(stage: &str) -> Error {
    Error::internal(format!("the {stage} stage got a payload of another stage"))
}

/// Placeholder operator for the `state` stage when all outputs stream directly from `scan` to `encode`.
struct Noop;

impl Operator for Noop {
    fn on_data(&mut self, _: usize, _: nautilus_core::Payload, _: &dyn nautilus_core::Out) -> Result<()> {
        Err(unexpected("state"))
    }

    fn on_advance(&mut self, _: Rank, _: &dyn nautilus_core::Out) -> Result<()> {
        Ok(())
    }
}
