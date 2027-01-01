// Owner: package 4 (operators and contracts).
//! Turns a physical plan into the instances of its stages: scan, state, encode and sink, and between state and encode
//! the merge stage of a run on several processes.
//!
//! The operators here only pass things on. What a cell means is known to the program and the reductions, what a file
//! looks like to the source and the sinks, and what a thread does next to the runtime. What is left is who gets what,
//! and two duties that are easy to break:
//!
//! **Every byte that [`state_costs`] lists is leased exactly once.** The reader pays for the state of a group in every
//! place where it can be, before anybody knows whether a cell will get there. So when a group closes, each place
//! leases its share even if it holds nothing ([`Shares::close`]). A share that nobody leases is never given back, and
//! the run fails.
//!
//! **Every process that has splits of a group sends the group's merger exactly one part.** A [`Merger`] counts parts
//! and looks at no mark, so a keeper whose group closes with nothing in it still sends a part that says so
//! ([`Payload::EndOfPart`]). A part too few or one too many fails the run.
//!
//! **Every owner hears of every block of its group, also of one of which the filter keeps no cell.** Its owner still
//! gets a cell of it, a dropped one: the block has to be in the result, with counts of 0.
//!
//! The operators also record what the runtime cannot see from the payloads (`Out::recorder`). The scan counts per strip
//! what a filter keeps, while the strip's mask is in the first cache, and adds it up once per block. Nobody counts it
//! again: a piece that goes to an owner carries the number.

mod collect;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use arrow::array::ArrayRef;
use arrow::util::display::array_value_to_string;
use nautilus_core::physical::{
    HeldBy, KeyLayout, MergerSpec, NEVER, PhysicalOutput, Place, ReductionSpec, Route, Share, StateCost,
};
use nautilus_core::telemetry::{InstanceRecorder, Tier, Value};
use nautilus_core::{
    Chunk, Column, Decoder, Encoded, Encoder, Error, Lease, Operator, Out, Payload, Program, Rank, Reduction, Result,
    ResultData, ResultPart, STRIP_CELLS, Shape, Sink, Source, Spill, Split, Stage, State, Strip, To, ValueType, Values,
    Wanted,
};

pub use collect::Collect;

const STATE: usize = 1;
/// The number of the merge stage in a run on several processes, which the runtime is told as the first stage that
/// receives from other processes.
pub const MERGE: usize = 2;

/// The most values of one bucket that a process gathers before it sends them to the process that merges the bucket. In all
/// buckets together that is eight times what an instance of the scan holds.
const GATHERED_KEYS: usize = 1 << 14;

/// A process stops to gather a bucket when more than this part of what came was new, because that work saves no sending.
/// Trino and DataFusion stop their first `group_by` at the same share.
const MOSTLY_NEW: f64 = 0.8;

/// A reduction that holds at most [`GATHERED_KEYS`] of a bucket; `None` if the output has no buckets.
fn gathering(spec: &ReductionSpec) -> Option<ReductionSpec> {
    let mut spec = spec.clone();
    let [(_, KeyLayout::Hashed { most, .. })] = &mut spec.keys[..] else { return None };
    *most = GATHERED_KEYS.min(*most);
    Some(spec)
}

/// The bytes that a process needs to gather what it sends of the buckets of an output. `routes` are those of the
/// [`Share`] for this output.
pub fn gathered_bytes(output: &PhysicalOutput, routes: &[Arc<[Route]>], process: usize) -> Result<u64> {
    let Some(spec) = gathering(&output.reduction) else { return Ok(0) };
    let of_bucket = nautilus_reduce::state_bytes(&spec, Place::Bucket(0))?;
    Ok(routes.iter().filter(|routes| goes_away(routes, process)).count() as u64 * of_bucket)
}

/// Whether another process merges a group with one of these routes.
fn goes_away(routes: &[Route], process: usize) -> bool {
    routes.iter().any(|route| matches!(route, Route::Merger { process: home, .. } if *home as usize != process))
}

/// The state that the reader has to pay for, given the splits in rank order.
///
/// `outputs` must have the closing ranks of these same splits. For one process of several they are its own splits: a
/// group that has none of them never closes there and costs nothing. `routes` are those of the [`Share`] for these
/// outputs, and `None` for a run on one process or one that is not divided yet.
pub fn state_costs(
    outputs: &[PhysicalOutput],
    splits: &[Split],
    instances: usize,
    routes: Option<&[Vec<Arc<[Route]>>]>,
) -> Result<Vec<StateCost>> {
    let mut costs = vec![];
    for (number, output) in outputs.iter().enumerate() {
        let spec = &output.reduction;
        // What is paid for together: all that the scan and its keepers hold of a group, or what the owner of a block does.
        // A group has the same bytes in every bucket, and those that it passes on hold nothing.
        let mut passed_on = 0;
        let costs_of: Vec<_> = match &output.held {
            HeldBy::Scan { closes } => {
                let mut bytes = nautilus_reduce::state_bytes(spec, Place::Whole)? * instances as u64;
                for place in spec.kept_at() {
                    let kept = nautilus_reduce::state_bytes(spec, place)?;
                    bytes += kept;
                    passed_on += if matches!(place, Place::Bucket(_)) { kept } else { 0 };
                }
                vec![(bytes, closes)]
            }
            HeldBy::Owners { closes } => {
                let of = |(block, closes)| Ok((nautilus_reduce::state_bytes(spec, Place::Block(block))?, closes));
                (0..).zip(closes).map(of).collect::<Result<_>>()?
            }
        };
        let mut opens = vec![vec![NEVER; spec.groups as usize]; costs_of.len()];
        for (rank, split) in splits.iter().enumerate() {
            let group = spec.group_of_item[split.item as usize] as usize;
            let mut open = |place: usize| opens[place][group] = opens[place][group].min(rank as Rank);
            match output.held {
                HeldBy::Scan { .. } => open(0),
                HeldBy::Owners { .. } => split.blocks.iter().for_each(|&block| open(block as usize)),
            }
        }
        for ((bytes, closes), opens) in costs_of.into_iter().zip(opens) {
            for (group, (&closes, opens)) in closes.iter().zip(opens).enumerate() {
                // Every process with splits of a group has a part in all of its buckets, so the first speaks for all.
                let is_passed_on = routes.is_some_and(|routes| routes[number][0][group] != Route::Here);
                let bytes = if is_passed_on { bytes - passed_on } else { bytes };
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
fn places(output: &PhysicalOutput) -> Vec<(Place, &Arc<[Rank]>)> {
    match &output.held {
        HeldBy::Scan { closes } => output.reduction.kept_at().into_iter().map(|place| (place, closes)).collect(),
        HeldBy::Owners { closes } => (0..).map(Place::Block).zip(closes).collect(),
    }
}

/// The ranks at which a group of any output closes.
pub fn closing_ranks(outputs: &[PhysicalOutput]) -> BTreeSet<Rank> {
    let all = outputs.iter().flat_map(places);
    all.flat_map(|(_, closes)| closes.iter().copied()).filter(|rank| *rank != NEVER).collect()
}

/// How many groups of an output will close, each counted in every place where its state comes together: a month of the
/// season closes once per block, and a group with a hashed key once per bucket.
pub fn groups(output: &PhysicalOutput) -> u64 {
    places(output).iter().map(|(_, closes)| closes.iter().filter(|rank| **rank != NEVER).count() as u64).sum()
}

/// Builds all instances. `splits` is the number of splits of this process, which is its last mark.
///
/// `share` is `None` for a run on one process: four stages, and the sinks must be open. With a share there are five
/// stages (scan, state, merge, encode, sink) in process 0, whose sinks must be open, and four (no sink stage) in every
/// other process, whose sinks are not opened and only asked for [`Sink::encoder_elsewhere`].
///
/// The places where the states of a hashed key come together write to `spill` what they have no room for.
pub fn stages(
    source: &Arc<dyn Source>,
    wanted: &Wanted,
    outputs: Vec<PhysicalOutput>,
    instances: usize,
    splits: usize,
    share: Option<&Share>,
    spill: &Arc<dyn Spill>,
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
        for (index, (place, closes)) in places(output).into_iter().enumerate() {
            keepers.push(Box::new(Keeper {
                output: number,
                shares: Shares::new(output, place, closes, Some(spill.clone()))?,
                spec: output.reduction.clone(),
                place,
                routes: share.map(|share| share.routes[number][index].clone()),
                gathered: share.map_or(Ok(None), |share| Gathered::new(output, place, closes, share, number, index))?,
                pieces: BTreeMap::new(),
                process: share.map_or(0, |share| share.process),
                encode,
            }));
        }
    }
    let scan = |_| -> Result<Box<dyn Operator>> {
        let uses = outputs.iter().zip(&first).map(|(output, &first)| match &output.held {
            HeldBy::Scan { closes } => Ok(Use::Fold(Shares::new(output, Place::Whole, closes, None)?, first)),
            HeldBy::Owners { .. } => Ok(Use::PassOn(Pixels::default(), first)),
        });
        Ok(Box::new(Scan {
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
            reduction: nautilus_reduce::build(&output.reduction, of.place, never, Some(spill.clone()))?,
            spec: output.reduction.clone(),
            place: of.place,
            left: of.parts.to_vec(),
            pieces: BTreeMap::new(),
            encode,
            end,
        }))
    };
    let encoder = |_| -> Result<Box<dyn Operator>> {
        let of = |output: &PhysicalOutput| match has_sinks {
            true => output.sink.encoder(),
            false => output.sink.encoder_elsewhere(),
        };
        let after = if has_sinks { After::Sink(encode + 1) } else { After::Away(encode) };
        Ok(Box::new(Encode { encoders: outputs.iter().map(of).collect::<Result<_>>()?, after }))
    };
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
            Box::new(Write { output, name: planned.name, sink: planned.sink, end, rows: 0, bytes: 0, by_sink: 0 }) as _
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
        let places: Vec<_> = places(output).into_iter().map(|(place, _)| place).collect();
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
            let has_place = places(output).iter().any(|(place, _)| *place == merger.place);
            has_place && merger.parts.len() == output.reduction.groups as usize
        });
        if !fits {
            return wrong("the output, the place or the groups of a merger");
        }
    }
    Ok(())
}

/// A reduction in one place, with its share of what the reader pays for each group.
struct Shares {
    reduction: Box<dyn Reduction>,
    closes: Arc<[Rank]>,
    bytes: u64,
    /// The last mark.
    passed: Rank,
}

impl Shares {
    fn new(
        output: &PhysicalOutput,
        place: Place,
        closes: &Arc<[Rank]>,
        spill: Option<Arc<dyn Spill>>,
    ) -> Result<Shares> {
        Ok(Shares {
            reduction: nautilus_reduce::build(&output.reduction, place, closes.clone(), spill)?,
            closes: closes.clone(),
            bytes: nautilus_reduce::state_bytes(&output.reduction, place)?,
            passed: 0,
        })
    }

    /// Which groups close at `mark` and have not closed before, also those that got no cell here. Their numbers rise.
    fn closing(&self, mark: Rank) -> impl Iterator<Item = usize> {
        let closing = self.passed + 1..=mark;
        self.closes.iter().enumerate().filter(move |(_, rank)| closing.contains(rank)).map(|(group, _)| group)
    }

    /// Takes out the groups that close, each with its lease, and gives back the shares of those of which nothing is
    /// here. Returns the states, and the numbers of the groups without one.
    ///
    /// Nobody has paid for a group of which `holds` says that it is passed on and not held here.
    fn close(&mut self, mark: Rank, out: &dyn Out, holds: impl Fn(u32) -> bool) -> Result<(Vec<State>, Vec<u32>)> {
        let closing: Vec<u32> = self.closing(mark).map(|group| group as u32).collect();
        self.passed = mark;
        let mut states = self.reduction.close(mark)?;
        // How many states there are of each group: several if the scan has divided them by bucket.
        let mut count = vec![0; closing.len()];
        for state in &states {
            // The reduction gives up everything that closes at or before the mark, so a state of a group that does
            // not close now is one that came after the group had closed.
            let at = closing.binary_search(&state.group);
            count[at.map_err(|_| Error::internal("a group got cells after it had closed"))?] += 1;
        }
        for of_group in states.chunk_by_mut(|one, two| one.group == two.group) {
            let of = of_group.len() as u64;
            for (state, number) in of_group.iter_mut().zip(0..) {
                state.lease = out.lease(self.bytes / of + u64::from(number < self.bytes % of));
            }
        }
        let absent = closing.into_iter().zip(count).filter(|(_, count)| *count == 0).map(|(group, _)| group);
        let absent: Vec<u32> = absent.collect();
        drop(out.lease(self.bytes * absent.iter().filter(|group| holds(**group)).count() as u64));
        Ok((states, absent))
    }
}

/// What the scan does with the cells of one output. The number is the first instance of the output in the state stage.
enum Use {
    /// Folds them here. The keeper that adds up what all instances of the scan have folded is that instance, or for a
    /// bucket that instance plus the bucket.
    Fold(Shares, usize),
    /// Collects the cells of a chunk and sends them to the owner, which is that instance plus the block.
    PassOn(Pixels, usize),
}

/// Decodes a block, evaluates the expressions of all outputs, and folds or passes on their cells.
struct Scan {
    decoder: Box<dyn Decoder>,
    program: Box<dyn Program>,
    uses: Vec<Use>,
    /// Per output, what its filter has kept of the block in work.
    kept: Vec<u64>,
}

/// Sends what an instance of the scan has folded to its keeper. `first` is the first one of the output.
fn to_keeper(state: State, first: usize, output: usize, out: &dyn Out) -> Result<()> {
    let bucket = if let Place::Bucket(bucket) = state.place { bucket as usize } else { 0 };
    out.send(To::Instance { stage: STATE, instance: first + bucket }, output, Payload::State(state))
}

impl Operator for Scan {
    fn on_data(&mut self, _: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        let Payload::Block(fetched) = payload else { return Err(unexpected("scan")) };
        let Scan { decoder, program, uses, kept } = self;
        let recorder = out.recorder();
        kept.clear();
        kept.resize(uses.len(), 0);
        let mut cells = 0;
        let decoded = decoder.decode(&fetched.split, fetched.index, &fetched.bytes, &mut |chunk| {
            cells += chunk.shape.cells() as u64;
            program.run(chunk, &mut |output, strip| {
                let rows = if recorder.is_some() { strip.kept() } else { 0 };
                kept[output] += rows;
                match &mut uses[output] {
                    Use::Fold(shares, first) => {
                        shares.reduction.update(strip)?;
                        shares
                            .reduction
                            .overflow()
                            .into_iter()
                            .try_for_each(|state| to_keeper(state, *first, output, out))
                    }
                    Use::PassOn(pixels, first) => {
                        let to = To::Instance { stage: STATE, instance: *first + chunk.block as usize };
                        pixels.add(strip, rows).map_or(Ok(()), |piece| out.send(to, output, piece))
                    }
                }
            })
        });
        // Also after an error: the record of a failed run says how far it came.
        if let Some(recorder) = recorder {
            recorder.rows_in.add(cells);
            recorder.outputs.iter().zip(kept).for_each(|(output, kept)| output.rows_kept.add(*kept));
            recorder.holds_state(self.state_bytes());
        }
        decoded
    }

    fn on_advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()> {
        for (output, of) in self.uses.iter_mut().enumerate() {
            if let Use::Fold(shares, first) = of {
                shares
                    .close(mark, out, |_| true)?
                    .0
                    .into_iter()
                    .try_for_each(|state| to_keeper(state, *first, output, out))?;
            }
        }
        if let Some(recorder) = out.recorder() {
            recorder.holds_state(self.state_bytes());
        }
        Ok(())
    }
}

impl Scan {
    fn state_bytes(&self) -> u64 {
        let held = |of: &Use| if let Use::Fold(shares, _) = of { shares.reduction.state_bytes() } else { 0 };
        self.uses.iter().map(held).sum()
    }
}

/// The most cells of a piece that goes to an owner. No column of a piece reaches 1 MiB, from which on a freed block
/// is not always kept for its next use: when none was, the season took 4% more thread time with whole tiles.
const PIECE_CELLS: usize = 64 * STRIP_CELLS;

/// Strips put together to a piece of a chunk. The filter and the mask of every column stay apart, because only the
/// reduction knows which cells its aggregates count.
#[derive(Default)]
struct Pixels {
    selected: Option<Vec<u8>>,
    columns: Vec<(Values<'static>, Option<Vec<u8>>)>,
    /// See [`Payload::Chunk`].
    rows: u64,
}

impl Pixels {
    /// Takes in the next strip of a chunk, of which the filter keeps `rows`, and returns the piece that it completes.
    fn add(&mut self, strip: &Strip<'_>, rows: u64) -> Option<Payload> {
        let of = strip.chunk;
        // A piece is a number of steps along the first dimension that has more than one. It ends where a strip ends,
        // because a step is one or more rows, or else a cell and a piece then a number of whole strips.
        let along = of.shape.iter().position(|&cells| cells > 1).unwrap_or(0);
        let step: usize = of.shape[along + 1..].iter().map(|&cells| cells as usize).product();
        let cells = (PIECE_CELLS / step).max(1) * step;
        let from = strip.cells.start / cells * cells;
        let cells = cells.min(of.shape.cells() - from);

        if self.columns.is_empty() {
            let empty = |c: &Column<'_>| (Values::with_capacity(c.values.value_type(), cells), None);
            self.columns = strip.columns.iter().map(empty).collect();
        }
        // A program gives a mask in all strips of a chunk or in none. If one were left out, the owner would find the
        // piece's mask too short and fail.
        let add = |flags: &mut Option<Vec<u8>>, more: Option<&[u8]>| {
            if let Some(more) = more {
                flags.get_or_insert_with(|| Vec::with_capacity(cells)).extend_from_slice(more);
            }
        };
        self.rows += rows;
        add(&mut self.selected, strip.selected);
        for ((values, valid), column) in self.columns.iter_mut().zip(strip.columns) {
            values.extend(&column.values);
            add(valid, column.valid.as_deref());
        }
        if strip.cells.end < from + cells {
            return None;
        }

        let Pixels { mut selected, mut columns, rows } = std::mem::take(self);
        let mut shape = of.shape;
        shape[along] = (cells / step) as u32;
        // One cell of a piece of which the filter drops every cell still goes to the owner, who has to hear of every block
        // (see the top of this file).
        if let Some(kept) = selected.as_mut().filter(|kept| !kept.contains(&1)) {
            shape = Shape::ones(shape.len());
            kept.truncate(1);
            for (values, valid) in &mut columns {
                let mut first = Values::with_capacity(values.value_type(), 1);
                first.extend(&values.slice(0..1));
                *values = first;
                valid.iter_mut().for_each(|valid| valid.truncate(1));
            }
        }
        let whole = |(values, valid): (_, Option<Vec<u8>>)| Column {
            valid: valid.map(Into::into),
            ..Column::dense(values, shape.len())
        };
        let chunk = Chunk {
            item: of.item,
            block: of.block,
            offset: of.shape.place(from).plus(&of.offset),
            shape,
            selected: selected.map(Into::into),
            columns: columns.into_iter().map(whole).collect(),
        };
        Some(Payload::Chunk { chunk, rows })
    }
}

/// The owner of a block, or a keeper that adds up what the instances of the scan have folded, of all or of one bucket:
/// both hold state until its group closes.
///
/// A keeper of a bucket holds little of a group that is merged elsewhere: what it has gathered ([`Gathered`]), or
/// nothing. It sends on the rest, so no process needs room for all values that it does not merge.
struct Keeper {
    output: usize,
    shares: Shares,
    spec: Arc<ReductionSpec>,
    place: Place,
    /// Per group, where it goes when it closes. `None` in a run on one process, where every group is finished here.
    routes: Option<Arc<[Route]>>,
    gathered: Option<Gathered>,
    /// Of each open group that is passed on, how many states have been.
    pieces: BTreeMap<u32, u32>,
    /// This process.
    process: usize,
    /// The number of the encode stage.
    encode: usize,
}

/// What a keeper of a bucket has put together for another process and not sent yet, of all groups together.
struct Gathered {
    reduction: Box<dyn Reduction>,
    /// How many bytes of state it may hold.
    room: u64,
    /// The groups that it has something of.
    groups: BTreeSet<u32>,
    /// The bytes of the states that came since it was empty.
    came: u64,
}

impl Gathered {
    /// `None` if the process does not gather, or has nothing to send of this place, which is number `index` of the output.
    fn new(
        output: &PhysicalOutput,
        place: Place,
        closes: &Arc<[Rank]>,
        share: &Share,
        number: usize,
        index: usize,
    ) -> Result<Option<Gathered>> {
        let spec = gathering(&output.reduction).filter(|_| share.gathers);
        let Some(spec) = spec.filter(|_| goes_away(&share.routes[number][index], share.process)) else {
            return Ok(None);
        };
        let most = spec.keys.iter().find_map(|(_, key)| key.group_count()).unwrap_or(0);
        let room = most as u64 * nautilus_reduce::overflow_bytes(&spec)?;
        let reduction = nautilus_reduce::build(&Arc::new(spec), place, closes.clone(), None)?;
        Ok(Some(Gathered { reduction, room, groups: BTreeSet::new(), came: 0 }))
    }
}

/// Whether what a place has of a group with this route goes to the group's merger as it comes, and not when it closes.
fn passes_on(place: Place, route: Route) -> bool {
    matches!(place, Place::Bucket(_)) && route != Route::Here
}

fn route_of(routes: &Option<Arc<[Route]>>, group: u32) -> Route {
    routes.as_ref().map_or(Route::Here, |routes| routes[group as usize])
}

impl Keeper {
    fn state_bytes(&self) -> u64 {
        let gathered = self.gathered.as_ref().map_or(0, |gathered| gathered.reduction.state_bytes());
        self.shares.reduction.state_bytes() + gathered
    }

    fn route(&self, group: u32) -> Route {
        route_of(&self.routes, group)
    }

    /// Takes in a state of a group that is merged elsewhere. Sends it on, or gathers it and sends what it does not fit beside.
    fn pass_on(&mut self, state: State, out: &dyn Out) -> Result<()> {
        let to_other = |route| matches!(route, Route::Merger { process, .. } if process as usize != self.process);
        let bytes = state.columns.iter().map(|column| column.bytes()).sum::<u64>();
        let gathers = to_other(self.route(state.group));
        let Some(gathered) = self.gathered.as_mut().filter(|of| gathers && bytes <= of.room) else {
            return self.send_piece(state, out);
        };
        let holds = gathered.reduction.state_bytes();
        if holds + bytes > gathered.room {
            let is_worth_it = holds as f64 <= MOSTLY_NEW * gathered.came as f64;
            gathered.came = 0;
            let groups = std::mem::take(&mut gathered.groups);
            groups.into_iter().try_for_each(|group| self.send_gathered(group, out))?;
            if !is_worth_it {
                self.gathered = None;
                return self.send_piece(state, out);
            }
        }
        if let Some(gathered) = &mut self.gathered {
            gathered.came += bytes;
            gathered.groups.insert(state.group);
            gathered.reduction.merge(state)?;
        }
        Ok(())
    }

    /// Sends what is gathered of a group.
    fn send_gathered(&mut self, group: u32, out: &dyn Out) -> Result<()> {
        let state = self.gathered.as_mut().and_then(|gathered| gathered.reduction.take(group));
        state.map_or(Ok(()), |state| self.send_piece(state, out))
    }

    /// Sends a piece of this process's part of a group.
    fn send_piece(&mut self, state: State, out: &dyn Out) -> Result<()> {
        let Route::Merger { process, instance } = self.route(state.group) else {
            return Err(unexpected("state"));
        };
        *self.pieces.entry(state.group).or_default() += 1;
        self.send_part(process, instance, Payload::State(state), out)
    }

    /// Sends this process's part of a group to the group's merger, or a piece of it: a [`Payload::State`], or a
    /// [`Payload::EndOfPart`].
    fn send_part(&self, process: u32, instance: u32, mut part: Payload, out: &dyn Out) -> Result<()> {
        let to = To::Instance { stage: MERGE, instance: instance as usize };
        if process as usize == self.process {
            // With its lease, which the merger drops when it has merged the state.
            return out.send(to, self.output, part);
        }
        let bytes = part.bytes();
        // A lease gives its bytes back to the process that made it, so it cannot go with the state.
        let lease = match &mut part {
            // What a scan has sent before the group closes has no lease.
            Payload::State(state) if state.lease.bytes() == 0 => out.owe(bytes),
            Payload::State(state) => std::mem::replace(&mut state.lease, Lease::none()),
            _ => Lease::none(),
        };
        out.send_away(process as usize, to, self.output, part, lease)
    }
}

/// Records the event `group.closed` for a group whose result has `rows` rows, if that is known. `mark` is the mark at
/// which it closed; a merger has none, because the last part closes its group and no mark.
fn record_closed(
    recorder: &InstanceRecorder,
    output: usize,
    spec: &ReductionSpec,
    place: Place,
    group: usize,
    rows: Option<u64>,
    mark: Option<Rank>,
) {
    recorder.event(Tier::CountersPlusEvents, "group.closed", || {
        let key = |(name, values): &(String, ArrayRef)| {
            let value = array_value_to_string(values, group).unwrap_or_default();
            format!("{name}={value}")
        };
        let keys: Vec<_> = spec.group_keys.iter().map(key).collect();
        let mut fields: Vec<(_, Value)> =
            vec![("output", output.into()), ("group", group.into()), ("key", keys.join(", ").into())];
        fields.extend(rows.map(|rows| ("rows", Value::from(rows))));
        fields.extend(mark.map(|mark| ("split", Value::from(mark))));
        match place {
            Place::Whole => {}
            Place::Block(block) => fields.push(("block", u64::from(block).into())),
            Place::Bucket(bucket) => fields.push(("bucket", u64::from(bucket).into())),
        }
        fields
    });
}

impl Operator for Keeper {
    fn on_data(&mut self, _: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        match payload {
            Payload::State(state) if passes_on(self.place, self.route(state.group)) => self.pass_on(state, out)?,
            Payload::State(state) => self.shares.reduction.merge(state)?,
            Payload::Chunk { chunk, .. } => {
                for cells in chunk.strips() {
                    let columns: Vec<_> = chunk.columns.iter().map(|column| column.slice(cells.clone())).collect();
                    let selected = chunk.selected.as_ref().map(|selected| &selected[cells.clone()]);
                    self.shares.reduction.update(&Strip { chunk: &chunk, cells, selected, columns: &columns })?;
                }
            }
            _ => return Err(unexpected("state")),
        }
        if let Some(recorder) = out.recorder() {
            recorder.holds_state(self.state_bytes());
        }
        Ok(())
    }

    fn on_advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()> {
        let records = out.recorder().is_some();
        // The groups that are finished here, each with the rows of its result.
        let mut finished = BTreeMap::new();
        let holds = |group| !passes_on(self.place, route_of(&self.routes, group));
        let (states, absent) = self.shares.close(mark, out, holds)?;
        let closed = (states.len() + absent.len()) as u64;
        for state in states {
            let group = state.group;
            match self.route(group) {
                Route::Here => {
                    let part = self.shares.reduction.finish(state)?;
                    if records {
                        finished.insert(group as usize, part.rows());
                    }
                    out.send(To::Any { stage: self.encode }, self.output, Payload::Result(part))?;
                }
                Route::Merger { process, instance } => {
                    self.send_part(process, instance, Payload::State(state), out)?;
                }
            }
        }
        for group in absent {
            match self.route(group) {
                Route::Here => {
                    // A group that got no cell has no result, and closes too.
                    if records {
                        finished.insert(group as usize, Some(0));
                    }
                }
                Route::Merger { process, instance } => {
                    self.send_gathered(group, out)?;
                    let pieces = self.pieces.remove(&group).unwrap_or(0);
                    self.send_part(process, instance, Payload::EndOfPart { group, pieces }, out)?;
                }
            }
        }
        if let Some(recorder) = out.recorder() {
            // Also the groups whose part went to a merger, which counts each once more when it has all its parts.
            recorder.closed(self.output, closed);
            // All buckets of a group close at the same mark, so the first keeper speaks for the others.
            if !matches!(self.place, Place::Bucket(1..)) {
                recorder.no_longer_open(closed);
            }
            recorder.holds_state(self.state_bytes());
            // The event says that a result was made, so for those groups it is the merger's to record.
            for (group, rows) in finished {
                record_closed(recorder, self.output, &self.spec, self.place, group, rows, Some(mark));
            }
        }
        Ok(())
    }
}

/// The home of some groups of one output in one place, in a run on several processes: the part of a group that
/// arrives last finishes it.
///
/// It keeps a group after `on_data` has returned and no advance sends the group on, which the first rule of
/// [`nautilus_core::operator`] allows only here. Two things make it safe:
///
/// - The part that arrives last sends the result on in the same call, so the result has the ticket of that part.
/// - At the last mark no part can be on its way any more, so what a group lacks then will never come. Nothing is
///   made of the parts that did.
///
/// The parts give back their leases when they are merged, and a result carries none: what a merger holds is among the
/// fixed bytes of its process.
struct Merger {
    output: usize,
    /// Of the output, for messages.
    name: String,
    reduction: Box<dyn Reduction>,
    spec: Arc<ReductionSpec>,
    place: Place,
    /// Per group, the parts that are not complete; 0 for a group whose home is not here.
    left: Vec<u32>,
    /// Of each open group of a bucket, how many more states have arrived than the complete parts have. It is below 0
    /// while some are on their way.
    pieces: BTreeMap<u32, i64>,
    /// The number of the encode stage.
    encode: usize,
    /// The last mark.
    end: Rank,
}

impl Merger {
    /// What a message calls this instance.
    fn named(&self) -> String {
        match self.place {
            Place::Whole => format!("the merger of {}", self.name),
            Place::Block(block) => format!("the merger of {}, block {block}", self.name),
            Place::Bucket(bucket) => format!("the merger of {}, bucket {bucket}", self.name),
        }
    }
}

impl Operator for Merger {
    fn on_data(&mut self, _: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        // How many parts are complete with this, and by how much the number of pieces that are awaited changes.
        let is_bucket = matches!(self.place, Place::Bucket(_));
        let (group, ends, pieces) = match &payload {
            Payload::State(state) => (state.group, !is_bucket as u32, is_bucket as i64),
            Payload::EndOfPart { group, pieces } => (*group, 1, -i64::from(*pieces)),
            _ => return Err(unexpected("merge")),
        };
        // Before the state is merged: one that is not waited for would stay here, where nothing takes it out.
        let before = self.pieces.get(&group).copied().unwrap_or(0);
        let is_open = |left: &&mut u32| **left > 0 || (ends == 0 && before < 0);
        let Some(left) = self.left.get_mut(group as usize).filter(is_open) else {
            let named = self.named();
            return Err(Error::internal(format!("{named} got a part of group {group}, of which it waits for none")));
        };
        *left -= ends;
        let pieces = before + pieces;
        let is_last = *left == 0 && pieces == 0;
        match pieces {
            0 => self.pieces.remove(&group),
            _ => self.pieces.insert(group, pieces),
        };
        if let Payload::State(state) = payload {
            self.reduction.merge(state)?;
        }
        if is_last {
            let mut rows = Some(0);
            // Nothing is held if every part was a `EndOfPart`: no process saw a cell, and the group has no result.
            if let Some(state) = self.reduction.take(group) {
                let part = self.reduction.finish(state)?;
                rows = part.rows();
                out.send(To::Any { stage: self.encode }, self.output, Payload::Result(part))?;
            }
            if let Some(recorder) = out.recorder() {
                recorder.closed(self.output, 1);
                record_closed(recorder, self.output, &self.spec, self.place, group as usize, rows, None);
            }
        }
        if let Some(recorder) = out.recorder() {
            recorder.holds_state(self.reduction.state_bytes());
        }
        Ok(())
    }

    fn on_advance(&mut self, mark: Rank, _: &dyn Out) -> Result<()> {
        // The marks before the last are those of this process's own splits and say nothing about the other parts.
        if mark < self.end {
            return Ok(());
        }
        if let Some((group, pieces)) = self.pieces.iter().find(|(_, pieces)| **pieces < 0) {
            let named = self.named();
            return Err(Error::internal(format!("{named} lacks {} pieces of group {group}", -pieces)));
        }
        match self.left.iter().enumerate().find(|(_, left)| **left > 0) {
            None => Ok(()),
            Some((group, left)) => Err(Error::internal(format!(
                "{} lacks {left} of the parts of group {group}, and every process has sent its parts",
                self.named()
            ))),
        }
    }
}

/// Has every output's encoder, so that any thread can compress any part.
struct Encode {
    encoders: Vec<Box<dyn Encoder>>,
    after: After,
}

/// Where a part goes when it is compressed.
#[derive(Clone, Copy)]
enum After {
    /// To the sink of its output, in the stage of this number.
    Sink(usize),
    /// To process 0, because this one has no sinks: to its encode stage, which has this number there too and stores
    /// the part for its sink.
    Away(usize),
}

impl After {
    /// Sends on what an encoder has made of a part, for whose cells `lease` was paid.
    fn send(self, output: usize, encoded: Payload, lease: Lease, out: &dyn Out) -> Result<()> {
        match self {
            After::Sink(stage) => out.send(To::Instance { stage, instance: output }, output, encoded),
            After::Away(stage) => out.send_away(0, To::Any { stage }, output, encoded, lease),
        }
    }
}

impl Operator for Encode {
    fn on_data(&mut self, output: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        // The number may come from another process.
        let Some(encoder) = self.encoders.get_mut(output) else {
            return Err(Error::internal(format!("the encode stage got a part of output {output}, which has none")));
        };
        match (payload, self.after) {
            (Payload::Result(ResultPart { data: ResultData::Tables(mut tables), lease }), after) => {
                while let Some(table) = tables.next()? {
                    let part = ResultPart { data: ResultData::Table(table), lease: Lease::none() };
                    let encoded = Payload::Encoded(encoder.encode(part)?);
                    // `lease` is for the next table, and this one may still be in line for process 0 when that is made.
                    let waits = if let After::Away(_) = after { encoded.bytes() } else { 0 };
                    after.send(output, encoded, out.owe(waits), out)?;
                }
                drop(lease);
                Ok(())
            }
            (Payload::Result(mut part), after) => {
                // The encoder drops the lease of the part it gets. This one has to last longer: the compressed bytes
                // stay in this process until they are written, or until process 0 has taken them in.
                let lease = std::mem::replace(&mut part.lease, Lease::none());
                after.send(output, Payload::Encoded(encoder.encode(part)?), lease, out)
            }
            // What a process without sinks has compressed.
            (Payload::Encoded(part), after @ After::Sink(_)) => {
                after.send(output, Payload::Encoded(encoder.store(part)?), Lease::none(), out)
            }
            _ => Err(unexpected("encode")),
        }
    }

    fn on_advance(&mut self, _: Rank, _: &dyn Out) -> Result<()> {
        Ok(())
    }
}

/// Hands parts to the sink and commits it at the last mark.
struct Write {
    output: usize,
    name: String,
    sink: Box<dyn Sink>,
    end: Rank,
    /// What the encoders and the sink have written so far.
    rows: u64,
    bytes: u64,
    /// The part of `bytes` that the sink itself has written.
    by_sink: u64,
}

impl Write {
    /// Does `work`, and adds what it brings: these rows, the bytes that an encoder has written, and those that the sink has
    /// written since the last call, or since it was opened.
    fn count(
        &mut self,
        rows: u64,
        encoded: u64,
        out: &dyn Out,
        work: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        work(self)?;
        let before = std::mem::replace(&mut self.by_sink, self.sink.bytes_written());
        let bytes = encoded + self.by_sink - before;
        self.rows += rows;
        self.bytes += bytes;
        if let Some(recorder) = out.recorder() {
            recorder.outputs[self.output].rows_written.add(rows);
            recorder.outputs[self.output].bytes_written.add(bytes);
        }
        Ok(())
    }
}

impl Operator for Write {
    fn on_data(&mut self, _: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        let rows = payload.rows();
        let Payload::Encoded(part) = payload else { return Err(unexpected("sink")) };
        let encoded = if let Encoded::Written { bytes, .. } = &part { *bytes } else { 0 };
        self.count(rows, encoded, out, |of| of.sink.add(part))
    }

    fn on_advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()> {
        if mark < self.end {
            return Ok(());
        }
        self.count(0, 0, out, |of| {
            if let Some(table) = of.sink.commit()? {
                out.publish(of.output, table);
            }
            Ok(())
        })?;
        if let Some(recorder) = out.recorder() {
            recorder.event(Tier::Counters, "output.committed", || {
                vec![
                    ("output", self.output.into()),
                    ("name", (*self.name).into()),
                    ("rows", self.rows.into()),
                    ("bytes", self.bytes.into()),
                ]
            });
        }
        Ok(())
    }
}

fn unexpected(stage: &str) -> Error {
    Error::internal(format!("the {stage} stage got a payload of another stage"))
}
