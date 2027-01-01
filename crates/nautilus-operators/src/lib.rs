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
//! ([`Payload::NoState`]). A part too few or one too many fails the run.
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

use arrow::array::{ArrayRef, RecordBatch};
use arrow::util::display::array_value_to_string;
use nautilus_core::physical::{
    HeldBy, MergerSpec, NEVER, PhysicalOutput, Place, ReductionSpec, Route, Share, StateCost,
};
use nautilus_core::telemetry::{InstanceRecorder, Tier, Value};
use nautilus_core::{
    Chunk, Column, Decoder, Encoded, Encoder, Error, Lease, Operator, Out, Payload, Program, Rank, Reduction, Result,
    STRIP_CELLS, Shape, Sink, Source, Split, Stage, State, Strip, To, ValueType, Values, Wanted,
};

pub use collect::Collect;

const STATE: usize = 1;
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
/// other process, whose sinks are not opened and only asked for [`Sink::encoder_elsewhere`].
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
        for (index, (place, closes)) in places(&output.held).enumerate() {
            keepers.push(Box::new(Keeper {
                output: number,
                shares: Shares::new(output, place, closes)?,
                spec: output.reduction.clone(),
                place,
                routes: share.map(|share| share.routes[number][index].clone()),
                process: share.map_or(0, |share| share.process),
                encode,
            }));
        }
    }
    let scan = |_| -> Result<Box<dyn Operator>> {
        let uses = outputs.iter().zip(&first).map(|(output, &first)| match &output.held {
            HeldBy::Scan { closes } => Ok(Use::Fold(Shares::new(output, Place::Whole, closes)?, first)),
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
            reduction: nautilus_reduce::build(&output.reduction, of.place, never)?,
            spec: output.reduction.clone(),
            place: of.place,
            left: of.parts.to_vec(),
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
            let no_rows = planned.reduction.table_schema().map(RecordBatch::new_empty);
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

/// A reduction in one place, with its share of what the reader pays for each group.
struct Shares {
    reduction: Box<dyn Reduction>,
    closes: Arc<[Rank]>,
    bytes: u64,
    /// The last mark.
    passed: Rank,
}

impl Shares {
    fn new(output: &PhysicalOutput, place: Place, closes: &Arc<[Rank]>) -> Result<Shares> {
        Ok(Shares {
            reduction: nautilus_reduce::build(&output.reduction, place, closes.clone())?,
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
    fn close(&mut self, mark: Rank, out: &dyn Out) -> Result<(Vec<State>, Vec<u32>)> {
        let closing: Vec<u32> = self.closing(mark).map(|group| group as u32).collect();
        self.passed = mark;
        let mut states = self.reduction.close(mark)?;
        let mut is_here = vec![false; closing.len()];
        for state in &mut states {
            // The reduction gives up everything that closes at or before the mark, so a state of a group that does
            // not close now is one that came after the group had closed.
            let at = closing.binary_search(&state.group);
            is_here[at.map_err(|_| Error::internal("a group got cells after it had closed"))?] = true;
            state.lease = out.lease(self.bytes);
        }
        let absent = closing.into_iter().zip(is_here).filter(|(_, is_here)| !is_here).map(|(group, _)| group);
        let absent: Vec<u32> = absent.collect();
        drop(out.lease(self.bytes * absent.len() as u64));
        Ok((states, absent))
    }
}

/// What the scan does with the cells of one output. The number is the first instance of the output in the state stage.
enum Use {
    /// Folds them here. The keeper that adds up what all instances of the scan have folded is that instance.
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
                    Use::Fold(shares, _) => shares.reduction.update(strip),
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
            if let Use::Fold(shares, keeper) = of {
                for state in shares.close(mark, out)?.0 {
                    out.send(To::Instance { stage: STATE, instance: *keeper }, output, Payload::State(state))?;
                }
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

/// The owner of a block, or the keeper that adds up what the instances of the scan have folded: both hold state until
/// its group closes.
struct Keeper {
    output: usize,
    shares: Shares,
    spec: Arc<ReductionSpec>,
    place: Place,
    /// Per group, where it goes when it closes. `None` in a run on one process, where every group is finished here.
    routes: Option<Arc<[Route]>>,
    /// This process.
    process: usize,
    /// The number of the encode stage.
    encode: usize,
}

impl Keeper {
    fn route(&self, group: u32) -> Route {
        self.routes.as_ref().map_or(Route::Here, |routes| routes[group as usize])
    }

    /// Sends this process's part of a group to the group's merger: a [`Payload::State`], or a [`Payload::NoState`].
    fn send_part(&self, process: u32, instance: u32, mut part: Payload, out: &dyn Out) -> Result<()> {
        let to = To::Instance { stage: MERGE, instance: instance as usize };
        if process as usize == self.process {
            // With its lease, which the merger drops when it has merged the state.
            return out.send(to, self.output, part);
        }
        // A lease gives its bytes back to the process that made it, so it cannot go with the state.
        let lease = match &mut part {
            Payload::State(state) => std::mem::replace(&mut state.lease, Lease::none()),
            _ => Lease::none(),
        };
        out.send_away(process as usize, to, self.output, part, lease)
    }
}

/// Records the event `group.closed` for a group whose result has `rows` rows. `mark` is the mark at which it closed;
/// a merger has none, because the last part closes its group and no mark.
fn record_closed(
    recorder: &InstanceRecorder,
    output: usize,
    spec: &ReductionSpec,
    place: Place,
    group: usize,
    rows: u64,
    mark: Option<Rank>,
) {
    recorder.event(Tier::CountersPlusEvents, "group.closed", || {
        let key = |(name, values): &(String, ArrayRef)| {
            let value = array_value_to_string(values, group).unwrap_or_default();
            format!("{name}={value}")
        };
        let keys: Vec<_> = spec.group_keys.iter().map(key).collect();
        let mut fields: Vec<(_, Value)> = vec![
            ("output", output.into()),
            ("group", group.into()),
            ("key", keys.join(", ").into()),
            ("rows", rows.into()),
        ];
        fields.extend(mark.map(|mark| ("split", Value::from(mark))));
        if let Place::Block(block) = place {
            fields.push(("block", (block as u64).into()));
        }
        fields
    });
}

impl Operator for Keeper {
    fn on_data(&mut self, _: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        match payload {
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
            recorder.holds_state(self.shares.reduction.state_bytes());
        }
        Ok(())
    }

    fn on_advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()> {
        let records = out.recorder().is_some();
        // The groups that are finished here, each with the rows of its result.
        let mut finished = BTreeMap::new();
        let (states, absent) = self.shares.close(mark, out)?;
        let closed = (states.len() + absent.len()) as u64;
        for state in states {
            let group = state.group;
            match self.route(group) {
                Route::Here => {
                    let part = Payload::Result(self.shares.reduction.finish(state)?);
                    if records {
                        finished.insert(group as usize, part.rows());
                    }
                    out.send(To::Any { stage: self.encode }, self.output, part)?;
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
                        finished.insert(group as usize, 0);
                    }
                }
                Route::Merger { process, instance } => {
                    self.send_part(process, instance, Payload::NoState { group }, out)?;
                }
            }
        }
        if let Some(recorder) = out.recorder() {
            // Also the groups whose part went to a merger, which counts each once more when it has all its parts.
            recorder.closed(self.output, closed);
            recorder.holds_state(self.shares.reduction.state_bytes());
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
    /// Per group, the parts that have not arrived; 0 for a group whose home is not here.
    left: Vec<u32>,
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
        }
    }
}

impl Operator for Merger {
    fn on_data(&mut self, _: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        let group = match &payload {
            Payload::State(state) => state.group,
            Payload::NoState { group } => *group,
            _ => return Err(unexpected("merge")),
        };
        // Before the state is merged: one that is not waited for would stay here, where nothing takes it out.
        let Some(left) = self.left.get_mut(group as usize).filter(|left| **left > 0) else {
            let named = self.named();
            return Err(Error::internal(format!("{named} got a part of group {group}, of which it waits for none")));
        };
        *left -= 1;
        let is_last = *left == 0;
        if let Payload::State(state) = payload {
            self.reduction.merge(state)?;
        }
        if is_last {
            let mut rows = 0;
            // Nothing is held if every part was a `NoState`: no process saw a cell, and the group has no result.
            if let Some(state) = self.reduction.take(group) {
                let part = Payload::Result(self.reduction.finish(state)?);
                rows = part.rows();
                out.send(To::Any { stage: self.encode }, self.output, part)?;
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

impl Operator for Encode {
    fn on_data(&mut self, output: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        // The number may come from another process.
        let Some(encoder) = self.encoders.get_mut(output) else {
            return Err(Error::internal(format!("the encode stage got a part of output {output}, which has none")));
        };
        let (sink, encoded) = match (self.after, payload) {
            (After::Sink(sink), Payload::Result(part)) => (sink, encoder.encode(part)?),
            // What a process without sinks has compressed.
            (After::Sink(sink), Payload::Encoded(part)) => (sink, encoder.store(part)?),
            (After::Away(encode), Payload::Result(mut part)) => {
                // The encoder drops the lease of the part it gets. This one has to last longer: the compressed bytes
                // stay in this process until process 0 has taken them in.
                let lease = std::mem::replace(&mut part.lease, Lease::none());
                let encoded = Payload::Encoded(encoder.encode(part)?);
                return out.send_away(0, To::Any { stage: encode }, output, encoded, lease);
            }
            _ => return Err(unexpected("encode")),
        };
        out.send(To::Instance { stage: sink, instance: output }, output, Payload::Encoded(encoded))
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
    /// For a table until its first part arrives. It carries the columns of a result without rows to the sink.
    no_rows: Option<RecordBatch>,
    end: Rank,
    /// What the encoders and the sink have written so far.
    rows: u64,
    bytes: u64,
}

impl Write {
    /// Adds a part and what it brings, and what the sink has written because of `work`.
    fn count(
        &mut self,
        rows: u64,
        encoded: u64,
        out: &dyn Out,
        work: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let before = self.sink.bytes_written();
        work(self)?;
        let bytes = encoded + self.sink.bytes_written() - before;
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
        self.no_rows = None;
        let encoded = if let Encoded::Written { bytes, .. } = &part { *bytes } else { 0 };
        self.count(rows, encoded, out, |of| of.sink.add(part))
    }

    fn on_advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()> {
        if mark < self.end {
            return Ok(());
        }
        self.count(0, 0, out, |of| {
            if let Some(no_rows) = of.no_rows.take() {
                of.sink.add(Encoded::Table(no_rows))?;
            }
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
