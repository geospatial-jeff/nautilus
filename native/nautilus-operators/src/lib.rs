// Owner: package 4 (operators and contracts).
//! Turns a physical plan into the instances of the four stages: scan, state, encode and sink.
//!
//! The operators here only pass things on. What a cell means is known to the program and the reductions, what a file
//! looks like to the source and the sinks, and what a thread does next to the runtime. What is left is who gets what,
//! and one duty that is easy to break:
//!
//! **Every byte that [`state_costs`] lists is leased exactly once.** The reader pays for the state of a group in every
//! place where it can be, before anybody knows whether a cell will get there. So when a group closes, each place
//! leases its share even if it holds nothing ([`Shares::close`]). A share that nobody leases is never given back, and
//! the run fails.

mod collect;

use std::collections::BTreeSet;
use std::sync::Arc;

use arrow::array::RecordBatch;
use nautilus_core::physical::{HeldBy, NEVER, PhysicalOutput, Place, StateCost};
use nautilus_core::{
    Chunk, Column, Decoder, Encoded, Encoder, Error, Operator, Out, Payload, Program, Rank, Reduction, Result,
    STRIP_CELLS, Shape, Sink, Source, Split, Stage, State, Strip, To, ValueType, Values, Wanted,
};

pub use collect::Collect;

const STATE: usize = 1;
const ENCODE: usize = 2;
const SINK: usize = 3;

/// The state that the reader has to pay for, given the splits in rank order.
pub fn state_costs(outputs: &[PhysicalOutput], splits: &[Split], instances: usize) -> Result<Vec<StateCost>> {
    let mut costs = vec![];
    for output in outputs {
        let spec = &output.reduction;
        // One copy per instance of the scan, and the merger's.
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
/// state stage follow this order.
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

/// Builds all instances. The sinks must be open. `splits` is the number of splits, which is the last mark.
pub fn stages(
    source: &Arc<dyn Source>,
    wanted: &Wanted,
    outputs: Vec<PhysicalOutput>,
    instances: usize,
    splits: usize,
) -> Result<Vec<Stage>> {
    let mut columns = vec![];
    for name in &wanted.columns {
        let column = source.schema().column(name).and_then(|c| ValueType::from_arrow(&c.data_type));
        let value_type = column.ok_or_else(|| Error::invalid(format!("{name} is no column of cells")))?;
        columns.push((name.clone(), value_type));
    }
    let expressions: Vec<_> = outputs.iter().map(|output| output.columns.clone()).collect();

    // The state stage has the owners or the merger of the first output, then those of the second, and so on.
    let mut keepers: Vec<Box<dyn Operator>> = vec![];
    let mut first = vec![];
    for (number, output) in outputs.iter().enumerate() {
        first.push(keepers.len());
        for (place, closes) in places(&output.held) {
            keepers.push(Box::new(Keeper { output: number, shares: Shares::new(output, place, closes)? }));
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
        }))
    };
    let encode = |_| -> Result<Box<dyn Operator>> {
        Ok(Box::new(Encode(outputs.iter().map(|output| output.sink.encoder()).collect::<Result<_>>()?)))
    };
    let stage = |name, keyed, instances| Stage { name, keyed, instances };
    let scans = stage("scan", false, (0..instances).map(scan).collect::<Result<_>>()?);
    let encoders = stage("encode", false, (0..instances).map(encode).collect::<Result<_>>()?);
    let end = splits as Rank;
    let sinks = outputs.into_iter().enumerate();
    let sinks = sinks.map(|(output, planned)| {
        let no_rows = planned.reduction.table_schema().map(RecordBatch::new_empty);
        Box::new(Write { output, sink: planned.sink, no_rows, end }) as _
    });
    let sinks = sinks.collect();
    Ok(vec![scans, stage("state", true, keepers), encoders, stage("sink", true, sinks)])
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

    /// Takes out the groups that close, each with its lease, and gives back the shares of those that are not here.
    fn close(&mut self, mark: Rank, out: &dyn Out) -> Result<Vec<State>> {
        let closing = self.closes.iter().filter(|rank| (self.passed + 1..=mark).contains(rank)).count() as u64;
        self.passed = mark;
        let mut states = self.reduction.close(mark)?;
        let absent = closing.checked_sub(states.len() as u64);
        let absent = absent.ok_or_else(|| Error::internal("a group got cells after it had closed"))?;
        for state in &mut states {
            state.lease = out.lease(self.bytes);
        }
        drop(out.lease(self.bytes * absent));
        Ok(states)
    }
}

/// What the scan does with the cells of one output. The number is the first instance of the output in the state stage.
enum Use {
    /// Folds them here. The merger is that instance.
    Fold(Shares, usize),
    /// Collects the cells of a chunk and sends them to the owner, which is that instance plus the block.
    PassOn(Pixels, usize),
}

/// Decodes a split, evaluates the expressions of all outputs, and folds or passes on their cells.
struct Scan {
    decoder: Box<dyn Decoder>,
    program: Box<dyn Program>,
    uses: Vec<Use>,
}

impl Operator for Scan {
    fn on_data(&mut self, _: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        let Payload::Split(fetched) = payload else { return Err(unexpected("scan")) };
        let Scan { decoder, program, uses } = self;
        decoder.decode(&fetched.split, &fetched.bytes, &mut |chunk| {
            program.run(chunk, &mut |output, strip| match &mut uses[output] {
                Use::Fold(shares, _) => shares.reduction.update(strip),
                Use::PassOn(pixels, first) => {
                    let to = To::Instance { stage: STATE, instance: *first + chunk.block as usize };
                    pixels.add(strip).map_or(Ok(()), |piece| out.send(to, output, Payload::Chunk(piece)))
                }
            })
        })
    }

    fn on_advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()> {
        for (output, of) in self.uses.iter_mut().enumerate() {
            if let Use::Fold(shares, merger) = of {
                for state in shares.close(mark, out)? {
                    out.send(To::Instance { stage: STATE, instance: *merger }, output, Payload::State(state))?;
                }
            }
        }
        Ok(())
    }
}

/// The most cells of a piece that goes to an owner. No column of a piece reaches 1 MiB, from which on the allocator
/// gives freed memory back and maps it anew each time: with whole tiles the season took 4% more thread time.
const PIECE_CELLS: usize = 64 * STRIP_CELLS;

/// Strips put together to a piece of a chunk. The filter and the mask of every column stay apart, because only the
/// reduction knows which cells its aggregates count.
#[derive(Default)]
struct Pixels {
    selected: Option<Vec<u8>>,
    columns: Vec<(Values<'static>, Option<Vec<u8>>)>,
}

impl Pixels {
    /// Takes in the next strip of a chunk, and returns the piece that it completes.
    fn add(&mut self, strip: &Strip<'_>) -> Option<Chunk<'static>> {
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
        add(&mut self.selected, strip.selected);
        for ((values, valid), column) in self.columns.iter_mut().zip(strip.columns) {
            values.extend(&column.values);
            add(valid, column.valid.as_deref());
        }
        if strip.cells.end < from + cells {
            return None;
        }

        let Pixels { mut selected, mut columns } = std::mem::take(self);
        let mut shape = of.shape;
        shape[along] = (cells / step) as u32;
        // Clouds cover whole pieces: the filter drops every cell of a quarter of the season's. One cell of such a piece
        // still goes to the owner. If none did, a block that is dropped whole would be absent from the result, where
        // it has to be there with counts of 0.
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
        Some(Chunk {
            item: of.item,
            block: of.block,
            offset: of.shape.place(from).plus(&of.offset),
            shape,
            selected: selected.map(Into::into),
            columns: columns.into_iter().map(whole).collect(),
        })
    }
}

/// The owner of a block, or the merger of what the scan has folded: both hold state until its group closes.
struct Keeper {
    output: usize,
    shares: Shares,
}

impl Operator for Keeper {
    fn on_data(&mut self, _: usize, payload: Payload, _: &dyn Out) -> Result<()> {
        let chunk = match payload {
            Payload::State(state) => return self.shares.reduction.merge(state),
            Payload::Chunk(chunk) => chunk,
            _ => return Err(unexpected("state")),
        };
        for cells in chunk.strips() {
            let columns: Vec<_> = chunk.columns.iter().map(|column| column.slice(cells.clone())).collect();
            let selected = chunk.selected.as_ref().map(|selected| &selected[cells.clone()]);
            self.shares.reduction.update(&Strip { chunk: &chunk, cells, selected, columns: &columns })?;
        }
        Ok(())
    }

    fn on_advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()> {
        for state in self.shares.close(mark, out)? {
            let part = self.shares.reduction.finish(state)?;
            out.send(To::Any { stage: ENCODE }, self.output, Payload::Result(part))?;
        }
        Ok(())
    }
}

/// Has every output's encoder, so that any thread can compress any part.
struct Encode(Vec<Box<dyn Encoder>>);

impl Operator for Encode {
    fn on_data(&mut self, output: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        let Payload::Result(part) = payload else { return Err(unexpected("encode")) };
        let encoded = self.0[output].encode(part)?;
        out.send(To::Instance { stage: SINK, instance: output }, output, Payload::Encoded(encoded))
    }

    fn on_advance(&mut self, _: Rank, _: &dyn Out) -> Result<()> {
        Ok(())
    }
}

/// Hands parts to the sink and commits it at the last mark.
struct Write {
    output: usize,
    sink: Box<dyn Sink>,
    /// For a table until its first part arrives. It carries the columns of a result without rows to the sink.
    no_rows: Option<RecordBatch>,
    end: Rank,
}

impl Operator for Write {
    fn on_data(&mut self, _: usize, payload: Payload, _: &dyn Out) -> Result<()> {
        let Payload::Encoded(part) = payload else { return Err(unexpected("sink")) };
        self.no_rows = None;
        self.sink.add(part)
    }

    fn on_advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()> {
        if mark < self.end {
            return Ok(());
        }
        if let Some(no_rows) = self.no_rows.take() {
            self.sink.add(Encoded::Table(no_rows))?;
        }
        if let Some(table) = self.sink.commit()? {
            out.publish(self.output, table);
        }
        Ok(())
    }
}

fn unexpected(stage: &str) -> Error {
    Error::internal(format!("the {stage} stage got a payload of another stage"))
}
