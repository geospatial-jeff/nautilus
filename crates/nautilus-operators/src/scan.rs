//! Scan operator: decodes blocks, evaluates expressions, and folds small state or batches chunks for block owners.

use nautilus_core::{
    Chunk, Column, Decoder, Operator, Out, Payload, Program, Rank, Result, STRIP_CELLS, Shape, Strip, To, Values,
};

use crate::state::Shares;
use crate::{STATE, unexpected};

/// What the scan does with the cells of one output. The number is the first instance of the output in the state stage.
pub(crate) enum Use {
    /// Folds them here. The keeper that adds up what all instances of the scan have folded is that instance.
    Fold(Shares, usize),
    /// Collects the cells of a chunk and sends them to the owner, which is that instance plus the block.
    PassOn(Pixels, usize),
}

/// Decodes a block, evaluates the expressions of all outputs, and folds or passes on their cells.
pub(crate) struct Scan {
    pub(crate) decoder: Box<dyn Decoder>,
    pub(crate) program: Box<dyn Program>,
    pub(crate) uses: Vec<Use>,
    /// Per output, what its filter has kept of the block in work.
    pub(crate) kept: Vec<u64>,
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
pub(crate) struct Pixels {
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
        // (see the crate docs).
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
