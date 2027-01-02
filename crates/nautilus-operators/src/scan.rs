//! Scan operator: decodes blocks, evaluates expressions, and folds small state, batches chunks for block owners,
//! or streams ungrouped outputs directly to encode.

use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Array, RecordBatch, UInt32Array};
use arrow::compute::take;
use arrow::datatypes::SchemaRef;
use nautilus_core::physical::{KeyLayout, StreamColumn, StreamOutput};
use nautilus_core::{
    BlockGrid, BlockId, Chunk, Column, Decoder, Lease, Operator, Out, Payload, Program, Rank, Result, ResultData,
    ResultPart, STRIP_CELLS, Shape, Strip, To, ValueType, Values,
};

use crate::state::Shares;
use crate::{STATE, unexpected};

/// What the scan does with the cells of one output. The number is the target stage instance (or encode stage for
/// streaming outputs).
pub(crate) enum Use {
    /// Folds them here. The keeper that adds up what all instances of the scan have folded is that instance.
    Fold(Shares, usize),
    /// Collects the cells of a chunk and sends them to the owner, which is that instance plus the block.
    PassOn(Pixels, usize),
    /// Streams filtered/projected outputs directly to the encode stage without state.
    Stream(StreamEmitter, usize),
}

/// Decodes a block, evaluates the expressions of all outputs, and folds, passes on, or streams their cells.
pub(crate) struct Scan {
    pub(crate) grid: Arc<BlockGrid>,
    pub(crate) decoder: Box<dyn Decoder>,
    pub(crate) program: Box<dyn Program>,
    pub(crate) uses: Vec<Use>,
    /// Per output, what its filter has kept of the block in work.
    pub(crate) kept: Vec<u64>,
}

impl Operator for Scan {
    fn on_data(&mut self, _: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        let Payload::Block(fetched) = payload else { return Err(unexpected("scan")) };
        let Scan { grid, decoder, program, uses, kept } = self;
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
                    Use::Stream(emitter, encode) => {
                        if let Some(part) = emitter.add(strip)? {
                            out.send(To::Any { stage: *encode }, output, Payload::Result(part))?;
                        }
                        Ok(())
                    }
                }
            })
        });
        // Also after an error: the record of a failed run says how far it came.
        if let Some(recorder) = recorder {
            let scanned = if decoded.is_ok() {
                grid.shape(fetched.split.item, fetched.split.blocks[fetched.index]).cells() as u64
            } else {
                cells
            };
            recorder.rows_in.add(scanned);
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

/// Emits ungrouped streaming results directly from `Scan` to `Encode`.
pub(crate) enum StreamEmitter {
    Table {
        schema: SchemaRef,
        columns: Vec<StreamColumn>,
        grid: Arc<BlockGrid>,
        /// Accumulated kept cell offsets within the current chunk.
        offsets: Vec<usize>,
        /// Accumulated values/validity for each `StreamColumn::Cell` in `columns` order.
        cells: Vec<(Values<'static>, Option<Vec<u8>>)>,
    },
    Block {
        grid: Arc<BlockGrid>,
        types: Vec<ValueType>,
        /// In-progress block buffer: `(item, block, shape, columns, filled_cells)`.
        current: Option<BlockBuffer>,
    },
}

pub(crate) struct BlockBuffer {
    item: u32,
    block: BlockId,
    shape: Shape,
    columns: Vec<(Values<'static>, Option<Vec<u8>>)>,
    filled: usize,
}

impl StreamEmitter {
    pub(crate) fn new(spec: StreamOutput) -> Self {
        match spec {
            StreamOutput::Table { schema, columns, grid } => {
                let cells = columns
                    .iter()
                    .filter_map(|col| match col {
                        StreamColumn::Cell { value_type, .. } => Some((Values::with_capacity(*value_type, 0), None)),
                        _ => None,
                    })
                    .collect();
                StreamEmitter::Table { schema, columns, grid, offsets: Vec::new(), cells }
            }
            StreamOutput::Block { grid, types } => StreamEmitter::Block { grid, types, current: None },
        }
    }

    fn add(&mut self, strip: &Strip<'_>) -> Result<Option<ResultPart>> {
        match self {
            StreamEmitter::Table { schema, columns, grid, offsets, cells } => {
                let chunk = strip.chunk;
                let mut cell_idx = 0;
                for col in columns.iter() {
                    if let StreamColumn::Cell { index, .. } = col {
                        let src = &strip.columns[*index];
                        let (dst_vals, dst_valid) = &mut cells[cell_idx];
                        append_filtered(dst_vals, dst_valid, src, strip.selected);
                        cell_idx += 1;
                    }
                }
                match strip.selected {
                    Some(sel) => {
                        for (i, &kept) in sel.iter().enumerate() {
                            if kept != 0 {
                                offsets.push(strip.cells.start + i);
                            }
                        }
                    }
                    None => offsets.extend(strip.cells.clone()),
                }
                if strip.cells.end < chunk.shape.cells() {
                    return Ok(None);
                }
                let kept_offsets = std::mem::take(offsets);
                let built_cells: Vec<_> = cells
                    .iter_mut()
                    .map(|(v, m)| {
                        let vt = v.value_type();
                        (std::mem::replace(v, Values::with_capacity(vt, 0)), m.take())
                    })
                    .collect();
                let rows = kept_offsets.len();
                if rows == 0 {
                    return Ok(None);
                }
                let origin = grid.origin(chunk.item, chunk.block);
                let mut cell_iter = built_cells.into_iter();
                let mut arrays: Vec<ArrayRef> = Vec::with_capacity(columns.len());
                for col in columns.iter() {
                    match col {
                        StreamColumn::Cell { .. } => {
                            let (vals, valid) = cell_iter.next().unwrap();
                            arrays.push(vals.into_arrow(valid.as_deref()));
                        }
                        StreamColumn::Item { values } => {
                            let idx = UInt32Array::from(vec![chunk.item; rows]);
                            arrays.push(take(values, &idx, None)?);
                        }
                        StreamColumn::Axis { dimension, values } => {
                            let dim = *dimension;
                            let idx = UInt32Array::from_iter_values(kept_offsets.iter().map(|&c| {
                                let p = chunk.shape.place(c).plus(&chunk.offset);
                                (origin[dim] + p[dim] as u64) as u32
                            }));
                            arrays.push(take(values, &idx, None)?);
                        }
                        StreamColumn::Dimension { dimension } => {
                            let dim = *dimension;
                            let vals = Int64Array::from_iter_values(kept_offsets.iter().map(|&c| {
                                let p = chunk.shape.place(c).plus(&chunk.offset);
                                (origin[dim] + p[dim] as u64) as i64
                            }));
                            arrays.push(Arc::new(vals));
                        }
                        StreamColumn::Raster(labels) => {
                            let dims = chunk.shape.len();
                            let idx = UInt32Array::from_iter(kept_offsets.iter().map(|&c| {
                                let p = chunk.shape.place(c).plus(&chunk.offset);
                                let row = (origin[dims - 2] + p[dims - 2] as u64) as usize;
                                let col = (origin[dims - 1] + p[dims - 1] as u64) as usize;
                                labels
                                    .runs(row, col..col + 1)
                                    .next()
                                    .map(|(_, _, g)| g)
                                    .filter(|&g| g != KeyLayout::MISSING)
                            }));
                            arrays.push(take(&labels.values, &idx, None)?);
                        }
                        StreamColumn::Extra { index } => {
                            let arr = &chunk.extra[*index];
                            if rows == chunk.shape.cells() {
                                arrays.push(arr.clone());
                            } else {
                                let idx = UInt32Array::from_iter_values(kept_offsets.iter().map(|&c| c as u32));
                                arrays.push(take(arr, &idx, None)?);
                            }
                        }
                    }
                }
                let batch = RecordBatch::try_new(schema.clone(), arrays)?;
                Ok(Some(ResultPart { data: ResultData::Table(batch), lease: Lease::none() }))
            }
            StreamEmitter::Block { grid, types, current } => {
                let chunk = strip.chunk;
                let full_shape = grid.shape(chunk.item, chunk.block);
                let total_cells = full_shape.cells();
                let buf = current.get_or_insert_with(|| BlockBuffer {
                    item: chunk.item,
                    block: chunk.block,
                    shape: full_shape,
                    columns: types.iter().map(|&vt| (Values::with_capacity(vt, total_cells), None)).collect(),
                    filled: 0,
                });
                let len = strip.cells.len();
                for ((dst_vals, dst_valid), src) in buf.columns.iter_mut().zip(strip.columns) {
                    dst_vals.extend(&src.values);
                    match (src.valid.as_deref(), strip.selected) {
                        (None, None) => {
                            if let Some(mask) = dst_valid {
                                mask.resize(mask.len() + len, 1);
                            }
                        }
                        (Some(v), None) => {
                            let mask = dst_valid.get_or_insert_with(|| vec![1; buf.filled]);
                            mask.extend_from_slice(v);
                        }
                        (None, Some(sel)) => {
                            let mask = dst_valid.get_or_insert_with(|| vec![1; buf.filled]);
                            mask.extend_from_slice(sel);
                        }
                        (Some(v), Some(sel)) => {
                            let mask = dst_valid.get_or_insert_with(|| vec![1; buf.filled]);
                            mask.extend(v.iter().zip(sel).map(|(a, b)| a & b));
                        }
                    }
                }
                buf.filled += len;
                if buf.filled < total_cells {
                    return Ok(None);
                }
                let done = current.take().unwrap();
                let dims = done.shape.len();
                let columns = done
                    .columns
                    .into_iter()
                    .map(|(vals, valid)| Column { valid: valid.map(Into::into), ..Column::dense(vals, dims) })
                    .collect();
                let flat_block =
                    if grid.item_axis.is_some() { done.item * grid.blocks() + done.block } else { done.block };
                Ok(Some(ResultPart {
                    data: ResultData::Block { group: 0, block: flat_block, shape: done.shape, columns },
                    lease: Lease::none(),
                }))
            }
        }
    }
}

/// Appends cells from `src` that pass `selected` into `(dst_vals, dst_valid)`.
pub(crate) fn append_filtered(
    dst_vals: &mut Values<'static>,
    dst_valid: &mut Option<Vec<u8>>,
    src: &Column<'_>,
    selected: Option<&[u8]>,
) {
    let prev_len = dst_vals.len();
    match selected {
        None => {
            dst_vals.extend(&src.values);
            match (&mut *dst_valid, src.valid.as_deref()) {
                (Some(mask), Some(v)) => mask.extend_from_slice(v),
                (Some(mask), None) => mask.resize(mask.len() + src.values.len(), 1),
                (None, Some(v)) => {
                    let mut mask = vec![1; prev_len];
                    mask.extend_from_slice(v);
                    *dst_valid = Some(mask);
                }
                (None, None) => {}
            }
        }
        Some(sel) => {
            let kept_count = sel.iter().filter(|&&k| k != 0).count();
            if kept_count == 0 {
                return;
            }
            if kept_count == sel.len() {
                return append_filtered(dst_vals, dst_valid, src, None);
            }
            macro_rules! push_kept {
                ($($variant:ident),*) => {
                    match (dst_vals, &src.values) {
                        $((Values::$variant(dst), Values::$variant(src_slice)) => {
                            let dst = dst.to_mut();
                            dst.reserve(kept_count);
                            for (&val, &k) in src_slice.iter().zip(sel) {
                                if k != 0 {
                                    dst.push(val);
                                }
                            }
                        })*
                        _ => unreachable!("mismatched column types in append_filtered"),
                    }
                };
            }
            push_kept!(Bool, Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Float32, Float64);
            match (&mut *dst_valid, src.valid.as_deref()) {
                (Some(mask), Some(v)) => {
                    mask.reserve(kept_count);
                    for (&val, &k) in v.iter().zip(sel) {
                        if k != 0 {
                            mask.push(val);
                        }
                    }
                }
                (Some(mask), None) => mask.resize(mask.len() + kept_count, 1),
                (None, Some(v)) => {
                    let mut mask = Vec::with_capacity(prev_len + kept_count);
                    mask.resize(prev_len, 1);
                    for (&val, &k) in v.iter().zip(sel) {
                        if k != 0 {
                            mask.push(val);
                        }
                    }
                    *dst_valid = Some(mask);
                }
                (None, None) => {}
            }
        }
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
            extra: vec![],
        };
        Some(Payload::Chunk { chunk, rows })
    }
}
