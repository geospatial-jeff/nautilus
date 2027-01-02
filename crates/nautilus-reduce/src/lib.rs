// Owner: package 8 (reductions).
//! The state layouts of `group_by`, and the loops that fold strips into them.
//!
//! The state of one group is a set of *parts*, such as a sum and a count, each an array with one entry per *slot*. A
//! slot is what the key that varies within a split selects: a cell of a block, a place along an axis, a label, a value
//! of a narrow range. Which slots a strip touches is worked out once per strip ([`Slots`]), and the parts are then
//! folded one after the other ([`kernels`]). That is why the layouts do not multiply with the aggregates.
//!
//! What must hold here:
//!
//! - [`state_bytes`] is what the reader pays, so no layout may allocate more for a group than it says.
//! - A dropped cell, a missing key and a missing value are three things. The first two are no row; the third is a row
//!   that the aggregates of its column skip. So the filter and the key make one mask for all parts, and each column
//!   adds its own.
//! - Aggregates of one column share what tells a missing result from the value 0: their count, or a flag if nobody
//!   counts.
//! - A sum, a count or the result of a cast that does not fit its type is an error, never a wrapped number.
//!
//! Not built: more than one key that varies within a split, except the cell's place along all dimensions together.

mod hash;
mod kernels;

use std::sync::Arc;

use arrow::array::{ArrayRef, RecordBatch, UInt32Array};
use arrow::compute::take;
use arrow::datatypes::SchemaRef;
use nautilus_core::physical::{Aggregate, Function, KeyLayout, Place, ReductionSpec};
use nautilus_core::{
    BlockId, Column, Error, Lease, Rank, Reduction, Result, ResultData, ResultPart, Shape, State, Strip, ValueType,
    Values,
};

use kernels::{Kept, Run, Slots};

/// The type of an aggregate without a cast. `value` is the type of its column, and `None` for a count of rows; the
/// other functions need a column.
///
/// A sum of floats and every mean are float64. A sum of signed integers is int64, one of unsigned integers and bools
/// uint64, as in pyarrow. A count is int64, and the smallest and largest value have the type of the column.
///
/// [`Aggregate::result`] may be any other type of number. A count is then held in that type; everything else is cast
/// when it is finished, which cuts off fractions.
pub fn result_type(function: Function, value: Option<ValueType>) -> Result<ValueType> {
    use ValueType::*;
    match (function, value) {
        (Function::Count, _) => Ok(Int64),
        (_, None) => Err(Error::invalid("only a count needs no column")),
        (Function::Mean | Function::Var | Function::VarPop | Function::Std | Function::StdPop, _)
        | (Function::Sum, Some(Float32 | Float64)) => Ok(Float64),
        (Function::Sum, Some(Int8 | Int16 | Int32 | Int64)) => Ok(Int64),
        (Function::Sum, Some(Bool | UInt8 | UInt16 | UInt32 | UInt64)) => Ok(UInt64),
        (Function::Min | Function::Max, Some(value)) => Ok(value),
        (Function::Any | Function::All, Some(Bool)) => Ok(Bool),
        (Function::Any | Function::All, Some(other)) => Err(Error::invalid(format!(
            "{} of {}; it needs a bool",
            format!("{function:?}").to_lowercase(),
            other.name()
        ))),
    }
}

/// Minimum slot count at which sparse `State` compaction is considered. Below this, dense arrays are already a few KiB.
const SPARSE_MIN_SLOTS: usize = 256;

/// Builds the reduction for one place. `closes` are the closing ranks of the groups there.
pub fn build(spec: &Arc<ReductionSpec>, place: Place, closes: Arc<[Rank]>) -> Result<Box<dyn Reduction>> {
    if closes.len() != spec.groups as usize {
        return Err(Error::internal(format!(
            "reduction has {} closing ranks for {} groups",
            closes.len(),
            spec.groups
        )));
    }
    let layout = Layout::new(spec, place)?;
    if place == Place::Whole && hash::should_use_hash(spec) {
        return Ok(Box::new(hash::HashFold::new(spec.clone(), layout, closes)?));
    }
    let groups = (0..spec.groups).map(|_| None).collect();
    let buffers = Buffers::default();
    Ok(Box::new(Fold { spec: spec.clone(), layout, closes, groups, open: 0, buffers }))
}

/// Bytes that one group takes at a place, from its first strip until its result is written: its state, and for a
/// block the masks, copies and casts that `finish` makes of it. The rows that `finish` makes for a table are not
/// counted.
///
/// This is where a plan is refused that this crate cannot reduce, for its keys, its types or its casts.
pub fn state_bytes(spec: &ReductionSpec, place: Place) -> Result<u64> {
    let layout = Layout::new(spec, place)?;
    if place == Place::Whole && hash::should_use_hash(spec) {
        // Validate hash key types upfront, then return conservative baseline per group.
        let _ = hash::hash_parts(spec)?;
        return Ok(hash::HASH_STATE_BASELINE);
    }
    let mut per_slot = layout.parts.iter().map(|part| part.value_type.size()).sum::<usize>();
    if matches!(layout.mode, Mode::Block { .. }) {
        for (aggregate, from) in spec.aggregates.iter().zip(&layout.sources) {
            let part = layout.parts[from.values].value_type;
            per_slot += (aggregate.function != Function::Count) as usize;
            per_slot += if from.last { 0 } else { part.size() };
            per_slot += if aggregate.result == part { 0 } else { aggregate.result.size() };
        }
    }
    Ok((layout.slots as u64).saturating_mul(per_slot as u64))
}

/// One array of the state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Part {
    pub(crate) kind: Kind,
    /// `None` for all rows.
    pub(crate) column: Option<usize>,
    pub(crate) value_type: ValueType,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Kind {
    Sum,
    Min,
    Max,
    Count,
    /// A bool: whether there was a value.
    Seen,
    /// Dedicated Welford/Chan state triple `(count, mean, m2)` for `var` / `std`.
    WelfordCount,
    WelfordMean,
    WelfordM2,
}

/// The parts that an aggregate is made of.
#[derive(Clone, Copy)]
pub(crate) struct Source {
    pub(crate) values: usize,
    /// A count or a flag, which says in which slots there is a result.
    pub(crate) marks: usize,
    /// Whether the aggregate may take `values` and needs no copy, because it is the last that reads them. Counts are
    /// finished after all others, which still read them.
    pub(crate) last: bool,
}

/// Whether this reduction outputs per-cell blocks or grouped table rows.
enum Mode {
    /// Cells of the block: 1 along the items' own dimension, over which it folds.
    Block { block: BlockId, shape: Shape },
    /// Grouped table rows with the prebuilt Arrow schema.
    Table { schema: SchemaRef },
}

/// What follows from the spec and the place, before any cell is seen.
pub(crate) struct Layout {
    slots: usize,
    mode: Mode,
    pub(crate) parts: Vec<Part>,
    /// One per aggregate.
    pub(crate) sources: Vec<Source>,
}

impl Layout {
    fn new(spec: &ReductionSpec, place: Place) -> Result<Layout> {
        let (slots, mode) = Layout::slots(spec, place)?;
        let is_table = matches!(mode, Mode::Table { .. });
        let mut layout = Layout { slots, mode, parts: vec![], sources: vec![] };
        for aggregate in &spec.aggregates {
            let Aggregate { name, function, column, result } = aggregate;
            let value = column.map(|column| type_of(spec, column)).transpose()?;
            let value_type = result_type(*function, value)?;
            if *result == ValueType::Bool && value_type != ValueType::Bool {
                return Err(Error::unsupported(format!("{name}: an aggregate as bool")));
            }
            let marks = match function {
                Function::Var | Function::VarPop | Function::Std | Function::StdPop => {
                    layout.part(Part { kind: Kind::WelfordCount, column: *column, value_type: ValueType::Int64 })
                }
                _ => layout.part(marks(spec, *column)),
            };
            let values = match function {
                Function::Count => marks,
                Function::Sum | Function::Mean => layout.part(Part { kind: Kind::Sum, column: *column, value_type }),
                Function::Min | Function::All => layout.part(Part { kind: Kind::Min, column: *column, value_type }),
                Function::Max | Function::Any => layout.part(Part { kind: Kind::Max, column: *column, value_type }),
                Function::Var | Function::VarPop | Function::Std | Function::StdPop => {
                    // Always place WelfordMean immediately before WelfordM2 right after WelfordCount.
                    let _ =
                        layout.part(Part { kind: Kind::WelfordMean, column: *column, value_type: ValueType::Float64 });
                    layout.part(Part { kind: Kind::WelfordM2, column: *column, value_type: ValueType::Float64 })
                }
            };
            layout.sources.push(Source { values, marks, last: false });
        }
        if is_table {
            // A group whose values are all missing is still a row of the table.
            layout.part(marks(spec, None));
        }
        let mut read = vec![false; layout.parts.len()];
        for at in finishing_order(spec).into_iter().rev() {
            let from = &mut layout.sources[at];
            from.last = !std::mem::replace(&mut read[from.values], true);
        }
        Ok(layout)
    }

    /// The number of slots and the typed output mode.
    fn slots(spec: &ReductionSpec, place: Place) -> Result<(usize, Mode)> {
        let dimensions = spec.grid.axes.len();
        let refused = |why: String| Err(Error::unsupported(why));
        let slots = match (place, &spec.keys[..]) {
            (Place::Block(block), keys) => {
                let wanted = (0..dimensions).filter(|dimension| Some(*dimension) != spec.grid.item_axis);
                let given = keys.iter().map(|(_, key)| match key {
                    KeyLayout::Cell { dimension } => *dimension,
                    _ => usize::MAX,
                });
                if keys.is_empty() || !given.eq(wanted) {
                    let names: Vec<_> = keys.iter().map(|(name, _)| name.as_str()).collect();
                    return refused(format!(
                        "grouping by {}: a value per cell needs all dimensions of the cells but the items' own, in their \
                         order, and no other key that varies from cell to cell",
                        names.join(", ")
                    ));
                }
                let mut shape = spec.grid.shape(0, block);
                if let Some(axis) = spec.grid.item_axis {
                    shape[axis] = 1;
                }
                return Ok((shape.cells(), Mode::Block { block, shape }));
            }
            (Place::Whole, []) => 1,
            (Place::Whole, _) if hash::should_use_hash(spec) => {
                // Validate hash keys upfront; slots grow dynamically per group.
                let _ = hash::hash_parts(spec)?;
                0
            }
            (Place::Whole, [(name, key)]) => match key {
                KeyLayout::Cell { .. } => return refused(format!("the scan cannot hold a value per {name}")),
                KeyLayout::Axis { dimension, values, .. } if *dimension < dimensions => values.len(),
                KeyLayout::Raster(labels) if dimensions >= 2 => labels.values.len(),
                KeyLayout::Range { column, value_type, len, .. } => {
                    if !value_type.is_integer() || type_of(spec, *column)? != *value_type {
                        return refused(format!("the key {name}, a range of {}", value_type.name()));
                    }
                    *len as usize
                }
                KeyLayout::Hash(_) => 0,
                _ => return refused(format!("the key {name} for cells of {dimensions} dimensions")),
            },
            (Place::Whole, _) => 0,
        };
        let schema = spec.table_schema().ok_or_else(|| Error::internal("table reduction without a table schema"))?;
        Ok((slots, Mode::Table { schema }))
    }

    /// The place of a part, which is added if it is not there.
    fn part(&mut self, part: Part) -> usize {
        self.parts.iter().position(|known| *known == part).unwrap_or_else(|| {
            self.parts.push(part);
            self.parts.len() - 1
        })
    }

    fn empty(&self) -> Vec<Values<'static>> {
        let empty = |part: &Part| match part.kind {
            Kind::Sum | Kind::Count | Kind::Seen | Kind::WelfordCount | Kind::WelfordMean | Kind::WelfordM2 => {
                Values::zeros(part.value_type, self.slots)
            }
            Kind::Min => kernels::no_extreme::<false>(part.value_type, self.slots),
            Kind::Max => kernels::no_extreme::<true>(part.value_type, self.slots),
        };
        self.parts.iter().map(empty).collect()
    }
}

fn type_of(spec: &ReductionSpec, column: usize) -> Result<ValueType> {
    let missing = || Error::internal(format!("a reduction reads column {column} of {}", spec.columns.len()));
    spec.columns.get(column).copied().ok_or_else(missing)
}

/// The part that says in which slots a column has values. It is a count if one is asked for, of the widest type that
/// is asked for: the narrower ones are cast from it, which finds what does not fit.
fn marks(spec: &ReductionSpec, column: Option<usize>) -> Part {
    let mut widest = None;
    for aggregate in spec.aggregates.iter().filter(|a| a.column == column) {
        let width = match (aggregate.function, aggregate.result) {
            (Function::Count, ValueType::Bool | ValueType::Float32 | ValueType::Float64) => ValueType::Int64,
            (Function::Count, integer) => integer,
            _ => continue,
        };
        let unsigned =
            |t: ValueType| matches!(t, ValueType::UInt8 | ValueType::UInt16 | ValueType::UInt32 | ValueType::UInt64);
        let reach = |t: ValueType| (t.size(), unsigned(t));
        widest = Some(widest.filter(|known| reach(*known) >= reach(width)).unwrap_or(width));
    }
    let mean = spec.aggregates.iter().any(|a| a.column == column && a.function == Function::Mean);
    match widest.or(mean.then_some(ValueType::Int64)) {
        Some(value_type) => Part { kind: Kind::Count, column, value_type },
        None => Part { kind: Kind::Seen, column, value_type: ValueType::Bool },
    }
}

/// The aggregates in the order in which `finish` makes them, see [`Source::last`].
pub(crate) fn finishing_order(spec: &ReductionSpec) -> Vec<usize> {
    let mut order: Vec<usize> = (0..spec.aggregates.len()).collect();
    order.sort_by_key(|&at| spec.aggregates[at].function == Function::Count);
    order
}

struct Fold {
    spec: Arc<ReductionSpec>,
    layout: Layout,
    closes: Arc<[Rank]>,
    /// The parts of each group that is open and has been seen.
    groups: Vec<Option<Vec<Values<'static>>>>,
    /// How many of them that is.
    open: u64,
    buffers: Buffers,
}

/// What is worked out per strip.
#[derive(Default)]
struct Buffers {
    slots: SlotBuffers,
    /// Per column of the strip, the rows that have a value in it. Out of date for a column without a mask.
    masks: Vec<Vec<u8>>,
}

#[derive(Default)]
struct SlotBuffers {
    index: Vec<u32>,
    runs: Vec<Run>,
    rows: Vec<u8>,
}

/// Writes into `out` which cells both masks keep.
fn both(selected: Kept<'_>, valid: &[u8], out: &mut Vec<u8>) {
    out.clear();
    match selected {
        Some(selected) => out.extend(selected.iter().zip(valid).map(|(a, b)| a & b)),
        None => out.extend_from_slice(valid),
    }
}

/// The slots of a strip's cells, and which cells are rows: those that the filter keeps and that have a key. `None` if
/// no cell has a key.
fn find<'a>(
    spec: &'a ReductionSpec,
    layout: &Layout,
    buffers: &'a mut SlotBuffers,
    strip: &'a Strip<'_>,
) -> Result<Option<(Slots<'a>, Kept<'a>)>> {
    let SlotBuffers { index, runs, rows } = buffers;
    let (first, cells, selected) = (strip.first(), strip.cells.len(), strip.selected);
    if let Mode::Block { shape, .. } = &layout.mode {
        let places = first.iter().enumerate();
        let places = places.map(|(dimension, at)| if Some(dimension) == spec.grid.item_axis { 0 } else { *at });
        let slot = shape.iter().zip(places).fold(0, |all, (n, at)| all * *n as usize + at as usize);
        return Ok(Some((Slots::Cells(slot), selected)));
    }
    let Some((name, key)) = spec.keys.first() else { return Ok(Some((Slots::One(0), selected))) };
    let dimensions = first.len();
    let place = |dimension: usize| {
        spec.grid.origin(strip.chunk.item, strip.chunk.block)[dimension] as usize + first[dimension] as usize
    };
    match key {
        KeyLayout::Axis { dimension, group, .. } if dimension + 1 < dimensions => {
            let group = group[place(*dimension)];
            Ok((group != KeyLayout::MISSING).then_some((Slots::One(group as usize), selected)))
        }
        KeyLayout::Axis { dimension, group, .. } => {
            let groups = &group[place(*dimension)..][..cells];
            if !groups.contains(&KeyLayout::MISSING) {
                return Ok(Some((Slots::Index(groups), selected)));
            }
            index.clear();
            index.extend(groups.iter().map(|&group| if group == KeyLayout::MISSING { 0 } else { group }));
            rows.clear();
            rows.extend(groups.iter().map(|&group| (group != KeyLayout::MISSING) as u8));
            rows.iter_mut().zip(selected.unwrap_or_default()).for_each(|(row, &kept)| *row &= kept);
            Ok(rows.contains(&1).then_some((Slots::Index(index), Some(rows))))
        }
        KeyLayout::Raster(labels) => {
            let (row, column) = (place(dimensions - 2), place(dimensions - 1));
            // Every other run may be a border without a label, so all are written and the next one overwrites it.
            let mut known = 0;
            runs.resize(runs.len().max(cells), (0, 0, 0));
            for (from, to, group) in labels.runs(row, column..column + cells) {
                runs[known] = ((from - column) as u32, (to - column) as u32, group);
                known += (group != KeyLayout::MISSING) as usize;
            }
            Ok((known > 0).then_some((Slots::Runs(&runs[..known]), selected)))
        }
        KeyLayout::Range { column, low, len, .. } => {
            let Column { values, valid, .. } = &strip.columns[*column];
            if kernels::above(values, *low, *len, index) && valid.is_none() {
                return Ok(Some((Slots::Index(index), selected)));
            }
            // A key that is missing or that the filter dropped may be any number, so only the others are checked.
            match (valid, selected) {
                (Some(valid), _) => both(selected, valid, rows),
                (None, Some(selected)) => both(None, selected, rows),
                (None, None) => return Err(outside_the_range(name)),
            }
            for (slot, &kept) in index.iter_mut().zip(&*rows) {
                if kept != 0 && *slot >= *len {
                    return Err(outside_the_range(name));
                }
                *slot = if kept != 0 { *slot } else { 0 };
            }
            Ok(rows.contains(&1).then_some((Slots::Index(index), Some(rows))))
        }
        KeyLayout::Cell { .. } | KeyLayout::Hash(_) => Err(Error::internal("unexpected key layout in flat Fold")),
    }
}

fn outside_the_range(name: &str) -> Error {
    Error::data(format!("{name} has values outside the range that the file states"))
}

impl Fold {
    /// What to say if a part does not fit its type.
    fn does_not_fit(&self, part: usize) -> Error {
        let reads = |(_, from): &(&Aggregate, &Source)| from.values == part;
        let name = self.spec.aggregates.iter().zip(&self.layout.sources).find(reads).map(|(a, _)| a.name.as_str());
        let (name, Part { kind, value_type, .. }) = (name.unwrap_or("rows"), self.layout.parts[part]);
        let (what, help) = match kind {
            Kind::Count => ("count", "cast it to a wider type"),
            _ => ("sum", "cast the column to float64"),
        };
        Error::data(format!("{name}: a {what} does not fit into {}; {help}", value_type.name()))
    }

    fn check_state(&self, state: &State) -> Result<usize> {
        let expected_len = match &state.slots {
            None => self.layout.slots,
            Some(indices) => {
                if !matches!(self.layout.mode, Mode::Table { .. })
                    || indices.iter().any(|&slot| slot as usize >= self.layout.slots)
                {
                    return Err(Error::internal("a sparse state of another reduction"));
                }
                indices.len()
            }
        };
        let types = state.columns.iter().map(|part| (part.value_type(), part.len()));
        let own = self.layout.parts.iter().map(|part| (part.value_type, expected_len));
        if state.block != self.block() || state.group as usize >= self.groups.len() || !types.eq(own) {
            return Err(Error::internal("a state of another reduction"));
        }
        Ok(state.group as usize)
    }

    /// Indices of slots that have received at least one row (in ascending slot order).
    fn active_slots(&self, parts: &[Values<'static>]) -> Vec<u32> {
        let mut mark_parts = self
            .layout
            .parts
            .iter()
            .zip(parts)
            .filter(|(part, _)| matches!(part.kind, Kind::Count | Kind::Seen | Kind::WelfordCount));
        let Some((_, first)) = mark_parts.next() else {
            return vec![];
        };
        if let Some((_, second)) = mark_parts.next() {
            let mut seen = vec![0u8; self.layout.slots];
            kernels::mark(first, &mut seen);
            kernels::mark(second, &mut seen);
            for (_, state) in mark_parts {
                kernels::mark(state, &mut seen);
            }
            (0..seen.len() as u32).filter(|&slot| seen[slot as usize] != 0).collect()
        } else {
            let mut active = Vec::new();
            kernels::collect_nonzero(first, &mut active);
            active
        }
    }

    /// Compacts a table state to only its non-empty slots when fewer than half of the slots are occupied.
    /// Avoids shipping hundreds of megabytes of empty slots (e.g. 4M-span Range keys) across workers and mergers.
    fn compact_if_sparse(&self, columns: Vec<Values<'static>>) -> (Vec<Values<'static>>, Option<Vec<u32>>) {
        if !matches!(self.layout.mode, Mode::Table { .. }) || self.layout.slots < SPARSE_MIN_SLOTS {
            return (columns, None);
        }
        let active = self.active_slots(&columns);
        if active.len().saturating_mul(2) >= self.layout.slots {
            return (columns, None);
        }
        let compacted = columns.iter().map(|col| kernels::gather(col, &active)).collect();
        (compacted, Some(active))
    }

    /// What [`State::block`] is for the states of this place.
    fn block(&self) -> Option<BlockId> {
        match self.layout.mode {
            Mode::Block { block, .. } => Some(block),
            Mode::Table { .. } => None,
        }
    }

    /// The rows of one group: its slots that have any, with their keys.
    fn table(
        &self,
        schema: &SchemaRef,
        group: u32,
        parts: Vec<Values<'static>>,
        slots: Option<Vec<u32>>,
    ) -> Result<RecordBatch> {
        let (rows, is_sparse) = match slots {
            Some(indices) => {
                if indices.is_empty() {
                    return Ok(RecordBatch::new_empty(schema.clone()));
                }
                (UInt32Array::from(indices), true)
            }
            None => (UInt32Array::from(self.active_slots(&parts)), false),
        };
        let of_group = UInt32Array::from(vec![group; rows.len()]);
        let mut columns: Vec<ArrayRef> = vec![];
        for (_, values) in &self.spec.group_keys {
            columns.push(take(values, &of_group, None)?);
        }
        for (_, key) in &self.spec.keys {
            columns.push(match key {
                KeyLayout::Axis { values, .. } => take(values, &rows, None)?,
                KeyLayout::Raster(labels) => take(&labels.values, &rows, None)?,
                KeyLayout::Range { low, value_type, .. } => {
                    if *value_type == ValueType::UInt64 {
                        let keys: Vec<u64> =
                            rows.values().iter().map(|&slot| (*low as u64).wrapping_add(slot as u64)).collect();
                        Values::UInt64(keys.into()).into_arrow(None)
                    } else {
                        let keys: Vec<i64> = rows.values().iter().map(|&slot| low.wrapping_add(slot as i64)).collect();
                        let keys = kernels::cast(&Values::Int64(keys.into()), None, *value_type);
                        keys.ok_or_else(|| Error::internal("a range beyond the type of its key"))?.into_arrow(None)
                    }
                }
                KeyLayout::Cell { .. } | KeyLayout::Hash(_) => {
                    return Err(Error::internal("unexpected key layout in flat Fold"));
                }
            });
        }
        for column in self.results(parts)? {
            let array = column.values.into_arrow(column.valid.as_deref());
            columns.push(if is_sparse { array } else { take(&array, &rows, None)? });
        }
        Ok(RecordBatch::try_new(schema.clone(), columns)?)
    }

    /// One column per aggregate and one value per slot. [`state_bytes`] counts what is allocated here.
    fn results(&self, parts: Vec<Values<'static>>) -> Result<Vec<Column<'static>>> {
        let len = parts.first().map_or(self.layout.slots, Values::len);
        let mut parts: Vec<_> = parts.into_iter().map(Some).collect();
        let mut results: Vec<_> = self.spec.aggregates.iter().map(|_| None).collect();
        for at in finishing_order(&self.spec) {
            let (aggregate, Source { values, marks, last }) = (&self.spec.aggregates[at], self.layout.sources[at]);
            let valid = (aggregate.function != Function::Count).then(|| {
                let mut valid = vec![0; len];
                match aggregate.function {
                    Function::Var | Function::Std => {
                        if let Some(counts) = &parts[marks] {
                            kernels::mark_at_least(counts, 2, &mut valid);
                        }
                    }
                    Function::VarPop | Function::StdPop => {
                        if let Some(counts) = &parts[marks] {
                            kernels::mark_at_least(counts, 1, &mut valid);
                        }
                    }
                    _ => {
                        parts[marks].iter().for_each(|marks| kernels::mark(marks, &mut valid));
                    }
                }
                valid
            });
            let part = if last { parts[values].take() } else { parts[values].clone() };
            let mut part = part.ok_or_else(|| Error::internal("a part was taken before its last reader"))?;
            match (aggregate.function, &parts[marks]) {
                (Function::Mean, Some(counts)) => kernels::divide(&mut part, counts),
                (Function::Var, Some(counts)) => kernels::welford_finish(&mut part, counts, 1, false),
                (Function::VarPop, Some(counts)) => kernels::welford_finish(&mut part, counts, 0, false),
                (Function::Std, Some(counts)) => kernels::welford_finish(&mut part, counts, 1, true),
                (Function::StdPop, Some(counts)) => kernels::welford_finish(&mut part, counts, 0, true),
                _ => {}
            }
            if part.value_type() != aggregate.result {
                part = kernels::cast(&part, valid.as_deref(), aggregate.result).ok_or_else(|| {
                    let (name, to) = (&aggregate.name, aggregate.result.name());
                    Error::data(format!("{name}: a value does not fit into {to}; cast it to a wider type"))
                })?;
            }
            let dimensions = match &self.layout.mode {
                Mode::Block { shape, .. } => shape.len(),
                Mode::Table { .. } => 1,
            };
            results[at] = Some(Column { valid: valid.map(Into::into), ..Column::dense(part, dimensions) });
        }
        Ok(results.into_iter().flatten().collect())
    }
}

impl Reduction for Fold {
    fn update(&mut self, strip: &Strip<'_>) -> Result<()> {
        if strip.cells.len() > nautilus_core::STRIP_CELLS {
            return Err(Error::internal(format!(
                "strip of {} cells exceeds STRIP_CELLS ({})",
                strip.cells.len(),
                nautilus_core::STRIP_CELLS
            )));
        }
        if !strip.columns.iter().map(|column| column.values.value_type()).eq(self.spec.columns.iter().copied()) {
            return Err(Error::internal("a strip whose columns have other types than the plan says"));
        }
        let Buffers { slots, masks } = &mut self.buffers;
        let Some((slots, rows)) = find(&self.spec, &self.layout, slots, strip)? else { return Ok(()) };
        masks.resize_with(strip.columns.len(), Vec::new);
        for (column, mask) in strip.columns.iter().zip(&mut *masks) {
            if let Some(valid) = &column.valid {
                both(rows, valid, mask);
            }
        }
        let whole = |part: &Part| part.column.is_some_and(|column| strip.columns[column].valid.is_none());
        let marks_rows = |part: &Part| matches!(part.kind, Kind::Count | Kind::Seen) && whole(part);
        let marked = self.layout.parts.iter().any(marks_rows);

        let group = self.spec.group_of_item[strip.chunk.item as usize] as usize;
        let state = self.groups[group].get_or_insert_with(|| {
            self.open += 1;
            self.layout.empty()
        });
        let mut parts = self.layout.parts.iter().zip(state).enumerate().peekable();
        while let Some((at, (part, state))) = parts.next() {
            let column = part.column.map(|column| (&strip.columns[column], &masks[column]));
            let kept = match column {
                Some((Column { valid: Some(_), .. }, mask)) => Some(&mask[..]),
                _ => rows,
            };
            // `Layout::new` puts the count of a column before its sum. If another part is between them, they are folded
            // one by one, with the same result.
            let mean = |(_, (next, _)): &(usize, (&Part, &mut Values<'static>))| {
                (part.kind, part.value_type) == (Kind::Count, ValueType::Int64)
                    && **next == Part { kind: Kind::Sum, column: part.column, value_type: ValueType::Float64 }
            };
            if let (Some((column, _)), Some((_, (_, sums)))) = (column, parts.next_if(mean)) {
                kernels::sum_and_count(slots, kept, &column.values, sums, state);
                continue;
            }
            if part.kind == Kind::WelfordCount {
                let Some((column, _)) = column else { return Err(Error::internal("welford without column")) };
                let (_, (_, means)) = parts.next().ok_or_else(|| Error::internal("missing welford mean"))?;
                let (_, (_, m2s)) = parts.next().ok_or_else(|| Error::internal("missing welford m2"))?;
                kernels::welford_update(slots, kept, &column.values, state, means, m2s);
                continue;
            }
            let fits = match (part.kind, column) {
                (Kind::Count, _) => kernels::count(slots, kept, strip.cells.len(), state),
                // Every row of this strip has a value in some column, and that column's part says so already.
                (Kind::Seen, None) if marked => true,
                (Kind::Seen, _) => {
                    kernels::see(slots, kept, strip.cells.len(), state);
                    true
                }
                (Kind::Sum, Some((column, _))) => kernels::sum(slots, kept, &column.values, state),
                (Kind::Min, Some((column, _))) => {
                    kernels::extreme::<false>(slots, kept, &column.values, state);
                    true
                }
                (Kind::Max, Some((column, _))) => {
                    kernels::extreme::<true>(slots, kept, &column.values, state);
                    true
                }
                (Kind::WelfordCount | Kind::WelfordMean | Kind::WelfordM2, _) => {
                    return Err(Error::internal("unexpected standalone welford part"));
                }
                (_, None) => return Err(Error::internal("a part without a column")),
            };
            if !fits {
                return Err(self.does_not_fit(at));
            }
        }
        Ok(())
    }

    fn merge(&mut self, state: State) -> Result<()> {
        let group = self.check_state(&state)?;
        if let Some(indices) = state.slots {
            if indices.is_empty() {
                return Ok(());
            }
            let parts = self.groups[group].get_or_insert_with(|| {
                self.open += 1;
                self.layout.empty()
            });
            let mut iter = self.layout.parts.iter().zip(parts).zip(&state.columns).enumerate();
            while let Some((at, ((part, into), from))) = iter.next() {
                match part.kind {
                    Kind::Sum | Kind::Count => {
                        if !kernels::add_indexed(into, from, &indices) {
                            return Err(self.does_not_fit(at));
                        }
                    }
                    Kind::Min => kernels::extreme::<false>(Slots::Index(&indices), None, from, into),
                    Kind::Max | Kind::Seen => kernels::extreme::<true>(Slots::Index(&indices), None, from, into),
                    Kind::WelfordCount => {
                        let (_, ((_, mean_into), mean_from)) =
                            iter.next().ok_or_else(|| Error::internal("missing welford mean in merge"))?;
                        let (_, ((_, m2_into), m2_from)) =
                            iter.next().ok_or_else(|| Error::internal("missing welford m2 in merge"))?;
                        kernels::welford_merge_indexed(into, mean_into, m2_into, from, mean_from, m2_from, &indices);
                    }
                    Kind::WelfordMean | Kind::WelfordM2 => {
                        return Err(Error::internal("unexpected standalone welford part in merge"));
                    }
                }
            }
            return Ok(());
        }
        let Some(parts) = &mut self.groups[group] else {
            self.groups[group] = Some(state.columns);
            self.open += 1;
            return Ok(());
        };
        let mut iter = self.layout.parts.iter().zip(parts).zip(&state.columns).enumerate();
        while let Some((at, ((part, into), from))) = iter.next() {
            match part.kind {
                Kind::Sum | Kind::Count => {
                    if !kernels::add(into, from) {
                        return Err(self.does_not_fit(at));
                    }
                }
                Kind::Min => kernels::extreme::<false>(Slots::Cells(0), None, from, into),
                Kind::Max | Kind::Seen => kernels::extreme::<true>(Slots::Cells(0), None, from, into),
                Kind::WelfordCount => {
                    let (_, ((_, mean_into), mean_from)) =
                        iter.next().ok_or_else(|| Error::internal("missing welford mean in merge"))?;
                    let (_, ((_, m2_into), m2_from)) =
                        iter.next().ok_or_else(|| Error::internal("missing welford m2 in merge"))?;
                    kernels::welford_merge(into, mean_into, m2_into, from, mean_from, m2_from);
                }
                Kind::WelfordMean | Kind::WelfordM2 => {
                    return Err(Error::internal("unexpected standalone welford part in merge"));
                }
            }
        }
        Ok(())
    }

    fn close(&mut self, mark: Rank) -> Result<Vec<State>> {
        let block = self.block();
        let closing =
            self.groups.iter_mut().zip(self.closes.iter()).enumerate().filter(|(_, (_, rank))| **rank <= mark);
        let raw: Vec<(u32, Vec<Values<'static>>)> =
            closing.filter_map(|(group, (parts, _))| parts.take().map(|cols| (group as u32, cols))).collect();
        self.open -= raw.len() as u64;
        let states = raw
            .into_iter()
            .map(|(group, cols)| {
                let (columns, slots) = self.compact_if_sparse(cols);
                State { group, block, columns, keys: None, slots, lease: Lease::none() }
            })
            .collect();
        Ok(states)
    }

    fn take(&mut self, group: u32) -> Option<State> {
        let cols = self.groups.get_mut(group as usize)?.take()?;
        self.open -= 1;
        let (columns, slots) = self.compact_if_sparse(cols);
        Some(State { group, block: self.block(), columns, keys: None, slots, lease: Lease::none() })
    }

    fn finish(&self, state: State) -> Result<ResultPart> {
        self.check_state(&state)?;
        let data = match &self.layout.mode {
            Mode::Block { block, shape } => ResultData::Block {
                group: state.group,
                block: *block,
                shape: *shape,
                columns: self.results(state.columns)?,
            },
            Mode::Table { schema } => ResultData::Table(self.table(schema, state.group, state.columns, state.slots)?),
        };
        Ok(ResultPart { data, lease: state.lease })
    }

    fn state_bytes(&self) -> u64 {
        // All groups take the same.
        let per_slot: usize = self.layout.parts.iter().map(|part| part.value_type.size()).sum();
        self.open.saturating_mul((self.layout.slots as u64).saturating_mul(per_slot as u64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nautilus_core::physical::{Labels, NEVER};
    use nautilus_core::{Axis, BlockGrid, Chunk, ErrorKind};

    fn aggregate(function: Function, result: ValueType) -> Aggregate {
        Aggregate { name: "found".into(), function, column: Some(0), result }
    }

    /// One item of 2 x 4 cells, and a second column of int64.
    fn spec(keys: &[(&str, KeyLayout)], of: Aggregate, value: ValueType) -> Arc<ReductionSpec> {
        let axes = [2, 4].map(|cells| Axis { starts: vec![0, cells] });
        Arc::new(ReductionSpec {
            group_of_item: vec![0].into(),
            group_keys: vec![],
            groups: 1,
            keys: keys.iter().map(|(name, key)| (name.to_string(), key.clone())).collect(),
            aggregates: vec![of],
            columns: vec![value, ValueType::Int64],
            grid: Arc::new(BlockGrid { axes: axes.into(), item_axis: None }),
            drop_nulls: true,
        })
    }

    /// Folds the first row.
    fn fold(into: &mut dyn Reduction, values: Values<'_>, keys: [i64; 4], selected: [u8; 4]) -> Result<()> {
        let (shape, offset) = (Shape::new(&[1, 4]), Shape::zeros(2));
        let chunk = Chunk { item: 0, block: 0, offset, shape, selected: None, columns: vec![], extra: vec![] };
        let columns = [Column::dense(values, 2), Column::dense(Values::Int64(keys.to_vec().into()), 2)];
        into.update(&Strip { chunk: &chunk, cells: 0..4, selected: Some(&selected), columns: &columns })
    }

    fn cells() -> [(&'static str, KeyLayout); 2] {
        [("y", KeyLayout::Cell { dimension: 0 }), ("x", KeyLayout::Cell { dimension: 1 })]
    }

    #[test]
    fn what_does_not_fit_is_an_error_when_folded_and_when_merged() {
        let ones = || Values::Int64(vec![i64::MAX / 2 + 1; 4].into());
        let cases = [(Function::Count, ValueType::UInt8, 255), (Function::Sum, ValueType::Int64, 1)];
        for (keys, place) in [(&cells()[..], Place::Block(0)), (&[], Place::Whole)] {
            for (function, result, most) in cases {
                let spec = spec(keys, aggregate(function, result), ValueType::Int64);
                let full = || {
                    let mut full = build(&spec, place, vec![1].into()).unwrap();
                    (0..most).for_each(|_| fold(&mut *full, ones(), [0; 4], [1, 0, 0, 0]).unwrap());
                    full
                };
                let fails = |result: Result<()>| {
                    let error = result.unwrap_err();
                    assert_eq!(error.kind, ErrorKind::Data);
                    assert!(error.message.starts_with("found: a ") && error.message.contains("int"), "{error:?}");
                };
                fold(&mut *full(), ones(), [0; 4], [0; 4]).unwrap();
                fails(fold(&mut *full(), ones(), [0; 4], [1, 0, 0, 0]));
                let state = full().close(1).unwrap().remove(0);
                fails(full().merge(state));
            }
        }
    }

    /// What a merger of several processes does: no group has a closing rank, the parts of a group arrive between
    /// those of others, and each group leaves by its number.
    #[test]
    fn a_group_is_taken_out_by_its_number_whatever_its_closing_rank() {
        for (keys, place) in [(&cells()[..], Place::Block(0)), (&[], Place::Whole)] {
            let one = spec(keys, aggregate(Function::Sum, ValueType::Int64), ValueType::Int64);
            // Three items, each a group of its own.
            let spec = Arc::new(ReductionSpec { group_of_item: vec![0, 1, 2].into(), groups: 3, ..(*one).clone() });
            let fold = |into: &mut dyn Reduction, item: u32, value: i64| {
                let (shape, offset) = (Shape::new(&[1, 4]), Shape::zeros(2));
                let chunk = Chunk { item, block: 0, offset, shape, selected: None, columns: vec![], extra: vec![] };
                let columns = [value, 0].map(|value| Column::dense(Values::Int64(vec![value; 4].into()), 2));
                into.update(&Strip { chunk: &chunk, cells: 0..4, selected: None, columns: &columns }).unwrap();
            };
            // The state of one item, as the process that folded it sends it.
            let part = |item: u32, value: i64| {
                let mut folded = build(&spec, place, vec![1, 2, 3].into()).unwrap();
                fold(&mut *folded, item, value);
                folded.close(3).unwrap().remove(0)
            };
            let bytes = |state: &State| state.columns.iter().map(|part| part.as_bytes().to_vec()).collect::<Vec<_>>();

            let mut merger = build(&spec, place, vec![NEVER; 3].into()).unwrap();
            assert!(merger.take(0).is_none(), "nothing was merged yet");
            for (item, value) in [(2, 5), (0, 1), (2, 7), (0, 2)] {
                merger.merge(part(item, value)).unwrap();
            }
            let held = merger.state_bytes();
            assert!(held > 0 && merger.close(NEVER - 1).unwrap().is_empty(), "no mark closes a group of a merger");
            assert!(merger.take(1).is_none() && merger.take(3).is_none(), "a group without a part, and no group");

            let taken = merger.take(2).unwrap();
            let block = if let Place::Block(block) = place { Some(block) } else { None };
            assert_eq!((taken.group, taken.block, taken.lease.bytes()), (2, block, 0));
            assert_eq!(merger.state_bytes(), held / 2, "the other group stays");
            assert!(merger.take(2).is_none(), "a group is taken out once");
            // The same as one reduction that folded both parts itself.
            let mut whole = build(&spec, place, vec![1, 2, 3].into()).unwrap();
            fold(&mut *whole, 2, 5);
            fold(&mut *whole, 2, 7);
            assert_eq!(bytes(&taken), bytes(&whole.close(3).unwrap().remove(0)));
            merger.finish(taken).unwrap();

            assert_eq!(merger.take(0).unwrap().group, 0);
            assert_eq!(merger.state_bytes(), 0);
        }
    }

    #[test]
    fn a_key_outside_its_range_is_an_error_unless_its_cell_is_dropped() {
        for (low, below) in [(5, 4), (0, -1), (i64::MIN, i64::MAX), (i64::MAX - 1, i64::MIN)] {
            let key = KeyLayout::Range { column: 1, low, len: 2, value_type: ValueType::Int64 };
            let spec = spec(&[("key", key)], aggregate(Function::Count, ValueType::Int64), ValueType::Int8);
            let mut one = build(&spec, Place::Whole, vec![1].into()).unwrap();
            let keys = [low, below, low + 1, below];
            fold(&mut *one, Values::Int8(vec![0; 4].into()), keys, [1, 0, 1, 0]).unwrap();
            let error = fold(&mut *one, Values::Int8(vec![0; 4].into()), keys, [1, 0, 1, 1]).unwrap_err();
            assert!(error.message.contains("key has values outside the range"), "{error:?}");
        }
    }

    #[test]
    fn what_cannot_be_reduced_is_refused_by_name() {
        let refused = |keys: &[(&str, KeyLayout)], of: Aggregate, place, word: &str| {
            let error = state_bytes(&spec(keys, of, ValueType::Float32), place).unwrap_err();
            assert!(error.kind == ErrorKind::Unsupported && error.message.contains(word), "{error:?}");
        };
        let count = || aggregate(Function::Count, ValueType::Int64);
        let labels = || KeyLayout::Raster(Arc::new(Labels::new(&[1; 8], [2, 4], None).unwrap()));
        let [y, x] = cells();
        refused(&[x.clone(), y.clone()], count(), Place::Block(0), "x, y");
        refused(std::slice::from_ref(&y), count(), Place::Block(0), "grouping by y");
        refused(&[y.clone(), x, ("field", labels())], count(), Place::Block(0), "y, x, field");
        refused(&[y], count(), Place::Whole, "a value per y");
        let key = KeyLayout::Range { column: 0, low: 0, len: 1, value_type: ValueType::Float32 };
        refused(&[("key", key)], count(), Place::Whole, "the key key, a range of float32");
        refused(&[], aggregate(Function::Mean, ValueType::Bool), Place::Whole, "found: an aggregate as bool");
    }

    #[test]
    fn sparse_range_state_compacts_and_merges_identically() {
        let key = KeyLayout::Range { column: 1, low: 0, len: 100_000, value_type: ValueType::Int64 };
        let axes = [2, 4].map(|cells| Axis { starts: vec![0, cells] });
        let spec = Arc::new(ReductionSpec {
            group_of_item: vec![0].into(),
            group_keys: vec![],
            groups: 1,
            keys: vec![("k".into(), key)],
            aggregates: vec![
                Aggregate { name: "n".into(), function: Function::Count, column: None, result: ValueType::Int64 },
                Aggregate { name: "s".into(), function: Function::Sum, column: Some(0), result: ValueType::Float64 },
                Aggregate { name: "m".into(), function: Function::Mean, column: Some(0), result: ValueType::Float64 },
                Aggregate { name: "lo".into(), function: Function::Min, column: Some(0), result: ValueType::Float64 },
                Aggregate { name: "hi".into(), function: Function::Max, column: Some(0), result: ValueType::Float64 },
                Aggregate { name: "sd".into(), function: Function::Std, column: Some(0), result: ValueType::Float64 },
            ],
            columns: vec![ValueType::Float64, ValueType::Int64],
            grid: Arc::new(BlockGrid { axes: axes.into(), item_axis: None }),
            drop_nulls: true,
        });

        let mut worker_a = build(&spec, Place::Whole, vec![1].into()).unwrap();
        let mut worker_b = build(&spec, Place::Whole, vec![1].into()).unwrap();
        let mut single = build(&spec, Place::Whole, vec![1].into()).unwrap();

        let (shape, offset) = (Shape::new(&[1, 4]), Shape::zeros(2));
        let chunk = Chunk { item: 0, block: 0, offset, shape, selected: None, columns: vec![], extra: vec![] };
        // Worker A sees keys 7, 42_000, 99_999 (with one null value on key 99_999).
        let vals_a = Values::Float64(vec![10.0, 20.0, 30.0, 0.0].into());
        let valid_a: Vec<u8> = vec![1, 1, 1, 0];
        let keys_a = Values::Int64(vec![7, 7, 42_000, 99_999].into());
        let cols_a = [Column { valid: Some(valid_a.into()), ..Column::dense(vals_a, 2) }, Column::dense(keys_a, 2)];
        let strip_a = Strip { chunk: &chunk, cells: 0..4, selected: None, columns: &cols_a };
        worker_a.update(&strip_a).unwrap();
        single.update(&strip_a).unwrap();

        // Worker B sees overlapping key 7 and new key 50_000.
        let vals_b = Values::Float64(vec![40.0, 50.0, 5.0, 15.0].into());
        let keys_b = Values::Int64(vec![7, 50_000, 50_000, 42_000].into());
        let cols_b = [Column::dense(vals_b, 2), Column::dense(keys_b, 2)];
        let strip_b = Strip { chunk: &chunk, cells: 0..4, selected: None, columns: &cols_b };
        worker_b.update(&strip_b).unwrap();
        single.update(&strip_b).unwrap();

        let state_a = worker_a.close(1).unwrap().remove(0);
        let state_b = worker_b.close(1).unwrap().remove(0);
        assert_eq!(state_a.slots, Some(vec![7, 42_000, 99_999]), "worker A should compact to 3 slots");
        assert_eq!(state_b.slots, Some(vec![7, 42_000, 50_000]), "worker B should compact to 3 slots");
        assert!(state_a.columns.iter().all(|c| c.len() == 3));
        let col_types: Vec<ValueType> = state_a.columns.iter().map(Values::value_type).collect();
        let make_cols = |len: usize| col_types.iter().map(|&vt| Values::zeros(vt, len)).collect();

        let mut merger = build(&spec, Place::Whole, vec![NEVER].into()).unwrap();
        merger.merge(state_a).unwrap();
        merger.merge(state_b).unwrap();
        // Empty sparse state must be a no-op.
        merger
            .merge(State {
                group: 0,
                block: None,
                columns: make_cols(0),
                keys: None,
                slots: Some(vec![]),
                lease: Lease::none(),
            })
            .unwrap();
        let merged = merger.take(0).unwrap();
        assert_eq!(merged.slots, Some(vec![7, 42_000, 50_000, 99_999]));
        let ResultData::Table(got) = merger.finish(merged).unwrap().data else { panic!("expected table") };

        let single_state = single.close(1).unwrap().remove(0);
        let ResultData::Table(want) = single.finish(single_state).unwrap().data else { panic!("expected table") };
        assert_eq!(got, want);

        // Out-of-bounds slot index is rejected cleanly.
        let bad = State {
            group: 0,
            block: None,
            columns: make_cols(1),
            keys: None,
            slots: Some(vec![100_000]),
            lease: Lease::none(),
        };
        assert!(merger.merge(bad).is_err());
    }
}
