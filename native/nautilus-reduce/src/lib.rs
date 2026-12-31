// Owner: package 8 (reductions).
//! The state layouts of `group_by`, and the loops that fold strips into them.
//!
//! The state of one group is a set of *parts*, such as a sum and a count, each an array with one entry per *slot*. A
//! slot is what the key that varies within a split selects: a cell of a block, a place along an axis, a label, a value
//! of a narrow range. Which slots a strip touches is worked out once per strip ([`Slots`]), and the parts are then
//! folded one after the other ([`kernels`]). That is why the layouts do not multiply with the aggregates.
//!
//! In a range of more than [`DENSE`] values most may never occur. There a value gets a slot when it is first found
//! ([`Found`]), so the parts have an entry only for those that occur. They fit into the caches of the processor, and
//! little is sent and merged.
//!
//! What must hold here:
//!
//! - [`state_bytes`] is what the reader pays, so no layout may allocate more for a group than it says.
//! - A dropped cell, a missing key and a missing value are three things. The first two are no row; the third is a row
//!   that the aggregates of its column skip. So the filter and the key make one mask for all parts, and each column
//!   adds its own.
//! - Aggregates of one column share what tells a missing result from the value 0: their count, or a flag if nobody
//!   counts. Those of all columns that are never missing share that of the rows.
//! - A sum, a count or the result of a cast that does not fit its type is an error, never a wrapped number.
//!
//! Not built: more than one key that varies within a split, except the cell's place along all dimensions together.

mod kernels;

use std::sync::Arc;

use arrow::array::{ArrayRef, RecordBatch, UInt32Array};
use arrow::compute::take;
use nautilus_core::physical::{Aggregate, Function, KeyLayout, Place, ReductionSpec};
use nautilus_core::{
    BlockId, Column, Error, Lease, Rank, Reduction, Result, ResultData, ResultPart, Shape, State, Strip, ValueType,
    Values,
};

use kernels::{Kept, Run, Slots};

/// The widest range of a key in which every value has a slot from the start. Up to here all parts of a few aggregates
/// fit into a processor's second cache, and looking up the slot of a value would only cost time.
const DENSE: usize = 1 << 16;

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
        (Function::Mean, _) | (Function::Sum, Some(Float32 | Float64)) => Ok(Float64),
        (Function::Sum, Some(Int8 | Int16 | Int32 | Int64)) => Ok(Int64),
        (Function::Sum, Some(Bool | UInt8 | UInt16 | UInt32 | UInt64)) => Ok(UInt64),
        (Function::Min | Function::Max, Some(value)) => Ok(value),
    }
}

/// Builds the reduction for one place. `closes` are the closing ranks of the groups there.
pub fn build(spec: &Arc<ReductionSpec>, place: Place, closes: Arc<[Rank]>) -> Result<Box<dyn Reduction>> {
    let layout = Layout::new(spec, place)?;
    let groups = (0..spec.groups).map(|_| None).collect();
    let buffers = Buffers::default();
    Ok(Box::new(Fold { spec: spec.clone(), place, layout, closes, groups, open: 0, found: 0, buffers }))
}

/// Bytes that one group takes at a place, from its first strip until its result is written: its state, and for a
/// block the masks, copies and casts that `finish` makes of it. The rows that `finish` makes for a table are not
/// counted.
///
/// This is where a plan is refused that this crate cannot reduce, for its keys, its types or its casts.
pub fn state_bytes(spec: &ReductionSpec, place: Place) -> Result<u64> {
    let layout = Layout::new(spec, place)?;
    let mut per_slot = layout.bytes_per_slot();
    if layout.sparse {
        per_slot += size_of::<u32>();
    }
    if layout.block.is_some() {
        for (aggregate, from) in spec.aggregates.iter().zip(&layout.sources) {
            let part = layout.parts[from.values].value_type;
            per_slot += (aggregate.function != Function::Count) as usize;
            per_slot += if from.last { 0 } else { part.size() };
            per_slot += if aggregate.result == part { 0 } else { aggregate.result.size() };
        }
    }
    Ok((layout.slots * per_slot) as u64)
}

/// One array of the state.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Part {
    kind: Kind,
    /// `None` for all rows.
    column: Option<usize>,
    value_type: ValueType,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Sum,
    Min,
    Max,
    Count,
    /// A bool: whether there was a value.
    Seen,
}

/// The parts that an aggregate is made of.
#[derive(Clone, Copy)]
struct Source {
    values: usize,
    /// A count or a flag, which says in which slots there is a result.
    marks: usize,
    /// Whether the aggregate may take `values` and needs no copy, because it is the last that reads them. Counts are
    /// finished after all others, which still read them.
    last: bool,
}

/// What follows from the spec and the place, before any cell is seen.
struct Layout {
    /// The most that a group can have.
    slots: usize,
    /// Whether a value of the key gets its slot when it is first found.
    sparse: bool,
    /// Cells of the block, if the slots are its cells: 1 along the items' own dimension, over which it folds.
    block: Option<Shape>,
    parts: Vec<Part>,
    /// One per aggregate.
    sources: Vec<Source>,
}

impl Layout {
    fn new(spec: &ReductionSpec, place: Place) -> Result<Layout> {
        let (slots, block) = Layout::slots(spec, place)?;
        let is_range = matches!(spec.keys[..], [(_, KeyLayout::Range { .. })]);
        let sparse = is_range && slots > DENSE;
        let mut layout = Layout { slots, sparse, block, parts: vec![], sources: vec![] };
        for aggregate in &spec.aggregates {
            let Aggregate { name, function, column, result } = aggregate;
            let value = column.map(|column| type_of(spec, column)).transpose()?;
            let value_type = result_type(*function, value)?;
            if *result == ValueType::Bool && value_type != ValueType::Bool {
                return Err(Error::unsupported(format!("{name}: an aggregate as bool")));
            }
            let marks = layout.part(marks(spec, masked(spec, aggregate)?));
            let values = match function {
                Function::Count => marks,
                Function::Sum | Function::Mean => layout.part(Part { kind: Kind::Sum, column: *column, value_type }),
                Function::Min => layout.part(Part { kind: Kind::Min, column: *column, value_type }),
                Function::Max => layout.part(Part { kind: Kind::Max, column: *column, value_type }),
            };
            layout.sources.push(Source { values, marks, last: false });
        }
        if block.is_none() {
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

    /// The number of slots, and the shape of the block if they are its cells.
    fn slots(spec: &ReductionSpec, place: Place) -> Result<(usize, Option<Shape>)> {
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
                return Ok((shape.cells(), Some(shape)));
            }
            (Place::Whole, []) => 1,
            (Place::Whole, [(name, key)]) => match key {
                KeyLayout::Cell { .. } => return refused(format!("the scan cannot hold a value per {name}")),
                KeyLayout::Axis { dimension, values, .. } if *dimension < dimensions => values.len(),
                KeyLayout::Raster(labels) if dimensions >= 2 => labels.values.len(),
                KeyLayout::Range { column, value_type, len, .. } => {
                    let integer = !matches!(value_type, ValueType::Bool | ValueType::Float32 | ValueType::Float64);
                    if !integer || type_of(spec, *column)? != *value_type {
                        return refused(format!("the key {name}, a range of {}", value_type.name()));
                    }
                    *len as usize
                }
                _ => return refused(format!("the key {name} for cells of {dimensions} dimensions")),
            },
            (Place::Whole, keys) => {
                let names: Vec<_> = keys.iter().map(|(name, _)| name.as_str()).collect();
                return refused(format!("grouping by {}, which all vary within a split", names.join(", ")));
            }
        };
        Ok((slots, None))
    }

    /// The place of a part, which is added if it is not there.
    fn part(&mut self, part: Part) -> usize {
        self.parts.iter().position(|known| *known == part).unwrap_or_else(|| {
            self.parts.push(part);
            self.parts.len() - 1
        })
    }

    /// Bytes of a slot in all parts, and in the list of the keys that were found.
    fn bytes_per_slot(&self) -> usize {
        let parts: usize = self.parts.iter().map(|part| part.value_type.size()).sum();
        parts + if self.sparse { size_of::<u32>() } else { 0 }
    }

    fn empty(&self) -> Group {
        if self.sparse {
            // Memory that nothing was written to costs nothing, so there is room for all slots from the start.
            let parts = self.parts.iter().map(|part| Values::with_capacity(part.value_type, self.slots));
            let found = Found { slot_of: vec![0; self.slots], keys: Vec::with_capacity(self.slots) };
            return Group { parts: parts.collect(), found: Some(found) };
        }
        let empty = |part: &Part| match part.kind {
            Kind::Sum | Kind::Count | Kind::Seen => Values::zeros(part.value_type, self.slots),
            Kind::Min | Kind::Max => {
                let mut state = Values::with_capacity(part.value_type, self.slots);
                part.lengthen(&mut state, self.slots);
                state
            }
        };
        Group { parts: self.parts.iter().map(empty).collect(), found: None }
    }
}

impl Part {
    /// Gives a state more slots, in which no cell has been seen.
    fn lengthen(&self, state: &mut Values<'static>, slots: usize) {
        match self.kind {
            Kind::Sum | Kind::Count | Kind::Seen => kernels::more_zeros(state, slots),
            Kind::Min => kernels::more_extremes::<false>(state, slots),
            Kind::Max => kernels::more_extremes::<true>(state, slots),
        }
    }
}

/// The state of an open group.
struct Group {
    /// One array per part of the layout.
    parts: Vec<Values<'static>>,
    /// If the layout is sparse.
    found: Option<Found>,
}

/// Which values of a key have been found. They are numbered from the start of the range.
struct Found {
    /// See [`kernels::number`].
    slot_of: Vec<u32>,
    /// The value of each slot.
    keys: Vec<u32>,
}

impl Group {
    /// The group that a state is of. A sparse one has its keys as the last column.
    fn of(state: State, layout: &Layout) -> Result<Group> {
        let mut parts = state.columns;
        if !layout.sparse {
            return Ok(Group { parts, found: None });
        }
        let keys = keys_of(&mut parts)?;
        let mut found = Found { slot_of: vec![0; layout.slots], keys: Vec::with_capacity(layout.slots) };
        kernels::number(&keys, None, &mut found.slot_of, &mut found.keys, &mut vec![]);
        if found.keys.len() != keys.len() {
            return Err(Error::internal("a state that has a key twice"));
        }
        parts.iter_mut().for_each(|part| kernels::make_room(part, layout.slots));
        Ok(Group { parts, found: Some(found) })
    }

    fn into_state(self, group: u32, block: Option<BlockId>) -> State {
        let mut columns = self.parts;
        columns.extend(self.found.map(|found| Values::UInt32(found.keys.into())));
        State { group, block, columns, lease: Lease::none() }
    }

    /// The slots of these values of the key, for a sparse layout. New ones get a slot in every part. Returns how many
    /// that are.
    fn number(&mut self, keys: &[u32], kept: Kept<'_>, layout: &Layout, slots: &mut Vec<u32>) -> Result<usize> {
        let found = self.found.as_mut().ok_or_else(|| Error::internal("a dense group in a sparse layout"))?;
        let before = found.keys.len();
        kernels::number(keys, kept, &mut found.slot_of, &mut found.keys, slots);
        let known = found.keys.len();
        if known > before {
            layout.parts.iter().zip(&mut self.parts).for_each(|(part, state)| part.lengthen(state, known));
        }
        Ok(known - before)
    }
}

/// Takes the keys out of the columns of a sparse state.
fn keys_of(columns: &mut Vec<Values<'static>>) -> Result<Vec<u32>> {
    match columns.pop() {
        Some(Values::UInt32(keys)) => Ok(keys.into_owned()),
        _ => Err(Error::internal("a sparse state without its keys")),
    }
}

fn type_of(spec: &ReductionSpec, column: usize) -> Result<ValueType> {
    let missing = || Error::internal(format!("a reduction reads column {column} of {}", spec.columns.len()));
    spec.columns.get(column).copied().ok_or_else(missing)
}

/// The column of an aggregate if it can be missing. Any other has a value in every row, so a count of the rows is that
/// of its values.
fn masked(spec: &ReductionSpec, aggregate: &Aggregate) -> Result<Option<usize>> {
    let Some(column) = aggregate.column else { return Ok(None) };
    let missing = spec.missing.get(column).ok_or_else(|| Error::internal("a column that may be missing or not"))?;
    Ok(missing.then_some(column))
}

/// The part that says in which slots a column has values, or in which there are rows. It is a count if one is asked for,
/// of the widest type that is asked for: the narrower ones are cast from it, which finds what does not fit.
fn marks(spec: &ReductionSpec, column: Option<usize>) -> Part {
    let mut widest = None;
    let of_column = |a: &&Aggregate| masked(spec, a).is_ok_and(|masked| masked == column);
    for aggregate in spec.aggregates.iter().filter(of_column) {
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
    let mean = spec.aggregates.iter().filter(of_column).any(|a| a.function == Function::Mean);
    match widest.or(mean.then_some(ValueType::Int64)) {
        Some(value_type) => Part { kind: Kind::Count, column, value_type },
        None => Part { kind: Kind::Seen, column, value_type: ValueType::Bool },
    }
}

/// The aggregates in the order in which `finish` makes them, see [`Source::last`].
fn finishing_order(spec: &ReductionSpec) -> Vec<usize> {
    let mut order: Vec<usize> = (0..spec.aggregates.len()).collect();
    order.sort_by_key(|&at| spec.aggregates[at].function == Function::Count);
    order
}

struct Fold {
    spec: Arc<ReductionSpec>,
    place: Place,
    layout: Layout,
    closes: Arc<[Rank]>,
    /// Each group that is open and has been seen.
    groups: Vec<Option<Group>>,
    /// How many of them that is.
    open: u64,
    /// The keys that they have found together, if the layout is sparse.
    found: u64,
    buffers: Buffers,
}

/// What is worked out per strip.
#[derive(Default)]
struct Buffers {
    slots: SlotBuffers,
    /// The slots of a sparse layout.
    numbered: Vec<u32>,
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
    if let Some(block) = &layout.block {
        let places = first.iter().enumerate();
        let places = places.map(|(dimension, at)| if Some(dimension) == spec.grid.item_axis { 0 } else { *at });
        let slot = block.iter().zip(places).fold(0, |all, (n, at)| all * *n as usize + at as usize);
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
        KeyLayout::Cell { .. } => Err(Error::internal("a value per cell without a block")),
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
        let Layout { slots: most, sparse, .. } = self.layout;
        let slots = if sparse { state.columns.last().map_or(0, |keys| keys.len()) } else { most };
        let types = state.columns.iter().map(|part| (part.value_type(), part.len()));
        let own = self.layout.parts.iter().map(|part| part.value_type);
        let own = own.chain(sparse.then_some(ValueType::UInt32)).map(|value_type| (value_type, slots));
        // Keys that another process sent index the arrays here.
        let in_range = match state.columns.last() {
            Some(Values::UInt32(keys)) if sparse => keys.iter().all(|&key| (key as usize) < most),
            _ => !sparse,
        };
        if state.group as usize >= self.groups.len() || slots > most || !types.eq(own) || !in_range {
            return Err(Error::internal("a state of another reduction"));
        }
        Ok(state.group as usize)
    }

    /// What [`State::block`] is for the states of this place.
    fn block(&self) -> Option<BlockId> {
        match self.place {
            Place::Whole => None,
            Place::Block(block) => Some(block),
        }
    }

    /// The group with this number, which is open no more.
    fn take_out(&mut self, group: usize) -> Option<State> {
        let of = self.groups.get_mut(group)?.take()?;
        self.open -= 1;
        self.found -= of.found.as_ref().map_or(0, |found| found.keys.len()) as u64;
        Some(of.into_state(group as u32, self.block()))
    }

    /// The rows of one group: its slots that have any, with their keys, in the order of the keys.
    fn table(&self, group: u32, mut parts: Vec<Values<'static>>) -> Result<RecordBatch> {
        let schema = self.spec.table_schema().ok_or_else(|| Error::internal("cells are not rows"))?;
        let keys = if self.layout.sparse { Some(keys_of(&mut parts)?) } else { None };
        let mut seen = vec![0; parts.first().map_or(0, |part| part.len())];
        for (part, state) in self.layout.parts.iter().zip(&parts) {
            if matches!(part.kind, Kind::Count | Kind::Seen) {
                kernels::mark(state, &mut seen);
            }
        }
        let has_rows = |slot: &u32| seen[*slot as usize] != 0;
        let rows = match &keys {
            None => UInt32Array::from_iter_values((0..seen.len() as u32).filter(has_rows)),
            Some(keys) => {
                // Each key at its place in the range, which sorts them.
                let mut slot_of = vec![0; self.layout.slots];
                (1..).zip(keys).for_each(|(next, &key)| slot_of[key as usize] = next);
                let slots = slot_of.iter().filter(|next| **next != 0).map(|next| next - 1);
                UInt32Array::from_iter_values(slots.filter(has_rows))
            }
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
                    let above = |slot: u32| keys.as_ref().map_or(slot, |keys| keys[slot as usize]);
                    let keys = rows.values().iter().map(|&slot| low.wrapping_add(above(slot) as i64));
                    let keys: Vec<i64> = keys.collect();
                    let keys = kernels::cast(&Values::Int64(keys.into()), None, *value_type);
                    keys.ok_or_else(|| Error::internal("a range beyond the type of its key"))?.to_arrow(None)
                }
                KeyLayout::Cell { .. } => return Err(Error::internal("cells are not rows")),
            });
        }
        for column in self.results(parts)? {
            columns.push(take(&column.values.to_arrow(column.valid.as_deref()), &rows, None)?);
        }
        Ok(RecordBatch::try_new(schema, columns)?)
    }

    /// One column per aggregate and one value per slot. [`state_bytes`] counts what is allocated here.
    fn results(&self, parts: Vec<Values<'static>>) -> Result<Vec<Column<'static>>> {
        let slots = parts.first().map_or(0, |part| part.len());
        let mut parts: Vec<_> = parts.into_iter().map(Some).collect();
        let mut results: Vec<_> = self.spec.aggregates.iter().map(|_| None).collect();
        for at in finishing_order(&self.spec) {
            let (aggregate, Source { values, marks, last }) = (&self.spec.aggregates[at], self.layout.sources[at]);
            let valid = (aggregate.function != Function::Count).then(|| {
                let mut valid = vec![0; slots];
                parts[marks].iter().for_each(|marks| kernels::mark(marks, &mut valid));
                valid
            });
            let part = if last { parts[values].take() } else { parts[values].clone() };
            let mut part = part.ok_or_else(|| Error::internal("a part was taken before its last reader"))?;
            if let (Function::Mean, Some(counts)) = (aggregate.function, &parts[marks]) {
                kernels::divide(&mut part, counts);
            }
            if part.value_type() != aggregate.result {
                part = kernels::cast(&part, valid.as_deref(), aggregate.result).ok_or_else(|| {
                    let (name, to) = (&aggregate.name, aggregate.result.name());
                    Error::data(format!("{name}: a value does not fit into {to}; cast it to a wider type"))
                })?;
            }
            let dimensions = self.layout.block.map_or(1, |shape| shape.len());
            results[at] = Some(Column { valid: valid.map(Into::into), ..Column::dense(part, dimensions) });
        }
        Ok(results.into_iter().flatten().collect())
    }
}

impl Reduction for Fold {
    fn update(&mut self, strip: &Strip<'_>) -> Result<()> {
        if !strip.columns.iter().map(|column| column.values.value_type()).eq(self.spec.columns.iter().copied()) {
            return Err(Error::internal("a strip whose columns have other types than the plan says"));
        }
        if strip.columns.iter().zip(&self.spec.missing).any(|(column, missing)| column.valid.is_some() && !missing) {
            return Err(Error::internal("a strip with a mask for a column that is never missing"));
        }
        let Buffers { slots, numbered, masks } = &mut self.buffers;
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
        let slots = match slots {
            Slots::Index(keys) if self.layout.sparse => {
                self.found += state.number(keys, rows, &self.layout, numbered)? as u64;
                if state.parts.iter().any(|part| part.is_empty()) {
                    // The filter has dropped every row so far.
                    return Ok(());
                }
                Slots::Index(numbered)
            }
            slots => slots,
        };
        let mut parts = self.layout.parts.iter().zip(&mut state.parts).enumerate().peekable();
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
                    && (next.kind, next.value_type) == (Kind::Sum, ValueType::Float64)
                    && (next.column == part.column || part.column.is_none() && whole(next))
            };
            if let Some((_, (of, sums))) = parts.next_if(mean) {
                let column = of.column.ok_or_else(|| Error::internal("a sum without a column"))?;
                kernels::sum_and_count(slots, kept, &strip.columns[column].values, sums, state);
                continue;
            }
            let fits = match (part.kind, column) {
                (Kind::Count, _) => kernels::count(slots, kept, strip.cells.len(), state),
                // Every row of this strip has a value in some column, and that column's part says so already. An
                // aggregate looks only at its own part.
                (Kind::Seen, None) if marked && self.layout.sources.iter().all(|from| from.marks != at) => true,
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
        let Some(own) = &mut self.groups[group] else {
            let of = Group::of(state, &self.layout)?;
            self.found += of.found.as_ref().map_or(0, |found| found.keys.len()) as u64;
            self.groups[group] = Some(of);
            self.open += 1;
            return Ok(());
        };
        let numbered = &mut self.buffers.numbered;
        let slots = match state.columns.last() {
            Some(Values::UInt32(keys)) if self.layout.sparse => {
                self.found += own.number(keys, None, &self.layout, numbered)? as u64;
                Slots::Index(numbered)
            }
            _ => Slots::Cells(0),
        };
        for (at, ((part, into), from)) in self.layout.parts.iter().zip(&mut own.parts).zip(&state.columns).enumerate() {
            match part.kind {
                Kind::Sum | Kind::Count => {
                    if !kernels::add(slots, into, from) {
                        return Err(self.does_not_fit(at));
                    }
                }
                Kind::Min => kernels::extreme::<false>(slots, None, from, into),
                Kind::Max | Kind::Seen => kernels::extreme::<true>(slots, None, from, into),
            }
        }
        Ok(())
    }

    fn close(&mut self, mark: Rank) -> Result<Vec<State>> {
        let closes = self.closes.clone();
        let closing = closes.iter().enumerate().filter(|(_, rank)| **rank <= mark);
        Ok(closing.filter_map(|(group, _)| self.take_out(group)).collect())
    }

    fn take(&mut self, group: u32) -> Option<State> {
        self.take_out(group as usize)
    }

    fn finish(&self, state: State) -> Result<ResultPart> {
        self.check_state(&state)?;
        let data = match (state.block, self.layout.block) {
            (Some(block), Some(shape)) => {
                ResultData::Block { group: state.group, block, shape, columns: self.results(state.columns)? }
            }
            _ => ResultData::Table(self.table(state.group, state.columns)?),
        };
        Ok(ResultPart { data, lease: state.lease })
    }

    fn state_bytes(&self) -> u64 {
        let (slots, per_slot) = (self.layout.slots as u64, self.layout.bytes_per_slot() as u64);
        if self.layout.sparse {
            return self.open * slots * size_of::<u32>() as u64 + self.found * per_slot;
        }
        self.open * slots * per_slot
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
            missing: vec![false; 2],
            grid: Arc::new(BlockGrid { axes: axes.into(), item_axis: None }),
        })
    }

    /// Folds the first row.
    fn fold(into: &mut dyn Reduction, values: Values<'_>, keys: [i64; 4], selected: [u8; 4]) -> Result<()> {
        let (shape, offset) = (Shape::new(&[1, 4]), Shape::zeros(2));
        let chunk = Chunk { item: 0, block: 0, offset, shape, selected: None, columns: vec![] };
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
                let chunk = Chunk { item, block: 0, offset, shape, selected: None, columns: vec![] };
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

    /// A range is folded, sent and merged alike whether its values have slots from the start or get them when they are
    /// found. The dropped cell and the group of which everything is dropped must leave no row.
    #[test]
    fn a_wide_range_gives_the_rows_of_a_narrow_one() {
        for function in [Function::Count, Function::Sum, Function::Mean, Function::Min, Function::Max] {
            let of = |len: usize| {
                let key = KeyLayout::Range { column: 1, low: -2, len: len as u32, value_type: ValueType::Int64 };
                let result = result_type(function, Some(ValueType::Int32)).unwrap();
                let one = spec(&[("key", key)], aggregate(function, result), ValueType::Int32);
                let spec = Arc::new(ReductionSpec { group_of_item: vec![0, 1].into(), groups: 2, ..(*one).clone() });
                let fold =
                    |into: &mut dyn Reduction, item: u32, values: [i32; 4], keys: [i64; 4], selected: [u8; 4]| {
                        let (shape, offset) = (Shape::new(&[1, 4]), Shape::zeros(2));
                        let chunk = Chunk { item, block: 0, offset, shape, selected: None, columns: vec![] };
                        let columns = [Values::Int32(values.to_vec().into()), Values::Int64(keys.to_vec().into())];
                        let columns = columns.map(|values| Column::dense(values, 2));
                        let strip = Strip { chunk: &chunk, cells: 0..4, selected: Some(&selected), columns: &columns };
                        into.update(&strip).unwrap();
                    };
                let new = || build(&spec, Place::Whole, vec![1, 1].into()).unwrap();
                let (mut first, mut second, mut merger) = (new(), new(), new());
                fold(&mut *first, 0, [5, 7, -9, 1], [900, -2, 900, 3], [1, 1, 1, 0]);
                fold(&mut *first, 1, [1; 4], [1; 4], [0; 4]);
                fold(&mut *second, 0, [2, 4, 6, 8], [40, 900, -2, 40], [1; 4]);
                for state in [first.close(1).unwrap(), second.close(1).unwrap()].into_iter().flatten() {
                    merger.merge(state).unwrap();
                }
                assert!(merger.state_bytes() <= 2 * state_bytes(&spec, Place::Whole).unwrap());
                let tables = [0, 1].map(|group| {
                    let state = merger.take(group).unwrap();
                    let ResultData::Table(table) = merger.finish(state).unwrap().data else { panic!("no table") };
                    table
                });
                assert_eq!(merger.state_bytes(), 0);
                tables
            };
            let [narrow, wide] = [DENSE, DENSE + 1].map(of);
            assert_eq!(narrow, wide, "{function:?}");
            assert_eq!(narrow.map(|table| table.num_rows()), [3, 0]);
        }
    }

    #[test]
    fn a_wide_state_with_keys_that_cannot_be_is_refused() {
        let key = KeyLayout::Range { column: 1, low: 0, len: DENSE as u32 + 1, value_type: ValueType::Int64 };
        let spec = spec(&[("key", key)], aggregate(Function::Count, ValueType::Int64), ValueType::Int8);
        let mut one = build(&spec, Place::Whole, vec![1].into()).unwrap();
        for keys in [vec![1, 1], vec![0, DENSE as u32 + 1], vec![3]] {
            fold(&mut *one, Values::Int8(vec![0; 4].into()), [1, 2, 1, 2], [1; 4]).unwrap();
            let mut state = one.take(0).unwrap();
            *state.columns.last_mut().unwrap() = Values::UInt32(keys.into());
            assert_eq!(one.merge(state).unwrap_err().kind, ErrorKind::Internal);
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
        refused(&[("field", labels()), ("zone", labels())], count(), Place::Whole, "field, zone");
        let key = KeyLayout::Range { column: 0, low: 0, len: 1, value_type: ValueType::Float32 };
        refused(&[("key", key)], count(), Place::Whole, "the key key, a range of float32");
        refused(&[], aggregate(Function::Mean, ValueType::Bool), Place::Whole, "found: an aggregate as bool");
    }
}
