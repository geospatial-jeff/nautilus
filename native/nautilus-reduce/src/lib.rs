// Owner: package 8 (reductions).
//! The state layouts of `group_by`, and the loops that fold strips into them.
//!
//! The state of one group is a set of *parts*, such as a sum and a count, each an array with one entry per *slot*. A
//! slot is what the key that varies within a split selects: a cell of a block, a place along an axis, a label, a value
//! of a narrow range. Which slots a strip touches is worked out once per strip ([`Slots`]), and the parts are then
//! folded one after the other ([`kernels`]). That is why the layouts do not multiply with the aggregates.
//!
//! A value of a [`KeyLayout::Hashed`] gets its slot when it is first found ([`Table`]), so the parts have an entry only
//! for those that occur. An instance of the scan holds at most [`SCAN_KEYS`] of them. What it finds is divided by
//! bucket when it goes to the keepers, so each of those has a table that is small and that no other needs. A bucket with
//! more values than were paid for writes them out ([`spilled`]).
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
mod spilled;
mod table;

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow::array::{ArrayRef, RecordBatch, UInt32Array};
use arrow::compute::take;
use nautilus_core::physical::{Aggregate, Function, KeyLayout, Place, ReductionSpec};
use nautilus_core::{
    Column, Error, Lease, Rank, Reduction, Result, ResultData, ResultPart, STRIP_CELLS, Shape, Spill, State, Strip,
    ValueType, Values,
};

use kernels::{Kept, Run, Slots};
use spilled::{Merging, Object};
use table::{MOST_BUCKETS, Table, bucket};

/// The most values of a hashed key that an instance of the scan holds of one group. Half of it made 90,000 values take 1.4
/// to 1.8 times as long, and twice of it gained nothing on 8 threads.
pub const SCAN_KEYS: usize = 1 << 17;

/// The mean length from which on the runs of a hashed key are folded as runs, which adds up many cells at a time. Three
/// aggregates of 20 million rows with 90,000 keys took 1.2 times as long that way with runs of 2, the same with 4, and 0.9,
/// 0.8 and 0.3 times as long with 6, 8 and 1000. DuckDB begins at 6.
const LONG_RUN: usize = 4;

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

/// Builds the reduction for one place. `closes` are the closing ranks of the groups there. A bucket writes to `spill` what
/// it has no room for, and without one that is an error.
pub fn build(
    spec: &Arc<ReductionSpec>,
    place: Place,
    closes: Arc<[Rank]>,
    spill: Option<Arc<dyn Spill>>,
) -> Result<Box<dyn Reduction>> {
    Ok(Box::new(Fold::new(spec.clone(), place, Layout::new(spec, place)?, closes, spill)))
}

/// Bytes that one group takes at a place, from its first strip until its result is written: its state, and for a
/// block the masks, copies and casts that `finish` makes of it. The rows that `finish` makes for a table are not
/// counted.
///
/// This is where a plan is refused that this crate cannot reduce, for its keys, its types or its casts.
pub fn state_bytes(spec: &ReductionSpec, place: Place) -> Result<u64> {
    let layout = Layout::new(spec, place)?;
    let mut per_slot = layout.bytes_per_slot();
    if layout.hashed.is_some() {
        // In the scan a second time for what was found before a split and overflows in it. For its own cells the split
        // pays ([`overflow_bytes`]).
        let copies = if place == Place::Whole { 2 } else { 1 };
        per_slot = copies * per_slot + Table::BYTES_PER_KEY;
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

/// The most bytes that each cell of a split adds to what overflows while the scan folds it: those of a new value. A
/// split can fill the table of an instance many times before a keeper takes anything in.
pub fn overflow_bytes(spec: &ReductionSpec) -> Result<u64> {
    if !matches!(spec.keys[..], [(_, KeyLayout::Hashed { .. })]) {
        return Ok(0);
    }
    Ok(Layout::new(spec, Place::Whole)?.bytes_per_slot() as u64)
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
    /// The column of a hashed key and the number of its buckets.
    hashed: Option<(usize, u32)>,
    /// Cells of the block, if the slots are its cells: 1 along the items' own dimension, over which it folds.
    block: Option<Shape>,
    parts: Vec<Part>,
    /// One per aggregate.
    sources: Vec<Source>,
}

impl Layout {
    fn new(spec: &ReductionSpec, place: Place) -> Result<Layout> {
        let (slots, block) = Layout::slots(spec, place)?;
        let hashed = match spec.keys[..] {
            [(_, KeyLayout::Hashed { column, buckets, .. })] => Some((column, buckets)),
            _ => None,
        };
        let mut layout = Layout { slots, hashed, block, parts: vec![], sources: vec![] };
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
            (_, [(name, KeyLayout::Hashed { column, value_type, buckets, most })]) => {
                if !is_integer(*value_type) || type_of(spec, *column)? != *value_type {
                    return refused(format!("the key {name} of type {}", value_type.name()));
                }
                if !buckets.is_power_of_two() || *buckets > MOST_BUCKETS {
                    return Err(Error::internal(format!("the key {name} in {buckets} buckets")));
                }
                match place {
                    Place::Whole => SCAN_KEYS.min(most.saturating_mul(*buckets as usize)).max(2 * STRIP_CELLS),
                    _ => *most,
                }
            }
            (Place::Bucket(_), _) => return Err(Error::internal("a bucket of a key that is not hashed")),
            (Place::Whole, [(name, key)]) => match key {
                KeyLayout::Cell { .. } => return refused(format!("the scan cannot hold a value per {name}")),
                KeyLayout::Axis { dimension, values, .. } if *dimension < dimensions => values.len(),
                KeyLayout::Raster(labels) if dimensions >= 2 => labels.values.len(),
                KeyLayout::Range { column, value_type, len, .. } => {
                    if !is_integer(*value_type) || type_of(spec, *column)? != *value_type {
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

    /// Bytes of a slot in all parts, and of its key if the state has it.
    fn bytes_per_slot(&self) -> usize {
        let parts: usize = self.parts.iter().map(|part| part.value_type.size()).sum();
        parts + if self.hashed.is_some() { size_of::<u64>() } else { 0 }
    }

    /// The types of the columns of a state.
    fn columns(&self) -> Vec<ValueType> {
        let parts = self.parts.iter().map(|part| part.value_type);
        parts.chain(self.hashed.map(|_| ValueType::UInt64)).collect()
    }

    fn empty(&self) -> Group {
        if self.hashed.is_some() {
            // Room for all slots from the start: memory that nothing was written to costs nothing, and an array that
            // grew would be copied and need twice its size.
            let parts = self.parts.iter().map(|part| Values::with_capacity(part.value_type, self.slots));
            return Group { parts: parts.collect(), table: Some(Table::with_capacity(self.slots)) };
        }
        let empty = |part: &Part| match part.kind {
            Kind::Sum | Kind::Count | Kind::Seen => Values::zeros(part.value_type, self.slots),
            Kind::Min | Kind::Max => {
                let mut state = Values::with_capacity(part.value_type, self.slots);
                part.lengthen(&mut state, self.slots);
                state
            }
        };
        Group { parts: self.parts.iter().map(empty).collect(), table: None }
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
    /// The keys of the slots, if they are hashed.
    table: Option<Table>,
}

impl Group {
    /// The columns of its state: the parts, and last the keys.
    fn into_columns(self) -> Vec<Values<'static>> {
        let mut columns = self.parts;
        columns.extend(self.table.map(|table| Values::UInt64(table.into_keys().into())));
        columns
    }

    fn into_state(self, group: u32, place: Place) -> State {
        State { group, place, columns: self.into_columns(), lease: Lease::none() }
    }

    /// How many keys its table has.
    fn found(&self) -> usize {
        self.table.as_ref().map_or(0, Table::len)
    }

    /// Writes the slots of these keys into `slots`, for a hashed layout. New ones get a slot in every part. Returns what
    /// [`Table::number`] does.
    fn number(&mut self, keys: &[u64], kept: Kept<'_>, layout: &Layout, slots: &mut Vec<u32>) -> Result<usize> {
        let table = self.table.as_mut().ok_or_else(|| Error::internal("a hashed key without a table"))?;
        let runs = table.number(keys, kept, slots);
        layout.parts.iter().zip(&mut self.parts).for_each(|(part, state)| part.lengthen(state, table.len()));
        Ok(runs)
    }

    /// Takes out what it holds as one state per bucket that has any, and keeps its memory.
    fn divide(&mut self, group: u32, buckets: u32) -> Vec<State> {
        let Some(table) = &mut self.table else { return vec![] };
        let mut slots = vec![vec![]; buckets as usize];
        (0..).zip(table.keys()).for_each(|(slot, &key)| slots[bucket(key, buckets) as usize].push(slot));
        let filled = (0..).zip(&slots).filter(|(_, slots)| !slots.is_empty());
        let states = filled.map(|(bucket, slots): (u32, &Vec<u32>)| {
            let mut columns: Vec<_> = self.parts.iter().map(|part| kernels::gather(part, slots)).collect();
            columns
                .push(Values::UInt64(slots.iter().map(|&slot| table.keys()[slot as usize]).collect::<Vec<_>>().into()));
            State { group, place: Place::Bucket(bucket), columns, lease: Lease::none() }
        });
        let states = states.collect();
        self.parts.iter_mut().for_each(kernels::clear);
        table.clear();
        states
    }
}

fn is_integer(value_type: ValueType) -> bool {
    !matches!(value_type, ValueType::Bool | ValueType::Float32 | ValueType::Float64)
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
    /// The keys that their tables have together.
    found: u64,
    spill: Option<Arc<dyn Spill>>,
    /// What was written there of each group that is open, or closed and not finished.
    written: BTreeMap<u32, Vec<Object>>,
    buffers: Buffers,
}

/// What is worked out per strip.
#[derive(Default)]
struct Buffers {
    slots: SlotBuffers,
    /// The keys of a hashed layout, and their slots.
    keys: Vec<u64>,
    numbered: Vec<u32>,
    runs: Vec<Run>,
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
        // Their slots are not known before the group is.
        KeyLayout::Hashed { .. } => Err(Error::internal("a hashed key has no slots yet")),
    }
}

fn outside_the_range(name: &str) -> Error {
    Error::data(format!("{name} has values outside the range that the file states"))
}

impl Fold {
    fn new(
        spec: Arc<ReductionSpec>,
        place: Place,
        layout: Layout,
        closes: Arc<[Rank]>,
        spill: Option<Arc<dyn Spill>>,
    ) -> Fold {
        let groups = (0..spec.groups).map(|_| None).collect();
        let (written, buffers) = (BTreeMap::new(), Buffers::default());
        Fold { spec, place, layout, closes, groups, open: 0, found: 0, spill, written, buffers }
    }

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
        let is_hashed = self.layout.hashed.is_some();
        let slots = if is_hashed { state.columns.last().map_or(0, |keys| keys.len()) } else { self.layout.slots };
        let types = state.columns.iter().map(|part| (part.value_type(), part.len()));
        let own = self.layout.columns().into_iter().map(|value_type| (value_type, slots));
        if state.group as usize >= self.groups.len() || state.place != self.place || !types.eq(own) {
            return Err(Error::internal("a state of another reduction"));
        }
        Ok(state.group as usize)
    }

    /// The group with this number, which is open no more.
    fn take_out(&mut self, group: usize) -> Option<Group> {
        let of = self.groups.get_mut(group)?.take()?;
        self.open -= 1;
        self.found -= of.found() as u64;
        Some(of)
    }

    /// The buckets into which an instance of the scan divides what it has folded; `None` if it does not.
    fn buckets(&self) -> Option<u32> {
        self.layout.hashed.filter(|_| self.place == Place::Whole).map(|(_, buckets)| buckets)
    }

    /// Makes sure that a bucket has room for this many more keys, if it can write out those that it has.
    fn make_room(&mut self, group: usize, more: usize) -> Result<()> {
        let is_full = |of: &Group| of.found() > 0 && of.found() + more > self.layout.slots;
        let (Some(spill), true) = (self.spill.clone(), self.groups[group].as_ref().is_some_and(is_full)) else {
            return Ok(());
        };
        if let Some(of) = self.take_out(group) {
            self.written.entry(group as u32).or_default().push(spilled::write(of.into_columns(), &*spill)?);
        }
        Ok(())
    }

    /// Adds some rows of a state.
    fn add(&mut self, group: usize, columns: &[Values<'_>]) -> Result<()> {
        if let (true, Some(Values::UInt64(keys))) = (self.layout.hashed.is_some(), columns.last()) {
            self.make_room(group, keys.len())?;
        }
        let own = self.groups[group].get_or_insert_with(|| {
            self.open += 1;
            self.layout.empty()
        });
        let numbered = &mut self.buffers.numbered;
        let slots = match columns.last() {
            Some(Values::UInt64(keys)) if self.layout.hashed.is_some() => {
                let before = own.found();
                own.number(keys, None, &self.layout, numbered)?;
                self.found += (own.found() - before) as u64;
                if own.found() > self.layout.slots {
                    return Err(Error::memory(format!(
                        "group_by {}: the state of its values does not fit into the memory limit, also not a part at a \
                         time. Raise the limit, or run on more processes",
                        self.spec.keys.first().map_or("", |(name, _)| name)
                    )));
                }
                Slots::Index(numbered)
            }
            _ => Slots::Cells(0),
        };
        for (at, ((part, into), from)) in self.layout.parts.iter().zip(&mut own.parts).zip(columns).enumerate() {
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

    /// The rows of one group: its slots that have any, with their keys.
    fn table(&self, group: u32, mut parts: Vec<Values<'static>>) -> Result<RecordBatch> {
        let schema = self.spec.table_schema().ok_or_else(|| Error::internal("cells are not rows"))?;
        let keys = if self.layout.hashed.is_some() { parts.pop() } else { None };
        let mut seen = vec![0; parts.first().map_or(0, |part| part.len())];
        for (part, state) in self.layout.parts.iter().zip(&parts) {
            if matches!(part.kind, Kind::Count | Kind::Seen) {
                kernels::mark(state, &mut seen);
            }
        }
        let has_rows = |slot: &u32| seen[*slot as usize] != 0;
        let rows = UInt32Array::from_iter_values((0..seen.len() as u32).filter(has_rows));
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
                    let keys = rows.values().iter().map(|&slot| low.wrapping_add(slot as i64));
                    let keys: Vec<i64> = keys.collect();
                    let keys = kernels::cast(&Values::Int64(keys.into()), None, *value_type);
                    keys.ok_or_else(|| Error::internal("a range beyond the type of its key"))?.to_arrow(None)
                }
                KeyLayout::Hashed { value_type, .. } => match &keys {
                    Some(Values::UInt64(keys)) => {
                        take(&kernels::narrow(keys, *value_type).to_arrow(None), &rows, None)?
                    }
                    _ => return Err(Error::internal("a state without its keys")),
                },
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
        let Buffers { slots, keys, numbered, runs, masks } = &mut self.buffers;
        let (slots, rows) = match self.layout.hashed {
            None => match find(&self.spec, &self.layout, slots, strip)? {
                Some((slots, rows)) => (Some(slots), rows),
                None => return Ok(()),
            },
            Some((column, _)) => {
                let Column { values, valid, .. } = &strip.columns[column];
                kernels::widen(values, keys);
                let rows = valid.as_ref().map(|valid| {
                    both(strip.selected, valid, &mut slots.rows);
                    &slots.rows[..]
                });
                (None, rows.or(strip.selected))
            }
        };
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
            Some(slots) => slots,
            None => {
                let before = state.found();
                let found_runs = state.number(keys, rows, &self.layout, numbered)?;
                self.found += (state.found() - before) as u64;
                if state.found() == 0 {
                    // The filter has dropped every row so far, and the kernels look at the slots of those too.
                    return Ok(());
                }
                if found_runs * LONG_RUN <= numbered.len() {
                    let mut at = 0;
                    runs.clear();
                    runs.extend(numbered.chunk_by(|one, two| one == two).map(|run| {
                        at += run.len() as u32;
                        (at - run.len() as u32, at, run[0])
                    }));
                    Slots::Runs(runs)
                } else {
                    Slots::Index(numbered)
                }
            }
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

    fn overflow(&mut self) -> Vec<State> {
        let Some(buckets) = self.buckets() else { return vec![] };
        // The next strip may have a new key in every cell.
        let most = self.layout.slots - STRIP_CELLS;
        if self.found <= most as u64 {
            return vec![];
        }
        let full = self.groups.iter_mut().zip(0..).filter_map(|(of, group)| Some((of.as_mut()?, group)));
        let mut states = vec![];
        for (of, group) in full.filter(|(of, _)| of.found() > most) {
            self.found -= of.found() as u64;
            states.extend(of.divide(group, buckets));
        }
        states
    }

    fn merge(&mut self, state: State) -> Result<()> {
        let group = self.check_state(&state)?;
        if self.layout.hashed.is_none() {
            if self.groups[group].is_none() {
                self.groups[group] = Some(Group { parts: state.columns, table: None });
                self.open += 1;
                return Ok(());
            }
            return self.add(group, &state.columns);
        }
        // In pieces, so that a state of many known keys does not make room for as many new ones.
        let rows = state.columns.first().map_or(0, |part| part.len());
        for from in (0..rows).step_by(STRIP_CELLS) {
            let piece = from..rows.min(from + STRIP_CELLS);
            self.add(group, &state.columns.iter().map(|column| column.slice(piece.clone())).collect::<Vec<_>>())?;
        }
        Ok(())
    }

    fn close(&mut self, mark: Rank) -> Result<Vec<State>> {
        let closes = self.closes.clone();
        let closing = (0..).zip(closes.iter()).filter(|(_, rank)| **rank <= mark);
        let mut states = vec![];
        for (group, _) in closing {
            let Some(mut of) = self.take_out(group as usize) else { continue };
            match self.buckets() {
                Some(buckets) => states.extend(of.divide(group, buckets)),
                None => states.push(of.into_state(group, self.place)),
            }
        }
        Ok(states)
    }

    fn take(&mut self, group: u32) -> Option<State> {
        let of = self.take_out(group as usize)?;
        Some(of.into_state(group, self.place))
    }

    fn finish(&mut self, state: State) -> Result<ResultPart> {
        self.check_state(&state)?;
        let data = match (self.place, self.layout.block, self.written.remove(&state.group), &self.spill) {
            (Place::Block(block), Some(shape), ..) => {
                ResultData::Block { group: state.group, block, shape, columns: self.results(state.columns)? }
            }
            (.., Some(mut objects), Some(spill)) => {
                objects.push(spilled::write(state.columns, &**spill)?);
                let mut layout = Layout::new(&self.spec, self.place)?;
                // The other half of what was paid is for the table that is made of them. `fold` needs room for the keys
                // that it has and for a strip of new ones, which is all of the smallest bucket.
                layout.slots = (layout.slots / 2).max(2 * STRIP_CELLS);
                let fold = Fold::new(self.spec.clone(), self.place, layout, self.closes.clone(), None);
                ResultData::Tables(Box::new(Merging::new(fold, state.group, objects, spill.clone())))
            }
            _ => ResultData::Table(self.table(state.group, state.columns)?),
        };
        Ok(ResultPart { data, lease: state.lease })
    }

    fn state_bytes(&self) -> u64 {
        let slots = if self.layout.hashed.is_some() { self.found } else { self.open * self.layout.slots as u64 };
        slots * self.layout.bytes_per_slot() as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::AsArray;
    use arrow::datatypes::Int64Type;
    use nautilus_core::physical::{Labels, NEVER};
    use nautilus_core::telemetry::{EventLog, StoreRecorder, Tier};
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
                    let mut full = build(&spec, place, vec![1].into(), None).unwrap();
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
                let mut folded = build(&spec, place, vec![1, 2, 3].into(), None).unwrap();
                fold(&mut *folded, item, value);
                folded.close(3).unwrap().remove(0)
            };
            let bytes = |state: &State| state.columns.iter().map(|part| part.as_bytes().to_vec()).collect::<Vec<_>>();

            let mut merger = build(&spec, place, vec![NEVER; 3].into(), None).unwrap();
            assert!(merger.take(0).is_none(), "nothing was merged yet");
            for (item, value) in [(2, 5), (0, 1), (2, 7), (0, 2)] {
                merger.merge(part(item, value)).unwrap();
            }
            let held = merger.state_bytes();
            assert!(held > 0 && merger.close(NEVER - 1).unwrap().is_empty(), "no mark closes a group of a merger");
            assert!(merger.take(1).is_none() && merger.take(3).is_none(), "a group without a part, and no group");

            let taken = merger.take(2).unwrap();
            assert_eq!((taken.group, taken.place, taken.lease.bytes()), (2, place, 0));
            assert_eq!(merger.state_bytes(), held / 2, "the other group stays");
            assert!(merger.take(2).is_none(), "a group is taken out once");
            // The same as one reduction that folded both parts itself.
            let mut whole = build(&spec, place, vec![1, 2, 3].into(), None).unwrap();
            fold(&mut *whole, 2, 5);
            fold(&mut *whole, 2, 7);
            assert_eq!(bytes(&taken), bytes(&whole.close(3).unwrap().remove(0)));
            merger.finish(taken).unwrap();

            assert_eq!(merger.take(0).unwrap().group, 0);
            assert_eq!(merger.state_bytes(), 0);
        }
    }

    fn hashed(buckets: u32, most: usize) -> Arc<ReductionSpec> {
        let key = KeyLayout::Hashed { column: 1, value_type: ValueType::Int64, buckets, most };
        spec(&[("key", key)], aggregate(Function::Sum, ValueType::Int64), ValueType::Int64)
    }

    /// Every key comes twice, far apart, so the scan has sent most of them on before it meets them again. In the last
    /// cases the buckets hold a small part of them, once so small that one division has more than can be merged at once.
    #[test]
    fn more_values_than_the_scan_holds_come_together_in_the_buckets() {
        const KEYS: i64 = 400_000;
        for (buckets, room) in [(1, KEYS), (4, KEYS), (64, KEYS), (64, 2048), (4, 20_000), (1, 3000)] {
            let spec = hashed(buckets, room as usize);
            let written = Arc::new(StoreRecorder::new(Arc::new(EventLog::new(Tier::Off, 0))));
            let spill = nautilus_store::spill(None, Some(written.clone())).unwrap();
            let mut scan = build(&spec, Place::Whole, vec![1].into(), None).unwrap();
            let keep = |place| build(&spec, place, vec![1].into(), Some(spill.clone())).unwrap();
            let mut keepers: Vec<_> = spec.kept_at().into_iter().map(keep).collect();
            let mut merge = |state: State| {
                let Place::Bucket(bucket) = state.place else { panic!("{:?}", state.place) };
                let keeper = &mut keepers[bucket as usize];
                keeper.merge(state).unwrap();
                assert!(keeper.state_bytes() <= state_bytes(&spec, Place::Bucket(bucket)).unwrap());
            };
            let (most, mut overflows, mut sent) = (state_bytes(&spec, Place::Whole).unwrap(), 0, 0);
            for first in (0..KEYS).chain(0..KEYS).step_by(4) {
                let keys = [0, 1, 2, 3].map(|at| (first + at) * 1_000_003 - 7);
                fold(&mut *scan, Values::Int64(vec![first; 4].into()), keys, [1, 1, 0, 1]).unwrap();
                assert!(scan.state_bytes() <= most / 2);
                let states = scan.overflow();
                let bytes = |state: &State| state.columns.iter().map(|part| part.as_bytes().len() as u64).sum::<u64>();
                sent += states.iter().map(bytes).sum::<u64>();
                overflows += !states.is_empty() as usize;
                states.into_iter().for_each(&mut merge);
            }
            assert!(overflows > 3);
            let paid = most / 2 + 8 * KEYS as u64 * overflow_bytes(&spec).unwrap();
            assert!(sent <= paid, "{sent} bytes overflowed and {paid} were paid for");
            scan.close(1).unwrap().into_iter().for_each(&mut merge);
            assert_eq!(scan.state_bytes(), 0);

            let mut rows = vec![];
            for keeper in &mut keepers {
                for state in keeper.close(1).unwrap() {
                    let mut add = |table: RecordBatch| {
                        let column = |at: usize| table.column(at).as_primitive::<Int64Type>().values().to_vec();
                        rows.extend(column(0).into_iter().zip(column(1)));
                    };
                    match keeper.finish(state).unwrap().data {
                        ResultData::Table(table) => add(table),
                        ResultData::Tables(mut tables) => {
                            while let Some(table) = tables.next().unwrap() {
                                assert!(table.num_rows() > 0 && table.num_rows() <= 2048.max(room as usize / 2));
                                add(table);
                            }
                        }
                        ResultData::Block { .. } => panic!("no table"),
                    }
                }
            }
            assert_eq!(written.spill_bytes_written.value() == 0, room == KEYS);
            rows.sort_unstable();
            let kept = (0..KEYS).filter(|key| key % 4 != 2);
            assert!(
                rows.into_iter().eq(kept.map(|key| (key * 1_000_003 - 7, 2 * (key / 4 * 4)))),
                "{buckets} buckets of {room} values"
            );
        }
    }

    #[test]
    fn a_bucket_with_more_values_than_were_paid_for_is_an_error_of_memory() {
        let spec = hashed(1, 3);
        let part = |keys| {
            let mut scan = build(&spec, Place::Whole, vec![1].into(), None).unwrap();
            fold(&mut *scan, Values::Int64(vec![1; 4].into()), keys, [1; 4]).unwrap();
            scan.close(1).unwrap().remove(0)
        };
        let mut keeper = build(&spec, Place::Bucket(0), vec![1].into(), None).unwrap();
        keeper.merge(part([5, 6, 7, 5])).unwrap();
        keeper.merge(part([7, 6, 5, 5])).unwrap();
        let error = keeper.merge(part([5, 6, 7, 8])).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Memory);
        assert!(error.message.contains("group_by key"), "{error:?}");
    }

    #[test]
    fn a_state_of_another_bucket_or_without_its_keys_is_refused() {
        let spec = hashed(2, 10);
        let part = || {
            let mut scan = build(&spec, Place::Whole, vec![1].into(), None).unwrap();
            fold(&mut *scan, Values::Int64(vec![1; 4].into()), [1; 4], [1; 4]).unwrap();
            scan.close(1).unwrap().remove(0)
        };
        let Place::Bucket(own) = part().place else { panic!("no bucket") };
        let mut keeper = build(&spec, Place::Bucket(1 - own), vec![1].into(), None).unwrap();
        assert_eq!(keeper.merge(part()).unwrap_err().kind, ErrorKind::Internal);
        let mut keeper = build(&spec, Place::Bucket(own), vec![1].into(), None).unwrap();
        let mut state = part();
        state.columns.pop();
        assert_eq!(keeper.merge(state).unwrap_err().kind, ErrorKind::Internal);
        keeper.merge(part()).unwrap();
    }

    #[test]
    fn a_key_outside_its_range_is_an_error_unless_its_cell_is_dropped() {
        for (low, below) in [(5, 4), (0, -1), (i64::MIN, i64::MAX), (i64::MAX - 1, i64::MIN)] {
            let key = KeyLayout::Range { column: 1, low, len: 2, value_type: ValueType::Int64 };
            let spec = spec(&[("key", key)], aggregate(Function::Count, ValueType::Int64), ValueType::Int8);
            let mut one = build(&spec, Place::Whole, vec![1].into(), None).unwrap();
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
