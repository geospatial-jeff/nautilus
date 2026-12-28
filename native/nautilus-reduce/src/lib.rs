// Owner: package 8 (reductions).
//! The state layouts of `group_by`, and the loops that fold strips into them.
//!
//! The state of one group is a set of *parts*, such as a sum and a count, each an array with one entry per *slot*. A
//! slot is what the keys that vary within a split select: a cell of a block, a place along an axis, a label, a value
//! of a narrow range. Which slots a strip touches is worked out once per strip ([`Slots`]), and each part then has
//! its own loop per kind of slot ([`kernels`]). That is why the layouts do not multiply with the aggregates.
//!
//! What must hold here:
//!
//! - [`state_bytes`] is what the reader pays, so no layout may allocate more for a group than it says.
//! - Aggregates of one column share their count. It is what tells a missing result from the value 0.
//! - A count that does not fit its type is an error, never a wrapped number.
//!
//! Built so far is what the target jobs need: one key of any layout but `Cell`, or a `Cell` key for every dimension of
//! the block; sum, mean, min and max of floats; counts of type uint16, int64 and uint64. Values that are missing are
//! an error.

mod kernels;

use std::sync::Arc;

use arrow::array::{ArrayRef, RecordBatch, UInt32Array};
use arrow::compute::take;
use arrow::datatypes::{Field, Schema};
use nautilus_core::physical::{Function, KeyLayout, Place, ReductionSpec};
use nautilus_core::{
    Column, Error, Lease, Rank, Reduction, Result, ResultData, ResultPart, Shape, State, Strip, ValueType, Values,
};

use kernels::Slots;

/// Builds the reduction for one place. `closes` are the closing ranks of the groups there.
pub fn build(spec: &Arc<ReductionSpec>, place: Place, closes: Arc<[Rank]>) -> Result<Box<dyn Reduction>> {
    let layout = Layout::new(spec, place)?;
    let groups = (0..spec.groups).map(|_| None).collect();
    Ok(Box::new(Fold { spec: spec.clone(), place, layout, closes, groups, index: vec![] }))
}

/// Bytes that one group takes at a place, from its first strip until its result is written.
pub fn state_bytes(spec: &ReductionSpec, place: Place) -> Result<u64> {
    let layout = Layout::new(spec, place)?;
    // `finish` makes a mask for every aggregate of a block that can be missing.
    let masks = match place {
        Place::Whole => 0,
        Place::Block(_) => spec.aggregates.iter().filter(|a| a.function != Function::Count).count(),
    };
    let per_slot = layout.parts.iter().map(|part| part.value_type.size()).sum::<usize>() + masks;
    Ok((layout.slots * per_slot) as u64)
}

/// One array of the state.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Part {
    kind: Kind,
    column: Option<usize>,
    value_type: ValueType,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Sum,
    Min,
    Max,
    Count,
}

/// What follows from the spec and the place, before any cell is seen.
struct Layout {
    slots: usize,
    /// Cells of the block, if the slots are its cells.
    block: Option<Shape>,
    parts: Vec<Part>,
    /// Per aggregate the part with its values, and the count of its column.
    of_aggregate: Vec<(usize, usize)>,
}

impl Layout {
    fn new(spec: &ReductionSpec, place: Place) -> Result<Layout> {
        let cells = |(_, key): &&(String, KeyLayout)| matches!(key, KeyLayout::Cell { .. });
        let (slots, block) = match (place, &spec.keys[..]) {
            (Place::Block(block), keys) if !keys.is_empty() && keys.iter().filter(cells).count() == keys.len() => {
                let wanted: Vec<_> = (0..spec.grid.axes.len()).filter(|d| Some(*d) != spec.grid.item_axis).collect();
                let given = keys.iter().filter_map(|(_, key)| match key {
                    KeyLayout::Cell { dimension } => Some(*dimension),
                    _ => None,
                });
                if !given.eq(wanted.iter().copied()) {
                    return Err(Error::unsupported(
                        "grouping by some of the dimensions of a cell, or in another order",
                    ));
                }
                let shape = spec.grid.shape(0, block);
                (shape.cells(), Some(shape))
            }
            (Place::Whole, []) => (1, None),
            (Place::Whole, [(name, key)]) => {
                let slots = key.group_count();
                (slots.ok_or_else(|| Error::unsupported(format!("the scan cannot hold a value per {name}")))?, None)
            }
            _ => return Err(Error::unsupported("this combination of keys that vary within a split")),
        };
        let mut layout = Layout { slots, block, parts: vec![], of_aggregate: vec![] };
        // The user's counts first, because they set the type that the others then share.
        for aggregate in spec.aggregates.iter().filter(|a| a.function == Function::Count) {
            if !matches!(aggregate.result, ValueType::UInt16 | ValueType::Int64 | ValueType::UInt64) {
                return Err(Error::unsupported(format!("a count of type {}", aggregate.result.name())));
            }
            layout.part(Part { kind: Kind::Count, column: aggregate.column, value_type: aggregate.result });
        }
        for aggregate in &spec.aggregates {
            let column = aggregate.column;
            let count = layout.part(Part { kind: Kind::Count, column, value_type: ValueType::Int64 });
            let (kind, value_type) = match aggregate.function {
                Function::Count => {
                    let found = Part { kind: Kind::Count, column, value_type: aggregate.result };
                    if layout.parts[count] != found {
                        return Err(Error::unsupported("counts of one column with two types"));
                    }
                    layout.of_aggregate.push((count, count));
                    continue;
                }
                Function::Sum | Function::Mean => (Kind::Sum, ValueType::Float64),
                Function::Min => (Kind::Min, aggregate.result),
                Function::Max => (Kind::Max, aggregate.result),
            };
            if !matches!(value_type, ValueType::Float32 | ValueType::Float64)
                || (kind == Kind::Sum && aggregate.result != value_type)
            {
                let what = format!("{:?} with a result of type {}", aggregate.function, aggregate.result.name());
                return Err(Error::unsupported(what));
            }
            let values = layout.part(Part { kind, column, value_type });
            layout.of_aggregate.push((values, count));
        }
        Ok(layout)
    }

    /// The place of a part, which is added unless one of its kind and column is there.
    fn part(&mut self, part: Part) -> usize {
        let same = |known: &Part| known.kind == part.kind && known.column == part.column;
        self.parts.iter().position(same).unwrap_or_else(|| {
            self.parts.push(part);
            self.parts.len() - 1
        })
    }

    fn empty(&self) -> Vec<Values<'static>> {
        let empty = |part: &Part| match (part.kind, part.value_type) {
            (Kind::Count, ValueType::UInt16) => Values::UInt16(vec![0; self.slots].into()),
            (Kind::Count, ValueType::UInt64) => Values::UInt64(vec![0; self.slots].into()),
            (Kind::Count, _) => Values::Int64(vec![0; self.slots].into()),
            (kind, value_type) => {
                let start = match kind {
                    Kind::Min => f64::INFINITY,
                    Kind::Max => f64::NEG_INFINITY,
                    _ => 0.0,
                };
                match value_type {
                    ValueType::Float32 => Values::Float32(vec![start as f32; self.slots].into()),
                    _ => Values::Float64(vec![start; self.slots].into()),
                }
            }
        };
        self.parts.iter().map(empty).collect()
    }
}

struct Fold {
    spec: Arc<ReductionSpec>,
    place: Place,
    layout: Layout,
    closes: Arc<[Rank]>,
    /// The parts of each group that is open and has been seen.
    groups: Vec<Option<Vec<Values<'static>>>>,
    /// The slot of each cell of the strip at hand, for keys that need one.
    index: Vec<u32>,
}

impl Fold {
    fn check_group(&self, state: &State) -> Result<usize> {
        let group = state.group as usize;
        if group >= self.groups.len() || state.columns.len() != self.layout.parts.len() {
            return Err(Error::internal("a state of another reduction"));
        }
        Ok(group)
    }

    /// The rows of one group: its slots that have any, with their keys.
    fn table(&self, group: u32, columns: Vec<Values<'static>>) -> Result<RecordBatch> {
        let mut seen = vec![0u8; self.layout.slots];
        for (part, cells) in self.layout.parts.iter().zip(&columns) {
            if part.kind == Kind::Count {
                kernels::mark_counted(cells, &mut seen);
            }
        }
        let rows = UInt32Array::from_iter_values((0..seen.len() as u32).filter(|&slot| seen[slot as usize] != 0));
        let (mut fields, mut found) = (vec![], vec![]);
        let mut push = |name: &str, column: ArrayRef, nullable| {
            fields.push(Field::new(name, column.data_type().clone(), nullable));
            found.push(column);
        };
        let of_group = UInt32Array::from(vec![group; rows.len()]);
        for (name, values) in &self.spec.group_keys {
            push(name, take(values, &of_group, None)?, true);
        }
        for (name, key) in &self.spec.keys {
            let column = match key {
                KeyLayout::Axis { values, .. } => take(values, &rows, None)?,
                KeyLayout::Raster(labels) => take(&labels.values, &rows, None)?,
                KeyLayout::Range { low, .. } => {
                    let keys: Vec<i64> = rows.values().iter().map(|&slot| low + slot as i64).collect();
                    Values::Int64(keys.into()).to_arrow(None)
                }
                KeyLayout::Cell { .. } => return Err(Error::internal("cells are not rows")),
            };
            push(name, column, false);
        }
        for (aggregate, column) in self.spec.aggregates.iter().zip(self.results(columns)) {
            let whole = column.values.to_arrow(column.valid.as_deref());
            push(&aggregate.name, take(&whole, &rows, None)?, aggregate.function != Function::Count);
        }
        Ok(RecordBatch::try_new(Arc::new(Schema::new(fields)), found)?)
    }

    /// One column per aggregate and one value per slot.
    fn results(&self, columns: Vec<Values<'static>>) -> Vec<Column<'static>> {
        let dimensions = self.layout.block.map_or(1, |shape| shape.len());
        let mut left = vec![0; columns.len()];
        self.layout.of_aggregate.iter().for_each(|(values, _)| left[*values] += 1);
        let valid = |count: usize| {
            let mut valid = vec![0; self.layout.slots];
            kernels::mark_counted(&columns[count], &mut valid);
            valid
        };
        let of = || self.layout.of_aggregate.iter().zip(&self.spec.aggregates);
        let masks: Vec<_> =
            of().map(|(&(_, count), a)| (a.function != Function::Count).then(|| valid(count).into())).collect();
        let mut columns: Vec<_> = columns.into_iter().map(Some).collect();
        let mut results = vec![];
        for ((&(values, count), aggregate), valid) in of().zip(masks) {
            // A part of a block is megabytes, so its last user gets it and only the others a copy.
            left[values] -= 1;
            let part = if left[values] == 0 && aggregate.function != Function::Count {
                columns[values].take()
            } else {
                columns[values].clone()
            };
            let Some(mut part) = part else { unreachable!("the last user takes it") };
            if let (Function::Mean, Some(counts)) = (aggregate.function, &columns[count]) {
                kernels::divide(&mut part, counts);
            }
            results.push(Column { valid, ..Column::dense(part, dimensions) });
        }
        results
    }
}

/// The slots of a strip's cells; `None` if none of them has a key. `index` is a buffer for them.
fn slots<'a>(
    spec: &'a ReductionSpec,
    layout: &Layout,
    index: &'a mut Vec<u32>,
    strip: &Strip<'_>,
) -> Result<Option<Slots<'a>>> {
    let first = strip.first();
    if let Some(block) = &layout.block {
        let slot = block.iter().zip(first.iter()).fold(0, |all, (n, at)| all * *n as usize + *at as usize);
        return Ok(Some(Slots::Cells(slot)));
    }
    let Some((name, key)) = spec.keys.first() else { return Ok(Some(Slots::One(0))) };
    let dimensions = first.len();
    let place = |dimension: usize| {
        spec.grid.origin(strip.chunk.item, strip.chunk.block)[dimension] as usize + first[dimension] as usize
    };
    match key {
        KeyLayout::Axis { dimension, group, .. } if dimension + 1 < dimensions => {
            let group = group[place(*dimension)];
            Ok((group != KeyLayout::MISSING).then_some(Slots::One(group as usize)))
        }
        KeyLayout::Raster(labels) if dimensions >= 2 => {
            Ok(Some(Slots::Runs { labels, row: place(dimensions - 2), column: place(dimensions - 1) }))
        }
        KeyLayout::Range { column, low, len, .. } => {
            let Values::Int64(cells) = &strip.columns[*column].values else {
                return Err(Error::unsupported(format!("the key {name}, which is not int64")));
            };
            index.clear();
            // As unsigned numbers, what lies below the range is above it.
            index.extend(cells.iter().map(|&v| (v.wrapping_sub(*low) as u64).min(u32::MAX as u64) as u32));
            if index.iter().fold(0, |all, &at| all.max(at)) >= *len {
                return Err(Error::data(format!("{name} has values outside the range that the file states")));
            }
            Ok(Some(Slots::Index(index)))
        }
        _ => Err(Error::unsupported(format!("the layout of the key {name}"))),
    }
}

impl Reduction for Fold {
    fn update(&mut self, strip: &Strip<'_>) -> Result<()> {
        if strip.columns.iter().any(|column| column.valid.is_some()) {
            return Err(Error::unsupported("aggregates cannot skip missing values yet"));
        }
        let group = self.spec.group_of_item[strip.chunk.item as usize] as usize;
        let mut parts = self.groups[group].take().unwrap_or_else(|| self.layout.empty());
        if let Some(slots) = slots(&self.spec, &self.layout, &mut self.index, strip)? {
            let (selected, cells) = (strip.selected, strip.cells.len());
            for (part, state) in self.layout.parts.iter().zip(&mut parts) {
                let values = part.column.map(|column| &strip.columns[column].values);
                match (part.kind, values) {
                    (Kind::Count, _) => kernels::count(&slots, selected, cells, state)?,
                    (Kind::Sum, Some(values)) => kernels::sum(&slots, selected, values, state)?,
                    (Kind::Min, Some(values)) => kernels::extreme::<false>(&slots, selected, values, state)?,
                    (Kind::Max, Some(values)) => kernels::extreme::<true>(&slots, selected, values, state)?,
                    (_, None) => return Err(Error::invalid("only a count needs no column")),
                }
            }
        }
        self.groups[group] = Some(parts);
        Ok(())
    }

    fn merge(&mut self, state: State) -> Result<()> {
        let group = self.check_group(&state)?;
        let Some(parts) = &mut self.groups[group] else {
            self.groups[group] = Some(state.columns);
            return Ok(());
        };
        for ((part, into), from) in self.layout.parts.iter().zip(parts).zip(&state.columns) {
            match part.kind {
                Kind::Count => kernels::merge_counts(into, from)?,
                Kind::Sum => kernels::sum(&Slots::Cells(0), None, from, into)?,
                Kind::Min => kernels::extreme::<false>(&Slots::Cells(0), None, from, into)?,
                Kind::Max => kernels::extreme::<true>(&Slots::Cells(0), None, from, into)?,
            }
        }
        Ok(())
    }

    fn close(&mut self, mark: Rank) -> Result<Vec<State>> {
        let block = match self.place {
            Place::Whole => None,
            Place::Block(block) => Some(block),
        };
        let closing =
            self.groups.iter_mut().zip(self.closes.iter()).enumerate().filter(|(_, (_, rank))| **rank <= mark);
        let states = closing.filter_map(|(group, (parts, _))| {
            parts.take().map(|columns| State { group: group as u32, block, columns, lease: Lease::none() })
        });
        Ok(states.collect())
    }

    fn finish(&self, state: State) -> Result<ResultPart> {
        self.check_group(&state)?;
        let data = match (state.block, self.layout.block) {
            (Some(block), Some(shape)) => {
                ResultData::Block { group: state.group, block, shape, columns: self.results(state.columns) }
            }
            _ => ResultData::Table(self.table(state.group, state.columns)?),
        };
        Ok(ResultPart { data, lease: state.lease })
    }

    fn state_bytes(&self) -> u64 {
        self.groups.iter().flatten().flatten().map(Values::bytes).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Array, AsArray, StringArray};
    use arrow::datatypes::{Float32Type, Float64Type, Int32Type, Int64Type, UInt16Type};
    use nautilus_core::physical::{Aggregate, Labels};
    use nautilus_core::{Axis, BlockGrid, Chunk, Native};
    use proptest::prelude::*;

    const HEIGHT: usize = 7;
    const WIDTH: usize = 1500;

    fn aggregate(name: &str, function: Function, result: ValueType) -> Aggregate {
        Aggregate { name: name.into(), function, column: Some(0), result }
    }

    /// Three items in two groups, one block, one column.
    fn spec(keys: Vec<(String, KeyLayout)>, aggregates: Vec<Aggregate>) -> Arc<ReductionSpec> {
        let axes = [HEIGHT, WIDTH].map(|n| Axis { starts: vec![0, n as u64] });
        Arc::new(ReductionSpec {
            group_of_item: vec![0, 1, 0].into(),
            group_keys: vec![("month".into(), Arc::new(StringArray::from(vec!["May", "June"])))],
            groups: 2,
            columns: vec![ValueType::Float32],
            keys,
            aggregates,
            grid: Arc::new(BlockGrid { axes: axes.into(), item_axis: None }),
        })
    }

    /// Folds the items in `parts` places and merges them.
    fn fold(spec: &Arc<ReductionSpec>, place: Place, items: &[(Vec<f32>, Vec<u8>)], parts: usize) -> Vec<ResultPart> {
        let build = || build(spec, place, vec![3, 2].into()).unwrap();
        let mut all: Vec<_> = (0..parts).map(|_| build()).collect();
        for (item, (values, selected)) in items.iter().enumerate() {
            let shape = Shape::new(&[HEIGHT as u32, WIDTH as u32]);
            let zero = Shape::zeros(2);
            let chunk = Chunk { item: item as u32, block: 0, offset: zero, shape, selected: None, columns: vec![] };
            for cells in chunk.strips() {
                let column = Column::dense(f32::values(&values[cells.clone()]), 2);
                let selected = Some(&selected[cells.clone()]);
                let strip = Strip { chunk: &chunk, cells, selected, columns: &[column] };
                all[item % parts].update(&strip).unwrap();
            }
        }
        let mut merger = build();
        for part in &mut all {
            assert!(part.close(1).unwrap().is_empty(), "nothing closes at rank 1");
            for state in part.close(3).unwrap() {
                merger.merge(state).unwrap();
            }
        }
        let closed = merger.close(3).unwrap();
        closed.into_iter().map(|state| merger.finish(state).unwrap()).collect()
    }

    fn items() -> impl Strategy<Value = Vec<(Vec<f32>, Vec<u8>)>> {
        any::<u64>().prop_map(|seed| {
            let mut state = seed | 1;
            let mut next = move || {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                state >> 40
            };
            let mut item = || {
                let value = |n: u64, kept: u8| if kept == 0 { f32::NAN } else { (n % 1000) as f32 / 8.0 - 60.0 };
                let selected: Vec<u8> = (0..HEIGHT * WIDTH).map(|_| (next() % 3 == 0) as u8).collect();
                (selected.iter().map(|&kept| value(next(), kept)).collect(), selected)
            };
            (0..3).map(|_| item()).collect()
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 20, ..Default::default() })]

        /// The dropped cells hold NaN, so a kernel that lets one through is found out.
        #[test]
        fn means_by_label(items in items(), run in 1usize..200, parts in 1usize..4) {
            let raster: Vec<i32> = (0..HEIGHT * WIDTH).map(|i| (i / run % 4) as i32).collect();
            let labels = Labels::new(&raster, [HEIGHT, WIDTH], Some(0)).unwrap();
            let means = vec![aggregate("mean", Function::Mean, ValueType::Float64), aggregate("n", Function::Count, ValueType::Int64)];
            let spec = spec(vec![("field".into(), KeyLayout::Raster(Arc::new(labels)))], means);
            for (group, part) in fold(&spec, Place::Whole, &items, parts).iter().enumerate() {
                let ResultData::Table(table) = &part.data else { panic!() };
                let fields = table.column(1).as_primitive::<Int32Type>();
                prop_assert_eq!(table.column(0).as_string::<i32>().value(0), ["May", "June"][group]);
                for (row, field) in fields.values().iter().enumerate() {
                    let of_group = items.iter().enumerate().filter(|(item, _)| (item % 2 == 1) == (group == 1));
                    let cells = of_group.flat_map(|(_, (values, selected))| values.iter().zip(selected).zip(&raster));
                    let kept: Vec<f64> = cells.filter(|((_, kept), label)| **kept != 0 && *label == field).map(|((v, _), _)| *v as f64).collect();
                    prop_assert_eq!(table.column(3).as_primitive::<Int64Type>().value(row), kept.len() as i64);
                    let mean = table.column(2).as_primitive::<Float64Type>().value(row);
                    prop_assert_eq!(mean, kept.iter().sum::<f64>() / kept.len() as f64);
                }
            }
        }

        #[test]
        fn largest_value_per_cell(items in items(), parts in 1usize..4) {
            let keys = [("y", 0), ("x", 1)].map(|(name, dimension)| (name.into(), KeyLayout::Cell { dimension }));
            let of = vec![aggregate("most", Function::Max, ValueType::Float32), aggregate("n", Function::Count, ValueType::UInt16)];
            let spec = spec(keys.into(), of);
            prop_assert_eq!(state_bytes(&spec, Place::Block(0)).unwrap() as usize, HEIGHT * WIDTH * 7);
            for (group, part) in fold(&spec, Place::Block(0), &items, parts).iter().enumerate() {
                let ResultData::Block { columns, .. } = &part.data else { panic!() };
                let columns: Vec<_> = columns.iter().map(|c| c.values.to_arrow(c.valid.as_deref())).collect();
                let (most, n) = (columns[0].as_primitive::<Float32Type>(), columns[1].as_primitive::<UInt16Type>());
                for cell in 0..HEIGHT * WIDTH {
                    let of_group = items.iter().skip(group).step_by(2);
                    let kept: Vec<f32> = of_group.filter(|(_, kept)| kept[cell] != 0).map(|(values, _)| values[cell]).collect();
                    prop_assert_eq!(n.value(cell) as usize, kept.len());
                    let expected = kept.iter().copied().reduce(f32::max);
                    prop_assert_eq!(most.is_valid(cell).then(|| most.value(cell)), expected);
                }
            }
        }
    }

    #[test]
    fn a_count_that_does_not_fit_is_an_error() {
        let of = vec![aggregate("n", Function::Count, ValueType::UInt16)];
        let keys = [("y", 0), ("x", 1)].map(|(name, dimension)| (name.into(), KeyLayout::Cell { dimension }));
        let spec = spec(keys.into(), of);
        let mut one = build(&spec, Place::Block(0), vec![3, 2].into()).unwrap();
        let count = |n: u16| State {
            group: 0,
            block: Some(0),
            columns: vec![u16::values(vec![n; HEIGHT * WIDTH])],
            lease: Lease::none(),
        };
        one.merge(count(65_000)).unwrap();
        assert!(one.merge(count(536)).unwrap_err().message.contains("uint16"));
        one.merge(count(535)).unwrap();
        let (shape, zero) = (Shape::new(&[1, 4]), Shape::zeros(2));
        let chunk = Chunk { item: 0, block: 0, offset: zero, shape, selected: None, columns: vec![] };
        let column = Column::dense(f32::values(vec![1.0; 4]), 2);
        let mut fold = |selected: &[u8]| {
            one.update(&Strip {
                chunk: &chunk,
                cells: 0..4,
                selected: Some(selected),
                columns: std::slice::from_ref(&column),
            })
        };
        fold(&[0; 4]).unwrap();
        assert!(fold(&[0, 0, 1, 0]).unwrap_err().message.contains("uint16"));
    }
}
