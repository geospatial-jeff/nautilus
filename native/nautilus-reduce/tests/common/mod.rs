//! Random reductions over cells in memory.

use std::sync::Arc;

use arrow::array::{ArrayRef, Int32Array, StringArray};
use nautilus_core::physical::{Aggregate, Function, KeyLayout, Labels, NEVER, Place, ReductionSpec};
use nautilus_core::{
    Axis, BlockGrid, Chunk, Column, Finished, Lease, Rank, Reduction, Result, ResultData, ResultPart, Shape, Spill,
    Strip, ValueType, Values, each_type,
};
use nautilus_reduce::{build, result_type};

/// Numbers that look random and are the same for the same seed.
pub struct Random(pub u64);

impl Random {
    /// A number below `end`, which must not be 0.
    pub fn below(&mut self, end: usize) -> usize {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % end
    }
    pub fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }
    fn of<T: Copy>(&mut self, all: &[T]) -> T {
        all[self.below(all.len())]
    }
    fn shuffle<T>(&mut self, all: &mut [T]) {
        (1..all.len()).for_each(|at| all.swap(at, self.below(at + 1)));
    }
    fn mask(&mut self, cells: usize) -> Vec<u8> {
        let one_in = 2 + self.below(5);
        (0..cells).map(|_| !self.one_in(one_in) as u8).collect()
    }
    /// Blocks that together have `cells` cells.
    fn axis(&mut self, cells: usize) -> Axis {
        let mut starts = vec![0, cells as u64];
        (0..self.below(3)).for_each(|_| starts.push(self.below(cells) as u64));
        starts.sort_unstable();
        starts.dedup();
        Axis { starts }
    }
}

const INTEGERS: [ValueType; 8] = [
    ValueType::Int8,
    ValueType::Int16,
    ValueType::Int32,
    ValueType::Int64,
    ValueType::UInt8,
    ValueType::UInt16,
    ValueType::UInt32,
    ValueType::UInt64,
];
const FLOATS: [ValueType; 2] = [ValueType::Float32, ValueType::Float64];

/// A reduction and the cells for it.
pub struct Case {
    pub spec: Arc<ReductionSpec>,
    pub items: usize,
    /// One value per cell: those of the window, item after item if the items do not follow each other along an axis.
    /// A cell that is dropped or missing holds NaN or another value that would be noticed.
    pub columns: Vec<Column<'static>>,
    pub selected: Option<Vec<u8>>,
}

impl Case {
    pub fn random(random: &mut Random) -> Case {
        let long = random.one_in(4);
        let row = 1 + random.below(if long { 2500 } else { 50 });
        let (sizes, item_axis) = match random.below(3) {
            0 => (vec![1 + random.below(2000)], Some(0)),
            1 => (vec![1 + random.below(5), row], None),
            _ => (vec![1 + random.below(6), 1 + random.below(4), row.div_ceil(4)], Some(0)),
        };
        let grid = BlockGrid { axes: sizes.iter().map(|&cells| random.axis(cells)).collect(), item_axis };
        let items = item_axis.map_or_else(|| 1 + random.below(5), |axis: usize| grid.axes[axis].starts.len() - 1);
        let cells = sizes.iter().product::<usize>() * if item_axis.is_some() { 1 } else { items };

        let selected = (!random.one_in(4)).then(|| random.mask(cells));
        let mut columns: Vec<_> = (0..1 + random.below(3)).map(|_| column(random, cells)).collect();
        // Values so large that a sum would not fit.
        let large: Vec<_> = columns.iter().map(|_| random.one_in(5)).collect();
        for (column, _) in columns.iter_mut().zip(&large).filter(|(_, large)| **large) {
            if let Values::Int64(cells) = &mut column.values {
                cells.to_mut().iter_mut().for_each(|v| *v <<= 31);
            }
            if let Values::UInt64(cells) = &mut column.values {
                cells.to_mut().iter_mut().for_each(|v| *v <<= 32);
            }
        }
        let keys = keys(random, &sizes, item_axis, cells, &mut columns);
        for column in &mut columns {
            let kept = (0..cells).map(|at| {
                selected.as_ref().is_none_or(|kept| kept[at] != 0)
                    && column.valid.as_ref().is_none_or(|valid| valid[at] != 0)
            });
            spoil(&mut column.values, &kept.collect::<Vec<_>>());
        }

        let types: Vec<_> = columns.iter().map(|column| column.values.value_type()).collect();
        let aggregates = (0..1 + random.below(5)).map(|at| aggregate(random, at, &types, &large)).collect();
        let groups = 1 + random.below(3) as u32;
        let months = (0..groups).map(|group| format!("2023-0{}", group + 4));
        let mut group_keys: Vec<(String, ArrayRef)> =
            vec![("month".into(), Arc::new(StringArray::from_iter_values(months)))];
        if random.one_in(2) {
            group_keys.push(("week".into(), Arc::new(Int32Array::from_iter_values((0..groups as i32).map(|w| 7 * w)))));
        }
        if groups == 1 && random.one_in(2) {
            group_keys.clear();
        }
        let spec = ReductionSpec {
            group_of_item: (0..items).map(|_| random.below(groups as usize) as u32).collect(),
            group_keys,
            groups,
            keys,
            aggregates,
            columns: types,
            missing: columns.iter().map(|column| column.valid.is_some() || random.one_in(4)).collect(),
            grid: Arc::new(grid),
        };
        Case { spec: Arc::new(spec), items, columns, selected }
    }

    /// Whether the result is one value per cell.
    pub fn by_cell(&self) -> bool {
        matches!(self.spec.keys.first(), Some((_, KeyLayout::Cell { .. })))
    }

    /// Every item and block with the places of its cells, counted from the first cell of the window.
    pub fn blocks(&self) -> impl Iterator<Item = (u32, u32)> {
        let blocks = self.spec.grid.blocks();
        (0..self.items as u32).flat_map(move |item| (0..blocks).map(move |block| (item, block)))
    }

    /// The place of a cell of a block in the window, and in the columns.
    pub fn place(&self, item: u32, block: u32, cell: &Shape) -> (Vec<usize>, usize) {
        let (origin, window) = (self.spec.grid.origin(item, block), self.spec.grid.window());
        let place: Vec<_> = origin.iter().zip(cell.iter()).map(|(first, at)| *first as usize + *at as usize).collect();
        let first = if self.spec.grid.item_axis.is_some() { 0 } else { item as usize };
        let at = window.iter().zip(&place).fold(first, |all, (cells, at)| all * *cells as usize + at);
        (place, at)
    }

    /// Folds a block of an item in chunks of random height.
    pub fn fold(&self, random: &mut Random, item: u32, block: u32, into: &mut dyn Reduction) -> Result<()> {
        let of_block = self.spec.grid.shape(item, block);
        let mut offset = Shape::zeros(of_block.len());
        while offset[0] < of_block[0] {
            let mut shape = of_block;
            shape[0] = 1 + random.below((of_block[0] - offset[0]) as usize) as u32;
            let places: Vec<_> =
                (0..shape.cells()).map(|at| self.place(item, block, &shape.place(at).plus(&offset)).1).collect();
            let column = |column: &Column<'static>| {
                let mut values = Values::with_capacity(column.values.value_type(), places.len());
                places.iter().for_each(|&at| values.extend(&column.values.slice(at..at + 1)));
                let valid = column.valid.as_ref().map(|valid| places.iter().map(|&at| valid[at]).collect::<Vec<_>>());
                // A source that finds nothing missing in a chunk may leave out the mask.
                let valid = valid.filter(|valid| valid.contains(&0)).map(Into::into);
                Column { valid, ..Column::dense(values, shape.len()) }
            };
            let columns: Vec<_> = self.columns.iter().map(column).collect();
            let selected: Option<Vec<u8>> =
                self.selected.as_ref().map(|kept| places.iter().map(|&at| kept[at]).collect());
            let chunk = Chunk { item, block, offset, shape, selected: None, columns: vec![] };
            for cells in chunk.strips() {
                let columns: Vec<_> = columns.iter().map(|column| column.slice(cells.clone())).collect();
                let selected = selected.as_ref().map(|kept| &kept[cells.clone()]);
                into.update(&Strip { chunk: &chunk, cells, selected, columns: &columns })?;
            }
            offset[0] += shape[0];
        }
        Ok(())
    }

    /// The whole result, folded in up to 4 instances in a random order, whose states are merged in a random order.
    /// Each group is merged in one of the two ways there are: in an instance that closes it at its mark, or in one
    /// that no mark closes and that gives it up by its number, as the merger of several processes does.
    ///
    /// A hashed key is folded in the scan and merged in one keeper per bucket, which has the states of all groups before
    /// the first one closes, and writes to `spill` what is too much for it.
    pub fn run(&self, random: &mut Random, spill: &Arc<dyn Spill>) -> Result<Vec<ResultPart>> {
        // Group `g` closes at mark `g + 1`.
        let closes: Arc<[Rank]> = (1..=self.spec.groups as Rank).collect();
        let never: Arc<[Rank]> = vec![NEVER; self.spec.groups as usize].into();
        let places = match self.by_cell() {
            true => (0..self.spec.grid.blocks()).map(Place::Block).collect(),
            false => vec![Place::Whole],
        };
        if self.spec.kept_at() != [Place::Whole] {
            return self.run_in_buckets(random, closes, spill);
        }
        let mut results = vec![];
        for place in places {
            let mut splits: Vec<_> = self
                .blocks()
                .filter(|(_, block)| matches!(place, Place::Whole) || place == Place::Block(*block))
                .collect();
            random.shuffle(&mut splits);
            let mut instances = vec![];
            for _ in 0..1 + random.below(4) {
                instances.push(build(&self.spec, place, closes.clone(), None)?);
            }
            for (item, block) in splits {
                let instance = random.below(instances.len());
                self.fold(random, item, block, &mut *instances[instance])?;
            }
            let mut last = instances.pop().unwrap_or_else(|| unreachable!());
            let mut by_number = build(&self.spec, place, never.clone(), None)?;
            for mark in 1..=self.spec.groups as Rank {
                random.shuffle(&mut instances);
                if random.one_in(2) {
                    for instance in instances.iter_mut().chain([&mut last]) {
                        for state in instance.close(mark)? {
                            by_number.merge(state)?;
                        }
                    }
                    let group = (mark - 1) as u32;
                    if let Some(state) = by_number.take(group) {
                        assert_eq!((state.group, state.lease.bytes()), (group, 0));
                        results.push(part(by_number.finish(state)?));
                    }
                    assert!(by_number.take(group).is_none() && by_number.state_bytes() == 0);
                    continue;
                }
                for instance in &mut instances {
                    for state in instance.close(mark)? {
                        last.merge(state)?;
                    }
                }
                for state in last.close(mark)? {
                    assert_eq!(state.group as Rank, mark - 1);
                    results.push(part(last.finish(state)?));
                }
            }
            assert!(instances.iter().chain([&last]).all(|instance| instance.state_bytes() == 0));
        }
        Ok(results)
    }
}

impl Case {
    fn run_in_buckets(
        &self,
        random: &mut Random,
        closes: Arc<[Rank]>,
        spill: &Arc<dyn Spill>,
    ) -> Result<Vec<ResultPart>> {
        let build = |place, spill| build(&self.spec, place, closes.clone(), spill);
        let mut scan = (0..1 + random.below(4)).map(|_| build(Place::Whole, None)).collect::<Result<Vec<_>>>()?;
        let keepers = self.spec.kept_at().into_iter().map(|place| build(place, Some(spill.clone())));
        let mut keepers = keepers.collect::<Result<Vec<_>>>()?;
        let mut splits: Vec<_> = self.blocks().collect();
        random.shuffle(&mut splits);
        for (item, block) in splits {
            let instance = random.below(scan.len());
            self.fold(random, item, block, &mut *scan[instance])?;
        }
        let marks = 1..=self.spec.groups as Rank;
        let mut states = vec![];
        for instance in &mut scan {
            states.extend(instance.close(*marks.end())?);
        }
        random.shuffle(&mut states);
        for state in states {
            let Place::Bucket(bucket) = state.place else { panic!("a state of {:?}", state.place) };
            keepers[bucket as usize].merge(state)?;
        }
        let mut results = vec![];
        for mark in marks {
            for keeper in &mut keepers {
                for state in keeper.close(mark)? {
                    assert_eq!(state.group as Rank, mark - 1);
                    let mut tables = match keeper.finish(state)? {
                        Finished::Part(part) => {
                            results.push(part);
                            continue;
                        }
                        Finished::Tables { tables, .. } => tables,
                    };
                    while let Some(table) = tables.next()? {
                        results.push(ResultPart { data: ResultData::Table(table), lease: Lease::none() });
                    }
                }
            }
        }
        assert!(scan.iter().chain(&keepers).all(|instance| instance.state_bytes() == 0));
        Ok(results)
    }
}

/// What is finished of a state that was not written out.
fn part(finished: Finished) -> ResultPart {
    let Finished::Part(part) = finished else { panic!("nothing was written out") };
    part
}

fn is_float(value_type: ValueType) -> bool {
    FLOATS.contains(&value_type)
}

/// Numbers whose sums float64 holds exactly.
pub fn column(random: &mut Random, cells: usize) -> Column<'static> {
    let value_type = match random.below(8) {
        0 => ValueType::Bool,
        1..4 => random.of(&INTEGERS),
        _ => random.of(&FLOATS),
    };
    let (float, nan, no_number) = (is_float(value_type), random.one_in(3), f64::NAN);
    let mut values = Values::zeros(value_type, cells);
    match &mut values {
        Values::Bool(values) => values.to_mut().iter_mut().for_each(|v| *v = random.one_in(2) as u8),
        other => each_type!(other, values => for v in values.to_mut() {
            *v = match float {
                true if nan && random.one_in(200) => no_number as _,
                true => ((random.below(16_000) as f64 - 8000.0) / 8.0) as _,
                false => (random.below(1 << 31) as i64 * if random.one_in(2) { 1 } else { -1 }) as _,
            };
        }),
    }
    // Unsigned numbers of 64 bits that were negative.
    if let Values::UInt64(values) = &mut values {
        values.to_mut().iter_mut().for_each(|v| *v &= u32::MAX as u64);
    }
    let valid = random.one_in(2).then(|| random.mask(cells).into());
    Column { valid, ..Column::dense(values, 1) }
}

/// Puts something else into the cells that are not kept.
fn spoil(values: &mut Values<'static>, kept: &[bool]) {
    let (float, no_number) = (is_float(values.value_type()), f64::NAN);
    match values {
        Values::Bool(values) => {
            values.to_mut().iter_mut().zip(kept).filter(|(_, kept)| !**kept).for_each(|(v, _)| *v = 1)
        }
        other => {
            each_type!(other, values => for (v, _) in values.to_mut().iter_mut().zip(kept).filter(|(_, kept)| !**kept) {
                *v = if float { no_number as _ } else { i64::MAX as _ };
            })
        }
    }
}

/// No key, or one of a random layout; a [`KeyLayout::Range`] and a [`KeyLayout::Hashed`] add their column.
fn keys(
    random: &mut Random,
    sizes: &[usize],
    item_axis: Option<usize>,
    cells: usize,
    columns: &mut Vec<Column<'static>>,
) -> Vec<(String, KeyLayout)> {
    let one = |name: &str, key| vec![(name.to_string(), key)];
    match random.below(if sizes.len() == 1 { 3 } else { 5 }) {
        0 => vec![],
        1 => {
            let value_type = random.of(&INTEGERS);
            let spread = 1 + random.below(120);
            // For a hashed key, with gaps between the values that occur.
            let wide = value_type.size() >= 4 && random.one_in(2);
            let step = if wide { 1_000 + random.below(1_000) } else { 1 };
            let low = match value_type {
                ValueType::Int32 | ValueType::Int64 if wide => -30_000,
                ValueType::UInt64 if wide => 0,
                ValueType::Int8 => -100,
                ValueType::UInt8 | ValueType::UInt16 | ValueType::UInt32 => 7,
                ValueType::Int64 => random.of(&[i64::MIN, -1, i64::MAX - 119]),
                ValueType::UInt64 => random.of(&[0, i64::MAX - 119]),
                _ => -30_000,
            };
            // Rows of one key may lie together.
            let run = random.of(&[1, 2, 5, 40]);
            let mut key = random.below(spread);
            let mut key = || {
                key = if random.one_in(run) { random.below(spread) } else { key };
                low + (key * step) as i64
            };
            let mut values = Values::zeros(value_type, cells);
            each_type!(&mut values, values => values.to_mut().iter_mut().for_each(|v| *v = key() as _));
            let valid = random.one_in(2).then(|| random.mask(cells).into());
            columns.push(Column { valid, ..Column::dense(values, 1) });
            let (column, len) = (columns.len() - 1, spread as u32);
            if wide {
                one("key", KeyLayout::Hashed { column, value_type, buckets: random.of(&[1, 2, 64]), most: spread })
            } else {
                one("key", KeyLayout::Range { column, low, len, value_type })
            }
        }
        2 => {
            let dimension = random.below(sizes.len());
            let (groups, missing) = (1 + random.below(5), random.one_in(2));
            let group = |_| if missing && random.one_in(3) { KeyLayout::MISSING } else { random.below(groups) as u32 };
            let group = (0..sizes[dimension]).map(group).collect();
            let values = Arc::new(StringArray::from_iter_values((0..groups).map(|group| format!("zone {group}"))));
            one("zone", KeyLayout::Axis { dimension, group, values })
        }
        3 => {
            let shape = [sizes[sizes.len() - 2], sizes[sizes.len() - 1]];
            let mut label = 0;
            let run = 1 + random.below(60);
            let raster: Vec<i32> = (0..shape[0] * shape[1])
                .map(|_| {
                    label = if random.one_in(run) { random.below(6) as i32 * 1000 } else { label };
                    label
                })
                .collect();
            let missing = random.one_in(2).then_some(0);
            let labels = Labels::new(&raster, shape, missing).unwrap_or_else(|e| panic!("{e:?}"));
            one("field", KeyLayout::Raster(Arc::new(labels)))
        }
        _ => {
            let wanted = (0..sizes.len()).filter(|dimension| Some(*dimension) != item_axis);
            wanted.map(|dimension| (format!("d{dimension}"), KeyLayout::Cell { dimension })).collect()
        }
    }
}

pub fn aggregate(random: &mut Random, at: usize, types: &[ValueType], large: &[bool]) -> Aggregate {
    use Function::*;
    let of = random.below(large.len());
    let function = match large[of] {
        true => random.of(&[Count, Min, Max]),
        false => random.of(&[Count, Sum, Min, Max, Mean]),
    };
    let column = (function != Count || random.one_in(2)).then_some(of);
    let natural = result_type(function, column.map(|column| types[column])).unwrap_or_else(|e| panic!("{e:?}"));
    let result = match (function, random.below(4)) {
        (Count, 0..2) => random.of(&INTEGERS),
        (_, 0) => random.of(&FLOATS),
        (_, 1) if random.one_in(4) => random.of(&INTEGERS),
        _ => natural,
    };
    Aggregate { name: format!("a{at}"), function, column, result }
}
