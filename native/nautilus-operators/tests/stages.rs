//! The four stages, each step in a random order, against a loop over all cells.

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray, Int64Array};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type};
use common::{Keep, Kept, Memory, Random, closes, results};
use nautilus_core::physical::{
    Aggregate, Function, HeldBy, KeyLayout, Labels, OutputColumns, PhysicalOutput, ReductionSpec,
};
use nautilus_core::plan::{BinaryOp, Expr, Literal};
use nautilus_core::{BlockGrid, Column, Native, ResultData, Source, Split, ValueType, Wanted};
use proptest::prelude::*;

/// Per group and key: rows, values, sum, mean, smallest and largest.
type Found = BTreeMap<(i64, i64), [Option<f64>; 6]>;

const FUNCTIONS: [(&str, Function, Option<usize>, ValueType); 6] = [
    ("rows", Function::Count, None, ValueType::Int64),
    ("values", Function::Count, Some(0), ValueType::Int64),
    ("sum", Function::Sum, Some(0), ValueType::Float64),
    ("mean", Function::Mean, Some(0), ValueType::Float64),
    ("least", Function::Min, Some(0), ValueType::Float32),
    ("most", Function::Max, Some(0), ValueType::Float32),
];

#[derive(Clone, Copy, Debug)]
enum Kind {
    /// Images of (y, x), which follow each other along no dimension.
    Images,
    /// An array of (time, y, x), cut into items along time.
    Cube,
    /// Rows.
    Table,
}

/// A dataset, its splits in rank order, and the groups that its items belong to.
struct World {
    source: Memory,
    splits: Vec<Split>,
    group_of_item: Arc<[u32]>,
    groups: u32,
    filter: Option<Expr>,
}

impl World {
    fn new(kind: Kind, missing: bool, random: &mut Random) -> World {
        // Sometimes rows of more than one strip.
        let wide = if random.one_in(4) { 700 } else { 1 };
        let cells = [1 + random.below(6), (1 + random.below(9)) * wide];
        let (mut axes, item_axis) = match kind {
            Kind::Images => (vec![], None),
            Kind::Cube | Kind::Table => (vec![1 + random.below(12)], Some(0)),
        };
        if !matches!(kind, Kind::Table) {
            axes.extend(cells);
        }
        let mut axes: Vec<_> = axes.into_iter().map(|cells| random.axis(cells)).collect();
        if matches!(kind, Kind::Cube) {
            // One step per block, until `nautilus-reduce` folds the steps of a block together for keys along y and x.
            axes[0].starts = (0..=axes[0].starts.last().copied().unwrap_or(0)).collect();
        }
        let items = item_axis.map_or_else(|| 1 + random.below(9), |axis: usize| axes[axis].starts.len() - 1);
        let grid = BlockGrid { axes, item_axis };
        let window: u64 = grid.window().iter().product();
        let count = window as usize * if item_axis.is_some() { 1 } else { items };

        // What is dropped or missing holds NaN, so whoever lets it through is found out. Eighths add up exactly.
        let filtered = random.one_in(2);
        let kept: Vec<u8> = (0..count).map(|_| if filtered { (random.below(3) > 0) as u8 } else { 1 }).collect();
        let valid: Vec<u8> = (0..count).map(|_| if missing { (random.below(3) > 0) as u8 } else { 1 }).collect();
        let mut value = |at: usize| match (kept[at], valid[at]) {
            (1, 1) => random.below(1000) as f32 / 8.0 - 60.0,
            _ => f32::NAN,
        };
        let values: Vec<f32> = (0..count).map(&mut value).collect();
        let keys: Vec<i64> = (0..count).map(|_| random.below(7) as i64 - 3).collect();
        let dimensions = grid.axes.len();
        let value = Column::dense(f32::values(values), dimensions);
        let columns = vec![
            ("value", Column { valid: missing.then_some(valid.into()), ..value }),
            ("kept", Column::dense(u8::values(kept), dimensions)),
            ("key", Column::dense(i64::values(keys), dimensions)),
        ];
        let source = Memory::new(grid, items, columns, random.clone());

        // Neighbours are sometimes joined, and the order is any.
        let mut splits: Vec<Split> = vec![];
        for split in source.splits(&Wanted::default()).unwrap() {
            match splits.last_mut().filter(|last| last.item == split.item) {
                Some(last) if random.one_in(2) => last.blocks.extend(split.blocks),
                _ => splits.push(split),
            }
        }
        random.shuffle(&mut splits);
        // A group may have no item.
        let groups = 1 + random.below(4) as u32;
        let group_of_item = (0..items).map(|_| random.below(groups as usize) as u32).collect();
        let kept = Expr::binary(BinaryOp::NotEqual, Expr::column("kept"), Expr::Literal(Literal::Int(0)));
        World { source, splits, group_of_item, groups, filter: filtered.then_some(kept) }
    }

    fn output(&self, name: &str, keys: Vec<(String, KeyLayout)>) -> (PhysicalOutput, Keep) {
        let closes = |counts: &dyn Fn(&Split) -> bool| closes(&self.splits, &self.group_of_item, self.groups, counts);
        let held = if matches!(keys.first(), Some((_, KeyLayout::Cell { .. }))) {
            let blocks = 0..self.source.grid.blocks();
            HeldBy::Owners { closes: blocks.map(|block| closes(&|split| split.blocks.contains(&block))).collect() }
        } else {
            HeldBy::Scan { closes: closes(&|_| true) }
        };
        let numbers: ArrayRef = Arc::new(Int64Array::from_iter_values(0..self.groups as i64));
        let aggregates = FUNCTIONS
            .map(|(name, function, column, result)| Aggregate { name: name.into(), function, column, result })
            .into();
        let reduction = ReductionSpec {
            group_of_item: self.group_of_item.clone(),
            group_keys: vec![("group".into(), numbers)],
            groups: self.groups,
            columns: vec![ValueType::Float32, ValueType::Int64],
            keys,
            aggregates,
            grid: Arc::new(self.source.grid.clone()),
        };
        let columns =
            OutputColumns { filter: self.filter.clone(), columns: vec![Expr::column("value"), Expr::column("key")] };
        let sink = Keep::default();
        let reduction = Arc::new(reduction);
        (PhysicalOutput { name: name.into(), columns, reduction, held, sink: Box::new(sink.clone()) }, sink)
    }

    /// The same results by a loop over all cells. `key` gives the key of a cell, from its place in the window and in
    /// the columns; `None` if it belongs to no group.
    fn expected(&self, key: impl Fn(&[usize], usize) -> Option<i64>) -> Found {
        let Memory { grid, columns, .. } = &self.source;
        let (values, valid) = (f32::slice(&columns[0].values).unwrap(), &columns[0].valid);
        let kept = u8::slice(&columns[1].values).unwrap();
        let mut found: BTreeMap<_, (f64, Vec<f64>)> = BTreeMap::new();
        for item in 0..self.source.schema.items as u32 {
            for block in 0..grid.blocks() {
                let (shape, origin) = (grid.shape(item, block), grid.origin(item, block));
                for place in (0..shape.cells()).map(|cell| shape.place(cell)) {
                    let at = self.source.index(item, block, &place);
                    let place: Vec<_> =
                        place.iter().zip(origin).map(|(at, first)| *at as usize + first as usize).collect();
                    if let (1, Some(key)) = (kept[at], key(&place, at)) {
                        let group = self.group_of_item[item as usize] as i64;
                        let (rows, all) = found.entry((group, key)).or_default();
                        *rows += 1.0;
                        if valid.as_ref().is_none_or(|valid| valid[at] == 1) {
                            all.push(values[at] as f64);
                        }
                    }
                }
            }
        }
        let folded = |(key, (rows, all)): (_, (f64, Vec<f64>))| {
            let (count, sum) = (all.len() as f64, all.iter().sum::<f64>());
            let some = |value: f64| (!all.is_empty()).then_some(value);
            let least = all.iter().copied().fold(f64::INFINITY, f64::min);
            let most = all.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (key, [Some(rows), Some(count), some(sum), some(sum / count), some(least), some(most)])
        };
        found.into_iter().map(folded).collect()
    }

    /// The parts of one output in the form of [`World::expected`]. A cell's key is its number in the last two
    /// dimensions of the window.
    fn found(&self, kept: &Kept) -> Found {
        let numbers = |column: &ArrayRef| -> Vec<Option<f64>> {
            let column = cast(column, &DataType::Float64).unwrap();
            column.as_primitive::<Float64Type>().iter().collect()
        };
        let mut found = Found::new();
        let mut add = |key, row: usize, columns: &[Vec<Option<f64>>]| {
            let row = std::array::from_fn(|at| columns[at][row]);
            assert!(found.insert(key, row).is_none(), "{key:?} came twice");
        };
        for part in &kept.parts {
            match part {
                ResultData::Table(table) => {
                    let columns: Vec<_> = table.columns().iter().map(numbers).collect();
                    let (keys, aggregates) = columns.split_at(columns.len() - FUNCTIONS.len());
                    for row in 0..table.num_rows() {
                        let key = keys.get(1).map_or(0, |key| key[row].unwrap() as i64);
                        add((keys[0][row].unwrap() as i64, key), row, aggregates);
                    }
                }
                ResultData::Block { group, block, shape, columns } => {
                    let grid = &self.source.grid;
                    let (origin, width) = (grid.origin(0, *block), *grid.window().last().unwrap());
                    let columns: Vec<_> =
                        columns.iter().map(|c| numbers(&c.values.to_arrow(c.valid.as_deref()))).collect();
                    let last = shape.len() - 2;
                    for cell in 0..shape.cells() {
                        let place = shape.place(cell);
                        let (y, x) = (origin[last] + place[last] as u64, origin[last + 1] + place[last + 1] as u64);
                        if columns[0][cell] == Some(0.0) {
                            let row: Vec<_> = columns.iter().map(|column| column[cell]).collect();
                            assert_eq!(row, [Some(0.0), Some(0.0), None, None, None, None], "a cell without rows");
                        } else {
                            add((*group as i64, (y * width + x) as i64), cell, &columns);
                        }
                    }
                }
            }
        }
        found
    }
}

/// Runs a random dataset and compares every output with the loop and, if there are two, the owners with the scan.
fn check(seed: u64, instances: usize, kind: Kind, missing: bool) {
    let mut random = Random(seed);
    let world = World::new(kind, missing, &mut random);
    let window: Vec<_> = world.source.grid.window().iter().map(|cells| *cells as usize).collect();
    let mut outputs = vec![world.output("all", vec![])];
    let mut expected = vec![world.expected(|_, _| Some(0))];
    if let [.., height, width] = window[..] {
        let first = window.len() - 2;
        let raster = |labels: &[i64]| Arc::new(Labels::new(labels, [height, width], Some(-1)).unwrap());

        // One value per cell, held by owners; then the same groups as labels of a raster, held by the scan.
        let cells = [("y", first), ("x", first + 1)];
        let cells = cells.map(|(name, dimension)| (name.to_string(), KeyLayout::Cell { dimension }));
        outputs.push(world.output("by owners", cells.into()));
        let numbers: Vec<_> = (0..(height * width) as i64).collect();
        outputs.push(world.output("by the scan", vec![("cell".into(), KeyLayout::Raster(raster(&numbers)))]));
        let cell = |place: &[usize], _| Some((place[first] * width + place[first + 1]) as i64);
        expected.extend([world.expected(cell), world.expected(cell)]);

        let fields: Vec<_> = numbers.iter().map(|_| random.below(5) as i64 - 1).collect();
        outputs.push(world.output("fields", vec![("field".into(), KeyLayout::Raster(raster(&fields)))]));
        let field =
            |place: &[usize], _| Some(fields[place[first] * width + place[first + 1]]).filter(|field| *field >= 0);
        expected.push(world.expected(field));

        let of_row: Vec<_> = (0..height).map(|_| random.below(4) as u32).collect();
        let group = of_row.iter().map(|&at| if at == 3 { KeyLayout::MISSING } else { at }).collect();
        let values = Arc::new(Int64Array::from(vec![0, 1, 2]));
        let axis = KeyLayout::Axis { dimension: first, group, values };
        outputs.push(world.output("axis", vec![("band".into(), axis)]));
        expected.push(world.expected(|place, _| Some(of_row[place[first]] as i64).filter(|at| *at < 3)));
    } else {
        let range = KeyLayout::Range { column: 1, low: -3, len: 7, value_type: ValueType::Int64 };
        outputs.push(world.output("range", vec![("key".into(), range)]));
        let keys = i64::slice(&world.source.columns[2].values).unwrap();
        expected.push(world.expected(|_, at| Some(keys[at])));
    }

    let names: Vec<_> = outputs.iter().map(|(output, _)| output.name.clone()).collect();
    let schemas: Vec<_> = outputs.iter().map(|(output, _)| output.reduction.table_schema()).collect();
    let kept = results(&world.source, &world.splits, outputs, instances, &mut random);
    let found: Vec<_> = kept.iter().map(|kept| world.found(kept)).collect();
    for (at, name) in names.iter().enumerate() {
        assert_eq!(found[at], expected[at], "{name}");
        for part in &kept[at].parts {
            match part {
                ResultData::Table(table) => assert_eq!(Some(table.schema()), schemas[at], "{name}"),
                ResultData::Block { .. } => assert!(schemas[at].is_none(), "{name}"),
            }
        }
    }
    if names.len() > 2 {
        assert_eq!(found[1], found[2], "owners and scan");
    }
}

fn kinds() -> impl Strategy<Value = Kind> {
    prop_oneof![Just(Kind::Images), Just(Kind::Cube), Just(Kind::Table)]
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 400, failure_persistence: None, ..Default::default() })]

    #[test]
    fn owners_and_scan_give_the_result_of_a_loop(seed: u64, instances in 1usize..=12, kind in kinds()) {
        check(seed, instances, kind, false);
    }
}
