//! The four stages, each step in a random order, against a loop over all cells.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray, Int64Array, RecordBatch};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type};
use common::{Keep, Kept, Memory, Random, closes, results};
use nautilus_core::physical::{
    Aggregate, Function, HeldBy, KeyLayout, Labels, OutputColumns, PhysicalOutput, ReductionSpec,
};
use nautilus_core::plan::{BinaryOp, Expr, Literal};
use nautilus_core::{Axis, BlockGrid, Column, Native, ResultData, Source, Split, ValueType, Wanted};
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

impl Kind {
    /// Blocks of random size.
    fn grid(self, random: &mut Random) -> BlockGrid {
        // Sometimes rows of more than one strip.
        let wide = if random.one_in(4) { 700 } else { 1 };
        let image = [1 + random.below(6), (1 + random.below(9)) * wide];
        let steps = 1 + random.below(12);
        let (cells, item_axis) = match self {
            Kind::Images => (image.to_vec(), None),
            Kind::Cube => (vec![steps, image[0], image[1]], Some(0)),
            Kind::Table => (vec![steps], Some(0)),
        };
        BlockGrid { axes: cells.into_iter().map(|cells| random.axis(cells)).collect(), item_axis }
    }
}

impl World {
    /// Random cells for the grid, in which some are missing if `missing` says so, and random splits.
    fn new(grid: BlockGrid, missing: bool, random: &mut Random) -> World {
        let items = grid.item_axis.map_or_else(|| 1 + random.below(9), |axis| grid.axes[axis].starts.len() - 1);
        let window: u64 = grid.window().iter().product();
        let count = window as usize * if grid.item_axis.is_some() { 1 } else { items };

        // What is dropped or missing holds NaN, so whoever lets it through is found out. Eighths add up exactly.
        let filtered = random.one_in(2);
        let mut flags = |any: bool| -> Vec<u8> { (0..count).map(|_| (!any || random.below(3) > 0) as u8).collect() };
        let kept = flags(filtered);
        let [value_valid, kept_valid, key_valid] = [missing, missing && filtered, missing].map(&mut flags);
        let mut value = |at: usize| match (kept[at] & kept_valid[at], value_valid[at]) {
            (1, 1) => random.below(1000) as f32 / 8.0 - 60.0,
            _ => f32::NAN,
        };
        let values: Vec<f32> = (0..count).map(&mut value).collect();
        let keys: Vec<i64> = (0..count).map(|_| random.below(7) as i64 - 3).collect();
        let column = |values, valid: Vec<u8>| {
            let valid = valid.contains(&0).then_some(valid.into());
            Column { valid, ..Column::dense(values, grid.axes.len()) }
        };
        let columns = vec![
            ("value", column(f32::values(values), value_valid)),
            ("kept", column(u8::values(kept), kept_valid)),
            ("key", column(i64::values(keys), key_valid)),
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
        World { source, splits, group_of_item, groups, filter: filtered.then(is_kept) }
    }

    /// Cells along the last two dimensions of the window, if it has as many.
    fn image(&self) -> Option<[usize; 2]> {
        self.source.grid.window().last_chunk().map(|cells| cells.map(|cells| cells as usize))
    }

    /// A row of the result for each cell of an image: held by the owners of the blocks, and then as labels of a
    /// raster in which every cell has its own, which the scan holds.
    fn by_cell(&self, [height, width]: [usize; 2]) -> [(PhysicalOutput, Keep); 2] {
        let first = self.source.grid.axes.len() - 2;
        let cells = [("y", first), ("x", first + 1)];
        let cells = cells.map(|(name, dimension)| (name.to_string(), KeyLayout::Cell { dimension }));
        let numbers: Vec<_> = (0..(height * width) as i64).collect();
        let raster = Labels::new(&numbers, [height, width], None).unwrap();
        let raster = vec![("cell".into(), KeyLayout::Raster(Arc::new(raster)))];
        [self.output("by owners", cells.into()), self.output("by the scan", raster)]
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
        let is_kept = |at: usize| kept[at] == 1 && columns[1].valid.as_ref().is_none_or(|valid| valid[at] == 1);
        let mut found: BTreeMap<_, (f64, Vec<f64>)> = BTreeMap::new();
        for item in 0..self.source.schema.items as u32 {
            for block in 0..grid.blocks() {
                let (shape, origin) = (grid.shape(item, block), grid.origin(item, block));
                for place in (0..shape.cells()).map(|cell| shape.place(cell)) {
                    let at = self.source.index(item, block, &place);
                    let place: Vec<_> =
                        place.iter().zip(origin).map(|(at, first)| *at as usize + first as usize).collect();
                    if let (true, Some(key)) = (is_kept(at), key(&place, at)) {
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

fn is_kept() -> Expr {
    Expr::binary(BinaryOp::NotEqual, Expr::column("kept"), Expr::Literal(Literal::Int(0)))
}

/// Runs a random dataset and compares every output with the loop and, if there are two, the owners with the scan.
fn check(seed: u64, instances: usize, kind: Kind, missing: bool) {
    let mut random = Random(seed);
    let world = World::new(kind.grid(&mut random), missing, &mut random);
    let mut outputs = vec![world.output("all", vec![])];
    let mut expected = vec![world.expected(|_, _| Some(0))];
    if let Some([height, width]) = world.image() {
        let first = world.source.grid.axes.len() - 2;
        let cell = |place: &[usize], _| Some((place[first] * width + place[first + 1]) as i64);
        outputs.extend(world.by_cell([height, width]));
        expected.extend([world.expected(cell), world.expected(cell)]);

        let fields: Vec<_> = (0..height * width).map(|_| random.below(5) as i64 - 1).collect();
        let raster = Labels::new(&fields, [height, width], Some(-1)).unwrap();
        outputs.push(world.output("fields", vec![("field".into(), KeyLayout::Raster(Arc::new(raster)))]));
        let field = |place: &[usize], _| Some(fields[place[first] * width + place[first + 1]]).filter(|at| *at >= 0);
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
        let keys = &world.source.columns[2];
        let is_missing = |at: usize| keys.valid.as_ref().is_some_and(|valid| valid[at] == 0);
        let values = i64::slice(&keys.values).unwrap();
        expected.push(world.expected(|_, at| (!is_missing(at)).then_some(values[at])));
    }

    let names: Vec<_> = outputs.iter().map(|(output, _)| output.name.clone()).collect();
    let schemas: Vec<_> = outputs.iter().map(|(output, _)| output.reduction.table_schema()).collect();
    let kept = results(&world.source, &world.splits, outputs, instances, &mut random);
    let found: Vec<_> = kept.iter().map(|kept| world.found(kept)).collect();
    for (at, name) in names.iter().enumerate() {
        assert_eq!(found[at], expected[at], "{name}");
        let least = schemas[at].is_some() as usize;
        assert_eq!(
            kept[at].added,
            kept[at].parts.len().max(least),
            "{name}: a table without rows only if nothing came"
        );
        for part in &kept[at].parts {
            match part {
                ResultData::Table(table) => assert_eq!(Some(table.schema()), schemas[at], "{name}"),
                ResultData::Block { .. } => assert!(schemas[at].is_none(), "{name}"),
            }
        }
    }
    if names.len() > 2 {
        assert_eq!(found[1], found[2], "owners and scan");
        // Also a block in which the filter dropped every cell.
        let group = |split: &Split| world.group_of_item[split.item as usize];
        let read = world.splits.iter().flat_map(|split| split.blocks.iter().map(move |&block| (group(split), block)));
        let written = kept[1].parts.iter().map(|part| match part {
            ResultData::Block { group, block, .. } => (*group, *block),
            ResultData::Table(_) => panic!("owners give blocks"),
        });
        assert_eq!(written.collect::<BTreeSet<_>>(), read.collect(), "a block for each that was read");
    }
}

fn kinds() -> impl Strategy<Value = Kind> {
    prop_oneof![Just(Kind::Images), Just(Kind::Cube), Just(Kind::Table)]
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 400, failure_persistence: None, ..Default::default() })]

    #[test]
    fn owners_and_scan_give_the_result_of_a_loop(seed: u64, instances in 1usize..=12, kind in kinds(), missing: bool) {
        check(seed, instances, kind, missing);
    }
}

/// Larger blocks than an owner gets in one piece, with rows shorter and longer than a piece.
#[test]
fn a_large_block_reaches_its_owner_whole() {
    let shapes: [&[u64]; 5] = [&[300, 1024], &[3, 70_000], &[1, 200_000], &[2, 3, 50_000], &[2, 1, 140_000]];
    for (seed, shape) in shapes.into_iter().enumerate() {
        let mut random = Random(seed as u64);
        let axes = shape.iter().map(|&cells| Axis { starts: vec![0, cells] }).collect();
        let item_axis = (shape.len() == 3).then_some(0);
        let world = World::new(BlockGrid { axes, item_axis }, true, &mut random);
        let (first, image) = (shape.len() - 2, world.image().unwrap());
        let expected = world.expected(|place, _| Some((place[first] * image[1] + place[first + 1]) as i64));
        let [by_owners, _] = world.by_cell(image);
        let kept = results(&world.source, &world.splits, vec![by_owners], 2, &mut random);
        assert!(world.found(&kept[0]) == expected, "{shape:?}");
    }
}

/// A dropped cell is no row, a missing one is a row without a value. The expected numbers are those of pyarrow 24:
///
/// ```python
/// t = pa.table({"cell": [*range(6)] * 3, "value": pa.array(value, pa.float32()), "kept": pa.array(kept)})
/// t.filter(t["kept"]).group_by("cell").aggregate([([], "count_all"), ("value", "count"), ("value", "sum")])
/// ```
#[test]
fn counts_of_rows_and_of_values_are_those_of_pyarrow() {
    const N: Option<f32> = None;
    let value = [
        [Some(1.5), N, Some(3.0), N, Some(5.0), N],
        [N, N, Some(0.5), Some(2.0), N, N],
        [Some(4.0), N, N, Some(1.0), N, N],
    ];
    let (yes, no) = (Some(1), Some(0));
    let kept = [[yes, yes, yes, no, yes, None], [yes, no, no, yes, yes, no], [yes, yes, yes, None, no, no]];
    let expected: Found = [
        (0, 3., 2., Some(5.5)),
        (1, 2., 0., None),
        (2, 2., 1., Some(3.0)),
        (3, 1., 1., Some(2.0)),
        (4, 2., 1., Some(5.0)),
    ]
    .map(|(cell, rows, values, sum)| {
        let only = sum.filter(|_| values == 1.0);
        // Cell 0 has the values 1.5 and 4.
        let [mean, least, most] = if cell == 0 { [2.75, 1.5, 4.0].map(Some) } else { [only; 3] };
        ((0, cell), [Some(rows), Some(values), sum, mean, least, most])
    })
    .into();

    // Two blocks of three cells side by side.
    let axis = |starts: &[u64]| Axis { starts: starts.to_vec() };
    let grid = BlockGrid { axes: vec![axis(&[0, 1]), axis(&[0, 3, 6])], item_axis: None };
    let valid = |cells: Vec<bool>| Some(cells.into_iter().map(u8::from).collect::<Vec<_>>().into());
    let (value, kept) = (value.concat(), kept.concat());
    let values = f32::values(value.iter().map(|v| v.unwrap_or(f32::NAN)).collect::<Vec<_>>());
    let flags = u8::values(kept.iter().map(|k| k.unwrap_or(1)).collect::<Vec<_>>());
    let columns = vec![
        ("value", Column { valid: valid(value.iter().map(Option::is_some).collect()), ..Column::dense(values, 2) }),
        ("kept", Column { valid: valid(kept.iter().map(Option::is_some).collect()), ..Column::dense(flags, 2) }),
        ("key", Column::dense(i64::values(vec![0; 18]), 2)),
    ];
    let source = Memory::new(grid, 3, columns, Random(1));
    let splits = source.splits(&Wanted::default()).unwrap();
    let world = World { source, splits, group_of_item: vec![0; 3].into(), groups: 1, filter: Some(is_kept()) };
    let outputs = world.by_cell([1, 6]).into();
    for kept in results(&world.source, &world.splits, outputs, 2, &mut Random(2)) {
        assert_eq!(world.found(&kept), expected);
    }
}

/// The sink of a table gets the columns although no group has a row, and returns them.
#[test]
fn an_input_without_splits_gives_a_table_without_rows() {
    let grid = BlockGrid { axes: vec![Axis { starts: vec![0] }], item_axis: Some(0) };
    let column = || Column::dense(f32::values(vec![]), 1);
    let key = Column::dense(i64::values(vec![]), 1);
    let source = Memory::new(grid, 0, vec![("value", column()), ("kept", column()), ("key", key)], Random(1));
    let world = World { source, splits: vec![], group_of_item: vec![].into(), groups: 0, filter: None };
    let range = KeyLayout::Range { column: 1, low: 0, len: 3, value_type: ValueType::Int64 };
    let (mut output, _) = world.output("range", vec![("key".into(), range)]);
    output.sink = Box::new(nautilus_operators::Collect::default());
    let schema = output.reduction.table_schema().unwrap();
    let source: Arc<dyn Source> = Arc::new(world.source);
    let wanted = Wanted { columns: ["value", "kept", "key"].map(String::from).into() };
    let mut stages = nautilus_operators::stages(&source, &wanted, vec![output], 3, 0).unwrap();
    let tables = common::run(&mut stages, &[], &BTreeSet::new(), &[], &mut Random(1));
    assert_eq!(tables, [RecordBatch::new_empty(schema)]);
}
