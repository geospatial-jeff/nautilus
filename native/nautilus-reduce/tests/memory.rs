//! `state_bytes` is what the reader pays for a group, so a reduction may not allocate more than it says.

#[allow(dead_code)]
mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use common::{Random, aggregate, column};
use nautilus_core::physical::{Aggregate, Function, KeyLayout, Place, ReductionSpec};
use nautilus_core::{Axis, BlockGrid, Chunk, Column, Shape, Strip, ValueType};
use nautilus_reduce::{build, state_bytes};

thread_local! {
    static LIVE: Cell<i64> = const { Cell::new(0) };
    static PEAK: Cell<i64> = const { Cell::new(0) };
}

/// Counts the bytes that each thread holds.
struct Counting;

fn count(bytes: i64) {
    let live = LIVE.get() + bytes;
    LIVE.set(live);
    PEAK.set(PEAK.get().max(live));
}

// SAFETY: every call is passed on as it is. `realloc` keeps its default, which calls the others.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as i64);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        count(-(layout.size() as i64));
        unsafe { System.dealloc(at, layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as i64);
        unsafe { System.alloc_zeroed(layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The most bytes that were held during `run` beside those before it.
fn peak<T>(run: impl FnOnce() -> T) -> (T, i64) {
    let before = LIVE.get();
    PEAK.set(before);
    let result = run();
    (result, PEAK.get() - before)
}

const HEIGHT: usize = 200;
const WIDTH: usize = 1000;
/// What is reused from strip to strip, and the names of columns.
const BUFFERS: i64 = 100_000;

fn spec(keys: Vec<(String, KeyLayout)>, columns: Vec<ValueType>, aggregates: Vec<Aggregate>) -> Arc<ReductionSpec> {
    let axes = [HEIGHT, WIDTH].map(|cells| Axis { starts: vec![0, cells as u64] });
    Arc::new(ReductionSpec {
        group_of_item: vec![0].into(),
        group_keys: vec![],
        groups: 1,
        keys,
        aggregates,
        missing: vec![true; columns.len()],
        columns,
        grid: Arc::new(BlockGrid { axes: axes.into(), item_axis: None }),
    })
}

fn by_cell() -> Vec<(String, KeyLayout)> {
    [("y", 0), ("x", 1)].map(|(name, dimension)| (name.into(), KeyLayout::Cell { dimension })).into()
}

/// Bytes held while the cells are folded, and until the result is finished. `None` if a value does not fit.
fn measure(spec: &Arc<ReductionSpec>, place: Place, columns: &[Column<'static>]) -> Option<(i64, i64)> {
    let mut reduction = build(spec, place, vec![1].into(), None).unwrap();
    let shape = Shape::new(&[HEIGHT as u32, WIDTH as u32]);
    let chunk = Chunk { item: 0, block: 0, offset: Shape::zeros(2), shape, selected: None, columns: vec![] };
    let before = LIVE.get();
    let (folded, folding) = peak(|| {
        chunk.strips().try_for_each(|cells| {
            let columns: Vec<_> = columns.iter().map(|column| column.slice(cells.clone())).collect();
            reduction.update(&Strip { chunk: &chunk, cells, selected: None, columns: &columns })
        })
    });
    folded.ok()?;
    let held = LIVE.get() - before;
    let state = reduction.close(1).unwrap().pop().unwrap();
    let (finished, finishing) = peak(|| reduction.finish(state));
    finished.ok()?;
    Some((folding, held + finishing))
}

#[test]
fn no_reduction_allocates_more_than_state_bytes() {
    let mut measured = 0;
    for seed in 0..300 {
        let mut random = Random(seed);
        let mut columns: Vec<_> = (0..2).map(|_| column(&mut random, HEIGHT * WIDTH)).collect();
        columns.push(Column::dense(nautilus_core::Values::Int64((0..(HEIGHT * WIDTH) as i64).collect()), 2));
        let types: Vec<_> = columns.iter().map(|column| column.values.value_type()).collect();
        let aggregates: Vec<_> =
            (0..1 + random.below(6)).map(|at| aggregate(&mut random, at, &types[..2], &[false; 2])).collect();

        let cells = spec(by_cell(), types.clone(), aggregates.clone());
        let paid = state_bytes(&cells, Place::Block(0)).unwrap() as i64;
        if let Some((folding, finishing)) = measure(&cells, Place::Block(0), &columns) {
            let all = folding.max(finishing);
            assert!(all <= paid + BUFFERS, "seed {seed}: {all} bytes for {paid}: {:?}", cells.aggregates);
            measured += 1;
        }

        let len = (HEIGHT * WIDTH) as u32;
        let key = KeyLayout::Range { column: 2, low: 0, len, value_type: ValueType::Int64 };
        let hashed = KeyLayout::Hashed { column: 2, value_type: ValueType::Int64, buckets: 4, most: len as usize };
        for key in [key, hashed] {
            let table = spec(vec![("key".into(), key)], types.clone(), aggregates.clone());
            let paid = state_bytes(&table, Place::Whole).unwrap() as i64;
            if let Some((folding, _)) = measure(&table, Place::Whole, &columns) {
                assert!(folding <= paid + BUFFERS, "seed {seed}: {folding} bytes for {paid}: {:?}", table.aggregates);
            }
        }
    }
    assert!(measured > 200, "only {measured} cases fitted");
}

/// The monthly result of the season: float32 and uint16 while a month is open, and its mask once it is finished.
#[test]
fn a_cast_count_sets_the_width_of_the_state() {
    let aggregate = |name: &str, function, result| Aggregate { name: name.into(), function, column: Some(0), result };
    let most = aggregate("ndvi_max", Function::Max, ValueType::Float32);
    for (count, open) in [(ValueType::UInt16, 6), (ValueType::Int64, 12), (ValueType::UInt8, 5)] {
        let aggregates = vec![most.clone(), aggregate("clear_count", Function::Count, count)];
        let spec = spec(by_cell(), vec![ValueType::Float32], aggregates);
        assert_eq!(state_bytes(&spec, Place::Block(0)).unwrap() as usize, HEIGHT * WIDTH * (open + 1));
        let mut reduction = build(&spec, Place::Block(0), vec![1].into(), None).unwrap();
        let chunk = Chunk {
            item: 0,
            block: 0,
            offset: Shape::zeros(2),
            shape: Shape::new(&[1, 1]),
            selected: None,
            columns: vec![],
        };
        let columns = [Column::dense(nautilus_core::Values::Float32(vec![0.5].into()), 2)];
        reduction.update(&Strip { chunk: &chunk, cells: 0..1, selected: None, columns: &columns }).unwrap();
        assert_eq!(reduction.state_bytes() as usize, HEIGHT * WIDTH * open);
    }
}
