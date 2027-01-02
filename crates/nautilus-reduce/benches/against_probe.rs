//! The two loops that the target jobs spend their time in, against the same loops of the probes that the engine was
//! designed with. They take turns in one thread, so what else the machine does changes the ratio little.
//!
//! `cargo bench -p nautilus-reduce` prints the ratios and fails if one is above 1.25.

use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

use nautilus_core::physical::{Aggregate, Function, KeyLayout, Labels, Place, ReductionSpec};
use nautilus_core::{Axis, BlockGrid, Chunk, Column, Reduction, Shape, Strip, ValueType, Values};
use nautilus_reduce::build;

const LIMIT: f64 = 1.25;
const TURNS: usize = 300;

/// Numbers that look random and are the same in every run.
fn random(state: &mut u64) -> usize {
    *state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    (*state >> 33) as usize
}

fn reduction(shape: &[usize], key: KeyLayout, columns: Vec<ValueType>, of: [Aggregate; 2]) -> Box<dyn Reduction> {
    let axes = shape.iter().map(|&cells| Axis { starts: vec![0, cells as u64] }).collect();
    let spec = ReductionSpec {
        group_of_item: vec![0].into(),
        group_keys: vec![],
        groups: 1,
        keys: vec![("key".into(), key)],
        aggregates: of.into(),
        columns,
        grid: Arc::new(BlockGrid { axes, item_axis: None }),
        drop_nulls: true,
    };
    build(&Arc::new(spec), Place::Whole, vec![1].into()).unwrap()
}

fn fold(into: &mut dyn Reduction, shape: Shape, selected: Option<&[u8]>, columns: &[Column<'_>]) {
    let chunk = Chunk {
        item: 0,
        block: 0,
        offset: Shape::zeros(shape.len()),
        shape,
        selected: None,
        columns: vec![],
        extra: vec![],
    };
    for cells in chunk.strips() {
        let slice = |column: usize| columns[column].slice(cells.clone());
        let selected = selected.map(|kept| &kept[cells.clone()]);
        // Without a list on the heap, which the operators do not need either.
        match columns.len() {
            1 => into.update(&Strip { chunk: &chunk, cells: cells.clone(), selected, columns: &[slice(0)] }),
            _ => into.update(&Strip { chunk: &chunk, cells: cells.clone(), selected, columns: &[slice(0), slice(1)] }),
        }
        .unwrap();
    }
}

/// Runs all programs in turns and prints the fastest turn of each. The first is ours. Returns its ratio to the
/// fastest of the others.
fn compare(what: &str, cells: usize, programs: &mut [(&str, &mut dyn FnMut())]) -> f64 {
    let mut best = vec![Duration::MAX; programs.len()];
    for _ in 0..TURNS {
        for ((_, run), best) in programs.iter_mut().zip(&mut best) {
            let start = Instant::now();
            run();
            *best = start.elapsed().min(*best);
        }
    }
    for ((name, _), best) in programs.iter().zip(&best) {
        println!("{what}, {name}: {:.3} ns a cell", best.as_nanos() as f64 / cells as f64);
    }
    let ratio = best[0].as_secs_f64() / best[1..].iter().min().unwrap().as_secs_f64();
    println!("{what}: {ratio:.2} times the fastest probe\n");
    ratio
}

/// The mean and the count per field of one tile of the season, whose fields are about 38 cells wide with a border of
/// one cell between them.
fn labels() -> f64 {
    const TILE: usize = 1024;
    let mut state = 1;
    let (mut raster, mut start) = (vec![0i32; TILE * TILE], 0);
    for top in (0..TILE).step_by(64) {
        let mut line = vec![0; TILE];
        let mut at = 0;
        while at < TILE {
            let end = (at + 27 + random(&mut state) % 23).min(TILE);
            start += 1;
            line[at + 1..end].fill(start);
            at = end;
        }
        (top + 1..top + 64).for_each(|row| raster[row * TILE..][..TILE].copy_from_slice(&line));
    }
    let fields = start as usize + 1;
    let selected: Vec<u8> = (0..TILE * TILE).map(|_| (random(&mut state) % 3 != 0) as u8).collect();
    let ndvi: Vec<f32> = (0..TILE * TILE).map(|_| (random(&mut state) % 2000) as f32 / 1000.0 - 1.0).collect();

    // Ours: the filter apart from the values.
    let known = Arc::new(Labels::new(&raster, [TILE, TILE], Some(0)).unwrap());
    let of = |name: &str, function, result| Aggregate { name: name.into(), function, column: Some(0), result };
    let of = [of("mean", Function::Mean, ValueType::Float64), of("n", Function::Count, ValueType::Int64)];
    let mut ours = reduction(&[TILE, TILE], KeyLayout::Raster(known), vec![ValueType::Float32], of);
    let columns = [Column::dense(Values::Float32(ndvi.as_slice().into()), 2)];
    let shape = Shape::new(&[TILE as u32; 2]);

    // `architect-2`: a label per cell.
    let labels: Vec<u16> = raster.iter().map(|&label| label as u16).collect();
    let mut per_cell = vec![(0f64, 0u64); fields];

    // `arrays`: runs of labels, and NaN for the dropped cells.
    let hidden: Vec<f32> = ndvi.iter().zip(&selected).map(|(&v, &kept)| if kept != 0 { v } else { f32::NAN }).collect();
    let mut runs: Vec<Vec<(u32, u32, i32)>> = vec![];
    for row in raster.chunks(TILE) {
        let mut at = 0;
        let run = |run: &[i32]| {
            at += run.len() as u32;
            (at - run.len() as u32, at, run[0])
        };
        runs.push(row.chunk_by(|a, b| a == b).map(run).collect());
    }
    let (mut total, mut seen) = (vec![0f64; fields], vec![0u32; fields]);

    compare(
        "labels",
        TILE * TILE,
        &mut [
            ("nautilus", &mut || fold(&mut *ours, shape, Some(&selected), &columns)),
            ("probe with a label per cell", &mut || {
                for ((v, o), l) in ndvi.iter().zip(&selected).zip(&labels) {
                    let s = &mut per_cell[*l as usize];
                    s.0 += if *o != 0 { *v as f64 } else { 0.0 };
                    s.1 += *o as u64;
                }
                black_box(&mut per_cell);
            }),
            ("probe with runs of labels", &mut || {
                for (row, runs) in hidden.chunks(TILE).zip(&runs) {
                    row_by_runs(row, runs, &mut total, &mut seen);
                }
                black_box((&mut total, &mut seen));
            }),
        ],
    )
}

/// `zonal_row` of the probe `arrays`.
#[inline(never)]
fn row_by_runs(v: &[f32], runs: &[(u32, u32, i32)], total: &mut [f64], n: &mut [u32]) {
    for &(start, end, id) in runs {
        let part = &v[start as usize..end as usize];
        let (mut sum, mut seen) = ([0f64; 8], [0u32; 8]);
        let (chunks, remainder) = part.as_chunks::<8>();
        for (i, &x) in remainder.iter().enumerate() {
            sum[i] += if x.is_nan() { 0.0 } else { x as f64 };
            seen[i] += !x.is_nan() as u32;
        }
        for c in chunks {
            for i in 0..8 {
                sum[i] += if c[i].is_nan() { 0.0 } else { c[i] as f64 };
                seen[i] += !c[i].is_nan() as u32;
            }
        }
        total[id as usize] += sum.iter().sum::<f64>();
        n[id as usize] += seen.iter().sum::<u32>();
    }
}

/// The sum and the count by 1,000 keys of a batch of the Parquet job.
fn narrow_keys() -> f64 {
    const ROWS: usize = 65_536;
    let mut state = 1;
    let keys: Vec<i64> = (0..ROWS).map(|_| random(&mut state) as i64 % 1000).collect();
    let values: Vec<f64> = (0..ROWS).map(|_| random(&mut state) as f64 / 1e6).collect();

    let of = |name: &str, function, result| Aggregate { name: name.into(), function, column: Some(1), result };
    let of = [of("total", Function::Sum, ValueType::Float64), of("n", Function::Count, ValueType::Int64)];
    let key = KeyLayout::Range { column: 0, low: 0, len: 1000, value_type: ValueType::Int64 };
    let mut ours = reduction(&[ROWS], key, vec![ValueType::Int64, ValueType::Float64], of);
    let columns = [Values::Int64(keys.as_slice().into()), Values::Float64(values.as_slice().into())];
    let columns = columns.map(|values| Column::dense(values, 1));

    let (mut sum, mut n, mut index) = (vec![0f64; 1000], vec![0u64; 1000], vec![0u32; 1024]);
    let mut pairs = vec![(0f64, 0u64); 1000];
    compare(
        "narrow keys",
        ROWS,
        &mut [
            ("nautilus", &mut || fold(&mut *ours, Shape::new(&[ROWS as u32]), None, &columns)),
            ("probe in strips", &mut || {
                for (k, v) in keys.chunks(1024).zip(values.chunks(1024)) {
                    let index = &mut index[..k.len()];
                    index.iter_mut().zip(k).for_each(|(o, &k)| *o = k as u32);
                    index.iter().zip(v).for_each(|(&i, &v)| sum[i as usize] += v);
                    index.iter().for_each(|&i| n[i as usize] += 1);
                }
                black_box((&mut sum, &mut n));
            }),
            ("probe with pairs", &mut || {
                for (&k, &v) in keys.iter().zip(&values) {
                    let e = &mut pairs[k as usize];
                    e.0 += v;
                    e.1 += 1;
                }
                black_box(&mut pairs);
            }),
        ],
    )
}

fn main() {
    let ratios = [labels(), narrow_keys()];
    if ratios.iter().any(|&ratio| ratio > LIMIT) {
        println!("a ratio is above {LIMIT}");
        std::process::exit(1);
    }
}
