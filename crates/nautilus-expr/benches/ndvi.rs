//! The NDVI of the season on one tile, with a filter that keeps the pixels where neither band is 0: the program of the
//! plan and a loop written by hand, in turns on one thread, `cargo bench -p nautilus-expr`. The program may take at most
//! 3 times as long; above that this fails.
//!
//! Both get the same tile and give the same two rows of 1,024 cells: the value, and whether the filter keeps it.

use std::hint::black_box;
use std::time::Instant;

use nautilus_core::physical::OutputColumns;
use nautilus_core::plan::{BinaryOp, Expr, Literal, Node, Plan};
use nautilus_core::{Chunk, Column, Native, Program, Shape, ValueType};

const SIDE: usize = 1024;

struct Tile {
    red: Vec<u16>,
    nir: Vec<u16>,
}

#[inline(never)]
fn by_hand(red: &[u16], nir: &[u16], ndvi: &mut [f32; SIDE], kept: &mut [u8; SIDE]) {
    let (red, nir) = (&red[..SIDE], &nir[..SIDE]);
    for x in 0..SIDE {
        let (r, n) = (red[x] as f32, nir[x] as f32);
        ndvi[x] = (n - r) / (n + r);
        kept[x] = (red[x] != 0) as u8 & (nir[x] != 0) as u8;
    }
}

fn hand(tile: &Tile) {
    let (mut ndvi, mut kept) = ([0.0; SIDE], [0; SIDE]);
    for y in 0..SIDE {
        let row = y * SIDE..(y + 1) * SIDE;
        by_hand(&tile.red[row.clone()], &tile.nir[row], &mut ndvi, &mut kept);
        black_box((&ndvi, &kept));
    }
}

/// The NDVI of the plan that Python writes for the season, with the filter.
fn program() -> Box<dyn Program> {
    let plan = Plan::from_json(include_str!("../../nautilus-core/tests/plans/season.json")).unwrap();
    let Node::Select { columns, .. } = &plan.nodes[1] else { panic!("another plan") };
    let ndvi = columns.iter().find(|column| column.name == "ndvi").unwrap().value.clone();
    let zero = || Expr::Literal(Literal::Int(0));
    let [red, nir] = ["red", "nir"].map(|name| Expr::binary(BinaryOp::NotEqual, Expr::column(name), zero()));
    let output = OutputColumns { filter: Some(Expr::binary(BinaryOp::And, red, nir)), columns: vec![ndvi] };
    let columns = ["red", "nir"].map(|name| (name.to_string(), ValueType::UInt16));
    // Two outputs, as in the season: the second must cost nothing.
    nautilus_expr::compile(&columns, &[output.clone(), output]).unwrap()
}

fn chunk(tile: &Tile, masks: bool) -> Chunk<'_> {
    let band = |cells: &[u16]| Column {
        values: u16::values(cells.to_vec()),
        valid: masks.then(|| cells.iter().map(|&v| (v != 0) as u8).collect()),
        repeat: Shape::new(&[1, 1]),
    };
    Chunk {
        item: 0,
        block: 0,
        offset: Shape::zeros(2),
        shape: Shape::new(&[SIDE as u32; 2]),
        selected: None,
        columns: vec![band(&tile.red), band(&tile.nir)],
        extra: vec![],
    }
}

fn main() {
    let tile = Tile {
        red: (0..SIDE * SIDE).map(|i| (i * 7919 % 5000) as u16).collect(),
        nir: (0..SIDE * SIDE).map(|i| (i * 104_729 % 6000) as u16).collect(),
    };
    let mut program = program();
    let mut worst: f64 = 0.0;
    for (masks, name) in [(false, "no cell missing"), (true, "zeros missing in every band")] {
        let chunk = chunk(&tile, masks);
        let mut times: [Vec<f64>; 2] = Default::default();
        for _ in 0..200 {
            let start = Instant::now();
            hand(&tile);
            times[0].push(start.elapsed().as_secs_f64());
            let start = Instant::now();
            program
                .run(&chunk, &mut |_, strip| {
                    black_box((&strip.columns[0].values, strip.selected));
                    Ok(())
                })
                .unwrap();
            times[1].push(start.elapsed().as_secs_f64());
        }
        // The fastest turn of each is the one that other programs disturbed least.
        let [hand, engine] = times.map(|times| times.into_iter().fold(f64::INFINITY, f64::min) * 1e9);
        let cells = (SIDE * SIDE) as f64;
        println!(
            "{name}: by hand {:.3} ns a cell, program {:.3}, ratio {:.2}",
            hand / cells,
            engine / cells,
            engine / hand
        );
        worst = worst.max(engine / hand);
    }
    assert!(worst <= 3.0, "the program takes {worst:.2} times as long as the loop written by hand");
}
