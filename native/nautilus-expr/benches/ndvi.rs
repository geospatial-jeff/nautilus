//! NDVI and the filter of the season on one tile: the program of the plan and a loop written by hand, in turns on one
//! thread, `cargo bench -p nautilus-expr`. The program may take at most 3 times as long; above that this fails.
//!
//! Both get the same tile and give the same two rows of 1,024 cells: the value, and whether the filter keeps it.

use std::hint::black_box;
use std::time::Instant;

use nautilus_core::physical::OutputColumns;
use nautilus_core::plan::{Node, Plan};
use nautilus_core::{Chunk, Column, Native, Program, Shape, ValueType, Values};

const SIDE: usize = 1024;
const CLEAR: [u8; 256] = {
    let mut table = [0; 256];
    let mut at = 0;
    while at < 5 {
        table[[4, 5, 6, 7, 11][at]] = 1;
        at += 1;
    }
    table
};

struct Tile {
    red: Vec<u16>,
    nir: Vec<u16>,
    /// Half the resolution.
    scl: Vec<u8>,
}

#[inline(never)]
fn by_hand(red: &[u16], nir: &[u16], scl: &[u8], ndvi: &mut [f32; SIDE], kept: &mut [u8; SIDE]) {
    let (red, nir) = (&red[..SIDE], &nir[..SIDE]);
    kept.as_chunks_mut::<2>().0.iter_mut().zip(scl).for_each(|(pair, &class)| *pair = [CLEAR[class as usize]; 2]);
    for x in 0..SIDE {
        let (r, n) = (red[x] as f32, nir[x] as f32);
        ndvi[x] = (n - r) / (n + r);
        kept[x] &= (red[x] != 0) as u8 & (nir[x] != 0) as u8;
    }
}

fn hand(tile: &Tile) {
    let (mut ndvi, mut kept) = ([0.0; SIDE], [0; SIDE]);
    for y in 0..SIDE {
        let row = y * SIDE..(y + 1) * SIDE;
        let scl = &tile.scl[y / 2 * (SIDE / 2)..][..SIDE / 2];
        by_hand(&tile.red[row.clone()], &tile.nir[row], scl, &mut ndvi, &mut kept);
        black_box((&ndvi, &kept));
    }
}

/// The columns of the plan that Python writes for the season.
fn program() -> Box<dyn Program> {
    let plan = Plan::from_json(include_str!("../../nautilus-core/tests/plans/season.json")).unwrap();
    let (Node::Filter { condition, .. }, Node::Select { columns, .. }) = (&plan.nodes[1], &plan.nodes[2]) else {
        panic!("another plan")
    };
    let ndvi = columns.iter().find(|column| column.name == "ndvi").unwrap().value.clone();
    let columns = [("red", ValueType::UInt16), ("nir", ValueType::UInt16), ("scl", ValueType::UInt8)];
    let columns = columns.map(|(name, of)| (name.to_string(), of));
    let output = OutputColumns { filter: Some(condition.clone()), columns: vec![ndvi] };
    // Two outputs, as in the season: the second must cost nothing.
    nautilus_expr::compile(&columns, &[output.clone(), output]).unwrap()
}

fn chunk(tile: &Tile, masks: bool) -> Chunk<'_> {
    let band = |values: Values<'static>, valid: Vec<u8>, repeat| Column {
        values,
        valid: masks.then_some(valid.into()),
        repeat: Shape::new(&[repeat; 2]),
    };
    let present = |cells: &[u16]| cells.iter().map(|&v| (v != 0) as u8).collect();
    Chunk {
        item: 0,
        block: 0,
        offset: Shape::zeros(2),
        shape: Shape::new(&[SIDE as u32; 2]),
        selected: None,
        columns: vec![
            band(u16::values(tile.red.clone()), present(&tile.red), 1),
            band(u16::values(tile.nir.clone()), present(&tile.nir), 1),
            band(u8::values(tile.scl.clone()), tile.scl.iter().map(|&v| (v != 0) as u8).collect(), 2),
        ],
    }
}

fn main() {
    let tile = Tile {
        red: (0..SIDE * SIDE).map(|i| (i * 7919 % 5000) as u16).collect(),
        nir: (0..SIDE * SIDE).map(|i| (i * 104_729 % 6000) as u16).collect(),
        scl: (0..SIDE * SIDE / 4).map(|i| (i * 31 % 12) as u8).collect(),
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
