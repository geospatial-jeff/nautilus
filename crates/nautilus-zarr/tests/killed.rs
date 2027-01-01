//! A process that dies while it writes a group.

mod common;

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use common::{Disk, Random, killed_after, read_all, step, target_of_child};
use nautilus_core::{
    Axis, BlockGrid, Column, Lease, LocalBlobWriter, Result, ResultData, ResultPart, Sink, ValueType, Values,
};
use nautilus_zarr::{Group, GroupWriter};

const BLOCKS: u32 = 12;
const CELLS: u64 = 64;

/// Writes `BLOCKS` x `BLOCKS` blocks of numbers in rising order.
fn write(target: &Path, step: fn()) -> Result<()> {
    let axis = Axis { starts: (0..=BLOCKS as u64).map(|at| at * CELLS).collect() };
    let grid = Arc::new(BlockGrid { axes: vec![axis.clone(), axis], item_axis: None });
    let names = ["y".to_string(), "x".to_string()];
    let arrays = [("a".to_string(), ValueType::Float32), ("b".to_string(), ValueType::Float32)];
    let mut writer =
        GroupWriter::new(target.display().to_string(), LocalBlobWriter::arc(), &[], 1, &grid, &names, &arrays)?;
    writer.open()?;
    step();
    let mut encoder = writer.encoder()?;
    for block in 0..grid.blocks() {
        let (shape, first) = (grid.shape(0, block), grid.origin(0, block));
        let number = |cell| {
            let place = shape.place(cell);
            ((first[0] + place[0] as u64) * BLOCKS as u64 * CELLS + first[1] + place[1] as u64) as f32
        };
        let cells: Vec<f32> = (0..shape.cells()).map(number).collect();
        let columns = vec![Column::dense(Values::Float32(cells.into()), 2); 2];
        let data = ResultData::Block { group: 0, block, shape, columns };
        writer.add(encoder.encode(ResultPart { data, lease: Lease::none() })?)?;
        step();
    }
    writer.commit()?;
    step();
    Ok(())
}

fn assert_whole(target: &Path) {
    let (disk, names) = (Disk::default(), ["a".to_string(), "b".to_string()]);
    let group = Group::open_for(&disk, &target.display().to_string(), &names, None).unwrap();
    for array in read_all(&group, &disk, &names).unwrap() {
        let Values::Float32(cells) = &array.values else { panic!() };
        assert_eq!(cells.len() as u64, (BLOCKS as u64 * CELLS).pow(2));
        assert!(cells.iter().enumerate().all(|(at, cell)| *cell == at as f32));
    }
}

/// Does nothing unless [`killed_after`] has started this process.
#[test]
fn child() {
    if let Some(target) = target_of_child() {
        write(&target, step).unwrap();
    }
}

#[test]
fn a_killed_run_leaves_nothing_that_opens_and_the_next_one_is_right() {
    let folder = tempfile::tempdir().unwrap();
    let target = folder.path().join("out.zarr");
    let steps = (BLOCKS * BLOCKS) as usize + 2;
    let mut random = Random(5);
    let mut remains = 0;
    for round in 0..40 {
        // Every fourth time in the commit or right before or after it.
        let at = if round % 4 == 0 { steps - 1 } else { 1 + random.below(steps as u64) as usize };
        killed_after("child", &target, at, Duration::from_micros(random.below(1500)));
        if target.exists() {
            // It died after the commit, or was not fast enough to die before it.
            assert_whole(&target);
            std::fs::remove_dir_all(&target).unwrap();
            continue;
        }
        remains += 1;
        assert_eq!(folder.path().read_dir().unwrap().count(), 1);
        write(&target, || ()).unwrap();
        assert_whole(&target);
        assert_eq!(folder.path().read_dir().unwrap().count(), 1, "the remains are still there");
        std::fs::remove_dir_all(&target).unwrap();
    }
    assert!(remains > 5, "only {remains} of 40 processes died before the end");
}
