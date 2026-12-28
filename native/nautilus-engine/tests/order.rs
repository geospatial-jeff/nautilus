//! The open state that the planner computes, against a replay of the order that counts what is held after each split.

mod common;

use std::collections::BTreeSet;

use common::{Files, Random, document, plan, raster, season};
use nautilus_core::physical::{HeldBy, PhysicalPlan, Place};
use nautilus_engine::order;

/// The bytes of state that must be there while each split is handled, if everything before it is finished: state is
/// there from the first split that adds to it to the last.
fn replay(plan: &PhysicalPlan) -> Vec<u64> {
    // What each split adds to, as (output, place, group), and the bytes of each such state.
    let touched: Vec<Vec<(usize, Option<u32>, u32)>> = plan
        .splits
        .iter()
        .map(|split| {
            let of = |(at, output): (usize, &nautilus_core::physical::PhysicalOutput)| {
                let group = output.reduction.group_of_item[split.item as usize];
                match output.held {
                    HeldBy::Scan { .. } => vec![(at, None, group)],
                    HeldBy::Owners { .. } => split.blocks.iter().map(|&block| (at, Some(block), group)).collect(),
                }
            };
            plan.outputs.iter().enumerate().flat_map(of).collect()
        })
        .collect();
    let bytes = |&(at, block, _): &(usize, Option<u32>, u32)| {
        let place = block.map_or(Place::Whole, Place::Block);
        let copies = if block.is_none() { plan.instances as u64 + 1 } else { 1 };
        nautilus_reduce::state_bytes(&plan.outputs[at].reduction, place).unwrap() * copies
    };
    let mut open = BTreeSet::new();
    let mut held = vec![];
    for (rank, now) in touched.iter().enumerate() {
        open.extend(now.iter().copied());
        held.push(open.iter().map(bytes).sum());
        let later: BTreeSet<_> = touched[rank + 1..].iter().flatten().collect();
        open.retain(|state| later.contains(state));
    }
    held
}

#[test]
fn the_open_state_equals_a_replay_of_the_order() {
    let mut random = Random(5);
    for case in 0..60 {
        let mut files = Files::default();
        let scenes = 1 + random.below(20) as usize;
        // Scenes that arrive in any order, some of them on one day.
        let when: Vec<_> = (0..scenes).map(|_| random.below(40) as i64).collect();
        let mut constants = season(&when, &mut files);
        let [(row, height), (column, width)] = [0; 2].map(|_| (1024 * random.below(4), 1 + random.below(3 * 1024)));
        constants[1] = raster(height as usize, width as usize);
        let mut document = document("season");
        document["nodes"][0]["read_cog"]["window"] =
            serde_json::json!({"row": row, "column": column, "height": height, "width": width});
        // Both outputs, or one of them, in either order.
        let outputs = document["outputs"].as_array_mut().unwrap();
        match random.below(4) {
            0 => outputs.truncate(1),
            1 => drop(outputs.remove(0)),
            2 => outputs.reverse(),
            _ => {}
        }
        let plan = plan(&document, &constants, &files, 1 + random.below(12) as usize).unwrap();

        let expected = replay(&plan);
        assert_eq!(order::open_state(plan.splits.len(), &plan.state), expected, "case {case}");
        let needed = expected.iter().zip(&plan.splits).map(|(state, split)| state + split.cost()).max().unwrap();
        assert_eq!(order::largest(&plan.splits, &plan.state).needed(), needed, "case {case}");
    }
}

/// How many months of a block are open is what the order is for: one, in place of all of them.
#[test]
fn a_block_has_one_month_open_at_a_time() {
    let mut files = Files::default();
    let constants = season(&(0..64).collect::<Vec<_>>(), &mut files);
    let found = plan(&document("season"), &constants, &files, 12).unwrap();
    let HeldBy::Owners { closes } = &found.outputs[0].held else { panic!("one value per cell has owners") };
    for (block, closes) in closes.iter().enumerate() {
        for (group, closes) in closes.iter().enumerate().take(4) {
            let of_block = found.splits.iter().filter(|split| split.blocks.contains(&(block as u32)));
            let next = of_block
                .zip(0u64..)
                .find(|(split, _)| found.outputs[0].reduction.group_of_item[split.item as usize] as usize == group + 1);
            assert!(next.is_some());
            let first = found.splits.iter().position(|split| {
                split.blocks.contains(&(block as u32))
                    && found.outputs[0].reduction.group_of_item[split.item as usize] as usize == group + 1
            });
            assert!(*closes <= first.unwrap() as u64, "block {block}: a month closes before the next opens");
        }
    }
}
