//! What `explain` says about the target jobs. Its numbers are compared with those of the plan, not with a stored text,
//! because the sizes of states and buffers belong to other crates.

mod common;

use std::collections::BTreeMap;

use common::{Files, document, season, weather};
use nautilus_core::plan::{Constant, Plan};
use nautilus_engine::Limits;
use nautilus_engine::planner::{self, Planned};
use nautilus_engine::{explain, order};
use serde_json::Value;

const MB: u64 = 1_000_000;

fn explained(document: &Value, constants: &[Constant], files: &Files) -> (Planned, String) {
    let limits = Limits { threads: 12, memory: 2000 * MB };
    let planned = planner::plan(&Plan::from_json(&document.to_string()).unwrap(), constants, files, 12).unwrap();
    let headers = files.reads.lock().unwrap().len() as u64;
    let text = explain::explain(&planned.physical, planned.leader, limits, headers).unwrap();
    println!("{text}");
    (planned, text)
}

#[test]
fn the_season() {
    let mut files = Files::default();
    let constants = season(&(0..64).collect::<Vec<_>>(), &mut files);
    let (planned, text) = explained(&document("season"), &constants, &files);
    for line in [
        "  columns   red, nir, scl\n",
        "  parts     384 splits, each of 1 item and at most 6 blocks\n",
        "  requests  1152 for at most ",
        "and 192 for headers before\n",
        "  order     month after month, row after row of blocks, so that monthly.zarr has little open\n",
        "stages on 12 threads\n",
        "  scan      12 instances: decode, filter, compute, fold small state\n",
        // An owner per block for the array, and one for the table.
        "  state     37 instances: ",
        "  encode    12 instances: ",
        "  sink      2 instances: ",
        "output monthly.zarr\n",
        "  filter    (scl.is_in([4, 5, 6, 7, 11]) & (red != 0)) & (nir != 0)\n",
        "  key       month: constant within an item",
        "            5 groups of these keys",
        "  key       y: the place in a block\n",
        "  compute   clear_count: count of (nir.cast('float32') - red.cast('float32')) / ",
        ", as uint16\n",
        "  state     held by 36 owners, one per block: ",
        "output field_week.parquet\n",
        "  key       field_id: a raster of ",
        "  state     held by the scan: ",
        "a group for 13 copies, one per instance and a merged one\n",
    ] {
        assert!(text.contains(line), "no {line:?} in\n{text}");
    }
    check_memory(&planned, &text);
}

#[test]
fn the_mean_per_latitude() {
    let mut files = Files::default();
    weather(&mut files, [3, 721, 1440], 1);
    let (planned, text) = explained(&document("zarr"), &[], &files);
    for line in [
        "  requests  none; at most ",
        " from local files\n",
        "  order     item after item\n",
        "  state     1 instance: ",
        "output collect\n",
        "  key       latitude: the place along an axis, 721 values\n",
        "  compute   mean: mean of temperature, as float64\n",
        "0 of 1 close before the end\n",
    ] {
        assert!(text.contains(line), "no {line:?} in\n{text}");
    }
    check_memory(&planned, &text);
}

/// The parts of the memory add up to the total, and the state and the split are the largest that the order needs.
fn check_memory(planned: &Planned, text: &str) {
    let part = text.split("\nmemory at least ").nth(1).unwrap();
    let number = |text: &str| text.split_whitespace().next().unwrap().parse::<f64>().unwrap();
    let mut lines = part.lines();
    let total = number(lines.next().unwrap());
    let parts: BTreeMap<_, _> =
        lines.map(|line| line.trim_start().split_once(' ').unwrap()).map(|(name, of)| (name, number(of))).collect();
    assert_eq!(parts.keys().copied().collect::<Vec<_>>(), ["buffers", "process", "requests", "split", "state"]);
    // Each is rounded to 1 MB or better.
    assert!((parts.values().sum::<f64>() - total).abs() <= 3.0, "{part}");
    let worst = order::largest(&planned.physical.splits, &planned.physical.state);
    for (name, bytes) in [("state", worst.state), ("split", worst.split), ("buffers", planned.physical.fixed_bytes)] {
        assert!((parts[name] - bytes as f64 / 1e6).abs() <= 0.5, "{name}: {bytes} bytes in\n{part}");
    }
}
