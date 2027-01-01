//! What `explain` says about the target jobs. Its numbers are compared with those of the plan, not with a stored text,
//! because the sizes of states and buffers belong to other crates.

mod common;

use std::collections::BTreeMap;

use common::{Files, document, measurements, plans, season, weather};
use nautilus_cache::Kept;
use nautilus_core::ErrorKind;
use nautilus_core::physical::Route;
use nautilus_core::plan::{Constant, Plan};
use nautilus_engine::Limits;
use nautilus_engine::explain::{self, ProcessInfo, Processes};
use nautilus_engine::planner::{self, Planned};
use nautilus_engine::{deal, order};
use serde_json::Value;

const MB: u64 = 1_000_000;

fn explained(document: &Value, constants: &[Constant], files: &Files) -> (Planned, String) {
    let limits = Limits { threads: 12, memory: 2000 * MB };
    let plan = Plan::from_json(&document.to_string()).unwrap();
    let planned = planner::plan(&plan, constants, files, 12).unwrap();
    let headers = files.reads.lock().unwrap().len() as u64;
    let text = explain::explain(&planned.physical, planned.leader, limits, headers).unwrap();
    println!("{text}");
    (planned, text)
}

fn process_infos(names: &[String], threads: &[usize], memory: &[u64]) -> Vec<ProcessInfo> {
    names
        .iter()
        .zip(threads)
        .zip(memory)
        .map(|((name, &threads), &memory)| ProcessInfo { name: name.clone(), threads, memory })
        .collect()
}

/// `1 group`, `2 groups`, as the text counts.
fn many(count: usize, what: &str) -> String {
    format!("{count} {what}{}", if count == 1 { "" } else { "s" })
}

#[test]
fn the_season() {
    let mut files = Files::default();
    let constants = season(&(0..64).collect::<Vec<_>>(), &mut files);
    let (planned, text) = explained(&document("season"), &constants, &files);
    for line in [
        "  columns   red, nir\n",
        "  parts     384 splits, each of 1 item and at most 6 blocks\n",
        "  requests  768 for at most ",
        "and 128 for headers before\n",
        "  order     month after month, row after row of blocks, so that monthly.zarr has little open\n",
        "stages on 12 threads\n",
        "  scan      12 instances: decode, filter, compute, fold small state\n",
        // An owner per block for the array, and one for the table.
        "  state     37 instances: ",
        "  encode    12 instances: ",
        "  sink      2 instances: ",
        "output monthly.zarr\n",
        "  key       month: constant within an item",
        "            5 groups of these keys",
        "  key       y: the place in a block\n",
        "  compute   observations: count of (nir.cast('float32') - red.cast('float32')) / ",
        ", as uint16\n",
        "  state     held by 36 owners, one per block: ",
        "output field_week.parquet\n",
        "  key       field_id: a raster of ",
        "  state     held by the scan: ",
        "a group for 13 copies, one per instance and a merged one\n",
    ] {
        assert!(text.contains(line), "no {line:?} in\n{text}");
    }
    check_memory(&planned, &text, &["buffers", "process", "requests", "split", "state"]);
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
    check_memory(&planned, &text, &["buffers", "process", "requests", "split", "state"]);
}

/// The season on three processes, of which the last has half the threads and half the memory of the others. All say the
/// same of the run, and each its own of itself.
#[test]
fn the_season_on_three_processes() {
    let mut files = Files::default();
    let constants = season(&(0..64).collect::<Vec<_>>(), &mut files);
    let document = document("season");
    let names = ["local", "worker-0@box-a", "worker-1@box-b"].map(String::from);
    let (threads, memory) = ([12, 12, 6], [2000 * MB, 2000 * MB, 1000 * MB]);

    let (deal, plans) = plans(&document, &constants, &files, &threads, None);
    let dealt = &deal.ranges;
    assert!(dealt.iter().all(|range| range.end - range.start > 1), "{dealt:?}");
    let list = process_infos(&names, &threads, &memory);
    let processes = Processes { list: &list, deal: &deal };
    let kept = Kept::new(250 * MB);
    let of_the_run = [
        "run on 3 processes, each with a range of the 384 parts in proportion to its threads\n",
        ", and 40 for headers before\n",
        "  order     month after month, row after row of blocks, so that monthly.zarr has little open\n",
        "output monthly.zarr\n",
        "  state     held by 36 owners, one per block: ",
        "output field_week.parquet\n",
        // An owner per block for the array, and one for the table, in every process.
        "  state     37 instances: ",
        // What it may keep, and 64 MiB.
        "  cache     250 MB for what it keeps\n",
        "  room      67 MB for what other processes send it\n",
    ];
    let (second, third) = (dealt[1].start + 1, dealt[2].start + 1);
    let of_the_ranges = [
        format!("  local           12 threads, limit 2000 MB: parts 1 to {}, together about ", dealt[0].end),
        format!("  worker-0@box-a  12 threads, limit 2000 MB: parts {second} to {}, together about ", dealt[1].end),
        format!("  worker-1@box-b  6 threads, limit 1000 MB: parts {third} to 384, together about "),
    ];

    // The groups that are merged, counted by their homes; the parts that their homes wait for; and the parts that
    // are sent to a home in another process.
    let (mut merged, mut parts, mut sent) = (0, 0, 0);
    for (process, planned) in plans.iter().enumerate() {
        let limits = Limits { threads: threads[process], memory: memory[process] };
        let text = explain::explain_several(&planned.physical, planned.leader, limits, 40, &processes, &kept).unwrap();
        println!("{text}");
        // The room of 64 MiB is larger only for a payload that is.
        assert!(deal::largest_payload(&planned.physical).unwrap() < 64 << 20);

        let share = planned.physical.share.as_ref().unwrap();
        let waited_for = share.mergers.iter().flat_map(|merger| merger.parts.iter()).filter(|parts| **parts > 0);
        let (here, from) = (waited_for.clone().count(), waited_for.sum::<u32>() as usize);
        let leaves = |route: &&Route| matches!(route, Route::Merger { process: home, .. } if *home as usize != process);
        let away = share.routes.iter().flatten().flat_map(|routes| routes.iter()).filter(leaves).count();
        (merged, parts, sent) = (merged + here, parts + from, sent + away);

        let (name, instances) = (&names[process], many(threads[process], "instance"));
        let (mergers, groups) = (many(share.mergers.len(), "instance"), [many(here, "group"), many(away, "group")]);
        // Only the process that called the run has the sinks.
        let compressed = ["store what other processes have compressed", "send to the process that called the run"];
        let own = planned.physical.splits.len();
        let of_the_process = [
            format!("of these {name} reads\n"),
            format!("  parts     {}, each of 1 item and at most 6 blocks\n", many(own, "split")),
            format!("stages of {name} on {}\n", many(threads[process], "thread")),
            format!("  scan      {instances}: decode, filter, compute, fold small state\n"),
            format!("  merge     {mergers}: merge what several processes have folded of a group\n"),
            format!("            {} merged here, {} sent to another process\n", groups[0], groups[1]),
            format!("  encode    {instances}: compress, and {}\n", compressed[usize::from(process > 0)]),
            format!("a group for {} copies, one per instance and a merged one\n", threads[process] + 1),
            format!("memory of {name} at least "),
            format!(" of the limit of {} MB\n", memory[process] / MB),
            format!(" of its {own} is read ("),
        ];
        check_lines(&text, &of_the_run);
        check_lines(&text, &of_the_ranges);
        check_lines(&text, &of_the_process);
        assert_eq!(text.contains("  sink      2 instances: "), process == 0, "{text}");
        check_memory(planned, &text, &OF_SEVERAL);
    }
    // The ranges end within months and weeks. A home waits for its own part and for one from every process that
    // sends it one.
    assert!(merged > 0);
    assert_eq!(parts, merged + sent);
}

/// Here the first process has no part and the second has one.
#[test]
fn a_process_without_a_split() {
    let mut files = Files::default();
    measurements(&mut files);
    let names = ["local", "a", "b"].map(String::from);
    let (threads, memory) = ([2; 3], [500 * MB; 3]);
    let ranges = |_| vec![0..0, 0..1, 1..4];
    let (deal, plans) = plans(&document("parquet"), &[], &files, &threads, Some(&ranges));
    let list = process_infos(&names, &threads, &memory);
    let processes = Processes { list: &list, deal: &deal };
    let (limits, kept) = (Limits { threads: 2, memory: 500 * MB }, Kept::new(0));
    let text_of = |process: usize| {
        let planned = &plans[process];
        let text = explain::explain_several(&planned.physical, planned.leader, limits, 0, &processes, &kept).unwrap();
        println!("{text}");
        text
    };

    let text = text_of(0);
    let of_the_first = [
        "each with a range of the 4 parts in proportion",
        "  local  2 threads, limit 500 MB: no part\n",
        "  a      2 threads, limit 500 MB: part 1, about ",
        "  b      2 threads, limit 500 MB: parts 2 to 4, together about ",
        "  parts     0 splits, each of 1 item and at most 0 blocks\n",
        "stages of local on 2 threads\n",
        "  merge     0 instances: ",
        "            0 groups merged here, 0 groups sent to another process\n",
        "0 of 0 close before the end\n",
        "  mergers   0 MB for the groups that this process merges for others\n",
        "  state     0 MB open at once (collect 0 MB)\n",
        "  split     0 MB for that split\n",
    ];
    check_lines(&text, &of_the_first);
    check_memory(&plans[0], &text, &OF_SEVERAL);

    // The one group has splits in the other two, of which the first is its home.
    let of_its_home = [
        "stages of a on 2 threads\n",
        "  merge     1 instance: ",
        "            1 group merged here, 0 groups sent to another process\n",
        " of its 1 is read (",
    ];
    check_lines(&text_of(1), &of_its_home);
    let of_the_other = [
        "stages of b on 2 threads\n",
        "  merge     0 instances: ",
        "            0 groups merged here, 1 group sent to another process\n",
        " of its 3 is read (",
    ];
    check_lines(&text_of(2), &of_the_other);
}

#[test]
fn what_is_no_process_of_a_run_on_several_is_an_error() {
    let mut files = Files::default();
    measurements(&mut files);
    let names = ["local", "a"].map(String::from);
    let (threads, memory) = ([2; 2], [500 * MB; 2]);
    let (limits, kept) = (Limits { threads: 2, memory: 500 * MB }, Kept::new(0));
    let (_, alone) = plans(&document("parquet"), &[], &files, &[2], None);
    let (deal, plans) = plans(&document("parquet"), &[], &files, &threads, None);
    let kind = |planned: &Planned, processes: Processes<'_>| {
        let text = explain::explain_several(&planned.physical, planned.leader, limits, 0, &processes, &kept);
        text.map_err(|error| error.kind)
    };
    let list = process_infos(&names, &threads, &memory);
    let processes = Processes { list: &list, deal: &deal };
    assert!(kind(&plans[1], processes).is_ok());
    assert_eq!(kind(&alone[0], processes), Err(ErrorKind::Internal));
    // A list that has not one entry per process.
    assert_eq!(kind(&plans[1], Processes { list: &list[..1], ..processes }), Err(ErrorKind::Internal));
}

/// The parts of the memory of one process of several.
const OF_SEVERAL: [&str; 8] = ["buffers", "cache", "mergers", "process", "requests", "room", "split", "state"];

/// Fails unless the text has every line.
fn check_lines<Line: AsRef<str>>(text: &str, lines: &[Line]) {
    for line in lines {
        assert!(text.contains(line.as_ref()), "no {:?} in\n{text}", line.as_ref());
    }
}

/// The parts of the memory are those named, they add up to the total, and the state and the split are the largest
/// that the order of the process's own splits needs.
fn check_memory(planned: &Planned, text: &str, names: &[&str]) {
    let part = text.split("\nmemory ").nth(1).unwrap();
    let number = |text: &str| text.split_whitespace().next().unwrap().parse::<f64>().unwrap();
    let mut lines = part.lines();
    let total = number(lines.next().unwrap().split("at least ").nth(1).unwrap());
    let parts: BTreeMap<_, _> =
        lines.map(|line| line.trim_start().split_once(' ').unwrap()).map(|(name, of)| (name, number(of))).collect();
    assert_eq!(parts.keys().copied().collect::<Vec<_>>(), names);
    // Each part and the total are rounded to 1 MB or better.
    assert!((parts.values().sum::<f64>() - total).abs() <= (parts.len() + 1) as f64 / 2.0, "{part}");
    let plan = &planned.physical;
    let worst = order::largest(&plan.splits, &plan.state);
    let mut expected = vec![("state", worst.state), ("split", worst.split), ("buffers", plan.fixed_bytes)];
    if plan.share.is_some() {
        expected.push(("mergers", deal::merger_bytes(plan).unwrap()));
    }
    for (name, bytes) in expected {
        assert!((parts[name] - bytes as f64 / 1e6).abs() <= 0.5, "{name}: {bytes} bytes in\n{part}");
    }
}
