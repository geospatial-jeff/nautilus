//! How a run is divided among its processes: the deal of its parts, and the plan that each process makes of its own.

// A deal of one process is a list of one range, which clippy takes for a mistaken list of numbers.
#![allow(clippy::single_range_in_vec_init)]

mod common;

use std::collections::BTreeSet;
use std::ops::Range;

use common::{
    Files, Random, document, measurements, measurements_in, plan, plans, raster, season, small_season, weather,
};
use nautilus_core::physical::{HeldBy, NEVER, PhysicalOutput, Place, Route, Share, StateCost};
use nautilus_core::plan::Plan;
use nautilus_core::{ErrorKind, Rank, ReadRange, Split};
use nautilus_engine::deal::{Deal, Part, deal, largest_payload, merger_bytes};
use nautilus_engine::planner::{Outline, Planned};
use serde_json::json;

fn share(planned: &Planned) -> &Share {
    planned.physical.share.as_ref().expect("the plan is that of one process of several")
}

/// Fails unless a process reads the blocks of its parts and no others. It joins and orders them as it likes.
fn assert_reads_its_parts(deal: &Deal, process: usize, planned: &Planned, what: &str) {
    let range = deal.ranges[process].start as usize..deal.ranges[process].end as usize;
    let of_part =
        |part: &Part| (part.first..part.first + part.count).map(|block| (part.item, block)).collect::<Vec<_>>();
    let mut expected: Vec<_> = deal.parts[range].iter().flat_map(of_part).collect();
    let of_split = |split: &Split| split.blocks.iter().map(|&block| (split.item, block)).collect::<Vec<_>>();
    let mut found: Vec<_> = planned.physical.splits.iter().flat_map(of_split).collect();
    expected.sort_unstable();
    found.sort_unstable();
    assert_eq!(found, expected, "{what}, process {process}");
}

/// Where the closed groups of one output go, per place and group.
fn routes(planned: &Planned, output: usize) -> Vec<Vec<Route>> {
    share(planned).routes[output].iter().map(|of_place| of_place.to_vec()).collect()
}

/// How many groups the mergers of a process wait for.
fn merged_here(planned: &Planned) -> usize {
    share(planned).mergers.iter().flat_map(|merger| merger.parts.iter()).filter(|parts| **parts > 0).count()
}

/// Splits that cost these bytes, one item each.
fn splits(costs: &[u64]) -> Vec<Split> {
    let split = |(item, &bytes): (u32, &u64)| Split {
        item,
        blocks: vec![0],
        reads: if bytes == 0 { vec![] } else { vec![ReadRange::part("object".into(), 0..bytes)] },
        decoded_bytes: 0,
    };
    (0..).zip(costs).map(split).collect()
}

#[test]
fn the_deal_follows_the_weights() {
    assert_eq!(deal(&splits(&[10; 12]), &[1, 2, 3]), [0..2, 2..6, 6..12]);
    // By what the splits cost, not by their number.
    assert_eq!(deal(&splits(&[50, 10, 10, 10, 10, 10]), &[1, 1]), [0..1, 1..6]);
    assert_eq!(deal(&splits(&[10; 7]), &[5]), [0..7]);
    // An end that lies as far from one cut as from the next takes the earlier one.
    assert_eq!(deal(&splits(&[10; 3]), &[1, 1]), [0..1, 1..3]);
    // Splits that cost nothing are dealt by their number.
    assert_eq!(deal(&splits(&[0; 4]), &[1, 1]), [0..2, 2..4]);
}

#[test]
fn a_deal_may_leave_a_process_without_a_split() {
    assert_eq!(deal(&splits(&[10; 2]), &[1, 1, 1, 1]), [0..0, 0..1, 1..1, 1..2]);
    assert_eq!(deal(&[], &[3, 1]), [0..0, 0..0]);
    assert_eq!(deal(&splits(&[10; 5]), &[2, 0, 3]), [0..2, 2..2, 2..5]);
    assert_eq!(deal(&splits(&[10; 5]), &[]), Vec::<Range<u64>>::new());
}

/// Each range ends at the cut that is nearest to its share of the bytes, found by trying every cut.
#[test]
fn every_range_ends_as_near_to_its_share_as_a_cut_can_be() {
    let mut random = Random(6);
    for case in 0..200 {
        let costs: Vec<_> = (0..random.below(30)).map(|_| random.below(1000)).collect();
        let weights: Vec<_> = (0..1 + random.below(5)).map(|_| 1 + random.below(16) as usize).collect();
        let dealt = deal(&splits(&costs), &weights);
        assert_eq!(dealt.len(), weights.len(), "case {case}");
        assert_eq!((dealt[0].start, dealt[dealt.len() - 1].end), (0, costs.len() as u64), "case {case}");
        assert!(dealt.windows(2).all(|pair| pair[0].end == pair[1].start), "case {case}: {dealt:?}");

        // Bytes below each cut, as the deal counts them, and how far a cut is from a share, times the weights.
        let below = |cut: u64| costs[..cut as usize].iter().map(|&cost| cost.max(1) as i128).sum::<i128>();
        let (all, weight) = (below(costs.len() as u64), weights.iter().sum::<usize>() as i128);
        let mut before = 0;
        for (range, own) in dealt.iter().zip(&weights).take(weights.len() - 1) {
            before += *own as i128;
            let gap = |cut: u64| (below(cut) * weight - all * before).abs();
            let least = (0..=costs.len() as u64).map(&gap).min().unwrap();
            assert_eq!(gap(range.end), least, "case {case}: {dealt:?} of {costs:?} for {weights:?}");
        }
    }
}

/// The small season has ten parts in the order of its months. The first boundary lies within the first month and the
/// second within the second.
#[test]
fn a_group_that_a_boundary_cuts_is_merged_in_one_home() {
    let mut files = Files::default();
    let (document, constants) = small_season(&mut files);
    let dealt = [0..3, 3..7, 7..10];
    let alone = plan(&document, &constants, &files, 12).unwrap();
    assert_eq!((merger_bytes(&alone).unwrap(), largest_payload(&alone).unwrap()), (0, 0));

    // The other processes have other numbers of threads, which must change nothing.
    let (deal, plans) = plans(&document, &constants, &files, &[12, 4, 7], Some(&|_| dealt.to_vec()));
    assert_eq!(deal.parts.len(), 10);
    for (process, planned) in plans.iter().enumerate() {
        assert_eq!((share(planned).process, share(planned).processes), (process, 3));
        assert_reads_its_parts(&deal, process, planned, "the small season");
    }

    let here = Route::Here;
    let to = |process, instance| Route::Merger { process, instance };
    // The array, per block and month. Only the first month has splits on both sides of a boundary, in the blocks 2
    // and 3: process 0 has item 0 of them and process 1 has item 2. The second month is whole in process 1 for the
    // blocks 0 and 1, and whole in process 2 for the blocks 2 and 3.
    let of_array = vec![vec![here, here], vec![here, here], vec![to(0, 0), here], vec![to(1, 0), here]];
    assert_eq!(routes(&plans[0], 0), of_array);
    assert_eq!(routes(&plans[1], 0), of_array);
    assert_eq!(routes(&plans[2], 0), vec![vec![here, here]; 4]);
    // The table, per week. The first week is whole in process 0; all three have splits of the second, and the
    // processes 1 and 2 of the third.
    assert_eq!(routes(&plans[0], 1), [[here, to(1, 1), here]]);
    assert_eq!(routes(&plans[1], 1), [[here, to(1, 1), to(1, 1)]]);
    assert_eq!(routes(&plans[2], 1), [[here, to(1, 1), to(1, 1)]]);

    let mergers = |process: usize| -> Vec<(usize, Place, Vec<u32>)> {
        let mergers = share(&plans[process]).mergers.iter();
        mergers.map(|merger| (merger.output, merger.place, merger.parts.to_vec())).collect()
    };
    assert_eq!(mergers(0), [(0, Place::Block(2), vec![2, 0])]);
    assert_eq!(mergers(1), [(0, Place::Block(3), vec![2, 0]), (1, Place::Whole, vec![0, 3, 2])]);
    assert!(mergers(2).is_empty());

    // Each process closes its groups by its own splits, counted from its first.
    let owners = |closes: [[Rank; 2]; 4]| HeldBy::Owners {
        closes: closes.iter().map(|of_block| of_block.to_vec().into()).collect(),
    };
    let scan = |closes: [Rank; 3]| HeldBy::Scan { closes: closes.to_vec().into() };
    let held = |process: usize| -> Vec<HeldBy> {
        plans[process].physical.outputs.iter().map(|output| output.held.clone()).collect()
    };
    assert_eq!(held(0), [owners([[2, NEVER], [2, NEVER], [3, NEVER], [3, NEVER]]), scan([3, 2, NEVER])]);
    assert_eq!(held(1), [owners([[NEVER, 4], [NEVER, 4], [1, NEVER], [1, NEVER]]), scan([NEVER, 3, 4])]);
    assert_eq!(held(2), [owners([[NEVER; 2], [NEVER; 2], [NEVER, 3], [NEVER, 3]]), scan([NEVER, 2, 3])]);
    // The reader of each pays for the state of its own splits: a month per block that it has, and its weeks.
    let paid: Vec<_> = plans.iter().map(|planned| planned.physical.state.len()).collect();
    assert_eq!(paid, [6, 6, 4]);

    // What a process sets aside for the others: a state per group that it is the home of.
    let state =
        |output: usize, place| nautilus_reduce::state_bytes(&plans[0].physical.outputs[output].reduction, place);
    let (array, table) = (state(0, Place::Block(2)).unwrap(), state(1, Place::Whole).unwrap());
    assert_eq!(state(0, Place::Block(3)).unwrap(), array, "the blocks of the window have one size");
    let set_aside: Vec<_> = plans.iter().map(|planned| merger_bytes(&planned.physical).unwrap()).collect();
    assert_eq!(set_aside, [array, array + 2 * table, 0]);
    let largest: Vec<_> = plans.iter().map(|planned| largest_payload(&planned.physical).unwrap()).collect();
    assert!(largest[0] >= array, "process 0 is sent a state of the array: {largest:?}");
    assert_eq!(largest[1..], [array.max(table), 0]);
}

/// Nothing that another process sends may make this one read beyond its lists.
#[test]
fn a_deal_that_does_not_fit_the_run_is_an_error() {
    let mut files = Files::default();
    measurements(&mut files);
    let plan = Plan::from_json(&document("parquet").to_string()).unwrap();
    let outline = || Outline::open(&plan, &[], &files).unwrap();
    let sound = outline().deal(&[2, 2]).unwrap();
    assert_eq!((sound.parts.len(), &sound.ranges[..]), (4, &[0..2, 2..4][..]));
    let refused = |change: &dyn Fn(&mut Deal), process: usize| {
        let mut deal = sound.clone();
        change(&mut deal);
        let error = outline().plan(&files, &deal, process, 2).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Internal, "{deal:?} for process {process}: {}", error.message);
    };
    // A gap, an end before the last part, a start after the first, a process without a range, and no range.
    let wrong = [(vec![0..2, 3..4], 0), (vec![0..2, 2..3], 0), (vec![1..4], 0), (vec![0..4], 1), (vec![], 0)];
    for (ranges, process) in wrong {
        refused(&|deal| deal.ranges = ranges.clone(), process);
    }
    refused(&|deal| deal.parts[0].item = 9, 0);
    refused(&|deal| deal.parts[0].count = 0, 0);
    refused(&|deal| deal.parts[0].first = u32::MAX, 0);
    assert_eq!(outline().plan(&files, &sound, 1, 2).unwrap().physical.splits.len(), 2);
}

/// On another machine a local path can hold another input. The blocks of a file are known from the deal, so there its
/// footer is compared.
#[test]
fn a_process_that_reads_another_input_refuses_the_deal() {
    let plan = Plan::from_json(&document("zarr").to_string()).unwrap();
    let with = |shape: [u64; 3]| {
        let mut files = Files::default();
        weather(&mut files, shape, 1);
        files
    };
    let deal = Outline::open(&plan, &[], &with([3, 4, 8])).unwrap().deal(&[2, 2]).unwrap();
    assert!(Outline::open_with(&plan, &[], &with([3, 4, 8]), &deal).is_ok());
    let error = Outline::open_with(&plan, &[], &with([3, 4, 9]), &deal).err().expect("another shape");
    assert_eq!(error.kind, ErrorKind::Data, "{error}");

    let plan = Plan::from_json(&document("parquet").to_string()).unwrap();
    let mut files = Files::default();
    measurements(&mut files);
    let deal = Outline::open(&plan, &[], &files).unwrap().deal(&[2, 2]).unwrap();
    let mut other = Files::default();
    measurements_in(&mut other, 30);
    let error = Outline::open_with(&plan, &[], &other, &deal).err().expect("other row groups");
    assert_eq!(error.kind, ErrorKind::Data, "{error}");
}

/// All need the first scene, which says what the images are like. Beside it, each reads the headers of what it has.
#[test]
fn a_process_opens_only_the_images_of_its_own_parts() {
    let mut files = Files::default();
    let constants = season(&(0..52).collect::<Vec<_>>(), &mut files);
    let (document, threads) = (document("season"), [1; 4]);
    let plan = Plan::from_json(&document.to_string()).unwrap();
    let opened = || -> BTreeSet<String> {
        let scene = |read: &ReadRange| read.object.split('/').nth(3).unwrap().to_string();
        files.reads.lock().unwrap().drain(..).map(|read| scene(&read)).collect()
    };
    let deal = {
        let mut outline = Outline::open(&plan, &constants, &files).unwrap();
        outline.deal(&threads).unwrap()
    };
    assert_eq!(opened(), BTreeSet::from(["0".to_string()]), "the run is divided before another image is opened");
    for (process, range) in deal.ranges.iter().enumerate() {
        let outline = Outline::open_with(&plan, &constants, &files, &deal).unwrap();
        outline.plan(&files, &deal, process, 1).unwrap();
        let own = deal.parts[range.start as usize..range.end as usize].iter().map(|part| part.item);
        let expected: BTreeSet<_> = own.chain([0]).map(|item| item.to_string()).collect();
        // A month has 13 scenes, and its parts stay together.
        assert!(expected.len() <= 14, "{expected:?} of 52 scenes");
        assert_eq!(opened(), expected, "process {process}");
    }
}

/// The images of one month, so that several processes have parts of each.
#[test]
fn the_first_process_with_a_part_of_an_image_owns_its_header() {
    let mut files = Files::default();
    let constants = season(&(0..13).collect::<Vec<_>>(), &mut files);
    let plan = Plan::from_json(&document("season").to_string()).unwrap();
    let mut outline = Outline::open(&plan, &constants, &files).unwrap();
    let deal = outline.deal(&[1; 4]).unwrap();
    files.reads.lock().unwrap().clear();
    let owners = outline.owners(&deal).unwrap();

    let has = |process: usize, item: u32| {
        let range = &deal.ranges[process];
        deal.parts[range.start as usize..range.end as usize].iter().any(|part| part.item == item)
    };
    let (mut opened, mut shared) = (BTreeSet::new(), 0);
    for process in 0..4 {
        let outline = Outline::open_with(&plan, &constants, &files, &deal).unwrap();
        assert_eq!(outline.owners(&deal).unwrap(), owners, "process {process}");
        outline.plan(&files, &deal, process, 1).unwrap();
        opened.extend(files.reads.lock().unwrap().drain(..).map(|read| read.object));
    }
    for object in &opened {
        let item = object.split('/').nth(3).unwrap().parse().unwrap();
        let first = (0..4).find(|&process| has(process, item));
        // The calling process has opened the first image to divide the run, and owns what is not named.
        assert_eq!(owners.get(object).copied(), if item == 0 { None } else { first }, "{object}");
        shared += usize::from((0..4).filter(|&process| has(process, item)).count() > 1);
    }
    assert!(shared > 0, "no image is divided");
    assert!(owners.keys().all(|object| opened.contains(object)));
}

/// A table without keys of the items is one group, which every process with a split has a part of.
#[test]
fn a_process_without_splits_takes_no_part() {
    let mut files = Files::default();
    measurements(&mut files);
    let plans_for = |dealt: &[Range<u64>]| {
        plans(&document("parquet"), &[], &files, &vec![2; dealt.len()], Some(&|_| dealt.to_vec())).1
    };
    let to_home = [[Route::Merger { process: 1, instance: 0 }]];
    for (process, (plan, splits)) in plans_for(&[0..0, 0..1, 1..4]).iter().zip([0, 1, 3]).enumerate() {
        let held = &plan.physical.outputs[0].held;
        assert_eq!(plan.physical.splits.len(), splits);
        if process == 0 {
            assert_eq!(routes(plan, 0), [[Route::Here]]);
            assert_eq!((held, plan.physical.state.len()), (&HeldBy::Scan { closes: vec![NEVER].into() }, 0));
        } else {
            assert_eq!(routes(plan, 0), to_home);
            assert_eq!(held, &HeldBy::Scan { closes: vec![splits as Rank].into() });
        }
        // Two processes have splits, and the first of them is the home.
        let parts: Vec<_> = share(plan).mergers.iter().map(|merger| merger.parts.to_vec()).collect();
        assert_eq!(parts, if process == 1 { vec![vec![2]] } else { vec![] });
    }
    // All splits in one process: nothing is merged, wherever that process is.
    for plan in plans_for(&[0..0, 0..4]) {
        assert_eq!(routes(&plan, 0), [[Route::Here]]);
        assert!(share(&plan).mergers.is_empty());
    }
}

/// The processes that have a part that adds to a group in one place, found by looking at every part.
fn contributors(deal: &Deal, output: &PhysicalOutput, block: Option<u32>, group: u32) -> Vec<u32> {
    let adds = |part: &Part| {
        let is_there = block.is_none_or(|block| (part.first..part.first + part.count).contains(&block));
        is_there && output.reduction.group_of_item[part.item as usize] == group
    };
    let mut found = vec![];
    for (process, range) in (0..).zip(&deal.ranges) {
        if deal.parts[range.start as usize..range.end as usize].iter().any(&adds) {
            found.push(process);
        }
    }
    found
}

/// Random seasons on up to four processes with random ranges, some of them empty. Every process plans its own part, with
/// its own number of threads, and what they arrive at is compared with a search through all parts.
/// The scenes come in any order, the window has up to 3 x 3 blocks, and the run has both outputs or one of them.
#[test]
fn every_process_finds_the_same_home_for_every_group() {
    let mut random = Random(11);
    for case in 0..40 {
        let mut files = Files::default();
        let scenes = 1 + random.below(12) as usize;
        let when: Vec<_> = (0..scenes).map(|_| random.below(40) as i64).collect();
        let mut constants = season(&when, &mut files);
        // At least 512 cells each way, so that the raster has a field.
        let [(row, height), (column, width)] = [0; 2].map(|_| (1024 * random.below(4), 512 + random.below(2560)));
        constants[1] = raster(height as usize, width as usize);
        let mut document = document("season");
        document["nodes"][0]["read_geotiff"]["window"] =
            json!({"row": row, "column": column, "height": height, "width": width});
        let outputs = document["outputs"].as_array_mut().unwrap();
        match random.below(4) {
            0 => outputs.truncate(1),
            1 => drop(outputs.remove(0)),
            2 => outputs.reverse(),
            _ => {}
        }

        let threads: Vec<_> = (0..1 + random.below(4)).map(|_| 1 + random.below(12) as usize).collect();
        let cuts: Vec<_> = threads[1..].iter().map(|_| random.below(1 << 20)).collect();
        let ranges = |parts: u64| {
            let mut ends: Vec<_> = cuts.iter().map(|cut| cut % (parts + 1)).chain([parts]).collect();
            ends.sort_unstable();
            let starts = std::iter::once(0).chain(ends.iter().copied());
            starts.zip(&ends).map(|(start, &end)| start..end).collect()
        };
        let (deal, plans) = plans(&document, &constants, &files, &threads, Some(&ranges));
        if threads.len() == 1 {
            // Nothing is merged, and the plan says nothing of others.
            assert!(plans[0].physical.share.is_none());
            continue;
        }
        for (process, planned) in plans.iter().enumerate() {
            assert_reads_its_parts(&deal, process, planned, &format!("case {case}"));
            // What the runtime asks of the state that its reader pays for.
            let ranks = planned.physical.splits.len() as Rank;
            let closes_in_time = |cost: &StateCost| cost.opens < cost.closes && cost.closes <= ranks;
            assert!(planned.physical.state.iter().all(closes_in_time), "case {case}, process {process}");
        }

        let mut merged = 0;
        for (number, output) in plans[0].physical.outputs.iter().enumerate() {
            let blocks: Vec<Option<u32>> = match &output.held {
                HeldBy::Scan { .. } => vec![None],
                HeldBy::Owners { closes } => (0..closes.len() as u32).map(Some).collect(),
            };
            for (place, &block) in blocks.iter().enumerate() {
                for group in 0..output.reduction.groups {
                    let who = contributors(&deal, output, block, group);
                    let home = who.get((group as usize + place) % who.len().max(1)).copied();
                    merged += usize::from(who.len() > 1);
                    for (process, planned) in plans.iter().enumerate() {
                        let at = format!("case {case}, output {number}, place {place}, group {group}: {process}");
                        let closes = match &planned.physical.outputs[number].held {
                            HeldBy::Scan { closes } => closes[group as usize],
                            HeldBy::Owners { closes } => closes[place][group as usize],
                        };
                        let has_splits = who.contains(&(process as u32));
                        assert_eq!(closes != NEVER, has_splits, "{at}");
                        let route = share(planned).routes[number][place][group as usize];
                        if who.len() < 2 || !has_splits {
                            assert_eq!(route, Route::Here, "{at}");
                            continue;
                        }
                        let Route::Merger { process: to, instance } = route else { panic!("{at}: not merged") };
                        assert_eq!(Some(to), home, "{at}");
                        let merger = &share(&plans[to as usize]).mergers[instance as usize];
                        let wanted = (number, block.map_or(Place::Whole, Place::Block), who.len() as u32);
                        assert_eq!((merger.output, merger.place, merger.parts[group as usize]), wanted, "{at}");
                    }
                }
            }
        }
        // No merger waits for a group that nobody sends it, and the mergers of a process are in the order of the
        // outputs and then of the places.
        assert_eq!(plans.iter().map(merged_here).sum::<usize>(), merged, "case {case}");
        for planned in &plans {
            let block = |place: Place| if let Place::Block(block) = place { block } else { 0 };
            let mergers = share(planned).mergers.iter();
            let order: Vec<_> = mergers.map(|merger| (merger.output, block(merger.place))).collect();
            assert!(order.windows(2).all(|pair| pair[0] < pair[1]), "case {case}: {order:?}");
        }
    }
}
