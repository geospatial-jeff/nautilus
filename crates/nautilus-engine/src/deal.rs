//! Divides a run among its processes.
//!
//! The calling process divides the run into parts before anybody has read more than the first headers, deals them
//! ([`deal`]), and sends all processes the same [`Deal`]. Each of them then opens the items of its own parts alone.
//! Where a group is merged and by which instance is not sent: every process works it out from the deal.
//!
//! What must hold for that: **[`Deal::share`] reads only the deal and the groups of the outputs.** Nothing that differs
//! between processes, such as their threads or the order in which each reads its own splits, may change a route or the
//! number of a merger. Two processes that disagree send the parts of one group to two places, and neither place ever
//! has them all.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray};
use arrow::datatypes::DataType;
use nautilus_core::physical::{
    HeldBy, KeyLayout, MergerSpec, PhysicalOutput, PhysicalPlan, Place, Route, Share, StreamOutput,
};
use nautilus_core::{BlockId, Error, Result, Split};
use nautilus_parquet::Summary;
use serde::{Deserialize, Serialize};

/// What the calling process has decided about a run and every other must know: it is sent to each.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Deal {
    /// The parts of the run, in the order in which they are dealt.
    pub parts: Vec<Part>,
    /// Per process the range of `parts` that it has.
    pub ranges: Vec<Range<u64>>,
    /// The borders of the blocks along each dimension, as the calling process found them.
    pub(crate) starts: Vec<Vec<u64>>,
    /// The groups of each output.
    pub(crate) groups: Vec<u32>,
    /// What the footers say, if the input is Parquet files.
    pub(crate) files: Option<Summary>,
}

/// Neighbouring blocks of one item, which one process reads and folds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Part {
    /// The number of the item.
    pub item: u32,
    /// The first of the blocks.
    pub first: BlockId,
    /// How many there are.
    pub count: u32,
    /// What it costs to read and to hold, by which the parts are dealt. An estimate in bytes.
    pub cost: u64,
}

impl Part {
    pub(crate) fn of(split: &Split) -> Part {
        let (first, count) = (split.blocks[0], split.blocks.len() as u32);
        Part { item: split.item, first, count, cost: split.cost() }
    }

    /// The same blocks as a split without reads.
    fn split(&self) -> Split {
        let blocks = (self.first..self.first + self.count).collect();
        Split { item: self.item, blocks, reads: vec![], decoded_bytes: self.cost }
    }
}

impl Deal {
    /// The parts of a process as splits without reads.
    pub(crate) fn of_process(&self, process: usize) -> Vec<Split> {
        let range = &self.ranges[process];
        self.parts[range.start as usize..range.end as usize].iter().map(Part::split).collect()
    }

    /// An error of kind `Internal` unless the ranges divide the parts and every part has blocks of the source.
    pub(crate) fn check(&self, process: usize, items: usize, blocks: u32) -> Result<()> {
        let ranges = &self.ranges;
        let divides = ranges.first().is_some_and(|first| first.start == 0)
            && ranges.iter().all(|range| range.start <= range.end)
            && ranges.windows(2).all(|pair| pair[0].end == pair[1].start)
            && ranges.last().is_some_and(|last| last.end == self.parts.len() as u64);
        let exists = |part: &Part| {
            let end = part.first.checked_add(part.count);
            (part.item as usize) < items && part.count > 0 && end.is_some_and(|end| end <= blocks)
        };
        if divides && process < ranges.len() && self.parts.iter().all(exists) {
            return Ok(());
        }
        let parts = self.parts.len();
        Err(Error::internal(format!("process {process} with the ranges {ranges:?} of {parts} parts")))
    }

    /// Which part of the run process `process` has, for a run on several. The rules:
    ///
    /// - A group in one place of an output is *contributed to* by every process whose range has a part of the group
    ///   that adds to the place: any part of the group if the scan holds the state, a part with the block if owners
    ///   do.
    /// - With one contributor the group is finished there ([`Route::Here`]). With several, one of them is its home:
    ///   the contributor at index `(group + place index) % contributors`, counted in rising order of the processes, so
    ///   that the homes spread over them. Every contributor has the route to the home's merger.
    /// - A process has one merger per output and place with a group whose home it is, in the order of the outputs and
    ///   then of the places.
    pub(crate) fn share(&self, outputs: &[PhysicalOutput], blocks: u32, process: usize) -> Share {
        let parts: Vec<_> = self.parts.iter().map(Part::split).collect();
        let (routes, mergers) = homes(outputs, &parts, blocks, &self.ranges, process);
        Share { process, processes: self.ranges.len(), routes, mergers }
    }

    /// Worker processes (excluding process 0 and `process` itself) that exchange merger states with `process` in
    /// this run. Symmetric and deterministic across every process so each worker connects only to peers it exchanges
    /// data with.
    pub(crate) fn peer_neighbors(&self, outputs: &[PhysicalOutput], blocks: u32, process: usize) -> Vec<usize> {
        let parts: Vec<_> = self.parts.iter().map(Part::split).collect();
        let me = process as u32;
        let mut peers = std::collections::BTreeSet::new();
        for output in outputs {
            let places = match output.held {
                HeldBy::Scan { .. } => 1,
                HeldBy::Owners { .. } => blocks as usize,
                HeldBy::Stream(_) => continue,
            };
            for ((place, group), processes) in contributors(output, &parts, &self.ranges, places) {
                let home = processes[(group + place) % processes.len()];
                if home == me {
                    for &p in &processes {
                        if p != me && p != 0 {
                            peers.insert(p as usize);
                        }
                    }
                } else if processes.contains(&me) && home != 0 {
                    peers.insert(home as usize);
                }
            }
        }
        peers.into_iter().collect()
    }
}

/// Deals splits, in their order, to processes with these weights, which are their threads. Every process gets a range
/// of them, in the order of the weights, and together the ranges cover all. What the splits of a range cost
/// ([`Split::cost`]) is in proportion to its weight as nearly as the ends of the splits allow, so a range may be empty.
pub fn deal(splits: &[Split], weights: &[usize]) -> Vec<Range<u64>> {
    // What the splits below each rank cost together. A split that costs nothing counts as one byte, so that splits
    // without reads are dealt by their number.
    let mut below = vec![0u128];
    for split in splits {
        below.push(below[below.len() - 1] + u128::from(split.cost().max(1)));
    }
    let (all, weight) = (below[splits.len()], weights.iter().map(|&weight| weight as u128).sum::<u128>());
    let mut ranges = Vec::with_capacity(weights.len());
    let (mut start, mut before) = (0, 0);
    for (process, &own) in weights.iter().enumerate() {
        before += own as u128;
        // Where the range would end if a split could be cut, times `weight` so that nothing is rounded.
        let exact = all * before;
        let gap = |rank: usize| (below[rank] * weight).abs_diff(exact);
        let above = below.partition_point(|&cost| cost * weight < exact);
        let nearest = if gap(above.saturating_sub(1)) <= gap(above) { above.saturating_sub(1) } else { above };
        // The last range ends with the splits also if all weights are 0.
        let end = if process + 1 == weights.len() { splits.len() } else { nearest };
        ranges.push(start as u64..end as u64);
        start = end;
    }
    ranges
}

/// For a place and a group that no process has a split of.
const NOBODY: u32 = u32::MAX;

/// What [`Share::routes`] holds.
type Routes = Vec<Vec<Arc<[Route]>>>;

/// The routes of process `me` and its mergers, as [`Share`] has them. `splits` are the parts of the whole run.
fn homes(
    outputs: &[PhysicalOutput],
    splits: &[Split],
    blocks: u32,
    deal: &[Range<u64>],
    me: usize,
) -> (Routes, Vec<MergerSpec>) {
    let me = me as u32;
    // How many mergers each process has so far. The routes of this process name the mergers of the others by their
    // numbers, so they are counted for all.
    let mut mergers_of = vec![0u32; deal.len()];
    let (mut routes, mut mergers) = (vec![], vec![]);
    for (number, output) in outputs.iter().enumerate() {
        let groups = output.reduction.groups as usize;
        let places = match output.held {
            HeldBy::Scan { .. } => 1,
            HeldBy::Owners { .. } => blocks as usize,
            HeldBy::Stream(_) => {
                routes.push(vec![]);
                continue;
            }
        };
        // Nearly every place has no group that is merged, and all of those share one list.
        let here: Arc<[Route]> = vec![Route::Here; groups].into();
        let mut of_output = vec![here; places];
        let several: Vec<_> = contributors(output, splits, deal, places).into_iter().collect();
        for of_place in several.chunk_by(|(one, _), (two, _)| one.0 == two.0) {
            let place = of_place[0].0.0;
            // The merger that each process has for this place, if it is the home of a group here.
            let mut instances = BTreeMap::new();
            let (mut of_groups, mut parts) = (vec![Route::Here; groups], vec![0; groups]);
            for ((_, group), processes) in of_place {
                let home = processes[(group + place) % processes.len()];
                let instance = *instances.entry(home).or_insert_with(|| {
                    mergers_of[home as usize] += 1;
                    mergers_of[home as usize] - 1
                });
                if processes.contains(&me) {
                    of_groups[*group] = Route::Merger { process: home, instance };
                }
                if home == me {
                    parts[*group] = processes.len() as u32;
                }
            }
            of_output[place] = of_groups.into();
            if instances.contains_key(&me) {
                let place = match output.held {
                    HeldBy::Scan { .. } => Place::Whole,
                    HeldBy::Owners { .. } => Place::Block(place as u32),
                    HeldBy::Stream(_) => continue,
                };
                mergers.push(MergerSpec { output: number, place, parts: parts.into() });
            }
        }
        routes.push(of_output);
    }
    (routes, mergers)
}

/// The processes that have splits of a group in one place of an output, in rising order, for every place and group
/// that more than one process has. The key is the index of the place, then the group.
fn contributors(
    output: &PhysicalOutput,
    splits: &[Split],
    deal: &[Range<u64>],
    places: usize,
) -> BTreeMap<(usize, usize), Vec<u32>> {
    let spec = &output.reduction;
    let groups = spec.groups as usize;
    // The first process of every place and group. For most of them it stays the only one, and they need no list.
    let mut first = vec![NOBODY; places * groups];
    let mut several: BTreeMap<_, Vec<u32>> = BTreeMap::new();
    for (process, range) in (0u32..).zip(deal) {
        for split in &splits[range.start as usize..range.end as usize] {
            let group = spec.group_of_item[split.item as usize] as usize;
            let mut add = |place: usize| {
                let first = &mut first[place * groups + group];
                if *first == NOBODY {
                    *first = process;
                } else if *first != process {
                    let processes = several.entry((place, group)).or_insert_with(|| vec![*first]);
                    // A range is one piece of the order, so a process that is in the list is its last entry.
                    if processes.last() != Some(&process) {
                        processes.push(process);
                    }
                }
            };
            match output.held {
                HeldBy::Scan { .. } => add(0),
                HeldBy::Owners { .. } => split.blocks.iter().for_each(|&block| add(block as usize)),
                HeldBy::Stream(_) => {}
            }
        }
    }
    several
}

/// The bytes that the mergers of this process hold at most: one state for every group whose home it is, in every
/// place. 0 for a run on one process.
///
/// Nobody pays for them group by group as the reader does for the state of its own splits, because when a part
/// arrives is for other processes to decide. So they are set aside as a whole before the first read.
pub fn merger_bytes(plan: &PhysicalPlan) -> Result<u64> {
    let Some(share) = &plan.share else { return Ok(0) };
    let mut bytes = 0u64;
    for merger in &share.mergers {
        let groups = merger.parts.iter().filter(|parts| **parts > 0).count() as u64;
        let each = nautilus_reduce::state_bytes(&plan.outputs[merger.output].reduction, merger.place)?;
        bytes = bytes.saturating_add(groups.saturating_mul(each));
    }
    Ok(bytes)
}

/// The most bytes of one payload that another process can send this one: the state of a group that a merger here is
/// the home of, and in process 0 also a finished part of any output. 0 for a run on one process.
///
/// It counts cells and not the frame around them, which is small beside the room that a process keeps in any case.
pub fn largest_payload(plan: &PhysicalPlan) -> Result<u64> {
    let Some(share) = &plan.share else { return Ok(0) };
    let mut largest = 0;
    for merger in &share.mergers {
        // More than the state itself for a block, which never hurts: it also counts what `finish` makes of it.
        largest = largest.max(nautilus_reduce::state_bytes(&plan.outputs[merger.output].reduction, merger.place)?);
    }
    if share.process == 0 {
        largest = plan.outputs.iter().map(part_bytes).fold(largest, u64::max);
    }
    Ok(largest)
}

/// The most bytes of a finished part of an output, in the form in which a process without the sink sends it.
fn part_bytes(output: &PhysicalOutput) -> u64 {
    if let HeldBy::Stream(stream) = &output.held {
        return match stream {
            StreamOutput::Block { types, .. } => (types.len() as u64).saturating_mul(output.sink.encoder_bytes()),
            StreamOutput::Table { schema, .. } => {
                let row_bytes: u64 =
                    schema.fields().iter().map(|f| f.data_type().primitive_width().unwrap_or(16) as u64 + 1).sum();
                65_536u64.saturating_mul(row_bytes)
            }
        };
    }
    let spec = &output.reduction;
    if spec.table_schema().is_none() {
        // One object per aggregate, and an encoder compresses each into the buffer that it keeps.
        return (spec.aggregates.len() as u64).saturating_mul(output.sink.encoder_bytes());
    }
    if spec.keys.iter().any(|(_, key)| matches!(key, KeyLayout::Hash(_))) || spec.keys.len() > 1 {
        return 1 << 20;
    }
    // A table goes as it is: at most a row for each value of the key that varies within a split.
    let rows: u64 =
        spec.keys.iter().map(|(_, key)| key.group_count().unwrap_or(1) as u64).fold(1u64, u64::saturating_mul);
    let keys = spec.keys.iter().map(|(_, key)| match key {
        KeyLayout::Axis { values, .. } => widest(values),
        KeyLayout::Raster(labels) => widest(&labels.values),
        KeyLayout::Range { value_type, .. } => value_type.size() as u64 + 1,
        KeyLayout::Cell { .. } | KeyLayout::Hash(_) => 0,
    });
    let of_group = spec.group_keys.iter().map(|(_, values)| widest(values));
    let aggregates = spec.aggregates.iter().map(|aggregate| aggregate.result.size() as u64 + 1);
    rows.saturating_mul(of_group.chain(keys).chain(aggregates).fold(0u64, u64::saturating_add))
}

/// The most bytes that one value of a key takes in a column of a table, the entry of its mask included.
fn widest(values: &ArrayRef) -> u64 {
    let longest = |lengths: &mut dyn Iterator<Item = usize>| lengths.max().unwrap_or(0);
    let length = |text: Option<&str>| text.map_or(0, str::len);
    let bytes = match values.data_type() {
        DataType::Boolean => 1,
        // The text and its offset.
        DataType::Utf8 => 4 + longest(&mut values.as_string::<i32>().iter().map(length)),
        DataType::LargeUtf8 => 8 + longest(&mut values.as_string::<i64>().iter().map(length)),
        // No value of a type that has no width of its own takes more than all of them together.
        other => other.primitive_width().unwrap_or_else(|| values.get_array_memory_size()),
    };
    bytes as u64 + 1
}
