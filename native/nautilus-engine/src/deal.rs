//! Divides a run among its processes.
//!
//! The calling process deals the ordered splits ([`deal`]) and tells every other process the ranges. Each process
//! plans the whole run by itself and then cuts its plan down to its own range ([`cut`]). Where a group is merged, and
//! by which instance, is never sent: every process works it out from the same splits and the same ranges.
//!
//! What must hold for that:
//!
//! - **[`cut`] reads only the ordered splits, the groups of the outputs and the ranges.** Nothing that differs
//!   between processes, such as their threads, may change a route or the number of a merger. Two processes that
//!   disagree send the parts of one group to two places, and neither place ever has them all.
//! - **[`digest`] covers what `cut` and the reductions read.** It is how a process whose inputs differ from the
//!   caller's is refused before the first read, so what it leaves out can differ unnoticed.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray};
use arrow::datatypes::DataType;
use arrow::util::display::{ArrayFormatter, FormatOptions};
use nautilus_core::physical::{HeldBy, KeyLayout, MergerSpec, PhysicalOutput, PhysicalPlan, Place, Route, Share};
use nautilus_core::{Error, Result, Split};

use crate::order;
use crate::planner::Planned;

/// A digest of the ordered splits and of what the reductions make of them: the groups, the keys with their values,
/// the expressions and the aggregates. Two processes with equal digests fold into states that mean the same, and
/// [`cut`] gives them routes that agree.
///
/// It is taken of the plan of the whole run, before `cut`. Nothing that a process decides for itself is in it: not
/// the instances, the sizes that follow from them, or the sinks. Nor are the cells, or what a source knows of its
/// files beside the splits, such as a fill value: two processes that read different files of one layout are not
/// told apart.
pub fn digest(plan: &PhysicalPlan) -> [u8; 32] {
    let mut digest = Digest::new();
    digest.length(plan.wanted.columns.len());
    plan.wanted.columns.iter().for_each(|name| digest.text(name));
    let grid = plan.source.grid();
    digest.length(grid.axes.len());
    for axis in &grid.axes {
        digest.length(axis.starts.len());
        axis.starts.iter().for_each(|&start| digest.number(start));
    }
    digest.place(grid.item_axis);

    digest.length(plan.splits.len());
    for split in &plan.splits {
        digest.number(u64::from(split.item));
        digest.numbers(&split.blocks);
        digest.length(split.reads.len());
        for read in &split.reads {
            digest.text(&read.object);
            match &read.range {
                Some(range) => [1, range.start, range.end].into_iter().for_each(|number| digest.number(number)),
                None => digest.number(0),
            }
            digest.number(read.size);
        }
        digest.number(split.decoded_bytes);
    }

    digest.length(plan.outputs.len());
    for output in &plan.outputs {
        let spec = &output.reduction;
        digest.text(&output.name);
        // As text, because an expression has no other form that is the same in every process.
        digest.text(&format!("{:?}", output.columns));
        digest.number(u64::from(spec.groups));
        digest.numbers(&spec.group_of_item);
        digest.length(spec.group_keys.len());
        for (name, values) in &spec.group_keys {
            digest.text(name);
            digest.values(values);
        }
        digest.length(spec.columns.len());
        spec.columns.iter().for_each(|column| digest.text(column.name()));
        digest.length(spec.keys.len());
        for (name, layout) in &spec.keys {
            digest.text(name);
            digest.layout(layout);
        }
        digest.length(spec.aggregates.len());
        for aggregate in &spec.aggregates {
            digest.text(&aggregate.name);
            digest.number(aggregate.function as u64);
            digest.place(aggregate.column);
            digest.text(aggregate.result.name());
        }
    }
    digest.finish()
}

/// A hash of 256 bits that is the same in every process and on every machine, which the hashers of `std` do not
/// promise. It is four hashes of 64 bits over the same numbers, each with constants of its own.
///
/// It tells apart plans that differ by accident. It is no defence against somebody who looks for two plans with one
/// digest: whoever can send a job has the cluster secret, and needs no such plan.
struct Digest {
    hashes: [u64; 4],
    /// How many numbers were taken in.
    taken: u64,
}

/// Where each of the four hashes starts, what it is multiplied by, and how far it is rotated after each number.
/// The factors are odd, so that no step loses a bit.
const SEEDS: [u64; 4] = [0xCBF2_9CE4_8422_2325, 0x6C62_272E_07BB_0142, 0x27D4_EB2F_1656_67C5, 0x1656_67B1_9E37_79F9];
const FACTORS: [u64; 4] = [0x9E37_79B9_7F4A_7C15, 0xC2B2_AE3D_27D4_EB4F, 0xFF51_AFD7_ED55_8CCD, 0xC4CE_B9FE_1A85_EC53];
const ROTATIONS: [u32; 4] = [31, 27, 33, 29];

impl Digest {
    fn new() -> Digest {
        Digest { hashes: SEEDS, taken: 0 }
    }

    fn number(&mut self, number: u64) {
        self.taken += 1;
        for ((hash, factor), rotation) in self.hashes.iter_mut().zip(FACTORS).zip(ROTATIONS) {
            *hash = (*hash ^ number).wrapping_mul(factor).rotate_left(rotation);
        }
    }

    /// A length, which goes before everything that has one, so that two lists never run into each other.
    fn length(&mut self, length: usize) {
        self.number(length as u64);
    }

    /// A place among others, or none.
    fn place(&mut self, place: Option<usize>) {
        self.number(place.map_or(u64::MAX, |place| place as u64));
    }

    fn numbers(&mut self, numbers: &[u32]) {
        self.length(numbers.len());
        numbers.iter().for_each(|&number| self.number(u64::from(number)));
    }

    fn text(&mut self, text: &str) {
        self.length(text.len());
        for bytes in text.as_bytes().chunks(8) {
            let mut word = [0; 8];
            word[..bytes.len()].copy_from_slice(bytes);
            self.number(u64::from_le_bytes(word));
        }
    }

    /// The values of a key, as the text that Arrow prints for each: equal values can lie in memory in more than one
    /// way, with an offset or with spare bytes, and their text is the same.
    fn values(&mut self, values: &ArrayRef) {
        self.text(&values.data_type().to_string());
        self.length(values.len());
        let options = FormatOptions::default();
        let formatter = ArrayFormatter::try_new(&**values, &options).ok();
        for row in 0..values.len() {
            let text = formatter.as_ref().and_then(|formatter| formatter.value(row).try_to_string().ok());
            match text {
                _ if values.is_null(row) => self.number(0),
                Some(text) => {
                    self.number(1);
                    self.text(&text);
                }
                // A type or a value that Arrow cannot print: such keys are told apart by their type and number only.
                None => self.number(2),
            }
        }
    }

    fn layout(&mut self, layout: &KeyLayout) {
        match layout {
            KeyLayout::Cell { dimension } => {
                self.number(0);
                self.length(*dimension);
            }
            KeyLayout::Axis { dimension, group, values } => {
                self.number(1);
                self.length(*dimension);
                self.numbers(group);
                self.values(values);
            }
            KeyLayout::Raster(labels) => {
                self.number(2);
                labels.shape.iter().for_each(|&cells| self.length(cells));
                self.numbers(&labels.rows);
                self.numbers(&labels.ends);
                self.numbers(&labels.groups);
                self.values(&labels.values);
            }
            KeyLayout::Range { column, low, len, value_type } => {
                self.number(3);
                self.length(*column);
                self.number(*low as u64);
                self.number(u64::from(*len));
                self.text(value_type.name());
            }
        }
    }

    fn finish(self) -> [u8; 32] {
        let mut digest = [0; 32];
        for (hash, bytes) in self.hashes.into_iter().zip(digest.chunks_mut(8)) {
            // A step changes the bits above the one that differs far more than those below it. Mixed once more,
            // every bit of a hash depends on the numbers that came last as it does on the first.
            let mut mixed = hash ^ self.taken;
            mixed = (mixed ^ (mixed >> 33)).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
            mixed = (mixed ^ (mixed >> 33)).wrapping_mul(0xC4CE_B9FE_1A85_EC53);
            bytes.copy_from_slice(&(mixed ^ (mixed >> 33)).to_le_bytes());
        }
        digest
    }
}

/// Deals the splits, given in rank order, to processes with these weights, which are their threads. Every process
/// gets a range of ranks, in the order of the weights, and together the ranges cover all splits. What the splits of
/// a range cost ([`Split::cost`]) is in proportion to its weight as nearly as the ends of the splits allow, so a range
/// may be empty.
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

/// Makes a plan of the whole run into the plan of process `process`, whose range of the splits is `deal[process]`:
/// it keeps the splits of that range, sets the closing ranks and the state that the reader pays for by them alone,
/// and sets `share`. The buffers stay as planned, because they do not depend on the splits.
///
/// The rules of the share:
///
/// - A group in one place of an output is *contributed to* by every process whose range has a split of the group
///   that adds to the place: any split of the group if the scan holds the state, a split with the block if owners
///   do.
/// - With one contributor the group is finished there ([`Route::Here`]). With several, one of them is its home: the
///   contributor at index `(group + place index) % contributors`, counted in rising order of the processes, so that
///   the homes spread over them. Every contributor has the route to the home's merger.
/// - A process has one merger per output and place with a group whose home it is, in the order of the outputs and
///   then of the places.
///
/// An error of kind `Internal` if the ranges do not divide the splits or the plan is cut already.
pub fn cut(planned: &mut Planned, deal: &[Range<u64>], process: usize) -> Result<()> {
    let plan = &mut planned.physical;
    let splits = plan.splits.len() as u64;
    let divides = deal.first().is_some_and(|first| first.start == 0)
        && deal.iter().all(|range| range.start <= range.end)
        && deal.windows(2).all(|pair| pair[0].end == pair[1].start)
        && deal.last().is_some_and(|last| last.end == splits);
    if !divides || process >= deal.len() {
        return Err(Error::internal(format!("process {process} with the ranges {deal:?} of {splits} splits")));
    }
    if plan.share.is_some() {
        return Err(Error::internal("a plan that is one process's part of a run is cut again"));
    }
    let (routes, mergers) = homes(&plan.outputs, &plan.splits, planned.blocks, deal, process);
    let own = deal[process].start as usize..deal[process].end as usize;
    plan.splits.truncate(own.end);
    drop(plan.splits.drain(..own.start));
    order::close(&plan.splits, &mut plan.outputs, planned.blocks);
    plan.state = nautilus_operators::state_costs(&plan.outputs, &plan.splits, plan.instances)?;
    plan.share = Some(Share { process, processes: deal.len(), routes, mergers });
    Ok(())
}

/// For a place and a group that no process has a split of.
const NOBODY: u32 = u32::MAX;

/// What [`Share::routes`] holds.
type Routes = Vec<Vec<Arc<[Route]>>>;

/// The routes of process `me` and its mergers, as [`Share`] has them. `splits` are those of the whole run.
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
    let mut bytes = 0;
    for merger in &share.mergers {
        let groups = merger.parts.iter().filter(|parts| **parts > 0).count() as u64;
        bytes += groups * nautilus_reduce::state_bytes(&plan.outputs[merger.output].reduction, merger.place)?;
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
    let spec = &output.reduction;
    if spec.table_schema().is_none() {
        // One object per aggregate, and an encoder compresses each into the buffer that it keeps.
        return spec.aggregates.len() as u64 * output.sink.encoder_bytes();
    }
    // A table goes as it is: at most a row for each value of the key that varies within a split.
    let rows: usize = spec.keys.iter().map(|(_, key)| key.group_count().unwrap_or(1)).product();
    let keys = spec.keys.iter().map(|(_, key)| match key {
        KeyLayout::Axis { values, .. } => widest(values),
        KeyLayout::Raster(labels) => widest(&labels.values),
        KeyLayout::Range { value_type, .. } => value_type.size() as u64 + 1,
        KeyLayout::Cell { .. } => 0,
    });
    let of_group = spec.group_keys.iter().map(|(_, values)| widest(values));
    let aggregates = spec.aggregates.iter().map(|aggregate| aggregate.result.size() as u64 + 1);
    rows as u64 * (of_group.chain(keys).chain(aggregates).sum::<u64>())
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
