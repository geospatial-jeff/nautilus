//! The order of the splits, and what follows from it: when each group closes and how much state is open at once.
//!
//! The order decides how much memory a run needs. State is open from the first split of a group to its last, so an
//! order that brings the splits of a group together keeps little open. [`arrange`] tries the orders that can help and
//! compares what they need, instead of guessing from the shape of the plan.
//!
//! In a run on several processes only the calling process chooses. The others are told its [`Leader`] and order with
//! it ([`sort`]), and all of them must end with the same order, because each takes its splits by their ranks. So the
//! keys that `sort` orders by must stay unique per split, and must be made of nothing but the splits and the plan.

use std::collections::HashMap;
use std::ops::Range;

use arrow::array::{Array, ArrayRef, AsArray, UInt32Array};
use arrow::compute::{SortColumn, cast, lexsort_to_indices, take};
use arrow::datatypes::DataType;
use nautilus_core::physical::{HeldBy, KeyLayout, NEVER, PhysicalOutput, StateCost};
use nautilus_core::{BlockGrid, Rank, Result, Split};
use nautilus_store::JOIN_GAP;

/// The most that one split may cost when it is joined from several. A split is read and paid for as a whole, so larger
/// ones would leave threads without work at a small limit. At 64 MiB a request already takes far longer than the wait
/// for its first byte. The largest split of the season costs 50 MB.
const JOINED_BYTES: u64 = 64 << 20;

/// The distinct rows of some keys.
pub struct Groups {
    /// The number of each row's group, or [`KeyLayout::MISSING`] if one of its keys is missing.
    pub of_row: Vec<u32>,
    /// The keys with one value per group.
    pub keys: Vec<(String, ArrayRef)>,
    /// Number of groups.
    pub count: u32,
}

impl Groups {
    /// The same groups, numbered in rising order of their keys, of which the first counts most. The number is a
    /// group's place in the array that is written, and that must not depend on the order in which the items are listed.
    pub fn rising(self) -> Result<Groups> {
        if self.keys.is_empty() {
            return Ok(self);
        }
        let columns: Vec<_> =
            self.keys.iter().map(|(_, values)| SortColumn { values: values.clone(), options: None }).collect();
        let order = lexsort_to_indices(&columns, None)?;
        let mut number = vec![0; order.len()];
        order.values().iter().zip(0..).for_each(|(&before, now)| number[before as usize] = now);
        let renumber = |group: &u32| if *group == KeyLayout::MISSING { *group } else { number[*group as usize] };
        let of_row = self.of_row.iter().map(renumber).collect();
        let keys = self.keys.iter().map(|(name, values)| Ok((name.clone(), take(values, &order, None)?)));
        Ok(Groups { of_row, keys: keys.collect::<Result<_>>()?, count: self.count })
    }
}

/// Numbers the distinct rows of `keys`, which have `rows` values each, in the order in which they first appear.
pub fn groups(keys: &[(String, ArrayRef)], rows: usize) -> Result<Groups> {
    let text = keys.iter().map(|(_, values)| Ok(cast(values, &DataType::Utf8)?)).collect::<Result<Vec<_>>>()?;
    let text: Vec<_> = text.iter().map(|values| values.as_string::<i32>()).collect();
    let (mut numbers, mut firsts, mut of_row) = (HashMap::new(), vec![], vec![]);
    for row in 0..rows {
        if text.iter().any(|values| values.is_null(row)) {
            of_row.push(KeyLayout::MISSING);
            continue;
        }
        let key: Vec<&str> = text.iter().map(|values| values.value(row)).collect();
        of_row.push(*numbers.entry(key).or_insert_with(|| {
            firsts.push(row as u32);
            firsts.len() as u32 - 1
        }));
    }
    let count = firsts.len() as u32;
    let firsts = UInt32Array::from(firsts);
    let keys = keys.iter().map(|(name, values)| Ok((name.clone(), take(values, &firsts, None)?)));
    Ok(Groups { of_row, keys: keys.collect::<Result<_>>()?, count })
}

/// Joins the splits of blocks that follow each other in a row of blocks, if their bytes do so in every object. Such
/// blocks are then one request per object in place of one each. `splits` must be in the order of items and blocks.
pub fn join(splits: Vec<Split>, grid: &BlockGrid) -> Vec<Split> {
    let mut joined: Vec<Split> = vec![];
    for split in splits {
        match joined.last_mut() {
            Some(last) if follows(last, &split, grid) && last.cost() + split.cost() <= JOINED_BYTES => {
                last.blocks.extend(split.blocks);
                last.reads.extend(split.reads);
                last.decoded_bytes += split.decoded_bytes;
            }
            _ => joined.push(split),
        }
    }
    joined
}

fn follows(last: &Split, next: &Split, grid: &BlockGrid) -> bool {
    let (Some(&from), Some(&to)) = (last.blocks.last(), next.blocks.first()) else { return false };
    let row = |block| {
        let place = grid.place(last.item, block);
        place[..place.len() - 1].to_vec()
    };
    let touch = |at: usize| {
        let (one, two) = (&last.reads[last.reads_of(last.blocks.len() - 1).start + at], &next.reads[at]);
        // The bytes of a tile that was never written are none, and lie nowhere.
        let near = |a: &Range<u64>, b: &Range<u64>| {
            a.is_empty() || b.is_empty() || (a.end..=a.end + JOIN_GAP).contains(&b.start)
        };
        one.object == two.object && one.range.as_ref().zip(two.range.as_ref()).is_some_and(|(a, b)| near(a, b))
    };
    last.item == next.item && to == from + 1 && row(from) == row(to) && next.reads_of(0).all(touch)
}

/// Whose groups the order of the splits brings together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Leader {
    /// Nobody's: the order is that of the source, item after item.
    Source,
    /// Those of this output.
    Output(usize),
}

impl Leader {
    /// The leader as it is sent to another process: the number of the output, or `None` for the source.
    pub fn number(self) -> Option<usize> {
        match self {
            Leader::Source => None,
            Leader::Output(at) => Some(at),
        }
    }

    /// The leader that [`Leader::number`] has turned into a number.
    pub fn from_number(number: Option<usize>) -> Leader {
        number.map_or(Leader::Source, Leader::Output)
    }
}

/// Orders the splits, and sets the closing ranks of all outputs to match.
///
/// The orders tried are that of the source, item after item, and for each output the one that brings each of its
/// groups together and, within a group, each row of blocks. The one that needs the fewest bytes at once wins; among
/// equals the first, because the source's order reads every file from front to back.
pub fn arrange(splits: &mut [Split], outputs: &mut [PhysicalOutput], blocks: u32, instances: usize) -> Result<Leader> {
    let mut best = (Leader::Source, u64::MAX);
    for leader in std::iter::once(Leader::Source).chain((0..outputs.len()).map(Leader::Output)) {
        sort(splits, outputs, leader);
        close(splits, outputs, blocks);
        let needed = largest(splits, &nautilus_operators::state_costs(outputs, splits, instances)?).needed();
        if needed < best.1 {
            best = (leader, needed);
        }
    }
    sort(splits, outputs, best.0);
    close(splits, outputs, blocks);
    Ok(best.0)
}

/// Puts the splits into the order of a leader, which must be the source or one of `outputs`. The same splits and
/// the same leader give the same order in every process.
pub fn sort(splits: &mut [Split], outputs: &[PhysicalOutput], leader: Leader) {
    let Leader::Output(at) = leader else {
        return splits.sort_unstable_by_key(|split| (split.item, split.blocks[0]));
    };
    let group = &outputs[at].reduction.group_of_item;
    splits.sort_unstable_by_key(|split| (group[split.item as usize], split.blocks[0], split.item));
}

/// Sets when each group closes, given the splits in rank order: with the last split that can add to it. `blocks` is
/// the number of blocks of the source's grid.
///
/// Ranks are counted from the first of `splits`, so a process that has a range of a run's splits gets the closing
/// ranks of its own part.
pub fn close(splits: &[Split], outputs: &mut [PhysicalOutput], blocks: u32) {
    for output in outputs {
        let spec = &output.reduction;
        let never = vec![NEVER; spec.groups as usize];
        let last = splits.iter().zip(1..).map(|(split, rank)| (split, spec.group_of_item[split.item as usize], rank));
        match &mut output.held {
            HeldBy::Scan { closes } => {
                let mut found = never;
                last.for_each(|(_, group, rank)| found[group as usize] = rank);
                *closes = found.into();
            }
            HeldBy::Owners { closes } => {
                let mut found = vec![never; blocks as usize];
                for (split, group, rank) in last {
                    split.blocks.iter().for_each(|&block| found[block as usize][group as usize] = rank);
                }
                *closes = found.into_iter().map(Into::into).collect();
            }
        }
    }
}

/// What must be in memory at the worst moment of a run, beside the fixed bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Largest {
    /// The split that is admitted at that moment.
    pub rank: Rank,
    /// The state that is open then, that which this split opens included.
    pub state: u64,
    /// What the split itself costs.
    pub split: u64,
}

impl Largest {
    /// Both together.
    pub fn needed(&self) -> u64 {
        self.state + self.split
    }
}

/// The state that is open when each split is admitted, if everything before it is finished. That is the least there
/// can be then, and what the reader has to wait for.
pub fn open_state(ranks: usize, state: &[StateCost]) -> Vec<u64> {
    let mut change = vec![0i64; ranks + 1];
    for cost in state {
        change[cost.opens as usize] += cost.bytes as i64;
        change[cost.closes as usize] -= cost.bytes as i64;
    }
    let mut open = 0;
    let after = |change| {
        open += change;
        open as u64
    };
    change.into_iter().take(ranks).map(after).collect()
}

/// The worst moment of a run: the first at which the open state and the split at hand need the most.
pub fn largest(splits: &[Split], state: &[StateCost]) -> Largest {
    let mut worst = Largest::default();
    for ((rank, split), state) in (0..).zip(splits).zip(open_state(splits.len(), state)) {
        let now = Largest { rank, state, split: split.cost() };
        if now.needed() > worst.needed() {
            worst = now;
        }
    }
    worst
}
