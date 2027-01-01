//! The plan that runs: what the planner has decided, in the terms of the stages.

use std::sync::Arc;

use arrow::array::ArrayRef;
use arrow::datatypes::{Field, Schema, SchemaRef};

use crate::plan::Expr;
use crate::{BlockId, Error, Native, Rank, Result, Sink, Source, Split, ValueType, Wanted};

/// The closing rank of a group that no split belongs to. It never closes and nothing was paid for it.
pub const NEVER: Rank = Rank::MAX;

/// Everything a run needs to know. The planner has checked it: names and types fit, and every size is known.
#[derive(Debug)]
pub struct PhysicalPlan {
    /// The one dataset that is read. All outputs share its scan.
    pub source: Arc<dyn Source>,
    /// The columns that the programs read. [`Expr::Column`] in an output's program names one of them.
    pub wanted: Wanted,
    /// In rank order: the split at index `r` has rank `r`.
    pub splits: Vec<Split>,
    /// The outputs, in the order in which the user gave them.
    pub outputs: Vec<PhysicalOutput>,
    /// Instances of the scan and of the encode stage, which is the number of threads.
    pub instances: usize,
    /// Bytes to take from the limit before the first read, beside what the process already holds: the buffers of
    /// decoders and encoders of all instances.
    pub fixed_bytes: u64,
    /// The state that the reader pays for, as `nautilus_operators::state_costs` computes it from the rest.
    pub state: Vec<StateCost>,
    /// `None` for a run on one process. Otherwise this plan is one process's part of the run: `splits`, the closing
    /// ranks in `outputs` and `state` are those of its own splits alone, with ranks counted from its first.
    pub share: Option<Share>,
}

/// One output of a plan.
#[derive(Debug)]
pub struct PhysicalOutput {
    /// For messages and the report.
    pub name: String,
    /// What the scan computes for it.
    pub columns: OutputColumns,
    /// How its rows are grouped and folded.
    pub reduction: Arc<ReductionSpec>,
    /// Who holds the state, and when groups close.
    pub held: HeldBy,
    /// Where the result goes.
    pub sink: Box<dyn Sink>,
}

/// The expressions of one output, compiled by `nautilus-expr`.
#[derive(Clone, Debug, PartialEq)]
pub struct OutputColumns {
    /// Keeps the cells for which it is true; drops those for which it is false or missing.
    pub filter: Option<Expr>,
    /// The columns of the output's strips, in this order.
    pub columns: Vec<Expr>,
}

/// Where the state of a reduction is.
///
/// A closing rank is the rank of the last split of a group plus one, so the group closes when the mark reaches it. It
/// is [`NEVER`] for a group without a split.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HeldBy {
    /// Every instance of the scan folds its own copy, and keepers add them up: one, or one per bucket of a
    /// [`KeyLayout::Hashed`] ([`ReductionSpec::kept_at`]). For state that is smaller than its input.
    Scan {
        /// Per group.
        closes: Arc<[Rank]>,
    },
    /// The owner of a block folds its cells, which the scan sends to it. For one value per cell.
    Owners {
        /// Per block, then per group: a block may be done with a group long before the last block is.
        closes: Vec<Arc<[Rank]>>,
    },
}

/// Bytes that the reader pays for state together with the first split that needs it, and that are given back once the
/// group's result is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateCost {
    /// The rank of that split.
    pub opens: Rank,
    /// The closing rank of the group.
    pub closes: Rank,
    /// The sum of all leases that are taken for it.
    pub bytes: u64,
}

/// A `group_by` with its aggregates, with every key turned into numbers.
#[derive(Clone, Debug)]
pub struct ReductionSpec {
    /// The keys that are constant within a split, together one number per item: the *group*. All 0 if there are none.
    pub group_of_item: Arc<[u32]>,
    /// The values of those keys, one per group, of any type. No columns if there are no such keys, and then there is
    /// one group.
    pub group_keys: Vec<(String, ArrayRef)>,
    /// Number of groups.
    pub groups: u32,
    /// The types of the strip's columns, which [`Aggregate::column`] and the keys name by their place.
    pub columns: Vec<ValueType>,
    /// Whether each of them can have a mask. `false` promises that it never does.
    pub missing: Vec<bool>,
    /// The keys that vary within a split. No keys means one value per group.
    pub keys: Vec<(String, KeyLayout)>,
    /// What is computed.
    pub aggregates: Vec<Aggregate>,
    /// The blocks of the source, with which a strip finds its place in the window.
    pub grid: Arc<crate::BlockGrid>,
}

impl ReductionSpec {
    /// The columns of [`ResultData::Table`](crate::ResultData::Table): the keys of the group, the keys that vary within
    /// a split, the aggregates. `None` if the result is one value per cell,
    /// [`ResultData::Block`](crate::ResultData::Block), which is when a key is a [`KeyLayout::Cell`].
    pub fn table_schema(&self) -> Option<SchemaRef> {
        let mut fields = vec![];
        for (name, values) in &self.group_keys {
            fields.push(Field::new(name, values.data_type().clone(), true));
        }
        for (name, key) in &self.keys {
            let data_type = match key {
                KeyLayout::Cell { .. } => return None,
                KeyLayout::Axis { values, .. } => values.data_type().clone(),
                KeyLayout::Raster(labels) => labels.values.data_type().clone(),
                KeyLayout::Range { value_type, .. } | KeyLayout::Hashed { value_type, .. } => value_type.arrow(),
            };
            fields.push(Field::new(name, data_type, false));
        }
        for aggregate in &self.aggregates {
            // Only a count has a value for a group whose values are all missing.
            fields.push(Field::new(&aggregate.name, aggregate.result.arrow(), aggregate.function != Function::Count));
        }
        Some(Arc::new(Schema::new(fields)))
    }

    /// The places where the states of the scan's instances come together: one, or one per bucket.
    pub fn kept_at(&self) -> Vec<Place> {
        match self.keys[..] {
            [(_, KeyLayout::Hashed { buckets, .. })] => (0..buckets).map(Place::Bucket).collect(),
            _ => vec![Place::Whole],
        }
    }
}

/// How a key that varies within a split becomes an index into the state. A place that has no group carries
/// [`KeyLayout::MISSING`], and its cells belong to no group.
#[derive(Clone, Debug)]
pub enum KeyLayout {
    /// The cell's own place along a dimension. There is such a key for every dimension but the items' own
    /// ([`BlockGrid::item_axis`](crate::BlockGrid::item_axis)), over which the reduction folds, and in their order.
    /// Together they make a dense array per block, which owners hold.
    Cell {
        /// The dimension of the cells.
        dimension: usize,
    },
    /// The group of each place along one dimension.
    Axis {
        /// The dimension of the cells.
        dimension: usize,
        /// One per place along the axis, counted from the first cell of the window.
        group: Arc<[u32]>,
        /// The key's value of each group.
        values: ArrayRef,
    },
    /// A raster of the window's last two dimensions, given by the user.
    Raster(Arc<Labels>),
    /// An integer column whose values lie in a narrow range: the index is `value - low`.
    Range {
        /// Which of the strip's columns.
        column: usize,
        /// The smallest value.
        low: i64,
        /// Number of groups. A value outside the range means that the file's statistics are wrong, and is an error.
        len: u32,
        /// The type of the column, which is that of the key in the result.
        value_type: ValueType,
    },
    /// Any other integer column: the index is the place of the value among those that have been found. A hash of the
    /// value divides the state into *buckets*, each with a keeper of its own, so many threads and processes can merge.
    Hashed {
        /// Which of the strip's columns.
        column: usize,
        /// The type of the column, which is that of the key in the result.
        value_type: ValueType,
        /// How many buckets there are, a power of two. The same in every process of a run.
        buckets: u32,
        /// The most different values that a bucket of a group may have in the memory of this process. That many are
        /// paid for, and what a bucket has beyond them goes to a [`Spill`](crate::Spill).
        most: usize,
    },
}

impl KeyLayout {
    /// The group of a place that belongs to none.
    pub const MISSING: u32 = u32::MAX;
    /// The most values that this key can have in one place; `None` for [`KeyLayout::Cell`], where the block decides.
    pub fn group_count(&self) -> Option<usize> {
        match self {
            KeyLayout::Cell { .. } => None,
            KeyLayout::Axis { values, .. } => Some(values.len()),
            KeyLayout::Raster(labels) => Some(labels.values.len()),
            KeyLayout::Range { len, .. } => Some(*len as usize),
            KeyLayout::Hashed { most, .. } => Some(*most),
        }
    }
}

/// A raster of labels as runs of equal labels. A raster of fields has a few hundred runs in a row of 6,144 cells, so
/// this takes a tenth of the memory of the array and lets a sum work on many cells at a time.
pub struct Labels {
    /// Cells along both dimensions, the rows first.
    pub shape: [usize; 2],
    /// Where the runs of each row begin in `ends` and `groups`; one more entry than rows.
    pub rows: Vec<u32>,
    /// The column after the last of each run. The runs of a row cover it without a gap.
    pub ends: Vec<u32>,
    /// The group of each run, or [`KeyLayout::MISSING`].
    pub groups: Vec<u32>,
    /// The label of each group, rising.
    pub values: ArrayRef,
}

impl Labels {
    /// Turns a raster into runs. `cells` is row-major; cells with the label `missing` belong to no group.
    pub fn new<T: Native + Ord>(cells: &[T], shape: [usize; 2], missing: Option<T>) -> Result<Labels> {
        if cells.len() != shape[0] * shape[1] || cells.len() >= u32::MAX as usize {
            return Err(Error::invalid(format!("a raster of {shape:?} cells with {} values", cells.len())));
        }
        let (mut rows, mut ends, mut labels) = (vec![0], vec![], vec![]);
        for row in cells.chunks(shape[1].max(1)) {
            let mut end = 0;
            for run in row.chunk_by(|a, b| a == b) {
                end += run.len() as u32;
                ends.push(end);
                labels.push(run[0]);
            }
            rows.push(ends.len() as u32);
        }
        let mut values: Vec<T> = labels.iter().copied().filter(|label| Some(*label) != missing).collect();
        values.sort_unstable();
        values.dedup();
        let group = |label| values.binary_search(label).map_or(KeyLayout::MISSING, |at| at as u32);
        let groups = labels.iter().map(group).collect();
        Ok(Labels { shape, rows, ends, groups, values: T::values(values).to_arrow(None) })
    }
    /// The runs that overlap `columns` of `row`, clipped to them, as (first column, column after the last, group).
    pub fn runs(&self, row: usize, columns: std::ops::Range<usize>) -> impl Iterator<Item = (usize, usize, u32)> {
        let (from, to) = (self.rows[row] as usize, self.rows[row + 1] as usize);
        let first = from + self.ends[from..to].partition_point(|&end| end as usize <= columns.start);
        let mut start = columns.start;
        (first..to).map_while(move |i| {
            let end = (self.ends[i] as usize).min(columns.end);
            let run = (start, end, self.groups[i]);
            start = end;
            (run.0 < run.1).then_some(run)
        })
    }
}
impl std::fmt::Debug for Labels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Labels({:?}, {} runs, {} groups)", self.shape, self.ends.len(), self.values.len())
    }
}

/// One aggregate of a reduction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Aggregate {
    /// The column of the result.
    pub name: String,
    /// What is computed.
    pub function: Function,
    /// Which of the strip's columns; `None` counts rows. Only a count may have `None`.
    pub column: Option<usize>,
    /// The type of the result, which may be any: the finished value is cast to it, and one that does not fit is an
    /// error. For a count it is also the width of the state.
    pub result: ValueType,
}

/// What an aggregate computes. A group whose values are all missing has a missing result; its count is 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[allow(missing_docs)]
pub enum Function {
    /// Of floats in float64, of integers in 64 bits.
    Sum,
    Count,
    Min,
    Max,
    /// A float64 sum divided by the count.
    Mean,
}

/// The place of a reduction, which decides the size of its state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// All blocks: an instance of the scan, or the keeper.
    Whole,
    /// The owner of this block.
    Block(BlockId),
    /// The keeper of this bucket, for all blocks.
    Bucket(u32),
}

/// What one process of a run on several processes has to know beside its own splits. The planner of every process
/// works it out from the same splits and the same division of them, so all agree without a word.
///
/// A group whose splits all lie in one process is finished there, as in a run on one process. A group with splits in
/// several is closed in each of them at that process's own mark, and merged in one, its *home*: every process that has
/// splits of it sends the home's merger one part, its state or [`Payload::EndOfPart`](crate::Payload::EndOfPart). What it has
/// of a bucket it sends in pieces before that, so only the home needs room for all values of a key.
#[derive(Clone, Debug)]
pub struct Share {
    /// This process, counted from 0, the process that called the run and has the sinks.
    pub process: usize,
    /// How many processes the run has.
    pub processes: usize,
    /// Where a closed state goes: per output, then per place in the order of the state stage's instances, then per
    /// group.
    pub routes: Vec<Vec<Arc<[Route]>>>,
    /// The instances of the merge stage of this process, in their order.
    pub mergers: Vec<MergerSpec>,
    /// Whether this process has the memory to gather what it sends of a bucket. Then a value that its instances of the scan
    /// have found several times is sent once.
    pub gathers: bool,
}

impl Share {
    /// How many other processes the run has.
    pub fn others(&self) -> usize {
        self.processes - 1
    }
}

/// Where the state of a group goes when it closes in one place of one process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// Nowhere: this process finishes the group, because no other has splits of it.
    Here,
    /// To the group's home, because other processes have splits of it too.
    Merger {
        /// The home. It may be the process that sends.
        process: u32,
        /// The instance of its merge stage.
        instance: u32,
    },
}

/// One instance of the merge stage: the home of some groups of one output in one place.
#[derive(Clone, Debug)]
pub struct MergerSpec {
    /// The output.
    pub output: usize,
    /// The place, as that of the instances of the state stage that send to it.
    pub place: Place,
    /// Per group, from how many processes a part comes; 0 for a group whose home is not here.
    pub parts: Arc<[u32]>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Array;

    #[test]
    fn runs_give_back_the_raster() {
        let (shape, missing) = ([3, 5], KeyLayout::MISSING);
        let cells = [7, 7, 0, 0, 9, 0, 0, 0, 0, 0, 9, 3, 3, 3, 7];
        let labels = Labels::new(&cells, shape, Some(0)).unwrap();
        assert_eq!(labels.values.to_data(), arrow::array::Int32Array::from(vec![3, 7, 9]).to_data());
        let expected = |label: i32| [3, 7, 9].iter().position(|known| *known == label).map_or(missing, |at| at as u32);
        for row in 0..3 {
            for from in 0..5 {
                for to in from..=5 {
                    let found: Vec<u32> =
                        labels.runs(row, from..to).flat_map(|(a, b, group)| vec![group; b - a]).collect();
                    let cells: Vec<u32> = cells[row * 5 + from..row * 5 + to].iter().map(|v| expected(*v)).collect();
                    assert_eq!(found, cells, "row {row}, columns {from}..{to}");
                }
            }
        }
    }
}
