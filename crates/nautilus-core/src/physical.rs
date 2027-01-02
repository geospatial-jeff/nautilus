//! The plan that runs: what the planner has decided, in the terms of the stages.

use std::sync::Arc;

use arrow::array::ArrayRef;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};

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
    /// Optional post-aggregation `filter` and/or `select` applied before encoding.
    pub post: Option<Arc<PostTransform>>,
    /// Where the result goes.
    pub sink: Box<dyn Sink>,
}

impl PhysicalOutput {
    /// The Arrow schema of a table output (or `None` for a per-cell array output).
    pub fn output_schema(&self) -> Option<SchemaRef> {
        match &self.held {
            HeldBy::Stream(StreamOutput::Table { schema, .. }) => Some(schema.clone()),
            HeldBy::Stream(StreamOutput::Block { .. }) => None,
            HeldBy::Scan { .. } | HeldBy::Owners { .. } => match &self.post {
                Some(post) => post.table_schema.clone(),
                None => self.reduction.table_schema(),
            },
        }
    }
}

/// One column of an ungrouped streaming table output.
#[derive(Clone, Debug)]
pub enum StreamColumn {
    /// Column computed by `Program`, indexed into `strip.columns`.
    Cell {
        /// Index into `strip.columns`.
        index: usize,
        /// Cell type.
        value_type: ValueType,
    },
    /// Constant value per item (e.g. GeoTIFF scene metadata).
    Item {
        /// One value per item.
        values: ArrayRef,
    },
    /// Coordinate value along one dimension.
    Axis {
        /// Dimension index.
        dimension: usize,
        /// One value per coordinate along `dimension`.
        values: ArrayRef,
    },
    /// Zero-based coordinate index along one dimension (emitted as `int64`).
    Dimension {
        /// Dimension index.
        dimension: usize,
    },
    /// Label from a 2D raster.
    Raster(Arc<Labels>),
    /// Non-numeric Arrow column from `chunk.extra[index]`.
    Extra {
        /// Index into `chunk.extra`.
        index: usize,
    },
}

/// How an ungrouped output streams chunks directly from `Scan` to `Encode` without holding reduction state.
#[derive(Clone, Debug)]
pub enum StreamOutput {
    /// Emits Arrow `RecordBatch`es directly (for `write_parquet` and `collect`).
    Table {
        /// Output Arrow schema.
        schema: SchemaRef,
        /// Output column sources in schema order.
        columns: Vec<StreamColumn>,
        /// Grid of the source, for computing coordinates of each cell.
        grid: Arc<crate::BlockGrid>,
    },
    /// Emits per-block `ResultData::Block` directly (for `write_zarr`), one block per `(item, block)`.
    Block {
        /// Source grid (with its `item_axis`), used to compute the flat output block ID.
        grid: Arc<crate::BlockGrid>,
        /// Output array value types in order, matching `strip.columns`.
        types: Vec<ValueType>,
    },
}

/// One column of a post-aggregation `select`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PostColumn {
    /// Pass-through of a column from the `group_by` result (by index in the input table or block columns).
    Input(usize),
    /// Computed by `PostTransform::expressions`, indexed into its output columns.
    Computed(usize),
}

/// Post-aggregation `filter` and/or `select` applied to finished `ResultPart`s before encoding.
#[derive(Clone, Debug)]
pub struct PostTransform {
    /// Numeric/bool columns from the `group_by` result fed to `nautilus-expr::compile`, paired with their index in
    /// the input `RecordBatch` (or block `columns`).
    pub inputs: Vec<(String, ValueType, usize)>,
    /// Expressions compiled by `nautilus-expr` (`filter` and computed columns).
    pub expressions: OutputColumns,
    /// Output columns in order.
    pub columns: Vec<PostColumn>,
    /// Output Arrow schema when transforming `ResultData::Table`; `None` for `ResultData::Block`.
    pub table_schema: Option<SchemaRef>,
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
#[derive(Clone, Debug)]
pub enum HeldBy {
    /// Every instance of the scan folds its own copy, and one keeper adds them up. For state that is small.
    Scan {
        /// Per group.
        closes: Arc<[Rank]>,
    },
    /// The owner of a block folds its cells, which the scan sends to it. For one value per cell.
    Owners {
        /// Per block, then per group: a block may be done with a group long before the last block is.
        closes: Vec<Arc<[Rank]>>,
    },
    /// No reduction state: scan streams filtered/projected strips directly to Encode.
    Stream(StreamOutput),
}

impl PartialEq for HeldBy {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (HeldBy::Scan { closes: a }, HeldBy::Scan { closes: b }) => a == b,
            (HeldBy::Owners { closes: a }, HeldBy::Owners { closes: b }) => a == b,
            (
                HeldBy::Stream(StreamOutput::Table { schema: a, .. }),
                HeldBy::Stream(StreamOutput::Table { schema: b, .. }),
            ) => a == b,
            (
                HeldBy::Stream(StreamOutput::Block { types: a, .. }),
                HeldBy::Stream(StreamOutput::Block { types: b, .. }),
            ) => a == b,
            _ => false,
        }
    }
}

impl Eq for HeldBy {}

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
    /// The types of the strip's columns, which [`Aggregate::column`] and [`KeyLayout::Range`] name by their place.
    pub columns: Vec<ValueType>,
    /// The keys that vary within a split. No keys means one value per group.
    pub keys: Vec<(String, KeyLayout)>,
    /// What is computed.
    pub aggregates: Vec<Aggregate>,
    /// The blocks of the source, with which a strip finds its place in the window.
    pub grid: Arc<crate::BlockGrid>,
    /// Whether rows with any missing within-split key are skipped (default `true`).
    pub drop_nulls: bool,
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
            let (data_type, nullable) = match key {
                KeyLayout::Cell { .. } => return None,
                KeyLayout::Axis { values, .. } => (values.data_type().clone(), !self.drop_nulls),
                KeyLayout::Raster(labels) => (labels.values.data_type().clone(), !self.drop_nulls),
                KeyLayout::Range { value_type, .. } => (value_type.arrow(), false),
                KeyLayout::Hash(part) => (part.data_type(), !self.drop_nulls),
            };
            fields.push(Field::new(name, data_type, nullable));
        }
        for aggregate in &self.aggregates {
            // Only a count has a value for a group whose values are all missing.
            fields.push(Field::new(&aggregate.name, aggregate.result.arrow(), aggregate.function != Function::Count));
        }
        Some(Arc::new(Schema::new(fields)))
    }
}

/// One component of a hash-table grouping key ([`KeyLayout::Hash`]).
#[derive(Clone, Debug)]
pub enum HashKeyPart {
    /// Numeric/bool column from `strip.columns[column]`.
    Cell {
        /// Index into `strip.columns`.
        column: usize,
        /// Cell value type.
        value_type: ValueType,
    },
    /// Non-numeric Arrow column (`Utf8`, `LargeUtf8`, `Date32`, `Date64`, `Timestamp`, etc.) from `chunk.extra[index]`.
    Extra {
        /// Index into `chunk.extra`.
        index: usize,
        /// Arrow column data type.
        data_type: DataType,
    },
    /// Coordinate value along one dimension.
    Axis {
        /// Dimension index.
        dimension: usize,
        /// Coordinate values along `dimension`.
        values: ArrayRef,
    },
    /// Label from a 2D raster.
    Raster(Arc<Labels>),
}

impl HashKeyPart {
    /// Arrow data type of this key component.
    pub fn data_type(&self) -> DataType {
        match self {
            HashKeyPart::Cell { value_type, .. } => value_type.arrow(),
            HashKeyPart::Extra { data_type, .. } => data_type.clone(),
            HashKeyPart::Axis { values, .. } => values.data_type().clone(),
            HashKeyPart::Raster(labels) => labels.values.data_type().clone(),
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
    /// An integer column whose values lie in a narrow range: the group is `value - low`.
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
    /// General hash-table key (arbitrary-range integers, strings, dates, timestamps, or composite multi-column keys).
    Hash(HashKeyPart),
}

impl KeyLayout {
    /// The group of a place that belongs to none.
    pub const MISSING: u32 = u32::MAX;
    /// Number of groups that this key can have; `None` for [`KeyLayout::Cell`] or [`KeyLayout::Hash`].
    pub fn group_count(&self) -> Option<usize> {
        match self {
            KeyLayout::Cell { .. } | KeyLayout::Hash(_) => None,
            KeyLayout::Axis { values, .. } => Some(values.len()),
            KeyLayout::Raster(labels) => Some(labels.values.len()),
            KeyLayout::Range { len, .. } => Some(*len as usize),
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
        let Some(total) = shape[0].checked_mul(shape[1]) else {
            return Err(Error::invalid(format!("a raster of {shape:?} cells overflows usize")));
        };
        if cells.len() != total || total >= u32::MAX as usize {
            return Err(Error::invalid(format!("a raster of {shape:?} cells with {} values", cells.len())));
        }
        let (mut rows, mut ends, mut labels) = (Vec::with_capacity(shape[0] + 1), vec![], vec![]);
        rows.push(0);
        if shape[1] == 0 {
            rows.resize(shape[0] + 1, 0);
        } else {
            for row in cells.chunks(shape[1]) {
                let mut end = 0;
                for run in row.chunk_by(|a, b| a == b) {
                    end += run.len() as u32;
                    ends.push(end);
                    labels.push(run[0]);
                }
                rows.push(ends.len() as u32);
            }
        }
        let mut values: Vec<T> = labels.iter().copied().filter(|label| Some(*label) != missing).collect();
        values.sort_unstable();
        values.dedup();
        let group = |label| values.binary_search(label).map_or(KeyLayout::MISSING, |at| at as u32);
        let groups = labels.iter().map(group).collect();
        Ok(Labels { shape, rows, ends, groups, values: T::values(values).into_arrow(None) })
    }
    /// Validates and constructs [`Labels`] from serialized parts (used by wire decoding).
    pub fn from_parts(
        shape: [usize; 2],
        rows: Vec<u32>,
        ends: Vec<u32>,
        groups: Vec<u32>,
        values: ArrayRef,
    ) -> Result<Labels> {
        let wrong = || Error::data("damaged raster labels");
        let has_rows = shape[0].checked_add(1) == Some(rows.len()) || (shape[1] == 0 && rows == [0]);
        let rows_fit = has_rows
            && rows.first() == Some(&0)
            && rows.last().map(|&last| last as usize) == Some(ends.len())
            && rows.windows(2).all(|w| w[0] <= w[1]);
        let groups_fit = groups.len() == ends.len()
            && groups.iter().all(|&g| g == KeyLayout::MISSING || (g as usize) < values.len());
        if !rows_fit || !groups_fit {
            return Err(wrong());
        }
        let ends_fit = rows.windows(2).all(|w| {
            let slice = &ends[w[0] as usize..w[1] as usize];
            slice.windows(2).all(|e| e[0] < e[1])
                && slice.iter().all(|&end| (end as usize) <= shape[1])
                && ((shape[1] == 0 && slice.is_empty())
                    || (slice.first().is_some_and(|&e| e > 0) && slice.last().map(|&e| e as usize) == Some(shape[1])))
        });
        if !ends_fit {
            return Err(wrong());
        }
        Ok(Labels { shape, rows, ends, groups, values })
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
    /// Sample variance (ddof = 1), float64.
    Var,
    /// Population variance (ddof = 0), float64.
    VarPop,
    /// Sample standard deviation (ddof = 1), float64.
    Std,
    /// Population standard deviation (ddof = 0), float64.
    StdPop,
    /// Logical OR over booleans.
    Any,
    /// Logical AND over booleans.
    All,
}

/// The place of a reduction, which decides the size of its state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// All blocks: an instance of the scan, or the keeper.
    Whole,
    /// The owner of this block.
    Block(BlockId),
}

/// What one process of a run on several processes has to know beside its own splits. The planner of every process
/// works it out from the same splits and the same division of them, so all agree without a word.
///
/// A group whose splits all lie in one process is finished there, as in a run on one process. A group with splits in
/// several is closed in each of them at that process's own mark, and merged in one, its *home*: every process that has
/// splits of it sends the home's merger one part, its state or [`Payload::NoState`](crate::Payload::NoState).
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
