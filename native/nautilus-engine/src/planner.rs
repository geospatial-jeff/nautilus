//! Turns the user's plan into a physical one, or says why it cannot be run.
//!
//! Everything is decided from headers: nothing here reads a cell. The steps are: open the source,
//! trace the names back to it ([`names`]), choose a layout for every key, build the sinks, divide the run
//! ([`deal`]), and order the splits ([`order`]).
//!
//! The planner refuses what no stage can do. What a single crate cannot do, that crate says itself, while it is asked
//! for a type or a size here, and the message gets the verb in front. So there is one place that knows each rule, and
//! the refusal still comes before anything is read or created.
//!
//! The headers of a large input are many, so they are not read by one process. Planning has three steps for that:
//!
//! 1. [`Outline::open`] reads what the schema and the grid need, and takes every decision that does not depend on
//!    single items.
//! 2. [`Outline::deal`] divides the run into parts, by estimates. Only the calling process does this, and the others
//!    get its [`Deal`].
//! 3. [`Outline::plan`] opens the items of the parts of one process and makes its splits.
//!
//! A run on one process takes the same steps, with one range of parts.

use std::path::Path;
use std::sync::Arc;

use arrow::array::{ArrayRef, UInt32Array};
use arrow::compute::take;
use nautilus_core::physical::{
    Aggregate, HeldBy, KeyLayout, OutputColumns, PhysicalOutput, PhysicalPlan, Place, ReductionSpec,
};
use nautilus_core::plan::{AggregateCall, Constant, Expr, Node, Output, Plan, SinkCall};
use nautilus_core::{
    BlockGrid, Chunk, Error, Fetch, Result, STRIP_CELLS, Sink, Source, Split, ValueType, Varies, Wanted,
};
use nautilus_expr::ResultColumn;
use nautilus_geotiff::Stack;
use nautilus_operators::Collect;
use nautilus_parquet::{FileWriter, Files, Summary};
use nautilus_zarr::{Group, GroupWriter};

use crate::deal::{self, Deal, Part};
use crate::names::{self, Grouping, Meaning, Names};
use crate::order::{self, Leader};

/// The largest range of a key for which the state is an array indexed by it. A wider or unknown one is hashed.
///
/// Measured with 20 million rows and four aggregates: at this range the array takes 0.6 of the time of the table on 8
/// threads and 0.4 on one. At four times the range the two are equal on 8 threads, and every thread has an array.
const WIDEST_RANGE: i64 = 1 << 18;

/// The buckets of a hashed key. As many threads of a run can merge at a time. With 16 and with 256 the time of 5 and of
/// 20 million values was the same within the noise.
pub(crate) const BUCKETS: u32 = 64;

/// A plan that can run, and what `explain` has to know beside it.
#[derive(Debug)]
pub struct Planned {
    /// The plan.
    pub physical: PhysicalPlan,
    /// Who decided the order of its splits.
    pub leader: Leader,
}

/// Plans a run on one process with this many instances of the scan. Reads headers through `fetch` and creates nothing.
pub fn plan(plan: &Plan, constants: &[Constant], fetch: &dyn Fetch, instances: usize) -> Result<Planned> {
    let mut outline = Outline::open(plan, constants, fetch)?;
    let deal = outline.deal(&[instances])?;
    outline.plan(fetch, &deal, 0, instances)
}

/// All that is decided about a run before it is divided.
pub struct Outline {
    source: Box<dyn Source>,
    /// The verb that reads the source, for messages.
    verb: &'static str,
    wanted: Wanted,
    outputs: Vec<PhysicalOutput>,
    grid: Arc<BlockGrid>,
    /// Bytes per cell that the scan sends on, for all outputs: to the owners, and at most what overflows.
    sent_bytes: u64,
    files: Option<Summary>,
}

impl Outline {
    /// The outline that the calling process makes.
    pub fn open(plan: &Plan, constants: &[Constant], fetch: &dyn Fetch) -> Result<Outline> {
        check_targets(plan)?;
        Outline::new(plan, constants, fetch, None)
    }

    /// The outline that another process makes of the same plan, to run a part of `deal`. It does not check the targets
    /// of the outputs: only the calling process writes them, and the paths are those of its machine.
    ///
    /// An error of kind `Data` if the input is not the one that was dealt. That is found by the blocks and the number of
    /// groups, so two local inputs of one layout that differ in their cells are not told apart.
    pub fn open_with(plan: &Plan, constants: &[Constant], fetch: &dyn Fetch, deal: &Deal) -> Result<Outline> {
        let outline = Outline::new(plan, constants, fetch, deal.files.clone())?;
        if outline.starts() != deal.starts || outline.groups() != deal.groups {
            return Err(Error::data("it reads other inputs than the calling process: their blocks or groups differ"));
        }
        Ok(outline)
    }

    fn new(plan: &Plan, constants: &[Constant], fetch: &dyn Fetch, files: Option<Summary>) -> Result<Outline> {
        let Some(first) = plan.outputs.first() else { return Err(Error::invalid("a run needs an output")) };
        let node = &plan.nodes[names::source_of(plan, first.input)];
        if plan.outputs.iter().any(|output| plan.nodes[names::source_of(plan, output.input)] != *node) {
            return Err(Error::unsupported("one run with outputs from different inputs; run them one after the other"));
        }
        let Opened { source, verb, window, unused, files } = open(node, &names::used(plan), constants, fetch, files)?;
        let names = Names::new(plan, constants, &*source, unused);
        let planner = Planner { names, constants, source: &*source, window };
        let grid = Arc::new(source.grid().clone());

        let drafts = plan.outputs.iter().map(|output| planner.draft(output, &grid)).collect::<Result<Vec<_>>>()?;
        let mut read = vec![];
        for draft in &drafts {
            draft.columns.filter.iter().chain(&draft.columns.columns).for_each(|expr| names::columns(expr, &mut read));
        }
        // In the order of the source, which is that of the bytes in a file.
        let stored = source.schema().columns.iter().filter(|column| matches!(column.varies, Varies::Cells(_)));
        let used = stored.filter(|column| read.contains(&column.name.as_str()));
        let wanted = Wanted { columns: used.map(|column| column.name.clone()).collect() };
        let mut sent_bytes = drafts.iter().map(|draft| draft.sent_bytes).sum();
        let outputs = plan.outputs.iter().zip(drafts).map(|(output, draft)| planner.output(output, draft));
        let outputs = outputs.collect::<Result<Vec<_>>>()?;
        for output in &outputs {
            sent_bytes += nautilus_reduce::overflow_bytes(&output.reduction)?;
        }
        drop(planner);
        Ok(Outline { source, verb, wanted, outputs, grid, sent_bytes, files })
    }

    fn starts(&self) -> Vec<Vec<u64>> {
        self.grid.axes.iter().map(|axis| axis.starts.clone()).collect()
    }

    fn groups(&self) -> Vec<u32> {
        self.outputs.iter().map(|output| output.reduction.groups).collect()
    }

    /// Divides the run among processes with these compute threads, the calling one first.
    ///
    /// The parts are dealt in the order that keeps little state open ([`order::arrange`]). It brings the parts of a group
    /// together, so few groups are divided between processes and have to be merged.
    pub fn deal(&mut self, threads: &[usize]) -> Result<Deal> {
        let mut parts = self.source.outline(&self.wanted)?;
        drop_items_without_group(&mut parts, &self.outputs)?;
        for part in &mut parts {
            part.decoded_bytes = part.decoded_bytes.saturating_add(self.sent(part));
        }
        if let [caller, _, ..] = *threads {
            order::arrange(&mut parts, &mut self.outputs, self.grid.blocks(), caller)?;
        }
        Ok(Deal {
            ranges: deal::deal(&parts, threads),
            parts: parts.iter().map(Part::of).collect(),
            starts: self.starts(),
            groups: self.groups(),
            files: self.files.clone(),
        })
    }

    /// Plans what process `process` has of a deal, for this many instances of the scan. Opens the items of its parts.
    pub fn plan(mut self, fetch: &dyn Fetch, deal: &Deal, process: usize, instances: usize) -> Result<Planned> {
        let blocks = self.grid.blocks();
        deal.check(process, self.source.schema().items, blocks)?;
        let parts = deal.of_process(process);
        let mut items: Vec<_> = parts.iter().map(|part| part.item).collect();
        items.sort_unstable();
        items.dedup();
        self.source.load(fetch, &items).map_err(|e| e.at(self.verb))?;
        let mut splits = self.source.splits(&self.wanted, &parts)?;
        for split in &mut splits {
            split.decoded_bytes = self.sent(split);
        }
        splits.sort_unstable_by_key(|split| (split.item, split.blocks[0]));
        let mut splits = order::join(splits, &self.grid);
        let Outline { source, wanted, mut outputs, .. } = self;
        let leader = order::arrange(&mut splits, &mut outputs, blocks, instances)?;
        let encoders: u64 = outputs.iter().map(|output| output.sink.encoder_bytes()).sum();
        let fixed_bytes = (source.decoder_bytes(&wanted) + encoders) * instances as u64;
        let share = (deal.ranges.len() > 1).then(|| deal.share(&outputs, blocks, process));
        let routes = share.as_ref().map(|share| &share.routes[..]);
        let state = nautilus_operators::state_costs(&outputs, &splits, instances, routes)?;
        let source = Arc::from(source);
        let physical = PhysicalPlan { source, wanted, splits, outputs, instances, fixed_bytes, state, share };
        Ok(Planned { physical, leader })
    }

    /// The bytes of the cells of a split that the scan sends on.
    fn sent(&self, split: &Split) -> u64 {
        let cells = split.blocks.iter().map(|&block| self.grid.shape(split.item, block).cells() as u64);
        cells.sum::<u64>().saturating_mul(self.sent_bytes)
    }
}

/// A source, and what only the planner asks of one kind.
struct Opened {
    source: Box<dyn Source>,
    verb: &'static str,
    /// The first cell of the window in the images, and the cells of a block that nothing cuts.
    window: Option<([u64; 2], [u64; 2])>,
    /// The names that the source has and its schema leaves out, because the plan does not use them.
    unused: Vec<String>,
    /// What the footers of Parquet files say.
    files: Option<Summary>,
}

/// `files` are given if the calling process has read the footers.
fn open(
    node: &Node,
    used: &[String],
    constants: &[Constant],
    fetch: &dyn Fetch,
    files: Option<Summary>,
) -> Result<Opened> {
    Ok(match node {
        Node::ReadParquet { path } => {
            let verb = "read_parquet";
            let opened = match files {
                Some(files) => Files::open_with(fetch, path, files),
                None => Files::open(fetch, path),
            };
            let opened = opened.map_err(|e| e.at(verb))?;
            let files = Some(opened.summary().clone());
            Opened { source: Box::new(opened), verb, window: None, unused: vec![], files }
        }
        Node::ReadZarr { path, missing } => {
            let verb = "read_zarr";
            let group = Group::open_for(fetch, path, used, *missing).map_err(|e| e.at(verb))?;
            let unused = group.names().iter().filter(|name| !used.contains(name)).cloned().collect();
            Opened { source: Box::new(group), verb, window: None, unused, files: None }
        }
        Node::ReadGeotiff { items, bands, window } => {
            let verb = "read_geotiff";
            let Some(Constant::Table(items)) = constants.get(*items) else {
                return Err(Error::invalid(format!("read_geotiff: the constant {items} is no table")));
            };
            let stack = Stack::open(fetch, items, bands, *window).map_err(|e| e.at(verb))?;
            let window = Some(([window.row, window.column], stack.block()));
            Opened { source: Box::new(stack), verb, window, unused: vec![], files: None }
        }
        Node::Filter { .. } | Node::Select { .. } | Node::GroupBy { .. } => {
            return Err(Error::internal("a verb with an input is no source"));
        }
    })
}

/// Refuses two outputs to one place. The second would replace the first, or fail at the end of the run.
fn check_targets(plan: &Plan) -> Result<()> {
    let target = |output: &Output| match &output.sink {
        SinkCall::Collect => None,
        SinkCall::WriteParquet { path } | SinkCall::WriteZarr { path } => Some(std::path::absolute(path)),
    };
    let targets = plan.outputs.iter().filter_map(target).collect::<std::io::Result<Vec<_>>>()?;
    match targets.iter().enumerate().find(|(at, path)| targets[..*at].contains(path)) {
        Some((_, path)) => Err(Error::invalid(format!("two outputs are written to {}", path.display()))),
        None => Ok(()),
    }
}

/// Takes out the parts of items that no output has a group for, because a key is missing there.
fn drop_items_without_group(parts: &mut Vec<Split>, outputs: &[PhysicalOutput]) -> Result<()> {
    let has_group =
        |output: &PhysicalOutput, item: u32| output.reduction.group_of_item[item as usize] != KeyLayout::MISSING;
    parts.retain(|part| outputs.iter().any(|output| has_group(output, part.item)));
    let lacks = |output: &&PhysicalOutput| parts.iter().any(|part| !has_group(output, part.item));
    if let Some(output) = outputs.iter().find(lacks) {
        let keys: Vec<_> = output.reduction.group_keys.iter().map(|(name, _)| name.as_str()).collect();
        return Err(Error::unsupported(format!(
            "group_by: a missing value in {}, for an item that another output of the run needs",
            keys.join(", ")
        )));
    }
    Ok(())
}

/// The most values of a hashed key that one bucket gets if there are `values`. The hash spreads them evenly but not
/// exactly: a quarter more never happens by chance once a bucket has some hundreds. A bucket makes room for
/// [`STRIP_CELLS`] more than it has.
fn in_bucket(values: u64) -> usize {
    let even = values.div_ceil(u64::from(BUCKETS));
    values.min(even + even / 4 + STRIP_CELLS as u64) as usize
}

/// What is decided about an output before the splits are known.
struct Draft {
    columns: OutputColumns,
    group_of_item: Vec<u32>,
    group_keys: Vec<(String, ArrayRef)>,
    groups: u32,
    keys: Vec<(String, KeyLayout)>,
    aggregates: Vec<Aggregate>,
    /// What `columns` give.
    results: Vec<ResultColumn>,
    grid: Arc<BlockGrid>,
    /// Bytes per cell that go to the owners; 0 if the scan holds the state.
    sent_bytes: u64,
}

/// A key once it is known along what it changes.
enum Key {
    /// Its value for each item.
    Item(ArrayRef),
    Within(KeyLayout),
}

struct Planner<'a> {
    names: Names<'a>,
    constants: &'a [Constant],
    source: &'a dyn Source,
    window: Option<([u64; 2], [u64; 2])>,
}

impl Planner<'_> {
    fn draft(&self, output: &Output, grid: &Arc<BlockGrid>) -> Result<Draft> {
        let Grouping { filter, keys, aggregates } = self.names.grouping(output.input)?;
        let mut columns = OutputColumns { filter, columns: vec![] };
        let (mut of_items, mut within) = (vec![], vec![]);
        for (name, meaning) in keys {
            match self.key(name, &meaning, &mut columns.columns).map_err(|e| e.at("group_by"))? {
                Key::Item(values) => of_items.push((name.to_string(), values)),
                Key::Within(layout) => within.push((name.to_string(), layout)),
            }
        }
        self.join_axes(&mut within);
        let is_cell = |layout: &KeyLayout| matches!(layout, KeyLayout::Cell { .. });
        // The array that is written has the dimensions in the order of the input, whatever the order of the keys.
        within.sort_by_key(|(_, layout)| if let KeyLayout::Cell { dimension } = layout { *dimension } else { 0 });
        let has_cells = within.iter().any(|(_, layout)| is_cell(layout));
        if has_cells {
            let dimensions = &self.source.schema().dimensions;
            let needed = dimensions.iter().enumerate().filter(|(at, _)| Some(*at) != grid.item_axis);
            let needed: Vec<_> = needed.map(|(_, name)| name.as_str()).collect();
            if within.len() != needed.len() || !within.iter().all(|(_, layout)| is_cell(layout)) {
                let given: Vec<_> = within.iter().map(|(name, _)| name.as_str()).collect();
                return Err(Error::unsupported(format!(
                    "group_by: {}; one value per cell needs {} and, beside them, only keys that are constant within \
                     an item",
                    given.join(", "),
                    needed.join(", ")
                )));
            }
        }
        let mut planned = vec![];
        for (call, value) in aggregates {
            let column = value.map(|value| place_of(&mut columns.columns, value));
            planned.push((call, column));
        }
        let results = self.names.results(&columns).map_err(|e| e.at("group_by"))?;
        let aggregate = |(call, column): (&AggregateCall, Option<usize>)| {
            let value_type = column.map(|at| results[at].value_type);
            let natural = nautilus_reduce::result_type(call.function, value_type);
            let natural = natural.map_err(|e| e.at(format!("group_by: {}", call.name)))?;
            let result = call.cast.unwrap_or(natural);
            Ok(Aggregate { name: call.name.clone(), function: call.function, column, result })
        };
        let aggregates = planned.into_iter().map(aggregate).collect::<Result<_>>()?;
        let groups = order::groups(&of_items, self.source.schema().items)?.rising()?;
        let sent: Vec<_> = results.iter().map(|column| (column.value_type, column.missing)).collect();
        Ok(Draft {
            sent_bytes: if has_cells { Chunk::bytes_per_cell(&sent, columns.filter.is_some()) } else { 0 },
            columns,
            group_of_item: groups.of_row,
            group_keys: groups.keys,
            groups: groups.count,
            keys: within,
            aggregates,
            results,
            grid: grid.clone(),
        })
    }

    /// Makes keys that are the coordinates of all dimensions the places in a block, for which there is a dense layout.
    /// Coordinates with a value that occurs twice stay as they are, because their cells belong to one group.
    fn join_axes(&self, within: &mut [(String, KeyLayout)]) {
        let place = |(_, layout): &(String, KeyLayout)| match layout {
            KeyLayout::Cell { dimension } => Some(*dimension),
            KeyLayout::Axis { dimension, group, values } if values.len() == group.len() => Some(*dimension),
            _ => None,
        };
        let Some(places) = within.iter().map(place).collect::<Option<Vec<_>>>() else { return };
        let grid = self.source.grid();
        let has_all = (0..grid.axes.len()).filter(|at| Some(*at) != grid.item_axis).all(|at| places.contains(&at));
        // One dimension alone makes a table, which is of more use than an array of one dimension.
        if places.len() > 1 && has_all {
            within.iter_mut().zip(places).for_each(|((_, layout), dimension)| *layout = KeyLayout::Cell { dimension });
        }
    }

    /// The layout of a key. Adds the column that it reads to `columns`, if it reads one.
    fn key(&self, name: &str, meaning: &Meaning, columns: &mut Vec<Expr>) -> Result<Key> {
        let (schema, grid) = (self.source.schema(), self.source.grid());
        Ok(match meaning {
            Meaning::Raster(constant) => match &self.constants[*constant] {
                Constant::Raster(labels) => Key::Within(KeyLayout::Raster(labels.clone())),
                Constant::Table(_) => return Err(Error::internal("a raster that is a table")),
            },
            Meaning::Dimension(dimension) if Some(*dimension) == grid.item_axis => {
                return Err(Error::unsupported(format!(
                    "{name}: the input is read along this dimension and has no column with its places"
                )));
            }
            Meaning::Dimension(dimension) => Key::Within(KeyLayout::Cell { dimension: *dimension }),
            Meaning::Outer(at) => {
                let column = &schema.columns[*at];
                let values = column.values.clone();
                let values = values.ok_or_else(|| Error::internal(format!("{name} came without its values")))?;
                let Varies::Axis(dimension) = column.varies else { return Ok(Key::Item(values)) };
                let groups = order::groups(&[(name.to_string(), values.clone())], values.len())?;
                if Some(dimension) == grid.item_axis {
                    let starts: Vec<_> = grid.axes[dimension].starts.iter().map(|&start| start as usize).collect();
                    let is_constant = |item: &[usize]| {
                        groups.of_row[item[0]..item[1]].windows(2).all(|places| places[0] == places[1])
                    };
                    if starts.windows(2).all(is_constant) {
                        let firsts = starts[..starts.len() - 1].iter().map(|&start| start as u32);
                        return Ok(Key::Item(take(&values, &UInt32Array::from_iter_values(firsts), None)?));
                    }
                }
                let mut keys = groups.keys;
                let values = keys.remove(0).1;
                Key::Within(KeyLayout::Axis { dimension, group: groups.of_row.into(), values })
            }
            Meaning::Cells(value) => {
                let read = OutputColumns { filter: None, columns: vec![value.clone()] };
                let value_type = self.names.results(&read)?[0].value_type;
                let range = self.range(name, value, value_type)?;
                let column = place_of(columns, value.clone());
                // `None` for more than 64 bits hold.
                let values = range.and_then(|(low, high)| high.checked_sub(low)?.checked_add(1));
                if let (Some((low, _)), Some(len @ ..=WIDEST_RANGE)) = (range, values) {
                    return Ok(Key::Within(KeyLayout::Range { column, low, len: len as u32, value_type }));
                }
                let items = if grid.item_axis.is_some() { 1 } else { schema.items as u64 };
                let rows = grid.window().iter().fold(items, |all, &cells| all.saturating_mul(cells));
                let most = in_bucket(values.map_or(rows, |values| rows.min(values as u64)));
                Key::Within(KeyLayout::Hashed { column, value_type, buckets: BUCKETS, most })
            }
        })
    }

    /// The smallest and the largest value that a key can have: what the files say, or what its type can hold. `None` if
    /// neither says it.
    fn range(&self, name: &str, value: &Expr, value_type: ValueType) -> Result<Option<(i64, i64)>> {
        let stored = if let Expr::Column(stored) = value { self.source.schema().column(stored) } else { None };
        if let Some(range) = stored.and_then(|column| column.range) {
            return Ok(Some(range));
        }
        Ok(Some(match value_type {
            ValueType::Bool => (0, 1),
            ValueType::Int8 => (i8::MIN.into(), i8::MAX.into()),
            ValueType::UInt8 => (0, u8::MAX.into()),
            ValueType::Int16 => (i16::MIN.into(), i16::MAX.into()),
            ValueType::UInt16 => (0, u16::MAX.into()),
            ValueType::Float32 | ValueType::Float64 => {
                let of = format!("the key {name} of type {}; a key per cell must be an integer", value_type.name());
                return Err(Error::unsupported(of));
            }
            _ => return Ok(None),
        }))
    }

    fn output(&self, output: &Output, draft: Draft) -> Result<PhysicalOutput> {
        let Draft { columns, group_of_item, group_keys, groups, keys, aggregates, results, grid, .. } = draft;
        let reduction = ReductionSpec {
            group_of_item: group_of_item.into(),
            group_keys,
            groups,
            keys,
            columns: results.iter().map(|column| column.value_type).collect(),
            missing: results.iter().map(|column| column.missing).collect(),
            aggregates,
            grid,
        };
        let names = |keys: &[(String, KeyLayout)]| keys.iter().map(|(name, _)| name.clone()).collect::<Vec<_>>();
        let schema = reduction.table_schema();
        let has_cells = schema.is_none();
        let place = if has_cells { Place::Block(0) } else { Place::Whole };
        nautilus_reduce::state_bytes(&reduction, place)
            .map_err(|e| e.at(format!("group_by {}", names(&reduction.keys).join(", "))))?;
        // `order::close` fills in the closing ranks.
        let held = if has_cells { HeldBy::Owners { closes: vec![] } } else { HeldBy::Scan { closes: Arc::new([]) } };
        let per_cell = |verb: &str| {
            let keys = names(&reduction.keys).join(", ");
            Err(Error::unsupported(format!("{verb}: the result has one value per {keys}; use write_zarr")))
        };
        let (name, sink): (_, Box<dyn Sink>) = match (&output.sink, schema) {
            (SinkCall::Collect, None) => return per_cell("collect"),
            (SinkCall::WriteParquet { .. }, None) => return per_cell("write_parquet"),
            (SinkCall::Collect, Some(schema)) => ("collect".to_string(), Box::new(Collect::new(schema))),
            (SinkCall::WriteParquet { path }, Some(schema)) => {
                (path.clone(), Box::new(FileWriter::new(Path::new(path), schema)))
            }
            (SinkCall::WriteZarr { path }, _) => {
                let mut dimensions = self.source.schema().dimensions.clone();
                if !has_cells {
                    return Err(Error::invalid(format!(
                        "write_zarr: the result is a table and no array, because it is not grouped by the dimensions \
                         {}; use write_parquet",
                        dimensions.join(", ")
                    )));
                }
                self.check_corner().map_err(|e| e.at("write_zarr"))?;
                for (name, layout) in &reduction.keys {
                    if let KeyLayout::Cell { dimension } = layout {
                        dimensions[*dimension].clone_from(name);
                    }
                }
                let arrays: Vec<_> = reduction.aggregates.iter().map(|a| (a.name.clone(), a.result)).collect();
                let writer = GroupWriter::new(
                    Path::new(path),
                    &reduction.group_keys,
                    reduction.groups,
                    &reduction.grid,
                    &dimensions,
                    &arrays,
                );
                (path.clone(), Box::new(writer.map_err(|e| e.at("write_zarr"))?))
            }
        };
        Ok(PhysicalOutput { name, columns, reduction: Arc::new(reduction), held, sink })
    }

    /// Refuses a window that does not begin at the corner of a block. The chunks of an array begin at its first cell, so
    /// each would have to be glued from up to four blocks.
    fn check_corner(&self) -> Result<()> {
        // Only images have a window. The blocks of a Zarr array are its chunks, from its first cell on.
        let Some((first, block)) = self.window else { return Ok(()) };
        if first.iter().zip(block).all(|(first, block)| first % block == 0) {
            return Ok(());
        }
        let cells = self.source.grid().window();
        let nearest = |axis: usize| {
            let (at, size) = (first[axis], block[axis]);
            let near = (at + size / 2) / size * size;
            // A corner that the window does not reach may lie outside the image.
            if near < at + cells[axis] { near } else { at / size * size }
        };
        let ([row, column], [height, width], corner) = (first, block, [nearest(0), nearest(1)]);
        Err(Error::unsupported(format!(
            "the window begins at row {row}, column {column}, inside a block of {height} x {width} cells; the nearest \
             corner from which an array can be written is row {}, column {}. A table can be made from any window",
            corner[0], corner[1]
        )))
    }
}

/// The place of an expression among the columns of an output, which it is added to unless it is there.
fn place_of(columns: &mut Vec<Expr>, value: Expr) -> usize {
    columns.iter().position(|known| *known == value).unwrap_or_else(|| {
        columns.push(value);
        columns.len() - 1
    })
}
