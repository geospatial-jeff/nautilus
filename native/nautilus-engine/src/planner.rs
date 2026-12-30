//! Turns the user's plan into a physical one, or says why it cannot be run.
//!
//! Everything is decided from headers: nothing here reads a cell. The steps are those of [`plan`]: open the source,
//! trace the names back to it ([`names`]), choose a layout for every key, build the sinks, and order the splits
//! ([`order`]).
//!
//! The planner refuses what no stage can do. What a single crate cannot do, that crate says itself, while it is asked
//! for a type or a size here, and the message gets the verb in front. So there is one place that knows each rule, and
//! the refusal still comes before anything is read or created.
//!
//! In a run on several processes each of them plans by itself from the same document, and all must arrive at the
//! same splits, groups and layouts; [`deal::digest`](crate::deal::digest) is compared to make sure. So nothing here
//! may depend on the process that plans: not its threads, not a clock, not the order of a hash map. The one decision
//! that does depend on the threads is the order of the splits, which is why only the calling process takes it and the
//! others are given its leader ([`Part::Worker`]).

use std::convert::Infallible;
use std::marker::PhantomData;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{ArrayRef, UInt32Array};
use arrow::compute::take;
use nautilus_cog::Stack;
use nautilus_core::physical::{
    Aggregate, HeldBy, KeyLayout, OutputColumns, PhysicalOutput, PhysicalPlan, Place, ReductionSpec,
};
use nautilus_core::plan::{AggregateCall, Constant, Expr, Node, Output, Plan, SinkCall};
use nautilus_core::{BlockGrid, Chunk, Error, Fetch, Result, Sink, Source, Split, ValueType, Varies, Wanted};
use nautilus_operators::Collect;
use nautilus_parquet::{FileWriter, Files};
use nautilus_zarr::{Group, GroupWriter};

use crate::names::{self, Grouping, Meaning, Names};
use crate::order::{self, Leader};

/// The largest range of a key for which the state is an array indexed by it. Beyond, an array would be mostly empty.
const WIDEST_RANGE: i64 = 1 << 22;

/// How a process takes part in a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part<'a> {
    /// The only process.
    Alone,
    /// Process 0 of several. It plans the whole run as if it were alone, and [`deal::cut`](crate::deal::cut) then
    /// makes the plan that of its own part.
    Caller,
    /// Another process of several. It has no sinks, and it must order the splits as the calling process did.
    Worker {
        /// The leader that the calling process chose.
        leader: Leader,
    },
    /// Never made. No part borrows anything yet, and this keeps the lifetime that callers write.
    #[doc(hidden)]
    Borrowed(Infallible, PhantomData<&'a ()>),
}

/// A plan that can run, and what `explain` and [`deal::cut`](crate::deal::cut) have to know beside it.
#[derive(Debug)]
pub struct Planned {
    /// The plan.
    pub physical: PhysicalPlan,
    /// Who decided the order of its splits.
    pub leader: Leader,
    /// Blocks of the source's grid, which [`deal::cut`](crate::deal::cut) needs to set the closing ranks anew.
    pub blocks: u32,
}

/// Plans for this many instances of the scan. Reads headers through `fetch` and creates nothing.
///
/// The plan is that of the whole run, whatever `part` is. With [`Part::Worker`] the targets of the outputs are not
/// checked, because only process 0 writes them and the paths are those of its machine, and the splits are put into
/// the order of the given leader instead of the one that [`order::arrange`] would choose for these instances.
pub fn plan(
    plan: &Plan,
    constants: &[Constant],
    fetch: &dyn Fetch,
    instances: usize,
    part: Part<'_>,
) -> Result<Planned> {
    let Some(first) = plan.outputs.first() else { return Err(Error::invalid("a run needs an output")) };
    let node = &plan.nodes[names::source_of(plan, first.input)];
    if plan.outputs.iter().any(|output| plan.nodes[names::source_of(plan, output.input)] != *node) {
        return Err(Error::unsupported("one run with outputs from different inputs; run them one after the other"));
    }
    if !matches!(part, Part::Worker { .. }) {
        check_targets(plan)?;
    }
    let Opened { source, window, unused } = open(node, &names::used(plan), constants, fetch)?;
    let names = Names::new(plan, constants, &*source, unused);
    let planner = Planner { names, constants, source: &*source, window };
    let grid = Arc::new(source.grid().clone());

    let mut drafts = plan.outputs.iter().map(|output| planner.draft(output, &grid)).collect::<Result<Vec<_>>>()?;
    let mut read = vec![];
    for draft in &drafts {
        draft.columns.filter.iter().chain(&draft.columns.columns).for_each(|expr| names::columns(expr, &mut read));
    }
    // In the order of the source, which is that of the bytes in a file.
    let stored = source.schema().columns.iter().filter(|column| matches!(column.varies, Varies::Cells(_)));
    let used = stored.filter(|column| read.contains(&column.name.as_str()));
    let wanted = Wanted { columns: used.map(|column| column.name.clone()).collect() };

    let mut splits = source.splits(&wanted)?;
    drop_items_without_group(&mut splits, &mut drafts)?;
    let sent: u64 = drafts.iter().map(|draft| draft.sent_bytes).sum();
    for split in &mut splits {
        let cells: usize = split.blocks.iter().map(|&block| grid.shape(split.item, block).cells()).sum();
        split.decoded_bytes = cells as u64 * sent;
    }
    splits.sort_unstable_by_key(|split| (split.item, split.blocks[0]));
    let mut splits = order::join(splits, &grid);

    let outputs = plan.outputs.iter().zip(drafts).map(|(output, draft)| planner.output(output, draft));
    let mut outputs = outputs.collect::<Result<Vec<_>>>()?;
    let blocks = grid.blocks();
    let leader = if let Part::Worker { leader } = part {
        // The number comes from another process, and `order::sort` would panic on one that is no output.
        if let Leader::Output(at) = leader
            && at >= outputs.len()
        {
            return Err(Error::internal(format!(
                "the calling process orders the splits by output {at}, and the plan has {}",
                outputs.len()
            )));
        }
        order::sort(&mut splits, &outputs, leader);
        order::close(&splits, &mut outputs, blocks);
        leader
    } else {
        order::arrange(&mut splits, &mut outputs, blocks, instances)?
    };
    let state = nautilus_operators::state_costs(&outputs, &splits, instances)?;
    let encoders: u64 = outputs.iter().map(|output| output.sink.encoder_bytes()).sum();
    let fixed_bytes = (source.decoder_bytes(&wanted) + encoders) * instances as u64;
    drop(planner);
    let physical = PhysicalPlan { source, wanted, splits, outputs, instances, fixed_bytes, state, share: None };
    Ok(Planned { physical, leader, blocks })
}

/// A source, and what only the planner asks of one kind.
struct Opened {
    source: Arc<dyn Source>,
    /// The first cell of the window in the images, and the cells of a block that nothing cuts.
    window: Option<([u64; 2], [u64; 2])>,
    /// The names that the source has and its schema leaves out, because the plan does not use them.
    unused: Vec<String>,
}

fn open(node: &Node, used: &[String], constants: &[Constant], fetch: &dyn Fetch) -> Result<Opened> {
    let whole = |source: Arc<dyn Source>| Opened { source, window: None, unused: vec![] };
    Ok(match node {
        Node::ReadParquet { path } => whole(Arc::new(Files::open(fetch, path).map_err(|e| e.at("read_parquet"))?)),
        Node::ReadZarr { path, missing } => {
            let group = Group::open_for(fetch, path, used, *missing).map_err(|e| e.at("read_zarr"))?;
            let unused = group.names().iter().filter(|name| !used.contains(name)).cloned().collect();
            Opened { source: Arc::new(group), window: None, unused }
        }
        Node::ReadCog { items, bands, window, align_to } => {
            let Some(Constant::Table(items)) = constants.get(*items) else {
                return Err(Error::invalid(format!("read_cog: the constant {items} is no table")));
            };
            let stack = Stack::open(fetch, items, bands, *window, align_to).map_err(|e| e.at("read_cog"))?;
            let window = Some(([window.row, window.column], stack.tile()));
            Opened { source: Arc::new(stack), window, unused: vec![] }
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

/// Takes out the splits of items that no output has a group for, because a key is missing there.
fn drop_items_without_group(splits: &mut Vec<Split>, drafts: &mut [Draft]) -> Result<()> {
    let has_group = |draft: &Draft, item: u32| draft.group_of_item[item as usize] != KeyLayout::MISSING;
    splits.retain(|split| drafts.iter().any(|draft| has_group(draft, split.item)));
    let lacks = |draft: &&Draft| splits.iter().any(|split| !has_group(draft, split.item));
    if let Some(draft) = drafts.iter().find(lacks) {
        let keys: Vec<_> = draft.group_keys.iter().map(|(name, _)| name.as_str()).collect();
        return Err(Error::unsupported(format!(
            "group_by: a missing value in {}, for an item that another output of the run needs",
            keys.join(", ")
        )));
    }
    Ok(())
}

/// What is decided about an output before the splits are known.
struct Draft {
    columns: OutputColumns,
    group_of_item: Vec<u32>,
    group_keys: Vec<(String, ArrayRef)>,
    groups: u32,
    keys: Vec<(String, KeyLayout)>,
    aggregates: Vec<Aggregate>,
    /// The types of `columns`.
    types: Vec<ValueType>,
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
            types: results.iter().map(|column| column.value_type).collect(),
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
                let (low, high) = self.range(name, value, value_type)?;
                let width = high.checked_sub(low).filter(|width| *width < WIDEST_RANGE).ok_or_else(|| {
                    Error::unsupported(format!(
                        "the key {name} goes from {low} to {high}; a range of more than {WIDEST_RANGE} needs a hash \
                         table, which is not built yet"
                    ))
                })?;
                let column = place_of(columns, value.clone());
                Key::Within(KeyLayout::Range { column, low, len: width as u32 + 1, value_type })
            }
        })
    }

    /// The smallest and the largest value that a key can have: what the files say, or what its type can hold.
    fn range(&self, name: &str, value: &Expr, value_type: ValueType) -> Result<(i64, i64)> {
        let stored = if let Expr::Column(stored) = value { self.source.schema().column(stored) } else { None };
        if let Some(range) = stored.and_then(|column| column.range) {
            return Ok(range);
        }
        Ok(match value_type {
            ValueType::Bool => (0, 1),
            ValueType::Int8 => (i8::MIN.into(), i8::MAX.into()),
            ValueType::UInt8 => (0, u8::MAX.into()),
            ValueType::Int16 => (i16::MIN.into(), i16::MAX.into()),
            ValueType::UInt16 => (0, u16::MAX.into()),
            ValueType::Float32 | ValueType::Float64 => {
                let of = format!("the key {name} of type {}; a key per cell must be an integer", value_type.name());
                return Err(Error::unsupported(of));
            }
            _ => {
                let why = if stored.is_some() { "the files do not state its range" } else { "it is computed" };
                return Err(Error::unsupported(format!(
                    "the key {name} of type {}: {why}, and a key without a known range needs a hash table, which is \
                     not built yet",
                    value_type.name()
                )));
            }
        })
    }

    fn output(&self, output: &Output, draft: Draft) -> Result<PhysicalOutput> {
        let Draft { columns, group_of_item, group_keys, groups, keys, aggregates, types, grid, .. } = draft;
        let reduction = ReductionSpec {
            group_of_item: group_of_item.into(),
            group_keys,
            groups,
            keys,
            columns: types,
            aggregates,
            grid,
        };
        let names = |keys: &[(String, KeyLayout)]| keys.iter().map(|(name, _)| name.clone()).collect::<Vec<_>>();
        let has_cells = reduction.table_schema().is_none();
        let place = if has_cells { Place::Block(0) } else { Place::Whole };
        nautilus_reduce::state_bytes(&reduction, place)
            .map_err(|e| e.at(format!("group_by {}", names(&reduction.keys).join(", "))))?;
        // `order::close` fills in the closing ranks.
        let held = if has_cells { HeldBy::Owners { closes: vec![] } } else { HeldBy::Scan { closes: Arc::new([]) } };
        let per_cell = |verb: &str| {
            let keys = names(&reduction.keys).join(", ");
            Err(Error::unsupported(format!("{verb}: the result has one value per {keys}; use write_zarr")))
        };
        let (name, sink): (_, Box<dyn Sink>) = match &output.sink {
            SinkCall::Collect if has_cells => return per_cell("collect"),
            SinkCall::WriteParquet { .. } if has_cells => return per_cell("write_parquet"),
            SinkCall::Collect => ("collect".to_string(), Box::new(Collect::default())),
            SinkCall::WriteParquet { path } => (path.clone(), Box::new(FileWriter::new(Path::new(path)))),
            SinkCall::WriteZarr { path } => {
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
