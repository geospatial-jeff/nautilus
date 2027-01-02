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

use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, UInt32Array};
use arrow::compute::take;
use arrow::datatypes::{DataType, Field, Schema};
use nautilus_core::physical::{
    Aggregate, HashKeyPart, HeldBy, KeyLayout, OutputColumns, PhysicalOutput, PhysicalPlan, Place, PostColumn,
    PostTransform, ReductionSpec, StreamColumn, StreamOutput,
};
use nautilus_core::plan::{AggregateCall, BinaryOp, Constant, Expr, Node, Output, Plan, SinkCall};
use nautilus_core::{
    BlobWriter, BlockGrid, Chunk, Error, Fetch, Result, Sink, Source, Split, ValueType, Varies, Wanted,
};
use nautilus_geotiff::{GeoTiffWriter, Stack};
use nautilus_operators::Collect;
use nautilus_parquet::{FileWriter, Files, Summary};
use nautilus_zarr::{Coordinate, Group, GroupWriter, IcechunkOptions, IcechunkRef, VirtualContainer};

use crate::deal::{self, Deal, Part};
use crate::names::{self, Grouping, Meaning, Names, OutputSpec, SourceNode};
use crate::order::{self, Leader};

/// The largest range of a key for which the state is an array indexed by it. Fits `Int16`/`UInt16` (65,536 slots,
/// ~1–2 MiB L2/L3-resident); wider integer spans route to [`HashFold`]'s flat open-addressed `u64` table.
const WIDEST_RANGE: i64 = 1 << 16;

/// A plan that can run, and what `explain` has to know beside it.
#[derive(Debug)]
pub struct Planned {
    /// The plan.
    pub physical: PhysicalPlan,
    /// Who decided the order of its splits.
    pub leader: Leader,
    /// Worker peers (excluding process 0 and this process) that exchange merger states with this process.
    pub peer_neighbors: Vec<usize>,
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
    /// Bytes per cell that the scan sends on, for all outputs.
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
        let node = names::source_of(plan, first.input);
        if plan.outputs.iter().any(|output| names::source_of(plan, output.input) != node) {
            return Err(Error::unsupported("one run with outputs from different inputs; run them one after the other"));
        }
        let (used_names, needs_all) = names::used(plan);
        let has_zarr_sink = plan.outputs.iter().any(|o| matches!(o.sink, SinkCall::WriteZarr { .. }));
        let Opened { source, verb, unused, files } =
            open(&node, &used_names, needs_all, has_zarr_sink, constants, fetch, files)?;
        let names = Names::new(plan, constants, &*source, unused);
        let planner = Planner { names, source: &*source, writer: fetch.writer() };
        let grid = Arc::new(source.grid().clone());

        let drafts = plan.outputs.iter().map(|output| planner.draft(output, &grid)).collect::<Result<Vec<_>>>()?;
        let mut read = vec![];
        let mut read_extra = vec![];
        for draft in &drafts {
            let cols = draft.output_columns();
            cols.filter.iter().chain(&cols.columns).for_each(|expr| names::columns(expr, &mut read));
            draft.extra_columns(&mut read_extra);
        }
        // In the order of the source, which is that of the bytes in a file.
        let stored: Vec<_> =
            source.schema().columns.iter().filter(|column| matches!(column.varies, Varies::Cells)).collect();
        let mut wanted = Wanted {
            columns: stored
                .iter()
                .filter(|column| read.contains(&column.name.as_str()))
                .map(|column| column.name.clone())
                .collect(),
            extra: stored
                .iter()
                .filter(|column| read_extra.iter().any(|name| name == &column.name))
                .map(|column| column.name.clone())
                .collect(),
            filter: None,
        };
        let sent_bytes = drafts.iter().map(Draft::sent_bytes).sum();
        let outputs =
            plan.outputs.iter().zip(drafts).map(|(output, draft)| planner.output(output, draft, &wanted.extra));
        let outputs = outputs.collect::<Result<Vec<_>>>()?;
        wanted.filter = shared_pushdown_filter(&outputs, &wanted.columns);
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
        let state = nautilus_operators::state_costs(&outputs, &splits, instances)?;
        let encoders: u64 = outputs.iter().map(|output| output.sink.encoder_bytes()).sum();
        let fixed_bytes = (source.decoder_bytes(&wanted) + encoders) * instances as u64;
        let share = (deal.ranges.len() > 1).then(|| deal.share(&outputs, blocks, process));
        let peer_neighbors =
            if deal.ranges.len() > 1 { deal.peer_neighbors(&outputs, blocks, process) } else { vec![] };
        let source = Arc::from(source);
        let physical = PhysicalPlan { source, wanted, splits, outputs, instances, fixed_bytes, state, share };
        Ok(Planned { physical, leader, peer_neighbors })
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
    /// The names that the source has and its schema leaves out, because the plan does not use them.
    unused: Vec<String>,
    /// What the footers of Parquet files say.
    files: Option<Summary>,
}

/// `files` are given if the calling process has read the footers.
fn open(
    node: &SourceNode<'_>,
    used: &[String],
    needs_all: bool,
    has_zarr_sink: bool,
    constants: &[Constant],
    fetch: &dyn Fetch,
    files: Option<Summary>,
) -> Result<Opened> {
    Ok(match node {
        SourceNode::Parquet { path, paths } => {
            let verb = "read_parquet";
            let opened = match files {
                Some(files) => Files::open_with(fetch, path, files),
                None if !paths.is_empty() => Files::open_many(fetch, paths),
                None => Files::open(fetch, path),
            };
            let opened = opened.map_err(|e| e.at(verb))?;
            let files = Some(opened.summary().clone());
            Opened { source: Box::new(opened), verb, unused: vec![], files }
        }
        SourceNode::Zarr { path, missing } => {
            let verb = "read_zarr";
            let group = if needs_all {
                Group::open_all(fetch, path, *missing)
            } else if has_zarr_sink {
                Group::open_for_with_coords(fetch, path, used, *missing)
            } else {
                Group::open_for(fetch, path, used, *missing)
            }
            .map_err(|e| e.at(verb))?;
            let unused = if needs_all {
                vec![]
            } else {
                group.names().iter().filter(|name| !used.contains(name)).cloned().collect()
            };
            Opened { source: Box::new(group), verb, unused, files: None }
        }
        SourceNode::VirtualZarr { label, metadata, manifest, missing } => {
            let verb = "read_zarr";
            let Some(Constant::Table(manifest_table)) = constants.get(*manifest) else {
                return Err(Error::invalid(format!("read_zarr: the constant {manifest} is no manifest table")));
            };
            let effective_used: &[String] = if needs_all { &[] } else { used };
            let group = Group::open_virtual_manifest(
                fetch,
                label,
                metadata,
                manifest_table,
                effective_used,
                *missing,
                has_zarr_sink,
            )
            .map_err(|e| e.at(verb))?;
            let unused = if needs_all {
                vec![]
            } else {
                group.names().iter().filter(|name| !used.contains(name)).cloned().collect()
            };
            Opened { source: Box::new(group), verb, unused, files: None }
        }
        SourceNode::Icechunk { path, group, branch, tag, snapshot, virtual_containers, missing } => {
            let verb = "read_icechunk";
            let specified =
                usize::from(branch.is_some()) + usize::from(tag.is_some()) + usize::from(snapshot.is_some());
            if specified > 1 {
                return Err(Error::invalid("read_icechunk: specify at most one of branch, tag, or snapshot"));
            }
            let reference = if let Some(b) = branch {
                IcechunkRef::Branch(b.to_string())
            } else if let Some(t) = tag {
                IcechunkRef::Tag(t.to_string())
            } else if let Some(s) = snapshot {
                IcechunkRef::Snapshot(s.to_string())
            } else {
                IcechunkRef::default()
            };
            let options = IcechunkOptions {
                group_path: (*group).to_string(),
                reference,
                virtual_containers: virtual_containers
                    .iter()
                    .map(|c| VirtualContainer { url_prefix: c.url_prefix.clone(), name: c.name.clone() })
                    .collect(),
            };
            let effective_used: &[String] = if needs_all { &[] } else { used };
            let opened = Group::open_icechunk(fetch, path, &options, effective_used, *missing, has_zarr_sink)
                .map_err(|e| e.at(verb))?;
            let unused = if needs_all {
                vec![]
            } else {
                opened.names().iter().filter(|name| !used.contains(name)).cloned().collect()
            };
            Opened { source: Box::new(opened), verb, unused, files: None }
        }
        SourceNode::Geotiff { items, bands, window } => {
            let verb = "read_geotiff";
            let Some(Constant::Table(items)) = constants.get(*items) else {
                return Err(Error::invalid(format!("read_geotiff: the constant {items} is no table")));
            };
            let stack = Stack::open(fetch, items, bands, *window).map_err(|e| e.at(verb))?;
            Opened { source: Box::new(stack), verb, unused: vec![], files: None }
        }
    })
}

/// Returns a shared filter expression safe to push down into a row-oriented source (like Parquet).
///
/// Only pushes down when every output shares the exact same filter, no output depends on per-row position
/// (`Axis`, `Dimension`, or `Raster`), and every column referenced by the filter is in `wanted_columns`.
fn shared_pushdown_filter(outputs: &[PhysicalOutput], wanted_columns: &[String]) -> Option<Expr> {
    let first = outputs.first()?.columns.filter.as_ref()?;
    if !outputs.iter().all(|o| o.columns.filter.as_ref() == Some(first)) {
        return None;
    }
    if outputs.iter().any(output_uses_position) {
        return None;
    }
    let mut filter_cols = vec![];
    names::columns(first, &mut filter_cols);
    if filter_cols.is_empty() || !filter_cols.iter().all(|c| wanted_columns.iter().any(|w| w == c)) {
        return None;
    }
    Some(first.clone())
}

fn output_uses_position(output: &PhysicalOutput) -> bool {
    match &output.held {
        HeldBy::Stream(StreamOutput::Block { .. }) => return true,
        HeldBy::Stream(StreamOutput::Table { columns, .. })
            if columns.iter().any(|c| {
                matches!(c, StreamColumn::Axis { .. } | StreamColumn::Dimension { .. } | StreamColumn::Raster(_))
            }) =>
        {
            return true;
        }
        _ => {}
    }
    output.reduction.keys.iter().any(|(_, layout)| key_uses_position(layout))
}

fn key_uses_position(layout: &KeyLayout) -> bool {
    match layout {
        KeyLayout::Range { .. } => false,
        KeyLayout::Hash(part) => matches!(part, HashKeyPart::Axis { .. } | HashKeyPart::Raster(_)),
        _ => true,
    }
}

/// Refuses two outputs to one place. The second would replace the first, or fail at the end of the run.
fn check_targets(plan: &Plan) -> Result<()> {
    let target = |output: &Output| match &output.sink {
        SinkCall::Collect => None,
        SinkCall::WriteParquet { path } | SinkCall::WriteZarr { path, .. } | SinkCall::WriteGeotiff { path } => {
            if path.contains("://") {
                Some(Ok(path.trim_end_matches('/').to_string()))
            } else {
                Some(std::path::absolute(path).map(|p| p.to_string_lossy().into_owned()))
            }
        }
    };
    let targets = plan.outputs.iter().filter_map(target).collect::<std::io::Result<Vec<_>>>()?;
    match targets.iter().enumerate().find(|(at, path)| targets[..*at].contains(path)) {
        Some((_, path)) => Err(Error::invalid(format!("two outputs are written to {path}"))),
        None => Ok(()),
    }
}

/// Takes out the parts of items that no output has a group for, because a key is missing there.
fn drop_items_without_group(parts: &mut Vec<Split>, outputs: &[PhysicalOutput]) -> Result<()> {
    let grouped: Vec<_> = outputs.iter().filter(|output| !matches!(output.held, HeldBy::Stream(_))).collect();
    if grouped.is_empty() {
        return Ok(());
    }
    let has_group =
        |output: &&PhysicalOutput, item: u32| output.reduction.group_of_item[item as usize] != KeyLayout::MISSING;
    if grouped.len() == outputs.len() {
        parts.retain(|part| grouped.iter().any(|output| has_group(output, part.item)));
    }
    let lacks = |output: &&&PhysicalOutput| parts.iter().any(|part| !has_group(output, part.item));
    if let Some(output) = grouped.iter().find(lacks) {
        let keys: Vec<_> = output.reduction.group_keys.iter().map(|(name, _)| name.as_str()).collect();
        return Err(Error::unsupported(format!(
            "group_by: a missing value in {}, for an item that another output of the run needs",
            keys.join(", ")
        )));
    }
    Ok(())
}

/// What is decided about a grouped output before the splits are known.
struct GroupedDraft<'a> {
    columns: OutputColumns,
    group_of_item: Vec<u32>,
    group_keys: Vec<(String, ArrayRef)>,
    groups: u32,
    keys: Vec<(String, KeyLayout)>,
    /// Maps position in `keys` to source column name for `KeyLayout::Hash(HashKeyPart::Extra { .. })`.
    extra_keys: Vec<(usize, String)>,
    aggregates: Vec<Aggregate>,
    /// The types of `columns`.
    types: Vec<ValueType>,
    grid: Arc<BlockGrid>,
    /// Whether rows with missing keys are skipped.
    drop_nulls: bool,
    /// Bytes per cell that go to the owners; 0 if the scan holds the state.
    sent_bytes: u64,
    /// Trailing `Filter` / `Select` nodes applied after `group_by`.
    trailing: Vec<&'a Node>,
}

/// What is decided about an ungrouped streaming output before the splits are known.
struct UngroupedDraft {
    columns: OutputColumns,
    /// Output columns in order: `(name, meaning)`.
    selected: Vec<(String, Meaning)>,
    /// Types of `columns.columns`, matching `nautilus_expr::result_columns`.
    types: Vec<ValueType>,
    /// Whether each column in `columns.columns` can have missing cells.
    missing: Vec<bool>,
    grid: Arc<BlockGrid>,
}

enum Draft<'a> {
    Grouped(GroupedDraft<'a>),
    Ungrouped(UngroupedDraft),
}

impl Draft<'_> {
    fn output_columns(&self) -> &OutputColumns {
        match self {
            Draft::Grouped(d) => &d.columns,
            Draft::Ungrouped(d) => &d.columns,
        }
    }

    fn sent_bytes(&self) -> u64 {
        match self {
            Draft::Grouped(d) => d.sent_bytes,
            Draft::Ungrouped(_) => 0,
        }
    }

    fn extra_columns(&self, out: &mut Vec<String>) {
        match self {
            Draft::Grouped(d) => out.extend(d.extra_keys.iter().map(|(_, name)| name.clone())),
            Draft::Ungrouped(d) => {
                for (_, meaning) in &d.selected {
                    if let Meaning::Extra { name, .. } = meaning {
                        out.push(name.clone());
                    }
                }
            }
        }
    }
}

/// A key once it is known along what it changes.
enum Key {
    /// Its value for each item.
    Item(ArrayRef),
    Within(KeyLayout),
}

struct Planner<'a> {
    names: Names<'a>,
    source: &'a dyn Source,
    writer: Arc<dyn BlobWriter>,
}

impl<'a> Planner<'a> {
    fn draft(&self, output: &Output, grid: &Arc<BlockGrid>) -> Result<Draft<'a>> {
        match self.names.output(output.input)? {
            OutputSpec::Grouped { grouping, trailing } => self.draft_grouped(grouping, trailing, grid),
            OutputSpec::Ungrouped { filter, columns } => self.draft_ungrouped(output, filter, columns, grid),
        }
    }

    fn draft_grouped(
        &self,
        grouping: Grouping<'a>,
        trailing: Vec<&'a Node>,
        grid: &Arc<BlockGrid>,
    ) -> Result<Draft<'a>> {
        let Grouping { filter, keys, aggregates, drop_nulls } = grouping;
        let mut columns = OutputColumns { filter, columns: vec![] };
        let (mut of_items, mut within, mut extra_keys) = (vec![], vec![], vec![]);
        for (name, meaning) in keys {
            match self.key(name, &meaning, &mut columns.columns).map_err(|e| e.at("group_by"))? {
                Key::Item(values) => of_items.push((name.to_string(), values)),
                Key::Within(layout) => {
                    if let Meaning::Extra { name: src_name, .. } = &meaning {
                        extra_keys.push((within.len(), src_name.clone()));
                    }
                    within.push((name.to_string(), layout));
                }
            }
        }
        self.join_axes(&mut within);
        let is_cell = |layout: &KeyLayout| matches!(layout, KeyLayout::Cell { .. });
        let has_cells = within.iter().any(|(_, layout)| is_cell(layout));
        if has_cells {
            // The array that is written has the dimensions in the order of the input, whatever the order of the keys.
            within.sort_by_key(|(_, layout)| if let KeyLayout::Cell { dimension } = layout { *dimension } else { 0 });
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
        // For a 0-item source with no item keys, keep 1 empty group so the reduction layout is well-formed.
        let group_count = if of_items.is_empty() && groups.count == 0 { 1 } else { groups.count };
        let sent: Vec<_> = results.iter().map(|column| (column.value_type, column.missing)).collect();
        Ok(Draft::Grouped(GroupedDraft {
            sent_bytes: if has_cells { Chunk::bytes_per_cell(&sent, columns.filter.is_some()) } else { 0 },
            columns,
            group_of_item: groups.of_row,
            group_keys: groups.keys,
            groups: group_count,
            keys: within,
            extra_keys,
            aggregates,
            types: results.iter().map(|column| column.value_type).collect(),
            grid: grid.clone(),
            drop_nulls,
            trailing,
        }))
    }

    fn draft_ungrouped(
        &self,
        output: &Output,
        filter: Option<Expr>,
        selected: Vec<(String, Meaning)>,
        grid: &Arc<BlockGrid>,
    ) -> Result<Draft<'a>> {
        let mut exprs = OutputColumns { filter, columns: vec![] };
        let mut kept = Vec::with_capacity(selected.len());
        let is_array_sink = matches!(output.sink, SinkCall::WriteZarr { .. } | SinkCall::WriteGeotiff { .. });
        for (name, meaning) in selected {
            match &meaning {
                Meaning::Cells(_) => {
                    let expr = self.names.cells_of(&name, &meaning)?;
                    place_of(&mut exprs.columns, expr);
                    kept.push((name, meaning));
                }
                Meaning::Extra { .. } => {
                    if is_array_sink {
                        return Err(Error::unsupported(format!(
                            "write_zarr: {name} is not a numeric per-cell array; use write_parquet"
                        )));
                    }
                    kept.push((name, meaning));
                }
                Meaning::Item(_) | Meaning::Axis { .. } | Meaning::Dimension(_) | Meaning::Raster(_) => {
                    // For ungrouped array outputs, skip implicit dimension/coordinate columns from `of_source`.
                    if !is_array_sink {
                        kept.push((name, meaning));
                    }
                }
            }
        }
        if kept.is_empty() {
            return Err(Error::invalid("output has no columns to write"));
        }
        let results = self.names.results(&exprs)?;
        Ok(Draft::Ungrouped(UngroupedDraft {
            columns: exprs,
            selected: kept,
            types: results.iter().map(|c| c.value_type).collect(),
            missing: results.iter().map(|c| c.missing).collect(),
            grid: grid.clone(),
        }))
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
        let grid = self.source.grid();
        Ok(match meaning {
            Meaning::Raster(labels) => Key::Within(KeyLayout::Raster(labels.clone())),
            Meaning::Dimension(dimension) if Some(*dimension) == grid.item_axis => {
                return Err(Error::unsupported(format!(
                    "{name}: the input is read along this dimension and has no column with its places"
                )));
            }
            Meaning::Dimension(dimension) => Key::Within(KeyLayout::Cell { dimension: *dimension }),
            Meaning::Item(values) => Key::Item(values.clone()),
            Meaning::Axis { dimension, values } => {
                let dimension = *dimension;
                let groups = order::groups(&[(name.to_string(), values.clone())], values.len())?;
                if Some(dimension) == grid.item_axis {
                    let starts: Vec<_> = grid.axes[dimension].starts.iter().map(|&start| start as usize).collect();
                    let is_constant = |item: &[usize]| {
                        groups.of_row[item[0]..item[1]].windows(2).all(|places| places[0] == places[1])
                    };
                    if starts.windows(2).all(is_constant) {
                        let firsts = starts[..starts.len() - 1].iter().map(|&start| start as u32);
                        return Ok(Key::Item(take(values, &UInt32Array::from_iter_values(firsts), None)?));
                    }
                }
                let mut keys = groups.keys;
                let values = keys.remove(0).1;
                Key::Within(KeyLayout::Axis { dimension, group: groups.of_row.into(), values })
            }
            Meaning::Extra { data_type, .. } => {
                // `index` is patched in `output_grouped` once `wanted.extra` is finalized.
                Key::Within(KeyLayout::Hash(HashKeyPart::Extra { index: 0, data_type: data_type.clone() }))
            }
            Meaning::Cells(value) => {
                let read = OutputColumns { filter: None, columns: vec![value.clone()] };
                let value_type = self.names.results(&read)?[0].value_type;
                if matches!(value_type, ValueType::Float32 | ValueType::Float64) {
                    let of = format!("the key {name} of type {}; a key per cell must be an integer", value_type.name());
                    return Err(Error::unsupported(of));
                }
                let column = place_of(columns, value.clone());
                if let Some((low, high)) = self.range(value, value_type)
                    && let Some(width) = high.checked_sub(low).filter(|width| *width < WIDEST_RANGE)
                {
                    Key::Within(KeyLayout::Range { column, low, len: width as u32 + 1, value_type })
                } else {
                    Key::Within(KeyLayout::Hash(HashKeyPart::Cell { column, value_type }))
                }
            }
        })
    }

    /// The smallest and the largest value that a key can have, if known from file statistics or its small integer type.
    fn range(&self, value: &Expr, value_type: ValueType) -> Option<(i64, i64)> {
        let stored = if let Expr::Column(stored) = value { self.source.schema().column(stored) } else { None };
        if let Some(range) = stored.and_then(|column| column.range) {
            return Some(range);
        }
        match value_type {
            ValueType::Bool => Some((0, 1)),
            ValueType::Int8 => Some((i8::MIN.into(), i8::MAX.into())),
            ValueType::UInt8 => Some((0, u8::MAX.into())),
            ValueType::Int16 => Some((i16::MIN.into(), i16::MAX.into())),
            ValueType::UInt16 => Some((0, u16::MAX.into())),
            _ => None,
        }
    }

    fn output(&self, output: &Output, draft: Draft<'a>, wanted_extra: &[String]) -> Result<PhysicalOutput> {
        match draft {
            Draft::Grouped(draft) => self.output_grouped(output, draft, wanted_extra),
            Draft::Ungrouped(draft) => self.output_ungrouped(output, draft, wanted_extra),
        }
    }

    fn output_grouped(
        &self,
        output: &Output,
        draft: GroupedDraft<'a>,
        wanted_extra: &[String],
    ) -> Result<PhysicalOutput> {
        let GroupedDraft {
            columns,
            group_of_item,
            group_keys,
            groups,
            mut keys,
            extra_keys,
            aggregates,
            types,
            grid,
            drop_nulls,
            trailing,
            ..
        } = draft;
        for (pos, src_name) in extra_keys {
            let index = wanted_extra
                .iter()
                .position(|n| n == &src_name)
                .ok_or_else(|| Error::internal(format!("missing extra column {src_name}")))?;
            if let KeyLayout::Hash(HashKeyPart::Extra { index: slot, .. }) = &mut keys[pos].1 {
                *slot = index;
            }
        }
        let reduction = ReductionSpec {
            group_of_item: group_of_item.into(),
            group_keys,
            groups,
            keys,
            columns: types,
            aggregates,
            grid,
            drop_nulls,
        };
        let names = |keys: &[(String, KeyLayout)]| keys.iter().map(|(name, _)| name.clone()).collect::<Vec<_>>();
        let has_cells = reduction.table_schema().is_none();
        let place = if has_cells { Place::Block(0) } else { Place::Whole };
        nautilus_reduce::state_bytes(&reduction, place)
            .map_err(|e| e.at(format!("group_by {}", names(&reduction.keys).join(", "))))?;
        let (post, zarr_arrays) = if trailing.is_empty() {
            let arrays: Vec<_> = reduction.aggregates.iter().map(|a| (a.name.clone(), a.result)).collect();
            (None, arrays)
        } else {
            let (post, arrays) = build_post(&trailing, &reduction, has_cells)?;
            (Some(Arc::new(post)), arrays)
        };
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
            SinkCall::WriteParquet { path } => (path.clone(), Box::new(FileWriter::new(path, self.writer.clone()))),
            SinkCall::WriteZarr { path, shard_shape } => {
                let mut dimensions = self.source.schema().dimensions.clone();
                if !has_cells {
                    return Err(Error::invalid(format!(
                        "write_zarr: the result is a table and no array, because it is not grouped by the dimensions \
                         {}; use write_parquet",
                        dimensions.join(", ")
                    )));
                }
                if zarr_arrays.is_empty() {
                    return Err(Error::invalid("write_zarr: no array columns remain after select"));
                }
                for (name, layout) in &reduction.keys {
                    if let KeyLayout::Cell { dimension } = layout {
                        dimensions[*dimension].clone_from(name);
                    }
                }
                let coords = self.zarr_coordinates(&reduction.grid, &dimensions, false);
                let writer = GroupWriter::new(
                    path,
                    self.writer.clone(),
                    &reduction.group_keys,
                    reduction.groups,
                    &reduction.grid,
                    &dimensions,
                    &zarr_arrays,
                )
                .map_err(|e| e.at("write_zarr"))?
                .with_coordinates(coords)
                .with_spatial_ref(self.source.spatial_ref())
                .with_chunk_shape(self.source.preferred_chunk_shape())
                .with_shard_shape(shard_shape.clone())
                .map_err(|e| e.at("write_zarr"))?;
                (path.clone(), Box::new(writer))
            }
            SinkCall::WriteGeotiff { path } => {
                let dimensions = &self.source.schema().dimensions;
                if !has_cells {
                    return Err(Error::invalid(format!(
                        "write_geotiff: the result is a table and no 2-D array, because it is not grouped by {}; use \
                         write_parquet",
                        dimensions.join(", ")
                    )));
                }
                if reduction.groups > 1 {
                    return Err(Error::unsupported(format!(
                        "write_geotiff: the result has {} groups (3-D array); filter to one group or use write_zarr",
                        reduction.groups
                    )));
                }
                if zarr_arrays.is_empty() {
                    return Err(Error::invalid("write_geotiff: no band columns remain after select"));
                }
                let writer = GeoTiffWriter::new(
                    path,
                    self.writer.clone(),
                    &reduction.grid,
                    &zarr_arrays,
                    self.source.spatial_ref(),
                )
                .map_err(|e| e.at("write_geotiff"))?;
                (path.clone(), Box::new(writer))
            }
        };
        Ok(PhysicalOutput { name, columns, reduction: Arc::new(reduction), held, post, sink })
    }

    fn output_ungrouped(
        &self,
        output: &Output,
        draft: UngroupedDraft,
        wanted_extra: &[String],
    ) -> Result<PhysicalOutput> {
        let UngroupedDraft { columns, selected, types, missing, grid } = draft;
        let items = self.source.schema().items;
        let empty_reduction = Arc::new(ReductionSpec {
            group_of_item: vec![0; items].into(),
            group_keys: vec![],
            groups: 0,
            columns: types.clone(),
            keys: vec![],
            aggregates: vec![],
            grid: grid.clone(),
            drop_nulls: true,
        });
        match &output.sink {
            SinkCall::Collect | SinkCall::WriteParquet { .. } => {
                let mut fields = Vec::with_capacity(selected.len());
                let mut stream_cols = Vec::with_capacity(selected.len());
                for (name, meaning) in selected {
                    match meaning {
                        Meaning::Cells(expr) => {
                            let idx = columns
                                .columns
                                .iter()
                                .position(|e| e == &expr)
                                .ok_or_else(|| Error::internal(format!("missing expression for {name}")))?;
                            fields.push(Field::new(name, types[idx].arrow(), missing[idx]));
                            stream_cols.push(StreamColumn::Cell { index: idx, value_type: types[idx] });
                        }
                        Meaning::Extra { name: src_name, data_type } => {
                            let index = wanted_extra
                                .iter()
                                .position(|n| n == &src_name)
                                .ok_or_else(|| Error::internal(format!("missing extra column {src_name}")))?;
                            let nullable = self.source.schema().column(&src_name).is_none_or(|c| c.missing);
                            fields.push(Field::new(name, data_type, nullable));
                            stream_cols.push(StreamColumn::Extra { index });
                        }
                        Meaning::Item(values) => {
                            fields.push(Field::new(name, values.data_type().clone(), true));
                            stream_cols.push(StreamColumn::Item { values });
                        }
                        Meaning::Axis { dimension, values } => {
                            fields.push(Field::new(name, values.data_type().clone(), true));
                            stream_cols.push(StreamColumn::Axis { dimension, values });
                        }
                        Meaning::Dimension(dimension) => {
                            fields.push(Field::new(name, DataType::Int64, false));
                            stream_cols.push(StreamColumn::Dimension { dimension });
                        }
                        Meaning::Raster(labels) => {
                            fields.push(Field::new(name, labels.values.data_type().clone(), true));
                            stream_cols.push(StreamColumn::Raster(labels));
                        }
                    }
                }
                let schema = Arc::new(Schema::new(fields));
                let held = HeldBy::Stream(StreamOutput::Table { schema, columns: stream_cols, grid });
                let (name, sink): (_, Box<dyn Sink>) = match &output.sink {
                    SinkCall::Collect => ("collect".to_string(), Box::new(Collect::default())),
                    SinkCall::WriteParquet { path } => {
                        (path.clone(), Box::new(FileWriter::new(path, self.writer.clone())))
                    }
                    SinkCall::WriteZarr { .. } | SinkCall::WriteGeotiff { .. } => unreachable!(),
                };
                Ok(PhysicalOutput { name, columns, reduction: empty_reduction, held, post: None, sink })
            }
            SinkCall::WriteZarr { path, shard_shape } => {
                if self.source.schema().dimensions.len() < 2 {
                    return Err(Error::invalid(
                        "write_zarr: the input is a 1D table and no multi-dimensional array; use write_parquet",
                    ));
                }
                let flat_grid = Arc::new(BlockGrid { axes: grid.axes.clone(), item_axis: None });
                let dimensions = self.source.schema().dimensions.clone();
                let mut arrays = Vec::with_capacity(selected.len());
                let mut out_types = Vec::with_capacity(selected.len());
                let mut out_exprs = Vec::with_capacity(selected.len());
                for (name, meaning) in selected {
                    let Meaning::Cells(expr) = meaning else {
                        return Err(Error::unsupported(format!(
                            "write_zarr: {name} is not a per-cell array; only per-cell columns can be written to Zarr"
                        )));
                    };
                    let idx = columns
                        .columns
                        .iter()
                        .position(|e| e == &expr)
                        .ok_or_else(|| Error::internal(format!("missing expression for {name}")))?;
                    arrays.push((name, types[idx]));
                    out_types.push(types[idx]);
                    out_exprs.push(expr);
                }
                let coords = self.zarr_coordinates(&flat_grid, &dimensions, true);
                let writer = GroupWriter::new(path, self.writer.clone(), &[], 1, &flat_grid, &dimensions, &arrays)
                    .map_err(|e| e.at("write_zarr"))?
                    .with_coordinates(coords)
                    .with_spatial_ref(self.source.spatial_ref())
                    .with_chunk_shape(self.source.preferred_chunk_shape())
                    .with_shard_shape(shard_shape.clone())
                    .map_err(|e| e.at("write_zarr"))?;
                let out_columns = OutputColumns { filter: columns.filter, columns: out_exprs };
                let held = HeldBy::Stream(StreamOutput::Block { grid, types: out_types });
                Ok(PhysicalOutput {
                    name: path.clone(),
                    columns: out_columns,
                    reduction: empty_reduction,
                    held,
                    post: None,
                    sink: Box::new(writer),
                })
            }
            SinkCall::WriteGeotiff { path } => {
                if self.source.schema().dimensions.len() < 2 {
                    return Err(Error::invalid(
                        "write_geotiff: the input is a 1D table and no 2-D image; use write_parquet",
                    ));
                }
                if self.source.schema().items > 1 {
                    return Err(Error::unsupported(format!(
                        "write_geotiff: the input has {} items; aggregate with group_by('y', 'x') or use write_zarr",
                        self.source.schema().items
                    )));
                }
                let mut arrays = Vec::with_capacity(selected.len());
                let mut out_types = Vec::with_capacity(selected.len());
                let mut out_exprs = Vec::with_capacity(selected.len());
                for (name, meaning) in selected {
                    let Meaning::Cells(expr) = meaning else {
                        return Err(Error::unsupported(format!(
                            "write_geotiff: {name} is not a per-cell band; only per-cell columns can be written to \
                             GeoTIFF"
                        )));
                    };
                    let idx = columns
                        .columns
                        .iter()
                        .position(|e| e == &expr)
                        .ok_or_else(|| Error::internal(format!("missing expression for {name}")))?;
                    arrays.push((name, types[idx]));
                    out_types.push(types[idx]);
                    out_exprs.push(expr);
                }
                let writer = GeoTiffWriter::new(path, self.writer.clone(), &grid, &arrays, self.source.spatial_ref())
                    .map_err(|e| e.at("write_geotiff"))?;
                let out_columns = OutputColumns { filter: columns.filter, columns: out_exprs };
                let held = HeldBy::Stream(StreamOutput::Block { grid, types: out_types });
                Ok(PhysicalOutput {
                    name: path.clone(),
                    columns: out_columns,
                    reduction: empty_reduction,
                    held,
                    post: None,
                    sink: Box::new(writer),
                })
            }
        }
    }

    /// Builds 1-D coordinate arrays to write alongside a Zarr output: preserves source `Varies::Axis` coordinates,
    /// and derives pixel-center `y`/`x` coordinates from north-up `SpatialRef` when no axis coordinates exist.
    fn zarr_coordinates(&self, grid: &BlockGrid, dimensions: &[String], include_item_axis: bool) -> Vec<Coordinate> {
        let mut coords = vec![];
        let mut covered = vec![false; dimensions.len()];
        for col in &self.source.schema().columns {
            if let Varies::Axis { dimension, values } = &col.varies {
                if !include_item_axis && grid.item_axis == Some(*dimension) {
                    continue;
                }
                if *dimension < dimensions.len() && !covered[*dimension] {
                    covered[*dimension] = true;
                    coords.push(Coordinate {
                        name: dimensions[*dimension].clone(),
                        values: values.clone(),
                        attributes: serde_json::Map::new(),
                    });
                }
            }
        }
        if let Some(sp) = self.source.spatial_ref() {
            let [a, b, c, d, e, f] = sp.transform;
            let result_dims: Vec<usize> =
                (0..dimensions.len()).filter(|&at| include_item_axis || grid.item_axis != Some(at)).collect();
            if b == 0.0 && d == 0.0 && result_dims.len() >= 2 {
                let y_dim = result_dims[result_dims.len() - 2];
                let x_dim = result_dims[result_dims.len() - 1];
                if !covered[y_dim] {
                    let h = *grid.axes[y_dim].starts.last().unwrap_or(&0);
                    let ys: Vec<f64> = (0..h).map(|r| f + (r as f64 + 0.5) * e).collect();
                    let mut attrs = serde_json::Map::new();
                    attrs.insert("axis".into(), serde_json::json!("Y"));
                    coords.push(Coordinate {
                        name: dimensions[y_dim].clone(),
                        values: Arc::new(Float64Array::from(ys)),
                        attributes: attrs,
                    });
                }
                if !covered[x_dim] {
                    let w = *grid.axes[x_dim].starts.last().unwrap_or(&0);
                    let xs: Vec<f64> = (0..w).map(|col| c + (col as f64 + 0.5) * a).collect();
                    let mut attrs = serde_json::Map::new();
                    attrs.insert("axis".into(), serde_json::json!("X"));
                    coords.push(Coordinate {
                        name: dimensions[x_dim].clone(),
                        values: Arc::new(Float64Array::from(xs)),
                        attributes: attrs,
                    });
                }
            }
        }
        coords
    }
}

/// Meaning of a column inside a post-aggregation scope (after `group_by().agg()`).
#[derive(Clone)]
enum PostMeaning {
    /// Expression over numeric/bool columns of the `group_by` output.
    Numeric(Expr),
    /// Non-numeric key column (e.g. `Utf8`) from a table `group_by`, identified by its index in the input `RecordBatch`.
    PassThrough(usize, Arc<Field>),
    /// Group key / dimension axis on a per-cell Zarr `group_by` (cannot be used in arithmetic; skipped when building
    /// Zarr output arrays).
    AxisKey,
}

/// Compiles trailing `Filter` / `Select` nodes on top of a `group_by` into a [`PostTransform`], and returns the output
/// Zarr array specs `(name, ValueType)` when `is_block` is true.
fn build_post(
    trailing: &[&Node],
    reduction: &ReductionSpec,
    is_block: bool,
) -> Result<(PostTransform, Vec<(String, ValueType)>)> {
    let mut inputs: Vec<(String, ValueType, usize)> = vec![];
    let mut input_missing: Vec<bool> = vec![];
    let mut scope: Vec<(String, PostMeaning)> = vec![];

    if is_block {
        for (name, _) in &reduction.group_keys {
            scope.push((name.clone(), PostMeaning::AxisKey));
        }
        for (name, _) in &reduction.keys {
            scope.push((name.clone(), PostMeaning::AxisKey));
        }
        for (idx, agg) in reduction.aggregates.iter().enumerate() {
            inputs.push((agg.name.clone(), agg.result, idx));
            input_missing.push(agg.function != nautilus_core::physical::Function::Count);
            scope.push((agg.name.clone(), PostMeaning::Numeric(Expr::column(&agg.name))));
        }
    } else {
        let in_schema = reduction.table_schema().ok_or_else(|| Error::internal("expected table schema"))?;
        for (idx, field) in in_schema.fields().iter().enumerate() {
            let name = field.name().clone();
            if let Some(vt) = ValueType::from_arrow(field.data_type()) {
                inputs.push((name.clone(), vt, idx));
                input_missing.push(field.is_nullable());
                scope.push((name.clone(), PostMeaning::Numeric(Expr::column(&name))));
            } else {
                scope.push((name, PostMeaning::PassThrough(idx, field.clone())));
            }
        }
    }

    let expr_cols: Vec<(String, ValueType)> = inputs.iter().map(|(n, vt, _)| (n.clone(), *vt)).collect();
    let find = |scope: &[(String, PostMeaning)], name: &str, verb: &str| -> Result<PostMeaning> {
        scope.iter().find(|(n, _)| n == name).map(|(_, m)| m.clone()).ok_or_else(|| {
            let names: Vec<_> = scope.iter().map(|(n, _)| n.as_str()).collect();
            Error::invalid(format!("{verb}: there is no column {name}; the columns are {}", names.join(", ")))
        })
    };
    fn rewrite(scope: &[(String, PostMeaning)], expr: &Expr, verb: &str) -> Result<Expr> {
        let inner = |e: &Expr| rewrite(scope, e, verb).map(Box::new);
        Ok(match expr {
            Expr::Column(name) => {
                let found = scope.iter().find(|(n, _)| n == name).map(|(_, m)| m).ok_or_else(|| {
                    let names: Vec<_> = scope.iter().map(|(n, _)| n.as_str()).collect();
                    Error::invalid(format!("{verb}: there is no column {name}; the columns are {}", names.join(", ")))
                })?;
                match found {
                    PostMeaning::Numeric(e) => e.clone(),
                    PostMeaning::PassThrough(_, field) => {
                        return Err(Error::unsupported(format!(
                            "{verb}: the column {} of type {}; expressions compute with numbers and bools",
                            field.name(),
                            field.data_type()
                        )));
                    }
                    PostMeaning::AxisKey => {
                        return Err(Error::unsupported(format!(
                            "{verb}: {name} is a Zarr group key or dimension and cannot be used in an expression"
                        )));
                    }
                }
            }
            Expr::Literal(lit) => Expr::Literal(*lit),
            Expr::Cast { value, to } => Expr::Cast { value: inner(value)?, to: *to },
            Expr::Unary { op, value } => Expr::Unary { op: *op, value: inner(value)? },
            Expr::Binary { op, left, right } => Expr::Binary { op: *op, left: inner(left)?, right: inner(right)? },
            Expr::When { condition, then, otherwise } => {
                Expr::When { condition: inner(condition)?, then: inner(then)?, otherwise: inner(otherwise)? }
            }
            Expr::Not(value) => Expr::Not(inner(value)?),
            Expr::IsIn { value, values } => Expr::IsIn { value: inner(value)?, values: values.clone() },
        })
    }

    let mut filter: Option<Expr> = None;
    for node in trailing {
        match node {
            Node::Filter { condition, .. } => {
                let cond = rewrite(&scope, condition, "filter")?;
                let alone = OutputColumns { filter: Some(cond.clone()), columns: vec![] };
                nautilus_expr::result_columns(&expr_cols, &input_missing, &alone).map_err(|e| e.at("filter"))?;
                filter = Some(match filter {
                    None => cond,
                    Some(prev) => Expr::binary(BinaryOp::And, prev, cond),
                });
            }
            Node::Select { columns, rasters, keep_existing, drop, .. } => {
                if !rasters.is_empty() {
                    return Err(Error::unsupported("select: attaching a raster after group_by is not supported"));
                }
                let mut added = Vec::with_capacity(columns.len());
                for col in columns {
                    let meaning = match &col.value {
                        Expr::Column(name) => find(&scope, name, "select")?,
                        value => {
                            let rewritten = rewrite(&scope, value, "select")?;
                            let alone = OutputColumns { filter: None, columns: vec![rewritten.clone()] };
                            nautilus_expr::result_columns(&expr_cols, &input_missing, &alone)
                                .map_err(|e| e.at(format!("select: {}", col.name)))?;
                            PostMeaning::Numeric(rewritten)
                        }
                    };
                    added.push((col.name.clone(), meaning));
                }
                if let Some(dup) = names::twice(added.iter().map(|(n, _)| n)) {
                    return Err(Error::invalid(format!("select: two columns {dup}")));
                }
                if *keep_existing {
                    for name in drop {
                        find(&scope, name, "select")?;
                    }
                    let mut next = Vec::with_capacity(scope.len() + added.len());
                    for (name, meaning) in scope {
                        if drop.contains(&name) {
                            continue;
                        }
                        if let Some(pos) = added.iter().position(|(n, _)| n == &name) {
                            next.push(added.remove(pos));
                        } else {
                            next.push((name, meaning));
                        }
                    }
                    next.extend(added);
                    scope = next;
                } else {
                    scope = added;
                }
            }
            _ => return Err(Error::internal("unexpected node in post-aggregation transform")),
        }
    }

    let mut expressions = OutputColumns { filter, columns: vec![] };
    let mut post_cols = vec![];
    let mut out_fields = vec![];
    let mut zarr_arrays = vec![];

    // Pre-collect computed expressions so we can resolve their types/nullability in one pass.
    let mut expr_for_col: Vec<Option<usize>> = Vec::with_capacity(scope.len());
    for (_, meaning) in &scope {
        match meaning {
            PostMeaning::Numeric(expr) => {
                // Direct pass-through of an existing input column? Still route through expr if filter is set on blocks,
                // or keep as `Input(idx)` for tables when it's a bare column reference!
                if !is_block
                    && let Expr::Column(name) = expr
                    && let Some((_, _, idx)) = inputs.iter().find(|(n, _, _)| n == name)
                {
                    let _ = idx;
                    expr_for_col.push(None);
                } else {
                    expr_for_col.push(Some(place_of(&mut expressions.columns, expr.clone())));
                }
            }
            PostMeaning::PassThrough(_, _) | PostMeaning::AxisKey => expr_for_col.push(None),
        }
    }
    let computed_meta = nautilus_expr::result_columns(&expr_cols, &input_missing, &expressions)?;

    for ((name, meaning), expr_idx) in scope.into_iter().zip(expr_for_col) {
        match (meaning, expr_idx) {
            (PostMeaning::AxisKey, _) => {}
            (PostMeaning::PassThrough(idx, field), _) => {
                out_fields.push(Field::new(name, field.data_type().clone(), field.is_nullable()));
                post_cols.push(PostColumn::Input(idx));
            }
            (PostMeaning::Numeric(Expr::Column(src)), None) => {
                let (_, vt, idx) = inputs
                    .iter()
                    .find(|(n, _, _)| n == &src)
                    .ok_or_else(|| Error::internal(format!("missing post input {src}")))?;
                let nullable = reduction
                    .table_schema()
                    .and_then(|s| s.fields().get(*idx).map(|f| f.is_nullable()))
                    .unwrap_or(true);
                out_fields.push(Field::new(name, vt.arrow(), nullable));
                post_cols.push(PostColumn::Input(*idx));
            }
            (PostMeaning::Numeric(_), Some(cidx)) => {
                let meta = computed_meta[cidx];
                if is_block {
                    zarr_arrays.push((name, meta.value_type));
                } else {
                    out_fields.push(Field::new(name, meta.value_type.arrow(), meta.missing));
                }
                post_cols.push(PostColumn::Computed(cidx));
            }
            (PostMeaning::Numeric(_), None) => unreachable!(),
        }
    }

    let table_schema = (!is_block).then(|| Arc::new(Schema::new(out_fields)));
    Ok((PostTransform { inputs, expressions, columns: post_cols, table_schema }, zarr_arrays))
}

/// The place of an expression among the columns of an output, which it is added to unless it is there.
fn place_of(columns: &mut Vec<Expr>, value: Expr) -> usize {
    columns.iter().position(|known| *known == value).unwrap_or_else(|| {
        columns.push(value);
        columns.len() - 1
    })
}
