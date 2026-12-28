//! The physical plans of the season and the Zarr job, written by hand.
//!
//! They show what the planner is to produce for `nautilus-core/tests/plans/season.json` and `zarr.json`. Once it
//! does, this module and `nautilus._native.hand_built` go.

use std::path::Path;
use std::sync::Arc;

use arrow::array::ArrayRef;
use nautilus_cog::Stack;
use nautilus_core::physical::{
    Aggregate, Function, HeldBy, KeyLayout, OutputColumns, PhysicalOutput, PhysicalPlan, ReductionSpec,
};
use nautilus_core::plan::{BinaryOp, Constant, Expr, Literal, Window};
use nautilus_core::{Error, Fetch, Result, Source, Split, ValueType, Wanted};
use nautilus_operators::Collect;
use nautilus_parquet::FileWriter;
use nautilus_zarr::{Group, GroupWriter};
use serde_json::Value;

use crate::old_order::{self as order, Groups};

/// Builds the plan of `season` or `zarr`. `arguments` is a JSON object:
///
/// - `season`: `window` as in a plan document, and the paths `monthly` and `weekly` of the outputs. The constants are
///   the table of scenes and the raster of fields.
/// - `zarr`: the `path` of the group.
pub fn plan(
    job: &str,
    arguments: &str,
    constants: &[Constant],
    fetch: &dyn Fetch,
    instances: usize,
) -> Result<PhysicalPlan> {
    let arguments: Value = serde_json::from_str(arguments).map_err(|e| Error::invalid(e.to_string()))?;
    let text =
        |name: &str| arguments[name].as_str().ok_or_else(|| Error::invalid(format!("{job} needs the argument {name}")));
    match job {
        "season" => {
            let window = serde_json::from_value(arguments["window"].clone());
            let window = window.map_err(|e| Error::invalid(format!("window: {e}")))?;
            season(constants, window, text("monthly")?.as_ref(), text("weekly")?.as_ref(), fetch, instances)
        }
        "zarr" => zarr(text("path")?, fetch, instances),
        _ => Err(Error::invalid(format!("there is no hand-built plan {job}"))),
    }
}

/// What both plans have in common.
fn finish(
    source: impl Source + 'static,
    wanted: Wanted,
    splits: Vec<Split>,
    outputs: Vec<PhysicalOutput>,
    instances: usize,
) -> Result<PhysicalPlan> {
    let encoders: u64 = outputs.iter().map(|output| output.sink.encoder_bytes()).sum();
    let fixed_bytes = (source.decoder_bytes(&wanted) + encoders) * instances as u64;
    let state = nautilus_operators::state_costs(&outputs, &splits, instances)?;
    Ok(PhysicalPlan { source: Arc::new(source), wanted, splits, outputs, instances, fixed_bytes, state })
}

fn aggregate(name: &str, function: Function, result: ValueType) -> Aggregate {
    Aggregate { name: name.into(), function, column: Some(0), result }
}

/// The mean of `temperature` per latitude.
fn zarr(path: &str, fetch: &dyn Fetch, instances: usize) -> Result<PhysicalPlan> {
    let wanted = Wanted { columns: vec!["temperature".into()] };
    let source = Group::open(fetch, path, &wanted.columns)?;
    let latitude = source.schema().column("latitude").and_then(|column| column.values.clone());
    let latitude = latitude.ok_or_else(|| Error::invalid(format!("{path} has no coordinate latitude")))?;
    let splits: Vec<_> = source.splits(&wanted)?.into_iter().map(|split| Split { decoded_bytes: 0, ..split }).collect();
    let of_item: Arc<[u32]> = vec![0; source.schema().items].into();
    let held = HeldBy::Scan { closes: order::closes(&splits, &of_item, 1) };
    // Every latitude is there once, so its place along the axis is its group.
    let group = (0..latitude.len() as u32).collect();
    let reduction = ReductionSpec {
        group_of_item: of_item,
        group_keys: vec![],
        groups: 1,
        columns: vec![ValueType::Float32],
        keys: vec![("latitude".into(), KeyLayout::Axis { dimension: 1, group, values: latitude })],
        aggregates: vec![aggregate("mean", Function::Mean, ValueType::Float64)],
        grid: Arc::new(source.grid().clone()),
    };
    let output = PhysicalOutput {
        name: "collect".into(),
        columns: OutputColumns { filter: None, columns: vec![Expr::column("temperature")] },
        reduction: Arc::new(reduction),
        held,
        sink: Box::new(Collect::default()),
    };
    finish(source, wanted, splits, vec![output], instances)
}

/// The largest NDVI and the number of clear cells per month and pixel; the mean NDVI and the number of clear cells per
/// week and field.
fn season(
    constants: &[Constant],
    window: Window,
    monthly: &Path,
    weekly: &Path,
    fetch: &dyn Fetch,
    instances: usize,
) -> Result<PhysicalPlan> {
    let [Constant::Table(scenes), Constant::Raster(fields)] = constants else {
        return Err(Error::invalid("the season needs a table and a raster"));
    };
    let bands = ["red", "nir", "scl"].map(String::from);
    let wanted = Wanted { columns: bands.to_vec() };
    let source = Stack::open(fetch, scenes, &bands, window, "red")?;
    let grid = Arc::new(source.grid().clone());
    if fields.shape != [window.height as usize, window.width as usize] {
        return Err(Error::invalid(format!("the raster has {:?} cells, the window {window:?}", fields.shape)));
    }
    let items = source.schema().items;
    let keys = |names: &[&str]| -> Result<Groups> {
        let values = |name: &&str| {
            let column = source.schema().column(name).and_then(|column| column.values.clone());
            Ok((name.to_string(), column.ok_or_else(|| Error::invalid(format!("the scenes have no {name}")))?))
        };
        order::groups(&names.iter().map(values).collect::<Result<Vec<(String, ArrayRef)>>>()?, items)
    };
    let (months, weeks) = (keys(&["month"])?, keys(&["iso_year", "iso_week"])?);

    // Month by month, and in a month row by row of blocks, so that few blocks are open at a time.
    let mut splits = order::join_rows(source.splits(&wanted)?, &grid);
    splits.sort_by_key(|split| (months.of_item[split.item as usize], split.blocks[0], split.item));
    for split in &mut splits {
        // What the owners get: NDVI as float32 and the filter. The weekly sums stay in the scan.
        let cells: usize = split.blocks.iter().map(|&block| grid.shape(split.item, block).cells()).sum();
        split.decoded_bytes = cells as u64 * 5;
    }

    let compare = |name: &str| Expr::binary(BinaryOp::NotEqual, Expr::column(name), Expr::Literal(Literal::Int(0)));
    let classes = [4, 5, 6, 7, 11].map(Literal::Int).to_vec();
    let clear = Expr::IsIn { value: Box::new(Expr::column("scl")), values: classes };
    let filter = Expr::binary(BinaryOp::And, Expr::binary(BinaryOp::And, clear, compare("red")), compare("nir"));
    let float = |name: &str| Expr::column(name).cast(ValueType::Float32);
    let ndvi = Expr::binary(
        BinaryOp::Divide,
        Expr::binary(BinaryOp::Subtract, float("nir"), float("red")),
        Expr::binary(BinaryOp::Add, float("nir"), float("red")),
    );
    let columns = OutputColumns { filter: Some(filter), columns: vec![ndvi] };

    let closes = order::closes_by_block(&splits, &months.of_item, months.count, grid.blocks());
    let cells = ["y", "x"].iter().enumerate();
    let maximum = ReductionSpec {
        group_of_item: months.of_item,
        group_keys: months.keys,
        groups: months.count,
        columns: vec![ValueType::Float32],
        keys: cells.map(|(dimension, name)| (name.to_string(), KeyLayout::Cell { dimension })).collect(),
        aggregates: vec![
            aggregate("ndvi_max", Function::Max, ValueType::Float32),
            aggregate("clear_count", Function::Count, ValueType::UInt16),
        ],
        grid: grid.clone(),
    };
    let arrays: Vec<_> = maximum.aggregates.iter().map(|a| (a.name.clone(), a.result)).collect();
    let dimensions = &source.schema().dimensions;
    let writer = GroupWriter::new(monthly, &maximum.group_keys, maximum.groups, &grid, dimensions, &arrays)?;
    let maximum = PhysicalOutput {
        name: "monthly".into(),
        columns: columns.clone(),
        reduction: Arc::new(maximum),
        held: HeldBy::Owners { closes },
        sink: Box::new(writer),
    };

    let closes = order::closes(&splits, &weeks.of_item, weeks.count);
    let mean = ReductionSpec {
        group_of_item: weeks.of_item,
        group_keys: weeks.keys,
        groups: weeks.count,
        columns: vec![ValueType::Float32],
        keys: vec![("field_id".into(), KeyLayout::Raster(fields.clone()))],
        aggregates: vec![
            aggregate("mean_ndvi", Function::Mean, ValueType::Float64),
            aggregate("n_clear", Function::Count, ValueType::Int64),
        ],
        grid,
    };
    let mean = PhysicalOutput {
        name: "weekly".into(),
        columns,
        reduction: Arc::new(mean),
        held: HeldBy::Scan { closes },
        sink: Box::new(FileWriter::new(weekly)),
    };
    finish(source, wanted, splits, vec![maximum, mean], instances)
}
