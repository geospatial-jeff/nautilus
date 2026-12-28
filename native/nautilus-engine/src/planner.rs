//! Turns the user's plan into a physical one, or says why it cannot be run.
//!
//! So far it knows one shape: `read_parquet`, then `group_by` one integer key of a narrow range, with aggregates of
//! plain columns, then any sink for tables. It refuses everything else by name.

use std::path::Path;
use std::sync::Arc;

use nautilus_core::physical::{
    Aggregate, Function, HeldBy, KeyLayout, OutputColumns, PhysicalOutput, PhysicalPlan, ReductionSpec,
};
use nautilus_core::plan::{AggregateCall, Constant, Expr, Node, Plan, SinkCall};
use nautilus_core::{Error, Fetch, Result, Sink, Source, ValueType, Wanted};
use nautilus_operators::Collect;
use nautilus_parquet::{FileWriter, Files};

use crate::order;

/// The largest range of a key for which the state is an array indexed by it. Beyond, an array would be mostly empty.
const WIDEST_RANGE: i64 = 1 << 22;

/// Plans for this many instances of the scan. Reads headers through `fetch`.
pub fn plan(plan: &Plan, _constants: &[Constant], fetch: &dyn Fetch, instances: usize) -> Result<PhysicalPlan> {
    let [output] = &plan.outputs[..] else {
        return Err(Error::unsupported(format!("the planner cannot plan {} outputs yet", plan.outputs.len())));
    };
    let Node::GroupBy { input, keys, aggregates } = &plan.nodes[output.input] else {
        return Err(Error::unsupported("the planner can only plan a result of group_by yet"));
    };
    let Node::ReadParquet { path } = &plan.nodes[*input] else {
        return Err(Error::unsupported("the planner can only plan a group_by right after read_parquet yet"));
    };
    let source = Files::open(fetch, path)?;
    let [key] = &keys[..] else {
        return Err(Error::unsupported(format!("the planner cannot group by {} keys yet", keys.len())));
    };

    let mut wanted = Wanted::default();
    let mut use_column = |name: &String| {
        let known = wanted.columns.iter().position(|column| column == name);
        known.unwrap_or_else(|| {
            wanted.columns.push(name.clone());
            wanted.columns.len() - 1
        })
    };
    let keys = vec![(key.clone(), range(&source, key, use_column(key))?)];
    let aggregates = aggregates.iter().map(|call| aggregate(&source, call, &mut use_column));
    let aggregates = aggregates.collect::<Result<Vec<_>>>()?;

    let splits = source.splits(&wanted)?.into_iter().map(|split| {
        // The scan folds the cells, so nothing of them is kept.
        nautilus_core::Split { decoded_bytes: 0, ..split }
    });
    let splits: Vec<_> = splits.collect();
    let of_item: Arc<[u32]> = vec![0; source.schema().items].into();
    let held = HeldBy::Scan { closes: order::closes(&splits, &of_item, 1) };
    let value_type = |name: &String| ValueType::from_arrow(&source.schema().column(name)?.data_type);
    let reduction = ReductionSpec {
        group_of_item: of_item,
        group_keys: vec![],
        groups: 1,
        columns: wanted.columns.iter().filter_map(value_type).collect(),
        keys,
        aggregates,
        grid: Arc::new(source.grid().clone()),
    };
    let (name, sink): (_, Box<dyn Sink>) = match &output.sink {
        SinkCall::Collect => ("collect".to_string(), Box::new(Collect::default())),
        SinkCall::WriteParquet { path } => (path.clone(), Box::new(FileWriter::new(Path::new(path)))),
        SinkCall::WriteZarr { .. } => return Err(Error::unsupported("a table cannot be written as Zarr")),
    };
    let columns = wanted.columns.iter().map(|name| Expr::column(name)).collect();
    let columns = OutputColumns { filter: None, columns };
    let outputs = vec![PhysicalOutput { name, columns, reduction: Arc::new(reduction), held, sink }];
    let buffers = source.decoder_bytes(&wanted) + outputs[0].sink.encoder_bytes();
    let state = nautilus_operators::state_costs(&outputs, &splits, instances)?;
    Ok(PhysicalPlan {
        source: Arc::new(source),
        wanted,
        splits,
        outputs,
        instances,
        fixed_bytes: buffers * instances as u64,
        state,
    })
}

fn range(source: &Files, key: &str, column: usize) -> Result<KeyLayout> {
    let known = source.schema().column(key).ok_or_else(|| unknown(source, key))?;
    let value_type = ValueType::from_arrow(&known.data_type).filter(|_| known.data_type.is_integer());
    let value_type = value_type.ok_or_else(|| {
        Error::unsupported(format!("group_by: the key {key} of type {}; it must be an integer", known.data_type))
    })?;
    let Some((low, high)) = known.range else {
        return Err(Error::unsupported(format!("group_by: the files do not state the range of the key {key}")));
    };
    match high.checked_sub(low).filter(|width| *width < WIDEST_RANGE) {
        Some(width) => Ok(KeyLayout::Range { column, low, len: width as u32 + 1, value_type }),
        None => Err(Error::unsupported(format!(
            "group_by: the key {key} goes from {low} to {high}; a range of more than {WIDEST_RANGE} needs a hash table"
        ))),
    }
}

fn aggregate(source: &Files, call: &AggregateCall, column: &mut impl FnMut(&String) -> usize) -> Result<Aggregate> {
    let (value_type, column) = match &call.value {
        None => (None, None),
        Some(Expr::Column(name)) => {
            let known = source.schema().column(name).ok_or_else(|| unknown(source, name))?;
            let value_type = ValueType::from_arrow(&known.data_type);
            let refuse = || Error::unsupported(format!("{}: {name} has the type {}", call.name, known.data_type));
            (Some(value_type.ok_or_else(refuse)?), Some(column(name)))
        }
        Some(_) => {
            return Err(Error::unsupported(format!("{}: the planner cannot plan expressions in agg yet", call.name)));
        }
    };
    let natural = match (call.function, value_type) {
        (Function::Count, _) => ValueType::Int64,
        (_, None) => return Err(Error::invalid(format!("{}: only a count needs no column", call.name))),
        (Function::Min | Function::Max, Some(value_type)) => value_type,
        (Function::Sum | Function::Mean, _) => ValueType::Float64,
    };
    Ok(Aggregate { name: call.name.clone(), function: call.function, column, result: call.cast.unwrap_or(natural) })
}

fn unknown(source: &Files, name: &str) -> Error {
    let columns: Vec<_> = source.schema().columns.iter().map(|column| column.name.as_str()).collect();
    Error::invalid(format!("there is no column {name}; the columns are {}", columns.join(", ")))
}
