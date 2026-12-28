//! Stand-ins for `nautilus_expr::result_columns`, `nautilus_reduce::result_type` and `Group::open_for`, which their
//! packages are about to commit. This file goes when they are merged.

use nautilus_core::physical::{Function, OutputColumns};
use nautilus_core::plan::{BinaryOp, Expr, Literal};
use nautilus_core::{Error, Fetch, Result, ValueType};
use nautilus_zarr::Group;

pub struct ResultColumn {
    pub value_type: ValueType,
    pub missing: bool,
}

pub fn result_columns(
    columns: &[(String, ValueType)],
    _missing: &[bool],
    output: &OutputColumns,
) -> Result<Vec<ResultColumn>> {
    if let Some(filter) = &output.filter
        && type_of(columns, filter)? != ValueType::Bool
    {
        return Err(Error::invalid("the condition must be a bool"));
    }
    output.columns.iter().map(|e| Ok(ResultColumn { value_type: type_of(columns, e)?, missing: false })).collect()
}

fn type_of(columns: &[(String, ValueType)], expr: &Expr) -> Result<ValueType> {
    use BinaryOp::*;
    Ok(match expr {
        Expr::Column(name) => {
            let found = columns.iter().find(|(known, _)| known == name);
            found.ok_or_else(|| Error::invalid(format!("there is no column {name}")))?.1
        }
        Expr::Literal(_) => return Err(Error::invalid("a number alone has no type")),
        Expr::Cast { value, to } => type_of(columns, value).map(|_| *to)?,
        Expr::Not(value) | Expr::IsIn { value, .. } => type_of(columns, value).map(|_| ValueType::Bool)?,
        Expr::Binary { op, left, right } => {
            let of = match (&**left, &**right) {
                (Expr::Literal(Literal::Int(_) | Literal::Float(_)), other)
                | (other, Expr::Literal(Literal::Int(_) | Literal::Float(_))) => type_of(columns, other)?,
                (left, right) => {
                    let (a, b) = (type_of(columns, left)?, type_of(columns, right)?);
                    if a != b {
                        return Err(Error::invalid(format!("{op:?} of {} and {}; cast one", a.name(), b.name())));
                    }
                    a
                }
            };
            if matches!(op, Add | Subtract | Multiply | Divide) { of } else { ValueType::Bool }
        }
    })
}

pub fn result_type(function: Function, value: Option<ValueType>) -> Result<ValueType> {
    match (function, value) {
        (Function::Count, _) => Ok(ValueType::Int64),
        (_, None) => Err(Error::invalid("only a count needs no column")),
        (Function::Min | Function::Max, Some(value)) => Ok(value),
        (Function::Sum | Function::Mean, _) => Ok(ValueType::Float64),
    }
}

pub fn open_for(fetch: &dyn Fetch, path: &str, used: &[String], _missing: Option<Literal>) -> Result<Group> {
    // An array of one dimension is a coordinate, which `Group::open` finds itself.
    let is_cells = |name: &&String| {
        let object = format!("{path}/{name}/zarr.json").into();
        let read = nautilus_core::ReadRange { object, range: None, size: 1 << 16 };
        let text = fetch.read(&[read]).map(|mut found| found.remove(0)).unwrap_or_default();
        let document: serde_json::Value = serde_json::from_slice(&text).unwrap_or_default();
        document["shape"].as_array().is_some_and(|shape| shape.len() > 1)
    };
    let arrays: Vec<_> = used.iter().filter(is_cells).cloned().collect();
    Group::open(fetch, path, &arrays)
}
