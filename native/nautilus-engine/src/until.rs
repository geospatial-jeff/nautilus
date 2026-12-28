//! Stand-ins for `nautilus_reduce::result_type` and `Group::open_for`, which their
//! packages are about to commit. This file goes when they are merged.

use nautilus_core::physical::Function;
use nautilus_core::plan::Literal;
use nautilus_core::{Error, Fetch, Result, ValueType};
use nautilus_zarr::Group;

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
