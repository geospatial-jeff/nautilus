//! A stand-in for `Group::open_for`, which goes when package 6 is merged.

use nautilus_core::plan::Literal;
use nautilus_core::{Fetch, Result};
use nautilus_zarr::Group;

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
