//! `zarr.json` of an array.

use nautilus_core::{Error, Result, ValueType};
use serde_json::{Value, json};

/// What the engine uses of it.
#[derive(Clone, Debug)]
pub(crate) struct ArrayInfo {
    pub shape: Vec<u64>,
    pub chunk: Vec<u64>,
    pub value_type: ValueType,
    pub dimensions: Vec<String>,
    /// One cell of a chunk that was never written.
    pub fill: Vec<u8>,
}

impl ArrayInfo {
    pub(crate) fn parse(text: &[u8]) -> Result<ArrayInfo> {
        let all: Value = serde_json::from_slice(text).map_err(|e| Error::data(format!("zarr.json: {e}")))?;
        let refuse = |what: String| Err(Error::unsupported(what));
        if all["zarr_format"] != 3 {
            return refuse(format!("Zarr format {}", all["zarr_format"]));
        }
        if all["node_type"] != "array" {
            return Err(Error::invalid("not a Zarr array"));
        }
        let Ok(value_type) = serde_json::from_value::<ValueType>(all["data_type"].clone()) else {
            return refuse(format!("the Zarr data type {}", all["data_type"]));
        };
        if all["chunk_grid"]["name"] != "regular" {
            return refuse(format!("the chunk grid {}", all["chunk_grid"]["name"]));
        }
        let keys = &all["chunk_key_encoding"];
        if keys["name"] != "default" || !matches!(keys["configuration"]["separator"].as_str(), None | Some("/")) {
            return refuse(format!("the chunk key encoding {keys}"));
        }
        let codecs = all["codecs"].as_array().map_or(&[][..], |codecs| codecs);
        let little = |codec: &Value| codec["configuration"]["endian"].as_str().is_none_or(|e| e == "little");
        if !matches!(codecs, [bytes, zstd] if bytes["name"] == "bytes" && little(bytes) && zstd["name"] == "zstd") {
            let names: Vec<_> = codecs.iter().map(|codec| codec["name"].as_str().unwrap_or("?")).collect();
            return refuse(format!("the codecs {}; only bytes and zstd can be read", names.join(", ")));
        }
        for name in ["_FillValue", "missing_value"] {
            if !all["attributes"][name].is_null() {
                return refuse(format!("missing cells, which the attribute {name} declares"));
            }
        }
        let numbers = |value: &Value| value.as_array().map(|all| all.iter().filter_map(Value::as_u64).collect());
        let names = |value: &Value| {
            let name = |v: &Value| v.as_str().map(String::from);
            value.as_array().and_then(|all| all.iter().map(name).collect::<Option<Vec<_>>>())
        };
        let info = ArrayInfo {
            shape: numbers(&all["shape"]).unwrap_or_default(),
            chunk: numbers(&all["chunk_grid"]["configuration"]["chunk_shape"]).unwrap_or_default(),
            value_type,
            dimensions: names(&all["dimension_names"])
                .ok_or_else(|| Error::unsupported("an array whose dimensions have no names"))?,
            fill: fill(value_type, &all["fill_value"])?,
        };
        let same = info.shape.len() == info.chunk.len() && info.shape.len() == info.dimensions.len();
        if !same || info.chunk.contains(&0) {
            return Err(Error::data("zarr.json: shape, chunk shape and dimension names do not fit"));
        }
        Ok(info)
    }

    /// The document for an array that the engine writes.
    pub(crate) fn document(&self, fill: Value, level: i32) -> Value {
        json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": self.shape,
            "data_type": self.value_type.name(),
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": self.chunk}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": fill,
            "codecs": [
                {"name": "bytes", "configuration": {"endian": "little"}},
                {"name": "zstd", "configuration": {"level": level, "checksum": false}},
            ],
            "attributes": {},
            "dimension_names": self.dimensions,
        })
    }
}

/// A fill value as the bytes of one cell.
fn fill(value_type: ValueType, value: &Value) -> Result<Vec<u8>> {
    let float = match value {
        Value::Number(number) => number.as_f64(),
        Value::String(name) => match name.as_str() {
            "NaN" => Some(f64::NAN),
            "Infinity" => Some(f64::INFINITY),
            "-Infinity" => Some(f64::NEG_INFINITY),
            _ => None,
        },
        _ => None,
    };
    let bytes = match value_type {
        ValueType::Float32 => float.map(|v| (v as f32).to_le_bytes().to_vec()),
        ValueType::Float64 => float.map(|v| v.to_le_bytes().to_vec()),
        ValueType::Bool => value.as_bool().map(|v| vec![v as u8]),
        // The low bytes of the number, which are the same for all widths.
        _ => value.as_i64().map(|v| v as u64).or(value.as_u64()).map(|v| v.to_le_bytes()[..value_type.size()].to_vec()),
    };
    bytes.ok_or_else(|| Error::unsupported(format!("the fill value {value}")))
}
