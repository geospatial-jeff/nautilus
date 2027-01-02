//! Zarr v3 (`zarr.json`) array metadata, `sharding_indexed` sharding, and CF/GeoZarr spatial attributes.

use nautilus_core::plan::Literal;
use nautilus_core::{Error, Result, Scalar, SpatialRef, ValueType, Values};
use serde_json::{Map, Value, json};

/// NaN as xarray writes the `_FillValue` of floats of any width: the eight bytes of a float64 in base64.
const NAN: &str = "AAAAAAAA+H8=";

/// Zarr v3 `sharding_indexed` layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ShardSpec {
    /// Outer shard shape (each dimension is a positive multiple of `ArrayInfo::chunk`).
    pub shard_shape: Vec<u64>,
    /// Number of inner chunks along each dimension (`shard_shape[d] / chunk[d]`).
    pub chunks_per_shard: Vec<u64>,
    /// Whether the shard index ends with a 4-byte little-endian CRC32C checksum.
    pub index_crc32c: bool,
    /// `true` when `index_location == "start"`, `false` when `"end"` (default).
    pub index_at_start: bool,
}

impl ShardSpec {
    /// Number of inner-chunk entries in one shard index.
    pub(crate) fn index_entries(&self) -> usize {
        self.chunks_per_shard.iter().product::<u64>() as usize
    }

    /// Total byte length of one encoded shard index (16 bytes per entry + optional 4-byte CRC32C).
    pub(crate) fn index_bytes(&self) -> u64 {
        self.index_entries() as u64 * 16 + if self.index_crc32c { 4 } else { 0 }
    }
}

/// What the engine uses of a Zarr v3 array's `zarr.json`.
#[derive(Clone, Debug)]
pub(crate) struct ArrayInfo {
    pub shape: Vec<u64>,
    /// Logical chunk shape: for unsharded arrays this is the stored chunk shape; for sharded arrays this is the
    /// inner chunk shape.
    pub chunk: Vec<u64>,
    pub value_type: ValueType,
    pub dimensions: Vec<String>,
    /// One cell of a chunk that was never written.
    pub fill: Vec<u8>,
    /// Whether the chunks are compressed with zstd, or stored as raw little-endian bytes.
    pub is_compressed: bool,
    /// Sharding specification if this array uses Zarr v3 `sharding_indexed`.
    pub shard: Option<ShardSpec>,
    /// The stored values that mean a missing cell.
    pub missing: Values<'static>,
    /// Extra attributes written into `zarr.json` (used for coordinate arrays and spatial metadata).
    pub attributes: Map<String, Value>,
}

/// The shape and the names of the dimensions, which every Zarr v3 array has, also one that the engine cannot decode.
/// `None` for a group.
pub(crate) fn extent(document: &Value) -> Option<(Vec<u64>, Vec<String>)> {
    if document["node_type"] != "array" {
        return None;
    }
    let shape = numbers(&document["shape"])?;
    let name = |at: usize| document["dimension_names"][at].as_str().map_or_else(|| format!("dim_{at}"), String::from);
    let names = (0..shape.len()).map(name).collect();
    Some((shape, names))
}

/// The logical chunk shape of a Zarr v3 array (inner chunk shape when sharded).
pub(crate) fn chunks(document: &Value) -> Result<Vec<u64>> {
    let outer = outer_chunks(document)?;
    if let Some(codecs) = document["codecs"].as_array()
        && codecs.len() == 1
        && name_of(&codecs[0]) == "sharding_indexed"
        && let Some(inner) = numbers(&codecs[0]["configuration"]["chunk_shape"])
        && inner.len() == outer.len()
        && !inner.contains(&0)
    {
        return Ok(inner);
    }
    Ok(outer)
}

fn outer_chunks(document: &Value) -> Result<Vec<u64>> {
    let grid = &document["chunk_grid"];
    if grid["name"] != "regular" {
        return Err(Error::unsupported(format!("the chunk grid {}", name_of(grid))));
    }
    let chunk = numbers(&grid["configuration"]["chunk_shape"]).unwrap_or_default();
    if Some(chunk.len()) != document["shape"].as_array().map(Vec::len) || chunk.contains(&0) {
        return Err(Error::data(format!(
            "a chunk shape {} for the shape {}",
            grid["configuration"], document["shape"]
        )));
    }
    Ok(chunk)
}

/// Parses optional CF / GeoZarr spatial reference from root group attributes.
pub(crate) fn parse_spatial_ref(attributes: &Value) -> Option<SpatialRef> {
    let transform_val = attributes.get("geo:transform").or_else(|| attributes.get("spatial:transform"))?;
    let arr = transform_val.as_array()?;
    if arr.len() != 6 {
        return None;
    }
    let mut transform = [0.0f64; 6];
    for (dst, val) in transform.iter_mut().zip(arr) {
        *dst = val.as_f64()?;
    }
    let epsg = attributes
        .get("proj:code")
        .and_then(Value::as_str)
        .and_then(|s| s.strip_prefix("EPSG:").or_else(|| s.strip_prefix("epsg:")))
        .and_then(|s| s.parse::<u16>().ok())
        .or_else(|| attributes.get("spatial:epsg").and_then(Value::as_u64).and_then(|n| u16::try_from(n).ok()));
    Some(SpatialRef { epsg, transform })
}

fn numbers(value: &Value) -> Option<Vec<u64>> {
    value.as_array()?.iter().map(Value::as_u64).collect()
}

/// An extension is its name, or an object with a name and its configuration.
fn name_of(extension: &Value) -> String {
    let name = extension.as_str().or_else(|| extension["name"].as_str());
    name.map_or_else(|| extension.to_string(), String::from)
}

/// Parses a Zarr v3 codec pipeline for an array or inner shard chunk (`bytes`, optional `zstd`).
fn parse_inner_codecs(codecs: &[Value]) -> Result<bool> {
    let names: Vec<_> = codecs.iter().map(name_of).collect();
    let is_compressed = match names.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["bytes"] => false,
        ["bytes", "zstd"] => true,
        _ => {
            return Err(Error::unsupported(format!(
                "the codecs {}; only bytes, zstd, and sharding_indexed can be read",
                names.join(", ")
            )));
        }
    };
    if codecs[0]["configuration"]["endian"].as_str().is_some_and(|endian| endian != "little") {
        return Err(Error::unsupported("cells in big-endian order"));
    }
    Ok(is_compressed)
}

impl ArrayInfo {
    /// Reads the document of a Zarr v3 array. What the engine would decode wrongly or not at all is an error that
    /// names it. `missing` is a value that means a missing cell beside those that the attributes declare.
    pub(crate) fn parse(document: &Value, missing: Option<Literal>) -> Result<ArrayInfo> {
        let refuse = |what: String| Err(Error::unsupported(what));
        if document["zarr_format"] != 3 {
            return refuse(format!("Zarr format {}", document["zarr_format"]));
        }
        let (shape, dimensions) = extent(document).ok_or_else(|| Error::invalid("not a Zarr array"))?;
        let Ok(value_type) = serde_json::from_value::<ValueType>(document["data_type"].clone()) else {
            return refuse(format!("the Zarr data type {}", name_of(&document["data_type"])));
        };
        let keys = &document["chunk_key_encoding"];
        if name_of(keys) != "default" || !matches!(keys["configuration"]["separator"].as_str(), None | Some("/")) {
            return refuse(format!("the chunk key encoding {keys}"));
        }
        if document["storage_transformers"].as_array().is_some_and(|all| !all.is_empty()) {
            return refuse(format!("the storage transformers {}", document["storage_transformers"]));
        }
        let outer_chunk = outer_chunks(document)?;
        let codecs = document["codecs"].as_array().map_or(&[][..], |codecs| codecs);
        let (chunk, is_compressed, shard) = if codecs.len() == 1 && name_of(&codecs[0]) == "sharding_indexed" {
            let cfg = &codecs[0]["configuration"];
            let inner_chunk = numbers(&cfg["chunk_shape"]).unwrap_or_default();
            if inner_chunk.len() != outer_chunk.len() || inner_chunk.contains(&0) {
                return Err(Error::data(format!("invalid sharding_indexed chunk_shape {}", cfg["chunk_shape"])));
            }
            let mut chunks_per_shard = Vec::with_capacity(outer_chunk.len());
            for (&s, &c) in outer_chunk.iter().zip(&inner_chunk) {
                if s % c != 0 {
                    return Err(Error::data(format!(
                        "shard shape {outer_chunk:?} is not a multiple of inner chunk shape {inner_chunk:?}"
                    )));
                }
                chunks_per_shard.push(s / c);
            }
            let inner_codecs = cfg["codecs"].as_array().map_or(&[][..], |c| c);
            let inner_compressed = parse_inner_codecs(inner_codecs)?;
            let idx_codecs = cfg["index_codecs"].as_array().map_or(&[][..], |c| c);
            let idx_names: Vec<_> = idx_codecs.iter().map(name_of).collect();
            let index_crc32c = match idx_names.iter().map(String::as_str).collect::<Vec<_>>()[..] {
                ["bytes"] => false,
                ["bytes", "crc32c"] => true,
                _ => return refuse(format!("the shard index_codecs {}", idx_names.join(", "))),
            };
            if idx_codecs[0]["configuration"]["endian"].as_str().is_some_and(|e| e != "little") {
                return refuse("shard index in big-endian order".into());
            }
            let index_at_start = match cfg["index_location"].as_str() {
                None | Some("end") => false,
                Some("start") => true,
                Some(other) => return refuse(format!("shard index_location {other}")),
            };
            let spec = ShardSpec { shard_shape: outer_chunk, chunks_per_shard, index_crc32c, index_at_start };
            (inner_chunk, inner_compressed, Some(spec))
        } else {
            (outer_chunk, parse_inner_codecs(codecs)?, None)
        };

        let attributes = &document["attributes"];
        // Without this a mean would be that of the stored numbers, which nobody wants and nobody would notice.
        let is_plain = |name: &str| match name {
            "scale_factor" => attributes[name].as_f64() == Some(1.0),
            "add_offset" => attributes[name].as_f64() == Some(0.0),
            _ => attributes[name].as_str().map_or(attributes[name] == false, |text| text == "false"),
        };
        for name in ["scale_factor", "add_offset", "_Unsigned"] {
            if !attributes[name].is_null() && !is_plain(name) {
                return refuse(format!("packed cells, which the attribute {name} = {} declares", attributes[name]));
            }
        }
        let chunk_cells = chunk.iter().try_fold(1u64, |acc, &n| acc.checked_mul(n));
        if chunk_cells.is_none_or(|cells| cells > u32::MAX as u64) {
            return Err(Error::unsupported(format!("chunk shape {chunk:?} exceeds u32::MAX cells")));
        }
        Ok(ArrayInfo {
            shape,
            chunk,
            value_type,
            dimensions,
            fill: scalar(value_type, &document["fill_value"])
                .and_then(|fill| value_type.cell(fill))
                .map(|fill| fill.as_bytes().to_vec())
                .ok_or_else(|| Error::unsupported(format!("the fill value {}", document["fill_value"])))?,
            is_compressed,
            shard,
            missing: missing_values(value_type, attributes, missing)?,
            attributes: attributes.as_object().cloned().unwrap_or_default(),
        })
    }

    /// The document for a Zarr v3 array that the engine writes. Cells of floats that are missing are NaN, which the
    /// document declares, and so are chunks that are never written.
    pub(crate) fn document(&self, level: i32) -> Value {
        let (fill, mut attributes) = match self.value_type {
            ValueType::Float32 | ValueType::Float64 => {
                let mut m = Map::new();
                m.insert("_FillValue".into(), json!(NAN));
                (json!("NaN"), m)
            }
            ValueType::Bool => (json!(false), Map::new()),
            _ => (json!(0), Map::new()),
        };
        for (k, v) in &self.attributes {
            attributes.insert(k.clone(), v.clone());
        }
        let inner_codecs = json!([
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "zstd", "configuration": {"level": level, "checksum": false}},
        ]);
        let (grid_chunk_shape, codecs) = match &self.shard {
            None => (self.chunk.clone(), inner_codecs),
            Some(shard) => (
                shard.shard_shape.clone(),
                json!([{
                    "name": "sharding_indexed",
                    "configuration": {
                        "chunk_shape": self.chunk,
                        "codecs": inner_codecs,
                        "index_codecs": [
                            {"name": "bytes", "configuration": {"endian": "little"}},
                            {"name": "crc32c"},
                        ],
                        "index_location": "end",
                    }
                }]),
            ),
        };
        json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": self.shape,
            "data_type": self.value_type.name(),
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": grid_chunk_shape}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": fill,
            "codecs": codecs,
            "attributes": attributes,
            "dimension_names": self.dimensions,
        })
    }

    /// Cells of a chunk as it is stored, which is a whole one also at the end of the array.
    pub(crate) fn chunk_cells(&self) -> usize {
        self.chunk.iter().product::<u64>() as usize
    }

    /// Bytes of such a chunk before it is compressed.
    pub(crate) fn chunk_bytes(&self) -> usize {
        self.chunk_cells() * self.value_type.size()
    }
}

/// How Zarr writes one cell in JSON. An integer is an `Int` also in an array of floats.
fn scalar(value_type: ValueType, value: &Value) -> Option<Scalar> {
    match value {
        Value::Bool(value) => Some(Scalar::Bool(*value)),
        Value::Number(number) => {
            let int = number.as_i64().map(i128::from).or_else(|| number.as_u64().map(i128::from));
            int.map(Scalar::Int).or_else(|| number.as_f64().map(Scalar::Float))
        }
        Value::String(text) => match (text.as_str(), value_type) {
            ("NaN", _) => Some(Scalar::Float(f64::NAN)),
            ("Infinity", _) => Some(Scalar::Float(f64::INFINITY)),
            ("-Infinity", _) => Some(Scalar::Float(f64::NEG_INFINITY)),
            (text, ValueType::Float32) => {
                let bits = u32::from_str_radix(text.strip_prefix("0x")?, 16).ok()?;
                Some(Scalar::Float(f32::from_bits(bits) as f64))
            }
            (text, ValueType::Float64) => {
                let bits = u64::from_str_radix(text.strip_prefix("0x")?, 16).ok()?;
                Some(Scalar::Float(f64::from_bits(bits)))
            }
            _ => None,
        },
        _ => None,
    }
}

/// What `_FillValue`, `missing_value` and the user call missing. A value that no cell can have hides none, as when
/// the user's `missing` is meant for another array of the plan.
fn missing_values(value_type: ValueType, attributes: &Value, given: Option<Literal>) -> Result<Values<'static>> {
    let mut found = vec![];
    for name in ["_FillValue", "missing_value"] {
        let values = match &attributes[name] {
            Value::Null => &[],
            Value::Array(values) => &values[..],
            value => std::slice::from_ref(value),
        };
        for value in values {
            let known = scalar(value_type, value).or_else(|| Some(Scalar::Float(from_base64(value.as_str()?)?)));
            found.push(known.ok_or_else(|| Error::unsupported(format!("the attribute {name} = {value}")))?);
        }
    }
    found.extend(given.map(Scalar::from));
    let mut values = Values::with_capacity(value_type, found.len());
    found.into_iter().filter_map(|value| value_type.cell(value)).for_each(|cell| values.extend(&cell));
    Ok(values)
}

/// A float64 from the base64 text of its eight bytes, which has 11 digits and one `=`.
fn from_base64(text: &str) -> Option<f64> {
    let digits = text.strip_suffix('=').filter(|digits| digits.len() == 11)?;
    let mut bits = 0u128;
    for digit in digits.bytes() {
        let value = match digit {
            b'A'..=b'Z' => digit - b'A',
            b'a'..=b'z' => digit - b'a' + 26,
            b'0'..=b'9' => digit - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        bits = bits << 6 | value as u128;
    }
    Some(f64::from_bits(((bits >> 2) as u64).swap_bytes()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::AsArray;

    fn array(data_type: &str, attributes: Value) -> Value {
        json!({
            "zarr_format": 3, "node_type": "array", "shape": [4], "data_type": data_type, "fill_value": 0,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
            "chunk_key_encoding": {"name": "default"}, "codecs": [{"name": "bytes"}, {"name": "zstd"}],
            "attributes": attributes,
        })
    }

    fn missing(data_type: &str, attributes: Value, given: Option<Literal>) -> Vec<f64> {
        let info = ArrayInfo::parse(&array(data_type, attributes), given).unwrap();
        let all = arrow::compute::cast(&info.missing.to_arrow(None), &arrow::datatypes::DataType::Float64).unwrap();
        all.as_primitive::<arrow::datatypes::Float64Type>().values().to_vec()
    }

    #[test]
    fn missing_values_come_from_the_attributes_and_the_user() {
        assert!(missing("float32", json!({"units": "K"}), None).is_empty());
        assert!(missing("float32", json!({"_FillValue": NAN}), None)[0].is_nan());
        assert!(missing("float64", json!({"_FillValue": "NaN"}), None)[0].is_nan());
        assert_eq!(missing("float32", json!({"_FillValue": "AAAAgB2vFUQ="}), None), [1e20f32 as f64]);
        let default = serde_json::from_str(r#"{"_FillValue": 9.969209968386869e36}"#).unwrap();
        assert_eq!(missing("float64", default, None), [9.969209968386869e36]);
        assert_eq!(missing("float32", json!({"missing_value": -9999}), Some(Literal::Float(0.5))), [-9999.0, 0.5]);
        assert_eq!(missing("int16", json!({"_FillValue": -1, "missing_value": [7, 8]}), None), [-1.0, 7.0, 8.0]);
        assert!(missing("uint8", json!({}), Some(Literal::Int(-9999))).is_empty());
        assert!(missing("float32", json!({}), Some(Literal::Float(f64::NAN)))[0].is_nan());
        let refused = ArrayInfo::parse(&array("float32", json!({"_FillValue": "none"})), None).unwrap_err();
        assert!(refused.message.contains("_FillValue"), "{refused}");
    }

    #[test]
    fn fill_values_are_the_bytes_of_a_cell() {
        let fill = |data_type: &str, value: Value| {
            let mut document = array(data_type, json!({}));
            document["fill_value"] = value;
            ArrayInfo::parse(&document, None).map(|info| info.fill).map_err(|e| e.message)
        };
        assert_eq!(fill("int16", json!(-2)).unwrap(), (-2i16).to_le_bytes());
        assert_eq!(fill("uint64", json!(u64::MAX)).unwrap(), u64::MAX.to_le_bytes());
        assert_eq!(fill("float32", json!("0x7fc00001")).unwrap(), 0x7fc0_0001u32.to_le_bytes());
        assert_eq!(fill("float64", json!("-Infinity")).unwrap(), f64::NEG_INFINITY.to_le_bytes());
        assert_eq!(fill("float32", json!(3)).unwrap(), 3f32.to_le_bytes());
        assert_eq!(fill("bool", json!(true)).unwrap(), [1]);
        assert_eq!(fill("uint8", json!(256)).unwrap_err(), "the fill value 256");
    }

    #[test]
    fn what_cannot_be_decoded_is_refused_by_name() {
        let change = |at: &str, value: Value| {
            let mut document = array("int16", json!({}));
            document[at] = value;
            ArrayInfo::parse(&document, None).unwrap_err().message
        };
        assert!(change("zarr_format", json!(2)).contains("Zarr format 2"));
        assert!(change("codecs", json!([{"name": "bytes"}, {"name": "blosc"}])).contains("blosc"));
        assert!(change("codecs", json!([{"name": "bytes"}, {"name": "gzip"}])).contains("gzip"));
        assert!(
            change("codecs", json!([{"name": "bytes", "configuration": {"endian": "big"}}])).contains("big-endian")
        );
        assert!(change("data_type", json!({"name": "numpy.datetime64"})).contains("numpy.datetime64"));
        assert!(change("data_type", json!("complex64")).contains("complex64"));
        assert!(change("chunk_grid", json!({"name": "rectilinear"})).contains("rectilinear"));
        assert!(change("chunk_key_encoding", json!({"name": "v2"})).contains("v2"));
        assert!(change("attributes", json!({"scale_factor": 0.01})).contains("scale_factor"));
        assert!(change("attributes", json!({"_Unsigned": "true"})).contains("_Unsigned"));
    }

    #[test]
    fn parses_sharding_indexed() {
        let sharded = json!({
            "zarr_format": 3, "node_type": "array", "shape": [8, 8], "data_type": "float32", "fill_value": "NaN",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
            "chunk_key_encoding": {"name": "default"},
            "codecs": [{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [2, 2],
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "zstd"}],
                    "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}],
                    "index_location": "end"
                }
            }],
            "attributes": {},
            "dimension_names": ["y", "x"]
        });
        let info = ArrayInfo::parse(&sharded, None).unwrap();
        assert_eq!(info.chunk, vec![2, 2]);
        assert!(info.is_compressed);
        let spec = info.shard.as_ref().unwrap();
        assert_eq!(spec.shard_shape, vec![4, 4]);
        assert_eq!(spec.chunks_per_shard, vec![2, 2]);
        assert_eq!(spec.index_bytes(), 4 * 16 + 4);
    }
}
