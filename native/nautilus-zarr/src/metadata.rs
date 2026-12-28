//! `zarr.json` of an array.

use nautilus_core::plan::Literal;
use nautilus_core::{Error, Result, ValueType, Values};
use serde_json::{Value, json};

/// NaN as xarray writes the `_FillValue` of floats of any width: the eight bytes of a float64 in base64.
const NAN: &str = "AAAAAAAA+H8=";

/// What the engine uses of it.
#[derive(Clone, Debug)]
pub(crate) struct ArrayInfo {
    pub shape: Vec<u64>,
    pub chunk: Vec<u64>,
    pub value_type: ValueType,
    pub dimensions: Vec<String>,
    /// One cell of a chunk that was never written.
    pub fill: Vec<u8>,
    /// Whether the chunks are compressed with zstd, or stored as they are.
    pub is_compressed: bool,
    /// The stored values that mean a missing cell; of bools as `UInt8`.
    pub missing: Values<'static>,
}

/// The shape and the names of the dimensions, which every array has, also one that the engine cannot decode.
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

/// The shape of the chunks, of which each dimension has at least one cell.
pub(crate) fn chunks(document: &Value) -> Result<Vec<u64>> {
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

fn numbers(value: &Value) -> Option<Vec<u64>> {
    value.as_array()?.iter().map(Value::as_u64).collect()
}

/// An extension is its name, or an object with a name and its configuration.
fn name_of(extension: &Value) -> String {
    let name = extension.as_str().or_else(|| extension["name"].as_str());
    name.map_or_else(|| extension.to_string(), String::from)
}

impl ArrayInfo {
    /// Reads the document of an array. What the engine would decode wrongly or not at all is an error that names it.
    /// `missing` is a value that means a missing cell beside those that the attributes declare.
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
        let codecs = document["codecs"].as_array().map_or(&[][..], |codecs| codecs);
        let names: Vec<_> = codecs.iter().map(name_of).collect();
        let is_compressed = match names.iter().map(String::as_str).collect::<Vec<_>>()[..] {
            ["bytes"] => false,
            ["bytes", "zstd"] => true,
            _ => return refuse(format!("the codecs {}; only bytes and zstd can be read", names.join(", "))),
        };
        if codecs[0]["configuration"]["endian"].as_str().is_some_and(|endian| endian != "little") {
            return refuse("cells in big-endian order".into());
        }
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
        Ok(ArrayInfo {
            shape,
            chunk: chunks(document)?,
            value_type,
            dimensions,
            fill: scalar(value_type, &document["fill_value"])
                .and_then(|fill| cell(value_type, fill))
                .ok_or_else(|| Error::unsupported(format!("the fill value {}", document["fill_value"])))?,
            is_compressed,
            missing: missing_values(value_type, attributes, missing)?,
        })
    }

    /// The document for an array that the engine writes. Cells of floats that are missing are NaN, which the document
    /// declares, and so are chunks that are never written.
    pub(crate) fn document(&self, level: i32) -> Value {
        let (fill, attributes) = match self.value_type {
            ValueType::Float32 | ValueType::Float64 => (json!("NaN"), json!({"_FillValue": NAN})),
            ValueType::Bool => (json!(false), json!({})),
            _ => (json!(0), json!({})),
        };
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

/// A number or a bool of a document. An integer is an `Int` also in an array of floats.
#[derive(Clone, Copy, Debug)]
enum Scalar {
    Bool(bool),
    Int(i128),
    Float(f64),
}

/// How Zarr writes one cell in JSON.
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
            // The bits, for a NaN other than the usual one.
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

/// The bytes of a cell with this value; `None` if no cell of the type can have it.
fn cell(value_type: ValueType, value: Scalar) -> Option<Vec<u8>> {
    let float = match value {
        Scalar::Bool(_) => None,
        Scalar::Int(value) => Some(value as f64),
        Scalar::Float(value) => Some(value),
    };
    let int = match value {
        Scalar::Int(value) => Some(value),
        Scalar::Float(value) if value.fract() == 0.0 && value.abs() < 1e18 => Some(value as i128),
        _ => None,
    };
    macro_rules! int {
        ($native:ty) => {
            <$native>::try_from(int?).ok()?.to_le_bytes().to_vec()
        };
    }
    Some(match value_type {
        ValueType::Bool => match value {
            Scalar::Bool(value) => vec![value as u8],
            _ => return None,
        },
        ValueType::Float32 => (float? as f32).to_le_bytes().to_vec(),
        ValueType::Float64 => float?.to_le_bytes().to_vec(),
        ValueType::Int8 => int!(i8),
        ValueType::Int16 => int!(i16),
        ValueType::Int32 => int!(i32),
        ValueType::Int64 => int!(i64),
        ValueType::UInt8 => int!(u8),
        ValueType::UInt16 => int!(u16),
        ValueType::UInt32 => int!(u32),
        ValueType::UInt64 => int!(u64),
    })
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
            // Names of numbers first: `Infinity` is also valid base64.
            let known = scalar(value_type, value).or_else(|| Some(Scalar::Float(from_base64(value.as_str()?)?)));
            found.push(known.ok_or_else(|| Error::unsupported(format!("the attribute {name} = {value}")))?);
        }
    }
    found.extend(given.map(|value| match value {
        Literal::Bool(value) => Scalar::Bool(value),
        Literal::Int(value) => Scalar::Int(value.into()),
        Literal::Float(value) => Scalar::Float(value),
    }));
    let cells: Vec<_> = found.into_iter().filter_map(|value| cell(value_type, value)).collect();
    let of_type = if value_type == ValueType::Bool { ValueType::UInt8 } else { value_type };
    let mut values = Values::zeros(of_type, cells.len());
    values.as_bytes_mut().copy_from_slice(&cells.concat());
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
    // 66 bits, of which the last two are padding.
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
        // What xarray writes for 1e20 in a float32.
        assert_eq!(missing("float32", json!({"_FillValue": "AAAAgB2vFUQ="}), None), [1e20f32 as f64]);
        // The default of netCDF. Without its feature float_roundtrip serde_json reads it one unit in the last place
        // off, and then it hides no cell.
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
        assert!(change("codecs", json!([{"name": "sharding_indexed"}])).contains("sharding_indexed"));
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
}
