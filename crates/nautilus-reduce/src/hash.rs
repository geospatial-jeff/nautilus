//! Hash-table reduction for general grouping keys: arbitrary-range integers, strings (`Utf8` / `LargeUtf8`),
//! dates/timestamps (`Date32` / `Date64` / `Timestamp`), multi-column composite keys, and explicit `drop_nulls`.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, Date32Array, Date64Array, LargeStringBuilder, RecordBatch, StringBuilder,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray, UInt32Array,
};
use arrow::buffer::{BooleanBuffer, NullBuffer};
use arrow::compute::take;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit};
use nautilus_core::physical::{Function, HashKeyPart, KeyLayout, ReductionSpec};
use nautilus_core::{
    Column, Error, Lease, Rank, Reduction, Result, ResultData, ResultPart, State, Strip, ValueType, Values,
};

use crate::kernels::{self, Slots};
use crate::{Kind, Layout, Part, Source, finishing_order};

/// Conservative baseline memory budget per open group for planner estimation (1 MiB).
pub(crate) const HASH_STATE_BASELINE: u64 = 1 << 20;

/// Returns whether a `Place::Whole` reduction should use [`HashFold`] instead of the flat-array [`Fold`](crate::Fold).
pub(crate) fn should_use_hash(spec: &ReductionSpec) -> bool {
    spec.keys.iter().any(|(_, k)| matches!(k, KeyLayout::Hash(_)))
        || spec.keys.len() > 1
        || (!spec.drop_nulls && !spec.keys.is_empty())
}

/// Converts a `ReductionSpec`'s within-split keys into [`HashKeyPart`]s and their Arrow schema.
pub(crate) fn hash_parts(spec: &ReductionSpec) -> Result<(Vec<HashKeyPart>, SchemaRef)> {
    let mut parts = Vec::with_capacity(spec.keys.len());
    let mut fields = Vec::with_capacity(spec.keys.len());
    for (name, layout) in &spec.keys {
        let part = match layout {
            KeyLayout::Hash(part) => part.clone(),
            KeyLayout::Range { column, value_type, .. } => {
                HashKeyPart::Cell { column: *column, value_type: *value_type }
            }
            KeyLayout::Axis { dimension, values, .. } => {
                HashKeyPart::Axis { dimension: *dimension, values: values.clone() }
            }
            KeyLayout::Raster(labels) => HashKeyPart::Raster(labels.clone()),
            KeyLayout::Cell { .. } => {
                return Err(Error::unsupported(format!("the scan cannot hold a value per {name}")));
            }
        };
        let dt = part.data_type();
        check_supported_key_type(name, &dt)?;
        fields.push(Field::new(name, dt, !spec.drop_nulls));
        parts.push(part);
    }
    Ok((parts, Arc::new(Schema::new(fields))))
}

fn check_supported_key_type(name: &str, dt: &DataType) -> Result<()> {
    match dt {
        DataType::Boolean
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Float32
        | DataType::Float64
        | DataType::Date32
        | DataType::Date64
        | DataType::Timestamp(_, _)
        | DataType::Utf8
        | DataType::LargeUtf8 => Ok(()),
        other => Err(Error::unsupported(format!("group_by: unsupported key type {other} for {name}"))),
    }
}

/// Typed key column accumulator for one component of a hash group's distinct keys.
enum KeyBuilder {
    Values { values: Values<'static>, valid: Option<Vec<u8>> },
    Date32 { values: Vec<i32>, valid: Option<Vec<u8>> },
    Date64 { values: Vec<i64>, valid: Option<Vec<u8>> },
    Timestamp { unit: TimeUnit, tz: Option<Arc<str>>, values: Vec<i64>, valid: Option<Vec<u8>> },
    Utf8(StringBuilder),
    LargeUtf8(LargeStringBuilder),
}

impl KeyBuilder {
    fn new(dt: &DataType) -> Self {
        if let Some(vt) = ValueType::from_arrow(dt) {
            return KeyBuilder::Values { values: Values::with_capacity(vt, 0), valid: None };
        }
        match dt {
            DataType::Date32 => KeyBuilder::Date32 { values: Vec::new(), valid: None },
            DataType::Date64 => KeyBuilder::Date64 { values: Vec::new(), valid: None },
            DataType::Timestamp(unit, tz) => {
                KeyBuilder::Timestamp { unit: *unit, tz: tz.clone(), values: Vec::new(), valid: None }
            }
            DataType::Utf8 => KeyBuilder::Utf8(StringBuilder::new()),
            DataType::LargeUtf8 => KeyBuilder::LargeUtf8(LargeStringBuilder::new()),
            other => unreachable!("unsupported key type {other} should be caught in check_supported_key_type"),
        }
    }

    fn len(&self) -> usize {
        match self {
            KeyBuilder::Values { values, .. } => values.len(),
            KeyBuilder::Date32 { values, .. } => values.len(),
            KeyBuilder::Date64 { values, .. } => values.len(),
            KeyBuilder::Timestamp { values, .. } => values.len(),
            KeyBuilder::Utf8(b) => arrow::array::ArrayBuilder::len(b),
            KeyBuilder::LargeUtf8(b) => arrow::array::ArrayBuilder::len(b),
        }
    }

    fn bytes(&self) -> u64 {
        match self {
            KeyBuilder::Values { values, valid } => values.bytes() + valid.as_ref().map_or(0, |v| v.len() as u64),
            KeyBuilder::Date32 { values, valid } => {
                (values.len() * 4) as u64 + valid.as_ref().map_or(0, |v| v.len() as u64)
            }
            KeyBuilder::Date64 { values, valid } | KeyBuilder::Timestamp { values, valid, .. } => {
                (values.len() * 8) as u64 + valid.as_ref().map_or(0, |v| v.len() as u64)
            }
            KeyBuilder::Utf8(b) => (b.values_slice().len() + b.offsets_slice().len() * 4) as u64,
            KeyBuilder::LargeUtf8(b) => (b.values_slice().len() + b.offsets_slice().len() * 8) as u64,
        }
    }

    fn push_null(&mut self) {
        let len = self.len();
        match self {
            KeyBuilder::Values { values, valid } => {
                let mask = valid.get_or_insert_with(|| vec![1; len]);
                mask.push(0);
                push_zero_value(values);
            }
            KeyBuilder::Date32 { values, valid } => {
                let mask = valid.get_or_insert_with(|| vec![1; len]);
                mask.push(0);
                values.push(0);
            }
            KeyBuilder::Date64 { values, valid } | KeyBuilder::Timestamp { values, valid, .. } => {
                let mask = valid.get_or_insert_with(|| vec![1; len]);
                mask.push(0);
                values.push(0);
            }
            KeyBuilder::Utf8(b) => b.append_null(),
            KeyBuilder::LargeUtf8(b) => b.append_null(),
        }
    }

    fn push_from_values(&mut self, src: &Values<'_>, row: usize, is_valid: bool) {
        if !is_valid {
            self.push_null();
            return;
        }
        let KeyBuilder::Values { values, valid } = self else { unreachable!("mismatched KeyBuilder for Values") };
        if let Some(mask) = valid {
            mask.push(1);
        }
        values.extend(&src.slice(row..row + 1));
    }

    fn push_from_array(&mut self, array: &ArrayRef, row: usize) {
        if array.is_null(row) {
            self.push_null();
            return;
        }
        match self {
            KeyBuilder::Values { values, valid } => {
                if let Some(mask) = valid {
                    mask.push(1);
                }
                match values {
                    Values::Bool(v) => v.to_mut().push(array.as_boolean().value(row) as u8),
                    Values::Int8(v) => v.to_mut().push(array.as_primitive::<arrow::datatypes::Int8Type>().value(row)),
                    Values::Int16(v) => v.to_mut().push(array.as_primitive::<arrow::datatypes::Int16Type>().value(row)),
                    Values::Int32(v) => v.to_mut().push(array.as_primitive::<arrow::datatypes::Int32Type>().value(row)),
                    Values::Int64(v) => v.to_mut().push(array.as_primitive::<arrow::datatypes::Int64Type>().value(row)),
                    Values::UInt8(v) => v.to_mut().push(array.as_primitive::<arrow::datatypes::UInt8Type>().value(row)),
                    Values::UInt16(v) => {
                        v.to_mut().push(array.as_primitive::<arrow::datatypes::UInt16Type>().value(row))
                    }
                    Values::UInt32(v) => {
                        v.to_mut().push(array.as_primitive::<arrow::datatypes::UInt32Type>().value(row))
                    }
                    Values::UInt64(v) => {
                        v.to_mut().push(array.as_primitive::<arrow::datatypes::UInt64Type>().value(row))
                    }
                    Values::Float32(v) => {
                        v.to_mut().push(array.as_primitive::<arrow::datatypes::Float32Type>().value(row))
                    }
                    Values::Float64(v) => {
                        v.to_mut().push(array.as_primitive::<arrow::datatypes::Float64Type>().value(row))
                    }
                }
            }
            KeyBuilder::Date32 { values, valid } => {
                if let Some(mask) = valid {
                    mask.push(1);
                }
                values.push(array.as_primitive::<arrow::datatypes::Date32Type>().value(row));
            }
            KeyBuilder::Date64 { values, valid } => {
                if let Some(mask) = valid {
                    mask.push(1);
                }
                values.push(array.as_primitive::<arrow::datatypes::Date64Type>().value(row));
            }
            KeyBuilder::Timestamp { unit, values, valid, .. } => {
                if let Some(mask) = valid {
                    mask.push(1);
                }
                let val = match unit {
                    TimeUnit::Second => array.as_primitive::<arrow::datatypes::TimestampSecondType>().value(row),
                    TimeUnit::Millisecond => {
                        array.as_primitive::<arrow::datatypes::TimestampMillisecondType>().value(row)
                    }
                    TimeUnit::Microsecond => {
                        array.as_primitive::<arrow::datatypes::TimestampMicrosecondType>().value(row)
                    }
                    TimeUnit::Nanosecond => {
                        array.as_primitive::<arrow::datatypes::TimestampNanosecondType>().value(row)
                    }
                };
                values.push(val);
            }
            KeyBuilder::Utf8(b) => b.append_value(array.as_string::<i32>().value(row)),
            KeyBuilder::LargeUtf8(b) => b.append_value(array.as_string::<i64>().value(row)),
        }
    }

    fn finish(self) -> ArrayRef {
        let to_nulls = |valid: Option<Vec<u8>>| {
            valid.map(|v| NullBuffer::new(BooleanBuffer::collect_bool(v.len(), |i| v[i] != 0)))
        };
        match self {
            KeyBuilder::Values { values, valid } => values.into_arrow(valid.as_deref()),
            KeyBuilder::Date32 { values, valid } => Arc::new(Date32Array::new(values.into(), to_nulls(valid))),
            KeyBuilder::Date64 { values, valid } => Arc::new(Date64Array::new(values.into(), to_nulls(valid))),
            KeyBuilder::Timestamp { unit, tz, values, valid } => {
                let nulls = to_nulls(valid);
                match unit {
                    TimeUnit::Second => Arc::new(TimestampSecondArray::new(values.into(), nulls).with_timezone_opt(tz)),
                    TimeUnit::Millisecond => {
                        Arc::new(TimestampMillisecondArray::new(values.into(), nulls).with_timezone_opt(tz))
                    }
                    TimeUnit::Microsecond => {
                        Arc::new(TimestampMicrosecondArray::new(values.into(), nulls).with_timezone_opt(tz))
                    }
                    TimeUnit::Nanosecond => {
                        Arc::new(TimestampNanosecondArray::new(values.into(), nulls).with_timezone_opt(tz))
                    }
                }
            }
            KeyBuilder::Utf8(mut b) => Arc::new(b.finish()),
            KeyBuilder::LargeUtf8(mut b) => Arc::new(b.finish()),
        }
    }
}

fn push_zero_value(values: &mut Values<'static>) {
    match values {
        Values::Bool(v) => v.to_mut().push(0),
        Values::Int8(v) => v.to_mut().push(0),
        Values::Int16(v) => v.to_mut().push(0),
        Values::Int32(v) => v.to_mut().push(0),
        Values::Int64(v) => v.to_mut().push(0),
        Values::UInt8(v) => v.to_mut().push(0),
        Values::UInt16(v) => v.to_mut().push(0),
        Values::UInt32(v) => v.to_mut().push(0),
        Values::UInt64(v) => v.to_mut().push(0),
        Values::Float32(v) => v.to_mut().push(0.0),
        Values::Float64(v) => v.to_mut().push(0.0),
    }
}

fn push_empty_state_slot(part: &Part, values: &mut Values<'static>) {
    match part.kind {
        Kind::Sum | Kind::Count | Kind::Seen | Kind::WelfordCount | Kind::WelfordMean | Kind::WelfordM2 => {
            push_zero_value(values)
        }
        Kind::Min => match values {
            Values::Bool(v) => v.to_mut().push(1),
            Values::Int8(v) => v.to_mut().push(i8::MAX),
            Values::Int16(v) => v.to_mut().push(i16::MAX),
            Values::Int32(v) => v.to_mut().push(i32::MAX),
            Values::Int64(v) => v.to_mut().push(i64::MAX),
            Values::UInt8(v) => v.to_mut().push(u8::MAX),
            Values::UInt16(v) => v.to_mut().push(u16::MAX),
            Values::UInt32(v) => v.to_mut().push(u32::MAX),
            Values::UInt64(v) => v.to_mut().push(u64::MAX),
            Values::Float32(v) => v.to_mut().push(f32::INFINITY),
            Values::Float64(v) => v.to_mut().push(f64::INFINITY),
        },
        Kind::Max => match values {
            Values::Bool(v) => v.to_mut().push(0),
            Values::Int8(v) => v.to_mut().push(i8::MIN),
            Values::Int16(v) => v.to_mut().push(i16::MIN),
            Values::Int32(v) => v.to_mut().push(i32::MIN),
            Values::Int64(v) => v.to_mut().push(i64::MIN),
            Values::UInt8(v) => v.to_mut().push(u8::MIN),
            Values::UInt16(v) => v.to_mut().push(u16::MIN),
            Values::UInt32(v) => v.to_mut().push(u32::MIN),
            Values::UInt64(v) => v.to_mut().push(u64::MIN),
            Values::Float32(v) => v.to_mut().push(f32::NEG_INFINITY),
            Values::Float64(v) => v.to_mut().push(f64::NEG_INFINITY),
        },
    }
}

/// Encodes one primitive/bool cell at `row` into `buf` (returns `false` if null and `drop_nulls` is true).
fn encode_value(values: &Values<'_>, valid: Option<&[u8]>, row: usize, drop_nulls: bool, buf: &mut Vec<u8>) -> bool {
    if valid.is_some_and(|v| v[row] == 0) {
        if drop_nulls {
            return false;
        }
        buf.push(0);
        return true;
    }
    buf.push(1);
    match values {
        Values::Bool(v) => buf.push(v[row]),
        Values::Int8(v) => buf.extend_from_slice(&v[row].to_le_bytes()),
        Values::Int16(v) => buf.extend_from_slice(&v[row].to_le_bytes()),
        Values::Int32(v) => buf.extend_from_slice(&v[row].to_le_bytes()),
        Values::Int64(v) => buf.extend_from_slice(&v[row].to_le_bytes()),
        Values::UInt8(v) => buf.extend_from_slice(&v[row].to_le_bytes()),
        Values::UInt16(v) => buf.extend_from_slice(&v[row].to_le_bytes()),
        Values::UInt32(v) => buf.extend_from_slice(&v[row].to_le_bytes()),
        Values::UInt64(v) => buf.extend_from_slice(&v[row].to_le_bytes()),
        Values::Float32(v) => {
            let x = v[row];
            let bits = if x.is_nan() {
                f32::NAN.to_bits()
            } else if x == 0.0 {
                0u32
            } else {
                x.to_bits()
            };
            buf.extend_from_slice(&bits.to_le_bytes());
        }
        Values::Float64(v) => {
            let x = v[row];
            let bits = if x.is_nan() {
                f64::NAN.to_bits()
            } else if x == 0.0 {
                0u64
            } else {
                x.to_bits()
            };
            buf.extend_from_slice(&bits.to_le_bytes());
        }
    }
    true
}

/// Encodes one element of an Arrow array at `row` into `buf` (returns `false` if null and `drop_nulls` is true).
fn encode_array(array: &ArrayRef, row: usize, drop_nulls: bool, buf: &mut Vec<u8>) -> bool {
    if array.is_null(row) {
        if drop_nulls {
            return false;
        }
        buf.push(0);
        return true;
    }
    buf.push(1);
    match array.data_type() {
        DataType::Boolean => buf.push(array.as_boolean().value(row) as u8),
        DataType::Int8 => {
            buf.extend_from_slice(&array.as_primitive::<arrow::datatypes::Int8Type>().value(row).to_le_bytes())
        }
        DataType::Int16 => {
            buf.extend_from_slice(&array.as_primitive::<arrow::datatypes::Int16Type>().value(row).to_le_bytes())
        }
        DataType::Int32 => {
            buf.extend_from_slice(&array.as_primitive::<arrow::datatypes::Int32Type>().value(row).to_le_bytes())
        }
        DataType::Int64 => {
            buf.extend_from_slice(&array.as_primitive::<arrow::datatypes::Int64Type>().value(row).to_le_bytes())
        }
        DataType::UInt8 => {
            buf.extend_from_slice(&array.as_primitive::<arrow::datatypes::UInt8Type>().value(row).to_le_bytes())
        }
        DataType::UInt16 => {
            buf.extend_from_slice(&array.as_primitive::<arrow::datatypes::UInt16Type>().value(row).to_le_bytes())
        }
        DataType::UInt32 => {
            buf.extend_from_slice(&array.as_primitive::<arrow::datatypes::UInt32Type>().value(row).to_le_bytes())
        }
        DataType::UInt64 => {
            buf.extend_from_slice(&array.as_primitive::<arrow::datatypes::UInt64Type>().value(row).to_le_bytes())
        }
        DataType::Float32 => {
            let x = array.as_primitive::<arrow::datatypes::Float32Type>().value(row);
            let bits = if x.is_nan() {
                f32::NAN.to_bits()
            } else if x == 0.0 {
                0u32
            } else {
                x.to_bits()
            };
            buf.extend_from_slice(&bits.to_le_bytes());
        }
        DataType::Float64 => {
            let x = array.as_primitive::<arrow::datatypes::Float64Type>().value(row);
            let bits = if x.is_nan() {
                f64::NAN.to_bits()
            } else if x == 0.0 {
                0u64
            } else {
                x.to_bits()
            };
            buf.extend_from_slice(&bits.to_le_bytes());
        }
        DataType::Date32 => {
            buf.extend_from_slice(&array.as_primitive::<arrow::datatypes::Date32Type>().value(row).to_le_bytes())
        }
        DataType::Date64 => {
            buf.extend_from_slice(&array.as_primitive::<arrow::datatypes::Date64Type>().value(row).to_le_bytes())
        }
        DataType::Timestamp(unit, _) => {
            let val = match unit {
                TimeUnit::Second => array.as_primitive::<arrow::datatypes::TimestampSecondType>().value(row),
                TimeUnit::Millisecond => array.as_primitive::<arrow::datatypes::TimestampMillisecondType>().value(row),
                TimeUnit::Microsecond => array.as_primitive::<arrow::datatypes::TimestampMicrosecondType>().value(row),
                TimeUnit::Nanosecond => array.as_primitive::<arrow::datatypes::TimestampNanosecondType>().value(row),
            };
            buf.extend_from_slice(&val.to_le_bytes());
        }
        DataType::Utf8 => {
            let s = array.as_string::<i32>().value(row).as_bytes();
            buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
            buf.extend_from_slice(s);
        }
        DataType::LargeUtf8 => {
            let s = array.as_string::<i64>().value(row).as_bytes();
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s);
        }
        other => unreachable!("unsupported key type {other}"),
    }
    true
}

struct HashGroup {
    map: HashMap<Box<[u8]>, u32>,
    keys: Vec<KeyBuilder>,
    parts: Vec<Values<'static>>,
    key_bytes_in_map: u64,
}

impl HashGroup {
    fn new(key_schema: &Schema, parts: &[Part]) -> Self {
        HashGroup {
            map: HashMap::new(),
            keys: key_schema.fields().iter().map(|f| KeyBuilder::new(f.data_type())).collect(),
            parts: parts.iter().map(|p| Values::with_capacity(p.value_type, 0)).collect(),
            key_bytes_in_map: 0,
        }
    }

    fn bytes(&self) -> u64 {
        let map_overhead = (self.map.capacity() * (size_of::<Box<[u8]>>() + 8)) as u64 + self.key_bytes_in_map;
        let keys_bytes: u64 = self.keys.iter().map(KeyBuilder::bytes).sum();
        let state_bytes: u64 = self.parts.iter().map(Values::bytes).sum();
        map_overhead + keys_bytes + state_bytes
    }

    fn into_state(self, group: u32, key_schema: &SchemaRef) -> Result<State> {
        let key_arrays: Vec<ArrayRef> = self.keys.into_iter().map(KeyBuilder::finish).collect();
        let batch = RecordBatch::try_new(key_schema.clone(), key_arrays)?;
        Ok(State { group, block: None, columns: self.parts, keys: Some(batch), slots: None, lease: Lease::none() })
    }
}

/// Hash-table reduction implementing [`Reduction`] for general keys and multi-column `group_by`.
pub(crate) struct HashFold {
    spec: Arc<ReductionSpec>,
    layout: Layout,
    key_parts: Vec<HashKeyPart>,
    key_schema: SchemaRef,
    table_schema: SchemaRef,
    closes: Arc<[Rank]>,
    groups: Vec<Option<HashGroup>>,
    /// Reusable per-strip scratch buffers.
    key_buf: Vec<u8>,
    slots_buf: Vec<u32>,
    rows_buf: Vec<u8>,
    masks: Vec<Vec<u8>>,
}

impl HashFold {
    pub(crate) fn new(spec: Arc<ReductionSpec>, layout: Layout, closes: Arc<[Rank]>) -> Result<Self> {
        let (key_parts, key_schema) = hash_parts(&spec)?;
        let table_schema =
            spec.table_schema().ok_or_else(|| Error::internal("hash reduction without a table schema"))?;
        let groups = (0..spec.groups).map(|_| None).collect();
        Ok(HashFold {
            spec,
            layout,
            key_parts,
            key_schema,
            table_schema,
            closes,
            groups,
            key_buf: Vec::with_capacity(64),
            slots_buf: Vec::new(),
            rows_buf: Vec::new(),
            masks: Vec::new(),
        })
    }

    fn does_not_fit(&self, part: usize) -> Error {
        let reads = |(_, from): &(&nautilus_core::physical::Aggregate, &Source)| from.values == part;
        let name = self.spec.aggregates.iter().zip(&self.layout.sources).find(reads).map(|(a, _)| a.name.as_str());
        let (name, Part { kind, value_type, .. }) = (name.unwrap_or("rows"), self.layout.parts[part]);
        let (what, help) = match kind {
            Kind::Count => ("count", "cast it to a wider type"),
            _ => ("sum", "cast the column to float64"),
        };
        Error::data(format!("{name}: a {what} does not fit into {}; {help}", value_type.name()))
    }
}

impl Reduction for HashFold {
    fn update(&mut self, strip: &Strip<'_>) -> Result<()> {
        if strip.cells.len() > nautilus_core::STRIP_CELLS {
            return Err(Error::internal("strip exceeds STRIP_CELLS"));
        }
        let len = strip.cells.len();
        let group_idx = self.spec.group_of_item[strip.chunk.item as usize] as usize;
        let drop_nulls = self.spec.drop_nulls;
        let origin = self.spec.grid.origin(strip.chunk.item, strip.chunk.block);
        let dims = strip.chunk.shape.len();

        let group = self.groups[group_idx].get_or_insert_with(|| HashGroup::new(&self.key_schema, &self.layout.parts));

        self.slots_buf.clear();
        self.slots_buf.resize(len, 0);
        self.rows_buf.clear();
        self.rows_buf.resize(len, 0);
        let mut any_kept = false;

        for row in 0..len {
            if strip.selected.is_some_and(|sel| sel[row] == 0) {
                continue;
            }
            let chunk_cell = strip.cells.start + row;
            self.key_buf.clear();
            let mut valid_key = true;
            for part in &self.key_parts {
                let ok = match part {
                    HashKeyPart::Cell { column, .. } => {
                        let col = &strip.columns[*column];
                        encode_value(&col.values, col.valid.as_deref(), row, drop_nulls, &mut self.key_buf)
                    }
                    HashKeyPart::Extra { index, .. } => {
                        encode_array(&strip.chunk.extra[*index], chunk_cell, drop_nulls, &mut self.key_buf)
                    }
                    HashKeyPart::Axis { dimension, values } => {
                        let p = strip.chunk.shape.place(chunk_cell).plus(&strip.chunk.offset);
                        let coord = (origin[*dimension] + p[*dimension] as u64) as usize;
                        encode_array(values, coord, drop_nulls, &mut self.key_buf)
                    }
                    HashKeyPart::Raster(labels) => {
                        let p = strip.chunk.shape.place(chunk_cell).plus(&strip.chunk.offset);
                        let r = (origin[dims - 2] + p[dims - 2] as u64) as usize;
                        let c = (origin[dims - 1] + p[dims - 1] as u64) as usize;
                        let g = labels.runs(r, c..c + 1).next().map(|(_, _, g)| g).unwrap_or(KeyLayout::MISSING);
                        if g == KeyLayout::MISSING {
                            if drop_nulls {
                                false
                            } else {
                                self.key_buf.push(0);
                                true
                            }
                        } else {
                            encode_array(&labels.values, g as usize, drop_nulls, &mut self.key_buf)
                        }
                    }
                };
                if !ok {
                    valid_key = false;
                    break;
                }
            }
            if !valid_key {
                continue;
            }
            let slot = if let Some(&existing) = group.map.get(self.key_buf.as_slice()) {
                existing
            } else {
                let slot = group.map.len() as u32;
                let boxed: Box<[u8]> = self.key_buf.as_slice().into();
                group.key_bytes_in_map += boxed.len() as u64;
                group.map.insert(boxed, slot);
                // Append the new key's values to the typed builders.
                for (builder, part) in group.keys.iter_mut().zip(&self.key_parts) {
                    match part {
                        HashKeyPart::Cell { column, .. } => {
                            let col = &strip.columns[*column];
                            let is_valid = col.valid.as_deref().is_none_or(|v| v[row] != 0);
                            builder.push_from_values(&col.values, row, is_valid);
                        }
                        HashKeyPart::Extra { index, .. } => {
                            builder.push_from_array(&strip.chunk.extra[*index], chunk_cell);
                        }
                        HashKeyPart::Axis { dimension, values } => {
                            let p = strip.chunk.shape.place(chunk_cell).plus(&strip.chunk.offset);
                            let coord = (origin[*dimension] + p[*dimension] as u64) as usize;
                            builder.push_from_array(values, coord);
                        }
                        HashKeyPart::Raster(labels) => {
                            let p = strip.chunk.shape.place(chunk_cell).plus(&strip.chunk.offset);
                            let r = (origin[dims - 2] + p[dims - 2] as u64) as usize;
                            let c = (origin[dims - 1] + p[dims - 1] as u64) as usize;
                            let g = labels.runs(r, c..c + 1).next().map(|(_, _, g)| g).unwrap_or(KeyLayout::MISSING);
                            if g == KeyLayout::MISSING {
                                builder.push_null();
                            } else {
                                builder.push_from_array(&labels.values, g as usize);
                            }
                        }
                    }
                }
                // Append one initialized slot to every state array.
                for (part_spec, state_vals) in self.layout.parts.iter().zip(&mut group.parts) {
                    push_empty_state_slot(part_spec, state_vals);
                }
                slot
            };
            self.slots_buf[row] = slot;
            self.rows_buf[row] = 1;
            any_kept = true;
        }

        if !any_kept {
            return Ok(());
        }

        let rows = Some(&self.rows_buf[..]);
        let slots = Slots::Index(&self.slots_buf);
        self.masks.resize_with(strip.columns.len(), Vec::new);
        for (column, mask) in strip.columns.iter().zip(&mut self.masks) {
            if let Some(valid) = &column.valid {
                mask.clear();
                mask.extend(self.rows_buf.iter().zip(valid.iter()).map(|(a, b)| a & b));
            }
        }

        let mut parts = self.layout.parts.iter().zip(&mut group.parts).enumerate().peekable();
        while let Some((at, (part, state))) = parts.next() {
            let column = part.column.map(|column| (&strip.columns[column], &self.masks[column]));
            let kept = match column {
                Some((Column { valid: Some(_), .. }, mask)) => Some(&mask[..]),
                _ => rows,
            };
            let mean = |(_, (next, _)): &(usize, (&Part, &mut Values<'static>))| {
                (part.kind, part.value_type) == (Kind::Count, ValueType::Int64)
                    && **next == Part { kind: Kind::Sum, column: part.column, value_type: ValueType::Float64 }
            };
            if let (Some((column, _)), Some((_, (_, sums)))) = (column, parts.next_if(mean)) {
                kernels::sum_and_count(slots, kept, &column.values, sums, state);
                continue;
            }
            if part.kind == Kind::WelfordCount {
                let Some((column, _)) = column else { return Err(Error::internal("welford without column")) };
                let (_, (_, means)) = parts.next().ok_or_else(|| Error::internal("missing welford mean"))?;
                let (_, (_, m2s)) = parts.next().ok_or_else(|| Error::internal("missing welford m2"))?;
                kernels::welford_update(slots, kept, &column.values, state, means, m2s);
                continue;
            }
            let fits = match (part.kind, column) {
                (Kind::Count, _) => kernels::count(slots, kept, len, state),
                (Kind::Seen, _) => {
                    kernels::see(slots, kept, len, state);
                    true
                }
                (Kind::Sum, Some((column, _))) => kernels::sum(slots, kept, &column.values, state),
                (Kind::Min, Some((column, _))) => {
                    kernels::extreme::<false>(slots, kept, &column.values, state);
                    true
                }
                (Kind::Max, Some((column, _))) => {
                    kernels::extreme::<true>(slots, kept, &column.values, state);
                    true
                }
                (Kind::WelfordCount | Kind::WelfordMean | Kind::WelfordM2, _) => {
                    return Err(Error::internal("unexpected standalone welford part"));
                }
                (_, None) => return Err(Error::internal("a part without a column")),
            };
            if !fits {
                return Err(self.does_not_fit(at));
            }
        }
        Ok(())
    }

    fn merge(&mut self, state: State) -> Result<()> {
        let group_idx = state.group as usize;
        if state.block.is_some() || group_idx >= self.groups.len() {
            return Err(Error::internal("a state of another hash reduction"));
        }
        let Some(keys_batch) = state.keys else {
            return Err(Error::internal("hash reduction merge received state without keys"));
        };
        let n = keys_batch.num_rows();
        if n == 0 {
            return Ok(());
        }
        if state.columns.len() != self.layout.parts.len()
            || state.columns.iter().zip(&self.layout.parts).any(|(c, p)| c.value_type() != p.value_type || c.len() != n)
        {
            return Err(Error::internal("a state of another hash reduction"));
        }
        let group = self.groups[group_idx].get_or_insert_with(|| HashGroup::new(&self.key_schema, &self.layout.parts));
        let drop_nulls = self.spec.drop_nulls;

        // Map each incoming row to its destination slot in `group`.
        let mut dst_slots = Vec::with_capacity(n);
        for row in 0..n {
            self.key_buf.clear();
            for col in keys_batch.columns() {
                encode_array(col, row, drop_nulls, &mut self.key_buf);
            }
            let slot = if let Some(&existing) = group.map.get(self.key_buf.as_slice()) {
                existing
            } else {
                let slot = group.map.len() as u32;
                let boxed: Box<[u8]> = self.key_buf.as_slice().into();
                group.key_bytes_in_map += boxed.len() as u64;
                group.map.insert(boxed, slot);
                for (builder, col) in group.keys.iter_mut().zip(keys_batch.columns()) {
                    builder.push_from_array(col, row);
                }
                for (part_spec, state_vals) in self.layout.parts.iter().zip(&mut group.parts) {
                    push_empty_state_slot(part_spec, state_vals);
                }
                slot
            };
            dst_slots.push(slot);
        }

        // Merge incoming state columns into destination slots.
        let mut iter = self.layout.parts.iter().zip(&mut group.parts).zip(&state.columns).enumerate();
        while let Some((at, ((part, into), from))) = iter.next() {
            match part.kind {
                Kind::Sum | Kind::Count => {
                    if !merge_add_indexed(into, from, &dst_slots) {
                        return Err(self.does_not_fit(at));
                    }
                }
                Kind::Min => kernels::extreme::<false>(Slots::Index(&dst_slots), None, from, into),
                Kind::Max | Kind::Seen => kernels::extreme::<true>(Slots::Index(&dst_slots), None, from, into),
                Kind::WelfordCount => {
                    let (_, ((_, mean_into), mean_from)) =
                        iter.next().ok_or_else(|| Error::internal("missing welford mean in hash merge"))?;
                    let (_, ((_, m2_into), m2_from)) =
                        iter.next().ok_or_else(|| Error::internal("missing welford m2 in hash merge"))?;
                    merge_welford_indexed(into, mean_into, m2_into, from, mean_from, m2_from, &dst_slots);
                }
                Kind::WelfordMean | Kind::WelfordM2 => {
                    return Err(Error::internal("unexpected standalone welford part in hash merge"));
                }
            }
        }
        Ok(())
    }

    fn close(&mut self, mark: Rank) -> Result<Vec<State>> {
        let mut states = vec![];
        for (group, (slot, &rank)) in self.groups.iter_mut().zip(self.closes.iter()).enumerate() {
            if rank <= mark
                && let Some(built) = slot.take()
            {
                states.push(built.into_state(group as u32, &self.key_schema)?);
            }
        }
        Ok(states)
    }

    fn take(&mut self, group: u32) -> Option<State> {
        let built = self.groups.get_mut(group as usize)?.take()?;
        built.into_state(group, &self.key_schema).ok()
    }

    fn finish(&self, state: State) -> Result<ResultPart> {
        let Some(keys_batch) = state.keys else {
            return Err(Error::internal("hash reduction finish received state without keys"));
        };
        let n = keys_batch.num_rows();
        if n == 0 {
            return Ok(ResultPart {
                data: ResultData::Table(RecordBatch::new_empty(self.table_schema.clone())),
                lease: state.lease,
            });
        }
        let of_group = UInt32Array::from(vec![state.group; n]);
        let mut out_columns: Vec<ArrayRef> = Vec::with_capacity(self.table_schema.fields().len());
        for (_, values) in &self.spec.group_keys {
            out_columns.push(take(values, &of_group, None)?);
        }
        out_columns.extend(keys_batch.columns().iter().cloned());

        let mut parts: Vec<_> = state.columns.into_iter().map(Some).collect();
        let mut results: Vec<Option<ArrayRef>> = vec![None; self.spec.aggregates.len()];
        for at in finishing_order(&self.spec) {
            let (aggregate, Source { values, marks, last }) = (&self.spec.aggregates[at], self.layout.sources[at]);
            let valid = (aggregate.function != Function::Count).then(|| {
                let mut valid = vec![0; n];
                match aggregate.function {
                    Function::Var | Function::Std => {
                        if let Some(counts) = &parts[marks] {
                            kernels::mark_at_least(counts, 2, &mut valid);
                        }
                    }
                    Function::VarPop | Function::StdPop => {
                        if let Some(counts) = &parts[marks] {
                            kernels::mark_at_least(counts, 1, &mut valid);
                        }
                    }
                    _ => {
                        parts[marks].iter().for_each(|marks| kernels::mark(marks, &mut valid));
                    }
                }
                valid
            });
            let part = if last { parts[values].take() } else { parts[values].clone() };
            let mut part = part.ok_or_else(|| Error::internal("a part was taken before its last reader"))?;
            match (aggregate.function, &parts[marks]) {
                (Function::Mean, Some(counts)) => kernels::divide(&mut part, counts),
                (Function::Var, Some(counts)) => kernels::welford_finish(&mut part, counts, 1, false),
                (Function::VarPop, Some(counts)) => kernels::welford_finish(&mut part, counts, 0, false),
                (Function::Std, Some(counts)) => kernels::welford_finish(&mut part, counts, 1, true),
                (Function::StdPop, Some(counts)) => kernels::welford_finish(&mut part, counts, 0, true),
                _ => {}
            }
            if part.value_type() != aggregate.result {
                part = kernels::cast(&part, valid.as_deref(), aggregate.result).ok_or_else(|| {
                    let (name, to) = (&aggregate.name, aggregate.result.name());
                    Error::data(format!("{name}: a value does not fit into {to}; cast it to a wider type"))
                })?;
            }
            results[at] = Some(part.into_arrow(valid.as_deref()));
        }
        out_columns.extend(results.into_iter().flatten());
        let batch = RecordBatch::try_new(self.table_schema.clone(), out_columns)?;
        Ok(ResultPart { data: ResultData::Table(batch), lease: state.lease })
    }

    fn state_bytes(&self) -> u64 {
        self.groups.iter().flatten().map(HashGroup::bytes).sum()
    }
}

fn merge_add_indexed(into: &mut Values<'static>, from: &Values<'_>, dst: &[u32]) -> bool {
    let mut overflow = false;
    macro_rules! add_int {
        ($variant:ident) => {
            if let (Values::$variant(i), Values::$variant(f)) = (&mut *into, from) {
                let i = i.to_mut();
                for (&val, &slot) in f.iter().zip(dst) {
                    let (sum, ov) = i[slot as usize].overflowing_add(val);
                    i[slot as usize] = sum;
                    overflow |= ov;
                }
                return !overflow;
            }
        };
    }
    macro_rules! add_float {
        ($variant:ident) => {
            if let (Values::$variant(i), Values::$variant(f)) = (&mut *into, from) {
                let i = i.to_mut();
                for (&val, &slot) in f.iter().zip(dst) {
                    i[slot as usize] += val;
                }
                return true;
            }
        };
    }
    add_int!(Int8);
    add_int!(Int16);
    add_int!(Int32);
    add_int!(Int64);
    add_int!(UInt8);
    add_int!(UInt16);
    add_int!(UInt32);
    add_int!(UInt64);
    add_float!(Float32);
    add_float!(Float64);
    unreachable!("unexpected type in merge_add_indexed")
}

fn merge_welford_indexed(
    n_a: &mut Values<'static>,
    mean_a: &mut Values<'static>,
    m2_a: &mut Values<'static>,
    n_b: &Values<'_>,
    mean_b: &Values<'_>,
    m2_b: &Values<'_>,
    dst: &[u32],
) {
    let (
        Values::Int64(n_a),
        Values::Float64(mean_a),
        Values::Float64(m2_a),
        Values::Int64(n_b),
        Values::Float64(mean_b),
        Values::Float64(m2_b),
    ) = (n_a, mean_a, m2_a, n_b, mean_b, m2_b)
    else {
        unreachable!("welford merge requires (int64, float64, float64)")
    };
    let (n_a, mean_a, m2_a) = (n_a.to_mut(), mean_a.to_mut(), m2_a.to_mut());
    for (src_i, &slot) in dst.iter().enumerate() {
        let nb = n_b[src_i];
        if nb == 0 {
            continue;
        }
        let d = slot as usize;
        let na = n_a[d];
        if na == 0 {
            n_a[d] = nb;
            mean_a[d] = mean_b[src_i];
            m2_a[d] = m2_b[src_i];
            continue;
        }
        let total = na + nb;
        let delta = mean_b[src_i] - mean_a[d];
        let (naf, nbf, totf) = (na as f64, nb as f64, total as f64);
        mean_a[d] += delta * (nbf / totf);
        m2_a[d] += m2_b[src_i] + delta * delta * (naf * nbf / totf);
        n_a[d] = total;
    }
}
