//! Typed arrays of cells, and the column that says which of them are missing.

use std::borrow::Cow;
use std::sync::Arc;

use arrow::array::{ArrayRef, ArrowPrimitiveType, BooleanArray, PrimitiveArray};
use arrow::buffer::{BooleanBuffer, NullBuffer};
use arrow::datatypes as at;
use serde::{Deserialize, Serialize};

use crate::Shape;

// Files store cells in this order, and `Values::as_bytes` hands them over as they are.
const _: () = assert!(cfg!(target_endian = "little"));

macro_rules! value_types {
    ($($variant:ident $native:ty, $arrow:ident, $name:literal;)*) => {
        /// The type of one cell. The serialized names are those of numpy and pyarrow.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
        pub enum ValueType {
            /// Stored as one byte, 0 or 1.
            #[serde(rename = "bool")]
            Bool,
            $(#[allow(missing_docs)] #[serde(rename = $name)] $variant,)*
        }

        impl ValueType {
            /// Bytes of one cell.
            pub fn size(self) -> usize {
                match self { ValueType::Bool => 1, $(ValueType::$variant => size_of::<$native>(),)* }
            }
            /// The name in a plan, such as `uint16`.
            pub fn name(self) -> &'static str {
                match self { ValueType::Bool => "bool", $(ValueType::$variant => $name,)* }
            }
            /// Whether this is an integer type (signed or unsigned, not bool or float).
            pub fn is_integer(self) -> bool {
                !matches!(self, ValueType::Bool | ValueType::Float32 | ValueType::Float64)
            }
            /// The type of an Arrow column that holds such cells.
            pub fn arrow(self) -> at::DataType {
                match self { ValueType::Bool => at::DataType::Boolean, $(ValueType::$variant => at::$arrow::DATA_TYPE,)* }
            }
            /// `None` for Arrow types that no cell has, such as text.
            pub fn from_arrow(data_type: &at::DataType) -> Option<Self> {
                match data_type {
                    at::DataType::Boolean => Some(ValueType::Bool),
                    $(d if *d == at::$arrow::DATA_TYPE => Some(ValueType::$variant),)*
                    _ => None,
                }
            }
        }

        /// The cells of a column, borrowed from a decoder's buffer or owned.
        #[derive(Clone, Debug)]
        pub enum Values<'a> {
            /// One byte a cell, 0 or 1 and nothing else.
            Bool(Cow<'a, [u8]>),
            $(#[allow(missing_docs)] $variant(Cow<'a, [$native]>),)*
        }

        /// Runs `$body` with `$slice` bound to the typed slice of a [`Values`], whatever its type.
        #[macro_export]
        macro_rules! each_type {
            ($values:expr, $slice:ident => $body:expr) => {
                match $values {
                    $crate::Values::Bool($slice) => $body,
                    $($crate::Values::$variant($slice) => $body,)*
                }
            };
        }

        impl<'a> Values<'a> {
            /// The type of the cells.
            pub fn value_type(&self) -> ValueType {
                match self { Values::Bool(_) => ValueType::Bool, $(Values::$variant(_) => ValueType::$variant,)* }
            }
            /// Number of values.
            pub fn len(&self) -> usize {
                each_type!(self, v => v.len())
            }
            /// Whether there are none.
            pub fn is_empty(&self) -> bool {
                self.len() == 0
            }
            /// Bytes the values take.
            pub fn bytes(&self) -> u64 {
                (self.len() * self.value_type().size()) as u64
            }
            /// Some of the values, without a copy.
            pub fn slice(&self, range: std::ops::Range<usize>) -> Values<'_> {
                match self {
                    Values::Bool(v) => Values::Bool(Cow::Borrowed(&v[range])),
                    $(Values::$variant(v) => Values::$variant(Cow::Borrowed(&v[range])),)*
                }
            }
            /// No values yet, with room for `cells`.
            pub fn with_capacity(value_type: ValueType, cells: usize) -> Values<'static> {
                match value_type {
                    ValueType::Bool => Values::Bool(Cow::Owned(Vec::with_capacity(cells))),
                    $(ValueType::$variant => Values::$variant(Cow::Owned(Vec::with_capacity(cells))),)*
                }
            }
            /// This many zeros, for a buffer that a decoder fills.
            pub fn zeros(value_type: ValueType, cells: usize) -> Values<'static> {
                match value_type {
                    ValueType::Bool => Values::Bool(vec![0; cells].into()),
                    $(ValueType::$variant => Values::$variant(vec![<$native>::default(); cells].into()),)*
                }
            }
            /// The memory of the values: little-endian, as the formats store them.
            pub fn as_bytes(&self) -> &[u8] {
                // SAFETY: no type here has padding, and the slice covers exactly the same memory.
                each_type!(self, v => unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(&v[..])) })
            }
            /// The memory of the values, to write to. Copies them first if they were borrowed. Whoever writes bools
            /// must write 0 or 1.
            pub fn as_bytes_mut(&mut self) -> &mut [u8] {
                each_type!(self, v => {
                    let v = v.to_mut();
                    // SAFETY: any bytes are a value of each type here, and the slice covers exactly the same memory.
                    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), size_of_val(&v[..])) }
                })
            }
            /// Writes 0 to `valid` for the cells that have one of the values in `missing`, which must have the same
            /// type, and 1 for the others. Returns whether there is a 0. A NaN in `missing` is every NaN.
            pub fn mark_missing(&self, missing: &Values<'_>, valid: &mut [u8]) -> bool {
                valid.fill(1);
                match (self, missing) {
                    (Values::Bool(cells), Values::Bool(missing)) => mark(cells, missing, valid),
                    $((Values::$variant(cells), Values::$variant(missing)) => mark(cells, missing, valid),)*
                    (v, m) => panic!("{} marks nothing in {}", m.value_type().name(), v.value_type().name()),
                }
                valid.contains(&0)
            }
            /// Appends `more`, which must have the same type.
            pub fn extend(&mut self, more: &Values<'_>) {
                match (self, more) {
                    (Values::Bool(v), Values::Bool(m)) => v.to_mut().extend_from_slice(m),
                    $((Values::$variant(v), Values::$variant(m)) => v.to_mut().extend_from_slice(m),)*
                    (v, m) => panic!("{} values cannot follow {}", m.value_type().name(), v.value_type().name()),
                }
            }
            /// The cells as an Arrow array. `valid` is as in [`Column::valid`].
            pub fn to_arrow(&self, valid: Option<&[u8]>) -> ArrayRef {
                let nulls = valid.map(|v| NullBuffer::new(BooleanBuffer::collect_bool(v.len(), |i| v[i] != 0)));
                match self {
                    Values::Bool(v) => {
                        Arc::new(BooleanArray::new(BooleanBuffer::collect_bool(v.len(), |i| v[i] != 0), nulls))
                    }
                    $(Values::$variant(v) => Arc::new(PrimitiveArray::<at::$arrow>::new(v.to_vec().into(), nulls)),)*
                }
            }
            /// Consumes the cells into an Arrow array without copying when owned. `valid` is as in [`Column::valid`].
            pub fn into_arrow(self, valid: Option<&[u8]>) -> ArrayRef {
                let nulls = valid.map(|v| NullBuffer::new(BooleanBuffer::collect_bool(v.len(), |i| v[i] != 0)));
                match self {
                    Values::Bool(v) => {
                        Arc::new(BooleanArray::new(BooleanBuffer::collect_bool(v.len(), |i| v[i] != 0), nulls))
                    }
                    $(Values::$variant(v) => Arc::new(PrimitiveArray::<at::$arrow>::new(v.into_owned().into(), nulls)),)*
                }
            }
        }

        $(impl Native for $native {
            const TYPE: ValueType = ValueType::$variant;
            fn is_nan(self) -> bool {
                #[allow(clippy::eq_op)]
                {
                    self != self
                }
            }
            fn slice<'a>(values: &'a Values<'_>) -> Option<&'a [Self]> {
                match values { Values::$variant(v) => Some(v), _ => None }
            }
            fn slice_mut<'a>(values: &'a mut Values<'_>) -> Option<&'a mut Vec<Self>> {
                match values { Values::$variant(v) => Some(v.to_mut()), _ => None }
            }
            fn values<'a>(cells: impl Into<Cow<'a, [Self]>>) -> Values<'a> {
                Values::$variant(cells.into())
            }
        })*
    };
}

fn mark<T: Copy + PartialEq>(cells: &[T], missing: &[T], valid: &mut [u8]) {
    for value in missing {
        // Only a NaN is unequal to itself.
        #[allow(clippy::eq_op)]
        if value == value {
            valid.iter_mut().zip(cells).for_each(|(valid, cell)| *valid &= (cell != value) as u8);
        } else {
            valid.iter_mut().zip(cells).for_each(|(valid, cell)| *valid &= (cell == cell) as u8);
        }
    }
}

value_types! {
    Int8 i8, Int8Type, "int8";
    Int16 i16, Int16Type, "int16";
    Int32 i32, Int32Type, "int32";
    Int64 i64, Int64Type, "int64";
    UInt8 u8, UInt8Type, "uint8";
    UInt16 u16, UInt16Type, "uint16";
    UInt32 u32, UInt32Type, "uint32";
    UInt64 u64, UInt64Type, "uint64";
    Float32 f32, Float32Type, "float32";
    Float64 f64, Float64Type, "float64";
}

/// A number or a bool as a header, a document or a plan writes it, before it is known which type its cells have.
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(missing_docs)]
pub enum Scalar {
    Bool(bool),
    Int(i128),
    Float(f64),
}

impl Scalar {
    /// Reads a number written as text, NaN and infinities included.
    pub fn parse(text: &str) -> Option<Scalar> {
        text.parse().map(Scalar::Int).ok().or_else(|| text.parse().map(Scalar::Float).ok())
    }
}

impl ValueType {
    /// One cell with this value; `None` if no cell of the type can have it. A float takes the nearest value it has, and
    /// 0 and 1 are false and true, as files write them.
    pub fn cell(self, value: Scalar) -> Option<Values<'static>> {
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
            ($($variant:ident $native:ty),*) => {
                match (self, value) {
                    (ValueType::Bool, Scalar::Bool(value)) => Values::Bool(vec![value as u8].into()),
                    (ValueType::Bool, _) => Values::Bool(vec![u8::try_from(int?).ok().filter(|bit| *bit < 2)?].into()),
                    (ValueType::Float32, _) => Values::Float32(vec![float? as f32].into()),
                    (ValueType::Float64, _) => Values::Float64(vec![float?].into()),
                    $((ValueType::$variant, _) => Values::$variant(vec![<$native>::try_from(int?).ok()?].into()),)*
                }
            };
        }
        Some(int!(Int8 i8, Int16 i16, Int32 i32, Int64 i64, UInt8 u8, UInt16 u16, UInt32 u32, UInt64 u64))
    }
}

/// A Rust type that a cell can have, for code that is generic over it.
pub trait Native: Copy + Send + Sync + 'static {
    /// The matching type. `u8` is [`ValueType::UInt8`], never `Bool`.
    const TYPE: ValueType;
    /// Whether this value is NaN (always `false` for integers).
    fn is_nan(self) -> bool;
    /// The cells, if they have this type.
    fn slice<'a>(values: &'a Values<'_>) -> Option<&'a [Self]>;
    /// The cells to write to, if they have this type. Copies them first if they were borrowed.
    fn slice_mut<'a>(values: &'a mut Values<'_>) -> Option<&'a mut Vec<Self>>;
    /// A slice or a vector as [`Values`].
    fn values<'a>(cells: impl Into<Cow<'a, [Self]>>) -> Values<'a>;
}

/// One column of a chunk or a strip.
#[derive(Clone, Debug)]
pub struct Column<'a> {
    /// The cells, in row-major order. What stands in a missing cell is not defined, and nobody may let it reach a
    /// result.
    pub values: Values<'a>,
    /// One byte per value, 0 for a missing one and 1 for the others. `None` says that nothing can be missing, which
    /// spares every kernel after it the mask, so a producer that has no missing cells should say so.
    pub valid: Option<Cow<'a, [u8]>>,
    /// How many cells of the chunk one value covers, per dimension: 2 x 2 for a band of half the resolution. Then
    /// `values` has as many times fewer entries. All ones in strips and in everything after the scan.
    pub repeat: Shape,
}

impl<'a> Column<'a> {
    /// A column with one value per cell and nothing missing.
    pub fn dense(values: Values<'a>, dimensions: usize) -> Self {
        Column { values, valid: None, repeat: Shape::ones(dimensions) }
    }
    /// Some of the values with their mask, without a copy.
    pub fn slice(&self, range: std::ops::Range<usize>) -> Column<'_> {
        let valid = self.valid.as_ref().map(|valid| Cow::Borrowed(&valid[range.clone()]));
        Column { values: self.values.slice(range), valid, repeat: self.repeat }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cell_has_a_value_only_if_its_type_can_hold_it() {
        let cell =
            |of: ValueType, text: &str| of.cell(Scalar::parse(text).unwrap()).map(|cell| cell.as_bytes().to_vec());
        assert_eq!(cell(ValueType::UInt8, "255.0"), Some(vec![255]));
        assert_eq!(cell(ValueType::Int16, "-9999"), Some((-9999i16).to_le_bytes().to_vec()));
        assert_eq!(cell(ValueType::UInt64, "18446744073709551615"), Some(vec![255; 8]));
        assert_eq!(cell(ValueType::Float32, "-3.4028234663852886e+38"), Some(f32::MIN.to_le_bytes().to_vec()));
        for (of, text) in [
            (ValueType::UInt8, "256"),
            (ValueType::UInt16, "-9999"),
            (ValueType::UInt16, "nan"),
            (ValueType::UInt8, "0.5"),
            (ValueType::Bool, "2"),
        ] {
            assert_eq!(cell(of, text), None, "{text}");
        }
        assert_eq!(Scalar::parse("none"), None);
    }

    #[test]
    fn a_cell_is_missing_if_it_has_any_of_the_values() {
        let mut valid = [9; 4];
        let cells = Values::Float32(vec![1.0, f32::NAN, 0.0, 3.0].into());
        assert!(cells.mark_missing(&Values::Float32(vec![f32::NAN, 3.0].into()), &mut valid));
        assert_eq!(valid, [1, 0, 1, 0]);
        assert!(!cells.mark_missing(&Values::Float32(vec![7.0].into()), &mut valid));
        assert_eq!(valid, [1; 4]);
    }
}
