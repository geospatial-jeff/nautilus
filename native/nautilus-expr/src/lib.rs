// Owner: package 7 (expressions).
//! Compiles the expressions of a plan to a list of kernels and runs the list over strips of a chunk.
//!
//! Each kernel works on up to [`STRIP_CELLS`](nautilus_core::STRIP_CELLS) cells and leaves its result in a register
//! that later ones read, so the temporaries of an expression of usual size stay in the first cache. The expressions of
//! all outputs become one list, in which a computation that occurs twice has one entry: that is how two outputs share
//! it.
//!
//! What must hold here:
//!
//! - What cannot be computed is refused by [`compile`], never while running, and nothing is computed in a way that
//!   numpy would not. `tests/oracle.py` asks numpy and pyarrow.
//! - Kernels compute every cell, also the missing ones and those that a filter drops, whatever stands in them. So a
//!   kernel must not fail or panic on any value.
//!
//! # Types
//!
//! | Operation | Operands | Result |
//! |---|---|---|
//! | `+` `-` `*` | two of one type, not bool | that type; integers wrap around |
//! | `/` | two of one type, not bool | that type for floats, float64 for integers |
//! | comparisons | two of one type | bool; NaN is unequal to everything |
//! | `and`, `or`, `not` | bool | bool |
//! | `is_in` | a value and a list of numbers, or of bools for a bool | bool |
//! | `cast` | any | the type asked for |
//!
//! Types are never adapted to each other, except that **a number written in the plan takes the type of the other
//! operand**, as a Python number does in numpy. If that type cannot hold it, it depends on the operation:
//!
//! - `+`, `-` and `*` refuse it: `uint8 + 300`, `uint16 * 0.5`.
//! - `/` of integers works in float64 anyway and takes any number.
//! - Comparisons and `is_in` still give what is true of the numbers: `uint8 < 300` always holds, `uint8 < 2.5` holds
//!   up to 2.
//!
//! `is_in` is the same as `==` with one number after the other. This differs from `numpy.isin` for float32, which
//! compares in float64 and so does not find 0.1 in a float32 array.
//!
//! A cast between integers keeps the low bits. One from a float to an integer cuts off the fraction. For NaN and for
//! numbers beyond the range numpy leaves the result to the processor; here it is on all of them what numpy gives on
//! ARM: the nearest number of a type of 32 or 64 bits, the low bits of the nearest int32 for a smaller type, and 0
//! for NaN.

mod compile;
mod kernels;
mod missing;
mod run;

use nautilus_core::physical::OutputColumns;
use nautilus_core::plan::Expr;
use nautilus_core::{Program, Result, ValueType};

pub use missing::can_be_missing;

/// Compiles the columns and filters of all outputs. `columns` are the columns of the chunks that [`Program::run`] will
/// get, in their order.
///
/// The program takes any chunk with these columns: which of them have a mask, and how many cells one of their values
/// covers, may change from chunk to chunk. A column of an output has a mask only in chunks where one of the columns
/// that it is computed from has one, and never where [`can_be_missing`] says no.
pub fn compile(columns: &[(String, ValueType)], outputs: &[OutputColumns]) -> Result<Box<dyn Program>> {
    Ok(Box::new(run::Kernels::new(compile::steps(columns, outputs)?)))
}

/// The type of an expression over these columns. Refuses what [`compile`] refuses, with the same message.
pub fn result_type(columns: &[(String, ValueType)], expr: &Expr) -> Result<ValueType> {
    let list = compile::steps(columns, &[OutputColumns { filter: None, columns: vec![expr.clone()] }])?;
    Ok(list.steps[list.outputs[0].columns[0].cells].1)
}
