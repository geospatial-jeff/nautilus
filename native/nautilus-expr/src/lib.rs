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
//! `is_in` is the same as `==` with one number after the other, so it never finds NaN. It differs from `numpy.isin` for
//! float32, which compares in float64 and so does not find 0.1 in a float32 array.
//!
//! A cast between integers keeps the low bits. One from a float to an integer cuts off the fraction. For NaN and for
//! numbers beyond the range numpy leaves the result to the processor; here it is on all of them what numpy gives on
//! ARM: the nearest number of a type of 32 or 64 bits, the low bits of the nearest int32 for a smaller type, and 0
//! for NaN.

mod compile;
mod kernels;
mod present;
mod run;

use nautilus_core::physical::OutputColumns;
use nautilus_core::{Program, Result, ValueType};

/// Compiles the columns and filters of all outputs. `columns` are the columns of the chunks that [`Program::run`] will
/// get, in their order.
///
/// The program takes any chunk with these columns: which of them have a mask, and how many cells one of their values
/// covers, may change from chunk to chunk.
pub fn compile(columns: &[(String, ValueType)], outputs: &[OutputColumns]) -> Result<Box<dyn Program>> {
    Ok(Box::new(run::Kernels::new(compile::steps(columns, outputs)?)))
}

/// What an output's strips have in one of their columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResultColumn {
    /// The type of the cells.
    pub value_type: ValueType,
    /// Whether they can have a mask. `false` promises that they never do.
    pub missing: bool,
}

/// The columns that the strips of an output will have, for a planner. Refuses what [`compile`] refuses, with the same
/// message. `missing` has one entry per column of the chunks: whether it can have a mask.
///
/// What stands in a cell that the filter drops is not defined, so it needs no mask either. A result therefore cannot
/// be missing if the filter is true only where all columns that it is computed from are present, as `red != 0` is for
/// `red`.
pub fn result_columns(
    columns: &[(String, ValueType)],
    missing: &[bool],
    output: &OutputColumns,
) -> Result<Vec<ResultColumn>> {
    let list = compile::steps(columns, std::slice::from_ref(output))?;
    let possible = list.possible(missing);
    let describe = |found: &compile::Found| ResultColumn {
        value_type: list.type_of(found.cells),
        missing: found.mask.is_some_and(|mask| possible[mask]),
    };
    Ok(list.outputs[0].columns.iter().map(describe).collect())
}
