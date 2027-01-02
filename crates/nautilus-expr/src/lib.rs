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

#[cfg(test)]
mod tests {
    use super::*;
    use nautilus_core::plan::{BinaryOp, Expr, Literal, Node, Plan};

    const TYPES: [(&str, ValueType); 5] = [
        ("red", ValueType::UInt16),
        ("nir", ValueType::UInt16),
        ("kind", ValueType::UInt8),
        ("height", ValueType::Float32),
        ("clear", ValueType::Bool),
    ];

    fn columns() -> Vec<(String, ValueType)> {
        TYPES.map(|(name, of)| (name.to_string(), of)).to_vec()
    }

    fn output(filter: Option<Expr>, column: Expr) -> OutputColumns {
        OutputColumns { filter, columns: vec![column] }
    }

    fn zero() -> Expr {
        Expr::Literal(Literal::Int(0))
    }

    /// The NDVI of the plan that Python writes, where `(red != 0) & (nir != 0)`.
    fn season() -> OutputColumns {
        let plan = Plan::from_json(include_str!("../../nautilus-core/tests/plans/season.json")).unwrap();
        let Node::Select { columns, .. } = &plan.nodes[1] else { panic!("another plan") };
        let ndvi = columns.iter().find(|column| column.name == "ndvi").unwrap();
        let [red, nir] = ["red", "nir"].map(|name| Expr::binary(BinaryOp::NotEqual, Expr::column(name), zero()));
        output(Some(Expr::binary(BinaryOp::And, red, nir)), ndvi.value.clone())
    }

    /// A run goes through the list once per strip, so what is in it once is computed once.
    #[test]
    fn what_two_outputs_use_is_in_the_list_once() {
        let one = compile::steps(&columns(), &[season()]).unwrap();
        // red, nir; the 0, two times !=, &; two casts, -, +, /.
        assert_eq!(one.steps.len(), 11, "{:?}", one.steps);
        let two = compile::steps(&columns(), &[season(), season()]).unwrap();
        assert_eq!((two.steps, two.masks, two.filters), (one.steps, one.masks, one.filters));

        // A part of an expression, in another output with another filter and with the number on the other side.
        let sum = season().columns.remove(0);
        let Expr::Binary { right: sum, .. } = sum else { panic!("no division") };
        let other = output(Some(Expr::binary(BinaryOp::NotEqual, zero(), Expr::column("red"))), *sum);
        let more = compile::steps(&columns(), &[season(), other]).unwrap();
        assert_eq!(more.steps.len(), 11, "{:?}", more.steps);

        // Zeros of both signs are equal, but dividing by them is not the same.
        let by = |zero| Expr::binary(BinaryOp::Divide, Expr::column("height"), Expr::Literal(Literal::Float(zero)));
        let both = OutputColumns { filter: None, columns: vec![by(0.0), by(-0.0)] };
        let found = compile::steps(&columns(), &[both]).unwrap();
        assert_ne!(found.outputs[0].columns[0], found.outputs[0].columns[1]);
    }

    #[test]
    fn a_result_that_the_filter_makes_certain_has_no_mask() {
        let missing = |filter, column| {
            let results = result_columns(&columns(), &[true; 5], &output(filter, column)).unwrap();
            (results[0].value_type, results[0].missing)
        };
        let season = season();
        assert_eq!(missing(season.filter.clone(), season.columns[0].clone()), (ValueType::Float32, false));
        assert_eq!(missing(None, season.columns[0].clone()), (ValueType::Float32, true));
        assert_eq!(missing(season.filter, Expr::column("height")), (ValueType::Float32, true));
        let present = result_columns(&columns(), &[false; 5], &output(None, Expr::column("height"))).unwrap();
        assert!(!present[0].missing);
    }

    #[test]
    fn what_it_cannot_compute_is_refused_before_the_run() {
        use BinaryOp::*;
        let column = Expr::column;
        let number = |n| Expr::Literal(Literal::Int(n));
        let is_in = |name, value| Expr::IsIn { value: Box::new(column(name)), values: vec![value] };
        let cases = [
            (column("sck"), "there is no column sck; the columns are red, nir, kind, height, clear"),
            (Expr::binary(Add, column("kind"), number(300)), "add: 300 is no uint8; cast the other operand"),
            (Expr::binary(Equal, column("clear"), number(1)), "equal: 1 is no bool; cast the other operand"),
            (Expr::binary(Add, column("clear"), column("clear")), "add of bool; it needs numbers"),
            (Expr::binary(And, column("red"), column("nir")), "and of uint16; it needs bools"),
            (Expr::Not(Box::new(column("kind"))), "not of uint8; it needs a bool"),
            (is_in("clear", Literal::Int(1)), "is_in: 1 is no bool"),
            (is_in("kind", Literal::Bool(true)), "is_in: true is no uint8"),
        ];
        for (expr, message) in cases {
            let wrong = output(None, expr);
            let refused = compile(&columns(), std::slice::from_ref(&wrong)).err().unwrap();
            assert_eq!((refused.kind, &refused.message[..]), (nautilus_core::ErrorKind::Invalid, message));
            assert_eq!(result_columns(&columns(), &[false; 5], &wrong).unwrap_err().message, message);
        }
        // Safe numeric promotion works across compatible numeric types.
        let promoted =
            result_columns(&columns(), &[false; 5], &output(None, Expr::binary(Add, column("red"), column("height"))))
                .unwrap();
        assert_eq!(promoted[0].value_type, ValueType::Float32);
        let promoted_lit = result_columns(
            &columns(),
            &[false; 5],
            &output(None, Expr::binary(Multiply, Expr::Literal(Literal::Float(0.5)), column("red"))),
        )
        .unwrap();
        assert_eq!(promoted_lit[0].value_type, ValueType::Float64);
        let refused = compile(&columns(), &[output(Some(column("kind")), column("red"))]).err().unwrap();
        assert_eq!(refused.message, "the condition must be bool, not uint8");
    }
}
