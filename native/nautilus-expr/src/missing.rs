//! Which results can be missing, found from the expressions alone.

use std::collections::BTreeSet;

use nautilus_core::physical::OutputColumns;
use nautilus_core::plan::{BinaryOp, Expr};

type Names<'a> = BTreeSet<&'a str>;

/// For each column of an output, whether its strips can have a mask, when `missing` tells which columns of the chunks
/// can.
///
/// What stands in a cell that the filter drops is not defined, so it needs no mask either. A column therefore cannot be
/// missing if the filter is true only where all columns that it is computed from are present, as `red != 0` is for
/// `red`.
pub fn can_be_missing(output: &OutputColumns, missing: impl Fn(&str) -> bool) -> Vec<bool> {
    let present = output.filter.as_ref().map(|filter| present(filter).when_true).unwrap_or_default();
    let can = |name: &&str| !present.contains(name) && missing(name);
    output.columns.iter().map(|column| used(column).iter().any(can)).collect()
}

/// The columns that are certainly not missing in a cell where a result is true, and in one where it is false. For a
/// result that is no bool, both are those of a cell where it is not missing.
struct Present<'a> {
    when_true: Names<'a>,
    when_false: Names<'a>,
}

fn present(expr: &Expr) -> Present<'_> {
    match expr {
        Expr::Binary { op: BinaryOp::And, left, right } => {
            let (a, b) = (present(left), present(right));
            Present { when_true: &a.when_true | &b.when_true, when_false: &a.when_false & &b.when_false }
        }
        Expr::Binary { op: BinaryOp::Or, left, right } => {
            let (a, b) = (present(left), present(right));
            Present { when_true: &a.when_true & &b.when_true, when_false: &a.when_false | &b.when_false }
        }
        Expr::Not(value) => {
            let of = present(value);
            Present { when_true: of.when_false, when_false: of.when_true }
        }
        // All others give a missing cell as soon as an operand is missing.
        Expr::Binary { left, right, .. } => both_ways(&either_way(left) | &either_way(right)),
        Expr::Cast { value, .. } | Expr::IsIn { value, .. } => both_ways(either_way(value)),
        Expr::Column(name) => both_ways([name.as_str()].into()),
        Expr::Literal(_) => both_ways(Names::new()),
    }
}

fn either_way(expr: &Expr) -> Names<'_> {
    let of = present(expr);
    &of.when_true & &of.when_false
}

fn both_ways(names: Names<'_>) -> Present<'_> {
    Present { when_true: names.clone(), when_false: names }
}

/// All columns that an expression reads.
fn used(expr: &Expr) -> Names<'_> {
    match expr {
        Expr::Column(name) => [name.as_str()].into(),
        Expr::Literal(_) => Names::new(),
        Expr::Cast { value, .. } | Expr::Not(value) | Expr::IsIn { value, .. } => used(value),
        Expr::Binary { left, right, .. } => &used(left) | &used(right),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nautilus_core::plan::Literal;

    #[test]
    fn a_filter_that_needs_a_column_spares_it_the_mask() {
        let positive = |name| Expr::binary(BinaryOp::Greater, Expr::column(name), Expr::Literal(Literal::Int(0)));
        let sum = Expr::binary(BinaryOp::Add, Expr::column("a"), Expr::column("b"));
        let columns = vec![Expr::column("a"), Expr::column("b"), sum];
        let not = |expr| Expr::Not(Box::new(expr));
        let both = |op| Expr::binary(op, positive("a"), positive("b"));
        let cases = [
            (None, [true, true, true]),
            (Some(positive("a")), [false, true, true]),
            (Some(both(BinaryOp::And)), [false, false, false]),
            // `a or b` is true with one of them missing, and `not (a and b)` too.
            (Some(both(BinaryOp::Or)), [true, true, true]),
            (Some(not(both(BinaryOp::And))), [true, true, true]),
            (Some(not(both(BinaryOp::Or))), [false, false, false]),
        ];
        for (filter, expected) in cases {
            let output = OutputColumns { filter: filter.clone(), columns: columns.clone() };
            assert_eq!(can_be_missing(&output, |_| true), expected, "{filter:?}");
            assert_eq!(can_be_missing(&output, |_| false), [false; 3]);
        }
    }
}
