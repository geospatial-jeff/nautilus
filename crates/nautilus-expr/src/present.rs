//! Which columns a filter makes certain, found from its expression alone: `red != 0` is never true where red is missing.

use std::collections::BTreeSet;

use nautilus_core::plan::{BinaryOp, Expr, UnaryOp};

pub type Names<'a> = BTreeSet<&'a str>;

/// The columns that are certainly not missing in a cell for which a condition is true.
pub fn where_true(condition: &Expr) -> Names<'_> {
    present(condition).when_true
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
        Expr::Unary { op: UnaryOp::IsNotNull, value } => {
            Present { when_true: either_way(value), when_false: Names::new() }
        }
        Expr::Unary { op: UnaryOp::IsNull, value } => {
            Present { when_true: Names::new(), when_false: either_way(value) }
        }
        Expr::Unary { value, .. } => both_ways(either_way(value)),
        Expr::When { then, otherwise, .. } => both_ways(&either_way(then) & &either_way(otherwise)),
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

#[cfg(test)]
mod tests {
    use super::*;
    use nautilus_core::plan::Literal;

    #[test]
    fn what_a_true_condition_needs() {
        let positive = |name| Expr::binary(BinaryOp::Greater, Expr::column(name), Expr::Literal(Literal::Int(0)));
        let not = |expr| Expr::Not(Box::new(expr));
        let both = |op| Expr::binary(op, positive("a"), positive("b"));
        let cases = [
            (positive("a"), &["a"][..]),
            (both(BinaryOp::And), &["a", "b"]),
            // `a or b` is true with one of them missing, and `not (a and b)` too.
            (both(BinaryOp::Or), &[]),
            (not(both(BinaryOp::And)), &[]),
            (not(both(BinaryOp::Or)), &["a", "b"]),
            (both(BinaryOp::Equal), &["a", "b"]),
        ];
        for (condition, expected) in cases {
            assert!(where_true(&condition).into_iter().eq(expected.iter().copied()), "{condition:?}");
        }
    }
}
