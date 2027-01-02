//! Parquet filter pushdown: row-group `min`/`max`/`null_count` statistics pruning, conjunctive
//! filter decomposition, and late materialization (dictionary-pushed filtering + sparse RLE-skip
//! gather + [`parquet::arrow::arrow_reader::RowSelection`] fallback).

use arrow::array::{BooleanArray, RecordBatch};
use arrow::compute::{concat_batches, filter_record_batch};
use arrow::datatypes::DataType;
use nautilus_core::physical::OutputColumns;
use nautilus_core::plan::{BinaryOp, Expr, Literal, UnaryOp};
use nautilus_core::{DatasetSchema, Program, Result, ValueType};
use parquet::arrow::arrow_reader::{RowSelection, RowSelector};
use parquet::file::metadata::RowGroupMetaData;
use parquet::file::statistics::Statistics;

/// Maximum compacted filter rows buffered for one row group before falling back to single-pass decode,
/// keeping late-materialization memory strictly O(1) bounded even for huge row groups.
pub(crate) const MAX_BUFFERED_FILTER_ROWS: usize = 524_288;

/// Collects unique column names referenced by `expr` in deterministic traversal order.
pub(crate) fn expr_columns(expr: &Expr, out: &mut Vec<String>) {
    match expr {
        Expr::Column(name) => {
            if !out.contains(name) {
                out.push(name.clone());
            }
        }
        Expr::Literal(_) => {}
        Expr::Cast { value, .. } | Expr::Unary { value, .. } | Expr::Not(value) | Expr::IsIn { value, .. } => {
            expr_columns(value, out);
        }
        Expr::Binary { left, right, .. } => {
            expr_columns(left, out);
            expr_columns(right, out);
        }
        Expr::When { condition, then, otherwise } => {
            expr_columns(condition, out);
            expr_columns(then, out);
            expr_columns(otherwise, out);
        }
    }
}

/// Sound 3-valued check against a Parquet row group's column statistics.
///
/// Returns `false` **only** when the row group is guaranteed to have zero rows matching `expr`.
/// Whenever statistics are absent, deprecated, involve `NaN`, or use an unsupported expression form,
/// conservatively returns `true`.
pub(crate) fn row_group_may_match(
    group: &RowGroupMetaData,
    leaves: &[(String, Option<usize>)],
    schema: &DatasetSchema,
    expr: &Expr,
) -> bool {
    let num_rows = group.num_rows();
    if num_rows <= 0 {
        return false;
    }
    let num_rows = num_rows as u64;
    match expr {
        Expr::Binary { op: BinaryOp::And, left, right } => {
            row_group_may_match(group, leaves, schema, left) && row_group_may_match(group, leaves, schema, right)
        }
        Expr::Binary { op: BinaryOp::Or, left, right } => {
            row_group_may_match(group, leaves, schema, left) || row_group_may_match(group, leaves, schema, right)
        }
        Expr::Binary { op, left, right }
            if matches!(
                op,
                BinaryOp::Equal
                    | BinaryOp::NotEqual
                    | BinaryOp::Less
                    | BinaryOp::LessEqual
                    | BinaryOp::Greater
                    | BinaryOp::GreaterEqual
            ) =>
        {
            let (col_name, cmp_op, lit) = match (left.as_ref(), right.as_ref()) {
                (Expr::Column(name), Expr::Literal(lit)) => (name.as_str(), *op, *lit),
                (Expr::Literal(lit), Expr::Column(name)) => (name.as_str(), flip(*op), *lit),
                _ => return true,
            };
            compare_may_match(group, leaves, schema, num_rows, col_name, cmp_op, lit)
        }
        Expr::IsIn { value, values } => {
            let Expr::Column(col_name) = value.as_ref() else { return true };
            if values.is_empty() {
                return false;
            }
            values.iter().any(|&lit| compare_may_match(group, leaves, schema, num_rows, col_name, BinaryOp::Equal, lit))
        }
        Expr::Unary { op: UnaryOp::IsNull, value } => {
            let Expr::Column(col_name) = value.as_ref() else { return true };
            match column_stats(group, leaves, col_name) {
                ColStats::Absent => true,
                ColStats::Present { null_count: Some(0), .. } => false,
                ColStats::Present { .. } => true,
            }
        }
        Expr::Unary { op: UnaryOp::IsNotNull, value } => {
            let Expr::Column(col_name) = value.as_ref() else { return true };
            match column_stats(group, leaves, col_name) {
                ColStats::Absent => false,
                ColStats::Present { null_count: Some(n), .. } if n >= num_rows => false,
                ColStats::Present { .. } => true,
            }
        }
        _ => true,
    }
}

fn flip(op: BinaryOp) -> BinaryOp {
    match op {
        BinaryOp::Less => BinaryOp::Greater,
        BinaryOp::LessEqual => BinaryOp::GreaterEqual,
        BinaryOp::Greater => BinaryOp::Less,
        BinaryOp::GreaterEqual => BinaryOp::LessEqual,
        other => other,
    }
}

enum ColStats<'a> {
    Absent,
    Present { stats: Option<&'a Statistics>, null_count: Option<u64> },
}

fn column_stats<'a>(group: &'a RowGroupMetaData, leaves: &[(String, Option<usize>)], name: &str) -> ColStats<'a> {
    match leaves.iter().find(|(n, _)| n == name) {
        Some((_, Some(leaf))) => {
            let stats = group.column(*leaf).statistics();
            let null_count = stats.and_then(|s| s.null_count_opt());
            ColStats::Present { stats, null_count }
        }
        Some((_, None)) => ColStats::Present { stats: None, null_count: None },
        None => ColStats::Absent,
    }
}

fn compare_may_match(
    group: &RowGroupMetaData,
    leaves: &[(String, Option<usize>)],
    schema: &DatasetSchema,
    num_rows: u64,
    col_name: &str,
    op: BinaryOp,
    lit: Literal,
) -> bool {
    let stats = match column_stats(group, leaves, col_name) {
        ColStats::Absent => return false,
        ColStats::Present { null_count: Some(n), .. } if n >= num_rows => return false,
        ColStats::Present { stats: Some(s), .. } => s,
        ColStats::Present { stats: None, .. } => return true,
    };
    let Some(col) = schema.column(col_name) else { return true };
    let dt = &col.data_type;
    if dt.is_unsigned_integer() && stats.is_min_max_deprecated() {
        return true;
    }

    match stats {
        Statistics::Boolean(s) => {
            let (Some(&lo), Some(&hi)) = (s.min_opt(), s.max_opt()) else { return true };
            let Literal::Bool(v) = lit else { return true };
            ord_may_match(lo, hi, v, op)
        }
        Statistics::Int32(s) => {
            let (Some(&lo), Some(&hi)) = (s.min_opt(), s.max_opt()) else { return true };
            let (lo, hi) = match dt {
                DataType::UInt8 | DataType::UInt16 | DataType::UInt32 => (lo as u32 as i128, hi as u32 as i128),
                _ => (lo as i128, hi as i128),
            };
            int_range_may_match(lo, hi, lit, op)
        }
        Statistics::Int64(s) => {
            let (Some(&lo), Some(&hi)) = (s.min_opt(), s.max_opt()) else { return true };
            let (lo, hi) = match dt {
                DataType::UInt64 => (lo as u64 as i128, hi as u64 as i128),
                _ => (lo as i128, hi as i128),
            };
            int_range_may_match(lo, hi, lit, op)
        }
        Statistics::Float(s) => {
            let (Some(&lo), Some(&hi)) = (s.min_opt(), s.max_opt()) else { return true };
            float_range_may_match(lo as f64, hi as f64, lit, op)
        }
        Statistics::Double(s) => {
            let (Some(&lo), Some(&hi)) = (s.min_opt(), s.max_opt()) else { return true };
            float_range_may_match(lo, hi, lit, op)
        }
        _ => true,
    }
}

fn int_range_may_match(lo: i128, hi: i128, lit: Literal, op: BinaryOp) -> bool {
    match lit {
        Literal::Int(v) => ord_may_match(lo, hi, v as i128, op),
        Literal::Float(v) => {
            if v.is_nan() {
                return true;
            }
            const MAX_EXACT: i128 = 1i128 << 53;
            if lo.abs() > MAX_EXACT || hi.abs() > MAX_EXACT {
                return true;
            }
            ord_may_match(lo as f64, hi as f64, v, op)
        }
        Literal::Bool(_) => true,
    }
}

fn float_range_may_match(lo: f64, hi: f64, lit: Literal, op: BinaryOp) -> bool {
    if lo.is_nan() || hi.is_nan() {
        return true;
    }
    let v = match lit {
        Literal::Float(v) if !v.is_nan() => v,
        Literal::Int(v) if v.unsigned_abs() <= (1u64 << 53) => v as f64,
        _ => return true,
    };
    ord_may_match(lo, hi, v, op)
}

fn ord_may_match<T: PartialOrd>(lo: T, hi: T, v: T, op: BinaryOp) -> bool {
    match op {
        BinaryOp::Equal => v >= lo && v <= hi,
        BinaryOp::NotEqual => !(lo == hi && lo == v),
        BinaryOp::Less => lo < v,
        BinaryOp::LessEqual => lo <= v,
        BinaryOp::Greater => hi > v,
        BinaryOp::GreaterEqual => hi >= v,
        _ => true,
    }
}

/// One single-column conjunct stage for sequential dictionary-pushed / sparse-gather filtering.
pub(crate) struct SingleColStage {
    pub(crate) col_name: String,
    pub(crate) data_type: DataType,
    pub(crate) program: Box<dyn Program>,
}

/// Remaining multi-column conjuncts evaluated after all single-column stages.
pub(crate) struct ResidualStage {
    pub(crate) specs: Vec<(String, DataType)>,
    pub(crate) program: Box<dyn Program>,
}

/// Compiled filter plan for late-materialization Parquet decoding.
pub(crate) struct LateFilter {
    /// All filter column specs `(name, data_type)` for Arrow Pass 1 fallback.
    pub(crate) specs: Vec<(String, DataType)>,
    /// Compiled full filter evaluator over `specs` (used when Arrow Pass 1 fallback runs).
    pub(crate) program: Box<dyn Program>,
    /// Ordered single-column conjunct stages for dictionary-pushed / sequential evaluation.
    pub(crate) stages: Vec<SingleColStage>,
    /// Optional multi-column residual conjunct evaluated after `stages`.
    pub(crate) residual: Option<ResidualStage>,
}

impl LateFilter {
    /// Attempts to compile `filter` against the subset of `col_specs` it references.
    ///
    /// Returns `Ok(None)` when late materialization cannot skip any non-filter columns (for example,
    /// when every requested column is already part of the filter, or when a filter column is non-numeric).
    pub(crate) fn try_new(col_specs: &[(String, DataType)], extra_count: usize, filter: &Expr) -> Result<Option<Self>> {
        let mut names = Vec::new();
        expr_columns(filter, &mut names);
        if names.is_empty() || names.len() >= col_specs.len() + extra_count {
            return Ok(None);
        }
        let mut specs = Vec::with_capacity(names.len());
        let mut types = Vec::with_capacity(names.len());
        for name in &names {
            let Some((_, dt)) = col_specs.iter().find(|(n, _)| n == name) else {
                return Ok(None);
            };
            let Some(vt) = ValueType::from_arrow(dt) else {
                return Ok(None);
            };
            specs.push((name.clone(), dt.clone()));
            types.push((name.clone(), vt));
        }
        let program =
            nautilus_expr::compile(&types, &[OutputColumns { filter: Some(filter.clone()), columns: vec![] }])?;

        // Decompose top-level `And` conjuncts into per-column stages + optional multi-column residual.
        let mut conjuncts = Vec::new();
        flatten_and(filter, &mut conjuncts);

        let mut per_col: Vec<(String, Vec<Expr>)> = Vec::new();
        let mut multi: Vec<Expr> = Vec::new();
        for conj in conjuncts {
            let mut cols = Vec::new();
            expr_columns(&conj, &mut cols);
            if cols.len() == 1 {
                let col_name = cols.pop().unwrap();
                if let Some((_, list)) = per_col.iter_mut().find(|(n, _)| n == &col_name) {
                    list.push(conj);
                } else {
                    per_col.push((col_name, vec![conj]));
                }
            } else {
                multi.push(conj);
            }
        }

        // Order single-column stages so selective point/inequality predicates run before broad ranges or `!=`.
        per_col.sort_by_key(|(_, exprs)| stage_selectivity_rank(exprs));

        let mut stages = Vec::with_capacity(per_col.len());
        for (col_name, exprs) in per_col {
            let combined = fold_and(exprs);
            let (_, dt) = specs.iter().find(|(n, _)| n == &col_name).unwrap().clone();
            let vt = ValueType::from_arrow(&dt).unwrap();
            let stage_prog = nautilus_expr::compile(
                &[(col_name.clone(), vt)],
                &[OutputColumns { filter: Some(combined), columns: vec![] }],
            )?;
            stages.push(SingleColStage { col_name, data_type: dt, program: stage_prog });
        }

        let residual = if multi.is_empty() {
            None
        } else {
            let combined = fold_and(multi);
            let mut rnames = Vec::new();
            expr_columns(&combined, &mut rnames);
            let mut rspecs = Vec::with_capacity(rnames.len());
            let mut rtypes = Vec::with_capacity(rnames.len());
            for name in rnames {
                let (_, dt) = specs.iter().find(|(n, _)| n == &name).unwrap().clone();
                let vt = ValueType::from_arrow(&dt).unwrap();
                rspecs.push((name.clone(), dt));
                rtypes.push((name, vt));
            }
            let rprog = nautilus_expr::compile(&rtypes, &[OutputColumns { filter: Some(combined), columns: vec![] }])?;
            Some(ResidualStage { specs: rspecs, program: rprog })
        };

        Ok(Some(LateFilter { specs, program, stages, residual }))
    }
}

fn flatten_and(expr: &Expr, out: &mut Vec<Expr>) {
    if let Expr::Binary { op: BinaryOp::And, left, right } = expr {
        flatten_and(left, out);
        flatten_and(right, out);
    } else {
        out.push(expr.clone());
    }
}

fn fold_and(exprs: Vec<Expr>) -> Expr {
    exprs.into_iter().reduce(|a, b| Expr::binary(BinaryOp::And, a, b)).expect("non-empty conjuncts")
}

/// Lower rank runs earlier: equality / `is_in` first, one-sided bounds next, ranges next, `!=` / `is_not_null` last.
fn stage_selectivity_rank(exprs: &[Expr]) -> u8 {
    let mut best = 4u8;
    let is_range = exprs.len() >= 2
        && exprs.iter().any(|e| matches!(e, Expr::Binary { op: BinaryOp::Greater | BinaryOp::GreaterEqual, .. }))
        && exprs.iter().any(|e| matches!(e, Expr::Binary { op: BinaryOp::Less | BinaryOp::LessEqual, .. }));
    for e in exprs {
        let r = match e {
            Expr::Binary { op: BinaryOp::Equal, .. } | Expr::IsIn { .. } => 0,
            Expr::Binary {
                op: BinaryOp::Greater | BinaryOp::GreaterEqual | BinaryOp::Less | BinaryOp::LessEqual,
                ..
            } => {
                if is_range {
                    2
                } else {
                    1
                }
            }
            Expr::Unary { op: UnaryOp::IsNull, .. } => 1,
            Expr::Binary { op: BinaryOp::NotEqual, .. } | Expr::Unary { op: UnaryOp::IsNotNull, .. } => 3,
            _ => 2,
        };
        best = best.min(r);
    }
    best
}

/// Builds a Parquet [`RowSelection`] from sorted matching row indices `kept_rows` in `0..total_rows`.
pub(crate) fn selection_from_kept_rows(kept_rows: &[u32], total_rows: usize) -> RowSelection {
    let mut selectors: Vec<RowSelector> = Vec::new();
    let mut cursor = 0usize;
    let mut i = 0usize;
    while i < kept_rows.len() {
        let start = kept_rows[i] as usize;
        if start > cursor {
            selectors.push(RowSelector::skip(start - cursor));
        }
        let mut end = start + 1;
        i += 1;
        while i < kept_rows.len() && kept_rows[i] as usize == end {
            end += 1;
            i += 1;
        }
        selectors.push(RowSelector::select(end - start));
        cursor = end;
    }
    if cursor < total_rows {
        selectors.push(RowSelector::skip(total_rows - cursor));
    }
    RowSelection::from(selectors)
}

/// Compacts a filter `RecordBatch` to only rows where `mask[i] != 0`.
pub(crate) fn compact_batch(batch: &RecordBatch, mask: &[u8]) -> Result<RecordBatch> {
    let bools = BooleanArray::from_iter(mask.iter().map(|&v| Some(v != 0)));
    Ok(filter_record_batch(batch, &bools)?)
}

/// Concatenates compacted filter batches into a single batch (or returns `None` when empty).
pub(crate) fn concat_filter_batches(batches: &[RecordBatch]) -> Result<Option<RecordBatch>> {
    let Some(first) = batches.first() else { return Ok(None) };
    if batches.len() == 1 {
        return Ok(Some(first.clone()));
    }
    Ok(Some(concat_batches(&first.schema(), batches)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_from_kept_rows_coalesces_runs() {
        let sel = selection_from_kept_rows(&[2, 3, 4, 5, 8], 10);
        let vec: Vec<RowSelector> = sel.into();
        assert_eq!(
            vec,
            vec![
                RowSelector::skip(2),
                RowSelector::select(4),
                RowSelector::skip(2),
                RowSelector::select(1),
                RowSelector::skip(1),
            ]
        );
    }

    #[test]
    fn range_pruning_rules_are_sound() {
        assert!(!int_range_may_match(10, 20, Literal::Int(9), BinaryOp::Equal));
        assert!(int_range_may_match(10, 20, Literal::Int(10), BinaryOp::Equal));
        assert!(!int_range_may_match(10, 20, Literal::Int(20), BinaryOp::Greater));
        assert!(int_range_may_match(10, 20, Literal::Int(20), BinaryOp::GreaterEqual));
        assert!(!int_range_may_match(10, 20, Literal::Int(10), BinaryOp::Less));
        assert!(int_range_may_match(10, 20, Literal::Int(10), BinaryOp::LessEqual));
        assert!(!int_range_may_match(10, 10, Literal::Int(10), BinaryOp::NotEqual));
        assert!(int_range_may_match(10, 20, Literal::Int(10), BinaryOp::NotEqual));
        assert!(float_range_may_match(f64::NAN, 10.0, Literal::Float(5.0), BinaryOp::Greater));
        assert!(float_range_may_match(0.0, 10.0, Literal::Float(f64::NAN), BinaryOp::Equal));
    }
}
