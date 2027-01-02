//! From expressions to the list of steps: names and types are checked here, and what is the same becomes one step.

use nautilus_core::physical::OutputColumns;
use nautilus_core::plan::{BinaryOp, Expr, Literal, UnaryOp};
use nautilus_core::{Error, Result, ValueType, Values, each_type};

use crate::present::where_true;

/// One kernel. A `usize` is the place of the step whose result it reads, which is always an earlier one.
#[derive(Debug, PartialEq)]
pub enum Step {
    /// A column of the chunk, by its place.
    Load(usize),
    /// One number for all cells.
    Constant(Cells),
    /// Into the type of this step.
    Cast(usize),
    /// Both operands have one type, for `Divide` and `Power` a float.
    Binary(BinaryOp, usize, usize),
    /// A unary value operation (`Neg`, `Abs`, `Sqrt`, `Ln`).
    Unary(UnaryOp, usize),
    /// Whether the operand is missing (`is_null = true`) or present (`is_null = false`), reading `mask` (if any).
    NullCheck {
        /// `true` for `is_null`, `false` for `is_not_null`.
        is_null: bool,
        /// The operand's validity mask in [`Steps::masks`], or `None` if it can never be missing.
        mask: Option<usize>,
    },
    /// Conditional selection: `then` where `cond` is true and valid, else `otherwise`.
    When {
        cond: usize,
        cond_mask: Option<usize>,
        then: usize,
        otherwise: usize,
    },
    Not(usize),
    /// Whether the cell is one of these, which are sorted and have its type.
    IsIn(usize, Cells),
}

/// A few cells that are equal if their bits are: `x / 0.0` and `x / -0.0` are not one step.
#[derive(Debug)]
pub struct Cells(pub Values<'static>);

impl PartialEq for Cells {
    fn eq(&self, other: &Self) -> bool {
        self.0.value_type() == other.0.value_type() && self.0.as_bytes() == other.0.as_bytes()
    }
}

/// Where the mask of a step comes from. `masks` numbers refer to [`Steps::masks`], the others to [`Steps::steps`].
#[derive(Debug, PartialEq)]
pub enum Mask {
    /// The mask of a column of the chunk.
    Load(usize),
    /// Present where both are.
    Both(usize, usize),
    /// Arrow's three-valued logic: one operand can decide the result alone, `false` that of `and` and `true` that of
    /// `or`, and then it does not matter whether the other is missing.
    Decided {
        /// The operand that decides.
        by: bool,
        left: (usize, Option<usize>),
        right: (usize, Option<usize>),
    },
    /// Mask of `When`: takes `then` mask where `cond` is true and valid, else `otherwise` mask.
    When { cond: (usize, Option<usize>), then: Option<usize>, otherwise: Option<usize> },
}

/// A step and its mask, the latter by its place in [`Steps::masks`]. `None` if nothing can be missing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Found {
    pub cells: usize,
    pub mask: Option<usize>,
}

/// What an output takes from the list.
#[derive(Debug)]
pub struct Output {
    /// Its place in [`Steps::filters`].
    pub filter: Option<usize>,
    pub columns: Vec<Found>,
}

/// The program of all outputs. Every list is in an order in which it can be computed.
#[derive(Debug)]
pub struct Steps {
    /// The type of each column of the chunks.
    pub columns: Vec<ValueType>,
    /// Each with the type of its result.
    pub steps: Vec<(Step, ValueType)>,
    pub masks: Vec<Mask>,
    pub filters: Vec<Found>,
    pub outputs: Vec<Output>,
}

/// An operand before the type of a number in it is known.
enum Operand {
    Cells(usize),
    Number(Literal),
}

/// Safe common numeric type for two operands, or `None` if they cannot be safely promoted.
pub fn promote(a: ValueType, b: ValueType) -> Option<ValueType> {
    use ValueType::*;
    if a == b {
        return Some(a);
    }
    if a == Bool || b == Bool {
        return None;
    }
    let (a, b) = if matches!(a, Float32 | Float64) && !matches!(b, Float32 | Float64) { (b, a) } else { (a, b) };
    match (a, b) {
        (Float32, Float64) | (Float64, Float32) => Some(Float64),
        (Int8 | Int16 | UInt8 | UInt16, Float32) => Some(Float32),
        (Int32 | Int64 | UInt32 | UInt64, Float32) => Some(Float64),
        (_, Float64) => Some(Float64),
        (Int8, Int16) | (Int16, Int8) => Some(Int16),
        (Int8 | Int16, Int32) | (Int32, Int8 | Int16) => Some(Int32),
        (Int8 | Int16 | Int32, Int64) | (Int64, Int8 | Int16 | Int32) => Some(Int64),
        (UInt8, UInt16) | (UInt16, UInt8) => Some(UInt16),
        (UInt8 | UInt16, UInt32) | (UInt32, UInt8 | UInt16) => Some(UInt32),
        (UInt8 | UInt16 | UInt32, UInt64) | (UInt64, UInt8 | UInt16 | UInt32) => Some(UInt64),
        (UInt8, Int8 | Int16) | (Int8 | Int16, UInt8) => Some(Int16),
        (UInt8, Int32) | (Int32, UInt8) => Some(Int32),
        (UInt8, Int64) | (Int64, UInt8) => Some(Int64),
        (UInt16, Int8 | Int16 | Int32) | (Int8 | Int16 | Int32, UInt16) => Some(Int32),
        (UInt16, Int64) | (Int64, UInt16) => Some(Int64),
        (UInt32, Int8 | Int16 | Int32 | Int64) | (Int8 | Int16 | Int32 | Int64, UInt32) => Some(Int64),
        _ => None,
    }
}

pub fn steps(columns: &[(String, ValueType)], outputs: &[OutputColumns]) -> Result<Steps> {
    let types = columns.iter().map(|(_, value_type)| *value_type).collect();
    let mut list = Steps { columns: types, steps: vec![], masks: vec![], filters: vec![], outputs: vec![] };
    for output in outputs {
        // What stands in a cell that the filter drops is not defined, so masks need not tell of those cells.
        let mut present = vec![false; columns.len()];
        let mut filter = None;
        if let Some(condition) = &output.filter {
            let cells = list.add(columns, condition)?;
            if list.type_of(cells) != ValueType::Bool {
                let found = list.type_of(cells).name();
                return Err(Error::invalid(format!("the condition must be bool, not {found}")));
            }
            let mask = list.mask(cells, &present);
            filter = Some(place_of(&mut list.filters, Found { cells, mask }));
            let certain = where_true(condition);
            present = columns.iter().map(|(name, _)| certain.contains(name.as_str())).collect();
        }
        let mut found = vec![];
        for column in &output.columns {
            let cells = list.add(columns, column)?;
            found.push(Found { cells, mask: list.mask(cells, &present) });
        }
        list.outputs.push(Output { filter, columns: found });
    }
    Ok(list)
}

/// The place of `item` in the list, at the end if it is new.
fn place_of<T: PartialEq>(list: &mut Vec<T>, item: T) -> usize {
    list.iter().position(|known| *known == item).unwrap_or_else(|| {
        list.push(item);
        list.len() - 1
    })
}

impl Steps {
    /// For each mask whether it can be there, when `missing` says it of the columns.
    pub fn possible(&self, missing: &[bool]) -> Vec<bool> {
        let mut possible: Vec<bool> = vec![];
        for mask in &self.masks {
            possible.push(match mask {
                Mask::Load(column) => missing[*column],
                Mask::Both(a, b) => possible[*a] || possible[*b],
                Mask::Decided { left, right, .. } => [left.1, right.1].iter().flatten().any(|&mask| possible[mask]),
                Mask::When { then, otherwise, .. } => [*then, *otherwise].iter().flatten().any(|&mask| possible[mask]),
            });
        }
        possible
    }

    pub fn type_of(&self, step: usize) -> ValueType {
        self.steps[step].1
    }

    /// The step that computes `expr`.
    fn add(&mut self, columns: &[(String, ValueType)], expr: &Expr) -> Result<usize> {
        let no_present = vec![false; columns.len()];
        match expr {
            Expr::Column(name) => {
                let Some(at) = columns.iter().position(|(column, _)| column == name) else {
                    let names: Vec<_> = columns.iter().map(|(name, _)| name.as_str()).collect();
                    return Err(Error::invalid(format!(
                        "there is no column {name}; the columns are {}",
                        names.join(", ")
                    )));
                };
                Ok(place_of(&mut self.steps, (Step::Load(at), columns[at].1)))
            }
            Expr::Literal(number) => self.constant(*number, own_type(*number)),
            Expr::Cast { value, to } => {
                let value = self.add(columns, value)?;
                Ok(self.cast(value, *to))
            }
            Expr::Unary { op, value } => {
                let value = self.add(columns, value)?;
                self.unary(*op, value, &no_present)
            }
            Expr::Binary { op, left, right } => {
                let (left, right) = (self.operand(columns, left)?, self.operand(columns, right)?);
                self.binary(*op, left, right)
            }
            Expr::When { condition, then, otherwise } => {
                let cond = self.add(columns, condition)?;
                if self.type_of(cond) != ValueType::Bool {
                    return Err(Error::invalid(format!(
                        "when condition must be bool, not {}",
                        self.type_of(cond).name()
                    )));
                }
                let cond_mask = self.mask(cond, &no_present);
                let then_op = self.operand(columns, then)?;
                let else_op = self.operand(columns, otherwise)?;
                let (then_step, else_step) = self.align_branches(then_op, else_op)?;
                let result_type = self.type_of(then_step);
                Ok(place_of(
                    &mut self.steps,
                    (Step::When { cond, cond_mask, then: then_step, otherwise: else_step }, result_type),
                ))
            }
            Expr::Not(value) => {
                let value = self.add(columns, value)?;
                if self.type_of(value) != ValueType::Bool {
                    return Err(Error::invalid(format!("not of {}; it needs a bool", self.type_of(value).name())));
                }
                Ok(place_of(&mut self.steps, (Step::Not(value), ValueType::Bool)))
            }
            Expr::IsIn { value, values } => {
                let value = self.add(columns, value)?;
                self.is_in(value, values)
            }
        }
    }

    fn unary(&mut self, op: UnaryOp, value: usize, present: &[bool]) -> Result<usize> {
        let vt = self.type_of(value);
        match op {
            UnaryOp::IsNull | UnaryOp::IsNotNull => {
                let mask = self.mask(value, present);
                Ok(place_of(
                    &mut self.steps,
                    (Step::NullCheck { is_null: op == UnaryOp::IsNull, mask }, ValueType::Bool),
                ))
            }
            UnaryOp::Neg => {
                if matches!(
                    vt,
                    ValueType::Bool | ValueType::UInt8 | ValueType::UInt16 | ValueType::UInt32 | ValueType::UInt64
                ) {
                    return Err(Error::invalid(format!("neg of {}; cast to a signed type", vt.name())));
                }
                Ok(place_of(&mut self.steps, (Step::Unary(op, value), vt)))
            }
            UnaryOp::Abs => {
                if vt == ValueType::Bool {
                    return Err(Error::invalid("abs of bool; it needs numbers"));
                }
                Ok(place_of(&mut self.steps, (Step::Unary(op, value), vt)))
            }
            UnaryOp::Sqrt | UnaryOp::Ln => {
                if vt == ValueType::Bool {
                    let op_name = if op == UnaryOp::Sqrt { "sqrt" } else { "log" };
                    return Err(Error::invalid(format!("{op_name} of bool; it needs numbers")));
                }
                let value = self.for_float(value);
                let out = self.type_of(value);
                Ok(place_of(&mut self.steps, (Step::Unary(op, value), out)))
            }
        }
    }

    fn align_branches(&mut self, then: Operand, otherwise: Operand) -> Result<(usize, usize)> {
        match (then, otherwise) {
            (Operand::Cells(a), Operand::Cells(b)) => {
                let (ta, tb) = (self.type_of(a), self.type_of(b));
                let target = promote(ta, tb).ok_or_else(|| {
                    Error::invalid(format!("when of {} and {}; cast one of them", ta.name(), tb.name()))
                })?;
                Ok((self.cast(a, target), self.cast(b, target)))
            }
            (Operand::Cells(a), Operand::Number(num)) => {
                let (a, b) = self.align_with_literal("when", a, num)?;
                Ok((a, b))
            }
            (Operand::Number(num), Operand::Cells(b)) => {
                let (b, a) = self.align_with_literal("when", b, num)?;
                Ok((a, b))
            }
            (Operand::Number(a), Operand::Number(b)) => {
                let (ta, tb) = (own_type(a), own_type(b));
                let target = promote(ta, tb).ok_or_else(|| {
                    Error::invalid(format!("when of {} and {}; cast one of them", ta.name(), tb.name()))
                })?;
                Ok((self.constant(a, target)?, self.constant(b, target)?))
            }
        }
    }

    fn align_with_literal(&mut self, op_name: &str, cells: usize, number: Literal) -> Result<(usize, usize)> {
        let vt = self.type_of(cells);
        if matches!(number, Literal::Float(_)) && vt.is_integer() {
            let promoted = self.cast(cells, ValueType::Float64);
            let c = self.constant(number, ValueType::Float64).map_err(|e| e.at(op_name))?;
            return Ok((promoted, c));
        }
        let c = self.constant(number, vt).map_err(|e| e.at(op_name))?;
        Ok((cells, c))
    }

    fn operand(&mut self, columns: &[(String, ValueType)], expr: &Expr) -> Result<Operand> {
        match expr {
            Expr::Literal(number) => Ok(Operand::Number(*number)),
            other => self.add(columns, other).map(Operand::Cells),
        }
    }

    fn cast(&mut self, value: usize, to: ValueType) -> usize {
        if self.type_of(value) == to {
            return value;
        }
        place_of(&mut self.steps, (Step::Cast(value), to))
    }

    fn constant(&mut self, number: Literal, value_type: ValueType) -> Result<usize> {
        let cell = convert(number, value_type).ok_or_else(|| {
            Error::invalid(format!("{} is no {}; cast the other operand", show(number), value_type.name()))
        })?;
        Ok(place_of(&mut self.steps, (Step::Constant(Cells(cell)), value_type)))
    }

    fn binary(&mut self, op: BinaryOp, left: Operand, right: Operand) -> Result<usize> {
        use BinaryOp::*;
        let compares = matches!(op, Equal | NotEqual | Less | LessEqual | Greater | GreaterEqual);
        let needs_float = matches!(op, Divide | Power);
        let (op, left, right) = match (left, right) {
            (left @ Operand::Number(_), right @ Operand::Cells(_)) if compares => (mirrored(op), right, left),
            other => (op, other.0, other.1),
        };
        // Both operands of one type (with safe numeric promotion).
        let (op, left, right) = match (left, right) {
            (Operand::Cells(left), Operand::Cells(right)) => {
                let (a, b) = (self.type_of(left), self.type_of(right));
                if a != b {
                    let target = promote(a, b).ok_or_else(|| {
                        Error::invalid(format!("{} of {} and {}; cast one of them", name(op), a.name(), b.name()))
                    })?;
                    (op, self.cast(left, target), self.cast(right, target))
                } else {
                    (op, left, right)
                }
            }
            (Operand::Cells(left), Operand::Number(number)) if compares => {
                let (op, left, number) = self.comparable(op, left, number)?;
                (op, left, self.constant(number, self.type_of(left)).map_err(|e| e.at(name(op)))?)
            }
            (Operand::Cells(left), Operand::Number(number)) => {
                let left = if needs_float { self.for_float(left) } else { left };
                let (left, right) = self.align_with_literal(name(op), left, number)?;
                (op, left, right)
            }
            (Operand::Number(number), Operand::Cells(right)) => {
                let right = if needs_float { self.for_float(right) } else { right };
                let (right, left) = self.align_with_literal(name(op), right, number)?;
                (op, left, right)
            }
            (Operand::Number(left), Operand::Number(right)) => {
                let (ta, tb) = (own_type(left), own_type(right));
                let to = promote(ta, tb).ok_or_else(|| {
                    Error::invalid(format!("{} of {} and {}; cast one of them", name(op), ta.name(), tb.name()))
                })?;
                (op, self.constant(left, to)?, self.constant(right, to)?)
            }
        };
        let a = self.type_of(left);
        let logic = matches!(op, And | Or);
        if logic != (a == ValueType::Bool) && !compares {
            let needs = if logic { "bools" } else { "numbers" };
            return Err(Error::invalid(format!("{} of {}; it needs {needs}", name(op), a.name())));
        }
        let (left, right) = if needs_float { (self.for_float(left), self.for_float(right)) } else { (left, right) };
        let result = if logic || compares { ValueType::Bool } else { self.type_of(left) };
        Ok(place_of(&mut self.steps, (Step::Binary(op, left, right), result)))
    }

    /// Integers are promoted to float64 for floating-point operations (`/`, `**`, `sqrt`, `log`).
    fn for_float(&mut self, value: usize) -> usize {
        if self.type_of(value).is_integer() { self.cast(value, ValueType::Float64) } else { value }
    }

    /// The same comparison in a form in which the number has the type of the cells.
    fn comparable(&mut self, op: BinaryOp, cells: usize, number: Literal) -> Result<(BinaryOp, usize, Literal)> {
        use BinaryOp::*;
        let value_type = self.type_of(cells);
        if !value_type.is_integer() {
            return Ok((op, cells, number));
        }
        match number {
            Literal::Float(_) => Ok((op, self.cast(cells, ValueType::Float64), number)),
            Literal::Int(n) if convert(number, value_type).is_none() => {
                // Beyond the range the result is the same for all cells. The smallest number of a type turns it into a
                // comparison again, so that a missing cell stays missing.
                let holds = match op {
                    Equal => false,
                    NotEqual => true,
                    Less | LessEqual => n > 0,
                    _ => n < 0,
                };
                Ok((if holds { GreaterEqual } else { Less }, cells, Literal::Int(smallest(value_type))))
            }
            _ => Ok((op, cells, number)),
        }
    }

    fn is_in(&mut self, value: usize, numbers: &[Literal]) -> Result<usize> {
        let of = self.type_of(value);
        let wrong = |number: &&Literal| matches!(number, Literal::Bool(_)) != (of == ValueType::Bool);
        if let Some(number) = numbers.iter().find(wrong) {
            return Err(Error::invalid(format!("is_in: {} is no {}", show(*number), of.name())));
        }
        if !of.is_integer() {
            return Ok(self.is_one_of(value, numbers));
        }
        // As in a comparison, integers are looked for exactly and other numbers in float64.
        let (whole, floats): (Vec<_>, Vec<_>) = numbers.iter().partition(|number| matches!(number, Literal::Int(_)));
        if floats.is_empty() {
            return Ok(self.is_one_of(value, &whole));
        }
        let as_float = self.cast(value, ValueType::Float64);
        let in_floats = self.is_one_of(as_float, &floats);
        if whole.is_empty() {
            return Ok(in_floats);
        }
        let in_whole = self.is_one_of(value, &whole);
        Ok(place_of(&mut self.steps, (Step::Binary(BinaryOp::Or, in_whole, in_floats), ValueType::Bool)))
    }

    fn is_one_of(&mut self, value: usize, numbers: &[Literal]) -> usize {
        let of = self.type_of(value);
        let mut list = Values::with_capacity(of, numbers.len());
        // No cell equals NaN, or a number that the type cannot hold.
        let numbers = numbers.iter().filter(|number| !matches!(number, Literal::Float(n) if n.is_nan()));
        numbers.filter_map(|number| convert(*number, of)).for_each(|cell| list.extend(&cell));
        sort(&mut list);
        place_of(&mut self.steps, (Step::IsIn(value, Cells(list)), ValueType::Bool))
    }

    /// The mask of a step's result, added only when an output needs it. `present` are the columns whose masks do not
    /// matter to the output.
    fn mask(&mut self, step: usize, present: &[bool]) -> Option<usize> {
        let mask = match self.steps[step].0 {
            Step::Constant(_) | Step::NullCheck { .. } => return None,
            Step::Load(column) if present[column] => return None,
            Step::Load(column) => Mask::Load(column),
            Step::Cast(value) | Step::Unary(_, value) | Step::Not(value) | Step::IsIn(value, _) => {
                return self.mask(value, present);
            }
            Step::When { cond, cond_mask, then, otherwise } => {
                let then_m = self.mask(then, present);
                let else_m = self.mask(otherwise, present);
                if then_m.is_none() && else_m.is_none() {
                    return None;
                }
                Mask::When { cond: (cond, cond_mask), then: then_m, otherwise: else_m }
            }
            Step::Binary(op, left, right) => match (op, self.mask(left, present), self.mask(right, present)) {
                (_, None, None) => return None,
                (BinaryOp::And | BinaryOp::Or, a, b) => {
                    Mask::Decided { by: op == BinaryOp::Or, left: (left, a), right: (right, b) }
                }
                (_, Some(a), Some(b)) if a != b => Mask::Both(a, b),
                (_, a, b) => return a.or(b),
            },
        };
        Some(place_of(&mut self.masks, mask))
    }
}

/// The type of a number that stands alone.
fn own_type(number: Literal) -> ValueType {
    match number {
        Literal::Bool(_) => ValueType::Bool,
        Literal::Int(_) => ValueType::Int64,
        Literal::Float(_) => ValueType::Float64,
    }
}

/// The number as one cell of a type; `None` if the type cannot hold it. A float type holds every number, rounded.
fn convert(number: Literal, to: ValueType) -> Option<Values<'static>> {
    macro_rules! integer {
        ($n:expr, $variant:ident) => {
            Values::$variant(vec![$n.try_into().ok()?].into())
        };
    }
    Some(match (number, to) {
        (Literal::Bool(b), ValueType::Bool) => Values::Bool(vec![b as u8].into()),
        (Literal::Int(n), ValueType::Int8) => integer!(n, Int8),
        (Literal::Int(n), ValueType::Int16) => integer!(n, Int16),
        (Literal::Int(n), ValueType::Int32) => integer!(n, Int32),
        (Literal::Int(n), ValueType::Int64) => Values::Int64(vec![n].into()),
        (Literal::Int(n), ValueType::UInt8) => integer!(n, UInt8),
        (Literal::Int(n), ValueType::UInt16) => integer!(n, UInt16),
        (Literal::Int(n), ValueType::UInt32) => integer!(n, UInt32),
        (Literal::Int(n), ValueType::UInt64) => integer!(n, UInt64),
        // By way of float64 like numpy, which can round twice.
        (Literal::Int(n), ValueType::Float32) => Values::Float32(vec![n as f64 as f32].into()),
        (Literal::Int(n), ValueType::Float64) => Values::Float64(vec![n as f64].into()),
        (Literal::Float(n), ValueType::Float32) => Values::Float32(vec![n as f32].into()),
        (Literal::Float(n), ValueType::Float64) => Values::Float64(vec![n].into()),
        _ => return None,
    })
}

/// Sorts numbers of which none is NaN, so that any two can be compared.
fn sort(list: &mut Values<'static>) {
    each_type!(list, cells => cells.to_mut().sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)));
}

fn smallest(value_type: ValueType) -> i64 {
    match value_type {
        ValueType::Int8 => i8::MIN.into(),
        ValueType::Int16 => i16::MIN.into(),
        ValueType::Int32 => i32::MIN.into(),
        ValueType::Int64 => i64::MIN,
        _ => 0,
    }
}

/// The comparison that is true for `b, a` where `op` is true for `a, b`.
fn mirrored(op: BinaryOp) -> BinaryOp {
    match op {
        BinaryOp::Less => BinaryOp::Greater,
        BinaryOp::LessEqual => BinaryOp::GreaterEqual,
        BinaryOp::Greater => BinaryOp::Less,
        BinaryOp::GreaterEqual => BinaryOp::LessEqual,
        other => other,
    }
}

/// The name in a plan document.
fn name(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "add",
        BinaryOp::Subtract => "subtract",
        BinaryOp::Multiply => "multiply",
        BinaryOp::Divide => "divide",
        BinaryOp::Remainder => "remainder",
        BinaryOp::Power => "power",
        BinaryOp::Equal => "equal",
        BinaryOp::NotEqual => "not_equal",
        BinaryOp::Less => "less",
        BinaryOp::LessEqual => "less_equal",
        BinaryOp::Greater => "greater",
        BinaryOp::GreaterEqual => "greater_equal",
        BinaryOp::And => "and",
        BinaryOp::Or => "or",
    }
}

fn show(number: Literal) -> String {
    match number {
        Literal::Bool(b) => b.to_string(),
        Literal::Int(n) => n.to_string(),
        Literal::Float(n) => format!("{n:?}"),
    }
}
