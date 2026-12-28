//! From expressions to the list of steps: names and types are checked here, and what is the same becomes one step.

use nautilus_core::physical::OutputColumns;
use nautilus_core::plan::{BinaryOp, Expr, Literal};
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
    /// Both operands have one type, for `Divide` a float.
    Binary(BinaryOp, usize, usize),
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
            });
        }
        possible
    }

    pub fn type_of(&self, step: usize) -> ValueType {
        self.steps[step].1
    }

    /// The step that computes `expr`.
    fn add(&mut self, columns: &[(String, ValueType)], expr: &Expr) -> Result<usize> {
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
            Expr::Binary { op, left, right } => {
                let (left, right) = (self.operand(columns, left)?, self.operand(columns, right)?);
                self.binary(*op, left, right)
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
        let (op, left, right) = match (left, right) {
            (left @ Operand::Number(_), right @ Operand::Cells(_)) if compares => (mirrored(op), right, left),
            other => (op, other.0, other.1),
        };
        // Both operands of one type.
        let (op, left, right) = match (left, right) {
            (Operand::Cells(left), Operand::Cells(right)) => (op, left, right),
            (Operand::Cells(left), Operand::Number(number)) if compares => {
                let (op, left, number) = self.comparable(op, left, number)?;
                (op, left, self.constant(number, self.type_of(left)).map_err(|e| e.at(name(op)))?)
            }
            (Operand::Cells(left), Operand::Number(number)) => {
                let left = if op == Divide { self.for_division(left) } else { left };
                (op, left, self.constant(number, self.type_of(left)).map_err(|e| e.at(name(op)))?)
            }
            (Operand::Number(number), Operand::Cells(right)) => {
                let right = if op == Divide { self.for_division(right) } else { right };
                (op, self.constant(number, self.type_of(right)).map_err(|e| e.at(name(op)))?, right)
            }
            (Operand::Number(left), Operand::Number(right)) => {
                let float = |number| matches!(number, Literal::Float(_));
                let to = if float(left) { ValueType::Float64 } else { own_type(right) };
                (op, self.constant(left, to)?, self.constant(right, to)?)
            }
        };
        let (a, b) = (self.type_of(left), self.type_of(right));
        if a != b {
            let (op, a, b) = (name(op), a.name(), b.name());
            return Err(Error::invalid(format!("{op} of {a} and {b}; cast one of them")));
        }
        let logic = matches!(op, And | Or);
        if logic != (a == ValueType::Bool) && !compares {
            let needs = if logic { "bools" } else { "numbers; cast the bool" };
            return Err(Error::invalid(format!("{} of {}; it needs {needs}", name(op), a.name())));
        }
        let (left, right) =
            if op == Divide { (self.for_division(left), self.for_division(right)) } else { (left, right) };
        let result = if logic || compares { ValueType::Bool } else { self.type_of(left) };
        Ok(place_of(&mut self.steps, (Step::Binary(op, left, right), result)))
    }

    /// Integers are divided in float64.
    fn for_division(&mut self, value: usize) -> usize {
        if is_integer(self.type_of(value)) { self.cast(value, ValueType::Float64) } else { value }
    }

    /// The same comparison in a form in which the number has the type of the cells.
    fn comparable(&mut self, op: BinaryOp, cells: usize, number: Literal) -> Result<(BinaryOp, usize, Literal)> {
        use BinaryOp::*;
        let value_type = self.type_of(cells);
        if !is_integer(value_type) {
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
        if !is_integer(of) {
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
            Step::Constant(_) => return None,
            Step::Load(column) if present[column] => return None,
            Step::Load(column) => Mask::Load(column),
            Step::Cast(value) | Step::Not(value) | Step::IsIn(value, _) => return self.mask(value, present),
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

fn is_integer(value_type: ValueType) -> bool {
    !matches!(value_type, ValueType::Bool | ValueType::Float32 | ValueType::Float64)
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
