// Owner: package 7 (expressions).
//! Compiles the expressions of a plan to a list of kernels and runs the list over strips of a chunk.
//!
//! Each kernel works on up to 1,024 cells and leaves its result in a register that the next one reads, so all
//! temporaries stay in the first cache. The expressions of all outputs are one list, in which an expression that
//! occurs twice has one entry: that is how two outputs share a computation.
//!
//! What must hold here: an operation that this crate does not know is refused by [`compile`], never at run time, and
//! never computed in a way that numpy or pyarrow would not.
//!
//! Built so far is what the target jobs need: columns of any type, casts to float32, float32 arithmetic, a column
//! compared with a number, `and`, and `is_in` on uint8. A column with missing cells is an error.

use nautilus_core::physical::OutputColumns;
use nautilus_core::plan::{BinaryOp, Expr, Literal};
use nautilus_core::{Chunk, Column, Error, Native, Program, Result, STRIP_CELLS, Strip, ValueType, Values, each_type};

/// Compiles the columns and filters of all outputs. `columns` are the columns of the chunks that
/// [`Program::run`] will get, in their order.
pub fn compile(columns: &[(String, ValueType)], outputs: &[OutputColumns]) -> Result<Box<dyn Program>> {
    let mut list = Kernels { known: vec![], steps: vec![], types: vec![], registers: vec![], outputs: vec![] };
    for output in outputs {
        let filter = output.filter.as_ref().map(|filter| list.add(columns, filter)).transpose()?;
        if filter.is_some_and(|at| list.types[at] != ValueType::Bool) {
            return Err(Error::invalid("the condition of a filter must be a bool"));
        }
        let found = output.columns.iter().map(|column| list.add(columns, column)).collect::<Result<_>>()?;
        list.outputs.push((filter, found));
    }
    Ok(Box::new(list))
}

/// One kernel. The numbers are those of the steps whose results it reads.
enum Step {
    Load(usize),
    ToFloat32(usize),
    Arithmetic(BinaryOp, usize, usize),
    Compare(BinaryOp, usize, Literal),
    And(usize, usize),
    /// One byte per possible value.
    IsIn(usize, Box<[u8; 256]>),
}

struct Kernels {
    /// The expression behind each step.
    known: Vec<Expr>,
    steps: Vec<Step>,
    types: Vec<ValueType>,
    registers: Vec<Values<'static>>,
    /// Per output the filter and the columns.
    outputs: Vec<(Option<usize>, Vec<usize>)>,
}

impl Kernels {
    /// The step that computes `expr`.
    fn add(&mut self, columns: &[(String, ValueType)], expr: &Expr) -> Result<usize> {
        if let Some(at) = self.known.iter().position(|known| known == expr) {
            return Ok(at);
        }
        let unknown = |what: String| Err(Error::unsupported(format!("expressions cannot compute {what} yet")));
        let (step, result) = match expr {
            Expr::Column(name) => {
                let at = columns.iter().position(|(column, _)| column == name);
                let at = at.ok_or_else(|| Error::invalid(format!("there is no column {name}")))?;
                (Step::Load(at), columns[at].1)
            }
            Expr::Cast { value, to: ValueType::Float32 } => {
                (Step::ToFloat32(self.add(columns, value)?), ValueType::Float32)
            }
            Expr::Binary { op: BinaryOp::And, left, right } => {
                let (left, right) = (self.add(columns, left)?, self.add(columns, right)?);
                if [left, right].iter().any(|&side| self.types[side] != ValueType::Bool) {
                    return Err(Error::invalid("both sides of `&` must be bools"));
                }
                (Step::And(left, right), ValueType::Bool)
            }
            Expr::Binary { op, left, right } if matches!(**right, Expr::Literal(_)) => {
                let (left, Expr::Literal(number)) = (self.add(columns, left)?, &**right) else { unreachable!() };
                let kept = compare_with(*op, &Values::with_capacity(self.types[left], 0), *number, &mut vec![]);
                if !kept {
                    return unknown(format!("{op:?} of {} and {number:?}", self.types[left].name()));
                }
                (Step::Compare(*op, left, *number), ValueType::Bool)
            }
            Expr::Binary {
                op: op @ (BinaryOp::Add | BinaryOp::Subtract | BinaryOp::Multiply | BinaryOp::Divide),
                left,
                right,
            } => {
                let (left, right) = (self.add(columns, left)?, self.add(columns, right)?);
                if [left, right].iter().any(|&side| self.types[side] != ValueType::Float32) {
                    return unknown(format!("{op:?} of anything but float32"));
                }
                (Step::Arithmetic(*op, left, right), ValueType::Float32)
            }
            Expr::IsIn { value, values } => {
                let value = self.add(columns, value)?;
                let mut table = Box::new([0; 256]);
                for literal in values {
                    match literal {
                        Literal::Int(n) if self.types[value] == ValueType::UInt8 => {
                            // A number that no uint8 has is in no cell.
                            if let Ok(n) = u8::try_from(*n) {
                                table[n as usize] = 1;
                            }
                        }
                        _ => return unknown(format!("is_in of {}", self.types[value].name())),
                    }
                }
                (Step::IsIn(value, table), ValueType::Bool)
            }
            other => return unknown(format!("{other:?}")),
        };
        self.known.push(expr.clone());
        self.steps.push(step);
        self.types.push(result);
        self.registers.push(Values::with_capacity(result, STRIP_CELLS));
        Ok(self.steps.len() - 1)
    }
}

/// The cells of a step's result: a part of the chunk if it is a column that is stored cell by cell.
fn operand<'a>(
    steps: &[Step],
    registers: &'a [Values<'static>],
    chunk: &'a Chunk<'_>,
    cells: &std::ops::Range<usize>,
    at: usize,
) -> Values<'a> {
    match steps[at] {
        Step::Load(column) if chunk.columns[column].repeat.cells() == 1 => {
            chunk.columns[column].values.slice(cells.clone())
        }
        _ => registers[at].slice(0..cells.len()),
    }
}

impl Program for Kernels {
    fn run(&mut self, chunk: &Chunk<'_>, each: &mut dyn FnMut(usize, &Strip<'_>) -> Result<()>) -> Result<()> {
        if chunk.columns.iter().any(|column| column.valid.is_some()) {
            return Err(Error::unsupported("expressions cannot work with missing cells yet"));
        }
        for cells in chunk.strips() {
            for (at, step) in self.steps.iter().enumerate() {
                let (before, rest) = self.registers.split_at_mut(at);
                let get = |at| operand(&self.steps, before, chunk, &cells, at);
                step.run(get, chunk, &cells, &mut rest[0]);
            }
            for (number, (filter, columns)) in self.outputs.iter().enumerate() {
                let get = |at| operand(&self.steps, &self.registers, chunk, &cells, at);
                let columns: Vec<_> = columns.iter().map(|&at| Column::dense(get(at), chunk.shape.len())).collect();
                let selected = filter.map(|at| match &self.registers[at] {
                    Values::Bool(kept) => &kept[..cells.len()],
                    _ => unreachable!("compile has checked it"),
                });
                each(number, &Strip { chunk, cells: cells.clone(), selected, columns: &columns })?;
            }
        }
        Ok(())
    }
}

impl Step {
    fn run<'a>(
        &self,
        get: impl Fn(usize) -> Values<'a>,
        chunk: &Chunk<'_>,
        cells: &std::ops::Range<usize>,
        out: &mut Values<'static>,
    ) {
        match self {
            Step::Load(column) => {
                let column = &chunk.columns[*column];
                if column.repeat.cells() > 1 {
                    repeat(column, chunk, cells, out);
                }
            }
            // The macro also makes an arm for float32, where the cast does nothing.
            #[allow(clippy::unnecessary_cast)]
            Step::ToFloat32(from) => {
                let out = register::<f32>(out);
                each_type!(&get(*from), cells => out.extend(cells.iter().map(|&v| v as f32)));
            }
            Step::Arithmetic(op, left, right) => {
                let (Values::Float32(a), Values::Float32(b)) = (get(*left), get(*right)) else { unreachable!() };
                let (pairs, out) = (a.iter().zip(b.iter()), register::<f32>(out));
                match op {
                    BinaryOp::Add => out.extend(pairs.map(|(a, b)| a + b)),
                    BinaryOp::Subtract => out.extend(pairs.map(|(a, b)| a - b)),
                    BinaryOp::Multiply => out.extend(pairs.map(|(a, b)| a * b)),
                    _ => out.extend(pairs.map(|(a, b)| a / b)),
                }
            }
            Step::Compare(op, left, number) => {
                compare_with(*op, &get(*left), *number, bools(out));
            }
            Step::And(left, right) => {
                let (Values::Bool(a), Values::Bool(b)) = (get(*left), get(*right)) else { unreachable!() };
                bools(out).extend(a.iter().zip(b.iter()).map(|(a, b)| a & b));
            }
            Step::IsIn(value, table) => {
                let Values::UInt8(cells) = get(*value) else { unreachable!() };
                bools(out).extend(cells.iter().map(|&v| table[v as usize]));
            }
        }
    }
}

fn register<'a, T: Native>(out: &'a mut Values<'static>) -> &'a mut Vec<T> {
    let Some(cells) = T::slice_mut(out) else { unreachable!("each step has a register of its type") };
    cells.clear();
    cells
}

fn bools<'a>(out: &'a mut Values<'static>) -> &'a mut Vec<u8> {
    let Values::Bool(cells) = out else { unreachable!("each step has a register of its type") };
    let cells = cells.to_mut();
    cells.clear();
    cells
}

/// Writes one value per cell of a column whose values cover several.
fn repeat(column: &Column<'_>, chunk: &Chunk<'_>, cells: &std::ops::Range<usize>, out: &mut Values<'static>) {
    let (place, last) = (chunk.shape.place(cells.start), chunk.shape.len() - 1);
    let mut stored = chunk.shape.iter().zip(column.repeat.iter()).map(|(cells, each)| cells.div_ceil(*each) as usize);
    let row = place[..last].iter().zip(&column.repeat[..last]).map(|(at, each)| (at / each) as usize);
    let row = row.zip(stored.clone()).fold(0, |all, (at, size)| all * size + at);
    let start = row * stored.next_back().unwrap_or(1);
    let (first, each) = (place[last] as usize, column.repeat[last] as usize);
    macro_rules! fill {
        ($($variant:ident),*) => {
            match (&column.values, out) {
                $((Values::$variant(from), Values::$variant(to)) => {
                    let to = to.to_mut();
                    to.clear();
                    if each == 2 && first % 2 == 0 && cells.len() % 2 == 0 {
                        let from = &from[start + first / 2..][..cells.len() / 2];
                        to.resize(cells.len(), from[0]);
                        to.chunks_exact_mut(2).zip(from).for_each(|(pair, &v)| pair.fill(v));
                    } else {
                        to.extend((first..first + cells.len()).map(|at| from[start + at / each]));
                    }
                })*
                _ => unreachable!("each step has a register of its type"),
            }
        };
    }
    fill!(Bool, Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Float32, Float64);
}

/// Compares cells with a number. Returns false, and writes nothing, if it does not know how.
fn compare_with(op: BinaryOp, cells: &Values<'_>, number: Literal, out: &mut Vec<u8>) -> bool {
    let Literal::Int(number) = number else { return false };
    match cells {
        Values::UInt8(cells) => u8::try_from(number).is_ok_and(|n| compare(op, cells, n, out)),
        Values::UInt16(cells) => u16::try_from(number).is_ok_and(|n| compare(op, cells, n, out)),
        _ => false,
    }
}

fn compare<T: Copy + PartialOrd>(op: BinaryOp, cells: &[T], n: T, out: &mut Vec<u8>) -> bool {
    match op {
        BinaryOp::Equal => out.extend(cells.iter().map(|&v| (v == n) as u8)),
        BinaryOp::NotEqual => out.extend(cells.iter().map(|&v| (v != n) as u8)),
        BinaryOp::Less => out.extend(cells.iter().map(|&v| (v < n) as u8)),
        BinaryOp::LessEqual => out.extend(cells.iter().map(|&v| (v <= n) as u8)),
        BinaryOp::Greater => out.extend(cells.iter().map(|&v| (v > n) as u8)),
        BinaryOp::GreaterEqual => out.extend(cells.iter().map(|&v| (v >= n) as u8)),
        _ => return false,
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use nautilus_core::Shape;
    use nautilus_core::plan::{Node, Plan};

    /// The filter and the NDVI of the plan that Python writes.
    fn season() -> OutputColumns {
        let plan = Plan::from_json(include_str!("../../nautilus-core/tests/plans/season.json")).unwrap();
        let (Node::Filter { condition, .. }, Node::Select { columns, .. }) = (&plan.nodes[1], &plan.nodes[2]) else {
            panic!("another plan")
        };
        let ndvi = columns.iter().find(|column| column.name == "ndvi").unwrap();
        OutputColumns { filter: Some(condition.clone()), columns: vec![ndvi.value.clone()] }
    }

    /// The same, written by hand for one cell.
    fn expected(red: u16, nir: u16, scl: u8) -> (f32, u8) {
        let (r, n) = (red as f32, nir as f32);
        ((n - r) / (n + r), ([4, 5, 6, 7, 11].contains(&scl) && red != 0 && nir != 0) as u8)
    }

    #[test]
    fn the_seasons_expression_with_a_band_of_half_the_resolution() {
        let shape = Shape::new(&[6, 2052]);
        let cells = shape.cells();
        let red: Vec<u16> = (0..cells).map(|i| (i * 7919 % 5000) as u16 * u16::from(i % 11 != 0)).collect();
        let nir: Vec<u16> = (0..cells).map(|i| (i * 104_729 % 6000) as u16 * u16::from(i % 13 != 0)).collect();
        let scl: Vec<u8> = (0..cells / 4).map(|i| (i * 31 % 12) as u8).collect();
        let chunk = Chunk {
            item: 0,
            block: 0,
            offset: Shape::zeros(2),
            shape,
            selected: None,
            columns: vec![
                Column::dense(u16::values(&red[..]), 2),
                Column::dense(u16::values(&nir[..]), 2),
                Column { values: u8::values(&scl[..]), valid: None, repeat: Shape::new(&[2, 2]) },
            ],
        };
        let columns = [("red", ValueType::UInt16), ("nir", ValueType::UInt16), ("scl", ValueType::UInt8)];
        let columns = columns.map(|(name, t)| (name.to_string(), t));
        let output = season();
        let mut program = compile(&columns, &[output.clone(), output]).unwrap();
        let mut seen = [0, 0];
        let each = &mut |number: usize, strip: &Strip<'_>| {
            assert_eq!(strip.cells.start, seen[number]);
            seen[number] = strip.cells.end;
            let (ndvi, kept) = (f32::slice(&strip.columns[0].values).unwrap(), strip.selected.unwrap());
            assert_eq!((ndvi.len(), kept.len()), (strip.cells.len(), strip.cells.len()));
            for ((cell, v), k) in strip.cells.clone().zip(ndvi).zip(kept) {
                let place = shape.place(cell);
                let class = scl[place[0] as usize / 2 * 1026 + place[1] as usize / 2];
                let (value, keep) = expected(red[cell], nir[cell], class);
                assert_eq!((v.to_bits(), *k), (value.to_bits(), keep), "cell {place:?}");
            }
            Ok(())
        };
        program.run(&chunk, each).unwrap();
        assert_eq!(seen, [cells, cells]);
    }

    #[test]
    fn what_it_cannot_compute_is_refused_before_the_run() {
        let columns = [("a".to_string(), ValueType::Int64)];
        let sum = Expr::binary(BinaryOp::Add, Expr::column("a"), Expr::column("a"));
        let refused = |expr| compile(&columns, &[OutputColumns { filter: None, columns: vec![expr] }]).err().unwrap();
        assert!(refused(sum).message.contains("Add"));
        assert!(refused(Expr::column("b")).message.contains("no column b"));
    }
}
