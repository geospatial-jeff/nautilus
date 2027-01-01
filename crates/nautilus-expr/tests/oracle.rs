//! Random expressions over random chunks must give what numpy and pyarrow give, which `oracle.py` computes.
//!
//! It runs with the Python that `PYO3_PYTHON` names, or else the environment of the repository, which has both.
//! `PROPTEST_CASES` sets the number of cases.

use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use nautilus_core::physical::OutputColumns;
use nautilus_core::plan::{BinaryOp, Expr, Literal};
use nautilus_core::{Chunk, Column, Shape, Strip, ValueType, Values};
use proptest::prelude::*;
use proptest::test_runner::{TestError, TestRunner};
use serde_json::json;

const TYPES: [ValueType; 11] = [
    ValueType::Bool,
    ValueType::Int8,
    ValueType::Int16,
    ValueType::Int32,
    ValueType::Int64,
    ValueType::UInt8,
    ValueType::UInt16,
    ValueType::UInt32,
    ValueType::UInt64,
    ValueType::Float32,
    ValueType::Float64,
];

/// Makes a case out of a list of random numbers. When the list is used up, every choice is the first one, so a shorter
/// list with smaller numbers is a simpler case, and proptest can shrink it.
struct Choices<'a>(std::slice::Iter<'a, u32>);

impl Choices<'_> {
    fn below(&mut self, n: usize) -> usize {
        self.0.next().map_or(0, |&choice| choice as usize % n)
    }
    fn of<T: Copy>(&mut self, all: &[T]) -> T {
        all[self.below(all.len())]
    }

    fn column(&mut self, columns: &[(String, ValueType)]) -> Expr {
        Expr::column(&columns[self.below(columns.len())].0)
    }

    fn expr(&mut self, columns: &[(String, ValueType)], result: ValueType, depth: usize) -> Expr {
        let kind = if depth == 0 { 0 } else { self.below(8) };
        let float = matches!(result, ValueType::Float32 | ValueType::Float64);
        match (kind, result) {
            (0 | 1, _) => {
                let known: Vec<_> = columns.iter().filter(|(_, of)| *of == result).cloned().collect();
                if known.is_empty() { self.column(columns).cast(result) } else { self.column(&known) }
            }
            (2, _) => {
                let from = self.of(&TYPES);
                self.expr(columns, from, depth - 1).cast(result)
            }
            (3, ValueType::Bool) => Expr::Not(Box::new(self.expr(columns, result, depth - 1))),
            (4, ValueType::Bool) => {
                let of = self.of(&TYPES);
                let count = self.of(&[2, 0, 1, 5, 40]);
                let value = Box::new(self.expr(columns, of, depth - 1));
                Expr::IsIn { value, values: (0..count).map(|_| self.any_number(of)).collect() }
            }
            (5 | 6, ValueType::Bool) => {
                let (of, op) = (self.of(&TYPES), self.of(&COMPARISONS));
                let left = self.expr(columns, of, depth - 1);
                match self.below(4) {
                    0 => Expr::binary(op, left, self.expr(columns, of, depth - 1)),
                    1 => Expr::binary(op, Expr::Literal(self.any_number(of)), left),
                    _ => Expr::binary(op, left, Expr::Literal(self.any_number(of))),
                }
            }
            (_, ValueType::Bool) => {
                let op = self.of(&[BinaryOp::And, BinaryOp::Or]);
                self.operands(columns, op, ValueType::Bool, depth)
            }
            (7, ValueType::Float64) => {
                let of = self.of(&TYPES[1..]);
                let of = if of == ValueType::Float32 { ValueType::Float64 } else { of };
                self.operands(columns, BinaryOp::Divide, of, depth)
            }
            (7, _) if float => self.operands(columns, BinaryOp::Divide, result, depth),
            _ => {
                let op = self.of(&[BinaryOp::Add, BinaryOp::Subtract, BinaryOp::Multiply]);
                self.operands(columns, op, result, depth)
            }
        }
    }

    /// Two operands of a type, of which one can be a number that the type holds.
    fn operands(&mut self, columns: &[(String, ValueType)], op: BinaryOp, of: ValueType, depth: usize) -> Expr {
        let left = self.expr(columns, of, depth - 1);
        match self.below(4) {
            0 | 1 => Expr::binary(op, left, self.expr(columns, of, depth - 1)),
            2 => Expr::binary(op, left, Expr::Literal(self.number(of))),
            _ => Expr::binary(op, Expr::Literal(self.number(of)), left),
        }
    }

    /// A number that the type holds.
    fn number(&mut self, of: ValueType) -> Literal {
        match of {
            ValueType::Bool => Literal::Bool(self.below(2) == 1),
            ValueType::Float32 | ValueType::Float64 => match self.below(12) {
                at @ 0..9 => Literal::Float(FLOATS[at]),
                at => Literal::Int([3, i64::MAX, -(1 << 53) - 1][at - 9]),
            },
            _ => {
                let bits = 8 * of.size() as u32;
                let signed = matches!(of, ValueType::Int8 | ValueType::Int16 | ValueType::Int32 | ValueType::Int64);
                let max = if signed { i64::MAX >> (64 - bits) } else { (u64::MAX >> (64 - bits)).min(1 << 62) as i64 };
                let min = if signed { -max - 1 } else { 0 };
                Literal::Int(self.of(&[0, 1, 2, 7, max, min, max - 1, max / 3]))
            }
        }
    }

    /// A number to compare with, which the type need not hold.
    fn any_number(&mut self, of: ValueType) -> Literal {
        match self.below(8) {
            0..4 => self.number(of),
            _ if of == ValueType::Bool => self.number(of),
            4 => Literal::Float(self.of(&FLOATS)),
            _ => Literal::Int(self.of(&[300, -1, 70_000, -200, 1 << 40, i64::MIN, i64::MAX])),
        }
    }

    fn chunk(&mut self, columns: &[(String, ValueType)]) -> Chunk<'static> {
        const ROWS: [u32; 8] = [3, 1, 1023, 1024, 1025, 2050, 700, 2];
        let row = self.of(&ROWS);
        let shape = match self.below(4) {
            0 => vec![row],
            1 => vec![1 + self.below(5) as u32, row],
            2 => vec![3, row],
            _ => vec![2, 1 + self.below(3) as u32, row],
        };
        let shape = Shape::new(&shape);
        let columns = columns.iter().map(|(_, of)| {
            let repeat = (0..shape.len()).map(|_| self.of(&[1, 1, 2, 3, 1500])).collect::<Vec<_>>();
            let repeat = if self.below(2) == 0 { Shape::ones(shape.len()) } else { Shape::new(&repeat) };
            let stored: usize = shape.iter().zip(repeat.iter()).map(|(n, each)| n.div_ceil(*each) as usize).product();
            let seed = self.0.next().map_or(1, |seed| *seed as u64);
            let valid = (self.below(3) == 1).then(|| {
                let mut random = Random(seed ^ 0xABCD);
                (0..stored).map(|_| (random.next() % 4 != 0) as u8).collect::<Vec<_>>().into()
            });
            Column { values: cells(*of, stored, seed), valid, repeat }
        });
        let columns = columns.collect();
        Chunk { item: 0, block: 0, offset: Shape::zeros(shape.len()), shape, selected: None, columns, extra: vec![] }
    }
}

const COMPARISONS: [BinaryOp; 6] = [
    BinaryOp::Equal,
    BinaryOp::NotEqual,
    BinaryOp::Less,
    BinaryOp::LessEqual,
    BinaryOp::Greater,
    BinaryOp::GreaterEqual,
];
const FLOATS: [f64; 9] = [0.0, 0.1, 2.5, -0.0, -3.0, 1e40, f64::NAN, f64::INFINITY, 4e9];

struct Random(u64);

impl Random {
    /// SplitMix64.
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mixed = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }
}

/// Values of which many are at the ends of their type, equal to each other, or special.
fn cells(of: ValueType, count: usize, seed: u64) -> Values<'static> {
    let mut random = Random(seed);
    macro_rules! integers {
        ($variant:ident $native:ty) => {{
            let mut cell = || match random.next() % 8 {
                0 => <$native>::MAX,
                1 => <$native>::MIN,
                2 => 0,
                3..6 => (random.next() % 12) as $native,
                _ => random.next() as $native,
            };
            Values::$variant((0..count).map(|_| cell()).collect::<Vec<_>>().into())
        }};
    }
    macro_rules! floats {
        ($variant:ident $native:ty) => {{
            let mut cell = || match random.next() % 8 {
                0 => <$native>::NAN,
                1 => FLOATS[random.next() as usize % FLOATS.len()] as $native,
                2 => [-1.0, 255.0, 256.5, -129.0, 65_535.9, <$native>::MAX, <$native>::MIN_POSITIVE]
                    [random.next() as usize % 7],
                3..6 => (random.next() % 2000) as $native / 8.0 - 50.0,
                _ => <$native>::from_bits(random.next() as _),
            };
            Values::$variant((0..count).map(|_| cell()).collect::<Vec<_>>().into())
        }};
    }
    match of {
        ValueType::Bool => Values::Bool((0..count).map(|_| (random.next() & 1) as u8).collect::<Vec<_>>().into()),
        ValueType::Int8 => integers!(Int8 i8),
        ValueType::Int16 => integers!(Int16 i16),
        ValueType::Int32 => integers!(Int32 i32),
        ValueType::Int64 => integers!(Int64 i64),
        ValueType::UInt8 => integers!(UInt8 u8),
        ValueType::UInt16 => integers!(UInt16 u16),
        ValueType::UInt32 => integers!(UInt32 u32),
        ValueType::UInt64 => integers!(UInt64 u64),
        ValueType::Float32 => floats!(Float32 f32),
        ValueType::Float64 => floats!(Float64 f64),
    }
}

/// `oracle.py` in a process of its own.
struct Oracle {
    process: Child,
    to: Option<ChildStdin>,
    from: BufReader<ChildStdout>,
    /// It has not given its whole answer yet, or never will.
    busy: bool,
}

/// What the oracle says of an expression.
struct Answer {
    value_type: String,
    bytes: Vec<u8>,
    valid: Vec<u8>,
}

impl Oracle {
    fn start() -> Oracle {
        let here = env!("CARGO_MANIFEST_DIR");
        let python = std::env::var("PYO3_PYTHON").unwrap_or_else(|_| format!("{here}/../../.venv/bin/python"));
        let mut command = Command::new(&python);
        command.arg(format!("{here}/tests/oracle.py")).stdin(Stdio::piped()).stdout(Stdio::piped());
        let mut process = command.spawn().unwrap_or_else(|e| panic!("{python}: {e}; it needs numpy and pyarrow"));
        let (to, from) = (process.stdin.take(), BufReader::new(process.stdout.take().unwrap()));
        Oracle { process, to, from, busy: false }
    }

    fn ask(&mut self, columns: &[(String, ValueType)], chunk: &Chunk<'_>, expressions: &[&Expr]) -> Vec<Answer> {
        let described = columns.iter().zip(&chunk.columns).map(|((name, of), column)| {
            json!({"name": name, "type": of.name(), "repeat": column.repeat.to_vec(), "mask": column.valid.is_some()})
        });
        let described: Vec<_> = described.collect();
        let request = json!({"shape": chunk.shape.to_vec(), "columns": described, "expressions": expressions});
        let mut bytes = request.to_string().into_bytes();
        bytes.push(b'\n');
        for column in &chunk.columns {
            bytes.extend(column.values.as_bytes());
            bytes.extend(column.valid.iter().flat_map(|valid| valid.iter()));
        }
        self.busy = true;
        let to = self.to.as_mut().unwrap();
        to.write_all(&bytes).and_then(|()| to.flush()).expect("the oracle has failed, see above");

        let mut line = String::new();
        self.from.read_line(&mut line).unwrap();
        let types: Vec<String> = serde_json::from_str(&line).expect("the oracle has failed, see above");
        let cells = chunk.shape.cells();
        let answer = |value_type: String| {
            let of = TYPES.iter().find(|of| of.name() == value_type).unwrap();
            let (mut bytes, mut valid) = (vec![0; cells * of.size()], vec![0; cells]);
            self.from.read_exact(&mut bytes).and_then(|()| self.from.read_exact(&mut valid)).unwrap();
            Answer { value_type, bytes, valid }
        };
        let answers = types.into_iter().map(answer).collect();
        self.busy = false;
        answers
    }
}

impl Drop for Oracle {
    fn drop(&mut self) {
        drop(self.to.take());
        let _ = self.process.wait();
    }
}

/// Whether two cells are the same value: all NaN are.
fn same(of: ValueType, a: &[u8], b: &[u8]) -> bool {
    let nan = |bytes: &[u8]| match of {
        ValueType::Float32 => f32::from_le_bytes(bytes.try_into().unwrap()).is_nan(),
        ValueType::Float64 => f64::from_le_bytes(bytes.try_into().unwrap()).is_nan(),
        _ => false,
    };
    a == b || (nan(a) && nan(b))
}

type Columns = Vec<(String, ValueType)>;

/// The expressions of a case.
fn outputs(choices: &mut Choices<'_>) -> (Columns, Vec<OutputColumns>) {
    let columns = (0..5).map(|at| (format!("c{at}"), choices.of(&TYPES))).collect::<Vec<_>>();
    let mut outputs = vec![];
    for _ in 0..1 + choices.below(3) {
        let filter = (choices.below(2) == 1).then(|| choices.expr(&columns, ValueType::Bool, 4));
        let mut wanted = vec![];
        for _ in 0..1 + choices.below(2) {
            let of = choices.of(&TYPES);
            wanted.push(choices.expr(&columns, of, 4));
        }
        outputs.push(OutputColumns { filter, columns: wanted });
    }
    (columns, outputs)
}

fn check(oracle: &mut Oracle, choices: &[u32]) {
    let mut choices = Choices(choices.iter());
    let (columns, outputs) = outputs(&mut choices);
    let mut program = nautilus_expr::compile(&columns, &outputs).unwrap();
    // The second chunk finds the registers as the first has left them.
    for _ in 0..2 {
        let chunk = choices.chunk(&columns);
        let expressions: Vec<_> =
            outputs.iter().flat_map(|output| output.filter.iter().chain(&output.columns)).collect();
        let mut answers = oracle.ask(&columns, &chunk, &expressions).into_iter();
        let expected: Vec<(Option<Answer>, Vec<Answer>)> = outputs
            .iter()
            .map(|output| {
                let filter = output.filter.as_ref().map(|_| answers.next().unwrap());
                (filter, answers.by_ref().take(output.columns.len()).collect())
            })
            .collect();
        let missing: Vec<_> = chunk.columns.iter().map(|column| column.valid.is_some()).collect();
        let promised = |output| nautilus_expr::result_columns(&columns, &missing, output).unwrap();
        let promised: Vec<_> = outputs.iter().map(promised).collect();
        let mut strips: Vec<_> = outputs.iter().map(|_| chunk.strips()).collect();
        let each = &mut |number: usize, strip: &Strip<'_>| {
            assert_eq!(Some(strip.cells.clone()), strips[number].next());
            let (filter, wanted) = &expected[number];
            let kept = |cell: usize| filter.as_ref().is_none_or(|kept| kept.bytes[cell] & kept.valid[cell] != 0);
            assert_eq!(strip.selected.is_some(), filter.is_some());
            if let Some(selected) = strip.selected {
                assert!(strip.cells.clone().map(|cell| kept(cell) as u8).eq(selected.iter().copied()), "the filter");
            }
            assert_eq!(strip.columns.len(), wanted.len());
            for ((column, answer), promised) in strip.columns.iter().zip(wanted).zip(&promised[number]) {
                let (of, size) = (column.values.value_type(), column.values.value_type().size());
                assert_eq!((of.name(), column.repeat.cells()), (&answer.value_type[..], 1));
                assert_eq!(promised.value_type, of);
                assert!(promised.missing || column.valid.is_none(), "a mask that was not promised");
                assert_eq!(column.values.len(), strip.cells.len());
                for (at, cell) in strip.cells.clone().enumerate().filter(|(_, cell)| kept(*cell)) {
                    let valid = column.valid.as_ref().map_or(1, |valid| valid[at]);
                    assert_eq!(valid, answer.valid[cell], "the mask of cell {cell}");
                    let (a, b) = (&column.values.as_bytes()[at * size..][..size], &answer.bytes[cell * size..][..size]);
                    assert!(valid == 0 || same(of, a, b), "cell {cell}: {a:?}, and numpy has {b:?}");
                }
            }
            Ok(())
        };
        program.run(&chunk, each).unwrap();
        assert!(strips.iter_mut().all(|strips| strips.next().is_none()));
    }
}

#[test]
fn random_expressions_equal_numpy_and_pyarrow() {
    let oracle = std::cell::RefCell::new(Oracle::start());
    let cases = std::env::var("PROPTEST_CASES").map_or(1000, |cases| cases.parse().unwrap());
    let config = ProptestConfig { cases, failure_persistence: None, ..ProptestConfig::default() };
    let mut runner = TestRunner::new(config);
    let choices = proptest::collection::vec(any::<u32>(), 0..150);
    let result = runner.run(&choices, |choices| {
        let mut oracle = oracle.borrow_mut();
        // An expression at which it fails ends it, and proptest goes on to look for a simpler one.
        if oracle.busy {
            *oracle = Oracle::start();
        }
        check(&mut oracle, &choices);
        Ok(())
    });
    if let Err(TestError::Fail(reason, choices)) = result {
        let mut choices = Choices(choices.iter());
        let (columns, outputs) = outputs(&mut choices);
        let chunk = choices.chunk(&columns);
        panic!("{reason}\n{columns:?}\n{outputs:#?}\nshape {:?}", chunk.shape);
    }
    result.unwrap();
}
