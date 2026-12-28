//! The loops, one operation each. All slices of a call have the same length unless it says otherwise.
//!
//! No loop but the search in a long list branches on a cell, so that the compiler can turn it into vector instructions.
//! `benches/ndvi.rs` shows when one of those that NDVI needs has lost them.

use nautilus_core::plan::BinaryOp;
use nautilus_core::{Column, Native, Shape, Values, each_type};

/// Runs `$body` with both operands bound to slices of the same type.
macro_rules! same_type {
    ($left:expr, $right:expr, [$($variant:ident)*], $a:ident, $b:ident => $body:expr) => {
        match ($left, $right) {
            $((Values::$variant($a), Values::$variant($b)) => $body,)*
            _ => unreachable!("compile gives both operands the same type"),
        }
    };
}

/// `a op b`, for operands of one type.
pub fn binary(op: BinaryOp, a: &Values<'_>, b: &Values<'_>, out: &mut Values<'static>, cells: usize) {
    use BinaryOp::*;
    match op {
        Add | Subtract | Multiply | Divide => {
            same_type!(a, b, [Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64 Float32 Float64], a, b => {
                arithmetic(op, a, b, typed(out, cells))
            })
        }
        And => zip(bytes(a), bytes(b), bools(out, cells), |a, b| a & b),
        Or => zip(bytes(a), bytes(b), bools(out, cells), |a, b| a | b),
        _ => same_type!(a, b, [Bool Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64 Float32 Float64], a, b => {
            compare(op, a, b, bools(out, cells))
        }),
    }
}

fn zip<T: Copy, O>(a: &[T], b: &[T], out: &mut [O], f: impl Fn(T, T) -> O) {
    out.iter_mut().zip(a.iter().zip(b)).for_each(|(out, (&a, &b))| *out = f(a, b));
}

trait Number: Native {
    fn add(self, other: Self) -> Self;
    fn subtract(self, other: Self) -> Self;
    fn multiply(self, other: Self) -> Self;
    fn divide(self, other: Self) -> Self;
}
macro_rules! integers {
    ($($native:ty)*) => {$(impl Number for $native {
        fn add(self, other: Self) -> Self { self.wrapping_add(other) }
        fn subtract(self, other: Self) -> Self { self.wrapping_sub(other) }
        fn multiply(self, other: Self) -> Self { self.wrapping_mul(other) }
        fn divide(self, _: Self) -> Self { unreachable!("compile divides integers in float64") }
    })*};
}
macro_rules! floats {
    ($($native:ty)*) => {$(impl Number for $native {
        fn add(self, other: Self) -> Self { self + other }
        fn subtract(self, other: Self) -> Self { self - other }
        fn multiply(self, other: Self) -> Self { self * other }
        fn divide(self, other: Self) -> Self { self / other }
    })*};
}
integers!(i8 i16 i32 i64 u8 u16 u32 u64);
floats!(f32 f64);

fn arithmetic<T: Number>(op: BinaryOp, a: &[T], b: &[T], out: &mut [T]) {
    match op {
        BinaryOp::Add => zip(a, b, out, T::add),
        BinaryOp::Subtract => zip(a, b, out, T::subtract),
        BinaryOp::Multiply => zip(a, b, out, T::multiply),
        _ => zip(a, b, out, T::divide),
    }
}

fn compare<T: Copy + PartialOrd>(op: BinaryOp, a: &[T], b: &[T], out: &mut [u8]) {
    match op {
        BinaryOp::Equal => zip(a, b, out, |a, b| (a == b) as u8),
        BinaryOp::NotEqual => zip(a, b, out, |a, b| (a != b) as u8),
        BinaryOp::Less => zip(a, b, out, |a, b| (a < b) as u8),
        BinaryOp::LessEqual => zip(a, b, out, |a, b| (a <= b) as u8),
        BinaryOp::Greater => zip(a, b, out, |a, b| (a > b) as u8),
        _ => zip(a, b, out, |a, b| (a >= b) as u8),
    }
}

pub fn not(value: &Values<'_>, out: &mut Values<'static>, cells: usize) {
    bools(out, cells).iter_mut().zip(bytes(value)).for_each(|(out, v)| *out = v ^ 1);
}

/// Each cell in the type of `out`, by the rules that the crate's documentation gives.
pub fn cast(value: &Values<'_>, out: &mut Values<'static>, cells: usize) {
    macro_rules! each {
        ($from:expr, $to:expr, $v:ident => $cast:expr) => {
            $to.to_mut()[..cells].iter_mut().zip($from.iter()).for_each(|(out, &$v)| *out = $cast)
        };
    }
    // The macro also makes arms for types that are the same.
    #[allow(clippy::unnecessary_cast)]
    {
        each_type!(value, from => match out {
            Values::Bool(to) => each!(from, to, v => is_not_zero(v) as u8),
            // `as` alone would take the nearest number of the small type, and not the low bits of an int32.
            Values::Int8(to) => each!(from, to, v => v as i32 as i8),
            Values::Int16(to) => each!(from, to, v => v as i32 as i16),
            Values::UInt8(to) => each!(from, to, v => v as i32 as u8),
            Values::UInt16(to) => each!(from, to, v => v as i32 as u16),
            Values::Int32(to) => each!(from, to, v => v as i32),
            Values::Int64(to) => each!(from, to, v => v as i64),
            Values::UInt32(to) => each!(from, to, v => v as u32),
            Values::UInt64(to) => each!(from, to, v => v as u64),
            Values::Float32(to) => each!(from, to, v => v as f32),
            Values::Float64(to) => each!(from, to, v => v as f64),
        })
    }
}

fn is_not_zero<T: Default + PartialEq>(v: T) -> bool {
    v != T::default()
}

/// Up to this many numbers, comparing a strip with each of them is faster than looking up each cell.
const FEW: usize = 16;

/// Whether each cell is in `list`, which is sorted and has the type of the cells.
pub fn is_in(value: &Values<'_>, list: &Values<'_>, out: &mut Values<'static>, cells: usize) {
    let out = bools(out, cells);
    match (value, list) {
        (Values::UInt8(value), Values::UInt8(list)) if list.len() > FEW => {
            // One entry per possible value.
            let mut table = [0; 256];
            list.iter().for_each(|&n| table[n as usize] = 1);
            out.iter_mut().zip(value.iter()).for_each(|(out, &v)| *out = table[v as usize]);
        }
        _ => {
            same_type!(value, list, [Bool Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64 Float32 Float64], value, list => {
                search(value, list, out)
            })
        }
    }
}

fn search<T: Copy + PartialOrd>(value: &[T], list: &[T], out: &mut [u8]) {
    if list.len() <= FEW {
        out.fill(0);
        for &n in list {
            out.iter_mut().zip(value).for_each(|(out, &v)| *out |= (v == n) as u8);
        }
    } else {
        for (out, &v) in out.iter_mut().zip(value) {
            // Finds 0.0 also for -0.0, and nothing for NaN.
            *out = list.get(list.partition_point(|&n| n < v)).is_some_and(|&n| n == v) as u8;
        }
    }
}

/// The mask of `and` and `or`. An operand that has the value `by` decides the result alone, if it is present; without
/// a mask it always is.
pub fn decided(by: bool, a: (&[u8], Option<&[u8]>), b: (&[u8], Option<&[u8]>), out: &mut [u8]) {
    let flip = !by as u8;
    let (a_decides, b_decides) = (a.0.iter().map(|v| v ^ flip), b.0.iter().map(|v| v ^ flip));
    let decides = a_decides.zip(b_decides);
    match (a.1, b.1) {
        (Some(a), Some(b)) => {
            let masks = a.iter().zip(b);
            for ((out, (x, y)), (a, b)) in out.iter_mut().zip(decides).zip(masks) {
                *out = (a & b) | (a & x) | (b & y);
            }
        }
        (Some(a), None) => out.iter_mut().zip(decides).zip(a).for_each(|((out, (_, y)), a)| *out = a | y),
        (None, Some(b)) => out.iter_mut().zip(decides).zip(b).for_each(|((out, (x, _)), b)| *out = b | x),
        (None, None) => out.fill(1),
    }
}

pub fn both(a: &[u8], b: &[u8], out: &mut [u8]) {
    zip(a, b, out, |a, b| a & b);
}

/// Writes one value per cell for a column whose values cover several, from cell `first` of a chunk of `shape` on.
pub fn repeat(column: &Column<'_>, shape: &Shape, first: usize, out: &mut Values<'static>, cells: usize) {
    let stored = Stored::new(shape, &column.repeat, first);
    match (&column.values, out) {
        (Values::Bool(from), Values::Bool(to)) => stored.repeat(from, &mut to.to_mut()[..cells]),
        (from, to) => {
            same_type!(from, to, [Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64 Float32 Float64], from, to => {
                stored.repeat(from, &mut to.to_mut()[..cells])
            })
        }
    }
}

/// As [`repeat`], for the mask of the column.
pub fn repeat_mask(mask: &[u8], repeat: &Shape, shape: &Shape, first: usize, out: &mut [u8]) {
    Stored::new(shape, repeat, first).repeat(mask, out);
}

/// Where the values of a strip begin in a column whose values cover several cells.
struct Stored {
    /// The first value of the row.
    row: usize,
    /// The first cell in its row.
    first: usize,
    /// Cells of a row that one value covers.
    each: usize,
}

impl Stored {
    fn new(shape: &Shape, repeat: &Shape, first: usize) -> Stored {
        let (place, last) = (shape.place(first), shape.len() - 1);
        let row = (0..last)
            .fold(0, |row, at| row * shape[at].div_ceil(repeat[at]) as usize + (place[at] / repeat[at]) as usize);
        let each = repeat[last];
        Stored { row: row * shape[last].div_ceil(each) as usize, first: place[last] as usize, each: each as usize }
    }

    fn repeat<T: Copy>(&self, from: &[T], out: &mut [T]) {
        let (from, first, each) = (&from[self.row..], self.first, self.each);
        if each == 1 {
            out.copy_from_slice(&from[first..first + out.len()]);
        } else if each == 2 && first.is_multiple_of(2) {
            // In pieces of a fixed size the compiler finds the vector instruction: 0.03 ns a cell in place of 0.18.
            let from = &from[first / 2..][..out.len().div_ceil(2)];
            let (pieces, rest) = out.as_chunks_mut::<32>();
            let (halves, last) = from.split_at(pieces.len() * 16);
            for (piece, half) in pieces.iter_mut().zip(halves.as_chunks::<16>().0) {
                *piece = std::array::from_fn(|at| half[at / 2]);
            }
            rest.iter_mut().enumerate().for_each(|(at, out)| *out = last[at / 2]);
        } else {
            let (mut out, mut at) = (out, first);
            while !out.is_empty() {
                let (part, rest) = out.split_at_mut((each - at % each).min(out.len()));
                part.fill(from[at / each]);
                at += part.len();
                out = rest;
            }
        }
    }
}

/// The first cells of a register, which has its type from compile.
fn typed<'a, T: Native>(out: &'a mut Values<'static>, cells: usize) -> &'a mut [T] {
    let Some(all) = T::slice_mut(out) else { unreachable!("compile gives a register the type of its step") };
    &mut all[..cells]
}

fn bools<'a>(out: &'a mut Values<'static>, cells: usize) -> &'a mut [u8] {
    let Values::Bool(all) = out else { unreachable!("compile gives a register the type of its step") };
    &mut all.to_mut()[..cells]
}

/// The cells of a bool.
pub fn bytes<'a>(value: &'a Values<'_>) -> &'a [u8] {
    let Values::Bool(cells) = value else { unreachable!("compile has checked that it is a bool") };
    cells
}

/// Fills a register with a number, given as one cell.
pub fn fill(number: &Values<'_>, out: &mut Values<'static>) {
    let bytes = number.as_bytes();
    out.as_bytes_mut().chunks_exact_mut(bytes.len()).for_each(|cell| cell.copy_from_slice(bytes));
}
