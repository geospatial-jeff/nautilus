//! The loops. Each folds the cells of one strip into one part of a state.
//!
//! [`fold`] has the loops over the kinds of slots, once for all; what is computed comes in as two closures. The types
//! of cells and states have been compared before a kernel is called, so a pair that does not fit is a panic.

use nautilus_core::{Native, STRIP_CELLS, ValueType, Values, each_type};

/// Writes into `out` how far each key is above `low`; `u32::MAX` if it is further than that, or below.
#[allow(clippy::unnecessary_cast)]
pub(crate) fn above(keys: &Values<'_>, low: i64, out: &mut Vec<u32>) {
    // As an unsigned number, what lies below is far above.
    let slot = |key: i64| (key.wrapping_sub(low) as u64).min(u32::MAX as u64) as u32;
    out.clear();
    each_type!(keys, keys => out.extend(keys.iter().map(|&key| slot(key as i64))));
}

/// Neighbouring cells of a strip with one slot: the first, the one after the last, the slot.
pub(crate) type Run = (usize, usize, usize);

/// Which slot each cell of a strip belongs to.
#[derive(Clone, Copy)]
pub(crate) enum Slots<'a> {
    /// All cells to one.
    One(usize),
    /// Neighbouring cells to neighbouring slots, from this one on.
    Cells(usize),
    /// Stretches of cells to one slot each. Cells in none of them have no slot.
    Runs(&'a [Run]),
    /// One entry per cell, all below the number of slots.
    Index(&'a [u32]),
}

/// One byte per cell, 1 for those to fold. The others may hold anything, NaN too, so no kernel may compute with them.
type Kept<'a> = Option<&'a [u8]>;

/// Folds cell by cell with `one`, or with `many` where neighbours share a slot.
fn fold<T: Copy, S>(
    slots: Slots<'_>,
    kept: Kept<'_>,
    cells: &[T],
    state: &mut [S],
    mut one: impl FnMut(&mut S, T, bool),
    mut many: impl FnMut(&mut S, &[T], Kept<'_>),
) {
    match (slots, kept) {
        (Slots::One(slot), _) => many(&mut state[slot], cells, kept),
        (Slots::Runs(runs), _) => {
            for &(from, to, slot) in runs {
                many(&mut state[slot], &cells[from..to], kept.map(|kept| &kept[from..to]));
            }
        }
        (Slots::Cells(first), None) => {
            state[first..first + cells.len()].iter_mut().zip(cells).for_each(|(s, &v)| one(s, v, true));
        }
        (Slots::Cells(first), Some(kept)) => {
            let state = state[first..first + cells.len()].iter_mut();
            state.zip(cells).zip(kept).for_each(|((s, &v), &kept)| one(s, v, kept != 0));
        }
        (Slots::Index(index), None) => {
            index.iter().zip(cells).for_each(|(&slot, &v)| one(&mut state[slot as usize], v, true));
        }
        (Slots::Index(index), Some(kept)) => {
            let cells = index.iter().zip(cells).zip(kept);
            cells.for_each(|((&slot, &v), &kept)| one(&mut state[slot as usize], v, kept != 0));
        }
    }
}

/// A number that a state adds up.
trait Total: Native {
    const ZERO: Self;
    const LOWEST: Self;
    const HIGHEST: Self;
    fn one_if(kept: bool) -> Self;
    fn from_count(n: u32) -> Option<Self>;
    /// The sum, and whether it does not fit.
    fn plus(self, more: Self) -> (Self, bool);
}
macro_rules! integer_totals {
    ($($t:ty),*) => { $(impl Total for $t {
        const ZERO: Self = 0;
        const LOWEST: Self = <$t>::MIN;
        const HIGHEST: Self = <$t>::MAX;
        fn one_if(kept: bool) -> Self { kept as $t }
        fn from_count(n: u32) -> Option<Self> { n.try_into().ok() }
        fn plus(self, more: Self) -> (Self, bool) { self.overflowing_add(more) }
    })* };
}
integer_totals!(i8, i16, i32, i64, u8, u16, u32, u64);
macro_rules! float_totals {
    ($($t:ty),*) => { $(impl Total for $t {
        const ZERO: Self = 0.0;
        const LOWEST: Self = <$t>::NEG_INFINITY;
        const HIGHEST: Self = <$t>::INFINITY;
        fn one_if(kept: bool) -> Self { kept as u8 as $t }
        fn from_count(n: u32) -> Option<Self> { Some(n as $t) }
        fn plus(self, more: Self) -> (Self, bool) { (self + more, false) }
    })* };
}
float_totals!(f32, f64);

/// Cells that are folded side by side, which the compiler turns into vector instructions. For floats it may not do so
/// by itself, because the order of the additions changes.
const LANES: usize = 8;

/// Adds the kept cells to float64, int64 or uint64. False if a sum does not fit. An intermediate one counts too, so
/// whether int64 values of both signs near its ends are refused depends on their order.
#[allow(clippy::unnecessary_cast)]
#[must_use]
pub(crate) fn sum(slots: Slots<'_>, kept: Kept<'_>, values: &Values<'_>, state: &mut Values<'static>) -> bool {
    match state {
        Values::Float64(state) => {
            each_type!(values, cells => sum_cells(slots, kept, cells, state.to_mut(), |v| v as f64))
        }
        Values::Int64(state) => {
            each_type!(values, cells => sum_cells(slots, kept, cells, state.to_mut(), |v| v as i64))
        }
        Values::UInt64(state) => {
            each_type!(values, cells => sum_cells(slots, kept, cells, state.to_mut(), |v| v as u64))
        }
        _ => unreachable!("a sum has 64 bits"),
    }
}

fn sum_cells<T: Copy, S: Total>(
    slots: Slots<'_>,
    kept: Kept<'_>,
    cells: &[T],
    state: &mut [S],
    to: impl Fn(T) -> S + Copy,
) -> bool {
    let (mut over, mut over_many) = (false, false);
    let add = |s: &mut S, v: T, kept: bool, over: &mut bool| {
        let (sum, wrapped) = s.plus(if kept { to(v) } else { S::ZERO });
        *s = sum;
        *over |= wrapped;
    };
    let one = |s: &mut S, v: T, kept: bool| add(s, v, kept, &mut over);
    let many = |s: &mut S, cells: &[T], kept: Kept<'_>| {
        let mut lanes = [S::ZERO; LANES];
        let mut over = false;
        match kept {
            None => {
                for part in cells.chunks(LANES) {
                    lanes.iter_mut().zip(part).for_each(|(s, &v)| add(s, v, true, &mut over));
                }
            }
            Some(kept) => {
                for (part, kept) in cells.chunks(LANES).zip(kept.chunks(LANES)) {
                    let cells = lanes.iter_mut().zip(part).zip(kept);
                    cells.for_each(|((s, &v), &kept)| add(s, v, kept != 0, &mut over));
                }
            }
        }
        for lane in lanes {
            let (sum, wrapped) = s.plus(lane);
            *s = sum;
            over |= wrapped;
        }
        over_many |= over;
    };
    fold(slots, kept, cells, state, one, many);
    !(over | over_many)
}

/// Whether `new` replaces `old`. NaN is a value and spreads.
#[allow(clippy::eq_op)]
fn better<const MAX: bool, T: Copy + PartialOrd>(new: T, old: T) -> bool {
    (if MAX { new > old } else { new < old }) | (new != new)
}

/// Keeps the largest value if `MAX`, else the smallest.
pub(crate) fn extreme<const MAX: bool>(
    slots: Slots<'_>,
    kept: Kept<'_>,
    values: &Values<'_>,
    state: &mut Values<'static>,
) {
    if let (Values::Bool(cells), Values::Bool(state)) = (values, &mut *state) {
        return extreme_cells::<MAX, _>(slots, kept, cells, state.to_mut());
    }
    each_type!(state, state => {
        let state = state.to_mut();
        extreme_cells::<MAX, _>(slots, kept, of_type(state, values), state)
    });
}

fn extreme_cells<const MAX: bool, T: Copy + PartialOrd>(
    slots: Slots<'_>,
    kept: Kept<'_>,
    cells: &[T],
    state: &mut [T],
) {
    let one = |s: &mut T, v: T, kept: bool| *s = if kept & better::<MAX, _>(v, *s) { v } else { *s };
    let many = |s: &mut T, cells: &[T], kept: Kept<'_>| {
        let mut lanes = [*s; LANES];
        match kept {
            None => {
                for part in cells.chunks(LANES) {
                    lanes.iter_mut().zip(part).for_each(|(s, &v)| one(s, v, true));
                }
            }
            Some(kept) => {
                for (part, kept) in cells.chunks(LANES).zip(kept.chunks(LANES)) {
                    lanes.iter_mut().zip(part).zip(kept).for_each(|((s, &v), &kept)| one(s, v, kept != 0));
                }
            }
        }
        lanes.into_iter().for_each(|lane| one(s, lane, true));
    };
    fold(slots, kept, cells, state, one, many);
}

/// `values` as cells of the type of `like`.
fn of_type<'a, T: Native>(like: &[T], values: &'a Values<'_>) -> &'a [T] {
    let _ = like;
    T::slice(values).unwrap_or_else(|| unreachable!("{} is not {}", values.value_type().name(), T::TYPE.name()))
}

/// Counts the kept ones of a strip's `cells` cells. False if a count does not fit.
#[must_use]
pub(crate) fn count(slots: Slots<'_>, kept: Kept<'_>, cells: usize, state: &mut Values<'static>) -> bool {
    each_type!(state, state => count_cells(slots, kept, cells, state.to_mut()))
}

fn count_cells<S: Total>(slots: Slots<'_>, kept: Kept<'_>, cells: usize, state: &mut [S]) -> bool {
    let (mut over, mut over_many) = (false, false);
    let one = |s: &mut S, _: (), kept: bool| {
        let (sum, wrapped) = s.plus(S::one_if(kept));
        *s = sum;
        over |= wrapped;
    };
    let many = |s: &mut S, cells: &[()], kept: Kept<'_>| {
        let n = kept.map_or(cells.len() as u32, |kept| kept.iter().map(|&kept| kept as u32).sum());
        let (sum, wrapped) = S::from_count(n).map_or((*s, true), |n| s.plus(n));
        *s = sum;
        over_many |= wrapped;
    };
    fold(slots, kept, &[(); STRIP_CELLS][..cells], state, one, many);
    !(over | over_many)
}

/// Sets the slots that any kept cell of a strip belongs to.
pub(crate) fn see(slots: Slots<'_>, kept: Kept<'_>, cells: usize, state: &mut Values<'static>) {
    let Values::Bool(state) = state else { unreachable!("what was seen is a bool") };
    let one = |s: &mut u8, _: (), kept: bool| *s |= kept as u8;
    let many = |s: &mut u8, cells: &[()], kept: Kept<'_>| {
        *s |= kept.map_or(!cells.is_empty() as u8, |kept| kept.iter().fold(0, |any, &kept| any | kept));
    };
    fold(slots, kept, &[(); STRIP_CELLS][..cells], state.to_mut(), one, many);
}

/// Adds the sums or counts of another state. False if one does not fit.
#[must_use]
pub(crate) fn add(into: &mut Values<'static>, from: &Values<'_>) -> bool {
    each_type!(into, into => {
        let into = into.to_mut();
        sum_cells(Slots::Cells(0), None, of_type(into, from), into, |v| v)
    })
}

/// The state of the largest value if `MAX`, else of the smallest, before the first cell.
pub(crate) fn no_extreme<const MAX: bool>(value_type: ValueType, slots: usize) -> Values<'static> {
    fn start<const MAX: bool, T: Total>(state: &mut [T]) {
        state.fill(if MAX { T::LOWEST } else { T::HIGHEST });
    }
    let mut state = Values::zeros(value_type, slots);
    match &mut state {
        Values::Bool(state) => state.to_mut().fill(!MAX as u8),
        other => each_type!(other, state => start::<MAX, _>(state.to_mut())),
    }
    state
}

/// Sets the slots whose count is not 0, or that were seen.
pub(crate) fn mark(state: &Values<'_>, seen: &mut [u8]) {
    fn mark<S: Total + PartialEq>(state: &[S], seen: &mut [u8]) {
        seen.iter_mut().zip(state).for_each(|(seen, n)| *seen |= (*n != S::ZERO) as u8);
    }
    each_type!(state, state => mark(state, seen));
}

/// Turns sums into means. A slot without values becomes NaN, which its mask hides.
#[allow(clippy::unnecessary_cast)]
pub(crate) fn divide(sums: &mut Values<'static>, counts: &Values<'_>) {
    let Values::Float64(sums) = sums else { unreachable!("the sum of a mean is float64") };
    let sums = sums.to_mut();
    each_type!(counts, counts => sums.iter_mut().zip(counts.iter()).for_each(|(sum, &n)| *sum /= n as f64));
}

/// The values in another type, a fraction cut off as numpy does. `None` if a valid value does not fit, NaN in an
/// integer included; a float that is only rounded fits.
#[allow(clippy::unnecessary_cast, clippy::eq_op)]
pub(crate) fn cast(values: &Values<'_>, valid: Option<&[u8]>, to: ValueType) -> Option<Values<'static>> {
    let float = matches!(to, ValueType::Float32 | ValueType::Float64);
    let mut cast = Values::zeros(to, values.len());
    let fits = each_type!(values, values => each_type!(&mut cast, cast => {
        let cast = cast.to_mut();
        cast.iter_mut().zip(values.iter()).for_each(|(new, &v)| *new = v as _);
        let same = |at: usize| (values[at] as i128 == cast[at] as i128) & (values[at] == values[at]);
        float || (0..cast.len()).all(|at| valid.is_some_and(|valid| valid[at] == 0) || same(at))
    }));
    fits.then_some(cast)
}
