//! The loops. Each folds the cells of one strip into one part of a state; only [`sum_and_count`] fills two at once.
//!
//! [`fold`] has the loops over the kinds of slots, once for all; what is computed comes in as two closures. The types
//! of cells and states have been compared before a kernel is called, so a pair that does not fit is a panic.

use nautilus_core::{Native, STRIP_CELLS, ValueType, Values, each_type};

/// Writes into `out` how far each key is above `low`, and says whether all of them are below `len`. The entry of a key
/// that is not is not below `len` either.
#[allow(clippy::unnecessary_cast)]
pub(crate) fn above(keys: &Values<'_>, low: i64, len: u32, out: &mut Vec<u32>) -> bool {
    // As an unsigned number, what lies below is far above.
    let above = |key: i64| key.wrapping_sub(low) as u64;
    out.resize(keys.len(), 0);
    each_type!(keys, keys => {
        // The upper halves are only looked at all together, which is what makes this fast.
        let mut all = 0;
        for (out, &key) in out.iter_mut().zip(keys.iter()) {
            let above = above(key as i64);
            *out = above as u32;
            all |= above;
        }
        let upper = all >> 32;
        if upper != 0 {
            let whole = |key: i64| above(key).min(u32::MAX as u64) as u32;
            out.iter_mut().zip(keys.iter()).for_each(|(out, &key)| *out = whole(key as i64));
        }
        upper == 0 && (all < len as u64 || out.iter().fold(0, |most, &slot| most.max(slot)) < len)
    })
}

/// Neighbouring cells of a strip with one slot: the first, the one after the last, the slot.
pub(crate) type Run = (u32, u32, u32);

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
pub(crate) type Kept<'a> = Option<&'a [u8]>;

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
            for (from, to, slot) in runs.iter().map(|run| (run.0 as usize, run.1 as usize, run.2 as usize)) {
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

/// Calls `one` for every cell with the number of its lane.
fn in_lanes<T: Copy>(cells: &[T], kept: Kept<'_>, mut one: impl FnMut(usize, T, bool)) {
    // The parts have a size that the compiler knows. With `chunks` it makes no vector instructions.
    let (parts, rest) = cells.as_chunks::<LANES>();
    match kept {
        None => {
            for part in parts {
                (0..LANES).for_each(|lane| one(lane, part[lane], true));
            }
            rest.iter().enumerate().for_each(|(lane, &v)| one(lane, v, true));
        }
        Some(kept) => {
            let (kept_parts, kept_rest) = kept.as_chunks::<LANES>();
            for (part, kept) in parts.iter().zip(kept_parts) {
                (0..LANES).for_each(|lane| one(lane, part[lane], kept[lane] != 0));
            }
            rest.iter().zip(kept_rest).enumerate().for_each(|(lane, (&v, &kept))| one(lane, v, kept != 0));
        }
    }
}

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
        in_lanes(cells, kept, |lane, v, kept| add(&mut lanes[lane], v, kept, &mut over));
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
fn better<const MAX: bool, T: Native + PartialOrd>(new: T, old: T) -> bool {
    (if MAX { new > old } else { new < old }) | new.is_nan()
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

fn extreme_cells<const MAX: bool, T: Native + PartialOrd>(
    slots: Slots<'_>,
    kept: Kept<'_>,
    cells: &[T],
    state: &mut [T],
) {
    let one = |s: &mut T, v: T, kept: bool| *s = if kept & better::<MAX, _>(v, *s) { v } else { *s };
    let many = |s: &mut T, cells: &[T], kept: Kept<'_>| {
        let mut lanes = [*s; LANES];
        in_lanes(cells, kept, |lane, v, kept| one(&mut lanes[lane], v, kept));
        lanes.into_iter().for_each(|lane| one(s, lane, true));
    };
    fold(slots, kept, cells, state, one, many);
}

/// `values` as cells of the type of `like`.
fn of_type<'a, T: Native>(_like: &[T], values: &'a Values<'_>) -> &'a [T] {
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
        // Nobody counts 2^63 cells one by one, so a count of 64 bits is spared the check.
        over |= wrapped & (size_of::<S>() < 8);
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

/// [`sum`] in float64 and [`count`] in int64 of the same cells, which is what a mean is made of. Always fits. Where
/// cells share slots this is one loop, so that a slot is looked up once. Where each cell has its own there is nothing
/// to look up, and it is the two loops.
#[allow(clippy::unnecessary_cast)]
pub(crate) fn sum_and_count(
    slots: Slots<'_>,
    kept: Kept<'_>,
    values: &Values<'_>,
    sums: &mut Values<'static>,
    counts: &mut Values<'static>,
) {
    if let Slots::Cells(_) = slots {
        let _ = (sum(slots, kept, values, sums), count(slots, kept, values.len(), counts));
        return;
    }
    let (Values::Float64(sums), Values::Int64(counts)) = (sums, counts) else { unreachable!("float64 and int64") };
    let (sums, counts) = (sums.to_mut(), counts.to_mut());
    each_type!(values, cells => sum_and_count_cells(slots, kept, cells, sums, counts, |v| v as f64));
}

fn sum_and_count_cells<T: Copy>(
    slots: Slots<'_>,
    kept: Kept<'_>,
    cells: &[T],
    sums: &mut [f64],
    counts: &mut [i64],
    to: impl Fn(T) -> f64 + Copy,
) {
    // One length for both, so that a slot is checked once.
    let counts = &mut counts[..sums.len()];
    let mut many = |slot: usize, cells: &[T], kept: Kept<'_>| {
        let (mut sum, mut n) = ([0.0; LANES], [0u32; LANES]);
        in_lanes(cells, kept, |lane, v, kept| {
            sum[lane] += if kept { to(v) } else { 0.0 };
            n[lane] += kept as u32;
        });
        sums[slot] += sum.iter().sum::<f64>();
        counts[slot] += n.iter().sum::<u32>() as i64;
    };
    match (slots, kept) {
        (Slots::One(slot), _) => many(slot, cells, kept),
        (Slots::Runs(runs), _) => {
            for (from, to, slot) in runs.iter().map(|run| (run.0 as usize, run.1 as usize, run.2 as usize)) {
                many(slot, &cells[from..to], kept.map(|kept| &kept[from..to]));
            }
        }
        (Slots::Index(index), None) => {
            for (&slot, &v) in index.iter().zip(cells) {
                sums[slot as usize] += to(v);
                counts[slot as usize] += 1;
            }
        }
        (Slots::Index(index), Some(kept)) => {
            for ((&slot, &v), &kept) in index.iter().zip(cells).zip(kept) {
                sums[slot as usize] += if kept != 0 { to(v) } else { 0.0 };
                counts[slot as usize] += kept as i64;
            }
        }
        (Slots::Cells(_), _) => unreachable!("sum_and_count has two loops for it"),
    }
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

/// Scatter-adds sparse sums or counts at `slots` into `into`. False if one does not fit.
#[must_use]
pub(crate) fn add_indexed(into: &mut Values<'static>, from: &Values<'_>, slots: &[u32]) -> bool {
    each_type!(into, into => {
        let into = into.to_mut();
        sum_cells(Slots::Index(slots), None, of_type(into, from), into, |v| v)
    })
}

/// Gathers entries at `slots` into a compact `Values` buffer of length `slots.len()`.
pub(crate) fn gather(values: &Values<'_>, slots: &[u32]) -> Values<'static> {
    if let Values::Bool(src) = values {
        let out: Vec<u8> = slots.iter().map(|&s| src[s as usize]).collect();
        return Values::Bool(out.into());
    }
    each_type!(values, src => {
        let out: Vec<_> = slots.iter().map(|&s| src[s as usize]).collect();
        Native::values(out)
    })
}

/// Appends indices of all non-zero entries in `state` to `out`.
pub(crate) fn collect_nonzero(state: &Values<'_>, out: &mut Vec<u32>) {
    fn collect<S: Total + PartialEq>(state: &[S], out: &mut Vec<u32>) {
        for (idx, &v) in state.iter().enumerate() {
            if v != S::ZERO {
                out.push(idx as u32);
            }
        }
    }
    each_type!(state, state => collect(state, out));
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

/// Sets the slots whose count is at least `min_count`.
pub(crate) fn mark_at_least(counts: &Values<'_>, min_count: i64, seen: &mut [u8]) {
    let Values::Int64(counts) = counts else { unreachable!("welford count is int64") };
    seen.iter_mut().zip(counts.iter()).for_each(|(s, &n)| *s |= u8::from(n >= min_count));
}

/// Online Welford update for `(count, mean, m2)` across a strip.
#[allow(clippy::unnecessary_cast)]
pub(crate) fn welford_update(
    slots: Slots<'_>,
    kept: Kept<'_>,
    values: &Values<'_>,
    counts: &mut Values<'static>,
    means: &mut Values<'static>,
    m2s: &mut Values<'static>,
) {
    let (Values::Int64(counts), Values::Float64(means), Values::Float64(m2s)) = (counts, means, m2s) else {
        unreachable!("welford state must be (int64, float64, float64)")
    };
    let (counts, means, m2s) = (counts.to_mut(), means.to_mut(), m2s.to_mut());
    each_type!(values, cells => {
        welford_cells(slots, kept, cells, counts, means, m2s, |v| v as f64)
    });
}

fn welford_cells<T: Copy>(
    slots: Slots<'_>,
    kept: Kept<'_>,
    cells: &[T],
    counts: &mut [i64],
    means: &mut [f64],
    m2s: &mut [f64],
    to: impl Fn(T) -> f64 + Copy,
) {
    let mut step = |slot: usize, v: T| {
        let x = to(v);
        let n = counts[slot] + 1;
        counts[slot] = n;
        let delta = x - means[slot];
        means[slot] += delta / (n as f64);
        let delta2 = x - means[slot];
        m2s[slot] += delta * delta2;
    };
    match (slots, kept) {
        (Slots::One(slot), None) => {
            for &v in cells {
                step(slot, v);
            }
        }
        (Slots::One(slot), Some(kept)) => {
            for (&v, &k) in cells.iter().zip(kept) {
                if k != 0 {
                    step(slot, v);
                }
            }
        }
        (Slots::Cells(first), None) => {
            for (i, &v) in cells.iter().enumerate() {
                step(first + i, v);
            }
        }
        (Slots::Cells(first), Some(kept)) => {
            for (i, (&v, &k)) in cells.iter().zip(kept).enumerate() {
                if k != 0 {
                    step(first + i, v);
                }
            }
        }
        (Slots::Runs(runs), None) => {
            for &(from, to_idx, slot) in runs {
                for &v in &cells[from as usize..to_idx as usize] {
                    step(slot as usize, v);
                }
            }
        }
        (Slots::Runs(runs), Some(kept)) => {
            for &(from, to_idx, slot) in runs {
                for (&v, &k) in cells[from as usize..to_idx as usize].iter().zip(&kept[from as usize..to_idx as usize])
                {
                    if k != 0 {
                        step(slot as usize, v);
                    }
                }
            }
        }
        (Slots::Index(index), None) => {
            for (&slot, &v) in index.iter().zip(cells) {
                step(slot as usize, v);
            }
        }
        (Slots::Index(index), Some(kept)) => {
            for ((&slot, &v), &k) in index.iter().zip(cells).zip(kept) {
                if k != 0 {
                    step(slot as usize, v);
                }
            }
        }
    }
}

/// Chan's parallel merge for two Welford `(count, mean, m2)` states.
pub(crate) fn welford_merge(
    n_a: &mut Values<'static>,
    mean_a: &mut Values<'static>,
    m2_a: &mut Values<'static>,
    n_b: &Values<'_>,
    mean_b: &Values<'_>,
    m2_b: &Values<'_>,
) {
    let (
        Values::Int64(n_a),
        Values::Float64(mean_a),
        Values::Float64(m2_a),
        Values::Int64(n_b),
        Values::Float64(mean_b),
        Values::Float64(m2_b),
    ) = (n_a, mean_a, m2_a, n_b, mean_b, m2_b)
    else {
        unreachable!("welford merge requires (int64, float64, float64)")
    };
    let (n_a, mean_a, m2_a) = (n_a.to_mut(), mean_a.to_mut(), m2_a.to_mut());
    for i in 0..n_a.len() {
        let nb = n_b[i];
        if nb == 0 {
            continue;
        }
        let na = n_a[i];
        if na == 0 {
            n_a[i] = nb;
            mean_a[i] = mean_b[i];
            m2_a[i] = m2_b[i];
            continue;
        }
        let total = na + nb;
        let delta = mean_b[i] - mean_a[i];
        let (naf, nbf, totf) = (na as f64, nb as f64, total as f64);
        mean_a[i] += delta * (nbf / totf);
        m2_a[i] += m2_b[i] + delta * delta * (naf * nbf / totf);
        n_a[i] = total;
    }
}

/// Indexed Chan's parallel merge for a sparse incoming Welford `(count, mean, m2)` state at `slots`.
pub(crate) fn welford_merge_indexed(
    n_a: &mut Values<'static>,
    mean_a: &mut Values<'static>,
    m2_a: &mut Values<'static>,
    n_b: &Values<'_>,
    mean_b: &Values<'_>,
    m2_b: &Values<'_>,
    slots: &[u32],
) {
    let (
        Values::Int64(n_a),
        Values::Float64(mean_a),
        Values::Float64(m2_a),
        Values::Int64(n_b),
        Values::Float64(mean_b),
        Values::Float64(m2_b),
    ) = (n_a, mean_a, m2_a, n_b, mean_b, m2_b)
    else {
        unreachable!("welford merge requires (int64, float64, float64)")
    };
    let (n_a, mean_a, m2_a) = (n_a.to_mut(), mean_a.to_mut(), m2_a.to_mut());
    for (src, &slot) in slots.iter().enumerate() {
        let nb = n_b[src];
        if nb == 0 {
            continue;
        }
        let dst = slot as usize;
        let na = n_a[dst];
        if na == 0 {
            n_a[dst] = nb;
            mean_a[dst] = mean_b[src];
            m2_a[dst] = m2_b[src];
            continue;
        }
        let total = na + nb;
        let delta = mean_b[src] - mean_a[dst];
        let (naf, nbf, totf) = (na as f64, nb as f64, total as f64);
        mean_a[dst] += delta * (nbf / totf);
        m2_a[dst] += m2_b[src] + delta * delta * (naf * nbf / totf);
        n_a[dst] = total;
    }
}

/// Converts Welford `m2` + `counts` into variance or standard deviation with `ddof` (`0` or `1`).
pub(crate) fn welford_finish(m2s: &mut Values<'static>, counts: &Values<'_>, ddof: i64, take_sqrt: bool) {
    let (Values::Float64(m2s), Values::Int64(counts)) = (m2s, counts) else {
        unreachable!("welford finish requires (float64, int64)")
    };
    for (m2, &n) in m2s.to_mut().iter_mut().zip(counts.iter()) {
        if n <= ddof {
            *m2 = f64::NAN;
        } else {
            let var = (*m2 / ((n - ddof) as f64)).max(0.0);
            *m2 = if take_sqrt { var.sqrt() } else { var };
        }
    }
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
