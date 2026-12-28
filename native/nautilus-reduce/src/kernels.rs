//! The loops. Each folds the cells of one strip into one part of a state.

use nautilus_core::physical::{KeyLayout, Labels};
use nautilus_core::{Error, Native, Result, Values};

/// Which slot each cell of a strip belongs to.
pub(crate) enum Slots<'a> {
    /// All cells to one.
    One(usize),
    /// Neighbouring cells to neighbouring slots, from this one on.
    Cells(usize),
    /// Stretches of cells to one slot each, by the labels of this row from this column on.
    Runs { labels: &'a Labels, row: usize, column: usize },
    /// One entry per cell, all below the number of slots.
    Index(&'a [u32]),
}

impl Slots<'_> {
    /// The runs of `cells` cells that have a slot: first cell, cell after the last, slot.
    fn runs(&self, cells: usize) -> impl Iterator<Item = (usize, usize, usize)> {
        let (labels, row, column) = match self {
            Slots::Runs { labels, row, column } => (Some(*labels), *row, *column),
            _ => (None, 0, 0),
        };
        let runs = labels.into_iter().flat_map(move |labels| labels.runs(row, column..column + cells));
        runs.filter(|run| run.2 != KeyLayout::MISSING)
            .map(move |(from, to, slot)| (from - column, to - column, slot as usize))
    }
}

/// Eight sums side by side, which the compiler turns into vector instructions; a plain sum of floats it must not.
fn sum_of<T: Native + Into<f64>>(cells: &[T], selected: Option<&[u8]>) -> f64 {
    const LANES: usize = 8;
    let mut lanes = [0f64; LANES];
    match selected {
        None => {
            for part in cells.chunks(LANES) {
                lanes.iter_mut().zip(part).for_each(|(sum, &v)| *sum += v.into());
            }
        }
        Some(selected) => {
            for (part, kept) in cells.chunks(LANES).zip(selected.chunks(LANES)) {
                // Not `v * kept`: a dropped cell may hold NaN.
                let pairs = part.iter().zip(kept);
                lanes
                    .iter_mut()
                    .zip(pairs)
                    .for_each(|(sum, (&v, &kept))| *sum += if kept != 0 { v.into() } else { 0.0 });
            }
        }
    }
    lanes.iter().sum()
}

pub(crate) fn sum(
    slots: &Slots<'_>,
    selected: Option<&[u8]>,
    values: &Values<'_>,
    state: &mut Values<'static>,
) -> Result<()> {
    match values {
        Values::Float32(cells) => sum_cells::<f32>(slots, selected, cells, f64s(state)),
        Values::Float64(cells) => sum_cells::<f64>(slots, selected, cells, f64s(state)),
        other => return Err(Error::unsupported(format!("a sum of {}", other.value_type().name()))),
    }
    Ok(())
}

fn sum_cells<T: Native + Into<f64>>(slots: &Slots<'_>, selected: Option<&[u8]>, cells: &[T], state: &mut [f64]) {
    match (slots, selected) {
        (Slots::One(slot), _) => state[*slot] += sum_of(cells, selected),
        (Slots::Runs { .. }, _) => {
            for (from, to, slot) in slots.runs(cells.len()) {
                state[slot] += sum_of(&cells[from..to], selected.map(|kept| &kept[from..to]));
            }
        }
        (Slots::Index(index), None) => {
            for (&slot, &v) in index.iter().zip(cells) {
                state[slot as usize] += v.into();
            }
        }
        (Slots::Index(index), Some(selected)) => {
            for ((&slot, &v), &kept) in index.iter().zip(cells).zip(selected) {
                state[slot as usize] += if kept != 0 { v.into() } else { 0.0 };
            }
        }
        (Slots::Cells(first), None) => {
            state[*first..].iter_mut().zip(cells).for_each(|(sum, &v)| *sum += v.into());
        }
        (Slots::Cells(first), Some(selected)) => {
            for ((sum, &v), &kept) in state[*first..].iter_mut().zip(cells).zip(selected) {
                *sum += if kept != 0 { v.into() } else { 0.0 };
            }
        }
    }
}

/// The largest value if `MAX`, else the smallest. NaN is a value and spreads.
pub(crate) fn extreme<const MAX: bool>(
    slots: &Slots<'_>,
    selected: Option<&[u8]>,
    values: &Values<'_>,
    state: &mut Values<'static>,
) -> Result<()> {
    match (values, state) {
        (Values::Float32(cells), Values::Float32(state)) => {
            let better = |v: f32, old: f32| (if MAX { v > old } else { v < old }) | v.is_nan();
            extreme_cells(slots, selected, cells, state.to_mut(), better)
        }
        (Values::Float64(cells), Values::Float64(state)) => {
            let better = |v: f64, old: f64| (if MAX { v > old } else { v < old }) | v.is_nan();
            extreme_cells(slots, selected, cells, state.to_mut(), better)
        }
        (cells, _) => return Err(Error::unsupported(format!("min and max of {}", cells.value_type().name()))),
    }
    Ok(())
}

fn extreme_cells<T: Native>(
    slots: &Slots<'_>,
    selected: Option<&[u8]>,
    cells: &[T],
    state: &mut [T],
    better: impl Fn(T, T) -> bool,
) {
    let kept = |at: usize| selected.is_none_or(|selected| selected[at] != 0);
    match (slots, selected) {
        (Slots::One(slot), _) => {
            for (at, &v) in cells.iter().enumerate() {
                state[*slot] = if kept(at) && better(v, state[*slot]) { v } else { state[*slot] };
            }
        }
        (Slots::Runs { .. }, _) => {
            for (from, to, slot) in slots.runs(cells.len()) {
                for (at, &v) in cells.iter().enumerate().take(to).skip(from) {
                    state[slot] = if kept(at) && better(v, state[slot]) { v } else { state[slot] };
                }
            }
        }
        (Slots::Index(index), _) => {
            for (at, (&slot, &v)) in index.iter().zip(cells).enumerate() {
                let old = &mut state[slot as usize];
                *old = if kept(at) && better(v, *old) { v } else { *old };
            }
        }
        (Slots::Cells(first), None) => {
            for (old, &v) in state[*first..].iter_mut().zip(cells) {
                *old = if better(v, *old) { v } else { *old };
            }
        }
        (Slots::Cells(first), Some(selected)) => {
            for ((old, &v), &kept) in state[*first..].iter_mut().zip(cells).zip(selected) {
                *old = if (kept != 0) & better(v, *old) { v } else { *old };
            }
        }
    }
}

/// An integer that counts. `add` says whether the sum still fits.
trait Counter: Native {
    fn add(&mut self, n: u64) -> bool;
    /// Adds 0 or 1 without a branch; true if it wrapped.
    fn add_one_if(&mut self, kept: u8) -> bool;
    fn is_some(self) -> bool;
    fn number(self) -> u64;
}
macro_rules! counters {
    ($($t:ty),*) => { $(impl Counter for $t {
        fn add(&mut self, n: u64) -> bool {
            let sum = <$t>::try_from(n).ok().and_then(|n| self.checked_add(n));
            *self = sum.unwrap_or(*self);
            sum.is_some()
        }
        fn add_one_if(&mut self, kept: u8) -> bool {
            *self = self.wrapping_add(kept as $t);
            (*self == <$t>::MIN) & (kept != 0)
        }
        fn is_some(self) -> bool { self != 0 }
        fn number(self) -> u64 { self as u64 }
    })* };
}
counters!(u16, i64, u64);

/// Runs `$body` with `$counts` bound to the mutable slice of a count part.
macro_rules! each_counter {
    ($state:expr, $counts:ident => $body:expr) => {
        match $state {
            Values::UInt16($counts) => $body,
            Values::Int64($counts) => $body,
            Values::UInt64($counts) => $body,
            _ => return Err(Error::internal("a count of a type that Layout::new refuses")),
        }
    };
}

pub(crate) fn count(
    slots: &Slots<'_>,
    selected: Option<&[u8]>,
    cells: usize,
    state: &mut Values<'static>,
) -> Result<()> {
    let fits = each_counter!(state, counts => count_cells(slots, selected, cells, counts.to_mut()));
    if fits { Ok(()) } else { Err(too_many(state)) }
}

fn too_many(state: &Values<'_>) -> Error {
    let name = state.value_type().name();
    Error::data(format!("a count does not fit into {name}; cast it to a wider type"))
}

fn count_cells<C: Counter>(slots: &Slots<'_>, selected: Option<&[u8]>, cells: usize, state: &mut [C]) -> bool {
    let kept = |from: usize, to: usize| match selected {
        // A strip has far fewer cells than a u32 can count.
        Some(selected) => selected[from..to].iter().map(|&kept| kept as u32).sum::<u32>() as u64,
        None => (to - from) as u64,
    };
    match slots {
        Slots::One(slot) => state[*slot].add(kept(0, cells)),
        Slots::Runs { .. } => {
            slots.runs(cells).fold(true, |fits, (from, to, slot)| fits & state[slot].add(kept(from, to)))
        }
        Slots::Index(index) => {
            let mut wrapped = false;
            match selected {
                None => index.iter().for_each(|&slot| wrapped |= state[slot as usize].add_one_if(1)),
                Some(selected) => {
                    index
                        .iter()
                        .zip(selected)
                        .for_each(|(&slot, &kept)| wrapped |= state[slot as usize].add_one_if(kept));
                }
            }
            !wrapped
        }
        Slots::Cells(first) => {
            let (counts, mut wrapped) = (&mut state[*first..*first + cells], false);
            match selected {
                None => counts.iter_mut().for_each(|n| wrapped |= n.add_one_if(1)),
                Some(selected) => counts.iter_mut().zip(selected).for_each(|(n, &kept)| wrapped |= n.add_one_if(kept)),
            }
            !wrapped
        }
    }
}

pub(crate) fn merge_counts(into: &mut Values<'static>, from: &Values<'static>) -> Result<()> {
    fn add<C: Counter>(into: &mut [C], from: &[C]) -> bool {
        into.iter_mut().zip(from).fold(true, |fits, (all, n)| fits & all.add(n.number()))
    }
    let fits = match (&mut *into, from) {
        (Values::UInt16(into), Values::UInt16(from)) => add(into.to_mut(), from),
        (Values::Int64(into), Values::Int64(from)) => add(into.to_mut(), from),
        (Values::UInt64(into), Values::UInt64(from)) => add(into.to_mut(), from),
        _ => return Err(Error::internal("counts of two types")),
    };
    if fits { Ok(()) } else { Err(too_many(into)) }
}

/// Sets the slots whose count is not 0.
pub(crate) fn mark_counted(counts: &Values<'_>, seen: &mut [u8]) {
    fn mark<C: Counter>(counts: &[C], seen: &mut [u8]) {
        seen.iter_mut().zip(counts).for_each(|(seen, n)| *seen |= n.is_some() as u8);
    }
    match counts {
        Values::UInt16(counts) => mark(counts, seen),
        Values::Int64(counts) => mark(counts, seen),
        Values::UInt64(counts) => mark(counts, seen),
        _ => unreachable!("Layout::new refuses other types"),
    }
}

/// Turns sums into means. A slot without values becomes NaN, which its mask hides.
pub(crate) fn divide(sums: &mut Values<'static>, counts: &Values<'_>) {
    fn by<C: Counter>(sums: &mut [f64], counts: &[C]) {
        sums.iter_mut().zip(counts).for_each(|(sum, n)| *sum /= n.number() as f64);
    }
    match counts {
        Values::UInt16(counts) => by(f64s(sums), counts),
        Values::Int64(counts) => by(f64s(sums), counts),
        Values::UInt64(counts) => by(f64s(sums), counts),
        _ => unreachable!("Layout::new refuses other types"),
    }
}

fn f64s<'a>(values: &'a mut Values<'static>) -> &'a mut [f64] {
    let Some(cells) = f64::slice_mut(values) else { unreachable!("sums are float64") };
    cells
}
