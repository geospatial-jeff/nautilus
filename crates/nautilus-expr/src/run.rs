//! Runs the list of steps over the strips of a chunk.

use std::borrow::Cow;
use std::ops::Range;

use nautilus_core::{Chunk, Column, Error, Program, Result, STRIP_CELLS, Shape, Strip, ValueType, Values};

use crate::compile::{Cells, Found, Mask, Step, Steps};
use crate::kernels;

/// A compiled program with its registers, each of which has room for one strip.
pub struct Kernels {
    list: Steps,
    /// One per step. That of a constant is filled once. That of a column with one value per cell is not used.
    registers: Vec<Values<'static>>,
    /// One per mask.
    masks: Vec<Vec<u8>>,
    /// Tracks which masks have already been computed for the current strip (supports on-demand evaluation for
    /// `NullCheck` and `When` steps).
    mask_done: Vec<bool>,
    /// The cells that each filter keeps, those for which its condition is true and not missing. Not used if the
    /// condition has no mask.
    kept: Vec<Vec<u8>>,
    /// For each mask, which one holds its cells in the current chunk: itself, or that of an operand if only one has
    /// missing cells. `None` if nothing is missing.
    held: Vec<Option<usize>>,
}

/// The strip under work.
struct At<'a> {
    chunk: &'a Chunk<'a>,
    cells: Range<usize>,
}

impl Kernels {
    pub fn new(list: Steps) -> Kernels {
        let register = |(step, value_type): &(Step, ValueType)| {
            let mut register = Values::zeros(*value_type, STRIP_CELLS);
            if let Step::Constant(Cells(number)) = step {
                kernels::fill(number, &mut register);
            }
            register
        };
        let strips = |count| vec![vec![0; STRIP_CELLS]; count];
        Kernels {
            registers: list.steps.iter().map(register).collect(),
            masks: strips(list.masks.len()),
            mask_done: vec![false; list.masks.len()],
            kept: strips(list.filters.len()),
            held: vec![],
            list,
        }
    }

    /// Checks a chunk and finds out which masks it has.
    fn begin(&mut self, chunk: &Chunk<'_>) -> Result<()> {
        let types = chunk.columns.iter().map(|column| column.values.value_type());
        if !types.eq(self.list.columns.iter().copied()) {
            return Err(Error::internal("a chunk has other columns than those its expressions were compiled for"));
        }
        if chunk.selected.is_some() {
            return Err(Error::internal("a chunk was filtered before its expressions are computed"));
        }
        self.held.clear();
        for (at, mask) in self.list.masks.iter().enumerate() {
            let holder = match mask {
                Mask::Load(column) => chunk.columns[*column].valid.as_ref().map(|_| at),
                Mask::Both(a, b) => match (self.held[*a], self.held[*b]) {
                    (Some(_), Some(_)) => Some(at),
                    (a, b) => a.or(b),
                },
                Mask::Decided { left, right, .. } => {
                    let has_mask = |mask: Option<usize>| mask.is_some_and(|mask| self.held[mask].is_some());
                    (has_mask(left.1) || has_mask(right.1)).then_some(at)
                }
                Mask::When { then, otherwise, .. } => {
                    let has_mask = |mask: Option<usize>| mask.is_some_and(|mask| self.held[mask].is_some());
                    (has_mask(*then) || has_mask(*otherwise)).then_some(at)
                }
            };
            self.held.push(holder);
        }
        Ok(())
    }

    /// Evaluates mask `number` (and any masks it depends on) at most once per strip.
    fn ensure_mask(&mut self, at: &At<'_>, number: usize) {
        if self.mask_done[number] {
            return;
        }
        self.mask_done[number] = true;
        if self.held[number] != Some(number) {
            return;
        }
        let cells = at.cells.len();
        match self.list.masks[number] {
            Mask::Load(column) => {
                let Column { valid, repeat, .. } = &at.chunk.columns[column];
                if let Some(valid) = valid.as_ref().filter(|_| repeat.cells() > 1) {
                    kernels::repeat_mask(
                        valid,
                        repeat,
                        &at.chunk.shape,
                        at.cells.start,
                        &mut self.masks[number][..cells],
                    );
                }
            }
            Mask::Both(a, b) => {
                self.ensure_mask(at, a);
                self.ensure_mask(at, b);
                let (before, rest) = self.masks.split_at_mut(number);
                let out = &mut rest[0][..cells];
                let get = |m: usize| at.mask(&self.list, before, self.held[m]);
                if let (Some(a), Some(b)) = (get(a), get(b)) {
                    kernels::both(a, b, out);
                }
            }
            Mask::Decided { by, left, right } => {
                if let Some(m) = left.1 {
                    self.ensure_mask(at, m);
                }
                if let Some(m) = right.1 {
                    self.ensure_mask(at, m);
                }
                let (before, rest) = self.masks.split_at_mut(number);
                let out = &mut rest[0][..cells];
                let get = |m: usize| at.mask(&self.list, before, self.held[m]);
                let [a, b] = [left, right].map(|side| at.values(&self.list, &self.registers, side.0));
                let [a_mask, b_mask] = [left, right].map(|side| side.1.and_then(get));
                kernels::decided(by, (kernels::bytes(&a), a_mask), (kernels::bytes(&b), b_mask), out);
            }
            Mask::When { cond, then, otherwise } => {
                if let Some(m) = cond.1 {
                    self.ensure_mask(at, m);
                }
                if let Some(m) = then {
                    self.ensure_mask(at, m);
                }
                if let Some(m) = otherwise {
                    self.ensure_mask(at, m);
                }
                let (before, rest) = self.masks.split_at_mut(number);
                let out = &mut rest[0][..cells];
                let get = |m: usize| at.mask(&self.list, before, self.held[m]);
                let cond_vals = at.values(&self.list, &self.registers, cond.0);
                let cond_m = cond.1.and_then(get);
                let then_m = then.and_then(get);
                let else_m = otherwise.and_then(get);
                kernels::when_mask(kernels::bytes(&cond_vals), cond_m, then_m, else_m, out);
            }
        }
    }

    /// Fills all registers and masks for a strip.
    fn compute(&mut self, at: &At<'_>) {
        self.mask_done.fill(false);
        let cells = at.cells.len();
        for number in 0..self.list.steps.len() {
            // Evaluate any mask needed by `NullCheck` or `When` before borrowing registers mutably.
            match self.list.steps[number].0 {
                Step::NullCheck { mask: Some(m), .. } | Step::When { cond_mask: Some(m), .. } => {
                    self.ensure_mask(at, m);
                }
                _ => {}
            }
            let (before, rest) = self.registers.split_at_mut(number);
            let (out, get) = (&mut rest[0], |step| at.values(&self.list, before, step));
            match &self.list.steps[number].0 {
                Step::Constant(_) => {}
                Step::Load(column) => {
                    let column = &at.chunk.columns[*column];
                    if column.repeat.cells() > 1 {
                        kernels::repeat(column, &at.chunk.shape, at.cells.start, out, cells);
                    }
                }
                Step::Cast(value) => kernels::cast(&get(*value), out, cells),
                Step::Unary(op, value) => kernels::unary(*op, &get(*value), out, cells),
                Step::Binary(op, a, b) => kernels::binary(*op, &get(*a), &get(*b), out, cells),
                Step::NullCheck { is_null, mask } => {
                    let m = mask.and_then(|m| at.mask(&self.list, &self.masks, self.held[m]));
                    kernels::null_check(*is_null, m, out, cells);
                }
                Step::When { cond, cond_mask, then, otherwise } => {
                    let cond_vals = get(*cond);
                    let cm = cond_mask.and_then(|m| at.mask(&self.list, &self.masks, self.held[m]));
                    kernels::when_values(kernels::bytes(&cond_vals), cm, &get(*then), &get(*otherwise), out, cells);
                }
                Step::Not(value) => kernels::not(&get(*value), out, cells),
                Step::IsIn(value, Cells(list)) => kernels::is_in(&get(*value), list, out, cells),
            }
        }
        for number in 0..self.list.masks.len() {
            self.ensure_mask(at, number);
        }
        for (filter, kept) in self.list.filters.iter().zip(&mut self.kept) {
            if let Some(mask) = filter.mask.and_then(|mask| at.mask(&self.list, &self.masks, self.held[mask])) {
                let condition = at.values(&self.list, &self.registers, filter.cells);
                kernels::both(kernels::bytes(&condition), mask, &mut kept[..cells]);
            }
        }
    }

    /// The columns of an output, after [`Kernels::compute`].
    fn columns<'a>(&'a self, at: &'a At<'_>, found: &[Found]) -> Vec<Column<'a>> {
        let ones = Shape::ones(at.chunk.shape.len());
        let column = |found: &Found| {
            let mask = found.mask.and_then(|mask| at.mask(&self.list, &self.masks, self.held[mask]));
            let values = at.values(&self.list, &self.registers, found.cells);
            Column { values, valid: mask.map(Cow::Borrowed), repeat: ones }
        };
        found.iter().map(column).collect()
    }

    /// The cells that a filter keeps, after [`Kernels::compute`].
    fn kept<'a>(&'a self, at: &'a At<'_>, filter: usize) -> Cow<'a, [u8]> {
        let Found { cells, mask } = self.list.filters[filter];
        if mask.is_some_and(|mask| self.held[mask].is_some()) {
            return Cow::Borrowed(&self.kept[filter][..at.cells.len()]);
        }
        let Values::Bool(kept) = at.values(&self.list, &self.registers, cells) else {
            unreachable!("compile has checked that a filter is a bool")
        };
        kept
    }
}

impl At<'_> {
    /// The result of a step: a part of the chunk for a column with one value per cell, else its register.
    fn values<'a>(&'a self, list: &Steps, registers: &'a [Values<'static>], step: usize) -> Values<'a> {
        match list.steps[step].0 {
            Step::Load(column) if self.chunk.columns[column].repeat.cells() == 1 => {
                self.chunk.columns[column].values.slice(self.cells.clone())
            }
            _ => registers[step].slice(0..self.cells.len()),
        }
    }

    /// The mask that `held` names, likewise.
    fn mask<'a>(&'a self, list: &Steps, registers: &'a [Vec<u8>], held: Option<usize>) -> Option<&'a [u8]> {
        let mask = held?;
        match list.masks[mask] {
            Mask::Load(column) if self.chunk.columns[column].repeat.cells() == 1 => {
                self.chunk.columns[column].valid.as_ref().map(|valid| &valid[self.cells.clone()])
            }
            _ => Some(&registers[mask][..self.cells.len()]),
        }
    }
}

impl Program for Kernels {
    fn run(&mut self, chunk: &Chunk<'_>, each: &mut dyn FnMut(usize, &Strip<'_>) -> Result<()>) -> Result<()> {
        self.begin(chunk)?;
        for cells in chunk.strips() {
            let at = At { chunk, cells };
            self.compute(&at);
            for (number, output) in self.list.outputs.iter().enumerate() {
                let columns = self.columns(&at, &output.columns);
                let kept = output.filter.map(|filter| self.kept(&at, filter));
                let strip = Strip { chunk, cells: at.cells.clone(), selected: kept.as_deref(), columns: &columns };
                each(number, &strip)?;
            }
        }
        Ok(())
    }
}
