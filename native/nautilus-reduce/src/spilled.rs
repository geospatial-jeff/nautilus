//! A bucket whose values do not fit into the memory that was paid for it.
//!
//! When it is full, its state is written out as one object and it begins anew, so a value can be in several objects.
//! Each has its rows in the order of the same [`DIVISIONS`] of the hash. When the group closes, what the bucket still
//! holds is written too. Then the same divisions of all objects are read and merged, as many at a time as fit, and each
//! time gives one table.

use std::sync::Arc;

use bytes::Bytes;
use nautilus_core::{Error, Lease, Reduction, Result, Spill, State, Tables, Values};

use crate::table::{DIVISIONS, division};
use crate::{Fold, RecordBatch, kernels};

/// State that was written out. This stays in memory until the group is finished, about 1 KB that nobody has paid for.
pub(crate) struct Object {
    number: u64,
    /// The first row of each division, and last the number of rows.
    starts: Vec<u32>,
}

impl Object {
    fn rows(&self, division: usize) -> usize {
        (self.starts[division + 1] - self.starts[division]) as usize
    }
}

/// The memory of a column, for a store that takes it over.
struct Cells(Values<'static>);

impl AsRef<[u8]> for Cells {
    fn as_ref(&self) -> &[u8] {
        self.0.as_bytes()
    }
}

/// Writes out a state. The object has one division after the other, and each has its part of every column and last of the
/// keys.
///
/// Beside the state it needs four bytes per key and a copy of one column, which is less than the places of the table
/// took that the caller has dropped.
pub(crate) fn write(state: State, spill: &dyn Spill) -> Result<Object> {
    let Some(keys) = state.keys else { return Err(Error::internal("a state without keys")) };
    let mut starts = vec![0; DIVISIONS + 1];
    keys.iter().for_each(|&key| starts[division(key) + 1] += 1);
    (0..DIVISIONS).for_each(|at| starts[at + 1] += starts[at]);
    let (mut next, mut order) = (starts.clone(), vec![0; keys.len()]);
    for (slot, &key) in (0..).zip(&keys[..]) {
        let place = &mut next[division(key)];
        order[*place as usize] = slot;
        *place += 1;
    }
    let in_order = state
        .columns
        .into_iter()
        .chain([Values::UInt64(keys.into())])
        .map(|column| (column.value_type().size(), Bytes::from_owner(Cells(kernels::gather(&column, &order)))));
    let in_order: Vec<_> = in_order.collect();
    let of = |at: usize| {
        let rows = starts[at] as usize..starts[at + 1] as usize;
        in_order.iter().map(move |(size, column)| column.slice(rows.start * size..rows.end * size))
    };
    let number = spill.write((0..DIVISIONS).flat_map(of).collect())?;
    Ok(Object { number, starts })
}

/// Merges what was written of one group.
pub(crate) struct Merging {
    /// Holds the divisions in work.
    fold: Fold,
    group: u32,
    objects: Vec<Object>,
    spill: Arc<dyn Spill>,
    /// The first division that is not merged.
    next: usize,
}

impl std::fmt::Debug for Merging {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Merging({} objects of group {})", self.objects.len(), self.group)
    }
}

impl Merging {
    /// `fold` has nothing yet, and nowhere to write to. Its room is how much is merged at a time.
    pub(crate) fn new(fold: Fold, group: u32, objects: Vec<Object>, spill: Arc<dyn Spill>) -> Merging {
        Merging { fold, group, objects, spill, next: 0 }
    }

    /// Reads these divisions of some objects and merges them.
    fn merge(&mut self, objects: &[Object], divisions: std::ops::Range<usize>) -> Result<()> {
        let types: Vec<_> = self.fold.layout.parts.iter().map(|part| part.value_type).collect();
        let row = self.fold.layout.bytes_per_slot();
        let bytes = |row_number: u32| row_number as u64 * row as u64;
        let range = |of: &Object| (of.number, bytes(of.starts[divisions.start])..bytes(of.starts[divisions.end]));
        let read = self.spill.read(&objects.iter().map(range).collect::<Vec<_>>())?;
        for (object, bytes) in objects.iter().zip(read) {
            let mut left = &bytes[..];
            for division in divisions.clone() {
                let mut next = |bytes: usize| {
                    let (own, others) = left.split_at(bytes);
                    left = others;
                    own
                };
                let column = |value_type: &nautilus_core::ValueType| {
                    let mut cells = Values::zeros(*value_type, object.rows(division));
                    let own = next(cells.bytes() as usize);
                    cells.as_bytes_mut().copy_from_slice(own);
                    cells
                };
                let columns = types.iter().map(column).collect();
                let (keys, _) = next(object.rows(division) * size_of::<u64>()).as_chunks();
                let keys = Some(keys.iter().map(|&key| u64::from_ne_bytes(key)).collect());
                let (group, place, lease) = (self.group, self.fold.place, Lease::none());
                self.fold.merge(State { group, place, columns, keys, lease })?;
            }
        }
        Ok(())
    }
}

impl Tables for Merging {
    fn next(&mut self) -> Result<Option<RecordBatch>> {
        let room = self.fold.layout.slots;
        let objects = std::mem::take(&mut self.objects);
        let rows = |at: usize| objects.iter().map(|object| object.rows(at)).sum::<usize>();
        let from = self.next;
        if from == DIVISIONS {
            return Ok(None);
        }
        let mut found = rows(from);
        self.next += 1;
        while self.next < DIVISIONS && found + rows(self.next) <= room {
            found += rows(self.next);
            self.next += 1;
        }
        // A division with more rows than there is room for is merged a few objects at a time. It may still have few
        // different values.
        let mut left = &objects[..];
        while !left.is_empty() {
            let mut found = 0;
            let fits = |object: &&Object| {
                found += (from..self.next).map(|at| object.rows(at)).sum::<usize>();
                found <= room
            };
            let (now, later) = left.split_at(left.iter().take_while(fits).count().max(1));
            self.merge(now, from..self.next)?;
            left = later;
        }
        self.objects = objects;
        match self.fold.take(self.group) {
            Some(state) => self.fold.table(state).map(Some),
            None => self.next(),
        }
    }
}
