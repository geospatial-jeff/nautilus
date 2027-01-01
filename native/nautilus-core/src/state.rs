//! What leaves the scan and the owners: folded state, finished results, and the bytes that were paid for them.

use std::fmt::Debug;
use std::sync::Arc;

use arrow::array::RecordBatch;
use bytes::Bytes;

use crate::physical::Place;
use crate::{BlockId, Column, Result, Shape, Values};

/// Whoever counts the bytes of a run. The runtime implements it.
pub trait Account: Send + Sync {
    /// `bytes` that the reader paid are free again.
    fn give_back(&self, bytes: u64);
}

/// Bytes that the reader paid for state, given back when this is dropped.
///
/// It travels with the state, because the memory is free only when the last stage that holds the cells has let them
/// go. So an implementer that takes a part apart keeps the lease until it is done with the cells, and drops it then.
#[must_use]
pub struct Lease {
    bytes: u64,
    account: Option<Arc<dyn Account>>,
}

impl Lease {
    /// Called by the runtime, for an operator that asks [`Out::lease`](crate::Out::lease).
    pub fn new(bytes: u64, account: Arc<dyn Account>) -> Self {
        Lease { bytes, account: Some(account) }
    }
    /// A lease of nothing, for tests and for what was never paid for.
    pub fn none() -> Self {
        Lease { bytes: 0, account: None }
    }
    /// The bytes it stands for.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        if let Some(account) = self.account.take()
            && self.bytes > 0
        {
            account.give_back(self.bytes);
        }
    }
}
impl std::fmt::Debug for Lease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Lease({} bytes)", self.bytes)
    }
}

/// What has been folded of one group, not finished: a mean is still a sum and a count, so that parts can be merged.
#[derive(Debug)]
pub struct State {
    /// The number of the group, from [`ReductionSpec::group_of_item`](crate::physical::ReductionSpec).
    pub group: u32,
    /// The block or the bucket that it is of. [`Place::Whole`] if it is of all of them.
    pub place: Place,
    /// Private to the reduction: only one built from the same
    /// [`ReductionSpec`](crate::physical::ReductionSpec) and place may read them.
    pub columns: Vec<Values<'static>>,
    /// The key of every row of the columns, if the reduction groups by a hashed key.
    pub keys: Option<Vec<u64>>,
    /// What was paid for it.
    pub lease: Lease,
}

impl State {
    /// The bytes that its columns and keys take.
    pub fn bytes(&self) -> u64 {
        let keys = self.keys.as_ref().map_or(0, |keys| size_of_val(&keys[..]) as u64);
        keys + self.columns.iter().map(|column| column.bytes()).sum::<u64>()
    }
}

/// What a reduction makes of a state.
#[derive(Debug)]
pub enum Finished {
    /// The result of the group.
    Part(ResultPart),
    /// A table that is made a part at a time, because its state does not fit into memory.
    Tables {
        /// Makes the parts.
        tables: Box<dyn Tables>,
        /// What was paid for each of them in turn.
        lease: Lease,
    },
}

impl Finished {
    /// Its rows, or its cells if it is an array. `None` if they are not made yet.
    pub fn rows(&self) -> Option<u64> {
        match self {
            Finished::Part(part) => Some(part.rows()),
            Finished::Tables { .. } => None,
        }
    }
}

/// A finished part of a result: a mean is a mean.
#[derive(Debug)]
pub struct ResultPart {
    /// The values.
    pub data: ResultData,
    /// What was paid for the state they came from.
    pub lease: Lease,
}

impl ResultPart {
    /// Its rows, or its cells if it is an array.
    pub fn rows(&self) -> u64 {
        match &self.data {
            ResultData::Table(table) => table.num_rows() as u64,
            ResultData::Block { shape, .. } => shape.cells() as u64,
        }
    }
}

/// Makes the parts of a table, in [`Finished::Tables`].
pub trait Tables: Debug + Send {
    /// The next part, of the form of [`ResultData::Table`], and `None` after the last. It reads from a
    /// [`Spill`](crate::Spill) and merges, so it takes as long as a split.
    fn next(&mut self) -> Result<Option<RecordBatch>>;
}

/// The forms a result has, which follow from the keys that vary within a split.
#[derive(Debug)]
pub enum ResultData {
    /// Keys as columns, those of the group first, then one column per aggregate. Groups without rows are absent.
    Table(RecordBatch),
    /// One value per cell of a block and per aggregate. A cell without rows is missing, and its count is 0.
    Block {
        /// The number of the group.
        group: u32,
        /// Where the cells lie.
        block: BlockId,
        /// Cells along each dimension, clipped as the grid clips the block, and 1 along the items' own.
        shape: Shape,
        /// One per aggregate, in the order of the reduction.
        columns: Vec<Column<'static>>,
    },
}

/// What an encoder tells the sink.
#[derive(Debug)]
pub enum Encoded {
    /// The part is already written, into an object that no reader finds before the sink commits.
    Written {
        /// The object, for messages.
        name: String,
        /// What was written for it.
        bytes: u64,
        /// The cells of the result that are in it.
        cells: u64,
    },
    /// Rows for the sink to return, or too few for an encoder to compress.
    Table(RecordBatch),
    /// Rows that are compressed and not written, because their sink is in another process. They become a part of its one
    /// object. An encoder there writes them.
    Rows {
        /// How many there are.
        rows: u64,
        /// In a form that the encoders agree on.
        bytes: Bytes,
    },
    /// The part is compressed and not written, because its sink is in another process, to which it is sent. An
    /// encoder there writes it ([`Encoder::store`](crate::Encoder::store)) and reports [`Encoded::Written`].
    Files {
        /// As in [`Encoded::Written`].
        name: String,
        /// Each object of the part: its path below the place where the sink stages the output, and its bytes.
        files: Vec<(String, Bytes)>,
        /// As in [`Encoded::Written`].
        cells: u64,
    },
}
