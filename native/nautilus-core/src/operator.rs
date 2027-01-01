//! Computing: the traits that expressions, reductions and sinks implement, and the operator that the runtime runs.
//!
//! # The stages
//!
//! The runtime knows only a list of [`Stage`]s and passes payloads between them. `nautilus-operators` builds four:
//!
//! | Stage | Instances | Receives | Sends on |
//! |---|---|---|---|
//! | scan | one per thread, no key | [`Payload::Block`] | [`Payload::Chunk`] to the owner of the block, or [`Payload::State`] on an advance and when [`Reduction::overflow`] has some |
//! | state | an owner per block, or a keeper, or one per bucket | `Chunk` or `State` | [`Payload::Result`] on an advance |
//! | encode | one per thread, no key | `Result` | [`Payload::Encoded`], one or, for [`ResultData::Tables`], several |
//! | sink | one per output | `Encoded` | nothing; publishes on the last advance |
//!
//! A run on several processes has a fifth, between state and encode, and only the process that called the run has the
//! sinks:
//!
//! | Stage | Instances | Receives | Sends on |
//! |---|---|---|---|
//! | merge | one per output and place with a group that is merged in this process | from each process that has splits of the group its part: a `State` or [`Payload::EndOfPart`], or for a bucket any number of `State` and then an `EndOfPart` | `Result`, when the last part is complete |
//!
//! There the state stage sends the closed state of such a group to its merger, and that of a bucket as it comes from the
//! scan, which may be in another process
//! ([`Out::send_away`]), and the encode stage of a process without sinks sends what it has compressed to the process
//! that has them.
//!
//! # Three rules
//!
//! Every payload carries a ticket of the split or the advance that caused it, and the run knows that a split is
//! finished when its last ticket is gone. Breaking one of these loses data without an error:
//!
//! 1. What an operator keeps after `on_data` has returned **is state**: [`Operator::save`] must write it, and an
//!    advance must send it on. A merger is the exception: it keeps a group until the last part has arrived, and the
//!    runtime tells it the last mark only when every process has sent its parts.
//! 2. An operator that fails returns the error, or panics. It must not send what it knows to be incomplete: the
//!    runtime marks the run as failed before the ticket is dropped, and then no group closes and no sink commits.
//! 3. An operator sends only through the [`Out`] of the call it is in. That passes the ticket on. Keeping a payload
//!    to send it later from another call is state, see rule 1.

use std::fmt::Debug;
use std::io::{Read, Write};
use std::sync::Arc;

use arrow::array::RecordBatch;
use bytes::Bytes;

use crate::telemetry::InstanceRecorder;
use crate::{Chunk, Column, Encoded, Error, Lease, Rank, Result, ResultData, ResultPart, Split, State, Strip};

/// The compiled expressions of all outputs of a plan. One per instance of the scan, so it may keep its temporaries.
/// `nautilus-expr` implements it.
pub trait Program: Send {
    /// Works through all cells of `chunk` and calls `each` with the number of an output and a strip of its columns.
    ///
    /// - Every output gets every cell once, in the order of [`Chunk::strips`], also those that its filter drops:
    ///   the scan puts strips together again and tells from the last cell that a part is complete.
    /// - The columns of a strip are those that the plan lists for the output, one value per cell.
    /// - `Strip::selected` is the output's filter. Where it is 0 the values are not defined.
    /// - A column has a mask ([`Column::valid`](crate::Column::valid)) in all strips of a chunk or in none of them, and
    ///   so has the filter.
    /// - An expression that several outputs use is computed once.
    fn run(&mut self, chunk: &Chunk<'_>, each: &mut dyn FnMut(usize, &Strip<'_>) -> Result<()>) -> Result<()>;
}

/// The state of one `group_by` in one place: an instance of the scan, the keeper, the owner of a block, or a merger
/// of several processes. `nautilus-reduce` builds it from a [`ReductionSpec`](crate::physical::ReductionSpec).
///
/// The same input must give the same result however it was divided: folded whole, or in parts that are merged, in any
/// order. Sums of floats may differ in the last digits.
pub trait Reduction: Send {
    /// Folds a strip. A cell counts if `selected` keeps it and its key is not missing; an aggregate of a column then
    /// skips it if its value is missing.
    fn update(&mut self, strip: &Strip<'_>) -> Result<()>;
    /// Takes out what it holds, divided by bucket, if that is as much as an instance of the scan may hold. Asked for
    /// after every [`Reduction::update`]. The keepers get it, and the instance goes on with nothing, so its state has a
    /// size that is known however many values a key has. The states are as those of [`Reduction::close`].
    fn overflow(&mut self) -> Vec<State> {
        vec![]
    }
    /// Adds what another instance of the same spec has folded, in the same place or, for a bucket, in the scan. The lease
    /// of `state` is dropped. What a bucket has no room for is written out ([`Spill`](crate::Spill)).
    fn merge(&mut self, state: State) -> Result<()>;
    /// Takes out what it holds of the groups that close at or before `mark`, and that it has not taken out before. An
    /// instance of the scan has a state per bucket that it has seen a key of.
    /// Groups of which it has seen nothing are left out, but see [`Reduction::finish`] for blocks. The states have
    /// [`Lease::none`]; the operator puts in the lease.
    fn close(&mut self, mark: Rank) -> Result<Vec<State>>;
    /// Takes out what it holds of one group, whatever its closing rank; `None` if it has seen nothing of it. For a
    /// merger of several processes, which closes a group when the last part has arrived and not at a mark. The state
    /// has [`Lease::none`].
    fn take(&mut self, group: u32) -> Option<State>;
    /// Turns a state that it has closed or taken out into a result, together with what it has written out of the same
    /// group. Only owners, the keeper and mergers call this, after everything has been merged.
    fn finish(&mut self, state: State) -> Result<ResultPart>;
    /// Bytes held now, for telemetry. Asked for after every payload, so it must not look at every group.
    fn state_bytes(&self) -> u64;
    /// See [`Operator::save`].
    fn save(&self, _out: &mut dyn Write) -> Result<()> {
        Err(Error::cannot_save())
    }
    /// See [`Operator::load`].
    fn load(&mut self, _saved: &mut dyn Read) -> Result<()> {
        Err(Error::cannot_save())
    }
}

/// Where an output goes. One instance per output, because one place must make it visible.
///
/// A reader finds the complete output after [`Sink::commit`], and before it nothing: write under another name or leave
/// out the metadata. Dropping a sink that has not committed must leave nothing that a reader takes for the output, and
/// a later run must be able to write over what a killed one left.
///
/// `Debug` prints what `explain` shows, as for [`Source`](crate::Source).
pub trait Sink: Debug + Send {
    /// Prepares the place of the output, before the first split is read. Refuses to replace an existing output.
    fn open(&mut self) -> Result<()>;
    /// An encoder for one instance of the encode stage. Called after [`Sink::open`].
    fn encoder(&self) -> Result<Box<dyn Encoder>>;
    /// An encoder for a process that does not have this sink, in a run on several processes. It compresses and writes
    /// nothing: what [`Sink::encoder`] would write comes back as [`Encoded::Files`], [`Encoded::Rows`] or
    /// [`Encoded::Table`], and [`Encoder::store`] writes it in the process of the sink. The sink need not be open, and
    /// nothing of its place is touched.
    fn encoder_elsewhere(&self) -> Result<Box<dyn Encoder>>;
    /// The most bytes that such an encoder keeps from one part to the next. No object of an [`Encoded::Files`] is
    /// larger, because the planner sizes with it the room that the sink's process keeps for parts of the others.
    fn encoder_bytes(&self) -> u64;
    /// Takes in a part. Must be quick, as this instance is alone: compressing is the encoder's work.
    fn add(&mut self, part: Encoded) -> Result<()>;
    /// Makes the output visible, in one step. Returns the table if the output is one that `collect` returns.
    ///
    /// What has no rows may never have arrived. A table of which nothing did has its columns and no rows, so the sink must
    /// know them from the start. If the result is one value per cell, a reader must find the cells of a group and a block
    /// without a split missing.
    fn commit(&mut self) -> Result<Option<RecordBatch>>;
    /// Bytes that this sink itself has written to files so far, for telemetry. What an encoder has written, it says in
    /// [`Encoded::Written`].
    fn bytes_written(&self) -> u64 {
        0
    }
    /// See [`Operator::save`].
    fn save(&self, _out: &mut dyn Write) -> Result<()> {
        Err(Error::cannot_save())
    }
    /// See [`Operator::load`].
    fn load(&mut self, _saved: &mut dyn Read) -> Result<()> {
        Err(Error::cannot_save())
    }
}

/// Compresses finished parts on any thread. One per instance of the encode stage, so it may reuse its buffer.
pub trait Encoder: Send {
    /// Compresses a part and writes it. Drops the lease of the part as soon as its cells are no longer needed. It never
    /// gets [`ResultData::Tables`], of which the encode stage gives it one table after the other.
    fn encode(&mut self, part: ResultPart) -> Result<Encoded>;
    /// Takes in a part that an encoder of another process has made ([`Sink::encoder_elsewhere`]), and returns what
    /// [`Encoder::encode`] would have returned here: it writes the part and returns [`Encoded::Written`]. The default
    /// returns it as it is, for a sink that returns its rows.
    fn store(&mut self, part: Encoded) -> Result<Encoded> {
        Ok(part)
    }
}

/// A block whose bytes have arrived. The others of its split may still be on their way.
#[derive(Debug)]
pub struct FetchedBlock {
    /// The split that it is a part of.
    pub split: Arc<Split>,
    /// Its place in [`Split::blocks`].
    pub index: usize,
    /// One entry per entry of [`Split::reads_of`] this block.
    pub bytes: Vec<Bytes>,
}

/// What moves between stages.
#[derive(Debug)]
#[allow(missing_docs)]
pub enum Payload {
    Block(FetchedBlock),
    Chunk {
        chunk: Chunk<'static>,
        /// Cells that the filter keeps, which the scan has counted; 0 if the run records nothing.
        rows: u64,
    },
    State(State),
    /// For a merger of several processes: the part that the sender has of the group is complete. It had seen no cell, or
    /// it has sent this many states of a bucket before, which may arrive later than this.
    EndOfPart {
        group: u32,
        pieces: u32,
    },
    Result(ResultPart),
    Encoded(Encoded),
}

impl Payload {
    /// The rows that telemetry counts, without a look at the cells. What a row is changes on the way: a cell that the
    /// filter keeps, then an entry of the array of partial results, whether it holds anything or not, and last a row
    /// of the result, or a cell if the result is an array. Those of a fetched block are 0, because nobody knows them before it
    /// is decoded, and those of [`ResultData::Tables`], because they are not made yet.
    pub fn rows(&self) -> u64 {
        match self {
            Payload::Block(_) | Payload::EndOfPart { .. } => 0,
            Payload::Chunk { rows, .. } => *rows,
            Payload::State(state) => state.columns.first().map_or(0, |part| part.len() as u64),
            Payload::Result(part) => part.rows().unwrap_or(0),
            Payload::Encoded(Encoded::Written { cells, .. } | Encoded::Files { cells, .. }) => *cells,
            Payload::Encoded(Encoded::Rows { rows, .. }) => *rows,
            Payload::Encoded(Encoded::Table(table)) => table.num_rows() as u64,
        }
    }

    /// The bytes that its cells take, compressed for a fetched block and for a part that is written.
    pub fn bytes(&self) -> u64 {
        let of_column =
            |column: &Column<'_>| column.values.bytes() + column.valid.as_ref().map_or(0, |valid| valid.len() as u64);
        match self {
            Payload::Block(fetched) => fetched.bytes.iter().map(|bytes| bytes.len() as u64).sum(),
            Payload::Chunk { chunk, .. } => {
                let selected = chunk.selected.as_ref().map_or(0, |selected| selected.len() as u64);
                selected + chunk.columns.iter().map(of_column).sum::<u64>()
            }
            Payload::State(state) => state.columns.iter().map(|part| part.bytes()).sum(),
            Payload::EndOfPart { .. } | Payload::Result(ResultPart { data: ResultData::Tables(_), .. }) => 0,
            Payload::Result(ResultPart { data: ResultData::Block { columns, .. }, .. }) => {
                columns.iter().map(of_column).sum()
            }
            Payload::Encoded(Encoded::Written { bytes, .. }) => *bytes,
            Payload::Encoded(Encoded::Rows { bytes, .. }) => bytes.len() as u64,
            Payload::Encoded(Encoded::Files { files, .. }) => files.iter().map(|(_, bytes)| bytes.len() as u64).sum(),
            Payload::Result(ResultPart { data: ResultData::Table(table), .. })
            | Payload::Encoded(Encoded::Table(table)) => table.get_array_memory_size() as u64,
        }
    }
}

/// Who gets a payload. Stages are counted from 0, the scan, and a payload may only go to a later one: the end of a
/// stage's work is told from the first stage to the last. All processes of a run have the same stages with the same
/// numbers, so a `To` names the same place in each of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(missing_docs)]
pub enum To {
    /// This instance, because it owns the state that the payload belongs to.
    Instance { stage: usize, instance: usize },
    /// Whichever instance of a stage without a key is free first.
    Any { stage: usize },
}

/// What the runtime runs: one instance of one stage.
///
/// - An instance handles one call at a time, each on any thread. It never waits for memory or for the work of another
///   instance; it computes, sends and returns. It may wait for a disk, and for a lock whose holder only writes to one.
/// - Payloads arrive in no promised order. What depends on order has to use advances.
/// - After an error or a panic the instance is called no more.
pub trait Operator: Send {
    /// Handles one payload for output number `output`. The split's payload has output 0 and is for all.
    fn on_data(&mut self, output: usize, payload: Payload, out: &dyn Out) -> Result<()>;
    /// Everything that splits below `mark` cause in this instance has been handled, also by all stages before it.
    ///
    /// Called for marks at which a group closes, in rising order, and in the end for the number of splits, exactly
    /// once. One call may pass several closing ranks. The operator sends on what it holds of the groups that close,
    /// and gives back or passes on the bytes that were paid for them, see [`Out::lease`].
    ///
    /// In a run on several processes the splits and marks are those of this process. Payloads of other processes
    /// belong to no mark and arrive between any two of them; only the last mark says that none can arrive any more.
    fn on_advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()>;
    /// Writes all state. Called only while no split and no advance is under way.
    fn save(&self, _out: &mut dyn Write) -> Result<()> {
        Err(Error::cannot_save())
    }
    /// Takes in what [`Operator::save`] of an instance of the same stage and plan wrote, before the first payload. The
    /// scan's state may come from a run with another number of instances.
    fn load(&mut self, _saved: &mut dyn Read) -> Result<()> {
        Err(Error::cannot_save())
    }
}

/// The runtime's side of a call. Valid only during that call.
pub trait Out {
    /// Hands a payload to a later stage, with the ticket of the payload or advance that is being handled.
    /// Never waits. Gives an error once the run has failed, so that a long call ends early, and if there is no such
    /// stage or instance. The operator returns it.
    fn send(&self, to: To, output: usize, payload: Payload) -> Result<()>;
    /// Hands a payload to an instance in another process of the run, counted from 0, the process that called the
    /// run. Never waits: the payload is put in line for that process, behind what this process has sent it before.
    ///
    /// `lease` is what the reader paid for the cells of the payload. It is given back when the other process has
    /// taken the payload in, so the payload itself must carry none: a [`State`] goes with [`Lease::none`], and its own
    /// lease goes here. Only [`Payload::State`], [`Payload::EndOfPart`] and [`Payload::Encoded`] without
    /// [`Encoded::Written`] can cross, and the stage that receives must not be an earlier one than the stage that
    /// sends. The ticket is not kept: the stage is done with an advance when all it sent away is in line. Gives an
    /// error as [`Out::send`] does, and if the run has no such process.
    fn send_away(&self, process: usize, to: To, output: usize, payload: Payload, lease: Lease) -> Result<()>;
    /// Takes `bytes` that nobody has paid for, for a payload that is sent away: a state before its group closes, whose
    /// split gets its own bytes back when its ticket is gone, or a part of [`ResultData::Tables`]. The payload may then
    /// still wait in line. Never waits: the reader does, until they are given back. After the last split nobody does.
    fn owe(&self, bytes: u64) -> Lease;
    /// Takes over `bytes` of what the reader paid for state, so that they are given back with the lease.
    ///
    /// All leases of a run together must be exactly what [`StateCost`](crate::physical::StateCost) lists, also for
    /// groups of which this instance has seen nothing: bytes that nobody takes over are never given back, and the
    /// run fails.
    fn lease(&self, bytes: u64) -> Lease;
    /// The table that `collect` returns for this output.
    fn publish(&self, output: usize, table: RecordBatch);
    /// Where the instance records what the runtime cannot see from its payloads: the cells of a split, what a filter
    /// keeps, the state it holds, the groups it closes and what it writes. The runtime does the rest. `None` if the run
    /// records nothing.
    fn recorder(&self) -> Option<&InstanceRecorder> {
        None
    }
}

/// The instances of one stage.
pub struct Stage {
    /// For errors, telemetry and `explain`.
    pub name: &'static str,
    /// The type of its operators, for telemetry.
    pub op_class: &'static str,
    /// What does the work.
    pub instances: Vec<Box<dyn Operator>>,
    /// Whether payloads are sent to a certain instance ([`To::Instance`]) or to any ([`To::Any`]).
    pub keyed: bool,
}
