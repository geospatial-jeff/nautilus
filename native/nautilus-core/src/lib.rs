// Owner: package 4 (operators and contracts).
//! What the crates of the engine agree on: the plan that Python sends ([`plan`]), the plan that runs
//! ([`physical`]), the data that moves between stages ([`data`], [`state`]), the traits that each format,
//! reduction and operator implements ([`source`], [`operator`], [`spill`]), and what each of them records ([`telemetry`]).
//!
//! Nothing here reads, computes or starts a thread. A crate that implements a contract needs only this crate, which
//! is what lets the others change without it. So a change here is a change for everybody, and the doc comment of an
//! item is the whole contract: what the caller may assume and what the implementer must guarantee.

pub mod data;
pub mod error;
pub mod operator;
pub mod physical;
pub mod plan;
pub mod source;
pub mod spill;
pub mod state;
pub mod telemetry;
pub mod values;

pub use data::{BlockId, Chunk, MAX_DIMENSIONS, Rank, ReadRange, STRIP_CELLS, Shape, Split, Strip, Wanted};
pub use error::{Error, ErrorKind, Result};
pub use operator::{Encoder, FetchedBlock, Operator, Out, Payload, Program, Reduction, Sink, Stage, To};
pub use source::{Axis, BlockGrid, DatasetSchema, Decoder, Fetch, SchemaColumn, Source, Varies};
pub use spill::Spill;
pub use state::{Account, Encoded, Finished, Lease, ResultData, ResultPart, State, Tables};
pub use values::{Column, Native, Scalar, ValueType, Values};
