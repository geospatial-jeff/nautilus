// Owner: package 4 (operators and contracts).
//! What the crates of the engine agree on: the plan that Python sends ([`plan`]), the plan that runs
//! ([`physical`]), the data that moves between stages ([`data`], [`state`]), the traits that each format,
//! reduction and operator implements ([`source`], [`operator`]), and what each of them records ([`telemetry`]).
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
pub mod state;
pub mod telemetry;
pub mod values;

pub use data::{BlockId, Chunk, MAX_DIMENSIONS, Rank, ReadRange, STRIP_CELLS, Shape, Split, Strip, Wanted};
pub use error::{Error, ErrorKind, Result};
pub use operator::{Encoder, FetchedBlock, Operator, Out, Payload, Program, Reduction, Sink, Stage, To};
pub use source::{Axis, BlockGrid, DatasetSchema, Decoder, Fetch, SchemaColumn, Source, Varies};
pub use state::{Account, Encoded, Lease, ResultData, ResultPart, State};
pub use values::{Column, Native, Scalar, ValueType, Values};

/// Acquires `mutex`, recovering the inner value if a previous holder panicked.
pub fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Returns the `.partial` staging path for a local output path.
pub fn staged_path(target: &std::path::Path) -> std::path::PathBuf {
    let mut staged = target.as_os_str().to_owned();
    staged.push(".partial");
    staged.into()
}

/// Validates that `target` is a local path that does not yet exist.
pub fn check_local_output(target: &std::path::Path) -> Result<()> {
    if target.to_string_lossy().contains("://") {
        return Err(Error::unsupported(format!("{}: only local files can be written", target.display())));
    }
    if target.exists() {
        return Err(Error::invalid(format!("{} exists already", target.display())));
    }
    Ok(())
}
