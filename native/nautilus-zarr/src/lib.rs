// Owner: package 6 (Zarr and Parquet).
//! Reads and writes Zarr format 3: [`Group`] is the source, [`GroupWriter`] the sink.
//!
//! What must hold here:
//!
//! - **A `fill_value` is no missing value.** It is what a chunk that was never written reads as. Only an attribute
//!   that says so (`_FillValue`, `missing_value`) or the user makes a cell missing.
//! - **A group that is not complete cannot be opened.** The writer works in a directory beside the target and renames
//!   it at the end.
//!
//! What this crate cannot read it refuses by name when it opens the group. Built so far is what the target jobs need:
//! arrays of one shape and chunk shape whose last chunks are not cut off, the codecs `bytes` and `zstd`, coordinates
//! in one chunk. An array that declares missing cells is refused.

mod metadata;
mod read;
mod write;

pub use read::Group;
pub use write::GroupWriter;
