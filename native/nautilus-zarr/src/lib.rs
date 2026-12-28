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
//! - **What this crate cannot decode it refuses by name** when it opens the group, before a chunk is read. That holds
//!   above all for what would only give wrong numbers: packed cells (`scale_factor`), big-endian cells.
//!
//! It reads arrays on a regular grid of chunks, stored as they are or with zstd. The arrays of one plan must have the
//! same shape and chunks. Chunks in one object (`sharding_indexed`), other compressions, and text are not built.

mod metadata;
mod read;
mod write;

pub use read::Group;
pub use write::GroupWriter;
