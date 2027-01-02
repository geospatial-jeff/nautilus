// Owner: package 6 (Zarr and Parquet).
//! Reads and writes Parquet: [`Files`] is the source, [`FileWriter`] the sink.
//!
//! The items are the row groups of all files, and a row group is one block. The footers are read when the files are
//! opened. They say where the column chunks lie, so that only the columns of the plan are fetched; what the smallest
//! and largest value of an integer column is, which lets the planner index an array by a key; and which columns have
//! nulls.
//!
//! What must hold here:
//!
//! - **A null arrives as a missing cell,** and what the file has in its place never leaves the crate as a value. NaN is
//!   a value.
//! - **A range is a promise.** The planner sizes an array by it, so a file that does not state it for every row group
//!   that has a value has none.
//! - **A file that is not complete cannot be read.** The writer writes under another name and renames at the end.
//!
//! It reads flat columns of numbers and bools, uncompressed or with snappy or zstd, from files that all have the same
//! columns.

mod fast;
mod filter;
mod read;
mod write;

pub use read::{Files, Summary};
pub use write::FileWriter;
