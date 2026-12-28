// Owner: package 6 (Zarr and Parquet).
//! Reads and writes Parquet: [`Files`] is the source, [`FileWriter`] the sink.
//!
//! The items are the row groups of all files, and a row group is one block. The footers are read when the files are
//! opened. They say where the column chunks lie, so that only the columns of the plan are fetched, and what the
//! smallest and largest value of an integer column is, which lets the planner index an array by a key.
//!
//! What must hold here: a file that is not complete cannot be read. The writer writes under another name and renames
//! at the end.
//!
//! Built so far: flat columns of numbers and bools; files of one schema.

mod read;
mod write;

pub use read::Files;
pub use write::FileWriter;
