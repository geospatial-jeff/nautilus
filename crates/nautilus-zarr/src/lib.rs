// Owner: package 6 (Zarr and Parquet).
//! Reads and writes Zarr format 3 groups (including `sharding_indexed`, full Zarr v3 codec chains via
//! `zarrs`, 1-D coordinate arrays, CF/GeoZarr spatial metadata, non-aligned window re-chunking,
//! VirtualiZarr `ManifestStore` / Kerchunk Parquet virtual references, and Icechunk repositories).
//!
//! What must hold here:
//!
//! - **A `fill_value` is no missing value.** It is what a chunk that was never written reads as. Only an attribute
//!   that says so (`_FillValue`, `missing_value`) or the user makes a cell missing.
//! - **A group that is not complete cannot be opened.** On shared blob stores, root `zarr.json` is written last; on
//!   local disk, the writer stages into `<target>.partial` and renames atomically at commit.
//! - **What this crate cannot decode it refuses by name** when it opens the group, before a chunk is read. That holds
//!   above all for what would only give wrong numbers: packed cells (`scale_factor`).

mod codecs;
mod icechunk;
mod metadata;
mod read;
mod virtual_refs;
mod write;

pub use icechunk::{IcechunkOptions, IcechunkRef, VirtualContainer};
pub use read::Group;
pub use write::{Coordinate, GroupWriter};
