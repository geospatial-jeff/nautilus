//! Where state goes that does not fit into memory.

use std::fmt::Debug;
use std::ops::Range;

use bytes::Bytes;

use crate::Result;

/// A store for the state that one process writes out during one run. Dropping it removes all of it.
///
/// An object is written at once and never changes, and it is read by ranges, so an object store such as S3 can be one:
/// `write` is then one request, and `read` one per range. `nautilus-store` implements it.
///
/// Called by compute threads, several at a time. Both calls return when the bytes are written or there.
pub trait Spill: Debug + Send + Sync {
    /// Writes the parts one after the other as a new object, and returns its number.
    fn write(&self, parts: Vec<Bytes>) -> Result<u64>;
    /// The bytes of each range of the object with this number, in the order of `ranges`.
    fn read(&self, ranges: &[(u64, Range<u64>)]) -> Result<Vec<Bytes>>;
}
