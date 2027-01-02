//! What is read and what moves from the scan on: splits, chunks and strips.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

use arrow::array::ArrayRef;

use crate::{Column, ValueType};

/// The place of a split in the order of a run, counted from 0. The planner gives it; nothing else orders splits.
///
/// As a *mark* it counts what is behind it: at mark `m`, every split with a rank below `m` has been folded in every
/// stage that was told. The last mark of a run is its number of splits.
pub type Rank = u64;

/// The number of a block in its [`BlockGrid`](crate::BlockGrid), row-major over the axes that are not the items' own.
pub type BlockId = u32;

/// The most dimensions a dataset can have.
pub const MAX_DIMENSIONS: usize = 4;

/// The cells of a strip: enough that the call per strip costs nothing, few enough that the temporaries of an
/// expression stay in the first cache.
pub const STRIP_CELLS: usize = 1024;

/// One number per dimension of a dataset, the slowest first. Reads like a slice.
#[derive(Clone, Copy)]
pub struct Shape {
    sizes: [u32; MAX_DIMENSIONS],
    dimensions: u8,
}

impl PartialEq for Shape {
    fn eq(&self, other: &Self) -> bool {
        self[..] == other[..]
    }
}
impl Eq for Shape {}
impl std::hash::Hash for Shape {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self[..].hash(state);
    }
}

impl Shape {
    /// Panics with more than [`MAX_DIMENSIONS`]; a source refuses such a dataset when it opens it.
    pub fn new(sizes: &[u32]) -> Self {
        let mut all = [1; MAX_DIMENSIONS];
        all[..sizes.len()].copy_from_slice(sizes);
        Shape { sizes: all, dimensions: sizes.len() as u8 }
    }
    /// One cell along every dimension.
    pub fn ones(dimensions: usize) -> Self {
        Shape::new(&[1; MAX_DIMENSIONS][..dimensions])
    }
    /// The first cell: 0 along every dimension.
    pub fn zeros(dimensions: usize) -> Self {
        Shape::new(&[0; MAX_DIMENSIONS][..dimensions])
    }
    /// The product of the sizes.
    pub fn cells(&self) -> usize {
        self.iter().map(|&n| n as usize).product()
    }
    /// Cells along the last dimension, which are next to each other in memory.
    pub fn row(&self) -> usize {
        self.last().map_or(1, |&n| n as usize)
    }
    /// The place of row-major cell `index`, per dimension.
    pub fn place(&self, index: usize) -> Shape {
        let (mut place, mut left) = (Shape::zeros(self.len()), index);
        for (at, &size) in self.iter().enumerate().rev() {
            place.sizes[at] = (left % size as usize) as u32;
            left /= size as usize;
        }
        place
    }
    /// The sum per dimension.
    pub fn plus(&self, other: &Shape) -> Shape {
        assert_eq!(self.len(), other.len(), "Shape::plus dimension mismatch");
        let mut sum = *self;
        sum[..].iter_mut().zip(other.iter()).for_each(|(a, b)| *a += b);
        sum
    }
}
impl std::ops::Deref for Shape {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        &self.sizes[..self.dimensions as usize]
    }
}
impl std::ops::DerefMut for Shape {
    fn deref_mut(&mut self) -> &mut [u32] {
        &mut self.sizes[..self.dimensions as usize]
    }
}
impl std::fmt::Debug for Shape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", &self[..])
    }
}

/// Bytes that a split needs from one object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadRange {
    /// A path, or an address with a scheme. The store decides by it how to read.
    pub object: Arc<str>,
    /// `None` reads the whole object, and an object that does not exist then arrives as no bytes: a Zarr chunk that
    /// was never written. With a range, a missing object is an error, and a shorter one gives the bytes there are, so
    /// that a header can be read before the size of the object is known. A decoder must check what it gets.
    pub range: Option<Range<u64>>,
    /// What the reader pays for the bytes before it asks for them. For a range its length; for a whole object the
    /// size, or a bound on it if the size is not known.
    pub size: u64,
}

impl ReadRange {
    /// A part of an object.
    pub fn part(object: Arc<str>, range: Range<u64>) -> Self {
        assert!(range.start <= range.end, "ReadRange::part inverted range {range:?}");
        ReadRange { object, size: range.end - range.start, range: Some(range) }
    }
}

/// What is asked for, paid for, counted and, later, saved as one: one or more neighbouring blocks of one item. What is
/// decoded as one is a block, as soon as its bytes are there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Split {
    /// The row of the item table: a scene, a step along the first dimension of a Zarr array, a row group.
    pub item: u32,
    /// Neighbours, in the order in which their bytes lie.
    pub blocks: Vec<BlockId>,
    /// The reads of the first block, then those of the second, and so on; every block has the same number, in an
    /// order that the source chooses and its decoder knows. The store joins reads that touch into one request. A part
    /// of [`Source::outline`](crate::Source::outline) has none.
    pub reads: Vec<ReadRange>,
    /// What the reader pays for the decoded cells of all blocks. A source gives the size of the wanted columns; the
    /// planner replaces it by the size of the columns that the scan sends on, the filter's mask included, or by 0 if
    /// the scan folds them.
    pub decoded_bytes: u64,
}

impl Split {
    /// Everything the reader pays for this split before it is fetched. A damaged file can claim sizes whose sum has no
    /// place in 64 bits; it is then the largest number, which no limit allows.
    pub fn cost(&self) -> u64 {
        self.reads.iter().fold(self.decoded_bytes, |sum, read| sum.saturating_add(read.size))
    }
    /// The reads of the block at `index` of `blocks`.
    pub fn reads_of(&self, index: usize) -> Range<usize> {
        let each = self.reads.len() / self.blocks.len();
        index * each..(index + 1) * each
    }
}

/// Which columns of a source a plan uses. Their order is the order of the columns in every chunk.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Wanted {
    /// Numeric/bool cell columns from the source's schema, each once, fed into `nautilus-expr`.
    pub columns: Vec<String>,
    /// Non-numeric per-row Arrow columns (`Utf8`, `LargeUtf8`, `Date32`, `Date64`, `Timestamp`, etc.) passed through
    /// as zero-copy [`ArrayRef`]s in [`Chunk::extra`].
    pub extra: Vec<String>,
    /// Optional cell-level filter shared by every output of the plan (in source column names). Sources that support
    /// predicate pushdown (such as Parquet) may prune row groups via metadata statistics and skip decoding non-filter
    /// columns for dropped rows.
    pub filter: Option<crate::plan::Expr>,
}

/// Cells of one block, or of a part of it.
#[derive(Clone, Debug)]
pub struct Chunk<'a> {
    /// The item that the cells belong to.
    pub item: u32,
    /// The block that they lie in.
    pub block: BlockId,
    /// The first cell, counted from the first cell of the block. A Parquet row group arrives in several chunks.
    pub offset: Shape,
    /// Cells along each dimension.
    pub shape: Shape,
    /// The filter: one byte per cell, 1 for those it kept; `None` keeps all. It is never folded into
    /// [`Column::valid`]: a dropped cell is no row, a missing one is a row that a count of rows includes.
    pub selected: Option<Cow<'a, [u8]>>,
    /// The numeric/bool columns, in the order of [`Wanted::columns`].
    pub columns: Vec<Column<'a>>,
    /// Non-numeric Arrow columns (length `shape.cells()`), in the order of [`Wanted::extra`].
    pub extra: Vec<ArrayRef>,
}

impl Chunk<'_> {
    /// The ranges of cells that a [`Program`](crate::Program) or an owner works through: at most [`STRIP_CELLS`], and
    /// never beyond the end of a row of the last dimension.
    pub fn strips(&self) -> impl Iterator<Item = Range<usize>> + use<> {
        let (row, cells) = (self.shape.row().max(1), self.shape.cells());
        (0..cells).step_by(row).flat_map(move |start| {
            (start..start + row).step_by(STRIP_CELLS).map(move |at| at..(at + STRIP_CELLS).min(start + row))
        })
    }
    /// The most bytes per cell of a chunk that the scan sends on: for each column its type and whether its cells can be
    /// missing, which takes a mask; and whether there is a filter.
    pub fn bytes_per_cell(columns: &[(ValueType, bool)], filtered: bool) -> u64 {
        columns.iter().map(|(of, missing)| of.size() as u64 + *missing as u64).sum::<u64>() + filtered as u64
    }
}

/// Up to [`STRIP_CELLS`] neighbouring cells in one row of the last dimension: the unit on which expressions and
/// reductions work.
#[derive(Clone, Debug)]
pub struct Strip<'a> {
    /// Where the cells are. Its columns are those that the expressions read, not those of the strip.
    pub chunk: &'a Chunk<'a>,
    /// The cells, as row-major numbers in the chunk.
    pub cells: Range<usize>,
    /// The filter for these cells, as in [`Chunk::selected`].
    pub selected: Option<&'a [u8]>,
    /// One value per cell, `repeat` all ones.
    pub columns: &'a [Column<'a>],
}

impl Strip<'_> {
    /// How many of the cells the filter keeps.
    pub fn kept(&self) -> u64 {
        // In bytes, of which a register holds many. The entries are 0 or 1, so 255 of them fit.
        let count = |cells: &[u8]| cells.iter().sum::<u8>() as u64;
        self.selected.map_or(self.cells.len() as u64, |cells| cells.chunks(u8::MAX as usize).map(count).sum())
    }
    /// The place of the first cell in its block.
    pub fn first(&self) -> Shape {
        self.chunk.shape.place(self.cells.start).plus(&self.chunk.offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_cover_every_cell_once_and_stay_in_their_row() {
        for shape in [&[5][..], &[3000], &[2, 1440], &[1, 3, 1024], &[4, 1]] {
            let shape = Shape::new(shape);
            let zero = Shape::zeros(shape.len());
            let chunk =
                Chunk { item: 0, block: 0, offset: zero, shape, selected: None, columns: vec![], extra: vec![] };
            let mut next = 0;
            for strip in chunk.strips() {
                assert_eq!(strip.start, next);
                assert!(strip.len() <= STRIP_CELLS);
                assert_eq!(strip.start / shape.row(), (strip.end - 1) / shape.row());
                next = strip.end;
            }
            assert_eq!(next, shape.cells());
        }
    }

    #[test]
    fn a_strip_counts_what_its_filter_keeps() {
        let shape = Shape::new(&[STRIP_CELLS as u32]);
        let chunk =
            Chunk { item: 0, block: 0, offset: Shape::zeros(1), shape, selected: None, columns: vec![], extra: vec![] };
        let strip = |selected| Strip { chunk: &chunk, cells: 0..1000, selected, columns: &[] };
        assert_eq!(strip(None).kept(), 1000);
        assert_eq!(strip(Some(&[1; 1000][..])).kept(), 1000);
        let some: Vec<u8> = (0..1000).map(|cell| (cell % 7 == 0) as u8).collect();
        assert_eq!(strip(Some(&some[..])).kept(), 143);
    }

    #[test]
    fn place_counts_row_major() {
        let shape = Shape::new(&[2, 3, 4]);
        assert_eq!(shape.place(0), Shape::zeros(3));
        assert_eq!(shape.place(17), Shape::new(&[1, 1, 1]));
        assert_eq!(shape.place(23), Shape::new(&[1, 2, 3]));
    }
}
