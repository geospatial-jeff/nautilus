//! Reading a format: what a dataset holds, how it divides into blocks, and how bytes become cells.

use std::fmt::Debug;
use std::sync::Arc;

use arrow::array::ArrayRef;
use arrow::datatypes::DataType;
use bytes::Bytes;

use crate::{
    BlobWriter, BlockId, Chunk, Error, LocalBlobWriter, MAX_DIMENSIONS, ReadRange, Result, Shape, Split, Wanted,
};

/// Coordinate reference system and 6-parameter GDAL/GeoTIFF affine transform of a 2-D spatial grid.
///
/// Maps pixel coordinates `(row, col)` (outer corner of pixel `(0, 0)`) to spatial coordinates:
/// - `x = transform[2] + col * transform[0] + row * transform[1]`
/// - `y = transform[5] + col * transform[3] + row * transform[4]`
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpatialRef {
    /// EPSG code when known (e.g. `32632`, `4326`).
    pub epsg: Option<u16>,
    /// 6-element affine transform `[a, b, c, d, e, f]` in GDAL/rasterio order.
    pub transform: [f64; 6],
}

/// Along what a column changes. The planner chooses the layout of a reduction's state by it.
#[derive(Clone, Debug)]
pub enum Varies {
    /// By item only, so it is constant within a split: the month of a scene. Holds one value per item.
    Item(ArrayRef),
    /// Along one dimension of the cells: `latitude`. Holds one value per place along the axis.
    Axis {
        /// Which dimension of the cells.
        dimension: usize,
        /// One value per place along that dimension.
        values: ArrayRef,
    },
    /// Over the dataset's cells, which must be decoded to know it.
    Cells,
}

/// One column of a dataset.
#[derive(Clone, Debug)]
pub struct SchemaColumn {
    /// The name that a plan uses.
    pub name: String,
    /// The type in the file. Only columns that vary by item or along an axis may have one that
    /// [`ValueType`](crate::ValueType) lacks.
    pub data_type: DataType,
    /// Along what it changes (and its values when constant per item or along one axis).
    pub varies: Varies,
    /// The smallest and largest value of an integer column, both included, if the file says it without decoding.
    pub range: Option<(i64, i64)>,
    /// Whether cells can be missing: `false` promises that no chunk has a mask for this column
    /// ([`Column::valid`](crate::Column::valid)), and `true` that a chunk without missing cells may leave it out. For
    /// [`Varies::Item`] and [`Varies::Axis`] the nulls of `values` say the same.
    pub missing: bool,
}

/// What a dataset holds.
#[derive(Clone, Debug, Default)]
pub struct DatasetSchema {
    /// Names of the dimensions of the cells, the slowest first.
    pub dimensions: Vec<String>,
    /// Number of items.
    pub items: usize,
    /// Every column that a plan may name.
    pub columns: Vec<SchemaColumn>,
}

impl DatasetSchema {
    /// The column of this name.
    pub fn column(&self, name: &str) -> Option<&SchemaColumn> {
        self.columns.iter().find(|c| c.name == name)
    }
}

/// How one dimension divides into blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Axis {
    /// The first cell of every block, counted from the first cell of the window, and at the end the cells of the
    /// window. So block `b` has the cells `starts[b]..starts[b + 1]`, clipped at both ends.
    pub starts: Vec<u64>,
}

/// The blocks of a dataset. A block is the smallest region in which the stored chunks of all columns line up.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockGrid {
    /// One per dimension.
    pub axes: Vec<Axis>,
    /// The dimension along which the items follow each other, if it is one: the first of a Zarr array, the only one
    /// of a table. Item `i` is the block `i` along it, and block numbers leave it out. A scene of an image stack is
    /// no place along a dimension, so there it is `None`.
    pub item_axis: Option<usize>,
}

impl BlockGrid {
    /// Blocks of one item.
    pub fn blocks(&self) -> u32 {
        self.places().iter().product()
    }
    /// Blocks along each dimension, 1 along the items' own.
    pub fn places(&self) -> Shape {
        let mut places = Shape::ones(self.axes.len());
        for (at, axis) in self.axes.iter().enumerate().filter(|(at, _)| Some(*at) != self.item_axis) {
            places[at] = axis.starts.len() as u32 - 1;
        }
        places
    }
    /// The place of a block along each dimension; the item along the items' own.
    pub fn place(&self, item: u32, block: BlockId) -> Shape {
        let mut place = self.places().place(block as usize);
        if let Some(axis) = self.item_axis {
            place[axis] = item;
        }
        place
    }
    /// The first cell of a block, per dimension, counted from the first cell of the window. Entries beyond the
    /// dimensions of the grid are 0.
    pub fn origin(&self, item: u32, block: BlockId) -> [u64; MAX_DIMENSIONS] {
        let (place, mut origin) = (self.place(item, block), [0; MAX_DIMENSIONS]);
        for ((first, axis), &at) in origin.iter_mut().zip(&self.axes).zip(place.iter()) {
            *first = axis.starts[at as usize];
        }
        origin
    }
    /// Cells of a block along each dimension.
    pub fn shape(&self, item: u32, block: BlockId) -> Shape {
        let mut shape = self.place(item, block);
        for (at, axis) in self.axes.iter().enumerate() {
            let place = shape[at] as usize;
            shape[at] = (axis.starts[place + 1] - axis.starts[place]) as u32;
        }
        shape
    }
    /// Cells of the window along each dimension.
    pub fn window(&self) -> Vec<u64> {
        self.axes.iter().map(|axis| *axis.starts.last().unwrap_or(&0)).collect()
    }
}

/// Reads bytes while a dataset is opened, before the run. The cache of the process implements it.
///
/// During the run no source reads: the runtime fetches what [`Split::reads`] names, so that memory, retries and
/// cancellation are handled in one place.
pub trait Fetch: Send + Sync {
    /// Reads all ranges at the same time and returns when the last has arrived, in the order asked for.
    fn read(&self, reads: &[ReadRange]) -> Result<Vec<Bytes>>;
    /// The objects under an address with their sizes, sorted by name; the object itself if the address is one.
    fn list(&self, address: &str) -> Result<Vec<(String, u64)>>;
    /// All objects recursively under an address with their sizes, sorted by name; the object itself if the address is
    /// one. Defaults to [`Fetch::list`] for test fakes without nested directories.
    fn list_recursive(&self, address: &str) -> Result<Vec<(String, u64)>> {
        self.list(address)
    }
    /// The names, not the paths, of the folders directly under an address, sorted; none if it has none. An error where
    /// a store cannot list, as the default says for all addresses.
    fn folders(&self, address: &str) -> Result<Vec<String>> {
        Err(Error::unsupported(format!("{address}: cannot be listed")))
    }
    /// Returns the blob writer associated with this store for writing outputs.
    /// Defaults to [`LocalBlobWriter`] for local-only test fakes.
    fn writer(&self) -> Arc<dyn BlobWriter> {
        LocalBlobWriter::arc()
    }
}

/// An opened dataset. What the engine cannot decode was refused by name.
///
/// It is opened in two steps, because a run on several processes is divided before anybody has read all of its
/// headers. What makes the source reads only what the schema and the grid need, and [`outline`](Source::outline)
/// then names the parts that can be given to different processes. Each process opens the items of its own parts with
/// [`load`](Source::load), and only those can be split and decoded.
///
/// `Debug` prints what `explain` shows and what tests compare, so it is short and the same in every run.
pub trait Source: Debug + Send + Sync {
    /// The dimensions and columns.
    fn schema(&self) -> &DatasetSchema;
    /// The blocks, clipped to the window.
    fn grid(&self) -> &BlockGrid;
    /// All blocks of all items in parts, in any order. A part is a split without reads: neighbouring blocks of one
    /// item that are best read together. Its `decoded_bytes` are an estimate of the bytes that it reads, by which the
    /// parts are divided. A split of a table that has no blocks has block 0.
    fn outline(&self, wanted: &Wanted) -> Result<Vec<Split>>;
    /// Opens these items: reads their headers and refuses what does not fit the grid and the schema. An item may be
    /// open already. The default is for a source that knows all items from the start.
    fn load(&mut self, _fetch: &dyn Fetch, _items: &[u32]) -> Result<()> {
        Ok(())
    }
    /// One split per block of `parts`, in their order; the planner joins them. The items must be open.
    fn splits(&self, wanted: &Wanted, parts: &[Split]) -> Result<Vec<Split>>;
    /// A decoder for one instance of the scan, for the items that are open.
    fn decoder(&self, wanted: &Wanted) -> Result<Box<dyn Decoder>>;
    /// The most bytes that such a decoder needs beside the bytes of a block and the cells that the scan sends on. The
    /// planner sets them aside per instance.
    fn decoder_bytes(&self, wanted: &Wanted) -> u64;
    /// Coordinate reference system and affine geotransform of the dataset's spatial grid, if known.
    fn spatial_ref(&self) -> Option<SpatialRef> {
        None
    }
    /// Natural spatial chunk shape to re-chunk onto when a window does not start on a tile corner.
    fn preferred_chunk_shape(&self) -> Option<Vec<u64>> {
        None
    }
}

/// Turns the bytes of blocks into cells. One per instance of the scan, so it may reuse its buffers.
pub trait Decoder: Send {
    /// Calls `each` with the cells of the block at `index` of `split.blocks`, whole or one part at a time. The blocks of
    /// a split come in the order in which their bytes arrive, and to any instance of the scan.
    ///
    /// - `bytes` has one entry per entry of [`Split::reads_of`] this block, in that order.
    /// - The columns of a chunk are those of [`Wanted`], in its order. They may borrow from the decoder, so `each` has
    ///   to copy what it keeps.
    /// - Every cell of the block arrives exactly once, clipped to the window.
    /// - A part has at most 65,536 cells if the blocks are not images, so that no column of it reaches 1 MiB. A larger
    ///   block is not always kept for its next use, and when none was, larger batches of a table took a fifth of the
    ///   speed.
    /// - `valid` is set only from what the file or the plan declares to be missing.
    /// - An error of `each` is returned at once.
    fn decode(
        &mut self,
        split: &Split,
        index: usize,
        bytes: &[Bytes],
        each: &mut dyn FnMut(&Chunk<'_>) -> Result<()>,
    ) -> Result<()>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_grid_leaves_the_items_out_of_its_block_numbers() {
        let axis = |starts: &[u64]| Axis { starts: starts.to_vec() };
        let grid =
            BlockGrid { axes: vec![axis(&[0, 24, 30]), axis(&[0, 10, 15]), axis(&[0, 4, 8, 9])], item_axis: Some(0) };
        assert_eq!(grid.blocks(), 6);
        assert_eq!(grid.origin(1, 5), [24, 10, 8, 0]);
        assert_eq!(grid.shape(1, 5), Shape::new(&[6, 5, 1]));
        assert_eq!(grid.window(), [30, 15, 9]);
    }
}
