// Owner: package 5 (COG and fetching).
//! Reads a stack of cloud-optimized GeoTIFFs: one image per item and band.
//!
//! The headers of all images are read when the stack is opened, because the planner needs the place of every tile
//! before it can order the first split. From then on a split names byte ranges, and a decoder turns them into cells.
//!
//! A block is the ground of one tile, clipped to the window, so no tile is ever inflated for two blocks. The pixels of
//! a block are the tile itself where the window holds all of it, and a copy of a part of it elsewhere.
//!
//! What must hold here:
//!
//! - A pixel arrives as missing exactly if it has the nodata value of its file. A file without one has no missing
//!   pixels, and [`Column::valid`] is `None` for every tile that has none.
//! - What this crate cannot read it refuses by name when it opens the stack, or when it lists the splits if only a tile
//!   is at fault. It reads little-endian classic TIFF with square tiles, one sample per pixel of type uint8 or uint16,
//!   deflate with predictor 1 or 2, and bands whose tiles cover the same ground.
//! - A window is counted in pixels, so images that lie at different places are refused: their pixels would be taken for
//!   the same ground. An image that does not say where it lies is taken to lie where the others do.
//! - A mask in a file beside an image (`x.tif.msk`) is refused where the store can list, which is for local files. Over
//!   HTTP it would cost a request per image to look for one, so there it is not noticed.

mod tiff;

use std::borrow::Cow;
use std::sync::Arc;

use arrow::array::{Array, AsArray, RecordBatch};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use bytes::Bytes;
use nautilus_core::plan::Window;
use nautilus_core::{
    Axis, BlockGrid, BlockId, Chunk, Column, DatasetSchema, Decoder, Error, Fetch, Native, ReadRange, Result,
    SchemaColumn, Shape, Source, Split, ValueType, Values, Varies, Wanted,
};

use tiff::{HEADER_BYTES, Image, Place, inflate, undo_differences};

/// An opened stack of images.
pub struct Stack {
    schema: DatasetSchema,
    ground: Ground,
    bands: Vec<Arc<Band>>,
}

/// Where the blocks lie. Lengths are in pixels of the band `align_to`.
#[derive(Clone)]
struct Ground {
    grid: BlockGrid,
    window: Window,
    /// The ground that one tile covers.
    tile: u64,
}

struct Band {
    name: String,
    /// Pixels of `align_to` per pixel of this band, along both dimensions.
    repeat: u64,
    /// One per item, all with the same width, tiles and type.
    images: Vec<(Arc<str>, Image)>,
}

/// Which pixels of a tile belong to a block.
struct Part {
    /// How many cells of the block one value covers. 1 x 1 also for a band of a lower resolution if the block begins or
    /// ends inside one of its pixels: then every cell gets a copy of its own.
    repeat: u64,
    /// The first cell of the block in the ground of the tile, in pixels of `align_to`.
    first: [u64; 2],
    /// Rows and columns of values that the block gets.
    shape: [u64; 2],
}

impl Part {
    fn values(&self) -> usize {
        (self.shape[0] * self.shape[1]) as usize
    }

    /// Whether the values are those of the tile as it is stored, so that nothing has to be copied.
    fn is_whole_tile(&self, band: &Band, image: &Image) -> bool {
        self.repeat == band.repeat && self.shape == [image.tile; 2]
    }
}

impl Ground {
    /// The first cell of a block in the image, and the block's shape.
    fn place(&self, item: u32, block: BlockId) -> ([u64; 2], [u64; 2]) {
        let (origin, shape) = (self.grid.origin(item, block), self.grid.shape(item, block));
        ([self.window.row + origin[0], self.window.column + origin[1]], [shape[0] as u64, shape[1] as u64])
    }

    fn part(&self, band: &Band, item: u32, block: BlockId) -> Part {
        let (first, shape) = self.place(item, block);
        let first = first.map(|at| at % self.tile);
        let whole_pixels = first.iter().chain(&shape).all(|cells| cells % band.repeat == 0);
        let repeat = if whole_pixels { band.repeat } else { 1 };
        Part { repeat, first, shape: shape.map(|cells| cells / repeat) }
    }
}

impl std::fmt::Debug for Stack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let bands: Vec<_> = self.bands.iter().map(|b| format!("{} x{}", b.name, b.repeat)).collect();
        write!(
            f,
            "Stack({} images of {}, {:?}, blocks {:?})",
            self.schema.items,
            bands.join(", "),
            self.ground.window,
            self.ground.grid.places()
        )
    }
}

impl Stack {
    /// Reads the headers of all images. `items` has a row per item; `bands` are its columns that hold addresses, and
    /// the others become columns that vary by item. `window` counts pixels of the band `align_to` from the corner of each
    /// image; a band of a lower resolution is repeated onto it.
    pub fn open(
        fetch: &dyn Fetch,
        items: &RecordBatch,
        bands: &[String],
        window: Window,
        align_to: &str,
    ) -> Result<Stack> {
        let mut addresses: Vec<Vec<Arc<str>>> = vec![];
        for band in bands {
            let column =
                items.column_by_name(band).ok_or_else(|| Error::invalid(format!("the items have no column {band}")))?;
            if column.null_count() > 0 {
                return Err(Error::unsupported(format!("items without an address in {band}")));
            }
            let text = cast(column, &DataType::Utf8).map_err(|e| Error::invalid(format!("{band}: {e}")))?;
            addresses.push(text.as_string::<i32>().iter().flatten().map(Arc::from).collect());
        }
        let read = |object: &Arc<str>| ReadRange::part(object.clone(), 0..HEADER_BYTES);
        let headers = fetch.read(&addresses.iter().flatten().map(read).collect::<Vec<_>>())?;
        let mut headers = headers.iter();
        let mut parsed = vec![];
        for addresses in addresses {
            let image = |object: Arc<str>| {
                let header = headers.next().ok_or_else(|| Error::internal("a header is missing"))?;
                let image = Image::parse(header).map_err(|e| e.at(&object))?;
                let mask = format!("{object}.msk");
                if fetch.list(&mask).is_ok() {
                    return Err(Error::unsupported(format!(
                        "{object}: its mask is in the file {mask}, and only a nodata value can mark missing pixels; write \
                         the image again with one, or move the mask away if all pixels count"
                    )));
                }
                Ok((object, image))
            };
            parsed.push(addresses.into_iter().map(image).collect::<Result<Vec<_>>>()?);
        }
        let at = bands.iter().position(|band| band == align_to);
        let at = at.ok_or_else(|| Error::invalid(format!("align_to: there is no band {align_to}")))?;
        let Some((object, first)) = parsed[at].first() else { return Err(Error::invalid("there are no items")) };
        let (width, tile) = (first.width, first.tile);
        // Before the grid is made, whose size is that of the window.
        check_window(&window, [first.height, width]).map_err(|e| e.at(object))?;
        let axes = vec![blocks(window.row, window.height, tile), blocks(window.column, window.width, tile)];
        let mut stack = Stack {
            schema: DatasetSchema {
                dimensions: vec!["y".into(), "x".into()],
                items: items.num_rows(),
                columns: vec![],
            },
            ground: Ground { grid: BlockGrid { axes, item_axis: None }, window, tile },
            bands: vec![],
        };
        for (field, values) in items.schema().fields().iter().zip(items.columns()) {
            if !bands.contains(field.name()) {
                stack.schema.columns.push(SchemaColumn {
                    name: field.name().clone(),
                    data_type: field.data_type().clone(),
                    varies: Varies::Item,
                    values: Some(values.clone()),
                    range: None,
                    missing: values.null_count() > 0,
                });
            }
        }
        // The first image that says where it lies.
        let mut known: Option<(Arc<str>, Place, u64)> = None;
        for (name, images) in bands.iter().zip(parsed) {
            let repeat = width / images[0].1.width.max(1);
            for (object, image) in &images {
                if image.width * repeat != width || image.tile * repeat != tile {
                    return Err(Error::unsupported(format!(
                        "{object}: {} pixels in tiles of {} beside {align_to} with {width} in tiles of {tile}",
                        image.width, image.tile
                    )));
                }
                if image.value_type != images[0].1.value_type {
                    let (found, first) = (image.value_type.name(), images[0].1.value_type.name());
                    return Err(Error::unsupported(format!(
                        "{object}: {found} pixels beside {first} in {}",
                        images[0].0
                    )));
                }
                check_window(&window, [image.height * repeat, width]).map_err(|e| e.at(object))?;
                let Some(place) = image.place else { continue };
                let (first, there, there_repeat) = known.get_or_insert_with(|| (object.clone(), place, repeat));
                if !there.is_that_of(*there_repeat, &place, repeat, width) {
                    return Err(Error::unsupported(format!(
                        "{object} begins at {place}, and {first} at {there}; a window is counted in pixels, so all images \
                         must show the same ground: give the scenes of each place a read_cog and a run of their own"
                    )));
                }
            }
            stack.schema.columns.push(SchemaColumn {
                name: name.clone(),
                data_type: images[0].1.value_type.arrow(),
                varies: Varies::Cells(vec![0, 1]),
                values: None,
                range: None,
                missing: images.iter().any(|(_, image)| image.nodata.is_some()),
            });
            stack.bands.push(Arc::new(Band { name: name.clone(), repeat, images }));
        }
        Ok(stack)
    }

    /// Rows and columns of a block that the window does not cut, in pixels of the band `align_to`. The corners of such
    /// blocks lie at multiples of it, counted from the corner of the image.
    pub fn tile(&self) -> [u64; 2] {
        [self.ground.tile; 2]
    }

    fn wanted(&self, wanted: &Wanted) -> Result<Vec<&Arc<Band>>> {
        let find = |name: &String| self.bands.iter().find(|band| band.name == *name);
        let missing = |name: &String| Error::invalid(format!("there is no band {name}"));
        wanted.columns.iter().map(|name| find(name).ok_or_else(|| missing(name))).collect()
    }
}

/// `image` has the rows and columns of an image, in the pixels that the window counts.
fn check_window(window: &Window, image: [u64; 2]) -> Result<()> {
    let sides = [(window.row, window.height, image[0]), (window.column, window.width, image[1])];
    if window.height == 0 || window.width == 0 {
        return Err(Error::invalid("the window is empty"));
    }
    if sides.iter().any(|(first, cells, end)| first.checked_add(*cells).is_none_or(|last| last > *end)) {
        return Err(Error::invalid(format!("{window:?} goes beyond the image of {} x {} pixels", image[0], image[1])));
    }
    Ok(())
}

/// Divides the pixels from `first` on, `cells` of them, at the borders of the tiles.
fn blocks(first: u64, cells: u64, tile: u64) -> Axis {
    let borders = (first / tile + 1..).map(|at| at * tile - first).take_while(|&at| at < cells);
    Axis { starts: std::iter::once(0).chain(borders).chain([cells]).collect() }
}

impl Source for Stack {
    fn schema(&self) -> &DatasetSchema {
        &self.schema
    }

    fn grid(&self) -> &BlockGrid {
        &self.ground.grid
    }

    fn splits(&self, wanted: &Wanted) -> Result<Vec<Split>> {
        let bands = self.wanted(wanted)?;
        let mut splits = vec![];
        for item in 0..self.schema.items as u32 {
            for block in 0..self.grid().blocks() {
                let ([row, column], _) = self.ground.place(item, block);
                let mut split = Split { item, blocks: vec![block], reads: vec![], decoded_bytes: 0 };
                for band in &bands {
                    let (object, image) = &band.images[item as usize];
                    let range = image.tile_at(row / band.repeat, column / band.repeat).map_err(|e| e.at(object))?;
                    split.reads.push(ReadRange::part(object.clone(), range));
                    let value = image.value_type.size() + image.nodata.is_some() as usize;
                    split.decoded_bytes += (self.ground.part(band, item, block).values() * value) as u64;
                }
                splits.push(split);
            }
        }
        Ok(splits)
    }

    fn decoder(&self, wanted: &Wanted) -> Result<Box<dyn Decoder>> {
        let bands = self.wanted(wanted)?.into_iter().map(|band| {
            let image = &band.images[0].1;
            let empty = Values::with_capacity(image.value_type, 0);
            let tile = Values::zeros(image.value_type, (image.tile * image.tile) as usize);
            (band.clone(), Buffers { tile, part: empty, valid: vec![] })
        });
        Ok(Box::new(Tiles {
            inflater: libdeflater::Decompressor::new(),
            bands: bands.collect(),
            ground: self.ground.clone(),
        }))
    }

    fn decoder_bytes(&self, wanted: &Wanted) -> u64 {
        let bytes = |band: &Arc<Band>| {
            let Some((_, image)) = band.images.first() else { return 0 };
            let (mut copied, mut valid) = (0, 0);
            for part in (0..self.grid().blocks()).map(|block| self.ground.part(band, 0, block)) {
                copied = copied.max(if part.is_whole_tile(band, image) { 0 } else { part.values() });
                valid = valid.max(part.values());
            }
            let has_mask = band.images.iter().any(|(_, image)| image.nodata.is_some());
            let tile = (image.tile * image.tile) as usize;
            ((tile + copied) * image.value_type.size() + valid * has_mask as usize) as u64
        };
        self.bands.iter().filter(|band| wanted.columns.contains(&band.name)).map(bytes).sum()
    }
}

/// The decoder. A tile is inflated into the buffer of its band, and the chunk borrows from the buffers.
struct Tiles {
    inflater: libdeflater::Decompressor,
    bands: Vec<(Arc<Band>, Buffers)>,
    ground: Ground,
}

/// Memory that one band uses again for every tile.
struct Buffers {
    tile: Values<'static>,
    /// The pixels of a block that is not a whole tile.
    part: Values<'static>,
    /// The mask, if a pixel is missing.
    valid: Vec<u8>,
}

impl Buffers {
    /// Makes the column of a block from the inflated tile.
    fn column<T>(&mut self, image: &Image, band: &Band, part: &Part, add: fn(T, T) -> T) -> Result<Column<'_>>
    where
        T: Native + Default + PartialEq + TryFrom<u16>,
    {
        let wrong_type = || Error::internal("a buffer of another type than its band");
        let width = image.tile as usize;
        let tile = T::slice_mut(&mut self.tile).ok_or_else(wrong_type)?;
        if image.differences {
            undo_differences(tile, width, add);
        }
        let cells = if part.is_whole_tile(band, image) {
            &tile[..]
        } else {
            let to = T::slice_mut(&mut self.part).ok_or_else(wrong_type)?;
            to.clear();
            // Pixels of the grid per pixel of the band, where every cell gets its own copy.
            let (each, [row, column]) = (band.repeat / part.repeat, part.first.map(|cells| cells / part.repeat));
            for row in row..row + part.shape[0] {
                let from = &tile[(row / each) as usize * width..][..width];
                let columns = column..column + part.shape[1];
                if each == 1 {
                    to.extend_from_slice(&from[columns.start as usize..columns.end as usize]);
                } else {
                    to.extend(columns.map(|column| from[(column / each) as usize]));
                }
            }
            &to[..]
        };
        // `Image::parse` has checked that the value has the type of the pixels.
        let nodata = image.nodata.and_then(|value| T::try_from(value).ok());
        // Looks at all pixels without a branch, because most tiles have none that is missing.
        let missing = nodata.filter(|nodata| cells.iter().fold(false, |found, cell| found | (cell == nodata)));
        let valid = missing.map(|nodata| {
            self.valid.clear();
            self.valid.extend(cells.iter().map(|cell| (*cell != nodata) as u8));
            Cow::Borrowed(&self.valid[..])
        });
        Ok(Column { values: T::values(cells), valid, repeat: Shape::new(&[part.repeat as u32; 2]) })
    }
}

impl Decoder for Tiles {
    fn decode(&mut self, split: &Split, bytes: &[Bytes], each: &mut dyn FnMut(&Chunk<'_>) -> Result<()>) -> Result<()> {
        let Tiles { inflater, bands, ground } = self;
        for (at, &block) in split.blocks.iter().enumerate() {
            let mut columns = Vec::with_capacity(bands.len());
            for ((band, buffers), read) in bands.iter_mut().zip(split.reads_of(at)) {
                let (object, image) = &band.images[split.item as usize];
                inflate(inflater, &bytes[read], buffers.tile.as_bytes_mut()).map_err(|e| e.at(object))?;
                let part = ground.part(band, split.item, block);
                columns.push(match image.value_type {
                    ValueType::UInt8 => buffers.column(image, band, &part, u8::wrapping_add),
                    ValueType::UInt16 => buffers.column(image, band, &part, u16::wrapping_add),
                    _ => Err(Error::internal("a band of a type that Image::parse refuses")),
                }?);
            }
            let shape = ground.grid.shape(split.item, block);
            each(&Chunk { item: split.item, block, offset: Shape::zeros(2), shape, selected: None, columns })?;
        }
        Ok(())
    }
}
