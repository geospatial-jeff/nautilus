// Owner: package 5 (GeoTIFF and fetching).
//! Reads GeoTIFFs that show the same ground as one dataset: an item is a row of a table of addresses, and a band is
//! one sample of the images that one column of the table names.
//!
//! `async-tiff` parses the headers and decodes the tiles. What is here is what it leaves open: which images fit
//! together, which bytes a part of the ground needs, and which pixels of a tile go where.
//!
//! Opening a stack reads the headers of the first item alone. They give the types of the bands and the blocks, which is
//! all that is needed to divide the items. The headers of an item are read when it is loaded, and what they say is
//! compared with the first item there. From then on a split of the item names byte ranges, and a decoder turns them into
//! cells.
//!
//! **A block is the smallest ground that is made of whole tiles in every image of the first item**, clipped to the
//! window. Archives cut all images of a band alike, so a tile is read and decoded for one block only. An image of
//! another item that has other tiles is read correctly, but some of its tiles then more than once. Where all images have
//! the same tiles, a block is one of them. Of images in strips it is several strips, because a strip can be a single row.
//!
//! What must hold here:
//!
//! - A pixel arrives as missing exactly if it has the nodata value of its file or the one that the plan gives for the
//!   band. [`Column::valid`] is `None` for a block without missing pixels.
//! - What this crate cannot read it refuses by name when it opens the stack: a mask that is stored as an image beside
//!   the pixels, a compression or a type that `async-tiff` cannot decode, and images that do not fit together.
//! - A window is counted in pixels, so images that lie at different places are refused: their pixels would be taken for
//!   the same ground. An image that does not say where it lies is taken to lie where the others do. If the first item
//!   does not say it, each process compares only the images that it loads.
//! - A mask in a file of its own (`x.tif.msk`) is not looked for, and `read_geotiff` in Python has to say so.

mod header;
mod image;
mod write;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use arrow::array::{Array, AsArray, RecordBatch};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use async_tiff::TypedArray;
use bytes::Bytes;
use nautilus_core::plan::{ImageBand, Window};
use nautilus_core::{
    Axis, BlockGrid, BlockId, Chunk, Column, DatasetSchema, Decoder, Error, Fetch, ReadRange, Result, SchemaColumn,
    Shape, Source, SpatialRef, Split, ValueType, Values, Varies, Wanted,
};

use image::{Decoders, Image, Place};

pub use header::FIRST_BYTES;
pub use write::GeoTiffWriter;

/// The fewest cells of a block of images in strips, if the images have as many.
const STRIPED_CELLS: u64 = 1 << 18;

/// The most cells of a block, and the most pixels of a tile. Tiles whose sides have no small common multiple would make
/// larger blocks, and a damaged header can name any size.
const MOST_CELLS: u64 = 1 << 26;

/// The most bytes of pixels in a part of [`Source::outline`]. A part goes to one process as a whole.
const PART_BYTES: u64 = 64 << 20;

/// An opened stack of images.
pub struct Stack {
    schema: DatasetSchema,
    /// By the column of the items that names them, the address of each item.
    addresses: BTreeMap<String, Vec<Arc<str>>>,
    /// Those whose headers have been read, by address.
    images: BTreeMap<Arc<str>, Arc<Image>>,
    /// The first image that said where it lies, and the pixels of the finest band per pixel of it.
    known: Option<(Arc<Image>, Place, [u64; 2])>,
    /// Rows and columns of the finest band.
    size: [u64; 2],
    ground: Arc<Ground>,
}

/// The images and where their blocks lie. Lengths are rows and columns of pixels of the finest band.
struct Ground {
    grid: BlockGrid,
    window: Window,
    /// A block that the window does not cut.
    block: [u64; 2],
    bands: Vec<Band>,
}

struct Band {
    name: String,
    /// The column of the items with its images, by which bands know that they share them.
    column: String,
    /// Counted from 0.
    sample: u16,
    /// Pixels of the finest band per pixel of this one.
    repeat: [u64; 2],
    value_type: ValueType,
    /// The image of the first item, which those of all others must match.
    first: Arc<Image>,
    /// The value that the plan declares to be missing.
    given: Option<Values<'static>>,
    /// One per item, or `None` for an item that is not open.
    opened: Vec<Option<Opened>>,
}

/// The image of a band for one item.
struct Opened {
    image: Arc<Image>,
    /// The values that mark a missing pixel.
    missing: Values<'static>,
}

impl Band {
    fn opened(&self, item: u32) -> Result<&Opened> {
        let opened = self.opened.get(item as usize).and_then(Option::as_ref);
        opened.ok_or_else(|| Error::internal(format!("item {item} of {} was not opened", self.name)))
    }
}

/// The pixels of a band that a block gets.
struct Part {
    /// How many cells of the block one value covers. 1 x 1 also for a coarser band if the block begins or ends inside
    /// one of its pixels: then every cell gets a copy of its own.
    repeat: [u64; 2],
    /// Rows and columns of values.
    shape: [u64; 2],
    /// The first cell of the block in the image, in pixels of the finest band.
    first: [u64; 2],
    /// Pixels of the finest band per pixel of the band.
    pixel: [u64; 2],
}

impl Part {
    fn values(&self) -> usize {
        (self.shape[0] * self.shape[1]) as usize
    }

    /// Along one side, the pixel of the image that the value at `at` is from.
    fn pixel_of(&self, side: usize, at: u64) -> u64 {
        (self.first[side] + at * self.repeat[side]) / self.pixel[side]
    }

    /// Along one side, the values that are from the pixels `from..to` of the image.
    fn values_of(&self, side: usize, from: u64, to: u64) -> std::ops::Range<u64> {
        let value =
            |pixel: u64| (pixel * self.pixel[side]).saturating_sub(self.first[side]).div_ceil(self.repeat[side]);
        value(from).min(self.shape[side])..value(to).min(self.shape[side])
    }
}

/// One tile that a block needs, and the bands that get pixels from it.
struct Needed<'a> {
    image: &'a Arc<Image>,
    plane: usize,
    /// Row and column among the tiles of the image.
    tile: [u64; 2],
    /// Places in the wanted bands, each with the place of its sample in a pixel of the plane.
    bands: Vec<(usize, usize)>,
}

impl Ground {
    fn part(&self, band: &Band, item: u32, block: BlockId) -> Part {
        let (origin, shape) = (self.grid.origin(item, block), self.grid.shape(item, block));
        let first = [self.window.row + origin[0], self.window.column + origin[1]];
        let shape = [shape[0] as u64, shape[1] as u64];
        let is_whole = (0..2).all(|side| [first[side], shape[side]].iter().all(|cells| cells % band.repeat[side] == 0));
        let repeat = if is_whole { band.repeat } else { [1, 1] };
        Part { repeat, shape: [shape[0] / repeat[0], shape[1] / repeat[1]], first, pixel: band.repeat }
    }

    /// The tiles that a block needs for `bands`, in the order of its reads: each once, however many bands are in it.
    fn needed(&self, bands: &[usize], item: u32, block: BlockId) -> Result<Vec<Needed<'_>>> {
        // What is stored together: the bands by their images and the plane.
        let mut stored: BTreeMap<(&str, usize), Vec<(usize, usize)>> = BTreeMap::new();
        for (place, &band) in bands.iter().enumerate() {
            let band = &self.bands[band];
            let (plane, sample) = band.opened(item)?.image.plane_of(band.sample);
            stored.entry((&band.column, plane)).or_default().push((place, sample));
        }
        let mut needed = vec![];
        for ((_, plane), of) in stored {
            let band = &self.bands[bands[of[0].0]];
            let (image, part) = (&band.opened(item)?.image, self.part(band, item, block));
            let tiles = |side: usize| {
                let last = part.pixel_of(side, part.shape[side] - 1);
                part.pixel_of(side, 0) / image.tile[side]..=last / image.tile[side]
            };
            for row in tiles(0) {
                needed.extend(tiles(1).map(|column| Needed { image, plane, tile: [row, column], bands: of.clone() }));
            }
        }
        Ok(needed)
    }

    /// The bytes that the pixels of a block take in these bands before they are compressed, at most.
    fn pixel_bytes(&self, bands: &[usize], block: BlockId) -> u64 {
        let of_band = |&band: &usize| {
            let band = &self.bands[band];
            (self.part(band, 0, block).values() * band.value_type.size()) as u64
        };
        bands.iter().map(of_band).sum()
    }

    /// The places of the wanted bands.
    fn wanted(&self, wanted: &Wanted) -> Result<Vec<usize>> {
        let find = |name: &String| self.bands.iter().position(|band| band.name == *name);
        let missing = |name: &String| Error::invalid(format!("there is no band {name}"));
        wanted.columns.iter().map(|name| find(name).ok_or_else(|| missing(name))).collect()
    }
}

impl std::fmt::Debug for Stack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Ground { grid, window, bands, .. } = &*self.ground;
        let band = |band: &Band| match band.repeat {
            [rows, columns] if rows == columns => format!("{} x{rows}", band.name),
            [rows, columns] => format!("{} x{rows}x{columns}", band.name),
        };
        let bands: Vec<_> = bands.iter().map(band).collect();
        write!(f, "Stack({} items of {}, {window:?}, blocks {:?})", self.schema.items, bands.join(", "), grid.places())
    }
}

impl Stack {
    /// Reads the headers of the first item. `items` has a row per item. Its columns that no band takes its images from
    /// become columns that vary by item. `window` counts pixels of the finest band from the corner of the images;
    /// `None` reads the full extent of the finest band.
    pub fn open(fetch: &dyn Fetch, items: &RecordBatch, bands: &[ImageBand], window: Option<Window>) -> Result<Stack> {
        if items.num_rows() == 0 || bands.is_empty() {
            return Err(Error::invalid("there are no images"));
        }
        let addresses = addresses(items, bands)?;
        let images = read_images(fetch, addresses.values().map(|of_column| &of_column[0]))?;
        let of_band = |band: &ImageBand| &images[&addresses[&band.image][0]];
        let all = || bands.iter().map(of_band);
        let finest = all().rev().max_by_key(|image| image.size[0] * image.size[1]);
        let finest = finest.ok_or_else(|| Error::invalid("there are no images"))?;
        let size = finest.size;
        let window = window.unwrap_or(Window { row: 0, column: 0, height: size[0], width: size[1] });
        check_window(&window, size).map_err(|e| e.at(&finest.object))?;

        let mut block = [1, 1];
        let mut found = vec![];
        for band in bands {
            let image = of_band(band);
            if band.sample == 0 {
                return Err(no_sample(image, &band.name, 0));
            }
            let repeat = repeat(image, size, &finest.object)?;
            block = [0, 1].map(|side| common(block[side], image.tile[side] * repeat[side]));
            found.push(Band {
                name: band.name.clone(),
                column: band.image.clone(),
                sample: band.sample - 1,
                repeat,
                value_type: image.value_type,
                first: image.clone(),
                given: band.missing.and_then(|value| image.value_type.cell(value.into())),
                opened: (0..items.num_rows()).map(|_| None).collect(),
            });
        }
        if all().any(|image| image.is_striped) {
            let strips = (STRIPED_CELLS / (block[0].saturating_mul(block[1])).max(1)).max(1);
            block[0] = block[0].saturating_mul(strips);
        }
        // A block beyond the image has no cells there.
        let cells = block[0].min(size[0]).saturating_mul(block[1].min(size[1]));
        if cells > MOST_CELLS {
            let tiles: BTreeSet<_> = all().map(|image| image.tile).collect();
            let what = format!("images with tiles of {tiles:?} pixels, which line up only every {block:?} pixels");
            return Err(Error::unsupported(what));
        }

        let axes = vec![blocks(window.row, window.height, block[0]), blocks(window.column, window.width, block[1])];
        let grid = BlockGrid { axes, item_axis: None };
        let holds_images = |name: &String| bands.iter().any(|band| band.image == *name);
        let of_item = items
            .schema()
            .fields()
            .iter()
            .zip(items.columns())
            .filter(|(field, _)| !holds_images(field.name()))
            .map(|(field, values)| SchemaColumn {
                name: field.name().clone(),
                data_type: field.data_type().clone(),
                varies: Varies::Item(values.clone()),
                range: None,
                missing: values.null_count() > 0,
            })
            .collect::<Vec<_>>();
        let of_cells = found.iter().map(|band| SchemaColumn {
            name: band.name.clone(),
            data_type: band.value_type.arrow(),
            varies: Varies::Cells,
            range: None,
            // An image that is not open yet may have a nodata value.
            missing: true,
        });
        let columns = of_item.into_iter().chain(of_cells).collect();
        let mut stack = Stack {
            schema: DatasetSchema { dimensions: vec!["y".into(), "x".into()], items: items.num_rows(), columns },
            addresses,
            images,
            known: None,
            size,
            ground: Arc::new(Ground { grid, window, block, bands: found }),
        };
        stack.fit(&[0])?;
        Ok(stack)
    }

    /// Opens items whose headers have been read, if their images fit those of the first item.
    fn fit(&mut self, items: &[u32]) -> Result<()> {
        let Stack { addresses, images, known, size, ground, .. } = self;
        let ground = Arc::get_mut(ground).ok_or_else(|| Error::internal("a stack with a decoder opens no item"))?;
        for &item in items {
            for band in &mut ground.bands {
                let image = &images[&addresses[&band.column][item as usize]];
                let (object, first) = (&image.object, &band.first);
                if image.size != first.size {
                    return Err(differs(image, first));
                }
                if band.sample >= image.samples {
                    return Err(no_sample(image, &band.name, band.sample + 1));
                }
                if image.value_type != first.value_type {
                    let (found, expected) = (image.value_type.name(), first.value_type.name());
                    let what = format!("{object}: {found} pixels beside {expected} in {}", first.object);
                    return Err(Error::unsupported(what));
                }
                if let Some(place) = image.place {
                    let (first, there, there_repeat) = known.get_or_insert((image.clone(), place, band.repeat));
                    if !there.is_that_of(*there_repeat, &place, band.repeat, *size) {
                        return Err(Error::unsupported(format!(
                            "{object} begins at {place}, and {} at {there}; a window is counted in pixels, so all \
                             images must show the same ground: give the items of each place a read_geotiff and a run of \
                             their own",
                            first.object
                        )));
                    }
                }
                let of_file = image.nodata.as_ref().map(|text| image::nodata(text, image.value_type));
                let of_file = of_file.transpose().map_err(|e| e.at(object))?.flatten();
                let mut missing = Values::with_capacity(image.value_type, 2);
                of_file.iter().chain(&band.given).for_each(|value| missing.extend(value));
                band.opened[item as usize] = Some(Opened { image: image.clone(), missing });
            }
        }
        Ok(())
    }

    /// Rows and columns of a block that the window does not cut, in pixels of the finest band. The corners of such blocks
    /// lie at multiples of it, counted from the corner of the images.
    pub fn block(&self) -> [u64; 2] {
        self.ground.block
    }

    /// The resolved pixel window on the finest band's grid.
    pub fn window(&self) -> Window {
        self.ground.window
    }
}

/// The addresses of the images that the bands name, by the column of the items that has them.
fn addresses(items: &RecordBatch, bands: &[ImageBand]) -> Result<BTreeMap<String, Vec<Arc<str>>>> {
    let mut addresses: BTreeMap<String, Vec<Arc<str>>> = BTreeMap::new();
    for ImageBand { image, .. } in bands {
        if addresses.contains_key(image) {
            continue;
        }
        let column = items.column_by_name(image);
        let column = column.ok_or_else(|| Error::invalid(format!("the items have no column {image}")))?;
        if column.null_count() > 0 {
            return Err(Error::unsupported(format!("items without an address in {image}")));
        }
        let text = cast(column, &DataType::Utf8).map_err(|e| Error::invalid(format!("{image}: {e}")))?;
        addresses.insert(image.clone(), text.as_string::<i32>().iter().flatten().map(Arc::from).collect());
    }
    Ok(addresses)
}

/// Reads the headers of these images, each once.
fn read_images<'a>(
    fetch: &dyn Fetch,
    objects: impl Iterator<Item = &'a Arc<str>>,
) -> Result<BTreeMap<Arc<str>, Arc<Image>>> {
    let objects: Vec<_> = objects.cloned().collect::<BTreeSet<_>>().into_iter().collect();
    let read = header::read_all(fetch, &objects, async |object, file| Image::read(object, file).await.map(Arc::new))?;
    Ok(objects.into_iter().zip(read).collect())
}

fn no_sample(image: &Image, band: &str, sample: u16) -> Error {
    let (object, samples) = (&image.object, image.samples);
    Error::invalid(format!("{object}: {band} is sample {sample}, and a pixel has {samples}"))
}

fn differs(image: &Image, first: &Image) -> Error {
    let ([height, width], [rows, columns]) = (image.size, first.size);
    let (object, beside) = (&image.object, &first.object);
    Error::unsupported(format!("{object}: {height} x {width} pixels beside {rows} x {columns} in {beside}"))
}

/// How many pixels of the finest images, which have `size`, one pixel of an image is long.
fn repeat(image: &Image, size: [u64; 2], finest: &str) -> Result<[u64; 2]> {
    let repeat = [0, 1].map(|side| size[side].div_ceil(image.size[side]).max(1));
    // The last pixel of a coarser image may reach beyond the finest one.
    if (0..2).any(|side| size[side].div_ceil(repeat[side]) != image.size[side]) {
        let ([height, width], [rows, columns], object) = (image.size, size, &image.object);
        return Err(Error::unsupported(format!(
            "{object}: {height} x {width} pixels beside {rows} x {columns} in {finest}; a pixel must be a whole number of \
             times as large as one of the finest band"
        )));
    }
    Ok(repeat)
}

/// The least common multiple.
fn common(one: u64, two: u64) -> u64 {
    let (mut divisor, mut rest) = (one, two);
    while rest != 0 {
        (divisor, rest) = (rest, divisor % rest);
    }
    (one / divisor).saturating_mul(two)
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

/// Divides the pixels from `first` on, `cells` of them, at the multiples of `block`.
fn blocks(first: u64, cells: u64, block: u64) -> Axis {
    let borders = (first / block + 1..).map(|at| at * block - first).take_while(|&at| at < cells);
    Axis { starts: std::iter::once(0).chain(borders).chain([cells]).collect() }
}

impl Source for Stack {
    fn schema(&self) -> &DatasetSchema {
        &self.schema
    }

    fn grid(&self) -> &BlockGrid {
        &self.ground.grid
    }

    fn spatial_ref(&self) -> Option<SpatialRef> {
        let (_, place, repeat) = self.known.as_ref()?;
        let window = self.ground.window;
        let [c, f] = place.at([window.row as f64, window.column as f64], *repeat);
        let a = place.steps[0][0] / repeat[1] as f64;
        let d = place.steps[0][1] / repeat[1] as f64;
        let b = place.steps[1][0] / repeat[0] as f64;
        let e = place.steps[1][1] / repeat[0] as f64;
        Some(SpatialRef { epsg: place.system, transform: [a, b, c, d, e, f] })
    }

    /// The estimate is the size of the pixels: how well they are compressed is not known before the headers are read,
    /// and is about the same for all images of a band.
    fn outline(&self, wanted: &Wanted) -> Result<Vec<Split>> {
        let bands = self.ground.wanted(wanted)?;
        let bytes: Vec<_> = (0..self.grid().blocks()).map(|block| self.ground.pixel_bytes(&bands, block)).collect();
        let columns = self.grid().places()[1];
        let mut parts: Vec<Split> = vec![];
        for item in 0..self.schema.items as u32 {
            for (block, &bytes) in bytes.iter().enumerate() {
                let block = block as BlockId;
                match parts.last_mut() {
                    // The tiles of a row lie next to each other in the file.
                    Some(part) if !block.is_multiple_of(columns) && part.decoded_bytes + bytes <= PART_BYTES => {
                        part.blocks.push(block);
                        part.decoded_bytes += bytes;
                    }
                    _ => parts.push(Split { item, blocks: vec![block], reads: vec![], decoded_bytes: bytes }),
                }
            }
        }
        Ok(parts)
    }

    fn load(&mut self, fetch: &dyn Fetch, items: &[u32]) -> Result<()> {
        let is_open = |item: u32| self.ground.bands.iter().all(|band| band.opened(item).is_ok());
        let items: Vec<u32> = items.iter().copied().filter(|&item| !is_open(item)).collect();
        let named = items.iter().flat_map(|&item| self.addresses.values().map(move |of| &of[item as usize]));
        let read = read_images(fetch, named.filter(|object| !self.images.contains_key(*object)))?;
        self.images.extend(read);
        self.fit(&items)
    }

    fn splits(&self, wanted: &Wanted, parts: &[Split]) -> Result<Vec<Split>> {
        let bands = self.ground.wanted(wanted)?;
        let mut splits = vec![];
        for (item, &block) in parts.iter().flat_map(|part| part.blocks.iter().map(|block| (part.item, block))) {
            let read = |needed: Needed<'_>| {
                let range = needed.image.range(needed.plane, needed.tile)?;
                Ok(ReadRange::part(needed.image.object.clone(), range))
            };
            let reads = self.ground.needed(&bands, item, block)?.into_iter().map(read).collect::<Result<_>>()?;
            let decoded_bytes = self.ground.pixel_bytes(&bands, block);
            splits.push(Split { item, blocks: vec![block], reads, decoded_bytes });
        }
        Ok(splits)
    }

    fn decoder(&self, wanted: &Wanted) -> Result<Box<dyn Decoder>> {
        let bands = self.ground.wanted(wanted)?;
        let empty = |&band: &usize| Values::with_capacity(self.ground.bands[band].value_type, 0);
        Ok(Box::new(Tiles {
            decoders: Decoders::new(),
            values: bands.iter().map(empty).collect(),
            valid: bands.iter().map(|_| vec![]).collect(),
            bands,
            ground: self.ground.clone(),
        }))
    }

    fn decoder_bytes(&self, wanted: &Wanted) -> u64 {
        let bands = || self.ground.bands.iter().filter(|band| wanted.columns.contains(&band.name));
        let blocks = 0..self.grid().blocks();
        let of_block = |band: &Band| {
            let values = blocks.clone().map(|block| self.ground.part(band, 0, block).values()).max().unwrap_or(0);
            let has_mask = band.opened.iter().flatten().any(|opened| !opened.missing.is_empty());
            (values * (band.value_type.size() + has_mask as usize)) as u64
        };
        // One tile at a time, and some decoders of `async-tiff` make a second copy of it.
        let opened = bands().flat_map(|band| band.opened.iter().flatten());
        let tile = opened.map(|opened| 2 * opened.image.tile_bytes()).max();
        bands().map(of_block).sum::<u64>() + tile.unwrap_or(0)
    }

    fn preferred_chunk_shape(&self) -> Option<Vec<u64>> {
        let win = self.ground.window;
        let block = self.ground.block;
        (!win.row.is_multiple_of(block[0]) || !win.column.is_multiple_of(block[1])).then(|| vec![block[0], block[1]])
    }
}

/// The decoder. It puts the pixels of each tile into the buffers of the bands, from which the chunk borrows.
struct Tiles {
    decoders: Decoders,
    ground: Arc<Ground>,
    /// Those that are wanted, in their order. The buffers have one entry for each.
    bands: Vec<usize>,
    values: Vec<Values<'static>>,
    valid: Vec<Vec<u8>>,
}

impl Decoder for Tiles {
    fn decode(
        &mut self,
        split: &Split,
        index: usize,
        bytes: &[Bytes],
        each: &mut dyn FnMut(&Chunk<'_>) -> Result<()>,
    ) -> Result<()> {
        let Tiles { decoders, ground, bands, values, valid } = self;
        let (item, block) = (split.item, split.blocks[index]);
        let parts: Vec<_> = bands.iter().map(|&band| ground.part(&ground.bands[band], item, block)).collect();
        for (values, part) in values.iter_mut().zip(&parts) {
            // Every value is written below, so what a block before it has left needs no zeros.
            if values.len() != part.values() {
                *values = Values::zeros(values.value_type(), part.values());
            }
        }
        for (needed, bytes) in ground.needed(bands, item, block)?.iter().zip(bytes) {
            let Needed { image, plane, tile, bands: of } = needed;
            // The index has no bytes for a tile that was never written. One whose bytes are not in the file is damaged.
            let decoded = match image.range(*plane, *tile)?.is_empty() {
                true => None,
                false => Some(image.decode(decoders, *plane, *tile, bytes).map_err(|e| e.at(&image.object))?),
            };
            for &(band, sample) in of {
                let from = From { image, tile: *tile, sample, part: &parts[band] };
                match &decoded {
                    Some(decoded) => from.copy(decoded, &mut values[band])?,
                    None => from.fill(&mut values[band])?,
                }
            }
        }
        let mut columns = Vec::with_capacity(bands.len());
        for (((&band, part), values), valid) in bands.iter().zip(&parts).zip(&*values).zip(valid) {
            let missing = &ground.bands[band].opened(item)?.missing;
            valid.resize(if missing.is_empty() { 0 } else { values.len() }, 1);
            let has_missing = !missing.is_empty() && values.mark_missing(missing, valid);
            columns.push(Column {
                values: values.slice(0..values.len()),
                valid: has_missing.then(|| Cow::Borrowed(&valid[..])),
                repeat: Shape::new(&part.repeat.map(|cells| cells as u32)),
            });
        }
        let shape = ground.grid.shape(item, block);
        each(&Chunk { item, block, offset: Shape::zeros(2), shape, selected: None, columns, extra: vec![] })
    }
}

/// Where the pixels of a tile go in the values of a block.
struct From<'a> {
    image: &'a Image,
    tile: [u64; 2],
    /// The place of the sample in a pixel.
    sample: usize,
    part: &'a Part,
}

impl From<'_> {
    /// Calls `each` with every row of values that this tile has pixels of: the range of the values, and the first of
    /// its columns.
    fn rows(&self, mut each: impl FnMut(u64, std::ops::Range<usize>, u64)) {
        let [rows, columns] = [0, 1].map(|side| {
            let first = self.tile[side] * self.image.tile[side];
            self.part.values_of(side, first, first + self.image.tile[side])
        });
        let width = self.part.shape[1];
        for row in rows {
            each(row, (row * width + columns.start) as usize..(row * width + columns.end) as usize, columns.start);
        }
    }

    fn copy(&self, tile: &TypedArray, to: &mut Values<'static>) -> Result<()> {
        macro_rules! copy {
            ($($variant:ident),*) => {
                match (tile, to) {
                    (TypedArray::Bool(from), Values::Bool(to)) => self.pixels(from, to.to_mut(), |&bit| bit as u8),
                    $((TypedArray::$variant(from), Values::$variant(to)) => self.pixels(from, to.to_mut(), |&v| v),)*
                    _ => return Err(Error::internal("a tile of another type than its band")),
                }
            };
        }
        copy!(Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Float32, Float64);
        Ok(())
    }

    fn pixels<S, T: Copy>(&self, from: &[S], to: &mut [T], value: impl Fn(&S) -> T) {
        let (part, samples) = (self.part, self.image.samples_of_plane());
        let [top, left] = [0, 1].map(|side| self.tile[side] * self.image.tile[side]);
        let is_plain = samples == 1 && part.pixel[1] == part.repeat[1];
        self.rows(|row, values, first| {
            let from = &from[((part.pixel_of(0, row) - top) * self.image.tile[1]) as usize * samples..];
            let to = &mut to[values];
            if is_plain {
                let from = &from[(part.pixel_of(1, first) - left) as usize..][..to.len()];
                to.iter_mut().zip(from).for_each(|(to, from)| *to = value(from));
            } else {
                for (to, column) in to.iter_mut().zip(first..) {
                    *to = value(&from[(part.pixel_of(1, column) - left) as usize * samples + self.sample]);
                }
            }
        });
    }

    /// The pixels of a tile that was never written have the nodata value of the file, or 0 if it has none.
    fn fill(&self, to: &mut Values<'static>) -> Result<()> {
        let value_type = to.value_type();
        let nodata = self.image.nodata.as_ref().map(|text| image::nodata(text, value_type)).transpose()?.flatten();
        let cell = nodata.unwrap_or_else(|| Values::zeros(value_type, 1));
        let (cell, bytes) = (cell.as_bytes(), to.as_bytes_mut());
        self.rows(|_, values, _| {
            let of_row = &mut bytes[values.start * cell.len()..values.end * cell.len()];
            of_row.chunks_exact_mut(cell.len()).for_each(|to| to.copy_from_slice(cell));
        });
        Ok(())
    }
}
