// Owner: package 5 (COG and fetching).
//! Reads a stack of cloud-optimized GeoTIFFs: one image per item and band.
//!
//! The headers of all images are read when the stack is opened, because the planner needs the place of every tile
//! before it can order the first split. From then on a split names byte ranges, and [`Tiles`] turns them into cells.
//!
//! A block is the ground of one tile, so no tile is ever inflated for two blocks. What this crate cannot read it refuses by name when it opens the stack.
//!
//! Built so far is what the season needs: little-endian classic TIFF, one sample per pixel of type uint8 or uint16,
//! tiles compressed with deflate and predictor 2, a window that cuts no tile, bands whose tiles cover the same ground.
//! The nodata value of a file is not looked at yet, so its cells arrive as values and not as missing.

mod tiff;

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, RecordBatch};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use bytes::Bytes;
use nautilus_core::plan::Window;
use nautilus_core::{
    Axis, BlockGrid, Chunk, Column, DatasetSchema, Decoder, Error, Fetch, ReadRange, Result, SchemaColumn, Shape,
    Source, Split, Values, Varies, Wanted,
};

use tiff::{Image, inflate, undo_differences};

/// Enough for the header and the tile index of an image of 10,980 x 10,980 pixels in tiles of 512.
const HEADER_BYTES: u64 = 65_536;

/// An opened stack of images.
pub struct Stack {
    schema: DatasetSchema,
    grid: BlockGrid,
    window: Window,
    bands: Vec<Band>,
}

struct Band {
    name: String,
    /// Pixels of the grid per pixel of this band, along both dimensions.
    repeat: u64,
    /// One per item.
    images: Vec<(Arc<str>, Image)>,
}

impl std::fmt::Debug for Stack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let bands: Vec<_> = self.bands.iter().map(|b| format!("{} x{}", b.name, b.repeat)).collect();
        write!(
            f,
            "Stack({} images of {}, {:?}, blocks {:?})",
            self.schema.items,
            bands.join(", "),
            self.window,
            self.grid.places()
        )
    }
}

impl Stack {
    /// Reads the headers of all images. `items` has a row per item; `bands` are its columns that hold addresses, and
    /// the others become columns that vary by item. `window` counts pixels of the band `align_to`.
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
                Ok((object, image))
            };
            parsed.push(addresses.into_iter().map(image).collect::<Result<Vec<_>>>()?);
        }
        let at = bands.iter().position(|band| band == align_to);
        let at = at.ok_or_else(|| Error::invalid(format!("align_to: there is no band {align_to}")))?;
        let Some((_, first)) = parsed[at].first() else { return Err(Error::invalid("there are no items")) };
        let (width, tile) = (first.width, first.tile);
        let mut stack = Stack {
            schema: DatasetSchema {
                dimensions: vec!["y".into(), "x".into()],
                items: items.num_rows(),
                columns: vec![],
            },
            grid: BlockGrid { axes: vec![blocks(window.height, tile), blocks(window.width, tile)], item_axis: None },
            window,
            bands: vec![],
        };
        for (field, values) in items.schema().fields().iter().zip(items.columns()) {
            if !bands.contains(field.name()) {
                stack.add_column(field.name(), field.data_type().clone(), Varies::Item, Some(values.clone()));
            }
        }
        for (name, images) in bands.iter().zip(parsed) {
            let repeat = width / images[0].1.width.max(1);
            for (object, image) in &images {
                let same_ground = image.width * repeat == width && image.tile * repeat == tile;
                if !same_ground || image.value_type != images[0].1.value_type {
                    return Err(Error::unsupported(format!(
                        "{object}: {} pixels in tiles of {} beside {align_to} with {width} in tiles of {tile}",
                        image.width, image.tile
                    )));
                }
                let in_image =
                    window.row + window.height <= image.height * repeat && window.column + window.width <= width;
                if !in_image {
                    return Err(Error::invalid(format!("{object}: the window goes beyond the image")));
                }
            }
            let data_type = images[0].1.value_type.arrow();
            stack.add_column(name, data_type, Varies::Cells(vec![0, 1]), None);
            stack.bands.push(Band { name: name.clone(), repeat, images });
        }
        if [window.row, window.column, window.height, window.width].iter().any(|n| n % tile != 0) {
            return Err(Error::unsupported(format!("a window that cuts tiles of {tile} pixels")));
        }
        Ok(stack)
    }

    fn add_column(&mut self, name: &str, data_type: DataType, varies: Varies, values: Option<ArrayRef>) {
        self.schema.columns.push(SchemaColumn {
            name: name.into(),
            data_type,
            varies,
            values,
            range: None,
            missing: false,
        });
    }

    fn wanted(&self, wanted: &Wanted) -> Result<Vec<&Band>> {
        let find = |name: &String| self.bands.iter().find(|band| band.name == *name);
        let missing = |name: &String| Error::invalid(format!("there is no band {name}"));
        wanted.columns.iter().map(|name| find(name).ok_or_else(|| missing(name))).collect()
    }
}

/// The blocks of a window that begins and ends at the edge of a tile.
fn blocks(cells: u64, tile: u64) -> Axis {
    Axis { starts: (0..=cells.div_ceil(tile)).map(|at| (at * tile).min(cells)).collect() }
}

impl Source for Stack {
    fn schema(&self) -> &DatasetSchema {
        &self.schema
    }

    fn grid(&self) -> &BlockGrid {
        &self.grid
    }

    fn splits(&self, wanted: &Wanted) -> Result<Vec<Split>> {
        let bands = self.wanted(wanted)?;
        let mut splits = vec![];
        for item in 0..self.schema.items {
            for block in 0..self.grid.blocks() {
                let origin = self.grid.origin(item as u32, block);
                let (row, column) = (self.window.row + origin[0], self.window.column + origin[1]);
                let mut split = Split { item: item as u32, blocks: vec![block], reads: vec![], decoded_bytes: 0 };
                for band in &bands {
                    let (object, image) = &band.images[item];
                    let range = image.tile_at(row / band.repeat, column / band.repeat).map_err(|e| e.at(object))?;
                    split.reads.push(ReadRange::part(object.clone(), range));
                    split.decoded_bytes += image.tile * image.tile * image.value_type.size() as u64;
                }
                splits.push(split);
            }
        }
        Ok(splits)
    }

    fn decoder(&self, wanted: &Wanted) -> Result<Box<dyn Decoder>> {
        let buffer = |band: &&Band| {
            let image = &band.images[0].1;
            let cells = (image.tile * image.tile) as usize;
            let values = Values::zeros(image.value_type, cells);
            let repeat = Shape::new(&[band.repeat as u32; 2]);
            Buffer { values, width: image.tile as usize, repeat }
        };
        Ok(Box::new(Tiles {
            inflater: libdeflater::Decompressor::new(),
            buffers: self.wanted(wanted)?.iter().map(buffer).collect(),
            grid: self.grid.clone(),
        }))
    }

    fn decoder_bytes(&self, wanted: &Wanted) -> u64 {
        let bytes = |band: &Band| band.images.first().map_or(0, |(_, i)| i.tile * i.tile * i.value_type.size() as u64);
        self.bands.iter().filter(|band| wanted.columns.contains(&band.name)).map(bytes).sum()
    }
}

/// The decoder: one buffer per band, which every tile is inflated into and which the chunk borrows.
struct Tiles {
    inflater: libdeflater::Decompressor,
    buffers: Vec<Buffer>,
    grid: BlockGrid,
}

struct Buffer {
    values: Values<'static>,
    /// Pixels in a row of a tile.
    width: usize,
    repeat: Shape,
}

impl Decoder for Tiles {
    fn decode(&mut self, split: &Split, bytes: &[Bytes], each: &mut dyn FnMut(&Chunk<'_>) -> Result<()>) -> Result<()> {
        for (at, &block) in split.blocks.iter().enumerate() {
            for (buffer, read) in self.buffers.iter_mut().zip(split.reads_of(at)) {
                let bytes = &bytes[read];
                let done = inflate(&mut self.inflater, bytes, buffer.values.as_bytes_mut());
                done.map_err(|e| e.at(&split.reads[read].object))?;
                match &mut buffer.values {
                    Values::UInt8(cells) => undo_differences(cells.to_mut(), buffer.width, u8::wrapping_add),
                    Values::UInt16(cells) => undo_differences(cells.to_mut(), buffer.width, u16::wrapping_add),
                    _ => return Err(Error::internal("a band of a type that Image::parse refuses")),
                }
            }
            let columns = self.buffers.iter().map(|buffer| Column {
                values: buffer.values.slice(0..buffer.values.len()),
                valid: None,
                repeat: buffer.repeat,
            });
            let shape = self.grid.shape(split.item, block);
            let columns = columns.collect();
            each(&Chunk { item: split.item, block, offset: Shape::zeros(2), shape, selected: None, columns })?;
        }
        Ok(())
    }
}
