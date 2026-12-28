//! A group as a dataset: its arrays are columns of cells, its coordinates columns along one axis.

use std::sync::Arc;

use bytes::Bytes;
use nautilus_core::{
    Axis, BlockGrid, Chunk, Column, DatasetSchema, Decoder, Error, Fetch, MAX_DIMENSIONS, ReadRange, Result,
    SchemaColumn, Shape, Source, Split, Values, Varies, Wanted,
};

use crate::metadata::ArrayInfo;

/// An opened group. The items are the chunks along the first dimension.
pub struct Group {
    path: String,
    schema: DatasetSchema,
    grid: BlockGrid,
    arrays: Vec<(String, ArrayInfo)>,
}

impl std::fmt::Debug for Group {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names: Vec<_> = self.arrays.iter().map(|(name, _)| name.as_str()).collect();
        write!(
            f,
            "Group({}: {}, {:?} in chunks of {:?})",
            self.path,
            names.join(", "),
            self.arrays[0].1.shape,
            self.arrays[0].1.chunk
        )
    }
}

impl Group {
    /// Opens these arrays of a group and the coordinate array of each of their dimensions that has one.
    ///
    /// The caller names the arrays, because only a store that can list directories could find them out, and because a
    /// plan does not use most of them.
    pub fn open(fetch: &dyn Fetch, path: &str, arrays: &[String]) -> Result<Group> {
        let document = |name: &str| whole(format!("{path}/{name}/zarr.json"), 1 << 16);
        let found = fetch.read(&arrays.iter().map(|name| document(name)).collect::<Vec<_>>())?;
        let mut opened = vec![];
        for (name, text) in arrays.iter().zip(found) {
            if text.is_empty() {
                return Err(Error::invalid(format!("{path} has no array {name}")));
            }
            let info = ArrayInfo::parse(&text).map_err(|e| e.at(format!("{path}/{name}")))?;
            opened.push((name.clone(), info));
        }
        let Some((first, info)) = opened.first().cloned() else { return Err(Error::invalid("no array is read")) };
        for (name, other) in &opened {
            if (&other.shape, &other.chunk, &other.dimensions) != (&info.shape, &info.chunk, &info.dimensions) {
                return Err(Error::unsupported(format!("{path}: {name} and {first} differ in shape or chunks")));
            }
        }
        if info.shape.is_empty() || info.shape.len() > MAX_DIMENSIONS {
            return Err(Error::unsupported(format!("{path}/{first}: an array of {} dimensions", info.shape.len())));
        }
        if info.shape.iter().zip(&info.chunk).any(|(cells, chunk)| cells % chunk != 0) {
            return Err(Error::unsupported(format!("{path}/{first}: chunks that the end of the array cuts off")));
        }
        let axis = |(cells, chunk): (&u64, &u64)| Axis { starts: (0..=cells / chunk).map(|at| at * chunk).collect() };
        let grid = BlockGrid { axes: info.shape.iter().zip(&info.chunk).map(axis).collect(), item_axis: Some(0) };
        let all = (0..info.shape.len()).collect::<Vec<_>>();
        let cells = |(name, info): &(String, ArrayInfo)| SchemaColumn {
            name: name.clone(),
            data_type: info.value_type.arrow(),
            varies: Varies::Cells(all.clone()),
            values: None,
            range: None,
            missing: false,
        };
        let mut columns: Vec<_> = opened.iter().map(cells).collect();
        columns.extend(coordinates(fetch, path, &info)?);
        let schema = DatasetSchema { dimensions: info.dimensions, items: grid.axes[0].starts.len() - 1, columns };
        Ok(Group { path: path.to_string(), schema, grid, arrays: opened })
    }

    fn wanted(&self, wanted: &Wanted) -> Result<Vec<&(String, ArrayInfo)>> {
        let find = |name: &String| self.arrays.iter().find(|(array, _)| array == name);
        let missing = |name: &String| Error::invalid(format!("{} has no array {name}", self.path));
        wanted.columns.iter().map(|name| find(name).ok_or_else(|| missing(name))).collect()
    }
}

fn whole(object: String, size: u64) -> ReadRange {
    ReadRange { object: object.into(), range: None, size }
}

/// The arrays named like a dimension, with their values.
fn coordinates(fetch: &dyn Fetch, path: &str, info: &ArrayInfo) -> Result<Vec<SchemaColumn>> {
    let object = |name: &String, end: &str| whole(format!("{path}/{name}/{end}"), 1 << 16);
    let documents: Vec<_> = info.dimensions.iter().map(|name| object(name, "zarr.json")).collect();
    let chunks: Vec<_> = info.dimensions.iter().map(|name| object(name, "c/0")).collect();
    let (documents, chunks) = (fetch.read(&documents)?, fetch.read(&chunks)?);
    let mut columns = vec![];
    for (dimension, (document, chunk)) in documents.iter().zip(chunks).enumerate().filter(|(_, (d, _))| !d.is_empty()) {
        let name = &info.dimensions[dimension];
        let place = format!("{path}/{name}");
        let coordinate = ArrayInfo::parse(document).map_err(|e| e.at(&place))?;
        if coordinate.shape != [info.shape[dimension]] {
            return Err(Error::data(format!("{place} does not have the length of its dimension")));
        }
        if coordinate.chunk != coordinate.shape {
            return Err(Error::unsupported(format!("{place}: a coordinate in more than one chunk")));
        }
        let mut values = Values::zeros(coordinate.value_type, coordinate.shape[0] as usize);
        decompress(&mut decompressor()?, &chunk, &coordinate, &mut values).map_err(|e| e.at(&place))?;
        columns.push(SchemaColumn {
            name: name.clone(),
            data_type: coordinate.value_type.arrow(),
            varies: Varies::Axis(dimension),
            values: Some(values.to_arrow(None)),
            range: None,
            missing: false,
        });
    }
    Ok(columns)
}

type Decompressor = zstd::bulk::Decompressor<'static>;

fn decompressor() -> Result<Decompressor> {
    Ok(Decompressor::new()?)
}

/// One stored chunk as cells; no bytes stand for a chunk that was never written.
fn decompress(zstd: &mut Decompressor, from: &[u8], info: &ArrayInfo, to: &mut Values<'static>) -> Result<()> {
    let to = to.as_bytes_mut();
    if from.is_empty() {
        to.chunks_exact_mut(info.fill.len()).for_each(|cell| cell.copy_from_slice(&info.fill));
        return Ok(());
    }
    match zstd.decompress_to_buffer(from, to) {
        Ok(bytes) if bytes == to.len() => Ok(()),
        Ok(bytes) => Err(Error::data(format!("a chunk has {bytes} bytes in place of {}", to.len()))),
        Err(error) => Err(Error::data(format!("a chunk cannot be decompressed: {error}"))),
    }
}

impl Source for Group {
    fn schema(&self) -> &DatasetSchema {
        &self.schema
    }

    fn grid(&self) -> &BlockGrid {
        &self.grid
    }

    fn splits(&self, wanted: &Wanted) -> Result<Vec<Split>> {
        let arrays = self.wanted(wanted)?;
        let mut splits = vec![];
        for item in 0..self.schema.items as u32 {
            for block in 0..self.grid.blocks() {
                let place: Vec<_> = self.grid.place(item, block).iter().map(u32::to_string).collect();
                let cells = self.grid.shape(item, block).cells() as u64;
                let mut split = Split { item, blocks: vec![block], reads: vec![], decoded_bytes: 0 };
                for (name, info) in &arrays {
                    let bytes = cells * info.value_type.size() as u64;
                    // The size is known only to the store. This is the most that zstd makes of so many bytes.
                    let size = zstd::zstd_safe::compress_bound(bytes as usize) as u64;
                    split.reads.push(whole(format!("{}/{name}/c/{}", self.path, place.join("/")), size));
                    split.decoded_bytes += bytes;
                }
                splits.push(split);
            }
        }
        Ok(splits)
    }

    fn decoder(&self, wanted: &Wanted) -> Result<Box<dyn Decoder>> {
        let buffer = |(_, info): &(String, ArrayInfo)| {
            (info.clone(), Values::zeros(info.value_type, info.chunk.iter().product::<u64>() as usize))
        };
        let buffers = self.wanted(wanted)?.into_iter().map(buffer).collect();
        Ok(Box::new(Chunks { zstd: decompressor()?, buffers, grid: Arc::new(self.grid.clone()) }))
    }

    fn decoder_bytes(&self, wanted: &Wanted) -> u64 {
        let bytes = |info: &ArrayInfo| info.chunk.iter().product::<u64>() * info.value_type.size() as u64;
        self.arrays.iter().filter(|(name, _)| wanted.columns.contains(name)).map(|(_, info)| bytes(info)).sum()
    }
}

/// The decoder: one buffer per array, which the chunk borrows.
struct Chunks {
    zstd: Decompressor,
    buffers: Vec<(ArrayInfo, Values<'static>)>,
    grid: Arc<BlockGrid>,
}

impl Decoder for Chunks {
    fn decode(&mut self, split: &Split, bytes: &[Bytes], each: &mut dyn FnMut(&Chunk<'_>) -> Result<()>) -> Result<()> {
        for (at, &block) in split.blocks.iter().enumerate() {
            for ((info, buffer), read) in self.buffers.iter_mut().zip(split.reads_of(at)) {
                decompress(&mut self.zstd, &bytes[read], info, buffer).map_err(|e| e.at(&split.reads[read].object))?;
            }
            let shape = self.grid.shape(split.item, block);
            let columns =
                self.buffers.iter().map(|(_, buffer)| Column::dense(buffer.slice(0..buffer.len()), shape.len()));
            let columns = columns.collect();
            let offset = Shape::zeros(shape.len());
            each(&Chunk { item: split.item, block, offset, shape, selected: None, columns })?;
        }
        Ok(())
    }
}
