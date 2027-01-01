//! A group as a dataset: its arrays are columns of cells, its coordinates columns along one axis.

use std::borrow::Cow;
use std::sync::Arc;

use bytes::Bytes;
use nautilus_core::plan::Literal;
use nautilus_core::{
    Axis, BlockGrid, Chunk, Column, DatasetSchema, Decoder, Error, Fetch, MAX_DIMENSIONS, ReadRange, Result,
    SchemaColumn, Shape, Source, Split, ValueType, Values, Varies, Wanted,
};
use serde_json::Value;

use crate::metadata::{self, ArrayInfo};

/// An opened group. The items are the chunks along the first dimension.
///
/// A column has the values that are stored: a time that an attribute gives as `days since 2020-01-01` is a number of
/// days.
pub struct Group {
    path: String,
    schema: DatasetSchema,
    grid: BlockGrid,
    /// Those whose cells are columns.
    arrays: Vec<(String, ArrayInfo)>,
    names: Vec<String>,
}

impl std::fmt::Debug for Group {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names: Vec<_> = self.arrays.iter().map(|(name, _)| name.as_str()).collect();
        let chunk = |axis: &Axis| axis.starts.get(1).copied().unwrap_or(0);
        let chunk: Vec<_> = self.grid.axes.iter().map(chunk).collect();
        write!(f, "Group({}: {}, {:?} in chunks of {chunk:?})", self.path, names.join(", "), self.grid.window())
    }
}

/// An array of a group before it is known whether it is used: its name and its `zarr.json`.
type Member = (String, Value);

/// An array whose shape is known: the name, the shape, the names of the dimensions and the document.
struct Known<'a> {
    name: &'a str,
    shape: Vec<u64>,
    dimensions: Vec<String>,
    document: &'a Value,
}

impl Known<'_> {
    /// Whether it gives the places along a dimension their values, so that it is no array of cells.
    fn is_coordinate(&self) -> bool {
        self.dimensions == [self.name]
    }

    /// Of a hostile shape as many as fit.
    fn cells(&self) -> u64 {
        self.shape.iter().fold(1, |cells, size| cells.saturating_mul(*size))
    }

    /// The place among `rows`' dimensions of the only one that this array has.
    fn axis(&self, rows: &Known<'_>) -> Option<usize> {
        let [dimension] = &self.dimensions[..] else { return None };
        rows.dimensions.iter().zip(&rows.shape).position(|(name, size)| name == dimension && *size == self.shape[0])
    }

    fn info(&self, path: &str, missing: Option<Literal>) -> Result<ArrayInfo> {
        ArrayInfo::parse(self.document, missing).map_err(|e| e.at(format!("{path}/{}", self.name)))
    }
}

impl Group {
    /// Opens a group for a plan that takes the names `used` from it: arrays, coordinates and dimensions in any order.
    ///
    /// **The rows are the cells of the largest array of the group,** whether it is used or not, so that a count of
    /// rows does not depend on what else the plan names. The schema has the used arrays of the same dimensions as
    /// columns of cells, and the used arrays of one dimension as columns along that axis, with a null where a value
    /// is missing. A dimension without an array of its name has no column.
    ///
    /// `missing` is a stored value that means a missing cell, beside what the attributes `_FillValue` and
    /// `missing_value` of each array declare. It does nothing in an array whose type cannot hold it, and nothing in a
    /// column along an axis: where 0 means that no temperature was measured, the latitude 0 is still a latitude.
    ///
    /// A used array that the engine cannot decode or put beside the others is an error that names it; an array that is
    /// not used never is one. A used name that the group does not have is left out of the schema, because only the
    /// caller knows which verb to blame for it; [`Group::names`] has those it can offer instead.
    pub fn open_for(fetch: &dyn Fetch, path: &str, used: &[String], missing: Option<Literal>) -> Result<Group> {
        Group::from_members(fetch, path, &members(fetch, path)?, used, missing)
    }

    /// Opens all compatible arrays and coordinates of a group (used when a plan reads the whole group without
    /// narrowing columns via `select` or `group_by`).
    pub fn open_all(fetch: &dyn Fetch, path: &str, missing: Option<Literal>) -> Result<Group> {
        let members = members(fetch, path)?;
        let used: Vec<String> = members.iter().map(|(name, _)| name.clone()).collect();
        Group::from_members(fetch, path, &members, &used, missing)
    }

    /// Opens these arrays of a group and the coordinate array of each of their dimensions that has one, without
    /// looking for others.
    pub fn open(fetch: &dyn Fetch, path: &str, arrays: &[String]) -> Result<Group> {
        let mut members = documents(fetch, path, arrays)?;
        if let Some(name) = arrays.iter().find(|name| members.iter().all(|(found, _)| found != *name)) {
            return Err(Error::invalid(format!("{path} has no array {name}")));
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut dimensions = vec![];
        for (_, document) in &members {
            if let Some((_, dim_names)) = metadata::extent(document) {
                for name in dim_names {
                    if !arrays.contains(&name) && seen.insert(name.clone()) {
                        dimensions.push(name);
                    }
                }
            }
        }
        members.extend(documents(fetch, path, &dimensions)?);
        let used: Vec<_> = members.iter().map(|(name, _)| name.clone()).collect();
        Group::from_members(fetch, path, &members, &used, None)
    }

    fn from_members(
        fetch: &dyn Fetch,
        path: &str,
        members: &[Member],
        used: &[String],
        missing: Option<Literal>,
    ) -> Result<Group> {
        let known = members.iter().filter_map(|(name, document)| {
            let (shape, dimensions) = metadata::extent(document)?;
            Some(Known { name, shape, dimensions, document })
        });
        let known: Vec<_> = known.filter(|array| !array.shape.is_empty()).collect();
        let is_used = |array: &Known<'_>| used.iter().any(|name| name == array.name);
        // The first of the largest, but rather one that is used.
        let candidates = known.iter().filter(|array| !array.is_coordinate());
        let rows = candidates.rev().max_by_key(|array| (array.cells(), is_used(array)));
        let rows = rows.ok_or_else(|| Error::invalid(format!("{path} has no array of cells")))?;
        if rows.shape.len() > MAX_DIMENSIONS {
            let what = format!("{path}/{}: an array of {} dimensions", rows.name, rows.shape.len());
            return Err(Error::unsupported(what));
        }

        let (mut arrays, mut columns): (Vec<(String, ArrayInfo)>, _) = (vec![], vec![]);
        for (_, name) in used.iter().enumerate().filter(|(at, name)| !used[..*at].contains(name)) {
            let Some(array) = known.iter().find(|array| array.name == name) else { continue };
            let is_cells = !array.is_coordinate();
            let axis = if is_cells && (&array.shape, &array.dimensions) == (&rows.shape, &rows.dimensions) {
                None
            } else if let Some(axis) = array.axis(rows) {
                Some(axis)
            } else {
                return Err(Error::unsupported(format!(
                    "{path}: {name} has the dimensions {} and the shape {:?}; the rows are the cells of {}, with {} and {:?}",
                    array.dimensions.join(", "),
                    array.shape,
                    rows.name,
                    rows.dimensions.join(", "),
                    rows.shape,
                )));
            };
            let is_axis = axis.is_some();
            let info = array.info(path, missing.filter(|_| !is_axis))?;
            let varies = match axis {
                Some(dimension) => Varies::Axis { dimension, values: values(fetch, &format!("{path}/{name}"), &info)? },
                None => Varies::Cells,
            };
            columns.push(SchemaColumn {
                name: name.clone(),
                data_type: info.value_type.arrow(),
                varies,
                range: None,
                missing: !is_axis && !info.missing.is_empty(),
            });
            if !is_axis {
                if let Some((first, other)) = arrays.first().filter(|(_, other)| other.chunk != info.chunk) {
                    return Err(Error::unsupported(format!(
                        "{path}: {first} has chunks of {:?} and {name} of {:?}; they must be the same",
                        other.chunk, info.chunk
                    )));
                }
                arrays.push((name.clone(), info));
            }
        }

        let fits = |array: &&Known<'_>| array.dimensions == rows.dimensions || array.axis(rows).is_some();
        let mut names: Vec<_> = known.iter().filter(fits).map(|array| array.name.to_string()).collect();
        for dimension in &rows.dimensions {
            if !names.contains(dimension) {
                names.push(dimension.clone());
            }
        }

        let chunk = match arrays.first() {
            Some((_, info)) => info.chunk.clone(),
            None => metadata::chunks(rows.document).map_err(|e| e.at(format!("{path}/{}", rows.name)))?,
        };
        let count = rows.shape.iter().zip(&chunk).map(|(cells, chunk)| cells.div_ceil(*chunk));
        let count = count.fold(1u64, |all, chunks| all.saturating_mul(chunks));
        let cells = chunk.iter().fold(8u64, |all, size| all.saturating_mul(*size));
        if count > u32::MAX as u64 || cells > u32::MAX as u64 {
            let what = format!("{path}/{}: {count} chunks of {chunk:?} cells", rows.name);
            return Err(Error::unsupported(what));
        }
        let axis = |(cells, chunk): (&u64, &u64)| Axis {
            starts: (0..cells.div_ceil(*chunk)).map(|at| at * chunk).chain([*cells]).collect(),
        };
        let grid = BlockGrid { axes: rows.shape.iter().zip(&chunk).map(axis).collect(), item_axis: Some(0) };
        let items = grid.axes[0].starts.len() - 1;
        let schema = DatasetSchema { dimensions: rows.dimensions.clone(), items, columns };
        Ok(Group { path: path.to_string(), schema, grid, arrays, names })
    }

    /// All names that a plan can use, also those of which nobody has looked whether the engine can decode them: the
    /// arrays that have the dimensions of the rows or one of them, and then the dimensions without an array.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    fn wanted(&self, wanted: &Wanted) -> Result<Vec<&(String, ArrayInfo)>> {
        let find = |name: &String| self.arrays.iter().find(|(array, _)| array == name);
        let missing = |name: &String| Error::invalid(format!("{} was not opened for the array {name}", self.path));
        wanted.columns.iter().map(|name| find(name).ok_or_else(|| missing(name))).collect()
    }
}

fn whole(object: String, size: u64) -> ReadRange {
    ReadRange { object: object.into(), range: None, size }
}

fn json(object: &str, text: &[u8]) -> Result<Value> {
    serde_json::from_slice(text).map_err(|e| Error::data(format!("{object}: {e}")))
}

/// The documents of those of `names` that the group has.
fn documents(fetch: &dyn Fetch, path: &str, names: &[String]) -> Result<Vec<Member>> {
    let object = |name: &String| format!("{path}/{name}/zarr.json");
    let reads: Vec<_> = names.iter().map(|name| whole(object(name), 1 << 16)).collect();
    let found = names.iter().zip(fetch.read(&reads)?).filter(|(_, text)| !text.is_empty());
    found.map(|(name, text)| Ok((name.clone(), json(&object(name), &text)?))).collect()
}

/// All nodes of a group. A store that cannot list its folders must have them in the document of the group, as xarray
/// and `zarr.consolidate_metadata` write it. Otherwise the folders count, because that copy can be out of date.
fn members(fetch: &dyn Fetch, path: &str) -> Result<Vec<Member>> {
    let object = format!("{path}/zarr.json");
    let text = fetch.read(&[whole(object.clone(), 1 << 16)])?.remove(0);
    if text.is_empty() {
        let old = [".zgroup", ".zarray", ".zmetadata"].map(|name| whole(format!("{path}/{name}"), 1 << 16));
        if fetch.read(&old)?.iter().any(|text| !text.is_empty()) {
            return Err(Error::unsupported(format!("{path}: Zarr format 2; only format 3 can be read")));
        }
        return Err(Error::invalid(format!("{path} is no Zarr group: it has no zarr.json")));
    }
    let group = json(&object, &text)?;
    if group["zarr_format"] != 3 {
        return Err(Error::unsupported(format!("{path}: Zarr format {}", group["zarr_format"])));
    }
    if group["node_type"] != "group" {
        return Err(Error::invalid(format!("{path} is a single array; read the group that it is in")));
    }
    match fetch.folders(path) {
        Ok(names) => documents(fetch, path, &names),
        Err(refused) => {
            let copy = group["consolidated_metadata"]["metadata"].as_object();
            let copy = copy.ok_or_else(|| refused.at("the group has no consolidated metadata"))?;
            let direct = copy.iter().filter(|(name, _)| !name.contains('/'));
            Ok(direct.map(|(name, document)| (name.clone(), document.clone())).collect())
        }
    }
}

/// All values of an array of one dimension.
fn values(fetch: &dyn Fetch, path: &str, info: &ArrayInfo) -> Result<arrow::array::ArrayRef> {
    let (cells, chunk) = (info.shape[0], info.chunk[0]);
    let reads: Vec<_> = (0..cells.div_ceil(chunk)).map(|at| whole(format!("{path}/c/{at}"), 1 << 16)).collect();
    let (mut zstd, mut buffer) = (decompressor()?, Buffer::new(info));
    let mut values = Values::with_capacity(info.value_type, cells as usize);
    let mut valid = vec![];
    for (read, (at, bytes)) in reads.iter().zip((0..).zip(fetch.read(&reads)?)) {
        let shape = Shape::new(&[(cells - at * chunk).min(chunk) as u32]);
        let column = buffer.load(&mut zstd, &bytes, shape).map_err(|e| e.at(&read.object))?;
        values.extend(&column.values);
        match &column.valid {
            Some(mask) => valid.extend_from_slice(mask),
            None => valid.resize(valid.len() + shape.cells(), 1),
        }
    }
    Ok(values.to_arrow(valid.contains(&0).then_some(&valid[..])))
}

type Decompressor = zstd::bulk::Decompressor<'static>;

fn decompressor() -> Result<Decompressor> {
    Ok(Decompressor::new()?)
}

/// One chunk of an array. It is stored whole also where the end of the array cuts it.
struct Buffer {
    info: ArrayInfo,
    cells: Values<'static>,
    /// Empty for an array that declares no missing cells.
    valid: Vec<u8>,
}

impl Buffer {
    fn new(info: &ArrayInfo) -> Buffer {
        let cells = info.chunk_cells();
        let valid = vec![0; if info.missing.is_empty() { 0 } else { cells }];
        Buffer { cells: Values::zeros(info.value_type, cells), valid, info: info.clone() }
    }

    /// Bytes that a buffer for this array takes.
    fn bytes(info: &ArrayInfo) -> u64 {
        (info.chunk_bytes() + if info.missing.is_empty() { 0 } else { info.chunk_cells() }) as u64
    }

    /// Decodes a chunk, of which the cells in `shape` are in the array. No bytes stand for a chunk that was never
    /// written.
    fn load(&mut self, zstd: &mut Decompressor, from: &[u8], shape: Shape) -> Result<Column<'_>> {
        let Buffer { info, cells, valid } = self;
        let to = cells.as_bytes_mut();
        if from.is_empty() {
            to.chunks_exact_mut(info.fill.len()).for_each(|cell| cell.copy_from_slice(&info.fill));
        } else {
            let size = if info.is_compressed {
                let size = zstd.decompress_to_buffer(from, to);
                size.map_err(|error| Error::data(format!("a chunk cannot be decompressed: {error}")))?
            } else {
                to[..from.len().min(info.chunk_bytes())].copy_from_slice(&from[..from.len().min(info.chunk_bytes())]);
                from.len()
            };
            if size != to.len() {
                return Err(Error::data(format!("a chunk has {size} bytes in place of {}", to.len())));
            }
            cut(to, &info.chunk, shape, info.value_type.size());
        }
        if info.value_type == ValueType::Bool {
            to.iter_mut().for_each(|cell| *cell = (*cell != 0) as u8);
        }
        let count = shape.cells();
        let column = Column::dense(cells.slice(0..count), shape.len());
        let is_missing = !valid.is_empty() && column.values.mark_missing(&info.missing, &mut valid[..count]);
        Ok(Column { valid: is_missing.then(|| Cow::Borrowed(&valid[..count])), ..column })
    }
}

/// Moves the cells in `shape` of a row-major chunk to its front, so that they follow each other.
fn cut(cells: &mut [u8], chunk: &[u64], shape: Shape, size: usize) {
    if chunk[1..].iter().zip(&shape[1..]).all(|(whole, part)| *whole == *part as u64) {
        return;
    }
    let row = shape.row();
    for to in (0..shape.cells()).step_by(row) {
        let from = shape.place(to).iter().zip(chunk).fold(0, |all, (at, whole)| all * *whole as usize + *at as usize);
        cells.copy_within(from * size..(from + row) * size, to * size);
    }
}

impl Source for Group {
    fn schema(&self) -> &DatasetSchema {
        &self.schema
    }

    fn grid(&self) -> &BlockGrid {
        &self.grid
    }

    /// The estimate is the size of the chunks before they are compressed: only the store knows the other.
    fn outline(&self, wanted: &Wanted) -> Result<Vec<Split>> {
        let bytes: u64 = self.wanted(wanted)?.iter().map(|(_, info)| info.chunk_bytes() as u64).sum();
        let blocks = |item| (0..self.grid.blocks()).map(move |block| (item, block));
        let part = |(item, block)| Split { item, blocks: vec![block], reads: vec![], decoded_bytes: bytes };
        Ok((0..self.schema.items as u32).flat_map(blocks).map(part).collect())
    }

    fn splits(&self, wanted: &Wanted, parts: &[Split]) -> Result<Vec<Split>> {
        let arrays = self.wanted(wanted)?;
        let mut splits = vec![];
        for (item, &block) in parts.iter().flat_map(|part| part.blocks.iter().map(|block| (part.item, block))) {
            let place: Vec<_> = self.grid.place(item, block).iter().map(u32::to_string).collect();
            let cells = self.grid.shape(item, block).cells();
            let mut split = Split { item, blocks: vec![block], reads: vec![], decoded_bytes: 0 };
            for (name, info) in &arrays {
                let bytes = info.chunk_bytes();
                // The size is known only to the store. This is the most that zstd makes of so many bytes.
                let size = if info.is_compressed { zstd::zstd_safe::compress_bound(bytes) } else { bytes };
                split.reads.push(whole(format!("{}/{name}/c/{}", self.path, place.join("/")), size as u64));
                let mask = !info.missing.is_empty() as usize;
                split.decoded_bytes += (cells * (info.value_type.size() + mask)) as u64;
            }
            splits.push(split);
        }
        Ok(splits)
    }

    fn decoder(&self, wanted: &Wanted) -> Result<Box<dyn Decoder>> {
        let buffers = self.wanted(wanted)?.into_iter().map(|(_, info)| Buffer::new(info)).collect();
        Ok(Box::new(Chunks { zstd: decompressor()?, buffers, grid: Arc::new(self.grid.clone()) }))
    }

    fn decoder_bytes(&self, wanted: &Wanted) -> u64 {
        let used = self.arrays.iter().filter(|(name, _)| wanted.columns.contains(name));
        used.map(|(_, info)| Buffer::bytes(info)).sum()
    }
}

/// The decoder: one buffer per array, which the chunk borrows.
struct Chunks {
    zstd: Decompressor,
    buffers: Vec<Buffer>,
    grid: Arc<BlockGrid>,
}

impl Decoder for Chunks {
    fn decode(
        &mut self,
        split: &Split,
        index: usize,
        bytes: &[Bytes],
        each: &mut dyn FnMut(&Chunk<'_>) -> Result<()>,
    ) -> Result<()> {
        let block = split.blocks[index];
        let shape = self.grid.shape(split.item, block);
        let mut columns = Vec::with_capacity(self.buffers.len());
        for ((buffer, read), bytes) in self.buffers.iter_mut().zip(split.reads_of(index)).zip(bytes) {
            let column = buffer.load(&mut self.zstd, bytes, shape);
            columns.push(column.map_err(|e| e.at(&split.reads[read].object))?);
        }
        each(&Chunk {
            item: split.item,
            block,
            offset: Shape::zeros(shape.len()),
            shape,
            selected: None,
            columns,
            extra: vec![],
        })
    }
}
