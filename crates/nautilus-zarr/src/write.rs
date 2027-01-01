//! A reduction with one value per cell as a group with one array per aggregate.
//!
//! [`Sink::encoder_elsewhere`] and [`Encoder::store`] divide the work of [`Encoder::encode`] between two processes.
//! What must hold for that:
//!
//! - **A chunk has the same bytes and the same path whichever process compressed it.** `Compress` alone decides
//!   both; the two encoders differ only in what they do with a compressed chunk.
//! - **Nothing is written outside the staged folder,** whatever paths a part from another process names.

use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use arrow::array::{
    ArrayRef, AsArray, BooleanArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array,
    RecordBatch, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use bytes::Bytes;
use nautilus_core::{
    BlockGrid, Encoded, Encoder, Error, Result, ResultData, ResultPart, Shape, Sink, ValueType, Values,
};
use serde_json::{Map, Value, json};

use crate::metadata::ArrayInfo;

/// Level 3 costs three times the thread time of level 1 on NDVI, for 2% fewer bytes.
const LEVEL: i32 = 1;

/// Writes one array per aggregate, with the dimensions of the cells and one chunk per block. If keys that are constant
/// within a split make groups, the arrays have one more dimension in front, with a place per group, and the values of
/// those keys are attributes of the Zarr group, one list per key.
///
/// A cell of floats that is missing is NaN, and the attribute `_FillValue` says so. A type that has no NaN has no way
/// to say it, so a missing cell is an error there.
pub struct GroupWriter {
    target: PathBuf,
    staged: PathBuf,
    keys: Vec<(String, ArrayRef)>,
    grid: Arc<BlockGrid>,
    arrays: Vec<(String, ArrayInfo)>,
    is_open: bool,
}

impl std::fmt::Debug for GroupWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names: Vec<_> = self.arrays.iter().map(|(name, _)| name.as_str()).collect();
        write!(f, "GroupWriter({}: {})", self.target.display(), names.join(", "))
    }
}

/// The dimensions of the cells that a result has: not the one along which the items follow each other.
fn result_dimensions(grid: &BlockGrid) -> impl Iterator<Item = usize> + use<> {
    let items = grid.item_axis;
    (0..grid.axes.len()).filter(move |at| Some(*at) != items)
}

impl GroupWriter {
    /// `keys` are the keys of the groups with one value per group, `grid` and `dimensions` the blocks of the source and
    /// the names of its dimensions, and `arrays` the aggregates in the order of the reduction.
    ///
    /// The blocks become the chunks, so they must have one size, except that the last along a dimension may be
    /// smaller. Nothing is touched before [`Sink::open`].
    pub fn new(
        target: &Path,
        keys: &[(String, ArrayRef)],
        groups: u32,
        grid: &Arc<BlockGrid>,
        dimensions: &[String],
        arrays: &[(String, ValueType)],
    ) -> Result<GroupWriter> {
        let (mut shape, mut chunk, mut names) = (vec![], vec![], vec![]);
        if !keys.is_empty() {
            shape.push(groups as u64);
            chunk.push(1);
            names.push(keys.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>().join("_"));
        }
        for at in result_dimensions(grid) {
            let sizes: Vec<_> = grid.axes[at].starts.windows(2).map(|pair| pair[1] - pair[0]).collect();
            let (first, last) = (sizes.first().copied().unwrap_or(1), sizes.last().copied().unwrap_or(1));
            if last > first || sizes[..sizes.len().saturating_sub(1)].iter().any(|size| *size != first) {
                return Err(Error::unsupported(format!(
                    "{}: along {} the blocks differ in size, and they would be the chunks",
                    target.display(),
                    dimensions[at]
                )));
            }
            shape.push(sizes.iter().sum());
            chunk.push(first);
            names.push(dimensions[at].clone());
        }
        let info = |value_type| ArrayInfo {
            shape: shape.clone(),
            chunk: chunk.clone(),
            value_type,
            dimensions: names.clone(),
            fill: vec![],
            is_compressed: true,
            missing: Values::zeros(value_type, 0),
        };
        Ok(GroupWriter {
            target: target.to_owned(),
            staged: nautilus_core::staged_path(target),
            keys: keys.to_vec(),
            grid: grid.clone(),
            arrays: arrays.iter().map(|(name, value_type)| (name.clone(), info(*value_type))).collect(),
            is_open: false,
        })
    }

    fn failed(&self, error: io::Error) -> Error {
        Error::io(format!("{}: {error}", self.target.display()))
    }

    /// What an encoder of either kind compresses with.
    fn compress(&self) -> Result<Compress> {
        Ok(Compress {
            grid: self.grid.clone(),
            is_grouped: !self.keys.is_empty(),
            arrays: self.arrays.clone(),
            zstd: zstd::bulk::Compressor::new(LEVEL)?,
            whole: vec![],
            buffer: vec![],
        })
    }
}

impl Sink for GroupWriter {
    fn open(&mut self) -> Result<()> {
        nautilus_core::check_local_output(&self.target)?;
        // What a killed run left. Only this sink gives a directory such a name.
        match fs::remove_dir_all(&self.staged) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(self.failed(error)),
            _ => {}
        }
        fs::create_dir_all(&self.staged).map_err(|e| self.failed(e))?;
        self.is_open = true;
        Ok(())
    }

    fn encoder(&self) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(Chunks { root: self.staged.clone(), compress: self.compress()? }))
    }

    fn encoder_elsewhere(&self) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(ChunksElsewhere { compress: self.compress()? }))
    }

    fn encoder_bytes(&self) -> u64 {
        let largest = self.arrays.iter().map(|(_, info)| info.chunk_bytes()).max().unwrap_or(0);
        let is_cut =
            |(_, info): &(String, ArrayInfo)| info.shape.iter().zip(&info.chunk).any(|(all, one)| all % one != 0);
        let whole = if self.arrays.iter().any(is_cut) { largest } else { 0 };
        (zstd::zstd_safe::compress_bound(largest) + whole) as u64
    }

    fn add(&mut self, part: Encoded) -> Result<()> {
        match part {
            Encoded::Written { .. } => Ok(()),
            Encoded::Table(_) => Err(Error::unsupported("writing a table as Zarr; write it as Parquet")),
            // Taking it in here would commit an output without these chunks: only `Encoder::store` writes them.
            Encoded::Files { name, .. } => Err(Error::internal(format!(
                "{}: the chunks of block {name} came from another process and were not stored",
                self.target.display()
            ))),
        }
    }

    fn commit(&mut self) -> Result<Option<RecordBatch>> {
        let write = |to: PathBuf, document: Value| fs::write(to, document.to_string()).map_err(|e| self.failed(e));
        for (name, info) in &self.arrays {
            // An encoder has made it, unless the output has no block.
            fs::create_dir_all(self.staged.join(name)).map_err(|e| self.failed(e))?;
            write(self.staged.join(name).join("zarr.json"), info.document(LEVEL))?;
        }
        let mut attributes = Map::new();
        for (name, values) in &self.keys {
            attributes.insert(name.clone(), arrow_key_values_to_json(values)?);
        }
        let group = json!({"zarr_format": 3, "node_type": "group", "attributes": attributes});
        write(self.staged.join("zarr.json"), group)?;
        fs::rename(&self.staged, &self.target).map_err(|e| self.failed(e))?;
        self.is_open = false;
        Ok(None)
    }
}

impl Drop for GroupWriter {
    fn drop(&mut self) {
        if self.is_open {
            // Nothing can be done about an error here, and what is left cannot be taken for the output.
            let _ = fs::remove_dir_all(&self.staged);
        }
    }
}

/// The encoder of the process that has the sink.
struct Chunks {
    /// The staged folder.
    root: PathBuf,
    compress: Compress,
}

impl Encoder for Chunks {
    fn encode(&mut self, part: ResultPart) -> Result<Encoded> {
        let (root, mut written) = (&self.root, 0);
        let (name, cells) = self.compress.chunks(part, |path, bytes| {
            written += bytes.len() as u64;
            write(root, &path, bytes)
        })?;
        Ok(Encoded::Written { name, bytes: written, cells })
    }

    fn store(&mut self, part: Encoded) -> Result<Encoded> {
        let Encoded::Files { name, files, cells } = part else {
            return Err(Error::internal("a Zarr group got a part from another process that is not compressed chunks"));
        };
        // Before the first write, so that a part that is refused leaves nothing.
        if let Some((path, _)) = files.iter().find(|(path, _)| !stays_below(path)) {
            let message = format!("a chunk of block {name} from another process has the path {path:?}");
            return Err(Error::internal(format!("{message}, which does not lie below the output")));
        }
        let mut written = 0;
        for (path, bytes) in &files {
            write(&self.root, path, bytes)?;
            written += bytes.len() as u64;
        }
        Ok(Encoded::Written { name, bytes: written, cells })
    }
}

/// The encoder of a process that does not have the sink.
struct ChunksElsewhere {
    compress: Compress,
}

impl Encoder for ChunksElsewhere {
    fn encode(&mut self, part: ResultPart) -> Result<Encoded> {
        let mut files = Vec::with_capacity(self.compress.arrays.len());
        let (name, cells) = self.compress.chunks(part, |path, bytes| {
            // A copy, because the buffer is as large as a chunk can get and is used again for the next array.
            files.push((path, Bytes::copy_from_slice(bytes)));
            Ok(())
        })?;
        Ok(Encoded::Files { name, files, cells })
    }

    /// Always an error. The default would pass the part on as if it were written, and this process has no place to
    /// write it to.
    fn store(&mut self, _part: Encoded) -> Result<Encoded> {
        Err(Error::internal("a process without the sink of a Zarr group was asked to store a part of it"))
    }
}

/// Writes a chunk at `path` below `root`, and the folders above it that are not there yet.
fn write(root: &Path, path: &str, bytes: &[u8]) -> Result<()> {
    let path = root.join(path);
    let failed = |e: io::Error| Error::io(format!("{}: {e}", path.display()));
    if let Some(folder) = path.parent() {
        fs::create_dir_all(folder).map_err(failed)?;
    }
    fs::write(&path, bytes).map_err(failed)
}

/// Whether `path`, joined to a folder, names a file inside it. A path that begins at a root or has a `..` could name
/// one outside; an empty name or a `.` is in no path that `Compress::chunks` makes.
fn stays_below(path: &str) -> bool {
    let is_name = |name: &str| !matches!(name, "" | "." | "..");
    // The names decide it where `/` is the only separator. `components` also knows the drives and the `\` of Windows.
    path.split('/').all(is_name) && Path::new(path).components().all(|part| matches!(part, Component::Normal(_)))
}

/// Makes the chunks of a block: one per array, compressed and not written.
struct Compress {
    grid: Arc<BlockGrid>,
    /// Whether the first dimension of the arrays is that of the groups.
    is_grouped: bool,
    arrays: Vec<(String, ArrayInfo)>,
    zstd: zstd::bulk::Compressor<'static>,
    /// A chunk that the end of the array cuts, filled up to its whole size.
    whole: Vec<u8>,
    /// The compressed chunk of one array.
    buffer: Vec<u8>,
}

impl Compress {
    /// Compresses the block of `part` and calls `on_chunk` once per array, in the order of the arrays, with the path
    /// of the chunk below the staged folder (`<array>/c/<name>`) and its bytes. Returns the name of the block, which
    /// is its place in the arrays, and the number of its cells.
    ///
    /// The lease of the part is dropped when the last `on_chunk` has returned.
    fn chunks(
        &mut self,
        part: ResultPart,
        mut on_chunk: impl FnMut(String, &[u8]) -> Result<()>,
    ) -> Result<(String, u64)> {
        let ResultData::Block { group, block, columns, .. } = part.data else {
            return Err(Error::unsupported("writing a table as Zarr; write it as Parquet"));
        };
        let (place, block_shape) = (self.grid.place(0, block), self.grid.shape(0, block));
        let mut name = if self.is_grouped { vec![group.to_string()] } else { vec![] };
        name.extend(result_dimensions(&self.grid).map(|at| place[at].to_string()));
        let shape: Vec<_> = result_dimensions(&self.grid).map(|at| block_shape[at]).collect();
        let (shape, name) = (Shape::new(&shape), name.join("/"));
        for ((array, info), mut column) in self.arrays.iter().zip(columns) {
            if column.values.value_type() != info.value_type || column.values.len() != shape.cells() {
                let (cells, value_type) = (column.values.len(), column.values.value_type().name());
                let message = format!("{array}: {cells} cells of {value_type} for the block {name} of {shape:?}");
                return Err(Error::internal(message));
            }
            if let Some(valid) = &column.valid {
                match &mut column.values {
                    Values::Float32(cells) => hide(cells.to_mut(), valid, f32::NAN),
                    Values::Float64(cells) => hide(cells.to_mut(), valid, f64::NAN),
                    other if valid.contains(&0) => {
                        let name = other.value_type().name();
                        return Err(Error::unsupported(format!("{array}: a missing cell of type {name} in Zarr")));
                    }
                    _ => {}
                }
            }
            let mut cells = column.values.as_bytes();
            if cells.len() != info.chunk_bytes() {
                fill_up(cells, shape, info, &mut self.whole);
                cells = &self.whole;
            }
            self.buffer.resize(zstd::zstd_safe::compress_bound(cells.len()), 0);
            let bytes = self.zstd.compress_to_buffer(cells, &mut self.buffer[..])?;
            on_chunk(format!("{array}/c/{name}"), &self.buffer[..bytes])?;
        }
        Ok((name, shape.cells() as u64))
    }
}

/// Puts `cells`, which have this shape, at the front of a whole chunk along every dimension. What lies beyond them is
/// in no array and can be anything.
fn fill_up(cells: &[u8], shape: Shape, info: &ArrayInfo, whole: &mut Vec<u8>) {
    let (size, row) = (info.value_type.size(), shape.row());
    let chunk = &info.chunk[info.chunk.len() - shape.len()..];
    whole.clear();
    whole.resize(info.chunk_bytes(), 0);
    for (at, from) in cells.chunks_exact(row * size).enumerate() {
        let place = shape.place(at * row);
        let to = place.iter().zip(chunk).fold(0, |all, (at, whole)| all * *whole as usize + *at as usize) * size;
        whole[to..to + from.len()].copy_from_slice(from);
    }
}

fn hide<T: Copy>(cells: &mut [T], valid: &[u8], missing: T) {
    cells.iter_mut().zip(valid).for_each(|(cell, &valid)| *cell = if valid != 0 { *cell } else { missing });
}

/// Converts an Arrow key column into a JSON array, preserving native JSON types for ints, floats, and bools.
fn arrow_key_values_to_json(values: &ArrayRef) -> Result<Value> {
    macro_rules! prim {
        ($arr:ty) => {{
            let arr = values.as_any().downcast_ref::<$arr>().ok_or_else(|| Error::internal("key array downcast"))?;
            Ok(arr.iter().map(|v| json!(v)).collect())
        }};
    }
    match values.data_type() {
        DataType::Boolean => prim!(BooleanArray),
        DataType::Int8 => prim!(Int8Array),
        DataType::Int16 => prim!(Int16Array),
        DataType::Int32 => prim!(Int32Array),
        DataType::Int64 => prim!(Int64Array),
        DataType::UInt8 => prim!(UInt8Array),
        DataType::UInt16 => prim!(UInt16Array),
        DataType::UInt32 => prim!(UInt32Array),
        DataType::UInt64 => prim!(UInt64Array),
        DataType::Float32 => prim!(Float32Array),
        DataType::Float64 => prim!(Float64Array),
        _ => {
            let text = cast(values, &DataType::Utf8)?;
            Ok(text.as_string::<i32>().iter().map(|v| json!(v)).collect())
        }
    }
}
