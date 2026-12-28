//! A reduction with one value per cell as a group with one array per aggregate.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray, RecordBatch};
use arrow::compute::cast;
use arrow::datatypes::DataType;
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
        let mut staged = target.as_os_str().to_owned();
        staged.push(".partial");
        Ok(GroupWriter {
            target: target.to_owned(),
            staged: staged.into(),
            keys: keys.to_vec(),
            grid: grid.clone(),
            arrays: arrays.iter().map(|(name, value_type)| (name.clone(), info(*value_type))).collect(),
            is_open: false,
        })
    }

    fn failed(&self, error: io::Error) -> Error {
        Error::io(format!("{}: {error}", self.target.display()))
    }
}

impl Sink for GroupWriter {
    fn open(&mut self) -> Result<()> {
        if self.target.to_string_lossy().contains("://") {
            return Err(Error::unsupported(format!("{}: only local files can be written", self.target.display())));
        }
        if self.target.exists() {
            return Err(Error::invalid(format!("{} exists already", self.target.display())));
        }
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
        Ok(Box::new(Chunks {
            root: self.staged.clone(),
            grid: self.grid.clone(),
            is_grouped: !self.keys.is_empty(),
            arrays: self.arrays.clone(),
            zstd: zstd::bulk::Compressor::new(LEVEL)?,
            whole: vec![],
            buffer: vec![],
        }))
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
            let text = cast(values, &DataType::Utf8)?;
            let number = |v: &str| v.parse::<i64>().map_or_else(|_| json!(v), |n| json!(n));
            let is_number = values.data_type().is_integer();
            let list = text.as_string::<i32>().iter().map(|v| match v {
                Some(v) if is_number => number(v),
                v => json!(v),
            });
            attributes.insert(name.clone(), list.collect());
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

struct Chunks {
    root: PathBuf,
    grid: Arc<BlockGrid>,
    /// Whether the first dimension of the arrays is that of the groups.
    is_grouped: bool,
    arrays: Vec<(String, ArrayInfo)>,
    zstd: zstd::bulk::Compressor<'static>,
    /// A chunk that the end of the array cuts, filled up to its whole size.
    whole: Vec<u8>,
    buffer: Vec<u8>,
}

impl Encoder for Chunks {
    fn encode(&mut self, part: ResultPart) -> Result<Encoded> {
        let ResultData::Block { group, block, columns, .. } = part.data else {
            return Err(Error::unsupported("writing a table as Zarr; write it as Parquet"));
        };
        let (place, block_shape) = (self.grid.place(0, block), self.grid.shape(0, block));
        let mut name = if self.is_grouped { vec![group.to_string()] } else { vec![] };
        name.extend(result_dimensions(&self.grid).map(|at| place[at].to_string()));
        let shape: Vec<_> = result_dimensions(&self.grid).map(|at| block_shape[at]).collect();
        let (shape, name) = (Shape::new(&shape), name.join("/"));
        let mut written = 0;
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
            let path = self.root.join(array).join("c").join(&name);
            let failed = |e: io::Error| Error::io(format!("{}: {e}", path.display()));
            if let Some(folder) = path.parent() {
                fs::create_dir_all(folder).map_err(failed)?;
            }
            fs::write(&path, &self.buffer[..bytes]).map_err(failed)?;
            written += bytes as u64;
        }
        Ok(Encoded::Written { name, bytes: written, cells: shape.cells() as u64 })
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
