//! A reduction with one value per cell as a group with one array per aggregate.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray, RecordBatch};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use nautilus_core::{BlockGrid, Encoded, Encoder, Error, Result, ResultData, ResultPart, Sink, ValueType, Values};
use serde_json::{Map, Value, json};

use crate::metadata::ArrayInfo;

/// Level 3 costs three times the thread time of level 1 on NDVI, for 2% fewer bytes.
const LEVEL: i32 = 1;

/// Writes arrays of the shape (group, cells of the window), with one chunk per group and block. The values of the keys
/// that make the group are attributes of the Zarr group, one list per key.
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

impl GroupWriter {
    /// `keys` are the keys of the groups with one value per group, `dimensions` the names of the cells' dimensions,
    /// and `arrays` the aggregates in the order of the reduction.
    pub fn new(
        target: &Path,
        keys: &[(String, ArrayRef)],
        groups: u32,
        grid: &Arc<BlockGrid>,
        dimensions: &[String],
        arrays: &[(String, ValueType)],
    ) -> Result<GroupWriter> {
        let mut chunk = vec![1];
        for axis in &grid.axes {
            let sizes: Vec<_> = axis.starts.windows(2).map(|pair| pair[1] - pair[0]).collect();
            if sizes.iter().any(|size| *size != sizes[0]) {
                return Err(Error::unsupported("writing an array whose blocks differ in size"));
            }
            chunk.extend(sizes.first());
        }
        let names: Vec<_> = keys.iter().map(|(name, _)| name.as_str()).collect();
        let info = |value_type| ArrayInfo {
            shape: std::iter::once(groups as u64).chain(grid.window()).collect(),
            chunk: chunk.clone(),
            value_type,
            dimensions: std::iter::once(names.join("_")).chain(dimensions.iter().cloned()).collect(),
            fill: vec![],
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
            arrays: self.arrays.iter().map(|(name, _)| name.clone()).collect(),
            zstd: zstd::bulk::Compressor::new(LEVEL)?,
            buffer: vec![],
        }))
    }

    fn encoder_bytes(&self) -> u64 {
        let bytes = |info: &ArrayInfo| info.chunk.iter().product::<u64>() as usize * info.value_type.size();
        self.arrays.iter().map(|(_, info)| zstd::zstd_safe::compress_bound(bytes(info)) as u64).max().unwrap_or(0)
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
            let fill = match info.value_type {
                ValueType::Float32 | ValueType::Float64 => json!("NaN"),
                ValueType::Bool => json!(false),
                _ => json!(0),
            };
            // An encoder has made it, unless the output has no block.
            fs::create_dir_all(self.staged.join(name)).map_err(|e| self.failed(e))?;
            write(self.staged.join(name).join("zarr.json"), info.document(fill, LEVEL))?;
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
    arrays: Vec<String>,
    zstd: zstd::bulk::Compressor<'static>,
    buffer: Vec<u8>,
}

impl Encoder for Chunks {
    fn encode(&mut self, part: ResultPart) -> Result<Encoded> {
        let ResultData::Block { group, block, columns, .. } = part.data else {
            return Err(Error::unsupported("writing a table as Zarr; write it as Parquet"));
        };
        let place: Vec<_> = self.grid.place(0, block).iter().map(u32::to_string).collect();
        let (file, folders) = place.split_last().ok_or_else(|| Error::internal("a block without a place"))?;
        let mut written = 0;
        for (name, mut column) in self.arrays.iter().zip(columns) {
            if let Some(valid) = &column.valid {
                match &mut column.values {
                    Values::Float32(cells) => hide(cells.to_mut(), valid, f32::NAN),
                    Values::Float64(cells) => hide(cells.to_mut(), valid, f64::NAN),
                    other if valid.contains(&0) => {
                        let name = other.value_type().name();
                        return Err(Error::unsupported(format!("writing missing cells of type {name} as Zarr")));
                    }
                    _ => {}
                }
            }
            let cells = column.values.as_bytes();
            self.buffer.resize(zstd::zstd_safe::compress_bound(cells.len()), 0);
            let bytes = self.zstd.compress_to_buffer(cells, &mut self.buffer[..])?;
            let folder = self.root.join(name).join("c").join(group.to_string()).join(folders.join("/"));
            let path = folder.join(file);
            let failed = |e: io::Error| Error::io(format!("{}: {e}", path.display()));
            fs::create_dir_all(&folder).map_err(failed)?;
            fs::write(&path, &self.buffer[..bytes]).map_err(failed)?;
            written += bytes as u64;
        }
        Ok(Encoded::Written { name: format!("{group}/{}", place.join("/")), bytes: written })
    }
}

fn hide<T: Copy>(cells: &mut [T], valid: &[u8], missing: T) {
    cells.iter_mut().zip(valid).for_each(|(cell, &valid)| *cell = if valid != 0 { *cell } else { missing });
}
