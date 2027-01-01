//! Tables as one Parquet file.

use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};

use arrow::array::RecordBatch;
use nautilus_core::{Encoded, Encoder, Error, Result, ResultData, ResultPart, Sink};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

enum WriterState {
    Closed,
    Open(File),
    Writing(Box<ArrowWriter<BufWriter<File>>>),
    Committed(u64),
}

/// Writes the rows in the order in which their parts arrive; nothing sorts them. The one instance also compresses,
/// which is enough for a table of groups and would not be for a large one.
pub struct FileWriter {
    target: PathBuf,
    staged: PathBuf,
    state: WriterState,
}

impl std::fmt::Debug for FileWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FileWriter({})", self.target.display())
    }
}

impl FileWriter {
    /// Nothing is touched before [`Sink::open`].
    pub fn new(target: &Path) -> FileWriter {
        FileWriter { target: target.to_owned(), staged: nautilus_core::staged_path(target), state: WriterState::Closed }
    }

    fn failed(&self, error: impl std::fmt::Display) -> Error {
        Error::io(format!("{}: {error}", self.target.display()))
    }
}

impl Sink for FileWriter {
    fn open(&mut self) -> Result<()> {
        nautilus_core::check_local_output(&self.target)?;
        // Finds out before the run that the place cannot be written to. Replaces what a killed run left.
        let file = File::create(&self.staged).map_err(|e| self.failed(e))?;
        self.state = WriterState::Open(file);
        Ok(())
    }

    fn encoder(&self) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(Rows))
    }

    fn encoder_elsewhere(&self) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(Rows))
    }

    fn encoder_bytes(&self) -> u64 {
        0
    }

    fn add(&mut self, part: Encoded) -> Result<()> {
        let Encoded::Table(table) = part else {
            return Err(Error::internal("a Parquet file got a part that is no table"));
        };
        let writer = match std::mem::replace(&mut self.state, WriterState::Closed) {
            WriterState::Open(file) => {
                let how = WriterProperties::builder().set_compression(Compression::SNAPPY).build();
                let writer = ArrowWriter::try_new(BufWriter::new(file), table.schema(), Some(how))
                    .map_err(|e| self.failed(e))?;
                self.state = WriterState::Writing(Box::new(writer));
                let WriterState::Writing(writer) = &mut self.state else { unreachable!() };
                writer
            }
            WriterState::Writing(writer) => {
                self.state = WriterState::Writing(writer);
                let WriterState::Writing(writer) = &mut self.state else { unreachable!() };
                writer
            }
            other => {
                self.state = other;
                return Err(Error::internal(format!("{}: writer is not open", self.target.display())));
            }
        };
        writer.write(&table).map_err(|e| self.failed(e))
    }

    fn commit(&mut self) -> Result<Option<RecordBatch>> {
        let WriterState::Writing(mut writer) = std::mem::replace(&mut self.state, WriterState::Closed) else {
            return Err(Error::internal(format!("{}: no part has brought the schema", self.target.display())));
        };
        // Not `close`, which would hide an error of the last write of the buffer.
        writer.finish().map_err(|e| self.failed(e))?;
        std::io::Write::flush(writer.inner_mut()).map_err(|e| self.failed(e))?;
        let written = writer.bytes_written() as u64;
        drop(writer);
        fs::rename(&self.staged, &self.target).map_err(|e| self.failed(e))?;
        self.state = WriterState::Committed(written);
        Ok(None)
    }

    fn bytes_written(&self) -> u64 {
        match &self.state {
            WriterState::Writing(writer) => writer.bytes_written() as u64,
            WriterState::Committed(written) => *written,
            WriterState::Closed | WriterState::Open(_) => 0,
        }
    }
}

impl Drop for FileWriter {
    fn drop(&mut self) {
        if matches!(self.state, WriterState::Open(_) | WriterState::Writing(_)) {
            // Drop the file handle before removing the staged file.
            self.state = WriterState::Closed;
            let _ = fs::remove_file(&self.staged);
        }
    }
}

/// The encoder of every process of a run, with the sink or without it: a table goes on to the sink as it is.
struct Rows;

impl Encoder for Rows {
    fn encode(&mut self, part: ResultPart) -> Result<Encoded> {
        match part.data {
            ResultData::Table(table) => Ok(Encoded::Table(table)),
            ResultData::Block { .. } => Err(Error::unsupported("writing one value per cell as Parquet; use Zarr")),
        }
    }
}
