//! Tables as one Parquet file.

use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};

use arrow::array::RecordBatch;
use nautilus_core::{Encoded, Encoder, Error, Result, ResultData, ResultPart, Sink};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

/// Writes the rows in the order in which their parts arrive; nothing sorts them. The one instance also compresses,
/// which is enough for a table of groups and would not be for a large one.
pub struct FileWriter {
    target: PathBuf,
    staged: PathBuf,
    is_open: bool,
    /// Made with the first part, which brings the schema. A result without rows is a part without rows.
    writer: Option<ArrowWriter<BufWriter<File>>>,
    /// The size of the file once the writer is gone.
    written: u64,
}

impl std::fmt::Debug for FileWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FileWriter({})", self.target.display())
    }
}

impl FileWriter {
    /// Nothing is touched before [`Sink::open`].
    pub fn new(target: &Path) -> FileWriter {
        let mut staged = target.as_os_str().to_owned();
        staged.push(".partial");
        FileWriter { target: target.to_owned(), staged: staged.into(), is_open: false, writer: None, written: 0 }
    }

    fn failed(&self, error: impl std::fmt::Display) -> Error {
        Error::io(format!("{}: {error}", self.target.display()))
    }
}

impl Sink for FileWriter {
    fn open(&mut self) -> Result<()> {
        if self.target.to_string_lossy().contains("://") {
            return Err(Error::unsupported(format!("{}: only local files can be written", self.target.display())));
        }
        if self.target.exists() {
            return Err(Error::invalid(format!("{} exists already", self.target.display())));
        }
        // Finds out before the run that the place cannot be written to. Replaces what a killed run left.
        File::create(&self.staged).map_err(|e| self.failed(e))?;
        self.is_open = true;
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
        if self.writer.is_none() {
            let file = BufWriter::new(File::create(&self.staged).map_err(|e| self.failed(e))?);
            let how = WriterProperties::builder().set_compression(Compression::SNAPPY).build();
            self.writer = Some(ArrowWriter::try_new(file, table.schema(), Some(how)).map_err(|e| self.failed(e))?);
        }
        let Some(writer) = &mut self.writer else { return Err(Error::internal("no writer")) };
        writer.write(&table).map_err(|e| Error::io(format!("{}: {e}", self.target.display())))
    }

    fn commit(&mut self) -> Result<Option<RecordBatch>> {
        let Some(mut writer) = self.writer.take() else {
            return Err(Error::internal(format!("{}: no part has brought the schema", self.target.display())));
        };
        // Not `close`, which would hide an error of the last write of the buffer.
        writer.finish().map_err(|e| self.failed(e))?;
        std::io::Write::flush(writer.inner_mut()).map_err(|e| self.failed(e))?;
        self.written = writer.bytes_written() as u64;
        drop(writer);
        fs::rename(&self.staged, &self.target).map_err(|e| self.failed(e))?;
        self.is_open = false;
        Ok(None)
    }

    fn bytes_written(&self) -> u64 {
        self.writer.as_ref().map_or(self.written, |writer| writer.bytes_written() as u64)
    }
}

impl Drop for FileWriter {
    fn drop(&mut self) {
        if self.is_open {
            // Nothing can be done about an error here, and what is left has another name than the output.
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
