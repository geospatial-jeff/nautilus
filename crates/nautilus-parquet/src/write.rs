//! Tables as one Parquet file on a blob store (or local path).

use std::sync::Arc;

use arrow::array::RecordBatch;
use nautilus_core::{BlobUpload, BlobWriter, Encoded, Encoder, Error, Result, ResultData, ResultPart, Sink};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

enum WriterState {
    Closed,
    Open(Box<dyn BlobUpload>),
    Writing(Box<ArrowWriter<Box<dyn BlobUpload>>>),
    Committed(u64),
}

/// Writes the rows in the order in which their parts arrive; nothing sorts them. The one instance also compresses,
/// which is enough for a table of groups and would not be for a large one.
///
/// Streaming bytes go directly into a [`BlobUpload`] (multipart upload on S3 for files >= 8 MiB, atomic single PUT
/// for smaller files, staged file rename for local paths) so nothing becomes visible at `target` until [`Sink::commit`]
/// succeeds.
pub struct FileWriter {
    target: String,
    writer: Arc<dyn BlobWriter>,
    state: WriterState,
}

impl std::fmt::Debug for FileWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FileWriter({})", self.target)
    }
}

impl FileWriter {
    /// Nothing is touched before [`Sink::open`].
    pub fn new(target: impl Into<String>, writer: Arc<dyn BlobWriter>) -> FileWriter {
        FileWriter { target: target.into(), writer, state: WriterState::Closed }
    }

    fn failed(&self, error: impl std::fmt::Display) -> Error {
        Error::io(format!("{}: {error}", self.target))
    }
}

impl Sink for FileWriter {
    fn open(&mut self) -> Result<()> {
        self.writer.check_writable(&self.target)?;
        if self.writer.exists(&self.target)? {
            return Err(Error::invalid(format!("{} exists already", self.target)));
        }
        // Finds out before the run that the destination cannot be written to.
        let upload = self.writer.start_upload(&self.target)?;
        self.state = WriterState::Open(upload);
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
            WriterState::Open(upload) => {
                let how = WriterProperties::builder().set_compression(Compression::SNAPPY).build();
                let writer = ArrowWriter::try_new(upload, table.schema(), Some(how)).map_err(|e| self.failed(e))?;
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
                return Err(Error::internal(format!("{}: writer is not open", self.target)));
            }
        };
        writer.write(&table).map_err(|e| self.failed(e))
    }

    fn commit(&mut self) -> Result<Option<RecordBatch>> {
        let WriterState::Writing(writer) = std::mem::replace(&mut self.state, WriterState::Closed) else {
            return Err(Error::internal(format!("{}: no part has brought the schema", self.target)));
        };
        // Finishes the Parquet footer and hands back the underlying upload so its final PUT/Complete error surfaces.
        let upload = writer.into_inner().map_err(|e| self.failed(e))?;
        let written = upload.finish()?;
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
        match std::mem::replace(&mut self.state, WriterState::Closed) {
            WriterState::Open(upload) => upload.abort(),
            // Dropping ArrowWriter drops its inner Box<dyn BlobUpload>, which aborts the unfinished upload.
            WriterState::Writing(writer) => drop(writer),
            WriterState::Closed | WriterState::Committed(_) => {}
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
