//! Tables as one Parquet file.
//!
//! Any thread of any process compresses a part, as a small Parquet file in memory. An encoder of the sink's process copies
//! the column chunks of that file into the output as they are, and the sink makes only a footer, which says where each
//! chunk lies.
//!
//! One encoder at a time can copy, and the others that want to wait for it.

use std::fmt::Display;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use arrow::array::RecordBatch;
use arrow::compute::concat_batches;
use arrow::datatypes::SchemaRef;
use bytes::Bytes;
use nautilus_core::{Encoded, Encoder, Error, Result, ResultData, ResultPart, Sink};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::column::writer::ColumnCloseResult;
use parquet::errors::Result as ParquetResult;
use parquet::file::metadata::{PageIndexPolicy, ParquetMetaDataReader};
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;

/// The fewest rows of a row group, except for the last. Smaller parts are put together. With this size DuckDB reads a
/// file 3% slower than with the best one, and with a quarter of it 10% slower
/// (<https://duckdb.org/docs/2.0/guides/performance/file_formats>).
const LEAST_ROWS: usize = 61_440;

/// The bytes at which a column chunk gives up its dictionary. A column of a `group_by` either has few values, such as a
/// small count, or a new one in most rows, and then all work on the dictionary is lost. With the 1 MiB that the crate has
/// by default, 20 million rows in 64 parts took 14% longer on one thread and the file was 13% larger.
const DICTIONARY_BYTES: usize = 64 << 10;

/// A Parquet file in `into` with these columns. All that this module writes is made here.
fn writer<W: Write + Send>(into: W, schema: &SchemaRef) -> ParquetResult<ArrowWriter<W>> {
    let how = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .set_dictionary_page_size_limit(DICTIONARY_BYTES);
    ArrowWriter::try_new(into, schema.clone(), Some(how.build()))
}

/// The rows as a Parquet file. It has several row groups if there are more rows than one may have.
fn compress(table: &RecordBatch) -> Result<Bytes> {
    let made = writer(vec![], table.schema_ref()).and_then(|mut file| {
        file.write(table)?;
        file.into_inner()
    });
    made.map(Bytes::from).map_err(|e| Error::internal(format!("compressing {} rows: {e}", table.num_rows())))
}

/// Compresses a part, or leaves it as it is if it is too small for a row group.
fn compress_part(part: ResultPart) -> Result<Encoded> {
    match part.data {
        ResultData::Table(table) if table.num_rows() < LEAST_ROWS => Ok(Encoded::Table(table)),
        ResultData::Table(table) => Ok(Encoded::Rows { rows: table.num_rows() as u64, bytes: compress(&table)? }),
        ResultData::Block { .. } => Err(Error::unsupported("writing one value per cell as Parquet; use Zarr")),
        ResultData::Tables(_) => Err(Error::internal("an encoder got a table that is not made")),
    }
}

/// Writes the rows in no promised order: parts arrive in any, and small ones wait until they fill a row group.
pub struct FileWriter {
    target: PathBuf,
    staged: PathBuf,
    schema: SchemaRef,
    /// From [`Sink::open`] until [`Sink::commit`] has succeeded. Shared with the encoders.
    output: Arc<Mutex<Option<Output>>>,
    /// What the sink itself has written once the output is complete.
    written: u64,
}

/// The file while it is written.
struct Output {
    file: SerializedFileWriter<File>,
    /// Parts that are too small for a row group of their own, and their rows.
    small: Vec<RecordBatch>,
    rows: usize,
    /// The bytes that encoders have written.
    by_encoders: u64,
}

impl std::fmt::Debug for FileWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FileWriter({})", self.target.display())
    }
}

impl FileWriter {
    /// A file with these columns, which all parts must have. Nothing is touched before [`Sink::open`].
    pub fn new(target: &Path, schema: SchemaRef) -> FileWriter {
        let mut staged = target.as_os_str().to_owned();
        staged.push(".partial");
        FileWriter { target: target.to_owned(), staged: staged.into(), schema, output: Arc::default(), written: 0 }
    }

    fn failed(&self, error: impl Display) -> Error {
        failed(&self.target, error)
    }
}

fn failed(target: &Path, error: impl Display) -> Error {
    Error::io(format!("{}: {error}", target.display()))
}

fn lock(output: &Mutex<Option<Output>>) -> MutexGuard<'_, Option<Output>> {
    output.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Copies the row groups of a file that [`compress`] has made, here or in another process.
fn append(file: &mut SerializedFileWriter<impl Write + Send>, made: &Bytes) -> ParquetResult<()> {
    let footer =
        ParquetMetaDataReader::new().with_page_index_policy(PageIndexPolicy::Optional).parse_and_finish(made)?;
    for (number, of) in footer.row_groups().iter().enumerate() {
        let indexes = footer.page_index_for_row_group(number);
        let mut group = file.next_row_group()?;
        for (at, column) in of.columns().iter().enumerate() {
            let chunk = ColumnCloseResult {
                bytes_written: column.compressed_size() as u64,
                rows_written: of.num_rows() as u64,
                metadata: column.clone(),
                bloom_filter: None,
                column_index: indexes.column_index(at).cloned(),
                offset_index: indexes.offset_index(at).cloned(),
            };
            group.append_column(made, chunk)?;
        }
        group.close()?;
    }
    Ok(())
}

impl Sink for FileWriter {
    fn open(&mut self) -> Result<()> {
        if self.target.to_string_lossy().contains("://") {
            return Err(Error::unsupported(format!("{}: only local files can be written", self.target.display())));
        }
        if self.target.exists() {
            return Err(Error::invalid(format!("{} exists already", self.target.display())));
        }
        // Before the run, so that it does not begin if the place cannot be written to. Replaces what a killed run left.
        let file = File::create(&self.staged).map_err(|e| self.failed(e))?;
        let made = writer(file, &self.schema).and_then(ArrowWriter::into_serialized_writer);
        let (file, _) = made.map_err(|e| self.failed(e))?;
        *lock(&self.output) = Some(Output { file, small: vec![], rows: 0, by_encoders: 0 });
        Ok(())
    }

    fn encoder(&self) -> Result<Box<dyn Encoder>> {
        let (target, schema, output) = (self.target.clone(), self.schema.clone(), self.output.clone());
        Ok(Box::new(RowGroups { target, schema, output }))
    }

    fn encoder_elsewhere(&self) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(Compress))
    }

    fn encoder_bytes(&self) -> u64 {
        0
    }

    fn add(&mut self, part: Encoded) -> Result<()> {
        match part {
            Encoded::Written { .. } => Ok(()),
            _ => Err(Error::internal("the sink of a Parquet file got a part that is not written")),
        }
    }

    fn commit(&mut self) -> Result<Option<RecordBatch>> {
        let mut output = lock(&self.output);
        let Some(Output { file, small, by_encoders, .. }) = &mut *output else {
            return Err(self.failed("is not open"));
        };
        if !small.is_empty() {
            append(file, &compress(&concat_batches(&self.schema, &*small)?)?).map_err(|e| self.failed(e))?;
        }
        // Writes the footer and what the writer has buffered. Dropping it would hide an error of that.
        file.finish().map_err(|e| self.failed(e))?;
        self.written = file.bytes_written() as u64 - *by_encoders;
        fs::rename(&self.staged, &self.target).map_err(|e| self.failed(e))?;
        *output = None;
        Ok(None)
    }

    fn bytes_written(&self) -> u64 {
        self.written
    }
}

impl Drop for FileWriter {
    fn drop(&mut self) {
        if lock(&self.output).is_some() {
            // Nothing can be done about an error here, and what is left has another name than the output.
            let _ = fs::remove_file(&self.staged);
        }
    }
}

/// The encoder of the process that has the sink.
struct RowGroups {
    target: PathBuf,
    schema: SchemaRef,
    output: Arc<Mutex<Option<Output>>>,
}

impl RowGroups {
    fn with_output<T>(&self, work: impl FnOnce(&mut Output) -> ParquetResult<T>) -> Result<T> {
        let mut output = lock(&self.output);
        let Some(output) = &mut *output else { return Err(failed(&self.target, "is not open")) };
        work(output).map_err(|e| failed(&self.target, e))
    }

    /// Keeps a small part, or takes all of them if they fill a row group together.
    fn gather(&self, table: RecordBatch) -> Result<Option<Vec<RecordBatch>>> {
        self.with_output(|of| {
            of.rows += table.num_rows();
            of.small.push(table);
            let is_full = of.rows >= LEAST_ROWS;
            Ok(is_full.then(|| {
                of.rows = 0;
                std::mem::take(&mut of.small)
            }))
        })
    }
}

impl Encoder for RowGroups {
    fn encode(&mut self, part: ResultPart) -> Result<Encoded> {
        self.store(compress_part(part)?)
    }

    fn store(&mut self, part: Encoded) -> Result<Encoded> {
        let (rows, made) = match part {
            Encoded::Rows { rows, bytes } => (rows, Some(bytes)),
            Encoded::Table(table) => {
                let rows = table.num_rows() as u64;
                // Compressed without the lock.
                let full = self.gather(table)?.map(|small| compress(&concat_batches(&self.schema, &small)?));
                (rows, full.transpose()?)
            }
            _ => return Err(Error::internal("a Parquet file got a part that is no table")),
        };
        let bytes = made.map_or(Ok(0), |made| {
            self.with_output(|of| {
                let before = of.file.bytes_written();
                append(&mut of.file, &made)?;
                let bytes = (of.file.bytes_written() - before) as u64;
                of.by_encoders += bytes;
                Ok(bytes)
            })
        });
        Ok(Encoded::Written { name: self.target.display().to_string(), bytes: bytes?, cells: rows })
    }
}

/// The encoder of a process that does not have the sink.
struct Compress;

impl Encoder for Compress {
    fn encode(&mut self, part: ResultPart) -> Result<Encoded> {
        compress_part(part)
    }

    /// Always an error, because this process has no place to write to.
    fn store(&mut self, _part: Encoded) -> Result<Encoded> {
        Err(Error::internal("a process without the sink of a Parquet file was asked to store a part of it"))
    }
}
