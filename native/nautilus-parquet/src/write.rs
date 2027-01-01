//! Tables as one Parquet file.
//!
//! Any thread of any process compresses a part, as a small Parquet file in memory. The sink copies the column chunks of
//! those files into the output as they are, and makes only a footer, which says where each chunk lies.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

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

/// The fewest rows of a row group, except for the last. The sink puts smaller parts together. With this size DuckDB reads a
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

/// Writes the rows in no promised order: parts arrive in any, and small ones wait until they fill a row group.
pub struct FileWriter {
    target: PathBuf,
    staged: PathBuf,
    schema: SchemaRef,
    /// From [`Sink::open`] until [`Sink::commit`] has succeeded.
    file: Option<SerializedFileWriter<File>>,
    /// Parts that are too small for a row group of their own, and their rows.
    small: Vec<RecordBatch>,
    rows: usize,
    /// The size of the file once it is closed.
    written: u64,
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
        let (target, staged) = (target.to_owned(), staged.into());
        FileWriter { target, staged, schema, file: None, small: vec![], rows: 0, written: 0 }
    }

    fn failed(&self, error: impl std::fmt::Display) -> Error {
        Error::io(format!("{}: {error}", self.target.display()))
    }

    /// Copies the row groups of a file that [`compress`] has made, here or in another process.
    fn append(&mut self, made: &Bytes) -> Result<()> {
        let Some(file) = &mut self.file else { return Err(self.failed("is not open")) };
        append(file, made).map_err(|e| self.failed(e))
    }

    /// Writes the parts that are still here.
    fn flush(&mut self) -> Result<()> {
        if self.rows == 0 {
            return Ok(());
        }
        let table = concat_batches(&self.schema, &self.small)?;
        (self.small, self.rows) = (vec![], 0);
        self.append(&compress(&table)?)
    }
}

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
        self.file = Some(made.map_err(|e| self.failed(e))?.0);
        Ok(())
    }

    fn encoder(&self) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(Compress))
    }

    fn encoder_elsewhere(&self) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(Compress))
    }

    fn encoder_bytes(&self) -> u64 {
        0
    }

    fn add(&mut self, part: Encoded) -> Result<()> {
        match part {
            Encoded::Rows { bytes, .. } => self.append(&bytes),
            Encoded::Table(table) => {
                self.rows += table.num_rows();
                self.small.push(table);
                if self.rows >= LEAST_ROWS { self.flush() } else { Ok(()) }
            }
            Encoded::Written { .. } | Encoded::Files { .. } => {
                Err(Error::internal("a Parquet file got a part that is no table"))
            }
        }
    }

    fn commit(&mut self) -> Result<Option<RecordBatch>> {
        self.flush()?;
        let Some(file) = &mut self.file else { return Err(self.failed("is not open")) };
        // Writes the footer and what the writer has buffered. Dropping it would hide an error of that.
        let closed = file.finish().map(|_| file.bytes_written() as u64);
        self.written = closed.map_err(|e| self.failed(e))?;
        fs::rename(&self.staged, &self.target).map_err(|e| self.failed(e))?;
        self.file = None;
        Ok(None)
    }

    fn bytes_written(&self) -> u64 {
        self.file.as_ref().map_or(self.written, |file| file.bytes_written() as u64)
    }
}

impl Drop for FileWriter {
    fn drop(&mut self) {
        if self.file.is_some() {
            // Nothing can be done about an error here, and what is left has another name than the output.
            let _ = fs::remove_file(&self.staged);
        }
    }
}

/// The encoder of every process of a run, with the sink or without it. A part that is too small for a row group goes to
/// the sink as it is.
struct Compress;

impl Encoder for Compress {
    fn encode(&mut self, part: ResultPart) -> Result<Encoded> {
        match part.data {
            ResultData::Table(table) if table.num_rows() < LEAST_ROWS => Ok(Encoded::Table(table)),
            ResultData::Table(table) => Ok(Encoded::Rows { rows: table.num_rows() as u64, bytes: compress(&table)? }),
            ResultData::Block { .. } => Err(Error::unsupported("writing one value per cell as Parquet; use Zarr")),
        }
    }
}
