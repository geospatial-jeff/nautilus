//! Parquet files as a dataset of row groups.
//!
//! Only the footers say how many row groups there are, what rows they have and which values. So the process that calls
//! a run looks at all of them, and gives what it has learned to the others as a [`Summary`]. Each of those reads the footer
//! of the first file, for the types of the columns, and of the files whose row groups it is given.

use std::collections::BTreeSet;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray};
use arrow::datatypes::{DataType, Field, Schema};
use bytes::{Buf, Bytes};
use nautilus_core::{
    Axis, BlockGrid, Chunk, Column, DatasetSchema, Decoder, Error, Fetch, ReadRange, Result, SchemaColumn, Shape,
    Source, Split, ValueType, Values, Varies, Wanted,
};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReaderBuilder};
use parquet::basic::Compression;
use parquet::errors::ParquetError;
use parquet::file::metadata::{ParquetMetaData, ParquetMetaDataReader, RowGroupMetaData};
use parquet::file::reader::{ChunkReader, Length};
use parquet::file::statistics::Statistics;
use serde::{Deserialize, Serialize};

/// Read from the end of every file at first. A footer is rarely larger; then the rest is read as well.
const FOOTER_BYTES: u64 = 65_536;

/// Rows per chunk. Batches of more than this are blocks of memory that come from the operating system each time.
const BATCH_ROWS: usize = 65_536;

/// Opened files.
pub struct Files {
    path: String,
    schema: DatasetSchema,
    grid: BlockGrid,
    summary: Summary,
    files: Arc<Vec<File>>,
    /// Per item the file and its row group.
    items: Arc<Vec<(usize, usize)>>,
    /// Per column the number of its column chunk in a row group; `None` for a nested one, which has several.
    leaves: Vec<Option<usize>>,
}

/// [`SchemaColumn::range`] and [`SchemaColumn::missing`].
type FoundValues = (Option<(i64, i64)>, bool);

/// What the footers of all files say together: enough to open the files again without reading them all.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Summary {
    /// The files with their sizes, in the order of their row groups.
    files: Vec<(String, u64)>,
    /// Of each file the rows of its row groups.
    rows: Vec<Vec<u64>>,
    /// Of each column.
    columns: Vec<FoundValues>,
}

struct File {
    object: Arc<str>,
    size: u64,
    /// `None` until an item of it is loaded.
    metadata: Option<ArrowReaderMetadata>,
}

impl std::fmt::Debug for Files {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Files({}: {} files, {} row groups)", self.path, self.files.len(), self.items.len())
    }
}

impl Files {
    /// Reads the footers of a file, or of all `*.parquet` files of a directory.
    pub fn open(fetch: &dyn Fetch, path: &str) -> Result<Files> {
        let mut found = fetch.list(path)?;
        if !matches!(&found[..], [(only, _)] if only == path) {
            found.retain(|(name, _)| name.ends_with(".parquet"));
        }
        if found.is_empty() {
            return Err(Error::invalid(format!("{path} has no *.parquet files")));
        }
        let mut files = files(&found);
        read_footers(fetch, &mut files, &(0..found.len()).collect::<Vec<_>>())?;
        let arrow_schema = files[0].metadata()?.schema().clone();
        let leaves = leaves(files[0].metadata()?);
        let mut row_groups = vec![];
        for file in &files {
            row_groups.push(file.metadata()?.metadata().row_groups());
        }
        let all: Vec<_> = row_groups.iter().copied().flatten().collect();
        let column = |(field, &leaf): (&Arc<Field>, &Option<usize>)| {
            let has_nulls = |leaf| all.iter().any(|group| nulls(group, leaf) != Some(0));
            let range = leaf.and_then(|leaf| range(&all, leaf, field.data_type()));
            (range, field.is_nullable() && leaf.is_none_or(has_nulls))
        };
        let summary = Summary {
            files: found,
            rows: row_groups.iter().map(|groups| rows(groups)).collect(),
            columns: arrow_schema.fields().iter().zip(&leaves).map(column).collect(),
        };
        Files::new(path, summary, files)
    }

    /// As [`open`](Files::open), after another process has read all footers. Reads that of the first file.
    pub fn open_with(fetch: &dyn Fetch, path: &str, summary: Summary) -> Result<Files> {
        let mut files = files(&summary.files);
        if files.is_empty() {
            return Err(Error::internal("a summary without files"));
        }
        read_footers(fetch, &mut files, &[0])?;
        let files = Files::new(path, summary, files)?;
        files.check(0)?;
        Ok(files)
    }

    /// Fails unless the open file at this place has the row groups that the summary says.
    fn check(&self, at: usize) -> Result<()> {
        let file = &self.files[at];
        if rows(file.metadata()?.metadata().row_groups()) == self.summary.rows[at] {
            return Ok(());
        }
        Err(Error::data(format!("{}: it reads other inputs than the calling process: the footers differ", file.object)))
    }

    /// The first of `files` has its footer.
    fn new(path: &str, summary: Summary, files: Vec<File>) -> Result<Files> {
        let first = files[0].metadata()?;
        let fields = first.schema().fields();
        if fields.len() != summary.columns.len() || files.len() != summary.rows.len() {
            return Err(Error::data(format!(
                "{path}: it reads other inputs than the calling process: the columns differ"
            )));
        }
        let groups = |(file, rows): (usize, &Vec<u64>)| (0..rows.len()).map(move |group| (file, group));
        let items: Vec<_> = summary.rows.iter().enumerate().flat_map(groups).collect();
        let mut starts = vec![0];
        starts.extend(summary.rows.iter().flatten().scan(0, |all, rows| {
            *all += rows;
            Some(*all)
        }));
        let column = |(field, &(range, missing)): (&Arc<Field>, &FoundValues)| SchemaColumn {
            name: field.name().clone(),
            data_type: field.data_type().clone(),
            varies: Varies::Cells,
            range,
            missing,
        };
        let columns = fields.iter().zip(&summary.columns).map(column).collect();
        Ok(Files {
            path: path.to_string(),
            schema: DatasetSchema { dimensions: vec!["row".into()], items: items.len(), columns },
            grid: BlockGrid { axes: vec![Axis { starts }], item_axis: Some(0) },
            leaves: leaves(first),
            summary,
            files: Arc::new(files),
            items: Arc::new(items),
        })
    }

    /// What another process needs for [`open_with`](Files::open_with).
    pub fn summary(&self) -> &Summary {
        &self.summary
    }

    /// The places of the columns in the files.
    fn leaves(&self, wanted: &Wanted) -> Result<Vec<usize>> {
        let find = |name: &String| {
            let at = self.schema.columns.iter().position(|column| column.name == *name);
            let at = at.ok_or_else(|| Error::invalid(format!("{} has no column {name}", self.path)))?;
            self.leaves[at].ok_or_else(|| Error::unsupported(format!("{}: the nested column {name}", self.path)))
        };
        wanted.columns.iter().map(find).collect()
    }
}

impl File {
    fn metadata(&self) -> Result<&ArrowReaderMetadata> {
        self.metadata.as_ref().ok_or_else(|| Error::internal(format!("{} was not opened", self.object)))
    }

    fn row_group(&self, group: usize) -> Result<&RowGroupMetaData> {
        Ok(self.metadata()?.metadata().row_group(group))
    }
}

/// None of them is opened.
fn files(found: &[(String, u64)]) -> Vec<File> {
    found.iter().map(|(object, size)| File { object: object.as_str().into(), size: *size, metadata: None }).collect()
}

/// Opens the files at these places. All must have the columns of the first, which is among them or is open.
fn read_footers(fetch: &dyn Fetch, files: &mut [File], places: &[usize]) -> Result<()> {
    let named: Vec<_> = places.iter().map(|&at| (files[at].object.to_string(), files[at].size)).collect();
    for (&at, metadata) in places.iter().zip(footers(fetch, &named)?) {
        let metadata = ArrowReaderMetadata::try_new(Arc::new(metadata), Default::default()).map_err(data)?;
        files[at].metadata = Some(metadata);
        let (first, file) = (&files[0], &files[at]);
        if !same_columns(first.metadata()?.schema(), file.metadata()?.schema()) {
            return Err(Error::unsupported(format!("{} and {} differ in their columns", first.object, file.object)));
        }
    }
    Ok(())
}

/// Per column the number of its column chunk in a row group; `None` for a nested one, which has several.
fn leaves(metadata: &ArrowReaderMetadata) -> Vec<Option<usize>> {
    let descriptor = metadata.metadata().file_metadata().schema_descr();
    let roots: Vec<_> = (0..descriptor.num_columns()).map(|leaf| descriptor.get_column_root_idx(leaf)).collect();
    let leaf = |(at, field): (usize, &Arc<Field>)| {
        (!field.data_type().is_nested()).then(|| roots.iter().position(|root| *root == at)).flatten()
    };
    metadata.schema().fields().iter().enumerate().map(leaf).collect()
}

fn rows(groups: &[RowGroupMetaData]) -> Vec<u64> {
    groups.iter().map(|group| group.num_rows() as u64).collect()
}

fn data(error: ParquetError) -> Error {
    Error::data(error.to_string())
}

/// The footers of files, given with their sizes. Those that are longer than [`FOOTER_BYTES`] are read again, together.
fn footers(fetch: &dyn Fetch, files: &[(String, u64)]) -> Result<Vec<ParquetMetaData>> {
    let mut readers: Vec<_> = files.iter().map(|_| ParquetMetaDataReader::new()).collect();
    let mut asks: Vec<_> = (0..files.len()).map(|at| (at, FOOTER_BYTES)).collect();
    while !asks.is_empty() {
        let tail = |&(at, bytes): &(usize, u64)| {
            let (object, size) = &files[at];
            ReadRange::part(object.as_str().into(), size.saturating_sub(bytes)..*size)
        };
        let tails = fetch.read(&asks.iter().map(tail).collect::<Vec<_>>())?;
        for ((at, bytes), tail) in std::mem::take(&mut asks).into_iter().zip(tails) {
            let (object, size) = &files[at];
            match readers[at].try_parse_sized(&tail, *size) {
                // More than there is, or no more than it had: the footer is damaged.
                Err(ParquetError::NeedMoreData(needed)) if bytes < needed as u64 && bytes < *size => {
                    asks.push((at, needed as u64));
                }
                parsed => parsed.map_err(|e| data(e).at(object))?,
            }
        }
    }
    let finish = |(mut reader, (object, _)): (ParquetMetaDataReader, &(String, u64))| {
        reader.finish().map_err(|e| data(e).at(object))
    };
    readers.into_iter().zip(files).map(finish).collect()
}

/// Whether two files have columns of the same names and types in the same order. Whether one can have nulls and what
/// its writer noted beside it makes no difference.
fn same_columns(a: &Schema, b: &Schema) -> bool {
    let column = |field: &Arc<Field>| (field.name().clone(), field.data_type().clone());
    a.fields().iter().map(column).eq(b.fields().iter().map(column))
}

/// The number of nulls, if the file states it.
fn nulls(group: &RowGroupMetaData, leaf: usize) -> Option<u64> {
    group.column(leaf).statistics()?.null_count_opt()
}

/// The smallest and largest value of an integer column over all row groups, if each that has a value states both. Any
/// range is true of a column without values, and 0 to 0 is the smallest: a key without a range would be refused.
fn range(groups: &[&RowGroupMetaData], leaf: usize, data_type: &DataType) -> Option<(i64, i64)> {
    if !data_type.is_integer() {
        return None;
    }
    let of_group = |group: &&RowGroupMetaData| {
        let statistics = group.column(leaf).statistics()?;
        // Old writers compared unsigned numbers as if they were signed.
        if data_type.is_unsigned_integer() && statistics.is_min_max_deprecated() {
            return None;
        }
        let (low, high) = match statistics {
            Statistics::Int32(s) => (*s.min_opt()? as i64, *s.max_opt()? as i64),
            Statistics::Int64(s) => (*s.min_opt()?, *s.max_opt()?),
            _ => return None,
        };
        // Parquet stores the bits of an unsigned number as a signed one.
        match data_type {
            DataType::UInt32 => Some((low as u32 as i64, high as u32 as i64)),
            DataType::UInt64 if low < 0 || high < 0 => None,
            _ => Some((low, high)),
        }
    };
    // A row group without rows need not state how many nulls it has.
    let has_values =
        |group: &&&RowGroupMetaData| group.num_rows() > 0 && nulls(group, leaf) != Some(group.num_rows() as u64);
    let all: Option<Vec<_>> = groups.iter().filter(has_values).map(of_group).collect();
    Some(all?.into_iter().reduce(|a, b| (a.0.min(b.0), a.1.max(b.1))).unwrap_or((0, 0)))
}

impl Source for Files {
    fn schema(&self) -> &DatasetSchema {
        &self.schema
    }

    fn grid(&self) -> &BlockGrid {
        &self.grid
    }

    /// Not for files that were opened by a [`Summary`], which does not say how large the columns are.
    fn outline(&self, wanted: &Wanted) -> Result<Vec<Split>> {
        let leaves = self.leaves(wanted)?;
        let part = |(item, &(file, group)): (usize, &(usize, usize))| {
            let group = self.files[file].row_group(group)?;
            let bytes = leaves.iter().map(|&leaf| group.column(leaf).byte_range().1).sum();
            Ok(Split { item: item as u32, blocks: vec![0], reads: vec![], decoded_bytes: bytes })
        };
        self.items.iter().enumerate().map(part).collect()
    }

    fn load(&mut self, fetch: &dyn Fetch, items: &[u32]) -> Result<()> {
        let files = Arc::get_mut(&mut self.files);
        let files = files.ok_or_else(|| Error::internal("files with a decoder open no item"))?;
        let places: BTreeSet<_> = items.iter().map(|&item| self.items[item as usize].0).collect();
        let places: Vec<_> = places.into_iter().filter(|&at| files[at].metadata.is_none()).collect();
        read_footers(fetch, files, &places)?;
        places.into_iter().try_for_each(|at| self.check(at))
    }

    fn splits(&self, wanted: &Wanted, parts: &[Split]) -> Result<Vec<Split>> {
        let leaves = self.leaves(wanted)?;
        let types: Vec<_> = wanted.columns.iter().filter_map(|name| self.schema.column(name)).collect();
        let cell = |column: &&SchemaColumn| {
            ValueType::from_arrow(&column.data_type).map_or(0, |of| of.size()) as u64 + column.missing as u64
        };
        let bytes_per_row: u64 = types.iter().map(cell).sum();
        let split = |part: &Split| {
            let (file, group) = self.items[part.item as usize];
            let (file, group) = (&self.files[file], self.files[file].row_group(group)?);
            let chunk = |&leaf: &usize| {
                let column = group.column(leaf);
                if !matches!(
                    column.compression(),
                    Compression::UNCOMPRESSED | Compression::SNAPPY | Compression::ZSTD(_)
                ) {
                    let what = format!("{}: the compression {}", file.object, column.compression());
                    return Err(Error::unsupported(format!("{what} of the column {}", column.column_path())));
                }
                let (start, length) = column.byte_range();
                let Some(end) = start.checked_add(length) else {
                    return Err(Error::data(format!("{}: column byte range overflows u64", file.object)));
                };
                Ok(ReadRange::part(file.object.clone(), start..end))
            };
            let rows = u64::try_from(group.num_rows())
                .map_err(|_| Error::data(format!("{}: negative row count in row group", file.object)))?;
            Ok(Split {
                item: part.item,
                blocks: vec![0],
                reads: leaves.iter().map(chunk).collect::<Result<_>>()?,
                decoded_bytes: bytes_per_row.saturating_mul(rows),
            })
        };
        parts.iter().map(split).collect()
    }

    fn decoder(&self, wanted: &Wanted) -> Result<Box<dyn Decoder>> {
        let leaves = self.leaves(wanted)?;
        // A batch has its columns in the order of the file, deduplicated by ProjectionMask.
        let mut in_file = leaves.clone();
        in_file.sort_unstable();
        in_file.dedup();
        let place = |leaf: &usize| in_file.iter().position(|other| other == leaf).unwrap_or(0);
        Ok(Box::new(RowGroups {
            files: self.files.clone(),
            items: self.items.clone(),
            places: leaves.iter().map(place).collect(),
            leaves,
        }))
    }

    fn decoder_bytes(&self, wanted: &Wanted) -> u64 {
        // Batches and pages, which live for one batch.
        wanted.columns.len() as u64 * (BATCH_ROWS as u64 * 8 + (1 << 20))
    }
}

struct RowGroups {
    files: Arc<Vec<File>>,
    items: Arc<Vec<(usize, usize)>>,
    leaves: Vec<usize>,
    /// Where each wanted column is in a batch.
    places: Vec<usize>,
}

impl Decoder for RowGroups {
    fn decode(
        &mut self,
        split: &Split,
        index: usize,
        bytes: &[Bytes],
        each: &mut dyn FnMut(&Chunk<'_>) -> Result<()>,
    ) -> Result<()> {
        let (file, group) = self.items[split.item as usize];
        let file = &self.files[file];
        let failed = |e: String| Error::data(e).at(&file.object);
        let parts = split.reads[split.reads_of(index)].iter().zip(bytes);
        let parts = parts.filter_map(|(read, bytes)| Some((read.range.as_ref()?.start, bytes.clone()))).collect();
        let metadata = file.metadata()?;
        let mask = ProjectionMask::leaves(metadata.metadata().file_metadata().schema_descr(), self.leaves.clone());
        let fetched = Fetched { size: file.size, parts };
        let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(fetched, metadata.clone())
            .with_row_groups(vec![group])
            .with_projection(mask)
            .with_batch_size(BATCH_ROWS)
            .build()
            .map_err(|e| failed(e.to_string()))?;
        let mut offset = Shape::zeros(1);
        for batch in reader {
            let batch = batch.map_err(|e| failed(e.to_string()))?;
            let shape = Shape::new(&[batch.num_rows() as u32]);
            let columns = self.places.iter().map(|&at| cells(batch.column(at))).collect::<Result<_>>()?;
            each(&Chunk { item: split.item, block: 0, offset, shape, selected: None, columns })?;
            offset = offset.plus(&shape);
        }
        Ok(())
    }
}

/// An Arrow array as a column that borrows from it.
fn cells(array: &ArrayRef) -> Result<Column<'_>> {
    macro_rules! borrow {
        ($($arrow:ident $variant:ident),*) => {
            match array.data_type() {
                $(DataType::$variant => Values::$variant(
                    array.as_primitive::<arrow::datatypes::$arrow>().values()[..].into()
                ),)*
                DataType::Boolean => {
                    Values::Bool(array.as_boolean().values().iter().map(|v| v as u8).collect::<Vec<_>>().into())
                }
                other => return Err(Error::unsupported(format!("Parquet columns of type {other}"))),
            }
        };
    }
    let values = borrow!(
        Int8Type Int8, Int16Type Int16, Int32Type Int32, Int64Type Int64, UInt8Type UInt8, UInt16Type UInt16,
        UInt32Type UInt32, UInt64Type UInt64, Float32Type Float32, Float64Type Float64
    );
    debug_assert_eq!(ValueType::from_arrow(array.data_type()), Some(values.value_type()));
    let nulls = array.nulls().filter(|nulls| nulls.null_count() > 0);
    let valid = nulls.map(|nulls| nulls.iter().map(|valid| valid as u8).collect::<Vec<_>>().into());
    Ok(Column { valid, ..Column::dense(values, 1) })
}

/// The bytes of a file that were fetched, which the Parquet reader takes for the whole file.
struct Fetched {
    size: u64,
    /// Where each part begins in the file.
    parts: Vec<(u64, Bytes)>,
}

impl Fetched {
    fn from(&self, start: u64) -> parquet::errors::Result<Bytes> {
        let holds = |(first, bytes): &&(u64, Bytes)| {
            (*first..*first + bytes.len() as u64).contains(&start) || (*first == start && bytes.is_empty())
        };
        let (first, bytes) = self
            .parts
            .iter()
            .find(holds)
            .ok_or_else(|| ParquetError::General(format!("byte {start} was not fetched")))?;
        Ok(bytes.slice((start - first) as usize..))
    }
}

impl Length for Fetched {
    fn len(&self) -> u64 {
        self.size
    }
}

impl ChunkReader for Fetched {
    type T = bytes::buf::Reader<Bytes>;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        Ok(self.from(start)?.reader())
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<Bytes> {
        let bytes = self.from(start)?;
        if bytes.len() < length {
            return Err(ParquetError::EOF(format!("{length} bytes from {start} on were not fetched")));
        }
        Ok(bytes.slice(..length))
    }
}
