//! Parquet files as a dataset of row groups.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray};
use arrow::datatypes::{DataType, SchemaRef};
use bytes::{Buf, Bytes};
use nautilus_core::{
    Axis, BlockGrid, Chunk, Column, DatasetSchema, Decoder, Error, Fetch, ReadRange, Result, SchemaColumn, Shape,
    Source, Split, ValueType, Values, Varies, Wanted,
};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReaderBuilder};
use parquet::errors::ParquetError;
use parquet::file::metadata::{ParquetMetaData, ParquetMetaDataReader, RowGroupMetaData};
use parquet::file::reader::{ChunkReader, Length};
use parquet::file::statistics::Statistics;

/// Read from the end of every file at first. A footer is rarely larger; then the rest is read as well.
const FOOTER_BYTES: u64 = 65_536;

/// Rows per chunk. Batches of more than this are blocks of memory that come from the operating system each time.
const BATCH_ROWS: usize = 65_536;

/// Opened files.
pub struct Files {
    path: String,
    schema: DatasetSchema,
    grid: BlockGrid,
    files: Arc<Vec<Footer>>,
    /// Per item the file and its row group.
    items: Arc<Vec<(usize, usize)>>,
}

struct Footer {
    object: Arc<str>,
    size: u64,
    metadata: ArrowReaderMetadata,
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
        let tail = |(object, size): &(String, u64)| {
            ReadRange::part(object.as_str().into(), size.saturating_sub(FOOTER_BYTES)..*size)
        };
        let tails: Vec<_> = found.iter().map(tail).collect();
        let bytes = fetch.read(&tails)?;
        let mut files: Vec<Footer> = vec![];
        for (((_, size), tail), bytes) in found.iter().zip(tails).zip(bytes) {
            let metadata = footer(fetch, &tail.object, *size, bytes).map_err(|e| e.at(&tail.object))?;
            let metadata = ArrowReaderMetadata::try_new(Arc::new(metadata), Default::default()).map_err(data)?;
            if let Some(first) = files.first()
                && first.metadata.schema().fields() != metadata.schema().fields()
            {
                return Err(Error::unsupported(format!(
                    "{} and {} differ in their columns",
                    first.object, tail.object
                )));
            }
            files.push(Footer { object: tail.object, size: *size, metadata });
        }
        let groups = |(at, file): (usize, &Footer)| {
            (0..file.metadata.metadata().num_row_groups()).map(move |group| (at, group)).collect::<Vec<_>>()
        };
        let items: Vec<_> = files.iter().enumerate().flat_map(groups).collect();
        let row_groups: Vec<_> = items.iter().map(|&(file, group)| files[file].row_group(group)).collect();
        let mut starts = vec![0];
        starts.extend(row_groups.iter().scan(0, |rows, group| {
            *rows += group.num_rows() as u64;
            Some(*rows)
        }));
        let arrow_schema: SchemaRef = files[0].metadata.schema().clone();
        // From here on the number of a field is that of its column chunk, which holds only for flat columns.
        if let Some(nested) = arrow_schema.fields().iter().find(|field| field.data_type().is_nested()) {
            return Err(Error::unsupported(format!("{path}: the nested column {}", nested.name())));
        }
        let column = |(leaf, field): (usize, &Arc<arrow::datatypes::Field>)| SchemaColumn {
            name: field.name().clone(),
            data_type: field.data_type().clone(),
            varies: Varies::Cells(vec![0]),
            values: None,
            range: field.data_type().is_integer().then(|| range(&row_groups, leaf)).flatten(),
            missing: false,
        };
        let columns: Vec<_> = arrow_schema.fields().iter().enumerate().map(column).collect();
        let schema = DatasetSchema { dimensions: vec!["row".into()], items: items.len(), columns };
        let grid = BlockGrid { axes: vec![Axis { starts }], item_axis: Some(0) };
        Ok(Files { path: path.to_string(), schema, grid, files: Arc::new(files), items: Arc::new(items) })
    }

    /// The places of the columns in the files.
    fn leaves(&self, wanted: &Wanted) -> Result<Vec<usize>> {
        let find = |name: &String| self.schema.columns.iter().position(|column| column.name == *name);
        let missing = |name: &String| Error::invalid(format!("{} has no column {name}", self.path));
        wanted.columns.iter().map(|name| find(name).ok_or_else(|| missing(name))).collect()
    }
}

impl Footer {
    fn row_group(&self, group: usize) -> &RowGroupMetaData {
        self.metadata.metadata().row_group(group)
    }
}

fn data(error: ParquetError) -> Error {
    Error::data(error.to_string())
}

fn footer(fetch: &dyn Fetch, object: &Arc<str>, size: u64, mut tail: Bytes) -> Result<ParquetMetaData> {
    let mut reader = ParquetMetaDataReader::new();
    match reader.try_parse_sized(&tail, size) {
        Err(ParquetError::NeedMoreData(needed)) => {
            let more = ReadRange::part(object.clone(), size.saturating_sub(needed as u64)..size);
            tail = fetch.read(&[more])?.remove(0);
            reader.try_parse_sized(&tail, size).map_err(data)?;
        }
        other => other.map_err(data)?,
    }
    reader.finish().map_err(data)
}

/// The smallest and largest value over all row groups, if each of them states both.
fn range(groups: &[&RowGroupMetaData], leaf: usize) -> Option<(i64, i64)> {
    let of_group = |group: &&RowGroupMetaData| match group.column(leaf).statistics()? {
        Statistics::Int32(s) => Some((*s.min_opt()? as i64, *s.max_opt()? as i64)),
        Statistics::Int64(s) => Some((*s.min_opt()?, *s.max_opt()?)),
        _ => None,
    };
    let all: Option<Vec<_>> = groups.iter().map(of_group).collect();
    all?.into_iter().reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
}

impl Source for Files {
    fn schema(&self) -> &DatasetSchema {
        &self.schema
    }

    fn grid(&self) -> &BlockGrid {
        &self.grid
    }

    fn splits(&self, wanted: &Wanted) -> Result<Vec<Split>> {
        let leaves = self.leaves(wanted)?;
        let split = |(item, &(file, group)): (usize, &(usize, usize))| {
            let (file, group) = (&self.files[file], self.files[file].row_group(group));
            let chunk = |&leaf: &usize| {
                let (start, length) = group.column(leaf).byte_range();
                ReadRange::part(file.object.clone(), start..start + length)
            };
            let bytes = |&leaf: &usize| group.column(leaf).uncompressed_size() as u64;
            Split {
                item: item as u32,
                blocks: vec![0],
                reads: leaves.iter().map(chunk).collect(),
                decoded_bytes: leaves.iter().map(bytes).sum(),
            }
        };
        Ok(self.items.iter().enumerate().map(split).collect())
    }

    fn decoder(&self, wanted: &Wanted) -> Result<Box<dyn Decoder>> {
        let leaves = self.leaves(wanted)?;
        // A batch has its columns in the order of the file.
        let mut in_file = leaves.clone();
        in_file.sort_unstable();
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
    files: Arc<Vec<Footer>>,
    items: Arc<Vec<(usize, usize)>>,
    leaves: Vec<usize>,
    /// Where each wanted column is in a batch.
    places: Vec<usize>,
}

impl Decoder for RowGroups {
    fn decode(&mut self, split: &Split, bytes: &[Bytes], each: &mut dyn FnMut(&Chunk<'_>) -> Result<()>) -> Result<()> {
        let (file, group) = self.items[split.item as usize];
        let file = &self.files[file];
        let failed = |e: String| Error::data(e).at(&file.object);
        let parts = split.reads.iter().zip(bytes);
        let parts = parts.filter_map(|(read, bytes)| Some((read.range.as_ref()?.start, bytes.clone()))).collect();
        let mask = ProjectionMask::leaves(file.metadata.metadata().file_metadata().schema_descr(), self.leaves.clone());
        let fetched = Fetched { size: file.size, parts };
        let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(fetched, file.metadata.clone())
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
        let holds = |(first, bytes): &&(u64, Bytes)| (*first..*first + bytes.len() as u64).contains(&start);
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
