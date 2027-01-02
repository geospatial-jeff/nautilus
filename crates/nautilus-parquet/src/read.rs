//! Parquet files as a dataset of row groups.
//!
//! Only the footers say how many row groups there are, what rows they have and which values. So the process that calls
//! a run looks at all of them, and gives what it has learned to the others as a [`Summary`]. Each of those reads only
//! the footers that define the union schema, and of the files whose row groups it is given.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, RecordBatch, new_null_array};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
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

use crate::fast::{
    FastFilterResult, compact_values, eval_single_column_mask, try_dict_filter_column, try_gather_column,
};
use crate::filter::{
    LateFilter, MAX_BUFFERED_FILTER_ROWS, compact_batch, concat_filter_batches, row_group_may_match,
    selection_from_kept_rows,
};

/// Read from the end of every file at first. A footer is rarely larger; then the rest is read as well.
const FOOTER_BYTES: u64 = 65_536;

/// Rows per chunk. Batches of more than this are blocks of memory that come from the operating system each time.
const BATCH_ROWS: usize = 65_536;

/// Opened files.
pub struct Files {
    path: String,
    schema: DatasetSchema,
    union_schema: SchemaRef,
    grid: BlockGrid,
    summary: Summary,
    files: Arc<Vec<File>>,
    /// Per item the file and its row group.
    items: Arc<Vec<(usize, usize)>>,
}

/// [`SchemaColumn::range`] and [`SchemaColumn::missing`].
type FoundValues = (Option<(i64, i64)>, bool);

/// What the footers of all files say together: enough to open the files again without reading them all.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Summary {
    /// The files with their sizes, in the order of their row groups.
    files: Vec<(String, u64)>,
    /// Minimal ordered indices into `files` whose footers together define every column of the union schema.
    schema_files: Vec<usize>,
    /// Of each file the rows of its row groups.
    rows: Vec<Vec<u64>>,
    /// Of each union column.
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
    /// Reads the footers of a file, a directory (including nested directories), or a glob pattern.
    pub fn open(fetch: &dyn Fetch, path: &str) -> Result<Files> {
        Files::open_many(fetch, &[path.to_string()])
    }

    /// Reads the footers of one or more Parquet files, directories (including nested Hive partitions), or glob
    /// patterns, unioning schemas across files by column name.
    pub fn open_many(fetch: &dyn Fetch, paths: &[String]) -> Result<Files> {
        if paths.is_empty() {
            return Err(Error::invalid("read_parquet needs at least one path"));
        }
        let label = if paths.len() == 1 { paths[0].clone() } else { format!("{} ({} paths)", paths[0], paths.len()) };
        let found = discover(fetch, paths)?;
        if found.is_empty() {
            return Err(Error::invalid(format!("{label} has no *.parquet files")));
        }
        let mut files = files(&found);
        let all_places: Vec<usize> = (0..found.len()).collect();
        load_footers(fetch, &mut files, &all_places)?;
        let (union_schema, schema_files) = merge_schemas(&files, &all_places)?;

        let mut row_groups = Vec::with_capacity(files.len());
        let mut file_leaves = Vec::with_capacity(files.len());
        for file in &files {
            let meta = file.metadata()?;
            row_groups.push(meta.metadata().row_groups());
            file_leaves.push(leaves_by_name(meta));
        }

        let mut columns = Vec::with_capacity(union_schema.fields().len());
        for field in union_schema.fields() {
            let is_nested = field.data_type().is_nested();
            let mut any_absent = false;
            let mut present_groups: Vec<(&RowGroupMetaData, usize)> = vec![];
            for (f_idx, groups) in row_groups.iter().enumerate() {
                match file_leaves[f_idx].iter().find(|(n, _)| n == field.name()) {
                    Some((_, Some(leaf))) => {
                        for group in *groups {
                            present_groups.push((group, *leaf));
                        }
                    }
                    Some((_, None)) => {} // nested
                    None => any_absent = true,
                }
            }
            let has_nulls = any_absent
                || (field.is_nullable()
                    && (is_nested || present_groups.iter().any(|&(group, leaf)| nulls(group, leaf) != Some(0))));
            let col_range = (!is_nested).then(|| range_pairs(&present_groups, field.data_type())).flatten();
            columns.push((col_range, has_nulls));
        }

        let summary = Summary {
            files: found,
            schema_files,
            rows: row_groups.iter().map(|groups| rows(groups)).collect(),
            columns,
        };
        Files::new(&label, union_schema, summary, files)
    }

    /// As [`open`](Files::open), after another process has read all footers. Reads only the schema-defining footers.
    pub fn open_with(fetch: &dyn Fetch, path: &str, summary: Summary) -> Result<Files> {
        let mut files = files(&summary.files);
        if files.is_empty() || summary.schema_files.is_empty() {
            return Err(Error::internal("a summary without files"));
        }
        if summary.schema_files.iter().any(|&at| at >= files.len()) {
            return Err(Error::internal("a summary names a file out of range"));
        }
        load_footers(fetch, &mut files, &summary.schema_files)?;
        let (union_schema, _) = merge_schemas(&files, &summary.schema_files)?;
        let opened = Files::new(path, union_schema, summary, files)?;
        for &at in &opened.summary.schema_files {
            opened.check(at)?;
        }
        Ok(opened)
    }

    /// Fails unless the open file at this place has the row groups and compatible schema that the summary says.
    fn check(&self, at: usize) -> Result<()> {
        let file = &self.files[at];
        let meta = file.metadata()?;
        if rows(meta.metadata().row_groups()) != self.summary.rows[at] {
            return Err(Error::data(format!(
                "{}: it reads other inputs than the calling process: the footers differ",
                file.object
            )));
        }
        for field in meta.schema().fields() {
            let Ok(u_field) = self.union_schema.field_with_name(field.name()) else {
                return Err(Error::data(format!(
                    "{}: it reads other inputs than the calling process: unexpected column {}",
                    file.object,
                    field.name()
                )));
            };
            if u_field.data_type() != field.data_type() {
                return Err(Error::data(format!(
                    "{}: it reads other inputs than the calling process: column {} has type {} instead of {}",
                    file.object,
                    field.name(),
                    field.data_type(),
                    u_field.data_type()
                )));
            }
        }
        Ok(())
    }

    fn new(path: &str, union_schema: SchemaRef, summary: Summary, files: Vec<File>) -> Result<Files> {
        let fields = union_schema.fields();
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
            union_schema,
            grid: BlockGrid { axes: vec![Axis { starts }], item_axis: Some(0) },
            summary,
            files: Arc::new(files),
            items: Arc::new(items),
        })
    }

    /// What another process needs for [`open_with`](Files::open_with).
    pub fn summary(&self) -> &Summary {
        &self.summary
    }

    /// Validates that every requested column exists in the union schema and is not nested.
    fn check_wanted(&self, wanted: &Wanted) -> Result<()> {
        for name in wanted.columns.iter().chain(&wanted.extra) {
            let Some(col) = self.schema.column(name) else {
                return Err(Error::invalid(format!("{} has no column {name}", self.path)));
            };
            if col.data_type.is_nested() {
                return Err(Error::unsupported(format!("{}: the nested column {name}", self.path)));
            }
        }
        Ok(())
    }

    /// Returns deduplicated leaf indices present in `file` for all wanted columns (`wanted.columns` + `wanted.extra`).
    fn file_leaves(&self, file_idx: usize, wanted: &Wanted) -> Result<Vec<usize>> {
        let map = leaves_by_name(self.files[file_idx].metadata()?);
        let mut out = Vec::with_capacity(wanted.columns.len() + wanted.extra.len());
        for name in wanted.columns.iter().chain(&wanted.extra) {
            if let Some((_, Some(leaf))) = map.iter().find(|(n, _)| n == name)
                && !out.contains(leaf)
            {
                out.push(*leaf);
            }
        }
        Ok(out)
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

/// Discovers Parquet files across one or more paths, directories (including nested Hive partitions), or glob patterns.
fn discover(fetch: &dyn Fetch, paths: &[String]) -> Result<Vec<(String, u64)>> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<(String, u64)> = vec![];
    for path in paths {
        let matches = if has_glob(path) {
            let prefix = glob_prefix(path)?;
            let mut listed = fetch.list_recursive(&prefix)?;
            listed.retain(|(name, _)| glob_matches(path, name));
            listed
        } else {
            let listed = fetch.list(path)?;
            if matches!(&listed[..], [(only, _)] if only == path) {
                listed
            } else {
                let mut direct: Vec<_> = listed.into_iter().filter(|(name, _)| name.ends_with(".parquet")).collect();
                if direct.is_empty() {
                    direct = fetch
                        .list_recursive(path)?
                        .into_iter()
                        .filter(|(name, _)| name.ends_with(".parquet"))
                        .collect();
                }
                direct
            }
        };
        for (name, size) in matches {
            if seen.insert(name.clone()) {
                out.push((name, size));
            }
        }
    }
    Ok(out)
}

fn has_glob(path: &str) -> bool {
    path.contains(['*', '?', '['])
}

/// Static directory/prefix before the first glob metacharacter, suitable for `Fetch::list_recursive`.
fn glob_prefix(pattern: &str) -> Result<String> {
    let wild = pattern.find(['*', '?', '[']).unwrap_or(pattern.len());
    let static_part = &pattern[..wild];
    if let Some(rest) = pattern.strip_prefix("s3://") {
        let bucket_end = rest.find('/').map(|i| 5 + i).unwrap_or(pattern.len());
        if wild < bucket_end {
            return Err(Error::invalid(format!("{pattern}: glob wildcards cannot appear in the bucket name")));
        }
        return match static_part.rfind('/') {
            Some(slash) if slash >= bucket_end => Ok(pattern[..slash].to_string()),
            _ => Ok(pattern[..bucket_end].to_string()),
        };
    }
    match static_part.rfind('/') {
        Some(0) => Ok("/".to_string()),
        Some(slash) => Ok(static_part[..slash].to_string()),
        None => Ok(".".to_string()),
    }
}

/// Matches `candidate` against a glob `pattern` supporting `*`, `**`, `?`, and `[...]` character classes.
fn glob_matches(pattern: &str, candidate: &str) -> bool {
    let p_str = pattern.strip_prefix("./").unwrap_or(pattern);
    let c_str = candidate.strip_prefix("./").unwrap_or(candidate);
    let p: Vec<char> = p_str.chars().collect();
    let c: Vec<char> = c_str.chars().collect();
    let mut memo = vec![vec![None; c.len() + 1]; p.len() + 1];
    glob_dp(&p, &c, 0, 0, &mut memo)
}

fn glob_dp(p: &[char], c: &[char], pi: usize, ci: usize, memo: &mut [Vec<Option<bool>>]) -> bool {
    if let Some(ans) = memo[pi][ci] {
        return ans;
    }
    let ans = if pi == p.len() {
        ci == c.len()
    } else if p[pi] == '*' {
        if pi + 1 < p.len() && p[pi + 1] == '*' {
            // `**/` can match zero path segments (skip both `**` and `/`).
            let skip_slash = pi + 2 < p.len() && p[pi + 2] == '/' && glob_dp(p, c, pi + 3, ci, memo);
            skip_slash || glob_dp(p, c, pi + 2, ci, memo) || (ci < c.len() && glob_dp(p, c, pi, ci + 1, memo))
        } else {
            // Single `*` matches any characters except `/`.
            glob_dp(p, c, pi + 1, ci, memo) || (ci < c.len() && c[ci] != '/' && glob_dp(p, c, pi, ci + 1, memo))
        }
    } else if p[pi] == '?' {
        ci < c.len() && c[ci] != '/' && glob_dp(p, c, pi + 1, ci + 1, memo)
    } else if p[pi] == '['
        && let Some(close) = p[pi + 1..].iter().position(|&ch| ch == ']').map(|off| pi + 1 + off)
    {
        ci < c.len()
            && c[ci] != '/'
            && char_class_matches(&p[pi + 1..close], c[ci])
            && glob_dp(p, c, close + 1, ci + 1, memo)
    } else {
        ci < c.len() && p[pi] == c[ci] && glob_dp(p, c, pi + 1, ci + 1, memo)
    };
    memo[pi][ci] = Some(ans);
    ans
}

fn char_class_matches(class: &[char], ch: char) -> bool {
    let (negated, body) = match class.first() {
        Some('!' | '^') => (true, &class[1..]),
        _ => (false, class),
    };
    let mut matched = false;
    let mut i = 0;
    while i < body.len() {
        if i + 2 < body.len() && body[i + 1] == '-' {
            if body[i] <= ch && ch <= body[i + 2] {
                matched = true;
            }
            i += 3;
        } else {
            if body[i] == ch {
                matched = true;
            }
            i += 1;
        }
    }
    if negated { !matched } else { matched }
}

/// None of them is opened.
fn files(found: &[(String, u64)]) -> Vec<File> {
    found.iter().map(|(object, size)| File { object: object.as_str().into(), size: *size, metadata: None }).collect()
}

/// Loads footers for `files[places]` without requiring identical schemas (checked by [`merge_schemas`] or [`Files::check`]).
fn load_footers(fetch: &dyn Fetch, files: &mut [File], places: &[usize]) -> Result<()> {
    if places.is_empty() {
        return Ok(());
    }
    let named: Vec<_> = places.iter().map(|&at| (files[at].object.to_string(), files[at].size)).collect();
    for (&at, metadata) in places.iter().zip(footers(fetch, &named)?) {
        let metadata = ArrowReaderMetadata::try_new(Arc::new(metadata), Default::default()).map_err(data)?;
        files[at].metadata = Some(metadata);
    }
    Ok(())
}

/// Unions the Arrow schemas of `files[places]` by column name. Fails clearly if two files disagree on a column's type.
/// Also returns the minimal ordered list of file indices that together introduce every union column.
fn merge_schemas(files: &[File], places: &[usize]) -> Result<(SchemaRef, Vec<usize>)> {
    let mut fields: Vec<Field> = vec![];
    let mut first_file: Vec<usize> = vec![];
    let mut schema_files: Vec<usize> = vec![];
    for (seen_count, &at) in places.iter().enumerate() {
        let file = &files[at];
        let schema = file.metadata()?.schema();
        let mut introduced = false;
        for field in schema.fields() {
            if let Some(pos) = fields.iter().position(|f| f.name() == field.name()) {
                if fields[pos].data_type() != field.data_type() {
                    return Err(Error::unsupported(format!(
                        "{} and {} have different types for column {}: {} and {}",
                        files[first_file[pos]].object,
                        file.object,
                        field.name(),
                        fields[pos].data_type(),
                        field.data_type()
                    )));
                }
                if field.is_nullable() && !fields[pos].is_nullable() {
                    fields[pos] = fields[pos].clone().with_nullable(true);
                }
            } else {
                let nullable = field.is_nullable() || seen_count > 0;
                fields.push(field.as_ref().clone().with_nullable(nullable));
                first_file.push(at);
                introduced = true;
            }
        }
        for field in &mut fields {
            if !field.is_nullable() && schema.index_of(field.name()).is_err() {
                *field = field.clone().with_nullable(true);
            }
        }
        if introduced || schema_files.is_empty() {
            schema_files.push(at);
        }
    }
    Ok((Arc::new(Schema::new(fields)), schema_files))
}

/// Per column name in a file, the index of its leaf column chunk (`None` if nested).
fn leaves_by_name(metadata: &ArrowReaderMetadata) -> Vec<(String, Option<usize>)> {
    let descriptor = metadata.metadata().file_metadata().schema_descr();
    let roots: Vec<_> = (0..descriptor.num_columns()).map(|leaf| descriptor.get_column_root_idx(leaf)).collect();
    metadata
        .schema()
        .fields()
        .iter()
        .enumerate()
        .map(|(at, field)| {
            let leaf = (!field.data_type().is_nested()).then(|| roots.iter().position(|root| *root == at)).flatten();
            (field.name().clone(), leaf)
        })
        .collect()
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

/// The number of nulls, if the file states it.
fn nulls(group: &RowGroupMetaData, leaf: usize) -> Option<u64> {
    group.column(leaf).statistics()?.null_count_opt()
}

/// The smallest and largest value of an integer column over all row groups where the column is present, if each that
/// has a value states both. Any range is true of a column without values, and 0 to 0 is the smallest.
fn range_pairs(groups: &[(&RowGroupMetaData, usize)], data_type: &DataType) -> Option<(i64, i64)> {
    if !data_type.is_integer() {
        return None;
    }
    let of_group = |&(group, leaf): &(&RowGroupMetaData, usize)| {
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
    let has_values = |&&(group, leaf): &&(&RowGroupMetaData, usize)| {
        group.num_rows() > 0 && nulls(group, leaf) != Some(group.num_rows() as u64)
    };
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
        self.check_wanted(wanted)?;
        let per_file: Vec<Vec<usize>> =
            (0..self.files.len()).map(|f| self.file_leaves(f, wanted)).collect::<Result<_>>()?;
        let per_file_map: Vec<Vec<(String, Option<usize>)>> = if wanted.filter.is_some() {
            (0..self.files.len()).map(|f| Ok(leaves_by_name(self.files[f].metadata()?))).collect::<Result<_>>()?
        } else {
            vec![]
        };
        let mut out = Vec::with_capacity(self.items.len());
        for (item, &(file, group)) in self.items.iter().enumerate() {
            let rg = self.files[file].row_group(group)?;
            if let Some(filter) = &wanted.filter
                && !row_group_may_match(rg, &per_file_map[file], &self.schema, filter)
            {
                continue;
            }
            let bytes = per_file[file].iter().map(|&leaf| rg.column(leaf).byte_range().1).sum();
            out.push(Split { item: item as u32, blocks: vec![0], reads: vec![], decoded_bytes: bytes });
        }
        Ok(out)
    }

    fn load(&mut self, fetch: &dyn Fetch, items: &[u32]) -> Result<()> {
        let files = Arc::get_mut(&mut self.files);
        let files = files.ok_or_else(|| Error::internal("files with a decoder open no item"))?;
        let places: BTreeSet<_> = items.iter().map(|&item| self.items[item as usize].0).collect();
        let places: Vec<_> = places.into_iter().filter(|&at| files[at].metadata.is_none()).collect();
        load_footers(fetch, files, &places)?;
        places.into_iter().try_for_each(|at| self.check(at))
    }

    fn splits(&self, wanted: &Wanted, parts: &[Split]) -> Result<Vec<Split>> {
        self.check_wanted(wanted)?;
        let types: Vec<_> =
            wanted.columns.iter().chain(&wanted.extra).filter_map(|name| self.schema.column(name)).collect();
        let cell = |column: &&SchemaColumn| {
            let width = ValueType::from_arrow(&column.data_type)
                .map(|of| of.size())
                .or_else(|| column.data_type.primitive_width())
                .unwrap_or(16) as u64;
            width + column.missing as u64
        };
        let bytes_per_row: u64 = types.iter().map(cell).sum();
        let mut leaves_cache: Vec<Option<Vec<usize>>> = vec![None; self.files.len()];
        let mut out = Vec::with_capacity(parts.len());
        for part in parts {
            let (file_idx, group_idx) = self.items[part.item as usize];
            if leaves_cache[file_idx].is_none() {
                leaves_cache[file_idx] = Some(self.file_leaves(file_idx, wanted)?);
            }
            let leaves = leaves_cache[file_idx].as_deref().unwrap();
            let (file, group) = (&self.files[file_idx], self.files[file_idx].row_group(group_idx)?);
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
            out.push(Split {
                item: part.item,
                blocks: vec![0],
                reads: leaves.iter().map(chunk).collect::<Result<_>>()?,
                decoded_bytes: bytes_per_row.saturating_mul(rows),
            });
        }
        Ok(out)
    }

    fn decoder(&self, wanted: &Wanted) -> Result<Box<dyn Decoder>> {
        self.check_wanted(wanted)?;
        let col_specs: Vec<(String, DataType)> = wanted
            .columns
            .iter()
            .map(|name| {
                let col = self.schema.column(name).unwrap();
                (name.clone(), col.data_type.clone())
            })
            .collect();
        let extra_specs: Vec<(String, DataType)> = wanted
            .extra
            .iter()
            .map(|name| {
                let col = self.schema.column(name).unwrap();
                (name.clone(), col.data_type.clone())
            })
            .collect();
        let late_filter = match &wanted.filter {
            Some(expr) => LateFilter::try_new(&col_specs, extra_specs.len(), expr)?,
            None => None,
        };
        Ok(Box::new(RowGroups {
            files: self.files.clone(),
            items: self.items.clone(),
            col_specs,
            extra_specs,
            late_filter,
        }))
    }

    fn decoder_bytes(&self, wanted: &Wanted) -> u64 {
        // Batches and pages, which live for one batch.
        (wanted.columns.len() + wanted.extra.len()) as u64 * (BATCH_ROWS as u64 * 8 + (1 << 20))
    }
}

struct RowGroups {
    files: Arc<Vec<File>>,
    items: Arc<Vec<(usize, usize)>>,
    col_specs: Vec<(String, DataType)>,
    extra_specs: Vec<(String, DataType)>,
    late_filter: Option<LateFilter>,
}

impl RowGroups {
    /// Two-pass late-materialization decode:
    ///
    /// - **Fast path**: when the first single-column conjunct is a flat non-null dictionary-encoded
    ///   column, evaluates the predicate once against its dictionary, prunes empty row groups before
    ///   decompressing any data pages, runs subsequent conjunct stages only on surviving rows, and
    ///   gathers numeric payload columns directly via O(1) RLE bit-offset skipping.
    /// - **Fallback path**: for nullable, non-dictionary, or multi-column filters (and any non-numeric
    ///   or nullable payload columns such as `Utf8`/`Timestamp`), falls back cleanly to `parquet-rs`
    ///   with `RowSelection`.
    ///
    /// Returns `Ok(true)` if the row group was fully handled, or `Ok(false)` to fall back to single-pass decode.
    fn try_decode_filtered(
        &mut self,
        item: u32,
        group: usize,
        file: &File,
        fetched: &Fetched,
        map: &[(String, Option<usize>)],
        each: &mut dyn FnMut(&Chunk<'_>) -> Result<()>,
    ) -> Result<bool> {
        let Some(late) = self.late_filter.as_mut() else {
            return Ok(false);
        };
        let metadata = file.metadata()?;
        let failed = |e: String| Error::data(e).at(&file.object);
        let resolve_name = |name: &str| map.iter().find(|(n, _)| n == name).and_then(|(_, l)| *l);
        let resolve = |(name, _): &(String, DataType)| resolve_name(name);

        let rg = metadata.metadata().row_group(group);
        let total_rows = rg.num_rows().max(0) as usize;
        if total_rows == 0 {
            return Ok(true);
        }

        let col_leaves: Vec<Option<usize>> = self.col_specs.iter().map(resolve).collect();
        let extra_leaves: Vec<Option<usize>> = self.extra_specs.iter().map(resolve).collect();
        let fetched_arc = Arc::new(fetched.clone());

        // Attempt direct dictionary-pushed / sequential-conjunct Pass 1.
        let mut decoded_cols: Vec<Option<Values<'static>>> = vec![None; self.col_specs.len()];
        let mut kept_rows_opt: Option<Vec<u32>> = None;

        if let Some((first_stage, rest_stages)) = late.stages.split_first_mut()
            && let Some(first_leaf) = resolve_name(&first_stage.col_name)
        {
            let first_col_idx = self.col_specs.iter().position(|(n, _)| n == &first_stage.col_name);
            match try_dict_filter_column(
                fetched_arc.clone(),
                rg,
                first_leaf,
                &first_stage.data_type,
                item,
                &mut *first_stage.program,
                total_rows,
                BATCH_ROWS,
                first_col_idx.is_some(),
            )
            .map_err(|e| e.at(&file.object))?
            {
                FastFilterResult::TooMany => return Ok(false),
                FastFilterResult::Matched { mut kept_rows, values } => {
                    if kept_rows.is_empty() {
                        return Ok(true);
                    }
                    if let (Some(idx), Some(vals)) = (first_col_idx, values) {
                        decoded_cols[idx] = Some(vals);
                    }
                    // Evaluate any remaining single-column stages only on surviving rows.
                    let mut fast_ok = true;
                    for stage in rest_stages {
                        let Some(leaf) = resolve_name(&stage.col_name) else {
                            fast_ok = false;
                            break;
                        };
                        let Some(vals) =
                            try_gather_column(fetched_arc.clone(), rg, leaf, &stage.data_type, total_rows, &kept_rows)
                                .map_err(|e| e.at(&file.object))?
                        else {
                            fast_ok = false;
                            break;
                        };
                        let mask = eval_single_column_mask(item, &vals, &mut *stage.program)?;
                        let next_kept = compact_rows_and_decoded(&mut kept_rows, &mut decoded_cols, &mask);
                        if next_kept == 0 {
                            return Ok(true);
                        }
                        if let Some(idx) = self.col_specs.iter().position(|(n, _)| n == &stage.col_name) {
                            decoded_cols[idx] = Some(compact_values(&vals, &mask, next_kept));
                        }
                    }
                    // Evaluate optional multi-column residual predicate only on surviving rows.
                    if fast_ok && let Some(res) = late.residual.as_mut() {
                        let mut res_vals: Vec<Values<'static>> = Vec::with_capacity(res.specs.len());
                        for (name, dt) in &res.specs {
                            if let Some(idx) = self.col_specs.iter().position(|(n, _)| n == name)
                                && let Some(existing) = &decoded_cols[idx]
                            {
                                res_vals.push(existing.clone());
                            } else if let Some(leaf) = resolve_name(name)
                                && let Some(vals) =
                                    try_gather_column(fetched_arc.clone(), rg, leaf, dt, total_rows, &kept_rows)
                                        .map_err(|e| e.at(&file.object))?
                            {
                                if let Some(idx) = self.col_specs.iter().position(|(n, _)| n == name) {
                                    decoded_cols[idx] = Some(vals.clone());
                                }
                                res_vals.push(vals);
                            } else {
                                fast_ok = false;
                                break;
                            }
                        }
                        if fast_ok {
                            let len = kept_rows.len();
                            let cols: Vec<Column<'_>> =
                                res_vals.iter().map(|v| Column::dense(v.slice(0..len), 1)).collect();
                            let chunk = Chunk {
                                item,
                                block: 0,
                                offset: Shape::zeros(1),
                                shape: Shape::new(&[len as u32]),
                                selected: None,
                                columns: cols,
                                extra: vec![],
                            };
                            let mut mask = vec![0u8; len];
                            res.program.run(&chunk, &mut |_, strip| {
                                match strip.selected {
                                    Some(sel) => mask[strip.cells.clone()].copy_from_slice(sel),
                                    None => mask[strip.cells.clone()].fill(1),
                                }
                                Ok(())
                            })?;
                            if compact_rows_and_decoded(&mut kept_rows, &mut decoded_cols, &mask) == 0 {
                                return Ok(true);
                            }
                        }
                    }
                    if fast_ok {
                        kept_rows_opt = Some(kept_rows);
                    } else {
                        decoded_cols.fill(None);
                    }
                }
                FastFilterResult::Unsupported => {}
            }
        }

        // Fallback Pass 1 using parquet-rs Arrow reader when direct dictionary filtering did not apply.
        let mut arrow_filter_batch: Option<RecordBatch> = None;
        let mut arrow_filter_leaves: Vec<usize> = Vec::new();
        let kept_rows = match kept_rows_opt {
            Some(rows) => rows,
            None => {
                let filter_col_leaves: Vec<Option<usize>> = late.specs.iter().map(resolve).collect();
                arrow_filter_leaves = filter_col_leaves.iter().flatten().copied().collect();
                arrow_filter_leaves.sort_unstable();
                arrow_filter_leaves.dedup();
                if arrow_filter_leaves.is_empty() {
                    return Ok(false);
                }
                let has_payload =
                    col_leaves.iter().chain(&extra_leaves).flatten().any(|leaf| !arrow_filter_leaves.contains(leaf));
                if !has_payload {
                    return Ok(false);
                }
                let filter_places: Vec<Option<usize>> = filter_col_leaves
                    .iter()
                    .map(|leaf| leaf.map(|l| arrow_filter_leaves.iter().position(|&other| other == l).unwrap()))
                    .collect();

                let schema_descr = metadata.metadata().file_metadata().schema_descr();
                let filter_mask = ProjectionMask::leaves(schema_descr, arrow_filter_leaves.clone());
                let filter_reader =
                    ParquetRecordBatchReaderBuilder::new_with_metadata(fetched.clone(), metadata.clone())
                        .with_row_groups(vec![group])
                        .with_projection(filter_mask)
                        .with_batch_size(BATCH_ROWS)
                        .build()
                        .map_err(|e| failed(e.to_string()))?;

                let mut rows: Vec<u32> = Vec::new();
                let mut kept_filter_batches = Vec::new();
                let mut row_base = 0u32;

                for (batch_idx, batch) in filter_reader.enumerate() {
                    let batch = batch.map_err(|e| failed(e.to_string()))?;
                    let nrows = batch.num_rows();
                    let shape = Shape::new(&[nrows as u32]);
                    let f_cols: Vec<Column<'_>> = filter_places
                        .iter()
                        .zip(&late.specs)
                        .map(|(at, (_, dt))| match at {
                            Some(at) => cells(batch.column(*at)),
                            None => null_column(dt, nrows),
                        })
                        .collect::<Result<_>>()?;
                    let chunk = Chunk {
                        item,
                        block: 0,
                        offset: Shape::zeros(1),
                        shape,
                        selected: None,
                        columns: f_cols,
                        extra: vec![],
                    };
                    let mut mask = vec![0u8; nrows];
                    late.program.run(&chunk, &mut |_, strip| {
                        match strip.selected {
                            Some(sel) => mask[strip.cells.clone()].copy_from_slice(sel),
                            None => mask[strip.cells.clone()].fill(1),
                        }
                        Ok(())
                    })?;
                    let prev_len = rows.len();
                    for (i, &k) in mask.iter().enumerate() {
                        if k != 0 {
                            rows.push(row_base + i as u32);
                        }
                    }
                    let batch_kept = rows.len() - prev_len;
                    row_base += nrows as u32;

                    if batch_idx == 0 && total_rows > BATCH_ROWS && batch_kept * 10 > nrows * 7 {
                        return Ok(false);
                    }
                    if rows.len() > MAX_BUFFERED_FILTER_ROWS || (total_rows > BATCH_ROWS && rows.len() * 2 > total_rows)
                    {
                        return Ok(false);
                    }
                    if batch_kept > 0 {
                        kept_filter_batches.push(compact_batch(&batch, &mask)?);
                    }
                }
                if rows.is_empty() {
                    return Ok(true);
                }
                arrow_filter_batch = concat_filter_batches(&kept_filter_batches)?;
                rows
            }
        };

        // Pass 2: gather remaining numeric columns directly via FastRle::skip / PLAIN,
        // and collect any nullable/exotic/extra columns for parquet-rs RowSelection fallback.
        let mut arrow_payload_leaves: Vec<usize> = Vec::new();
        for (i, (leaf, (_, dt))) in col_leaves.iter().zip(&self.col_specs).enumerate() {
            if decoded_cols[i].is_some() {
                continue;
            }
            let Some(leaf) = *leaf else { continue };
            if arrow_filter_batch.is_some() && arrow_filter_leaves.contains(&leaf) {
                continue;
            }
            if let Some(vals) = try_gather_column(fetched_arc.clone(), rg, leaf, dt, total_rows, &kept_rows)
                .map_err(|e| e.at(&file.object))?
            {
                decoded_cols[i] = Some(vals);
            } else {
                arrow_payload_leaves.push(leaf);
            }
        }
        for leaf in extra_leaves.iter().flatten() {
            if !(arrow_filter_batch.is_some() && arrow_filter_leaves.contains(leaf)) {
                arrow_payload_leaves.push(*leaf);
            }
        }
        arrow_payload_leaves.sort_unstable();
        arrow_payload_leaves.dedup();

        // Fast emit path: every requested column was decoded directly with zero Arrow overhead.
        if arrow_payload_leaves.is_empty() && arrow_filter_batch.is_none() {
            let total_kept = kept_rows.len();
            let mut cursor = 0usize;
            while cursor < total_kept {
                let nrows = (total_kept - cursor).min(BATCH_ROWS);
                let range = cursor..cursor + nrows;
                let shape = Shape::new(&[nrows as u32]);
                let columns: Vec<Column<'_>> = decoded_cols
                    .iter()
                    .zip(&self.col_specs)
                    .map(|(vals, (_, dt))| match vals {
                        Some(v) => Ok(Column::dense(v.slice(range.clone()), 1)),
                        None => null_column(dt, nrows),
                    })
                    .collect::<Result<_>>()?;
                let extra: Vec<ArrayRef> = self.extra_specs.iter().map(|(_, dt)| new_null_array(dt, nrows)).collect();
                each(&Chunk {
                    item,
                    block: 0,
                    offset: Shape::new(&[cursor as u32]),
                    shape,
                    selected: None,
                    columns,
                    extra,
                })?;
                cursor += nrows;
            }
            return Ok(true);
        }

        // Mixed emit path: zip direct-decoded numeric columns with Arrow fallback / extra columns.
        enum Origin {
            Direct(usize),
            ArrowFilter(usize),
            ArrowPayload(usize),
            Missing,
        }
        let col_origins: Vec<Origin> = col_leaves
            .iter()
            .enumerate()
            .map(|(i, leaf)| {
                if decoded_cols[i].is_some() {
                    return Origin::Direct(i);
                }
                match leaf {
                    Some(l) => {
                        if arrow_filter_batch.is_some()
                            && let Some(pos) = arrow_filter_leaves.iter().position(|&f| f == *l)
                        {
                            Origin::ArrowFilter(pos)
                        } else if let Some(pos) = arrow_payload_leaves.iter().position(|&p| p == *l) {
                            Origin::ArrowPayload(pos)
                        } else {
                            Origin::Missing
                        }
                    }
                    None => Origin::Missing,
                }
            })
            .collect();
        enum ExtraOrigin {
            ArrowFilter(usize),
            ArrowPayload(usize),
            Missing,
        }
        let extra_origins: Vec<ExtraOrigin> = extra_leaves
            .iter()
            .map(|leaf| match leaf {
                Some(l) => {
                    if arrow_filter_batch.is_some()
                        && let Some(pos) = arrow_filter_leaves.iter().position(|&f| f == *l)
                    {
                        ExtraOrigin::ArrowFilter(pos)
                    } else if let Some(pos) = arrow_payload_leaves.iter().position(|&p| p == *l) {
                        ExtraOrigin::ArrowPayload(pos)
                    } else {
                        ExtraOrigin::Missing
                    }
                }
                None => ExtraOrigin::Missing,
            })
            .collect();

        if arrow_payload_leaves.is_empty() {
            let filter_batch = arrow_filter_batch.as_ref().expect("checked above");
            let total_kept = kept_rows.len();
            let mut cursor = 0usize;
            while cursor < total_kept {
                let nrows = (total_kept - cursor).min(BATCH_ROWS);
                let range = cursor..cursor + nrows;
                let filter_slice = filter_batch.slice(cursor, nrows);
                let shape = Shape::new(&[nrows as u32]);
                let columns: Vec<Column<'_>> = col_origins
                    .iter()
                    .zip(&self.col_specs)
                    .map(|(origin, (_, dt))| match origin {
                        Origin::Direct(i) => {
                            Ok(Column::dense(decoded_cols[*i].as_ref().unwrap().slice(range.clone()), 1))
                        }
                        Origin::ArrowFilter(at) => cells(filter_slice.column(*at)),
                        Origin::ArrowPayload(_) | Origin::Missing => null_column(dt, nrows),
                    })
                    .collect::<Result<_>>()?;
                let extra: Vec<ArrayRef> = extra_origins
                    .iter()
                    .zip(&self.extra_specs)
                    .map(|(origin, (_, dt))| match origin {
                        ExtraOrigin::ArrowFilter(at) => filter_slice.column(*at).clone(),
                        ExtraOrigin::ArrowPayload(_) | ExtraOrigin::Missing => new_null_array(dt, nrows),
                    })
                    .collect();
                each(&Chunk {
                    item,
                    block: 0,
                    offset: Shape::new(&[cursor as u32]),
                    shape,
                    selected: None,
                    columns,
                    extra,
                })?;
                cursor += nrows;
            }
            return Ok(true);
        }

        let schema_descr = metadata.metadata().file_metadata().schema_descr();
        let payload_mask = ProjectionMask::leaves(schema_descr, arrow_payload_leaves);
        let payload_reader = ParquetRecordBatchReaderBuilder::new_with_metadata(fetched.clone(), metadata.clone())
            .with_row_groups(vec![group])
            .with_projection(payload_mask)
            .with_row_selection(selection_from_kept_rows(&kept_rows, total_rows))
            .with_batch_size(BATCH_ROWS)
            .build()
            .map_err(|e| failed(e.to_string()))?;

        let mut cursor = 0usize;
        let mut offset = Shape::zeros(1);
        for payload_batch in payload_reader {
            let payload_batch = payload_batch.map_err(|e| failed(e.to_string()))?;
            let nrows = payload_batch.num_rows();
            if nrows == 0 {
                continue;
            }
            let range = cursor..cursor + nrows;
            let filter_slice = arrow_filter_batch.as_ref().map(|b| b.slice(cursor, nrows));
            cursor += nrows;
            let shape = Shape::new(&[nrows as u32]);
            let columns: Vec<Column<'_>> = col_origins
                .iter()
                .zip(&self.col_specs)
                .map(|(origin, (_, dt))| match origin {
                    Origin::Direct(i) => Ok(Column::dense(decoded_cols[*i].as_ref().unwrap().slice(range.clone()), 1)),
                    Origin::ArrowFilter(at) => cells(filter_slice.as_ref().unwrap().column(*at)),
                    Origin::ArrowPayload(at) => cells(payload_batch.column(*at)),
                    Origin::Missing => null_column(dt, nrows),
                })
                .collect::<Result<_>>()?;
            let extra: Vec<ArrayRef> = extra_origins
                .iter()
                .zip(&self.extra_specs)
                .map(|(origin, (_, dt))| match origin {
                    ExtraOrigin::ArrowFilter(at) => filter_slice.as_ref().unwrap().column(*at).clone(),
                    ExtraOrigin::ArrowPayload(at) => payload_batch.column(*at).clone(),
                    ExtraOrigin::Missing => new_null_array(dt, nrows),
                })
                .collect();
            each(&Chunk { item, block: 0, offset, shape, selected: None, columns, extra })?;
            offset = offset.plus(&shape);
        }
        Ok(true)
    }
}

/// Compacts `kept_rows` and any already-decoded columns according to a `0`/`1` `mask`, returning the
/// new count of surviving rows.
fn compact_rows_and_decoded(
    kept_rows: &mut Vec<u32>,
    decoded_cols: &mut [Option<Values<'static>>],
    mask: &[u8],
) -> usize {
    let mut write = 0usize;
    for i in 0..kept_rows.len() {
        if mask[i] != 0 {
            kept_rows[write] = kept_rows[i];
            write += 1;
        }
    }
    kept_rows.truncate(write);
    if write == 0 {
        return 0;
    }
    for slot in decoded_cols.iter_mut() {
        if let Some(vals) = slot.as_ref() {
            *slot = Some(compact_values(vals, mask, write));
        }
    }
    write
}

impl Decoder for RowGroups {
    fn decode(
        &mut self,
        split: &Split,
        index: usize,
        bytes: &[Bytes],
        each: &mut dyn FnMut(&Chunk<'_>) -> Result<()>,
    ) -> Result<()> {
        let (file_idx, group) = self.items[split.item as usize];
        let files = self.files.clone();
        let file = &files[file_idx];
        let failed = |e: String| Error::data(e).at(&file.object);
        let parts = split.reads[split.reads_of(index)].iter().zip(bytes);
        let parts = parts.filter_map(|(read, bytes)| Some((read.range.as_ref()?.start, bytes.clone()))).collect();
        let metadata = file.metadata()?;
        let map = leaves_by_name(metadata);
        let fetched = Fetched { size: file.size, parts };

        if self.try_decode_filtered(split.item, group, file, &fetched, &map, each)? {
            return Ok(());
        }

        let resolve = |(name, _): &(String, DataType)| map.iter().find(|(n, _)| n == name).and_then(|(_, l)| *l);
        let col_leaves: Vec<Option<usize>> = self.col_specs.iter().map(resolve).collect();
        let extra_leaves: Vec<Option<usize>> = self.extra_specs.iter().map(resolve).collect();
        let mut all_leaves: Vec<usize> = col_leaves.iter().chain(&extra_leaves).flatten().copied().collect();
        all_leaves.sort_unstable();
        all_leaves.dedup();
        let place = |leaf: Option<usize>| leaf.map(|l| all_leaves.iter().position(|&other| other == l).unwrap_or(0));
        let col_places: Vec<Option<usize>> = col_leaves.into_iter().map(place).collect();
        let extra_places: Vec<Option<usize>> = extra_leaves.into_iter().map(place).collect();

        let mask = ProjectionMask::leaves(metadata.metadata().file_metadata().schema_descr(), all_leaves);
        let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(fetched, metadata.clone())
            .with_row_groups(vec![group])
            .with_projection(mask)
            .with_batch_size(BATCH_ROWS)
            .build()
            .map_err(|e| failed(e.to_string()))?;
        let mut offset = Shape::zeros(1);
        for batch in reader {
            let batch = batch.map_err(|e| failed(e.to_string()))?;
            let nrows = batch.num_rows();
            let shape = Shape::new(&[nrows as u32]);
            let columns: Vec<Column<'_>> = col_places
                .iter()
                .zip(&self.col_specs)
                .map(|(at, (_, dt))| match at {
                    Some(at) => cells(batch.column(*at)),
                    None => null_column(dt, nrows),
                })
                .collect::<Result<_>>()?;
            let extra: Vec<ArrayRef> = extra_places
                .iter()
                .zip(&self.extra_specs)
                .map(|(at, (_, dt))| match at {
                    Some(at) => batch.column(*at).clone(),
                    None => new_null_array(dt, nrows),
                })
                .collect();
            each(&Chunk { item: split.item, block: 0, offset, shape, selected: None, columns, extra })?;
            offset = offset.plus(&shape);
        }
        Ok(())
    }
}

/// An all-null numeric/bool column emitted when a file omits an optional union column.
fn null_column(data_type: &DataType, len: usize) -> Result<Column<'static>> {
    let Some(vt) = ValueType::from_arrow(data_type) else {
        return Err(Error::unsupported(format!("Parquet columns of type {data_type}")));
    };
    let values = Values::zeros(vt, len);
    let valid = (len > 0).then(|| Cow::Owned(vec![0u8; len]));
    Ok(Column { valid, ..Column::dense(values, 1) })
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
#[derive(Clone)]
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glob_matching_rules() {
        assert!(glob_matches("*.parquet", "a.parquet"));
        assert!(glob_matches("*.parquet", "./a.parquet"));
        assert!(!glob_matches("*.parquet", "sub/a.parquet"));
        assert!(glob_matches("data/**/*.parquet", "data/a.parquet"));
        assert!(glob_matches("data/**/*.parquet", "data/year=2024/month=01/part.parquet"));
        assert!(glob_matches("s3://bucket/hits_1*.parquet", "s3://bucket/hits_10.parquet"));
        assert!(!glob_matches("s3://bucket/hits_1*.parquet", "s3://bucket/hits_20.parquet"));
        assert!(glob_matches("part_?.parquet", "part_3.parquet"));
        assert!(!glob_matches("part_?.parquet", "part_33.parquet"));
        assert!(glob_matches("part_[1-3].parquet", "part_2.parquet"));
        assert!(!glob_matches("part_[1-3].parquet", "part_4.parquet"));
        assert!(glob_matches("part_[!1-3].parquet", "part_9.parquet"));
    }

    #[test]
    fn glob_prefix_extraction() {
        assert_eq!(glob_prefix("s3://bucket/dir/hits_1*.parquet").unwrap(), "s3://bucket/dir");
        assert_eq!(glob_prefix("s3://bucket/hits_*.parquet").unwrap(), "s3://bucket");
        assert_eq!(glob_prefix("/tmp/data/**/*.parquet").unwrap(), "/tmp/data");
        assert_eq!(glob_prefix("*.parquet").unwrap(), ".");
        assert!(glob_prefix("s3://my*bucket/a.parquet").is_err());
    }
}
