//! VirtualiZarr `ManifestStore` and Kerchunk Parquet virtual chunk reference readers.
//!
//! Both formats resolve chunk coordinates to `(object_uri, offset, length)` byte ranges (or inline
//! encoded bytes) and delegate schema, grid, coordinate loading, and `zarrs` codec decoding to
//! [`crate::read::Group`].

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use arrow::array::{Array, AsArray, RecordBatch};
use arrow::datatypes::{DataType, Int64Type, UInt64Type};
use bytes::Bytes;
use nautilus_core::plan::Literal;
use nautilus_core::{Error, Fetch, ReadRange, Result};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{Map, Value};

use crate::metadata;
use crate::read::{ChunkSource, Group, Member, whole};

/// One resolved chunk location in a virtual or Icechunk array.
#[derive(Clone, Debug)]
pub(crate) enum ChunkRef {
    /// Byte range `[offset, offset + length)` inside `object` (`s3://`, `http(s)://`, or local path).
    Range { object: Arc<str>, offset: u64, length: u64 },
    /// Whole object read (when Kerchunk omits byte range / sets `size == 0`).
    Whole { object: Arc<str>, size: u64 },
    /// Inline encoded chunk bytes (no object-store read required).
    Inline(Bytes),
}

/// Per-array virtual/Icechunk chunk lookup table keyed by C-order (row-major) flat chunk index.
#[derive(Clone, Debug, Default)]
pub(crate) struct ArrayRefs {
    pub(crate) chunks: HashMap<u64, ChunkRef>,
}

/// Normalizes a virtual chunk URL (`file:///abs/path` -> `/abs/path`, preserving `s3://`, `http://`,
/// `https://`, and local paths) and rejects path traversal segments in `file://` URLs.
pub(crate) fn normalize_chunk_uri(raw: &str) -> Result<String> {
    if let Some(rest) = raw.strip_prefix("file://") {
        let path = rest.strip_prefix("localhost").unwrap_or(rest);
        if path.split('/').any(|seg| seg == "..") {
            return Err(Error::invalid(format!("{raw}: virtual chunk file:// URL cannot contain '..'")));
        }
        return Ok(path.to_string());
    }
    Ok(raw.to_string())
}

/// Checks `url` against an explicit list of allowed URL prefixes (used by Icechunk virtual chunk
/// containers and optional VirtualiZarr allowlists).
pub(crate) fn check_allowed_prefix(url: &str, allowed: &[String]) -> Result<()> {
    let normalized = normalize_chunk_uri(url)?;
    let matches = allowed.iter().any(|prefix| {
        let norm_prefix = normalize_chunk_uri(prefix).unwrap_or_else(|_| prefix.clone());
        url.starts_with(prefix.as_str()) || normalized.starts_with(norm_prefix.as_str())
    });
    if !matches {
        return Err(Error::invalid(format!(
            "{url}: virtual chunk location is not authorized by any configured virtual chunk container"
        )));
    }
    Ok(())
}

/// Opens an in-memory VirtualiZarr `ManifestStore` serialized as `metadata_json` + an Arrow `RecordBatch`
/// manifest table (`array`, `chunk_index`, `path`, `offset`, `length`, optional `inline`).
pub(crate) fn open_virtual_manifest(
    fetch: &dyn Fetch,
    label: &str,
    metadata_json: &str,
    manifest: &RecordBatch,
    used: &[String],
    missing: Option<Literal>,
    include_coords: bool,
) -> Result<Group> {
    let root: Value = serde_json::from_str(metadata_json)
        .map_err(|e| Error::invalid(format!("{label}: invalid virtual manifest metadata JSON: {e}")))?;
    let arrays_obj = root["arrays"]
        .as_object()
        .ok_or_else(|| Error::invalid(format!("{label}: virtual manifest metadata missing 'arrays' object")))?;

    let mut members: Vec<Member> = Vec::with_capacity(arrays_obj.len());
    for (name, doc) in arrays_obj {
        members.push((name.clone(), doc.clone()));
    }
    let spatial = metadata::parse_spatial_ref(&root["attributes"]);

    let refs = parse_manifest_table(label, manifest)?;
    let effective_used: Vec<String> =
        if used.is_empty() { members.iter().map(|(n, _)| n.clone()).collect() } else { used.to_vec() };
    Group::from_members_with_source(
        fetch,
        label,
        &members,
        spatial,
        ChunkSource::Refs { arrays: Arc::new(refs) },
        &effective_used,
        missing,
        include_coords,
    )
}

fn parse_manifest_table(label: &str, batch: &RecordBatch) -> Result<HashMap<String, ArrayRefs>> {
    let schema = batch.schema();
    let col_idx = |name: &str| {
        schema.index_of(name).map_err(|_| Error::invalid(format!("{label}: manifest table missing column '{name}'")))
    };
    let arr_col = batch.column(col_idx("array")?);
    let idx_col = batch.column(col_idx("chunk_index")?);
    let path_col = batch.column(col_idx("path")?);
    let off_col = batch.column(col_idx("offset")?);
    let len_col = batch.column(col_idx("length")?);
    let inline_col = schema.index_of("inline").ok().map(|i| batch.column(i));

    let mut out: HashMap<String, ArrayRefs> = HashMap::new();
    let mut interned: HashMap<String, Arc<str>> = HashMap::new();

    for row in 0..batch.num_rows() {
        let Some(arr_name) = str_at(arr_col.as_ref(), row) else { continue };
        let Some(chunk_idx) = u64_at(idx_col.as_ref(), row) else {
            return Err(Error::data(format!("{label}: manifest row {row} has invalid chunk_index")));
        };
        let entry = out.entry(arr_name.to_string()).or_default();

        if let Some(inline) = inline_col
            && let Some(bytes) = binary_at(inline.as_ref(), row)
        {
            entry.chunks.insert(chunk_idx, ChunkRef::Inline(Bytes::copy_from_slice(bytes)));
            continue;
        }
        let Some(raw_path) = str_at(path_col.as_ref(), row) else { continue };
        if raw_path.is_empty() {
            continue;
        }
        let norm = normalize_chunk_uri(raw_path)?;
        let obj = interned.entry(norm.clone()).or_insert_with(|| norm.as_str().into()).clone();
        let offset = u64_at(off_col.as_ref(), row).unwrap_or(0);
        let length = u64_at(len_col.as_ref(), row).unwrap_or(0);
        let cref = if length > 0 {
            ChunkRef::Range { object: obj, offset, length }
        } else {
            ChunkRef::Whole { object: obj, size: 1 << 20 }
        };
        entry.chunks.insert(chunk_idx, cref);
    }
    Ok(out)
}

/// Checks whether `path` is a Kerchunk Parquet reference directory (has `.zmetadata` and at least one
/// `<array>/refs.0.parq` table).
pub(crate) fn is_kerchunk_parquet(fetch: &dyn Fetch, path: &str, zmetadata_bytes: &[u8]) -> bool {
    let Ok(doc) = serde_json::from_slice::<Value>(zmetadata_bytes) else { return false };
    if doc.get("record_size").is_some() {
        return true;
    }
    let Some(meta) = doc.get("metadata").and_then(Value::as_object) else { return false };
    let base = path.trim_end_matches('/');
    // Probe whether the first array in `.zmetadata` has a `refs.0.parq` file.
    for key in meta.keys() {
        if let Some(arr) = key.strip_suffix("/.zarray")
            && !arr.contains('/')
        {
            let probe = whole(format!("{base}/{arr}/refs.0.parq"), 4096);
            if let Ok(res) = fetch.read(&[probe])
                && !res.is_empty()
                && !res[0].is_empty()
            {
                return true;
            }
            break;
        }
    }
    false
}

/// Opens a Kerchunk Parquet reference store (`vds.vz.to_kerchunk(path, format="parquet")` or
/// `kerchunk.df.refs_to_dataframe`).
///
/// Supports both Zarr v2 `.zmetadata` (automatically converted to Zarr v3 metadata + codecs via
/// `zarrs::convert::array_metadata_v2_to_v3`) and Zarr v3 `zarr.json` consolidated metadata.
pub(crate) fn open_kerchunk_parquet(
    fetch: &dyn Fetch,
    path: &str,
    used: &[String],
    missing: Option<Literal>,
    include_coords: bool,
) -> Result<Group> {
    let base = path.trim_end_matches('/');
    let zmeta_path = format!("{base}/.zmetadata");
    let zmeta_bytes = fetch.read(&[whole(zmeta_path.clone(), 1 << 20)])?.remove(0);
    if zmeta_bytes.is_empty() {
        return Err(Error::invalid(format!("{path} is not a Kerchunk Parquet store: missing .zmetadata")));
    }
    let doc: Value = serde_json::from_slice(&zmeta_bytes).map_err(|e| Error::data(format!("{zmeta_path}: {e}")))?;
    let record_size = doc["record_size"].as_u64().unwrap_or(10_000);
    let meta =
        doc["metadata"].as_object().ok_or_else(|| Error::data(format!("{zmeta_path}: missing 'metadata' object")))?;

    let root_attrs = meta.get(".zattrs").cloned().unwrap_or(Value::Object(Map::new()));
    let spatial = metadata::parse_spatial_ref(&root_attrs);

    // Group `.zarray` / `.zattrs` (or Zarr v3 `zarr.json`) per direct child array name.
    let mut zarrays: BTreeMap<String, Value> = BTreeMap::new();
    let mut zattrs_map: HashMap<String, Value> = HashMap::new();
    let mut v3_docs: BTreeMap<String, Value> = BTreeMap::new();
    for (key, val) in meta {
        if let Some(arr) = key.strip_suffix("/.zarray") {
            if !arr.contains('/') {
                zarrays.insert(arr.to_string(), parse_json_or_string(val)?);
            }
        } else if let Some(arr) = key.strip_suffix("/.zattrs") {
            if !arr.contains('/') {
                zattrs_map.insert(arr.to_string(), parse_json_or_string(val)?);
            }
        } else if let Some(arr) = key.strip_suffix("/zarr.json")
            && !arr.contains('/')
        {
            v3_docs.insert(arr.to_string(), parse_json_or_string(val)?);
        }
    }

    let mut members: Vec<Member> = Vec::new();
    for (name, v3) in v3_docs {
        members.push((name, v3));
    }
    for (name, zarray) in zarrays {
        if members.iter().any(|(n, _)| n == &name) {
            continue;
        }
        let attrs = zattrs_map.get(&name);
        let v3 = metadata::v2_to_v3_document(&zarray, attrs, None).map_err(|e| e.at(format!("{path}/{name}")))?;
        members.push((name, v3));
    }
    if members.is_empty() {
        return Err(Error::invalid(format!("{path}: Kerchunk Parquet store contains no arrays")));
    }

    // Determine which arrays' `refs.*.parq` files we need (requested arrays + 1-D coordinates).
    let effective_used: Vec<String> =
        if used.is_empty() { members.iter().map(|(n, _)| n.clone()).collect() } else { used.to_vec() };
    let mut needed_arrays: Vec<String> = Vec::new();
    for (name, mdoc) in &members {
        let is_coord = metadata::extent(mdoc).is_some_and(|(_, dims)| dims == [name.as_str()]);
        if effective_used.iter().any(|u| u == name) || (include_coords && is_coord) || is_coord {
            needed_arrays.push(name.clone());
        }
    }

    // List and fetch `refs.<k>.parq` for all needed arrays in parallel.
    let mut parq_jobs: Vec<(String, u64, ReadRange)> = Vec::new();
    for arr_name in &needed_arrays {
        let arr_dir = format!("{base}/{arr_name}");
        let mut ref_files: Vec<(u64, String, u64)> = Vec::new();
        if let Ok(entries) = fetch.list(&arr_dir) {
            for (obj_path, size) in entries {
                if let Some(part_idx) = parse_ref_parq_index(&obj_path) {
                    ref_files.push((part_idx, obj_path, size));
                }
            }
        }
        if ref_files.is_empty() {
            // Fallback for HTTP or stores without directory listing: probe `refs.0.parq`.
            ref_files.push((0, format!("{arr_dir}/refs.0.parq"), 1 << 20));
        }
        ref_files.sort_by_key(|(idx, _, _)| *idx);
        for (part_idx, obj_path, size) in ref_files {
            parq_jobs.push((arr_name.clone(), part_idx, whole(obj_path, size.max(4096))));
        }
    }

    let reads: Vec<ReadRange> = parq_jobs.iter().map(|(_, _, r)| r.clone()).collect();
    let payloads = if reads.is_empty() { vec![] } else { fetch.read(&reads)? };

    let mut refs: HashMap<String, ArrayRefs> = HashMap::new();
    let mut interned: HashMap<String, Arc<str>> = HashMap::new();
    for ((arr_name, part_idx, read), bytes) in parq_jobs.into_iter().zip(payloads) {
        if bytes.is_empty() {
            continue;
        }
        let base_chunk_idx = part_idx.saturating_mul(record_size);
        let entry = refs.entry(arr_name).or_default();
        read_kerchunk_parq_file(&read.object, bytes, base_chunk_idx, entry, &mut interned)?;
    }

    Group::from_members_with_source(
        fetch,
        path,
        &members,
        spatial,
        ChunkSource::Refs { arrays: Arc::new(refs) },
        &effective_used,
        missing,
        include_coords,
    )
}

fn parse_json_or_string(val: &Value) -> Result<Value> {
    match val {
        Value::String(s) => serde_json::from_str(s).map_err(|e| Error::data(format!("invalid embedded JSON: {e}"))),
        other => Ok(other.clone()),
    }
}

fn parse_ref_parq_index(path: &str) -> Option<u64> {
    let fname = path.rsplit('/').next()?;
    let mid = fname.strip_prefix("refs.")?.strip_suffix(".parq")?;
    mid.parse::<u64>().ok()
}

fn read_kerchunk_parq_file(
    label: &str,
    bytes: Bytes,
    base_chunk_idx: u64,
    out: &mut ArrayRefs,
    interned: &mut HashMap<String, Arc<str>>,
) -> Result<()> {
    let reader = ParquetRecordBatchReaderBuilder::try_new(bytes)
        .map_err(|e| Error::data(format!("{label}: {e}")))?
        .with_batch_size(65_536)
        .build()
        .map_err(|e| Error::data(format!("{label}: {e}")))?;

    let mut row_cursor = base_chunk_idx;
    for batch in reader {
        let batch = batch.map_err(|e| Error::data(format!("{label}: {e}")))?;
        let schema = batch.schema();
        let path_col = schema.index_of("path").ok().map(|i| batch.column(i));
        let off_col = schema.index_of("offset").ok().map(|i| batch.column(i));
        let size_col = schema.index_of("size").ok().map(|i| batch.column(i));
        let raw_col = schema.index_of("raw").ok().map(|i| batch.column(i));

        for r in 0..batch.num_rows() {
            let chunk_idx = row_cursor;
            row_cursor += 1;
            if let Some(raw) = raw_col
                && let Some(data) = binary_at(raw.as_ref(), r)
            {
                out.chunks.insert(chunk_idx, ChunkRef::Inline(Bytes::copy_from_slice(data)));
                continue;
            }
            if let Some(pcol) = path_col
                && let Some(raw_path) = str_at(pcol.as_ref(), r)
                && !raw_path.is_empty()
            {
                let norm = normalize_chunk_uri(raw_path)?;
                let obj = interned.entry(norm.clone()).or_insert_with(|| norm.as_str().into()).clone();
                let offset = off_col.and_then(|c| u64_at(c.as_ref(), r)).unwrap_or(0);
                let size = size_col.and_then(|c| u64_at(c.as_ref(), r)).unwrap_or(0);
                let cref = if size > 0 {
                    ChunkRef::Range { object: obj, offset, length: size }
                } else {
                    ChunkRef::Whole { object: obj, size: 1 << 20 }
                };
                out.chunks.insert(chunk_idx, cref);
            }
        }
    }
    Ok(())
}

fn str_at(col: &dyn Array, row: usize) -> Option<&str> {
    if col.is_null(row) {
        return None;
    }
    match col.data_type() {
        DataType::Utf8 => Some(col.as_string::<i32>().value(row)),
        DataType::LargeUtf8 => Some(col.as_string::<i64>().value(row)),
        _ => None,
    }
}

fn binary_at(col: &dyn Array, row: usize) -> Option<&[u8]> {
    if col.is_null(row) {
        return None;
    }
    match col.data_type() {
        DataType::Binary => Some(col.as_binary::<i32>().value(row)),
        DataType::LargeBinary => Some(col.as_binary::<i64>().value(row)),
        DataType::Utf8 => Some(col.as_string::<i32>().value(row).as_bytes()),
        DataType::LargeUtf8 => Some(col.as_string::<i64>().value(row).as_bytes()),
        _ => None,
    }
}

fn u64_at(col: &dyn Array, row: usize) -> Option<u64> {
    if col.is_null(row) {
        return None;
    }
    match col.data_type() {
        DataType::UInt64 => Some(col.as_primitive::<UInt64Type>().value(row)),
        DataType::Int64 => u64::try_from(col.as_primitive::<Int64Type>().value(row)).ok(),
        DataType::UInt32 => Some(col.as_primitive::<arrow::datatypes::UInt32Type>().value(row) as u64),
        DataType::Int32 => u64::try_from(col.as_primitive::<arrow::datatypes::Int32Type>().value(row)).ok(),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Write;
    use std::sync::Arc;

    use arrow::array::{BinaryArray, StringArray, UInt64Array};
    use arrow::datatypes::{Field, Schema};
    use nautilus_core::{Source, Values, Wanted};
    use parquet::arrow::ArrowWriter;
    use serde_json::json;

    use super::*;

    struct DiskFetch;

    impl Fetch for DiskFetch {
        fn read(&self, ranges: &[ReadRange]) -> Result<Vec<Bytes>> {
            let mut out = Vec::with_capacity(ranges.len());
            for req in ranges {
                let data = match fs::read(&*req.object) {
                    Ok(bytes) => bytes,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        out.push(Bytes::new());
                        continue;
                    }
                    Err(e) => return Err(Error::io(format!("{}: {e}", req.object))),
                };
                let slice = match &req.range {
                    Some(r) => {
                        let start = (r.start as usize).min(data.len());
                        let end = (r.end as usize).min(data.len());
                        &data[start..end]
                    }
                    None => &data[..],
                };
                out.push(Bytes::copy_from_slice(slice));
            }
            Ok(out)
        }

        fn list(&self, prefix: &str) -> Result<Vec<(String, u64)>> {
            let mut files = vec![];
            fn walk(dir: &std::path::Path, out: &mut Vec<(String, u64)>) -> std::io::Result<()> {
                if !dir.exists() {
                    return Ok(());
                }
                for entry in fs::read_dir(dir)? {
                    let entry = entry?;
                    let p = entry.path();
                    if p.is_dir() {
                        walk(&p, out)?;
                    } else if let Some(s) = p.to_str() {
                        let len = entry.metadata()?.len();
                        out.push((s.to_string(), len));
                    }
                }
                Ok(())
            }
            walk(std::path::Path::new(prefix), &mut files).map_err(|e| Error::io(e.to_string()))?;
            files.sort_by(|a, b| a.0.cmp(&b.0));
            Ok(files)
        }
    }

    fn zlib_compress(data: &[u8]) -> Vec<u8> {
        let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(data).unwrap();
        encoder.finish().unwrap()
    }

    fn shuffle_bytes(raw: &[u8], elementsize: usize) -> Vec<u8> {
        let count = raw.len() / elementsize;
        let mut out = vec![0u8; raw.len()];
        for i in 0..count {
            for b in 0..elementsize {
                out[b * count + i] = raw[i * elementsize + b];
            }
        }
        out
    }

    #[test]
    fn reads_kerchunk_parquet_v2_with_zlib_shuffle_and_inline_coords() {
        let dir = tempfile::tempdir().unwrap();
        let data_file = dir.path().join("archive.nc");
        let refs_dir = dir.path().join("refs.parquet");
        fs::create_dir_all(refs_dir.join("temp")).unwrap();
        fs::create_dir_all(refs_dir.join("x")).unwrap();

        let c0_raw: Vec<u8> = [10.5f32, 20.5].iter().flat_map(|v| v.to_le_bytes()).collect();
        let c1_raw: Vec<u8> = [30.5f32, 40.5].iter().flat_map(|v| v.to_le_bytes()).collect();
        let c0_enc = zlib_compress(&shuffle_bytes(&c0_raw, 4));
        let c1_enc = zlib_compress(&shuffle_bytes(&c1_raw, 4));

        let mut blob = vec![0xAAu8; 32];
        let off0 = blob.len() as u64;
        blob.extend_from_slice(&c0_enc);
        blob.extend_from_slice(&[0xBBu8; 16]);
        let off1 = blob.len() as u64;
        blob.extend_from_slice(&c1_enc);
        fs::write(&data_file, &blob).unwrap();

        let zmeta = json!({
            "zarr_consolidated_format": 1,
            "metadata": {
                ".zgroup": {"zarr_format": 2},
                "temp/.zarray": {
                    "zarr_format": 2,
                    "shape": [4],
                    "chunks": [2],
                    "dtype": "<f4",
                    "fill_value": 0.0,
                    "order": "C",
                    "filters": [{"id": "shuffle", "elementsize": 4}],
                    "compressor": {"id": "zlib", "level": 6}
                },
                "temp/.zattrs": {"_ARRAY_DIMENSIONS": ["x"]},
                "x/.zarray": {
                    "zarr_format": 2,
                    "shape": [4],
                    "chunks": [4],
                    "dtype": "<i4",
                    "fill_value": 0,
                    "order": "C",
                    "filters": null,
                    "compressor": null
                },
                "x/.zattrs": {"_ARRAY_DIMENSIONS": ["x"]}
            }
        });
        fs::write(refs_dir.join(".zmetadata"), serde_json::to_vec(&zmeta).unwrap()).unwrap();

        let data_uri = format!("file://{}", data_file.display());
        let schema = Arc::new(Schema::new(vec![
            Field::new("path", DataType::Utf8, true),
            Field::new("offset", DataType::UInt64, true),
            Field::new("size", DataType::UInt64, true),
            Field::new("raw", DataType::Binary, true),
        ]));
        let temp_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![Some(data_uri.as_str()), Some(data_uri.as_str())])),
                Arc::new(UInt64Array::from(vec![Some(off0), Some(off1)])),
                Arc::new(UInt64Array::from(vec![Some(c0_enc.len() as u64), Some(c1_enc.len() as u64)])),
                Arc::new(BinaryArray::from(vec![None::<&[u8]>, None::<&[u8]>])),
            ],
        )
        .unwrap();
        let mut writer =
            ArrowWriter::try_new(fs::File::create(refs_dir.join("temp/refs.0.parq")).unwrap(), schema.clone(), None)
                .unwrap();
        writer.write(&temp_batch).unwrap();
        writer.close().unwrap();

        let x_bytes: Vec<u8> = [100i32, 200, 300, 400].iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![None::<&str>])),
                Arc::new(UInt64Array::from(vec![Some(0)])),
                Arc::new(UInt64Array::from(vec![Some(0)])),
                Arc::new(BinaryArray::from(vec![Some(x_bytes.as_slice())])),
            ],
        )
        .unwrap();
        let mut x_writer =
            ArrowWriter::try_new(fs::File::create(refs_dir.join("x/refs.0.parq")).unwrap(), schema, None).unwrap();
        x_writer.write(&x_batch).unwrap();
        x_writer.close().unwrap();

        let group =
            Group::open_for(&DiskFetch, refs_dir.to_str().unwrap(), &["temp".into(), "x".into()], None).unwrap();
        let wanted = Wanted { columns: vec!["temp".into()], ..Wanted::default() };
        let splits = group.splits(&wanted, &group.outline(&wanted).unwrap()).unwrap();
        let mut decoder = group.decoder(&wanted).unwrap();
        let mut decoded = vec![];
        for split in &splits {
            let bytes = DiskFetch.read(&split.reads).unwrap();
            decoder
                .decode(split, 0, &bytes, &mut |chunk| {
                    let Values::Float32(vals) = &chunk.columns[0].values else { panic!() };
                    decoded.extend_from_slice(vals);
                    Ok(())
                })
                .unwrap();
        }
        assert_eq!(decoded, vec![10.5, 20.5, 30.5, 40.5]);

        let x_col = group.schema().columns.iter().find(|c| c.name == "x").unwrap();
        match &x_col.varies {
            nautilus_core::Varies::Axis { values, .. } => {
                let vals = values.as_primitive::<arrow::datatypes::Int32Type>().values();
                assert_eq!(vals, &[100, 200, 300, 400]);
            }
            other => panic!("expected Axis for x, got {other:?}"),
        }
    }

    #[test]
    fn reads_virtual_manifest_with_byte_ranges_inline_and_missing_chunks() {
        let dir = tempfile::tempdir().unwrap();
        let blob_path = dir.path().join("chunk_source.bin");
        let chunk0: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut payload = vec![0u8; 12];
        let offset0 = payload.len() as u64;
        payload.extend_from_slice(&chunk0);
        fs::write(&blob_path, &payload).unwrap();

        let metadata = json!({
            "arrays": {
                "a": {
                    "zarr_format": 3,
                    "node_type": "array",
                    "shape": [6],
                    "data_type": "float32",
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
                    "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                    "fill_value": -9.0,
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "dimension_names": ["x"],
                    "attributes": {}
                }
            },
            "attributes": {}
        })
        .to_string();

        let chunk2: Vec<u8> = [5.0f32, 6.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let schema = Arc::new(Schema::new(vec![
            Field::new("array", DataType::Utf8, false),
            Field::new("chunk_index", DataType::UInt64, false),
            Field::new("path", DataType::Utf8, true),
            Field::new("offset", DataType::UInt64, true),
            Field::new("length", DataType::UInt64, true),
            Field::new("inline", DataType::Binary, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec!["a", "a"])),
                Arc::new(UInt64Array::from(vec![0u64, 2u64])),
                Arc::new(StringArray::from(vec![Some(blob_path.to_str().unwrap()), None])),
                Arc::new(UInt64Array::from(vec![Some(offset0), Some(0)])),
                Arc::new(UInt64Array::from(vec![Some(chunk0.len() as u64), Some(chunk2.len() as u64)])),
                Arc::new(BinaryArray::from(vec![None::<&[u8]>, Some(chunk2.as_slice())])),
            ],
        )
        .unwrap();

        let group =
            Group::open_virtual_manifest(&DiskFetch, "virtual_test", &metadata, &batch, &["a".into()], None, false)
                .unwrap();
        let wanted = Wanted { columns: vec!["a".into()], ..Wanted::default() };
        let splits = group.splits(&wanted, &group.outline(&wanted).unwrap()).unwrap();
        let mut decoder = group.decoder(&wanted).unwrap();
        let mut decoded = vec![];
        for split in &splits {
            let bytes = DiskFetch.read(&split.reads).unwrap();
            decoder
                .decode(split, 0, &bytes, &mut |chunk| {
                    let Values::Float32(vals) = &chunk.columns[0].values else { panic!() };
                    decoded.extend_from_slice(vals);
                    Ok(())
                })
                .unwrap();
        }
        assert_eq!(decoded, vec![1.0, 2.0, -9.0, -9.0, 5.0, 6.0]);
    }
}
