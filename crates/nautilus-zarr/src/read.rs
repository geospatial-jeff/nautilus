//! A Zarr v3 group as a dataset: its arrays are columns of cells, its 1-D coordinates columns along one axis.
//! Supports Zarr v3 (`zarr.json`, including `sharding_indexed`), parallel 1-D coordinate loading, and
//! CF/GeoZarr spatial metadata.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{ArrayRef, RecordBatch};
use bytes::Bytes;
use nautilus_core::plan::Literal;
use nautilus_core::{
    Axis, BlockGrid, Chunk, Column, DatasetSchema, Decoder, Error, Fetch, MAX_DIMENSIONS, ReadRange, Result,
    SchemaColumn, Shape, Source, SpatialRef, Split, ValueType, Values, Varies, Wanted,
};
use serde_json::Value;

use crate::codecs::crc32c;
use crate::icechunk::{IcechunkOptions, open_icechunk};
use crate::metadata::{self, ArrayInfo, ShardSpec};
use crate::virtual_refs::{ArrayRefs, ChunkRef, is_kerchunk_parquet, open_kerchunk_parquet, open_virtual_manifest};

/// Decoded shard index: one `(offset, nbytes)` entry per inner chunk (`(u64::MAX, u64::MAX)` if absent).
type ShardIndex = Vec<(u64, u64)>;
/// Loaded shard indices keyed by `(array_name, shard_coords)`.
type ShardMap = HashMap<(String, Vec<u64>), (Arc<str>, ShardIndex)>;

/// Where a [`Group`]'s chunks live: standard Zarr v3 directory/sharded layout or explicit chunk
/// references (VirtualiZarr `ManifestStore`, Kerchunk Parquet, or Icechunk).
#[derive(Clone)]
pub(crate) enum ChunkSource {
    Native { base: String, shards: Arc<ShardMap> },
    Refs { arrays: Arc<HashMap<String, ArrayRefs>> },
}

struct ShardReadMeta {
    name: String,
    coords: Vec<u64>,
    obj: Arc<str>,
    spec: ShardSpec,
    read_whole: bool,
}

/// An opened Zarr v3 group (native, VirtualiZarr/Kerchunk virtual, or Icechunk). The items are the chunks along the
/// first dimension.
///
/// A column has the values that are stored: a time that an attribute gives as `days since 2020-01-01` is a number of
/// days.
pub struct Group {
    path: String,
    schema: DatasetSchema,
    grid: BlockGrid,
    /// Those whose cells are columns.
    arrays: Vec<(String, ArrayInfo)>,
    /// Chunk locator (native Zarr v3 / sharded, or virtual/Icechunk chunk refs).
    source: ChunkSource,
    names: Vec<String>,
    spatial: Option<SpatialRef>,
}

impl std::fmt::Debug for Group {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names: Vec<_> = self.arrays.iter().map(|(name, _)| name.as_str()).collect();
        let chunk = |axis: &Axis| axis.starts.get(1).copied().unwrap_or(0);
        let chunk: Vec<_> = self.grid.axes.iter().map(chunk).collect();
        write!(f, "Group({}: {}, {:?} in chunks of {chunk:?})", self.path, names.join(", "), self.grid.window())
    }
}

/// An array of a group before it is known whether it is used: its name and its `zarr.json`.
pub(crate) type Member = (String, Value);

/// An array whose shape is known: the name, the shape, the names of the dimensions, and its `zarr.json`.
struct Known<'a> {
    name: &'a str,
    shape: Vec<u64>,
    dimensions: Vec<String>,
    document: &'a Value,
}

impl Known<'_> {
    /// Whether it gives the places along a dimension their values, so that it is no array of cells.
    fn is_coordinate(&self) -> bool {
        self.dimensions == [self.name]
    }

    /// Of a hostile shape as many as fit.
    fn cells(&self) -> u64 {
        self.shape.iter().fold(1, |cells, size| cells.saturating_mul(*size))
    }

    /// The place among `rows`' dimensions of the only one that this array has.
    fn axis(&self, rows: &Known<'_>) -> Option<usize> {
        let [dimension] = &self.dimensions[..] else { return None };
        rows.dimensions.iter().zip(&rows.shape).position(|(name, size)| name == dimension && *size == self.shape[0])
    }

    fn info(&self, path: &str, missing: Option<Literal>) -> Result<ArrayInfo> {
        ArrayInfo::parse(self.document, missing).map_err(|e| e.at(format!("{path}/{}", self.name)))
    }
}

impl Group {
    /// Opens a Zarr v3 group (or Kerchunk Parquet reference directory) for a plan that takes the names `used` from it:
    /// arrays, coordinates and dimensions in any order.
    pub fn open_for(fetch: &dyn Fetch, path: &str, used: &[String], missing: Option<Literal>) -> Result<Group> {
        match members_or_kerchunk(fetch, path)? {
            OpenedKind::Native(members, spatial) => {
                Group::from_members(fetch, path, &members, spatial, used, missing, false)
            }
            OpenedKind::KerchunkParquet => open_kerchunk_parquet(fetch, path, used, missing, false),
        }
    }

    /// As [`open_for`](Group::open_for), and also loads any 1-D coordinate arrays matching the cell array's
    /// dimensions (so a `write_zarr` output can preserve coordinates even when the plan does not name them).
    pub fn open_for_with_coords(
        fetch: &dyn Fetch,
        path: &str,
        used: &[String],
        missing: Option<Literal>,
    ) -> Result<Group> {
        match members_or_kerchunk(fetch, path)? {
            OpenedKind::Native(members, spatial) => {
                Group::from_members(fetch, path, &members, spatial, used, missing, true)
            }
            OpenedKind::KerchunkParquet => open_kerchunk_parquet(fetch, path, used, missing, true),
        }
    }

    /// Opens all compatible arrays and coordinates of a group (used when a plan reads the whole group without
    /// narrowing columns via `select` or `group_by`).
    pub fn open_all(fetch: &dyn Fetch, path: &str, missing: Option<Literal>) -> Result<Group> {
        match members_or_kerchunk(fetch, path)? {
            OpenedKind::Native(members, spatial) => {
                let used: Vec<String> = members.iter().map(|(name, _)| name.clone()).collect();
                Group::from_members(fetch, path, &members, spatial, &used, missing, false)
            }
            OpenedKind::KerchunkParquet => open_kerchunk_parquet(fetch, path, &[], missing, false),
        }
    }

    /// Opens an in-memory VirtualiZarr `ManifestStore` represented as JSON array metadata plus an Arrow
    /// manifest table (`array`, `chunk_index`, `path`, `offset`, `length`, optional `inline`).
    pub fn open_virtual_manifest(
        fetch: &dyn Fetch,
        label: &str,
        metadata_json: &str,
        manifest: &RecordBatch,
        used: &[String],
        missing: Option<Literal>,
        include_coords: bool,
    ) -> Result<Group> {
        open_virtual_manifest(fetch, label, metadata_json, manifest, used, missing, include_coords)
    }

    /// Opens a Kerchunk Parquet reference directory (`vds.vz.to_kerchunk(path, format="parquet")`).
    pub fn open_kerchunk_parquet(
        fetch: &dyn Fetch,
        path: &str,
        used: &[String],
        missing: Option<Literal>,
        include_coords: bool,
    ) -> Result<Group> {
        open_kerchunk_parquet(fetch, path, used, missing, include_coords)
    }

    /// Opens an Icechunk repository (Spec V1 or V2), supporting both native and authorized virtual chunks.
    pub fn open_icechunk(
        fetch: &dyn Fetch,
        path: &str,
        options: &IcechunkOptions,
        used: &[String],
        missing: Option<Literal>,
        include_coords: bool,
    ) -> Result<Group> {
        open_icechunk(fetch, path, options, used, missing, include_coords)
    }

    /// Opens these arrays of a group and the coordinate array of each of their dimensions that has one, without
    /// looking for others.
    pub fn open(fetch: &dyn Fetch, path: &str, arrays: &[String]) -> Result<Group> {
        let base = path.trim_end_matches('/');
        let mut found = documents(fetch, base, arrays)?;
        if let Some(name) = arrays.iter().find(|name| found.iter().all(|(n, _)| n != *name)) {
            return Err(Error::invalid(format!("{path} has no array {name}")));
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut dimensions = vec![];
        for (_, document) in &found {
            if let Some((_, dim_names)) = metadata::extent(document) {
                for name in dim_names {
                    if !arrays.contains(&name) && seen.insert(name.clone()) {
                        dimensions.push(name);
                    }
                }
            }
        }
        found.extend(documents(fetch, base, &dimensions)?);
        let used: Vec<_> = found.iter().map(|(name, _)| name.clone()).collect();
        let spatial = root_spatial(fetch, base);
        Group::from_members(fetch, path, &found, spatial, &used, None, false)
    }

    fn from_members(
        fetch: &dyn Fetch,
        path: &str,
        members: &[Member],
        spatial: Option<SpatialRef>,
        used: &[String],
        missing: Option<Literal>,
        include_coords: bool,
    ) -> Result<Group> {
        let base = path.trim_end_matches('/').to_string();
        let placeholder = ChunkSource::Native { base, shards: Arc::new(HashMap::new()) };
        Group::from_members_with_source(fetch, path, members, spatial, placeholder, used, missing, include_coords)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_members_with_source(
        fetch: &dyn Fetch,
        path: &str,
        members: &[Member],
        spatial: Option<SpatialRef>,
        mut source: ChunkSource,
        used: &[String],
        missing: Option<Literal>,
        include_coords: bool,
    ) -> Result<Group> {
        let known = members.iter().filter_map(|(name, document)| {
            let (shape, dimensions) = metadata::extent(document)?;
            Some(Known { name, shape, dimensions, document })
        });
        let known: Vec<_> = known.filter(|array| !array.shape.is_empty()).collect();
        let is_used = |array: &Known<'_>| used.iter().any(|name| name == array.name);
        let candidates = known.iter().filter(|array| !array.is_coordinate());
        let rows = candidates.rev().max_by_key(|array| (array.cells(), is_used(array)));
        let rows = rows.ok_or_else(|| Error::invalid(format!("{path} has no array of cells")))?;
        if rows.shape.len() > MAX_DIMENSIONS {
            let what = format!("{path}/{}: an array of {} dimensions", rows.name, rows.shape.len());
            return Err(Error::unsupported(what));
        }

        let mut requested: Vec<String> = used.to_vec();
        if include_coords {
            for array in &known {
                if array.is_coordinate() && array.axis(rows).is_some() && !requested.iter().any(|n| n == array.name) {
                    requested.push(array.name.to_string());
                }
            }
        }

        enum PendingColumn {
            Cells { name: String, info: ArrayInfo },
            Axis { name: String, dimension: usize, info: ArrayInfo },
        }
        let mut pending: Vec<PendingColumn> = vec![];
        let mut arrays: Vec<(String, ArrayInfo)> = vec![];
        let mut coord_specs: Vec<(String, ArrayInfo)> = vec![];

        for (_, name) in requested.iter().enumerate().filter(|(at, name)| !requested[..*at].contains(name)) {
            let Some(array) = known.iter().find(|array| array.name == name) else { continue };
            let is_cells = !array.is_coordinate();
            let axis = if is_cells && (&array.shape, &array.dimensions) == (&rows.shape, &rows.dimensions) {
                None
            } else if let Some(axis) = array.axis(rows) {
                Some(axis)
            } else {
                return Err(Error::unsupported(format!(
                    "{path}: {name} has the dimensions {} and the shape {:?}; the rows are the cells of {}, with {} and {:?}",
                    array.dimensions.join(", "),
                    array.shape,
                    rows.name,
                    rows.dimensions.join(", "),
                    rows.shape,
                )));
            };
            let is_axis = axis.is_some();
            let info = array.info(path, missing.filter(|_| !is_axis))?;
            if let Some(dimension) = axis {
                coord_specs.push((name.clone(), info.clone()));
                pending.push(PendingColumn::Axis { name: name.clone(), dimension, info });
            } else {
                if let Some((first, other)) = arrays.first().filter(|(_, other)| other.chunk != info.chunk) {
                    return Err(Error::unsupported(format!(
                        "{path}: {first} has chunks of {:?} and {name} of {:?}; they must be the same",
                        other.chunk, info.chunk
                    )));
                }
                arrays.push((name.clone(), info.clone()));
                pending.push(PendingColumn::Cells { name: name.clone(), info });
            }
        }

        // Fetch ALL 1-D coordinate arrays in parallel in a single `fetch.read` batch.
        let coord_values = fetch_coordinates_parallel(fetch, path, &source, &coord_specs)?;
        let mut coord_iter = coord_values.into_iter();
        let mut columns = Vec::with_capacity(pending.len());
        for entry in pending {
            match entry {
                PendingColumn::Cells { name, info } => columns.push(SchemaColumn {
                    name,
                    data_type: info.value_type.arrow(),
                    varies: Varies::Cells,
                    range: None,
                    missing: !info.missing.is_empty(),
                }),
                PendingColumn::Axis { name, dimension, info } => {
                    let values = coord_iter.next().unwrap();
                    columns.push(SchemaColumn {
                        name,
                        data_type: info.value_type.arrow(),
                        varies: Varies::Axis { dimension, values },
                        range: None,
                        missing: false,
                    });
                }
            }
        }

        // Load shard indices in parallel for any sharded native data arrays.
        if let ChunkSource::Native { base, shards } = &mut source {
            *shards = Arc::new(load_shard_indices(fetch, base, &arrays)?);
        }

        let fits = |array: &&Known<'_>| array.dimensions == rows.dimensions || array.axis(rows).is_some();
        let mut names: Vec<_> = known.iter().filter(fits).map(|array| array.name.to_string()).collect();
        for dimension in &rows.dimensions {
            if !names.contains(dimension) {
                names.push(dimension.clone());
            }
        }

        let chunk = match arrays.first() {
            Some((_, info)) => info.chunk.clone(),
            None => metadata::chunks(rows.document).map_err(|e| e.at(format!("{path}/{}", rows.name)))?,
        };
        let count = rows.shape.iter().zip(&chunk).map(|(cells, chunk)| cells.div_ceil(*chunk));
        let count = count.fold(1u64, |all, chunks| all.saturating_mul(chunks));
        let cells = chunk.iter().fold(8u64, |all, size| all.saturating_mul(*size));
        if count > u32::MAX as u64 || cells > u32::MAX as u64 {
            let what = format!("{path}/{}: {count} chunks of {chunk:?} cells", rows.name);
            return Err(Error::unsupported(what));
        }
        let axis = |(cells, chunk): (&u64, &u64)| Axis {
            starts: (0..cells.div_ceil(*chunk)).map(|at| at * chunk).chain([*cells]).collect(),
        };
        let grid = BlockGrid { axes: rows.shape.iter().zip(&chunk).map(axis).collect(), item_axis: Some(0) };
        let items = grid.axes[0].starts.len() - 1;
        let schema = DatasetSchema { dimensions: rows.dimensions.clone(), items, columns };
        Ok(Group { path: path.to_string(), schema, grid, arrays, source, names, spatial })
    }

    /// All names that a plan can use, also those of which nobody has looked whether the engine can decode them.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    fn wanted(&self, wanted: &Wanted) -> Result<Vec<&(String, ArrayInfo)>> {
        let find = |name: &String| self.arrays.iter().find(|(array, _)| array == name);
        let missing = |name: &String| Error::invalid(format!("{} was not opened for the array {name}", self.path));
        wanted.columns.iter().map(|name| find(name).ok_or_else(|| missing(name))).collect()
    }
}

pub(crate) fn whole(object: String, size: u64) -> ReadRange {
    ReadRange { object: object.into(), range: None, size }
}

fn json(object: &str, text: &[u8]) -> Result<Value> {
    serde_json::from_slice(text).map_err(|e| Error::data(format!("{object}: {e}")))
}

fn root_spatial(fetch: &dyn Fetch, base: &str) -> Option<SpatialRef> {
    let text = fetch.read(&[whole(format!("{base}/zarr.json"), 1 << 16)]).ok()?.remove(0);
    if text.is_empty() {
        return None;
    }
    let doc: Value = serde_json::from_slice(&text).ok()?;
    metadata::parse_spatial_ref(&doc["attributes"])
}

fn documents(fetch: &dyn Fetch, path: &str, names: &[String]) -> Result<Vec<Member>> {
    let object = |name: &String| format!("{path}/{name}/zarr.json");
    let reads: Vec<_> = names.iter().map(|name| whole(object(name), 1 << 16)).collect();
    let found = names.iter().zip(fetch.read(&reads)?).filter(|(_, text)| !text.is_empty());
    found.map(|(name, text)| Ok((name.clone(), json(&object(name), &text)?))).collect()
}

enum OpenedKind {
    Native(Vec<Member>, Option<SpatialRef>),
    KerchunkParquet,
}

/// Detects whether `path` is a native Zarr v3 group or a Kerchunk Parquet reference directory.
fn members_or_kerchunk(fetch: &dyn Fetch, path: &str) -> Result<OpenedKind> {
    let base = path.trim_end_matches('/');
    let object = format!("{base}/zarr.json");
    let text = fetch.read(&[whole(object.clone(), 1 << 16)])?.remove(0);
    if text.is_empty() {
        let old = [".zgroup", ".zarray", ".zmetadata"].map(|name| whole(format!("{base}/{name}"), 1 << 20));
        let found = fetch.read(&old)?;
        if !found[2].is_empty() && is_kerchunk_parquet(fetch, base, &found[2]) {
            return Ok(OpenedKind::KerchunkParquet);
        }
        if found.iter().any(|text| !text.is_empty()) {
            return Err(Error::unsupported(format!("{path}: Zarr format 2; only format 3 can be read")));
        }
        return Err(Error::invalid(format!("{path} is no Zarr group: it has no zarr.json")));
    }
    let group = json(&object, &text)?;
    if group["zarr_format"] != 3 {
        return Err(Error::unsupported(format!("{path}: Zarr format {}", group["zarr_format"])));
    }
    if group["node_type"] != "group" {
        return Err(Error::invalid(format!("{path} is a single array; read the group that it is in")));
    }
    let spatial = metadata::parse_spatial_ref(&group["attributes"]);
    let found = match fetch.folders(base) {
        Ok(names) => documents(fetch, base, &names)?,
        Err(refused) => {
            let copy = group["consolidated_metadata"]["metadata"].as_object();
            let copy = copy.ok_or_else(|| refused.at("the group has no consolidated metadata"))?;
            let direct = copy.iter().filter(|(name, _)| !name.contains('/'));
            direct.map(|(name, document)| (name.clone(), document.clone())).collect()
        }
    };
    Ok(OpenedKind::Native(found, spatial))
}

/// Fetches ALL 1-D coordinate arrays in parallel (one batched `fetch.read` call across all coordinates).
fn fetch_coordinates_parallel(
    fetch: &dyn Fetch,
    path: &str,
    source: &ChunkSource,
    coords: &[(String, ArrayInfo)],
) -> Result<Vec<ArrayRef>> {
    if coords.is_empty() {
        return Ok(vec![]);
    }
    let base = path.trim_end_matches('/');
    let coord_shards = match source {
        ChunkSource::Native { .. } => load_shard_indices(fetch, base, coords)?,
        ChunkSource::Refs { .. } => HashMap::new(),
    };

    enum CoordChunk {
        Fetch(ReadRange),
        Inline(Bytes),
        Missing,
    }
    let mut plan: Vec<CoordChunk> = vec![];
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(coords.len());
    for (name, info) in coords {
        let start = plan.len();
        let n_chunks = info.shape[0].div_ceil(info.chunk[0]) as usize;
        for c in 0..n_chunks {
            let item = match source {
                ChunkSource::Native { .. } => {
                    if let Some(shard) = &info.shard {
                        let sc = c as u64 / shard.chunks_per_shard[0];
                        let ic = (c as u64 % shard.chunks_per_shard[0]) as usize;
                        shard_chunk_read(name, &[sc], ic, &coord_shards).map_or(CoordChunk::Missing, CoordChunk::Fetch)
                    } else {
                        let key = info.chunk_key_path(&[c as u64]);
                        CoordChunk::Fetch(whole(format!("{base}/{name}/{key}"), 1 << 16))
                    }
                }
                ChunkSource::Refs { arrays } => match arrays.get(name).and_then(|a| a.chunks.get(&(c as u64))) {
                    Some(ChunkRef::Range { object, offset, length }) => {
                        CoordChunk::Fetch(ReadRange::part(object.clone(), *offset..offset.saturating_add(*length)))
                    }
                    Some(ChunkRef::Whole { object, size }) => {
                        CoordChunk::Fetch(ReadRange { object: object.clone(), range: None, size: *size })
                    }
                    Some(ChunkRef::Inline(bytes)) => CoordChunk::Inline(bytes.clone()),
                    None => CoordChunk::Missing,
                },
            };
            plan.push(item);
        }
        ranges.push((start, n_chunks));
    }

    let mut active_indices = Vec::with_capacity(plan.len());
    let mut active_reads = Vec::with_capacity(plan.len());
    for (idx, item) in plan.iter().enumerate() {
        if let CoordChunk::Fetch(r) = item {
            active_indices.push(idx);
            active_reads.push(r.clone());
        }
    }
    let fetched = if active_reads.is_empty() { vec![] } else { fetch.read(&active_reads)? };
    let mut all_bytes: Vec<Bytes> = plan
        .iter()
        .map(|item| match item {
            CoordChunk::Inline(b) => b.clone(),
            _ => Bytes::new(),
        })
        .collect();
    for (idx, bytes) in active_indices.into_iter().zip(fetched) {
        all_bytes[idx] = bytes;
    }

    let mut zstd = decompressor()?;
    let mut out = Vec::with_capacity(coords.len());
    for ((name, info), (start, n_chunks)) in coords.iter().zip(ranges) {
        let (cells, chunk) = (info.shape[0], info.chunk[0]);
        let mut buffer = Buffer::new(info);
        let mut values = Values::with_capacity(info.value_type, cells as usize);
        let mut valid = vec![];
        for at in 0..n_chunks {
            let read_idx = start + at;
            let shape = Shape::new(&[(cells - at as u64 * chunk).min(chunk) as u32]);
            let where_at = match &plan[read_idx] {
                CoordChunk::Fetch(r) => r.object.as_ref(),
                _ => name.as_str(),
            };
            let column = buffer.load(&mut zstd, &all_bytes[read_idx], shape).map_err(|e| e.at(where_at))?;
            values.extend(&column.values);
            match &column.valid {
                Some(mask) => valid.extend_from_slice(mask),
                None => valid.resize(valid.len() + shape.cells(), 1),
            }
        }
        out.push(values.to_arrow(valid.contains(&0).then_some(&valid[..])));
    }
    Ok(out)
}

/// Loads and validates shard indices in parallel for all sharded arrays in `arrays`.
fn load_shard_indices(fetch: &dyn Fetch, path: &str, arrays: &[(String, ArrayInfo)]) -> Result<ShardMap> {
    let base = path.trim_end_matches('/');
    let mut out: ShardMap = HashMap::new();
    let mut index_reads: Vec<ReadRange> = vec![];
    let mut meta_list: Vec<ShardReadMeta> = vec![];

    for (name, info) in arrays {
        let Some(spec) = &info.shard else { continue };
        let shard_counts: Vec<u64> = info.shape.iter().zip(&spec.shard_shape).map(|(s, sh)| s.div_ceil(*sh)).collect();
        let total_shards: usize = shard_counts.iter().product::<u64>() as usize;
        if total_shards == 0 {
            continue;
        }
        let idx_bytes = spec.index_bytes();
        let listed_sizes: Option<HashMap<String, u64>> =
            fetch.list_recursive(&format!("{base}/{name}/c")).ok().map(|v| v.into_iter().collect());

        for flat in 0..total_shards {
            let coords = unflatten(flat, &shard_counts);
            let key = info.chunk_key_path(&coords);
            let obj_str = format!("{base}/{name}/{key}");
            let obj: Arc<str> = obj_str.as_str().into();
            if let Some(sizes) = &listed_sizes {
                if let Some(&size) = sizes.get(&obj_str) {
                    if size < idx_bytes {
                        return Err(Error::data(format!(
                            "{obj_str}: shard is shorter than its {idx_bytes}-byte index"
                        )));
                    }
                    let range = if spec.index_at_start { 0..idx_bytes } else { (size - idx_bytes)..size };
                    index_reads.push(ReadRange::part(obj.clone(), range));
                    meta_list.push(ShardReadMeta {
                        name: name.clone(),
                        coords,
                        obj,
                        spec: spec.clone(),
                        read_whole: false,
                    });
                }
            } else {
                index_reads.push(whole(obj_str, 1 << 24));
                meta_list.push(ShardReadMeta { name: name.clone(), coords, obj, spec: spec.clone(), read_whole: true });
            }
        }
    }

    if index_reads.is_empty() {
        return Ok(out);
    }
    let answers = fetch.read(&index_reads)?;
    for (ShardReadMeta { name, coords, obj, spec, read_whole }, bytes) in meta_list.into_iter().zip(answers) {
        if bytes.is_empty() {
            continue;
        }
        let idx_len = spec.index_bytes() as usize;
        let idx_slice = if read_whole {
            if bytes.len() < idx_len {
                return Err(Error::data(format!("{obj}: shard is shorter than its {idx_len}-byte index")));
            }
            if spec.index_at_start { &bytes[..idx_len] } else { &bytes[bytes.len() - idx_len..] }
        } else {
            if bytes.len() != idx_len {
                return Err(Error::data(format!("{obj}: shard index has {} bytes in place of {idx_len}", bytes.len())));
            }
            &bytes[..]
        };
        let index = parse_shard_index(idx_slice, &spec).map_err(|e| e.at(&obj))?;
        out.insert((name, coords), (obj, index));
    }
    Ok(out)
}

fn parse_shard_index(bytes: &[u8], spec: &ShardSpec) -> Result<ShardIndex> {
    let entries = spec.index_entries();
    let table_len = entries * 16;
    if spec.index_crc32c {
        let expected = u32::from_le_bytes(bytes[table_len..table_len + 4].try_into().unwrap());
        let actual = crc32c(&bytes[..table_len]);
        if actual != expected {
            return Err(Error::data(format!(
                "shard index crc32c mismatch: got {actual:#010x}, expected {expected:#010x}"
            )));
        }
    }
    let mut index = Vec::with_capacity(entries);
    for pair in bytes[..table_len].as_chunks::<16>().0 {
        let offset = u64::from_le_bytes(pair[0..8].try_into().unwrap());
        let nbytes = u64::from_le_bytes(pair[8..16].try_into().unwrap());
        index.push((offset, nbytes));
    }
    Ok(index)
}

fn unflatten(mut flat: usize, dims: &[u64]) -> Vec<u64> {
    let mut coords = vec![0u64; dims.len()];
    for d in (0..dims.len()).rev() {
        let sz = dims[d] as usize;
        coords[d] = (flat % sz) as u64;
        flat /= sz;
    }
    coords
}

pub(crate) fn flatten(coords: &[u64], dims: &[u64]) -> usize {
    coords.iter().zip(dims).fold(0usize, |acc, (&c, &d)| acc * d as usize + c as usize)
}

fn shard_chunk_read(name: &str, shard_coords: &[u64], inner_flat: usize, shards: &ShardMap) -> Option<ReadRange> {
    let (obj, index) = shards.get(&(name.to_string(), shard_coords.to_vec()))?;
    let &(offset, nbytes) = index.get(inner_flat)?;
    if (offset == u64::MAX && nbytes == u64::MAX) || nbytes == 0 {
        return None;
    }
    Some(ReadRange::part(obj.clone(), offset..offset.saturating_add(nbytes)))
}

type Decompressor = zstd::bulk::Decompressor<'static>;

fn decompressor() -> Result<Decompressor> {
    Ok(Decompressor::new()?)
}

/// One chunk of an array. It is stored whole also where the end of the array cuts it.
struct Buffer {
    info: ArrayInfo,
    cells: Values<'static>,
    /// Empty for an array that declares no missing cells.
    valid: Vec<u8>,
}

impl Buffer {
    fn new(info: &ArrayInfo) -> Buffer {
        let cells = info.chunk_cells();
        let valid = vec![0; if info.missing.is_empty() { 0 } else { cells }];
        Buffer { cells: Values::zeros(info.value_type, cells), valid, info: info.clone() }
    }

    fn bytes(info: &ArrayInfo) -> u64 {
        (info.chunk_bytes() + if info.missing.is_empty() { 0 } else { info.chunk_cells() }) as u64
    }

    fn load(&mut self, zstd: &mut Decompressor, from: &[u8], shape: Shape) -> Result<Column<'_>> {
        let Buffer { info, cells, valid } = self;
        let to = cells.as_bytes_mut();
        if from.is_empty() {
            to.chunks_exact_mut(info.fill.len()).for_each(|cell| cell.copy_from_slice(&info.fill));
        } else {
            info.codec.decode(zstd, from, to)?;
            cut(to, &info.chunk, shape, info.value_type.size());
        }
        if info.value_type == ValueType::Bool {
            to.iter_mut().for_each(|cell| *cell = (*cell != 0) as u8);
        }
        let count = shape.cells();
        let column = Column::dense(cells.slice(0..count), shape.len());
        let is_missing = !valid.is_empty() && column.values.mark_missing(&info.missing, &mut valid[..count]);
        Ok(Column { valid: is_missing.then(|| Cow::Borrowed(&valid[..count])), ..column })
    }
}

fn cut(cells: &mut [u8], chunk: &[u64], shape: Shape, size: usize) {
    if chunk[1..].iter().zip(&shape[1..]).all(|(whole, part)| *whole == *part as u64) {
        return;
    }
    let row = shape.row();
    for to in (0..shape.cells()).step_by(row) {
        let from = shape.place(to).iter().zip(chunk).fold(0, |all, (at, whole)| all * *whole as usize + *at as usize);
        cells.copy_within(from * size..(from + row) * size, to * size);
    }
}

impl Source for Group {
    fn schema(&self) -> &DatasetSchema {
        &self.schema
    }

    fn grid(&self) -> &BlockGrid {
        &self.grid
    }

    fn spatial_ref(&self) -> Option<SpatialRef> {
        self.spatial
    }

    fn outline(&self, wanted: &Wanted) -> Result<Vec<Split>> {
        let bytes: u64 = self.wanted(wanted)?.iter().map(|(_, info)| info.chunk_bytes() as u64).sum();
        let blocks = |item| (0..self.grid.blocks()).map(move |block| (item, block));
        let part = |(item, block)| Split { item, blocks: vec![block], reads: vec![], decoded_bytes: bytes };
        Ok((0..self.schema.items as u32).flat_map(blocks).map(part).collect())
    }

    fn splits(&self, wanted: &Wanted, parts: &[Split]) -> Result<Vec<Split>> {
        let arrays = self.wanted(wanted)?;
        let chunk_counts: Vec<u64> = self.grid.axes.iter().map(|a| (a.starts.len() - 1) as u64).collect();
        let mut splits = vec![];
        for (item, &block) in parts.iter().flat_map(|part| part.blocks.iter().map(|block| (part.item, block))) {
            let place = self.grid.place(item, block);
            let coords: Vec<u64> = place.iter().map(|&c| c as u64).collect();
            let flat_idx = flatten(&coords, &chunk_counts) as u64;
            let cells = self.grid.shape(item, block).cells();
            let mut split = Split { item, blocks: vec![block], reads: vec![], decoded_bytes: 0 };
            for (name, info) in &arrays {
                let read = match &self.source {
                    ChunkSource::Native { base, shards } => {
                        if let Some(shard) = &info.shard {
                            let shard_coords: Vec<u64> =
                                coords.iter().zip(&shard.chunks_per_shard).map(|(&c, &cps)| c / cps).collect();
                            let inner_coords: Vec<u64> =
                                coords.iter().zip(&shard.chunks_per_shard).map(|(&c, &cps)| c % cps).collect();
                            let inner_flat = flatten(&inner_coords, &shard.chunks_per_shard);
                            shard_chunk_read(name, &shard_coords, inner_flat, shards).unwrap_or_else(|| {
                                let key = info.chunk_key_path(&shard_coords);
                                ReadRange::part(format!("{base}/{name}/{key}").into(), 0..0)
                            })
                        } else {
                            let size = info.codec.estimated_encoded_bytes(info.chunk_bytes());
                            let key = info.chunk_key_path(&coords);
                            whole(format!("{base}/{name}/{key}"), size as u64)
                        }
                    }
                    ChunkSource::Refs { arrays: ref_map } => {
                        match ref_map.get(name).and_then(|a| a.chunks.get(&flat_idx)) {
                            Some(ChunkRef::Range { object, offset, length }) => {
                                ReadRange::part(object.clone(), *offset..offset.saturating_add(*length))
                            }
                            Some(ChunkRef::Whole { object, size }) => {
                                ReadRange { object: object.clone(), range: None, size: *size }
                            }
                            Some(ChunkRef::Inline(_)) => {
                                // Zero-byte read; `Chunks::decode` reads inline bytes directly from `ref_map`.
                                ReadRange::part(format!("inline:{name}:{flat_idx}").into(), 0..0)
                            }
                            None => ReadRange::part(format!("missing:{name}:{flat_idx}").into(), 0..0),
                        }
                    }
                };
                split.reads.push(read);
                let mask = !info.missing.is_empty() as usize;
                split.decoded_bytes += (cells * (info.value_type.size() + mask)) as u64;
            }
            splits.push(split);
        }
        Ok(splits)
    }

    fn decoder(&self, wanted: &Wanted) -> Result<Box<dyn Decoder>> {
        let wanted_arrays = self.wanted(wanted)?;
        let buffers = wanted_arrays.iter().map(|(_, info)| Buffer::new(info)).collect();
        let names = wanted_arrays.iter().map(|(name, _)| name.clone()).collect();
        let inline_refs = match &self.source {
            ChunkSource::Refs { arrays } => Some(arrays.clone()),
            ChunkSource::Native { .. } => None,
        };
        Ok(Box::new(Chunks { zstd: decompressor()?, buffers, names, inline_refs, grid: Arc::new(self.grid.clone()) }))
    }

    fn decoder_bytes(&self, wanted: &Wanted) -> u64 {
        let used = self.arrays.iter().filter(|(name, _)| wanted.columns.contains(name));
        used.map(|(_, info)| Buffer::bytes(info)).sum()
    }
}

struct Chunks {
    zstd: Decompressor,
    buffers: Vec<Buffer>,
    names: Vec<String>,
    inline_refs: Option<Arc<HashMap<String, ArrayRefs>>>,
    grid: Arc<BlockGrid>,
}

impl Decoder for Chunks {
    fn decode(
        &mut self,
        split: &Split,
        index: usize,
        bytes: &[Bytes],
        each: &mut dyn FnMut(&Chunk<'_>) -> Result<()>,
    ) -> Result<()> {
        let block = split.blocks[index];
        let shape = self.grid.shape(split.item, block);
        let chunk_counts: Option<Vec<u64>> =
            self.inline_refs.as_ref().map(|_| self.grid.axes.iter().map(|a| (a.starts.len() - 1) as u64).collect());
        let flat_idx = chunk_counts.as_ref().map(|counts| {
            let place = self.grid.place(split.item, block);
            let coords: Vec<u64> = place.iter().map(|&c| c as u64).collect();
            flatten(&coords, counts) as u64
        });
        let mut columns = Vec::with_capacity(self.buffers.len());
        for (((buffer, name), read), bytes) in
            self.buffers.iter_mut().zip(&self.names).zip(split.reads_of(index)).zip(bytes)
        {
            let slice: &[u8] = if bytes.is_empty()
                && let (Some(refs), Some(flat)) = (&self.inline_refs, flat_idx)
                && let Some(ChunkRef::Inline(inline_bytes)) = refs.get(name).and_then(|a| a.chunks.get(&flat))
            {
                inline_bytes
            } else {
                bytes
            };
            let column = buffer.load(&mut self.zstd, slice, shape);
            columns.push(column.map_err(|e| e.at(&split.reads[read].object))?);
        }
        each(&Chunk {
            item: split.item,
            block,
            offset: Shape::zeros(shape.len()),
            shape,
            selected: None,
            columns,
            extra: vec![],
        })
    }
}
