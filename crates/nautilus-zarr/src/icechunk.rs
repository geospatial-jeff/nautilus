//! Native Icechunk repository reader (Spec V1 and V2) built on [`icechunk_format`] and
//! Nautilus's own [`Fetch`] object-store layer.
//!
//! Resolves branches, tags, or explicit snapshot IDs, reads Icechunk FlatBuffer snapshots and
//! manifests in parallel, and maps inline, native (`chunks/<id>`), and authorized virtual chunks
//! into [`crate::read::Group`] + [`crate::codecs::ChunkCodec`].

use std::collections::{BTreeSet, HashMap};
use std::io::Read;
use std::sync::Arc;

use icechunk_format::format_constants::{
    CompressionAlgorithmBin, FileTypeBin, ICECHUNK_COMPRESSION_OFFSET, ICECHUNK_FILE_HEADER_LEN,
    ICECHUNK_FILE_TYPE_OFFSET, ICECHUNK_FORMAT_MAGIC_BYTES, ICECHUNK_SPEC_VERSION_OFFSET, SpecVersionBin,
};
use icechunk_format::manifest::{ChunkPayload, Manifest};
use icechunk_format::repo_info::RepoInfo;
use icechunk_format::serializers::{deserialize_manifest, deserialize_repo_info, deserialize_snapshot};
use icechunk_format::snapshot::{DimensionName, NodeData};
use icechunk_format::{
    CHUNKS_FILE_PATH, MANIFESTS_FILE_PATH, ManifestId, Path as IcePath, REPO_INFO_FILE_PATH, SNAPSHOTS_FILE_PATH,
    SnapshotId, V1_REFS_FILE_PATH,
};
use nautilus_core::plan::Literal;
use nautilus_core::{Error, Fetch, ReadRange, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::metadata;
use crate::read::{ChunkSource, Group, Member, flatten, whole};
use crate::virtual_refs::{ArrayRefs, ChunkRef, check_allowed_prefix, normalize_chunk_uri};

/// Which version of an Icechunk repository to read.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IcechunkRef {
    /// Read the tip of a named branch (default `"main"`).
    Branch(String),
    /// Read an immutable named tag.
    Tag(String),
    /// Read an explicit snapshot ID.
    Snapshot(String),
}

impl Default for IcechunkRef {
    fn default() -> Self {
        IcechunkRef::Branch("main".to_string())
    }
}

/// An authorized virtual chunk container (mirrors Icechunk's safe-by-default virtual chunk model).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtualContainer {
    /// Authorized URL prefix (e.g. `"s3://noaa-goes16/"`, `"https://example.com/data/"`, `"file:///data/"`).
    pub url_prefix: String,
    /// Optional V2 relative container name (for resolving `vcc://<name>/<relative_path>` virtual refs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// Options for opening an Icechunk repository via [`Group::open_icechunk`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IcechunkOptions {
    /// Group path inside the repository (default `"/"`).
    #[serde(default = "default_group_path")]
    pub group_path: String,
    /// Branch, tag, or snapshot ID to open (default `Branch("main")`).
    #[serde(default)]
    pub reference: IcechunkRef,
    /// Authorized virtual chunk containers (required when any accessed array contains virtual chunks).
    #[serde(default)]
    pub virtual_containers: Vec<VirtualContainer>,
}

fn default_group_path() -> String {
    "/".to_string()
}

/// Opens an Icechunk repository (Spec V1 or V2) at `path`, reading both native and authorized virtual
/// chunks through `fetch`.
pub(crate) fn open_icechunk(
    fetch: &dyn Fetch,
    path: &str,
    options: &IcechunkOptions,
    used: &[String],
    missing: Option<Literal>,
    include_coords: bool,
) -> Result<Group> {
    let base = path.trim_end_matches('/');
    let snapshot_id = resolve_snapshot_id(fetch, base, &options.reference)?;

    let snap_obj = format!("{base}/{SNAPSHOTS_FILE_PATH}/{snapshot_id}");
    let snap_bytes = fetch.read(&[whole(snap_obj.clone(), 4 << 20)])?.remove(0);
    if snap_bytes.is_empty() {
        return Err(Error::invalid(format!("{path}: Icechunk snapshot {snapshot_id} not found at {snap_obj}")));
    }
    let (spec_ver, snap_payload) =
        decode_icechunk_file(&snap_bytes, FileTypeBin::Snapshot).map_err(|e| e.at(&snap_obj))?;
    let snapshot = Arc::new(
        deserialize_snapshot(spec_ver, snap_payload)
            .map_err(|e| Error::data(format!("{snap_obj}: failed to deserialize Icechunk snapshot: {e}")))?,
    );

    let norm_group = normalize_group_path(&options.group_path);
    let group_ice_path = IcePath::try_from(norm_group.as_str())
        .map_err(|e| Error::invalid(format!("{path}: invalid Icechunk group path {:?}: {e}", options.group_path)))?;

    let mut spatial = None;
    let mut members: Vec<Member> = Vec::new();
    let mut array_nodes: HashMap<String, (icechunk_format::NodeId, Vec<u64>, Vec<ManifestId>)> = HashMap::new();

    for node_res in snapshot.clone().iter_arc(&group_ice_path) {
        let node = node_res.map_err(|e| Error::data(format!("{snap_obj}: {e}")))?;
        let node_path = node.path.to_string();
        if node_path == norm_group {
            if let Ok(doc) = serde_json::from_slice::<Value>(&node.user_data) {
                spatial = metadata::parse_spatial_ref(&doc["attributes"]);
            }
            continue;
        }
        let Some(rel) = relative_child_name(&norm_group, &node_path) else { continue };
        let NodeData::Array { shape, dimension_names, manifests } = node.node_data else { continue };
        let doc = build_zarr_v3_doc(&node.user_data, &shape, dimension_names.as_deref())
            .map_err(|e| e.at(format!("{path}/{rel}")))?;
        let chunk_counts: Vec<u64> = shape.num_chunks().map(u64::from).collect();
        let manifest_ids: Vec<ManifestId> = manifests.into_iter().map(|m| m.object_id).collect();
        members.push((rel.to_string(), doc));
        array_nodes.insert(rel.to_string(), (node.id, chunk_counts, manifest_ids));
    }

    if members.is_empty() {
        return Err(Error::invalid(format!("{path}: Icechunk group {norm_group} has no arrays")));
    }

    // Collect unique ManifestIds across requested arrays + 1-D coordinate arrays.
    let effective_used: Vec<String> =
        if used.is_empty() { members.iter().map(|(n, _)| n.clone()).collect() } else { used.to_vec() };
    let mut needed_arrays: Vec<String> = Vec::new();
    let mut manifest_ids: BTreeSet<ManifestId> = BTreeSet::new();
    for (name, mdoc) in &members {
        let is_coord = metadata::extent(mdoc).is_some_and(|(_, dims)| dims == [name.as_str()]);
        if effective_used.iter().any(|u| u == name) || (include_coords && is_coord) || is_coord {
            needed_arrays.push(name.clone());
            if let Some((_, _, mids)) = array_nodes.get(name) {
                manifest_ids.extend(mids.iter().cloned());
            }
        }
    }

    // Fetch all required Icechunk manifests in a single parallel batch.
    let manifest_list: Vec<ManifestId> = manifest_ids.into_iter().collect();
    let manifest_reads: Vec<ReadRange> =
        manifest_list.iter().map(|id| whole(format!("{base}/{MANIFESTS_FILE_PATH}/{id}"), 4 << 20)).collect();
    let manifest_bytes = if manifest_reads.is_empty() { vec![] } else { fetch.read(&manifest_reads)? };

    let mut loaded_manifests: HashMap<ManifestId, Arc<Manifest>> = HashMap::with_capacity(manifest_list.len());
    for ((mid, read), raw) in manifest_list.into_iter().zip(manifest_reads).zip(manifest_bytes) {
        if raw.is_empty() {
            return Err(Error::data(format!("{}: Icechunk manifest {mid} is missing", read.object)));
        }
        let (m_ver, payload) = decode_icechunk_file(&raw, FileTypeBin::Manifest).map_err(|e| e.at(&read.object))?;
        let manifest = deserialize_manifest(m_ver, payload)
            .map_err(|e| Error::data(format!("{}: failed to deserialize manifest: {e}", read.object)))?;
        loaded_manifests.insert(mid, Arc::new(manifest));
    }

    let allowed_prefixes: Vec<String> = options.virtual_containers.iter().map(|c| c.url_prefix.clone()).collect();
    let mut named_containers: HashMap<String, String> = HashMap::new();
    for c in &options.virtual_containers {
        if let Some(name) = &c.name {
            named_containers.insert(name.clone(), c.url_prefix.clone());
        }
    }

    // Build ArrayRefs for each needed array from its manifests.
    let mut refs: HashMap<String, ArrayRefs> = HashMap::new();
    let mut interned: HashMap<String, Arc<str>> = HashMap::new();

    for arr_name in &needed_arrays {
        let Some((node_id, chunk_counts, mids)) = array_nodes.get(arr_name) else { continue };
        let entry = refs.entry(arr_name.clone()).or_default();
        for mid in mids {
            let Some(manifest) = loaded_manifests.get(mid) else { continue };
            let iter = manifest
                .clone()
                .iter(node_id.clone())
                .map_err(|e| Error::data(format!("{path}: reading manifest {mid} for {arr_name}: {e}")))?;
            for item in iter {
                let (coords, payload) = item.map_err(|e| Error::data(format!("{path}: manifest {mid} entry: {e}")))?;
                let coords_u64: Vec<u64> = coords.0.iter().map(|&c| u64::from(c)).collect();
                let flat = flatten(&coords_u64, chunk_counts) as u64;
                let cref = match payload {
                    ChunkPayload::Inline(bytes) => ChunkRef::Inline(bytes),
                    ChunkPayload::Ref(r) => {
                        let obj_str = format!("{base}/{CHUNKS_FILE_PATH}/{}", r.id);
                        let obj = interned.entry(obj_str.clone()).or_insert_with(|| obj_str.as_str().into()).clone();
                        ChunkRef::Range { object: obj, offset: r.offset, length: r.length }
                    }
                    ChunkPayload::Virtual(vref) => {
                        let resolved_url = resolve_virtual_url(&vref.location, &named_containers)?;
                        if allowed_prefixes.is_empty() {
                            return Err(Error::invalid(format!(
                                "{resolved_url}: Icechunk array '{arr_name}' references virtual chunks; pass explicit virtual_chunk_containers to authorize access"
                            )));
                        }
                        check_allowed_prefix(&resolved_url, &allowed_prefixes)?;
                        let norm = normalize_chunk_uri(&resolved_url)?;
                        let obj = interned.entry(norm.clone()).or_insert_with(|| norm.as_str().into()).clone();
                        ChunkRef::Range { object: obj, offset: vref.offset, length: vref.length }
                    }
                    other => {
                        return Err(Error::unsupported(format!(
                            "{path}: unsupported Icechunk chunk payload {other:?}"
                        )));
                    }
                };
                entry.chunks.insert(flat, cref);
            }
        }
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

fn resolve_virtual_url(
    location: &icechunk_format::manifest::VirtualChunkLocation,
    named_containers: &HashMap<String, String>,
) -> Result<String> {
    if let Some((name, rel)) = location.parse_vcc() {
        let prefix = named_containers.get(name).ok_or_else(|| {
            Error::invalid(format!("{}: virtual chunk container '{name}' is not configured", location.url()))
        })?;
        return Ok(format!("{}/{}", prefix.trim_end_matches('/'), rel.trim_start_matches('/')));
    }
    Ok(location.url().to_string())
}

fn resolve_snapshot_id(fetch: &dyn Fetch, base: &str, reference: &IcechunkRef) -> Result<SnapshotId> {
    if let IcechunkRef::Snapshot(id) = reference {
        return SnapshotId::try_from(id.as_str())
            .map_err(|e| Error::invalid(format!("{base}: invalid snapshot id {id:?}: {e}")));
    }

    // Spec V2 stores all branches & tags in `{base}/repo`.
    let repo_obj = format!("{base}/{REPO_INFO_FILE_PATH}");
    let repo_bytes = fetch.read(&[whole(repo_obj.clone(), 4 << 20)])?.remove(0);
    if !repo_bytes.is_empty() {
        let (ver, payload) = decode_icechunk_file(&repo_bytes, FileTypeBin::RepoInfo).map_err(|e| e.at(&repo_obj))?;
        let info: RepoInfo = deserialize_repo_info(ver, payload)
            .map_err(|e| Error::data(format!("{repo_obj}: failed to deserialize RepoInfo: {e}")))?;
        return match reference {
            IcechunkRef::Branch(name) => {
                info.resolve_branch(name).map_err(|e| Error::invalid(format!("{base}: Icechunk branch {name:?}: {e}")))
            }
            IcechunkRef::Tag(name) => {
                info.resolve_tag(name).map_err(|e| Error::invalid(format!("{base}: Icechunk tag {name:?}: {e}")))
            }
            IcechunkRef::Snapshot(_) => unreachable!(),
        };
    }

    // Spec V1 fallback: `{base}/refs/branch.<name>/ref.json` or `{base}/refs/tag.<name>/ref.json`.
    let ref_obj = match reference {
        IcechunkRef::Branch(name) => format!("{base}/{V1_REFS_FILE_PATH}/branch.{name}/ref.json"),
        IcechunkRef::Tag(name) => format!("{base}/{V1_REFS_FILE_PATH}/tag.{name}/ref.json"),
        IcechunkRef::Snapshot(_) => unreachable!(),
    };
    let ref_bytes = fetch.read(&[whole(ref_obj.clone(), 64 << 10)])?.remove(0);
    if ref_bytes.is_empty() {
        return Err(Error::invalid(format!(
            "{base}: not an Icechunk repository or ref {reference:?} not found (missing {REPO_INFO_FILE_PATH} and {ref_obj})"
        )));
    }
    let ref_json: Value = serde_json::from_slice(&ref_bytes).map_err(|e| Error::data(format!("{ref_obj}: {e}")))?;
    let snap_str =
        ref_json["snapshot"].as_str().ok_or_else(|| Error::data(format!("{ref_obj}: missing 'snapshot' field")))?;
    SnapshotId::try_from(snap_str).map_err(|e| Error::data(format!("{ref_obj}: invalid snapshot id {snap_str:?}: {e}")))
}

/// Validates Icechunk's 39-byte binary file header and decompresses its payload if zstd-compressed.
pub(crate) fn decode_icechunk_file(bytes: &[u8], expected_type: FileTypeBin) -> Result<(SpecVersionBin, Vec<u8>)> {
    if bytes.len() < ICECHUNK_FILE_HEADER_LEN {
        return Err(Error::data(format!(
            "Icechunk file too short ({} bytes, need at least {ICECHUNK_FILE_HEADER_LEN})",
            bytes.len()
        )));
    }
    if &bytes[..ICECHUNK_FORMAT_MAGIC_BYTES.len()] != ICECHUNK_FORMAT_MAGIC_BYTES {
        return Err(Error::data("invalid Icechunk magic header"));
    }
    let spec_ver = SpecVersionBin::try_from(bytes[ICECHUNK_SPEC_VERSION_OFFSET])
        .map_err(|e| Error::unsupported(format!("Icechunk spec version: {e}")))?;
    let file_type = FileTypeBin::try_from(bytes[ICECHUNK_FILE_TYPE_OFFSET])
        .map_err(|e| Error::data(format!("Icechunk file type: {e}")))?;
    if file_type != expected_type {
        return Err(Error::data(format!("unexpected Icechunk file type {file_type:?}, expected {expected_type:?}")));
    }
    let comp = CompressionAlgorithmBin::try_from(bytes[ICECHUNK_COMPRESSION_OFFSET])
        .map_err(|e| Error::unsupported(format!("Icechunk compression: {e}")))?;
    let body = &bytes[ICECHUNK_FILE_HEADER_LEN..];
    let payload = match comp {
        CompressionAlgorithmBin::None => body.to_vec(),
        CompressionAlgorithmBin::Zstd => {
            let mut decoder = zstd::stream::read::Decoder::new(body)
                .map_err(|e| Error::data(format!("Icechunk zstd decoder init failed: {e}")))?;
            let mut out = Vec::new();
            decoder
                .read_to_end(&mut out)
                .map_err(|e| Error::data(format!("Icechunk zstd decompression failed: {e}")))?;
            out
        }
    };
    Ok((spec_ver, payload))
}

/// Encodes an Icechunk binary file header + zstd payload (used in unit tests).
#[cfg(test)]
fn encode_icechunk_file(spec_ver: SpecVersionBin, file_type: FileTypeBin, payload: &[u8]) -> Vec<u8> {
    let mut header = vec![0u8; ICECHUNK_FILE_HEADER_LEN];
    header[..ICECHUNK_FORMAT_MAGIC_BYTES.len()].copy_from_slice(ICECHUNK_FORMAT_MAGIC_BYTES);
    header[ICECHUNK_SPEC_VERSION_OFFSET] = spec_ver as u8;
    header[ICECHUNK_FILE_TYPE_OFFSET] = file_type as u8;
    header[ICECHUNK_COMPRESSION_OFFSET] = CompressionAlgorithmBin::Zstd as u8;
    let compressed = zstd::bulk::compress(payload, 1).expect("zstd compress");
    header.extend_from_slice(&compressed);
    header
}

fn normalize_group_path(path: &str) -> String {
    let trimmed = path.trim();
    if trimmed.is_empty() || trimmed == "/" {
        return "/".to_string();
    }
    let stripped = trimmed.trim_matches('/');
    format!("/{stripped}")
}

fn relative_child_name<'a>(group: &str, node_path: &'a str) -> Option<&'a str> {
    let rest =
        if group == "/" { node_path.strip_prefix('/')? } else { node_path.strip_prefix(group)?.strip_prefix('/')? };
    if rest.is_empty() || rest.contains('/') {
        return None;
    }
    Some(rest)
}

fn build_zarr_v3_doc(
    user_data: &[u8],
    shape: &icechunk_format::snapshot::ArrayShape,
    dim_names: Option<&[DimensionName]>,
) -> Result<Value> {
    let mut doc: Value = serde_json::from_slice(user_data)
        .map_err(|e| Error::data(format!("Icechunk node user_data is not valid Zarr v3 JSON: {e}")))?;
    let obj = doc.as_object_mut().ok_or_else(|| Error::data("Icechunk node user_data must be a JSON object"))?;
    obj.entry("zarr_format").or_insert_with(|| json!(3));
    obj.entry("node_type").or_insert_with(|| json!("array"));
    if !obj.contains_key("shape") {
        let dims: Vec<u64> = shape.iter().map(|d| d.array_length()).collect();
        obj.insert("shape".into(), json!(dims));
    }
    if !obj.contains_key("dimension_names")
        && let Some(names) = dim_names
    {
        let vals: Vec<Value> = names
            .iter()
            .map(|d| match d {
                DimensionName::Name(s) => Value::String(s.clone()),
                DimensionName::NotSpecified => Value::Null,
            })
            .collect();
        obj.insert("dimension_names".into(), Value::Array(vals));
    }
    obj.entry("attributes").or_insert_with(|| Value::Object(Map::new()));
    Ok(doc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use chrono::Utc;
    use icechunk_format::manifest::{ChunkInfo, ManifestExtents, ManifestRef, VirtualChunkLocation, VirtualChunkRef};
    use icechunk_format::repo_info::UpdateType;
    use icechunk_format::snapshot::{ArrayShape, NodeSnapshot, Snapshot, SnapshotInfo};
    use icechunk_format::{ChunkId, ChunkIndices, NodeId};
    use nautilus_core::{Source, Values, Wanted};
    use zarrs::array::codec::array_to_bytes::codec_chain::CodecChain;
    use zarrs::array::{ArrayBytes, ArrayToBytesCodecTraits, CodecOptions, DataType as Zdt, FillValue, data_type};
    use zarrs::metadata::v3::MetadataV3;

    struct DiskFetch;
    impl Fetch for DiskFetch {
        fn read(&self, reads: &[ReadRange]) -> Result<Vec<Bytes>> {
            reads
                .iter()
                .map(|r| {
                    let path = std::path::Path::new(&*r.object);
                    if !path.exists() {
                        if r.range.is_none() {
                            return Ok(Bytes::new());
                        }
                        return Err(Error::io(format!("{}: not found", r.object)));
                    }
                    let all = std::fs::read(path)?;
                    match &r.range {
                        Some(range) => Ok(Bytes::copy_from_slice(&all[range.start as usize..range.end as usize])),
                        None => Ok(Bytes::from(all)),
                    }
                })
                .collect()
        }
        fn list(&self, address: &str) -> Result<Vec<(String, u64)>> {
            let mut out = vec![];
            for entry in std::fs::read_dir(address)? {
                let entry = entry?;
                if entry.file_type()?.is_file() {
                    out.push((entry.path().display().to_string(), entry.metadata()?.len()));
                }
            }
            out.sort();
            Ok(out)
        }
    }

    #[test]
    fn reads_icechunk_v2_native_inline_and_virtual_gzip_chunks() {
        let dir = tempfile::tempdir().unwrap();
        let repo_dir = dir.path().join("repo.icechunk");
        let archive_dir = dir.path().join("archive");
        std::fs::create_dir_all(repo_dir.join(SNAPSHOTS_FILE_PATH)).unwrap();
        std::fs::create_dir_all(repo_dir.join(MANIFESTS_FILE_PATH)).unwrap();
        std::fs::create_dir_all(repo_dir.join(CHUNKS_FILE_PATH)).unwrap();
        std::fs::create_dir_all(&archive_dir).unwrap();

        // Encode 2 chunks of a 4x2 float32 array (chunk shape 2x2) using gzip!
        let codecs_json = json!([
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "gzip", "configuration": {"level": 1}}
        ]);
        let metas: Vec<MetadataV3> = serde_json::from_value(codecs_json.clone()).unwrap();
        let chain = CodecChain::from_metadata(&metas).unwrap();
        let cshape = vec![std::num::NonZeroU64::new(2).unwrap(), std::num::NonZeroU64::new(2).unwrap()];
        let dt: Zdt = data_type::float32();
        let fill = FillValue::new(0f32.to_le_bytes().to_vec());

        let c0_vals: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
        let c1_vals: [f32; 4] = [10.0, 20.0, 30.0, 40.0];
        let c0_raw: Vec<u8> = c0_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let c1_raw: Vec<u8> = c1_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let c0_enc = chain.encode(ArrayBytes::from(c0_raw), &cshape, &dt, &fill, &CodecOptions::default()).unwrap();
        let c1_enc = chain.encode(ArrayBytes::from(c1_raw), &cshape, &dt, &fill, &CodecOptions::default()).unwrap();

        // Chunk 0 lives natively in Icechunk `chunks/<id>`; Chunk 1 lives virtually inside an external file at offset 16!
        let native_chunk_id = ChunkId::random();
        std::fs::write(repo_dir.join(CHUNKS_FILE_PATH).join(native_chunk_id.to_string()), &c0_enc).unwrap();

        let ext_file = archive_dir.join("legacy.nc");
        let mut ext_bytes = vec![0xAAu8; 16];
        let v_offset = ext_bytes.len() as u64;
        ext_bytes.extend_from_slice(&c1_enc);
        ext_bytes.extend_from_slice(&[0xBBu8; 8]);
        std::fs::write(&ext_file, &ext_bytes).unwrap();
        let ext_url = format!("file://{}", ext_file.display());

        // 1-D coordinate `y` stored as an Inline chunk!
        let y_raw: Vec<u8> = [100i64, 200, 300, 400].iter().flat_map(|v| v.to_le_bytes()).collect();

        let temp_node_id = NodeId::random();
        let y_node_id = NodeId::random();
        let manifest_id = ManifestId::random();
        let mut chunk_infos = vec![
            ChunkInfo {
                node: temp_node_id.clone(),
                coord: ChunkIndices(vec![0, 0]),
                payload: ChunkPayload::Ref(icechunk_format::manifest::ChunkRef {
                    id: native_chunk_id,
                    offset: 0,
                    length: c0_enc.len() as u64,
                }),
            },
            ChunkInfo {
                node: temp_node_id.clone(),
                coord: ChunkIndices(vec![1, 0]),
                payload: ChunkPayload::Virtual(VirtualChunkRef {
                    location: VirtualChunkLocation::from_url(&ext_url).unwrap(),
                    offset: v_offset,
                    length: c1_enc.len() as u64,
                    checksum: None,
                }),
            },
            ChunkInfo {
                node: y_node_id.clone(),
                coord: ChunkIndices(vec![0]),
                payload: ChunkPayload::Inline(Bytes::from(y_raw)),
            },
        ];
        chunk_infos.sort_by(|a, b| (&a.node, &a.coord).cmp(&(&b.node, &b.coord)));
        let manifest = Manifest::from_sorted_vec(&manifest_id, chunk_infos, None).unwrap().unwrap();
        std::fs::write(
            repo_dir.join(MANIFESTS_FILE_PATH).join(manifest_id.to_string()),
            encode_icechunk_file(SpecVersionBin::V2, FileTypeBin::Manifest, manifest.bytes()),
        )
        .unwrap();

        let temp_zarr = json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 2],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "chunk_key_encoding": {"name": "default"},
            "fill_value": 0.0,
            "codecs": codecs_json,
            "dimension_names": ["y", "x"],
            "attributes": {}
        });
        let y_zarr = json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4],
            "data_type": "int64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
            "chunk_key_encoding": {"name": "default"},
            "fill_value": 0,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y"],
            "attributes": {}
        });
        let root_zarr = json!({"zarr_format": 3, "node_type": "group", "attributes": {}});

        let snap_id = SnapshotId::random();
        let mut nodes = vec![
            NodeSnapshot {
                id: NodeId::random(),
                path: IcePath::root(),
                user_data: Bytes::from(root_zarr.to_string()),
                node_data: NodeData::Group,
            },
            NodeSnapshot {
                id: temp_node_id,
                path: IcePath::try_from("/temp").unwrap(),
                user_data: Bytes::from(temp_zarr.to_string()),
                node_data: NodeData::Array {
                    shape: ArrayShape::new([(4, 2), (2, 1)]).unwrap(),
                    dimension_names: Some(vec!["y".into(), "x".into()]),
                    manifests: vec![ManifestRef { object_id: manifest_id.clone(), extents: ManifestExtents::ALL }],
                },
            },
            NodeSnapshot {
                id: y_node_id,
                path: IcePath::try_from("/y").unwrap(),
                user_data: Bytes::from(y_zarr.to_string()),
                node_data: NodeData::Array {
                    shape: ArrayShape::new([(4, 1)]).unwrap(),
                    dimension_names: Some(vec!["y".into()]),
                    manifests: vec![ManifestRef { object_id: manifest_id.clone(), extents: ManifestExtents::ALL }],
                },
            },
        ];
        nodes.sort_by(|a, b| a.path.cmp(&b.path));
        let manifest_files = vec![icechunk_format::snapshot::ManifestFileInfo {
            id: manifest_id,
            size_bytes: manifest.bytes().len() as u64,
            num_chunk_refs: 3,
        }];
        let snapshot = Snapshot::from_iter(
            Some(snap_id.clone()),
            None,
            SpecVersionBin::V2,
            "initial commit",
            None,
            manifest_files,
            None,
            nodes.into_iter().map(Ok::<_, icechunk_format::IcechunkFormatError>),
        )
        .unwrap();
        std::fs::write(
            repo_dir.join(SNAPSHOTS_FILE_PATH).join(snap_id.to_string()),
            encode_icechunk_file(SpecVersionBin::V2, FileTypeBin::Snapshot, snapshot.bytes()),
        )
        .unwrap();

        let status = icechunk_format::repo_info::RepoStatus {
            availability: icechunk_format::repo_info::RepoAvailability::Online,
            set_at: Utc::now(),
            limited_availability_reason: None,
        };
        let repo_info = RepoInfo::new(
            SpecVersionBin::V2,
            [("v1", snap_id.clone())],
            [("main", snap_id.clone())],
            std::iter::empty::<&str>(),
            [SnapshotInfo {
                id: snap_id,
                parent_id: None,
                flushed_at: Utc::now(),
                message: "initial commit".into(),
                metadata: Default::default(),
                pruned_ancestor_tx_logs: vec![],
            }],
            &Default::default(),
            icechunk_format::repo_info::UpdateInfo {
                update_type: UpdateType::RepoInitializedUpdate,
                update_time: Utc::now(),
                previous_updates: std::iter::empty(),
            },
            None,
            100,
            None,
            None,
            None::<std::iter::Empty<u16>>,
            None::<std::iter::Empty<u16>>,
            &status,
        )
        .unwrap();
        std::fs::write(
            repo_dir.join(REPO_INFO_FILE_PATH),
            encode_icechunk_file(SpecVersionBin::V2, FileTypeBin::RepoInfo, repo_info.bytes()),
        )
        .unwrap();

        let repo_str = repo_dir.display().to_string();

        // 1) Without authorizing virtual_containers, opening must refuse safely!
        let denied = open_icechunk(&DiskFetch, &repo_str, &IcechunkOptions::default(), &["temp".into()], None, true)
            .unwrap_err();
        assert!(denied.message.contains("virtual_chunk_containers"), "{denied}");

        // 2) With explicit virtual_containers, both native + virtual + inline coord decode cleanly!
        let opts = IcechunkOptions {
            group_path: "/".into(),
            reference: IcechunkRef::Branch("main".into()),
            virtual_containers: vec![VirtualContainer {
                url_prefix: format!("file://{}", archive_dir.display()),
                name: None,
            }],
        };
        let group = open_icechunk(&DiskFetch, &repo_str, &opts, &["temp".into(), "y".into()], None, true).unwrap();
        let wanted = Wanted { columns: vec!["temp".into()], ..Wanted::default() };
        let splits = group.splits(&wanted, &group.outline(&wanted).unwrap()).unwrap();
        let mut decoder = group.decoder(&wanted).unwrap();
        let mut got: Vec<f32> = vec![];
        for split in &splits {
            let bytes = DiskFetch.read(&split.reads).unwrap();
            decoder
                .decode(split, 0, &bytes, &mut |chunk| {
                    let Values::Float32(vals) = &chunk.columns[0].values else { panic!() };
                    got.extend_from_slice(vals);
                    Ok(())
                })
                .unwrap();
        }
        assert_eq!(got, vec![1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]);
    }
}
