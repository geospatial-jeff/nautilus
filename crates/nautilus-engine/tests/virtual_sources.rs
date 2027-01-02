//! End-to-end engine tests for `read_icechunk` (native, inline, and authorized virtual chunks)
//! through `nautilus_engine::run`.

use std::fs;
use std::io::Write;
use std::sync::Arc;

use arrow::array::AsArray;
use arrow::datatypes::{Float64Type, Int32Type};
use bytes::Bytes;
use chrono::Utc;
use icechunk_format::format_constants::{
    CompressionAlgorithmBin, FileTypeBin, ICECHUNK_FORMAT_MAGIC_BYTES, SpecVersionBin,
};
use icechunk_format::manifest::{
    ChunkInfo, ChunkPayload, ChunkRef as IceChunkRef, Manifest, ManifestExtents, ManifestRef, VirtualChunkLocation,
    VirtualChunkRef,
};
use icechunk_format::repo_info::{RepoAvailability, RepoInfo, RepoStatus, UpdateInfo, UpdateType};
use icechunk_format::snapshot::{ArrayShape, ManifestFileInfo, NodeData, NodeSnapshot, Snapshot, SnapshotInfo};
use icechunk_format::{
    CHUNKS_FILE_PATH, ChunkId, ChunkIndices, MANIFESTS_FILE_PATH, ManifestId, NodeId, Path as IcePath,
    REPO_INFO_FILE_PATH, SNAPSHOTS_FILE_PATH, SnapshotId,
};
use nautilus_core::telemetry::Tier;
use nautilus_engine::{Options, RecorderRegistry, run};
use serde_json::json;

fn write_icechunk_file(path: &std::path::Path, file_type: FileTypeBin, payload: &[u8]) {
    let mut header = Vec::with_capacity(39);
    header.extend_from_slice(ICECHUNK_FORMAT_MAGIC_BYTES);
    header.extend_from_slice(&[0u8; 24]);
    header.push(SpecVersionBin::V2 as u8);
    header.push(file_type as u8);
    header.push(CompressionAlgorithmBin::Zstd as u8);
    let compressed = zstd::bulk::compress(payload, 1).unwrap();
    let mut full = header;
    full.extend_from_slice(&compressed);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, full).unwrap();
}

fn gzip_compress(data: &[u8]) -> Vec<u8> {
    let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(data).unwrap();
    enc.finish().unwrap()
}

fn build_test_icechunk_repo(root: &std::path::Path, ext_file: &std::path::Path) -> (SnapshotId, String) {
    let snap_id = SnapshotId::random();
    let manifest_id = ManifestId::random();
    let chunk_id = ChunkId::random();

    // Chunk 0 (native): [10.0, 20.0] gzip-compressed
    let c0_gz = gzip_compress(&[10.0f32, 20.0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    fs::create_dir_all(root.join(CHUNKS_FILE_PATH)).unwrap();
    fs::write(root.join(CHUNKS_FILE_PATH).join(chunk_id.to_string()), &c0_gz).unwrap();

    // Chunk 1 (virtual): [30.0, 40.0] gzip-compressed inside external file
    let c1_gz = gzip_compress(&[30.0f32, 40.0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let mut ext_blob = vec![0xEEu8; 24];
    let virt_offset = ext_blob.len() as u64;
    ext_blob.extend_from_slice(&c1_gz);
    fs::write(ext_file, &ext_blob).unwrap();
    let ext_uri = format!("file://{}", ext_file.display());

    // Coordinate array `y` (inline): [100, 200]
    let y_bytes: Vec<u8> = [100i32, 200].iter().flat_map(|v| v.to_le_bytes()).collect();

    let temp_node = NodeId::random();
    let y_node = NodeId::random();

    let mut chunk_infos = vec![
        ChunkInfo {
            node: temp_node.clone(),
            coord: ChunkIndices(vec![0, 0]),
            payload: ChunkPayload::Ref(IceChunkRef { id: chunk_id, offset: 0, length: c0_gz.len() as u64 }),
        },
        ChunkInfo {
            node: temp_node.clone(),
            coord: ChunkIndices(vec![1, 0]),
            payload: ChunkPayload::Virtual(VirtualChunkRef {
                location: VirtualChunkLocation::from_url(&ext_uri).unwrap(),
                offset: virt_offset,
                length: c1_gz.len() as u64,
                checksum: None,
            }),
        },
        ChunkInfo {
            node: y_node.clone(),
            coord: ChunkIndices(vec![0]),
            payload: ChunkPayload::Inline(Bytes::from(y_bytes)),
        },
    ];
    chunk_infos.sort_by(|a, b| (&a.node, &a.coord).cmp(&(&b.node, &b.coord)));
    let manifest = Manifest::from_sorted_vec(&manifest_id, chunk_infos, None).unwrap().unwrap();
    write_icechunk_file(
        &root.join(MANIFESTS_FILE_PATH).join(manifest_id.to_string()),
        FileTypeBin::Manifest,
        manifest.bytes(),
    );

    let temp_meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 2],
        "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0.0,
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "gzip", "configuration": {"level": 5}}
        ],
        "dimension_names": ["y", "x"],
        "attributes": {}
    });
    let y_meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2],
        "data_type": "int32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["y"],
        "attributes": {}
    });
    let root_meta = json!({"zarr_format": 3, "node_type": "group", "attributes": {}});

    let mut nodes = vec![
        NodeSnapshot {
            id: NodeId::random(),
            path: IcePath::root(),
            user_data: Bytes::from(root_meta.to_string()),
            node_data: NodeData::Group,
        },
        NodeSnapshot {
            id: temp_node,
            path: IcePath::try_from("/temp").unwrap(),
            user_data: Bytes::from(temp_meta.to_string()),
            node_data: NodeData::Array {
                shape: ArrayShape::new([(2, 2), (2, 1)]).unwrap(),
                dimension_names: Some(vec!["y".into(), "x".into()]),
                manifests: vec![ManifestRef { object_id: manifest_id.clone(), extents: ManifestExtents::ALL }],
            },
        },
        NodeSnapshot {
            id: y_node,
            path: IcePath::try_from("/y").unwrap(),
            user_data: Bytes::from(y_meta.to_string()),
            node_data: NodeData::Array {
                shape: ArrayShape::new([(2, 1)]).unwrap(),
                dimension_names: Some(vec!["y".into()]),
                manifests: vec![ManifestRef { object_id: manifest_id.clone(), extents: ManifestExtents::ALL }],
            },
        },
    ];
    nodes.sort_by(|a, b| a.path.cmp(&b.path));
    let manifest_files =
        vec![ManifestFileInfo { id: manifest_id, size_bytes: manifest.bytes().len() as u64, num_chunk_refs: 3 }];
    let snap = Snapshot::from_iter(
        Some(snap_id.clone()),
        None,
        SpecVersionBin::V2,
        "commit",
        None,
        manifest_files,
        None,
        nodes.into_iter().map(Ok::<_, icechunk_format::IcechunkFormatError>),
    )
    .unwrap();
    write_icechunk_file(&root.join(SNAPSHOTS_FILE_PATH).join(snap_id.to_string()), FileTypeBin::Snapshot, snap.bytes());

    let status =
        RepoStatus { availability: RepoAvailability::Online, set_at: Utc::now(), limited_availability_reason: None };
    let repo_info = RepoInfo::new(
        SpecVersionBin::V2,
        [("v1", snap_id.clone())],
        [("main", snap_id.clone())],
        std::iter::empty::<&str>(),
        [SnapshotInfo {
            id: snap_id.clone(),
            parent_id: None,
            flushed_at: Utc::now(),
            message: "commit".into(),
            metadata: Default::default(),
            pruned_ancestor_tx_logs: vec![],
        }],
        &Default::default(),
        UpdateInfo {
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
    write_icechunk_file(&root.join(REPO_INFO_FILE_PATH), FileTypeBin::RepoInfo, repo_info.bytes());

    (snap_id, format!("file://{}/", ext_file.parent().unwrap().display()))
}

#[test]
fn engine_runs_icechunk_native_inline_and_virtual_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path().join("repo.icechunk");
    let ext = dir.path().join("ext_archive.nc");
    let (snap_id, allowed_prefix) = build_test_icechunk_repo(&repo, &ext);

    // 1. Refused without virtual_containers (safe by default).
    let unauthorized_plan = json!({
        "version": 2,
        "nodes": [
            {"read_icechunk": {"path": repo.to_str().unwrap(), "branch": "main"}},
            {"group_by": {
                "input": 0,
                "keys": ["y"],
                "aggregates": [{"name": "total", "function": "sum", "value": {"column": "temp"}}]
            }}
        ],
        "outputs": [{"input": 1, "sink": "collect"}]
    })
    .to_string();
    let reg = Arc::new(RecorderRegistry::new(Tier::Off, 0));
    let err = run(&unauthorized_plan, &[], Options { threads: Some(2), ..Options::default() }, &reg, &mut || false)
        .unwrap_err();
    assert!(err.to_string().contains("virtual_chunk_containers"), "unexpected error: {err}");

    // 2. Succeeds with authorized virtual_containers via branch, tag, and snapshot refs.
    for ref_field in [json!({"branch": "main"}), json!({"tag": "v1"}), json!({"snapshot": snap_id.to_string()})] {
        let mut read_node = json!({
            "path": repo.to_str().unwrap(),
            "virtual_containers": [{"url_prefix": allowed_prefix}]
        });
        for (k, v) in ref_field.as_object().unwrap() {
            read_node[k] = v.clone();
        }
        let authorized_plan = json!({
            "version": 2,
            "nodes": [
                {"read_icechunk": read_node},
                {"group_by": {
                    "input": 0,
                    "keys": ["y"],
                    "aggregates": [{"name": "total", "function": "sum", "value": {"column": "temp"}}]
                }}
            ],
            "outputs": [{"input": 1, "sink": "collect"}]
        })
        .to_string();
        let reg = Arc::new(RecorderRegistry::new(Tier::Off, 0));
        let mut batches =
            run(&authorized_plan, &[], Options { threads: Some(2), ..Options::default() }, &reg, &mut || false)
                .unwrap();
        let batch = batches.remove(0).unwrap();
        let ys = batch.column(0).as_primitive::<Int32Type>();
        let totals = batch.column(1).as_primitive::<Float64Type>();
        let mut pairs: Vec<(i32, f64)> = (0..batch.num_rows()).map(|i| (ys.value(i), totals.value(i))).collect();
        pairs.sort_by_key(|&(y, _)| y);
        assert_eq!(pairs, vec![(100, 30.0), (200, 70.0)]);
    }
}
