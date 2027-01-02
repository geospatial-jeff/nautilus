"""End-to-end tests for Zarr v3 codec chains, Kerchunk Parquet, VirtualiZarr ManifestStore, and Icechunk."""

from __future__ import annotations

import gzip
import json
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import nautilus as nt
from nautilus import col


def _shuffle_bytes(raw: bytes, elementsize: int) -> bytes:
    count = len(raw) // elementsize
    out = bytearray(len(raw))
    for i in range(count):
        for b in range(elementsize):
            out[b * count + i] = raw[i * elementsize + b]
    return bytes(out)


def _write_zarr_v3_array(
    root: Path,
    name: str,
    data: np.ndarray[Any, Any],
    *,
    chunk_shape: list[int],
    codecs: list[dict[str, Any]],
    dims: list[str],
    fill_value: Any = 0.0,
    encoder: Any,
) -> None:
    arr_dir = root / name
    arr_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": list(data.shape),
        "data_type": str(data.dtype.newbyteorder("=")),
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunk_shape}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": fill_value,
        "codecs": codecs,
        "dimension_names": dims,
        "attributes": {},
    }
    (arr_dir / "zarr.json").write_text(json.dumps(meta))
    grid = [(s + c - 1) // c for s, c in zip(data.shape, chunk_shape, strict=True)]
    for idx in np.ndindex(*grid):
        slices = tuple(
            slice(i * c, min((i + 1) * c, s))
            for i, c, s in zip(idx, chunk_shape, data.shape, strict=True)
        )
        sub = data[slices]
        if list(sub.shape) != chunk_shape:
            padded = np.full(chunk_shape, fill_value, dtype=data.dtype)
            padded[tuple(slice(0, n) for n in sub.shape)] = sub
            sub = padded
        chunk_path = arr_dir / "c" / "/".join(str(i) for i in idx)
        chunk_path.parent.mkdir(parents=True, exist_ok=True)
        chunk_path.write_bytes(encoder(sub))


def test_zarr_v3_codecs_gzip_zlib_shuffle_and_big_endian(tmp_path: Path) -> None:
    store = tmp_path / "codecs.zarr"
    store.mkdir()
    (store / "zarr.json").write_text(
        json.dumps({"zarr_format": 3, "node_type": "group", "attributes": {}})
    )

    vals = np.arange(24, dtype=np.float32).reshape(4, 6)
    _write_zarr_v3_array(
        store,
        "y",
        np.array([0, 1, 2, 3], dtype=np.int32),
        chunk_shape=[4],
        codecs=[{"name": "bytes", "configuration": {"endian": "little"}}],
        dims=["y"],
        fill_value=0,
        encoder=lambda a: np.ascontiguousarray(a.astype("<i4")).tobytes(),
    )
    _write_zarr_v3_array(
        store,
        "gzip_be",
        vals,
        chunk_shape=[2, 3],
        codecs=[
            {"name": "bytes", "configuration": {"endian": "big"}},
            {"name": "gzip", "configuration": {"level": 5}},
        ],
        dims=["y", "x"],
        encoder=lambda a: gzip.compress(np.ascontiguousarray(a.astype(">f4")).tobytes()),
    )
    _write_zarr_v3_array(
        store,
        "zlib_shuffle",
        vals * 2.0,
        chunk_shape=[2, 3],
        codecs=[
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "numcodecs.shuffle", "configuration": {"elementsize": 4}},
            {"name": "numcodecs.zlib", "configuration": {"level": 6}},
        ],
        dims=["y", "x"],
        encoder=lambda a: zlib.compress(
            _shuffle_bytes(np.ascontiguousarray(a.astype("<f4")).tobytes(), 4)
        ),
    )

    out = (
        nt.read_zarr(store)
        .group_by("y")
        .agg(sum_gz=col("gzip_be").sum(), sum_zl=col("zlib_shuffle").sum())
        .collect()
        .sort_by("y")
    )
    assert out["y"].to_pylist() == [0, 1, 2, 3]
    expected = vals.sum(axis=1).tolist()
    assert out["sum_gz"].to_pylist() == pytest.approx(expected)
    assert out["sum_zl"].to_pylist() == pytest.approx([v * 2.0 for v in expected])


def test_kerchunk_parquet_end_to_end_and_write_zarr(tmp_path: Path) -> None:
    # Create an external binary archive mimicking HDF5/NetCDF compressed chunks at arbitrary byte offsets.
    archive = tmp_path / "source_archive.nc"
    blob = bytearray(b"\x00" * 64)
    offsets: list[int] = []
    sizes: list[int] = []
    data = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype="<f4")
    for row in range(2):
        for col_chunk in range(2):
            sub = np.ascontiguousarray(data[row : row + 1, col_chunk * 2 : (col_chunk + 1) * 2])
            encoded = zlib.compress(_shuffle_bytes(sub.tobytes(), 4))
            offsets.append(len(blob))
            sizes.append(len(encoded))
            blob.extend(encoded)
            blob.extend(b"\xff" * 13)
    archive.write_bytes(bytes(blob))

    refs = tmp_path / "kerchunk.parquet"
    (refs / "temp").mkdir(parents=True)
    (refs / "y").mkdir(parents=True)
    (refs / "x").mkdir(parents=True)

    zmeta = {
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": {"zarr_format": 2},
            "temp/.zarray": {
                "zarr_format": 2,
                "shape": [2, 4],
                "chunks": [1, 2],
                "dtype": "<f4",
                "fill_value": 0.0,
                "order": "C",
                "filters": [{"id": "shuffle", "elementsize": 4}],
                "compressor": {"id": "zlib", "level": 6},
            },
            "temp/.zattrs": {"_ARRAY_DIMENSIONS": ["y", "x"]},
            "y/.zarray": {
                "zarr_format": 2,
                "shape": [2],
                "chunks": [2],
                "dtype": "<i4",
                "fill_value": 0,
                "order": "C",
                "filters": None,
                "compressor": None,
            },
            "y/.zattrs": {"_ARRAY_DIMENSIONS": ["y"]},
            "x/.zarray": {
                "zarr_format": 2,
                "shape": [4],
                "chunks": [4],
                "dtype": "<i4",
                "fill_value": 0,
                "order": "C",
                "filters": None,
                "compressor": None,
            },
            "x/.zattrs": {"_ARRAY_DIMENSIONS": ["x"]},
        },
    }
    (refs / ".zmetadata").write_text(json.dumps(zmeta))

    uri = archive.as_uri()
    pq.write_table(
        pa.table(
            {
                "path": pa.array([uri] * 4, type=pa.string()),
                "offset": pa.array(offsets, type=pa.uint64()),
                "size": pa.array(sizes, type=pa.uint64()),
                "raw": pa.array([None] * 4, type=pa.binary()),
            }
        ),
        refs / "temp" / "refs.0.parq",
    )
    pq.write_table(
        pa.table(
            {
                "path": pa.array([None], type=pa.string()),
                "offset": pa.array([0], type=pa.uint64()),
                "size": pa.array([0], type=pa.uint64()),
                "raw": pa.array([struct.pack("<2i", 10, 20)], type=pa.binary()),
            }
        ),
        refs / "y" / "refs.0.parq",
    )
    pq.write_table(
        pa.table(
            {
                "path": pa.array([None], type=pa.string()),
                "offset": pa.array([0], type=pa.uint64()),
                "size": pa.array([0], type=pa.uint64()),
                "raw": pa.array([struct.pack("<4i", 100, 101, 102, 103)], type=pa.binary()),
            }
        ),
        refs / "x" / "refs.0.parq",
    )

    result = (
        nt.read_zarr(refs)
        .filter(col("temp") > 2.0)
        .group_by("y")
        .agg(total=col("temp").sum(), n=col("temp").count())
        .collect()
        .sort_by("y")
    )
    assert result["y"].to_pylist() == [10, 20]
    assert result["total"].to_pylist() == pytest.approx([7.0, 26.0])
    assert result["n"].to_pylist() == [2, 4]

    # Also verify streaming Kerchunk Parquet -> native Zarr v3 output preserves coordinates.
    out_zarr = tmp_path / "materialized.zarr"
    nt.read_zarr(refs).select(scaled=col("temp") * 2.0).write_zarr(out_zarr).run()
    roundtrip = (
        nt.read_zarr(out_zarr)
        .group_by("y")
        .agg(mean_scaled=col("scaled").mean())
        .collect()
        .sort_by("y")
    )
    assert roundtrip["y"].to_pylist() == [10, 20]
    assert roundtrip["mean_scaled"].to_pylist() == pytest.approx([5.0, 13.0])


class _FakeChunkManifest:
    def __init__(
        self,
        paths: np.ndarray[Any, Any],
        offsets: np.ndarray[Any, Any],
        lengths: np.ndarray[Any, Any],
    ):
        self._paths = paths
        self._offsets = offsets
        self._lengths = lengths


class _FakeManifestArray:
    def __init__(self, metadata: dict[str, Any], manifest: _FakeChunkManifest):
        self.metadata = metadata
        self.manifest = manifest


class _FakeManifestGroup:
    def __init__(
        self, arrays: dict[str, _FakeManifestArray], attributes: dict[str, Any] | None = None
    ):
        self.arrays = arrays
        self.attributes = attributes or {}


class _FakeS3Store:
    def __init__(self, region: str, skip_signature: bool = False):
        self.config = {"region": region, "skip_signature": skip_signature}


class _FakeManifestStore:
    def __init__(self, group: _FakeManifestGroup, registry: dict[str, Any] | None = None):
        self._group = group
        self.registry = registry


class _FakeVariable:
    def __init__(self, dims: tuple[str, ...], data: Any, attrs: dict[str, Any] | None = None):
        self.dims = dims
        self.data = data
        self.attrs = attrs or {}


class _FakeVirtualDataset:
    def __init__(self, variables: dict[str, _FakeVariable], attrs: dict[str, Any] | None = None):
        self.variables = variables
        self.attrs = attrs or {}


def test_virtualizarr_manifest_store_and_virtual_dataset(tmp_path: Path) -> None:
    archive = tmp_path / "goes16.nc"
    c0 = gzip.compress(np.array([10.0, 20.0, 30.0], dtype="<f4").tobytes())
    c1 = gzip.compress(np.array([40.0, 50.0, 60.0], dtype="<f4").tobytes())
    blob = b"HDR" + c0 + b"MID" + c1
    archive.write_bytes(blob)

    temp_meta = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 3],
        "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 3]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0.0,
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "gzip", "configuration": {"level": 5}},
        ],
        "dimension_names": ["time", "x"],
        "attributes": {},
    }
    manifest = _FakeChunkManifest(
        paths=np.array([[archive.as_uri()], [archive.as_uri()]], dtype=object),
        offsets=np.array([[3], [3 + len(c0) + 3]], dtype=np.uint64),
        lengths=np.array([[len(c0)], [len(c1)]], dtype=np.uint64),
    )

    time_bytes = np.array([0, 1], dtype="<i4").tobytes()
    time_file = tmp_path / "time_coord.bin"
    time_file.write_bytes(time_bytes)
    time_meta = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2],
        "data_type": "int32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["time"],
        "attributes": {},
    }
    time_manifest = _FakeChunkManifest(
        paths=np.array([time_file.as_uri()], dtype=object),
        offsets=np.array([0], dtype=np.uint64),
        lengths=np.array([len(time_bytes)], dtype=np.uint64),
    )

    # 1. ManifestStore with ObjectStoreRegistry S3 config extraction.
    mstore = _FakeManifestStore(
        _FakeManifestGroup(
            {
                "temp": _FakeManifestArray(temp_meta, manifest),
                "time": _FakeManifestArray(time_meta, time_manifest),
            }
        ),
        registry={"s3://noaa-goes16/": _FakeS3Store("us-east-1", skip_signature=True)},
    )
    ds = nt.read_zarr(mstore)
    doc = nt.plan(
        ds.group_by("time").agg(total=col("temp").sum()).write_parquet(tmp_path / "unused.parquet")
    )
    node = doc["nodes"][0]["read_virtual_zarr"]
    assert node["storage"] == [{"bucket": "noaa-goes16", "region": "us-east-1", "anonymous": True}]

    res = ds.group_by("time").agg(total=col("temp").sum()).collect().sort_by("time")
    assert res["time"].to_pylist() == [0, 1]
    assert res["total"].to_pylist() == pytest.approx([60.0, 150.0])

    # 2. Virtual xarray.Dataset with ManifestArray data + inline numpy 1-D coordinate array.
    vds = _FakeVirtualDataset(
        {
            "temp": _FakeVariable(("time", "x"), _FakeManifestArray(temp_meta, manifest)),
            "time": _FakeVariable(("time",), np.array([202501, 202502], dtype=np.int32)),
        }
    )
    res_vds = (
        nt.read_zarr(vds).group_by("time").agg(mean=col("temp").mean()).collect().sort_by("time")
    )
    assert res_vds["time"].to_pylist() == [202501, 202502]
    assert res_vds["mean"].to_pylist() == pytest.approx([20.0, 50.0])


def test_read_icechunk_plan_and_validation(tmp_path: Path) -> None:
    ds = nt.read_icechunk(
        "s3://my-private-bucket/repo.icechunk",
        branch="staging",
        group="/weather",
        virtual_chunk_containers={
            "s3://noaa-goes16/": {"name": "goes16", "region": "us-east-1", "anonymous": True},
        },
        storage_options={"region": "us-west-2"},
    )
    doc = nt.plan(ds.group_by("x").agg(s=col("temp").sum()).write_parquet(tmp_path / "out.parquet"))
    node = doc["nodes"][0]["read_icechunk"]
    assert node["path"] == "s3://my-private-bucket/repo.icechunk"
    assert node["group"] == "/weather"
    assert node["branch"] == "staging"
    assert node["virtual_containers"] == [{"url_prefix": "s3://noaa-goes16/", "name": "goes16"}]
    by_bucket = {c["bucket"]: c for c in node["storage"]}
    assert by_bucket == {
        "noaa-goes16": {"bucket": "noaa-goes16", "region": "us-east-1", "anonymous": True},
        "my-private-bucket": {"bucket": "my-private-bucket", "region": "us-west-2"},
    }

    # Mutually exclusive refs must raise ValueError.
    with pytest.raises(ValueError, match="at most one of branch, tag, or snapshot"):
        nt.read_icechunk("s3://bucket/repo", branch="main", tag="v1")

    # Flat storage_options on local path must raise clear ValueError (no silent bucket guessing).
    with pytest.raises(ValueError, match="flat options require an s3:// source path"):
        nt.read_zarr(tmp_path / "local.parquet", storage_options={"anonymous": True})

    # Per-bucket storage_options on local Kerchunk path is accepted.
    doc2 = nt.plan(
        nt.read_zarr(
            tmp_path / "local.parquet",
            storage_options={"s3://noaa-goes16/": {"region": "us-east-1", "anonymous": True}},
        )
        .group_by("x")
        .agg(s=col("temp").sum())
        .write_parquet(tmp_path / "out2.parquet")
    )
    assert doc2["nodes"][0]["read_zarr"]["storage"] == [
        {"bucket": "noaa-goes16", "region": "us-east-1", "anonymous": True}
    ]


def test_virtualizarr_manifest_store_distributed_daemons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import test_cluster_daemon

    archive = tmp_path / "distributed.nc"
    blob = bytearray()
    offsets = []
    lengths = []
    for t in range(6):
        chunk_bytes = gzip.compress(np.full((4,), float(t + 1), dtype="<f4").tobytes())
        offsets.append(len(blob))
        lengths.append(len(chunk_bytes))
        blob.extend(chunk_bytes)
    archive.write_bytes(bytes(blob))

    meta = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [6, 4],
        "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 4]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0.0,
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "gzip", "configuration": {"level": 5}},
        ],
        "dimension_names": ["time", "x"],
        "attributes": {},
    }
    manifest = _FakeChunkManifest(
        paths=np.array([[archive.as_uri()] for _ in range(6)], dtype=object),
        offsets=np.array([[o] for o in offsets], dtype=np.uint64),
        lengths=np.array([[ln] for ln in lengths], dtype=np.uint64),
    )
    time_bytes = np.arange(6, dtype="<i4").tobytes()
    time_file = tmp_path / "dist_time.bin"
    time_file.write_bytes(time_bytes)
    time_meta = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [6],
        "data_type": "int32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [6]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["time"],
        "attributes": {},
    }
    time_manifest = _FakeChunkManifest(
        paths=np.array([time_file.as_uri()], dtype=object),
        offsets=np.array([0], dtype=np.uint64),
        lengths=np.array([len(time_bytes)], dtype=np.uint64),
    )
    mstore = _FakeManifestStore(
        _FakeManifestGroup(
            {
                "temp": _FakeManifestArray(meta, manifest),
                "time": _FakeManifestArray(time_meta, time_manifest),
            }
        )
    )

    for var in test_cluster_daemon.SETTINGS:
        monkeypatch.delenv(var, raising=False)
    with test_cluster_daemon.Daemons(tmp_path / "daemons", count=2) as started:
        distributed = (
            nt.read_zarr(mstore)
            .group_by("time")
            .agg(total=col("temp").sum())
            .collect(daemons=started.roster)
            .sort_by("time")
        )
    assert distributed["time"].to_pylist() == [0, 1, 2, 3, 4, 5]
    assert distributed["total"].to_pylist() == pytest.approx([4.0, 8.0, 12.0, 16.0, 20.0, 24.0])
