"""VirtualiZarr ManifestStore extraction and explicit S3 bucket storage config normalization.

This module has no hard runtime dependencies on ``virtualizarr``, ``xarray``, ``icechunk``, or ``obstore``:
it duck-types ``ManifestStore``, ``ManifestArray``, ``ChunkManifest``, and ``ObjectStoreRegistry`` so Nautilus
can read virtual datasets directly without requiring extra packages at import time.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pyarrow as pa

_FLAT_STORAGE_KEYS = frozenset(
    {"region", "anonymous", "anon", "skip_signature", "endpoint", "endpoint_url"}
)
_CONTAINER_KEYS = _FLAT_STORAGE_KEYS | {"name"}


def s3_bucket_of(uri: str) -> str | None:
    """Return the S3 bucket name for an ``s3://bucket/...`` URI, or ``None``."""
    if not uri.startswith("s3://"):
        return None
    rest = uri.removeprefix("s3://")
    bucket = rest.split("/", 1)[0]
    return bucket or None


def _normalize_bucket_key(raw: str) -> str:
    if raw.startswith("s3://"):
        bucket = s3_bucket_of(raw)
        if not bucket:
            raise ValueError(f"storage_options: invalid S3 bucket URI {raw!r}")
        return bucket
    bucket = raw.strip("/")
    if not bucket or "/" in bucket:
        raise ValueError(f"storage_options: expected a bucket name or s3:// URI, not {raw!r}")
    return bucket


def _normalize_bucket_entry(
    bucket: str,
    options: Mapping[str, Any],
    *,
    allowed_keys: frozenset[str] = _FLAT_STORAGE_KEYS,
    context: str = "storage_options",
) -> dict[str, Any]:
    unknown = set(options) - allowed_keys
    if unknown:
        bad = ", ".join(sorted(unknown))
        raise ValueError(f"{context}: unsupported option(s) {bad} for bucket {bucket!r}")

    region = options.get("region")
    if region is not None and (not isinstance(region, str) or not region):
        raise ValueError(f"{context}: region for bucket {bucket!r} must be a non-empty string")

    anon_values = [
        options[k]
        for k in ("anonymous", "anon", "skip_signature")
        if k in options and options[k] is not None
    ]
    anonymous = False
    for val in anon_values:
        if not isinstance(val, bool):
            raise TypeError(
                f"{context}: anonymous/anon/skip_signature for bucket {bucket!r} must be a bool"
            )
        anonymous = anonymous or val

    endpoint = options.get("endpoint")
    endpoint_url = options.get("endpoint_url")
    if endpoint is not None and endpoint_url is not None and endpoint != endpoint_url:
        raise ValueError(f"{context}: conflicting endpoint and endpoint_url for bucket {bucket!r}")
    resolved_endpoint = endpoint if endpoint is not None else endpoint_url
    if resolved_endpoint is not None and (
        not isinstance(resolved_endpoint, str) or not resolved_endpoint
    ):
        raise ValueError(f"{context}: endpoint for bucket {bucket!r} must be a non-empty string")

    entry: dict[str, Any] = {"bucket": bucket}
    if region is not None:
        entry["region"] = region
    if anonymous:
        entry["anonymous"] = True
    if resolved_endpoint is not None:
        entry["endpoint"] = resolved_endpoint
    return entry


def normalize_storage_options(
    storage_options: Mapping[str, Any] | None,
    *,
    default_uri: str | None = None,
) -> list[dict[str, Any]]:
    """Normalize flat or per-bucket ``storage_options`` into a list of plan ``StorageBucketConfig`` dicts."""
    if storage_options is None:
        return []
    if not isinstance(storage_options, Mapping):
        raise TypeError(f"storage_options: expected a mapping, not {storage_options!r}")
    if not storage_options:
        return []

    is_flat = any(
        key in _FLAT_STORAGE_KEYS and not isinstance(value, Mapping)
        for key, value in storage_options.items()
    )
    if is_flat:
        bucket = s3_bucket_of(default_uri) if default_uri else None
        if bucket is None:
            raise ValueError(
                "storage_options: flat options require an s3:// source path; pass per-bucket "
                "settings as {'<bucket>': {'region': ..., 'anonymous': True}}"
            )
        return [_normalize_bucket_entry(bucket, storage_options)]

    out: list[dict[str, Any]] = []
    for raw_bucket, opts in storage_options.items():
        if not isinstance(raw_bucket, str):
            raise TypeError(f"storage_options: bucket key must be a string, not {raw_bucket!r}")
        if not isinstance(opts, Mapping):
            raise TypeError(
                f"storage_options: expected a mapping of options for bucket {raw_bucket!r}, not {opts!r}"
            )
        bucket = _normalize_bucket_key(raw_bucket)
        out.append(_normalize_bucket_entry(bucket, opts))
    return out


def merge_storage_configs(*groups: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge multiple lists of ``StorageBucketConfig`` dicts by bucket name (later entries override)."""
    merged: dict[str, dict[str, Any]] = {}
    for group in groups:
        for cfg in group:
            bucket = cfg["bucket"]
            base = dict(merged.get(bucket, {"bucket": bucket}))
            if "region" in cfg:
                base["region"] = cfg["region"]
            if cfg.get("anonymous"):
                base["anonymous"] = True
            if "endpoint" in cfg:
                base["endpoint"] = cfg["endpoint"]
            merged[bucket] = base
    return list(merged.values())


def normalize_virtual_containers(
    containers: Sequence[str] | Mapping[str, Mapping[str, Any] | None] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize ``virtual_chunk_containers`` into ``(container_specs, extracted_storage_configs)``."""
    if containers is None:
        return [], []
    if isinstance(containers, str | bytes):
        raise TypeError(
            "virtual_chunk_containers: expected a sequence of URL prefixes or mapping of "
            f"prefix -> options, not {containers!r}"
        )

    specs: list[dict[str, Any]] = []
    storage: list[dict[str, Any]] = []

    if isinstance(containers, Mapping):
        for prefix, raw_opts in containers.items():
            if not isinstance(prefix, str) or not prefix:
                raise ValueError(
                    f"virtual_chunk_containers: URL prefix must be a non-empty string, not {prefix!r}"
                )
            spec: dict[str, Any] = {"url_prefix": prefix}
            if raw_opts is not None:
                if not isinstance(raw_opts, Mapping):
                    raise TypeError(
                        f"virtual_chunk_containers: options for {prefix!r} must be a mapping or None, "
                        f"not {raw_opts!r}"
                    )
                unknown = set(raw_opts) - _CONTAINER_KEYS
                if unknown:
                    bad = ", ".join(sorted(unknown))
                    raise ValueError(
                        f"virtual_chunk_containers: unsupported option(s) {bad} for {prefix!r}"
                    )
                name = raw_opts.get("name")
                if name is not None:
                    if not isinstance(name, str) or not name:
                        raise ValueError(
                            f"virtual_chunk_containers: name for {prefix!r} must be a non-empty string"
                        )
                    spec["name"] = name
                bucket_opts = {k: v for k, v in raw_opts.items() if k != "name" and v is not None}
                if bucket_opts:
                    bucket = s3_bucket_of(prefix)
                    if bucket is None:
                        raise ValueError(
                            f"virtual_chunk_containers: S3 storage options for {prefix!r} require an s3:// prefix"
                        )
                    storage.append(
                        _normalize_bucket_entry(
                            bucket, bucket_opts, context="virtual_chunk_containers"
                        )
                    )
            specs.append(spec)
        return specs, storage

    if isinstance(containers, Sequence):
        for prefix in containers:
            if not isinstance(prefix, str) or not prefix:
                raise ValueError(
                    f"virtual_chunk_containers: URL prefix must be a non-empty string, not {prefix!r}"
                )
            specs.append({"url_prefix": prefix})
        return specs, storage

    raise TypeError(
        "virtual_chunk_containers: expected a sequence of URL prefixes or mapping of "
        f"prefix -> options, not {containers!r}"
    )


def is_virtual_zarr_source(source: Any) -> bool:
    """Return True if ``source`` looks like a VirtualiZarr ``ManifestStore`` or virtual ``xarray.Dataset``."""
    if hasattr(source, "_group") and (
        hasattr(source._group, "arrays") or hasattr(source._group, "members")
    ):
        return True
    if hasattr(source, "variables") and isinstance(getattr(source, "variables", None), Mapping):
        for var in source.variables.values():
            data = getattr(var, "data", None)
            if _is_manifest_array(data):
                return True
    return False


def _is_manifest_array(obj: Any) -> bool:
    return obj is not None and hasattr(obj, "manifest") and hasattr(obj, "metadata")


def extract_virtual_manifest(
    source: Any,
) -> tuple[str, str, pa.Table, list[dict[str, Any]]]:
    """Convert a VirtualiZarr ``ManifestStore`` or virtual ``xarray.Dataset`` into plan inputs.

    Returns ``(label, metadata_json, manifest_table, registry_storage_configs)``.
    """
    arrays_meta: dict[str, dict[str, Any]] = {}
    group_attrs: dict[str, Any] = {}
    registry_storage: list[dict[str, Any]] = []

    arr_col: list[str] = []
    idx_col: list[int] = []
    path_col: list[str | None] = []
    off_col: list[int] = []
    len_col: list[int] = []
    inline_col: list[bytes | None] = []

    if hasattr(source, "_group"):
        label = "virtualizarr"
        group = source._group
        raw_attrs = getattr(group, "attributes", None)
        if isinstance(raw_attrs, Mapping):
            group_attrs = _json_safe(dict(raw_attrs))
        registry = getattr(source, "registry", None)
        if registry is not None:
            registry_storage = _extract_registry_storage(registry)
        members = _group_arrays(group)
        if not members:
            raise ValueError("read_zarr: VirtualiZarr ManifestStore contains no arrays")
        for name, marr in members.items():
            meta_doc, chunk_grid_shape = _manifest_array_metadata(name, marr, dims=None)
            arrays_meta[name] = meta_doc
            _append_manifest_entries(
                name,
                marr.manifest,
                chunk_grid_shape,
                arr_col,
                idx_col,
                path_col,
                off_col,
                len_col,
                inline_col,
            )
    elif hasattr(source, "variables"):
        label = "virtualizarr_dataset"
        raw_attrs = getattr(source, "attrs", None)
        if isinstance(raw_attrs, Mapping):
            group_attrs = _json_safe(dict(raw_attrs))
        for name, var in source.variables.items():
            data = getattr(var, "data", None)
            dims = tuple(getattr(var, "dims", ()))
            var_attrs = dict(getattr(var, "attrs", {}) or {})
            if _is_manifest_array(data):
                assert data is not None
                meta_doc, chunk_grid_shape = _manifest_array_metadata(
                    str(name), data, dims=dims, extra_attrs=var_attrs
                )
                arrays_meta[str(name)] = meta_doc
                _append_manifest_entries(
                    str(name),
                    data.manifest,
                    chunk_grid_shape,
                    arr_col,
                    idx_col,
                    path_col,
                    off_col,
                    len_col,
                    inline_col,
                )
            else:
                # Inline numpy/loadable variable (commonly 1-D coordinate arrays in virtual datasets).
                arr = np.asarray(data)
                meta_doc, raw_bytes = _inline_array_metadata(
                    str(name), arr, dims=dims, attrs=var_attrs
                )
                arrays_meta[str(name)] = meta_doc
                arr_col.append(str(name))
                idx_col.append(0)
                path_col.append(None)
                off_col.append(0)
                len_col.append(len(raw_bytes))
                inline_col.append(raw_bytes)
    else:
        raise TypeError(f"read_zarr: unsupported virtual source {source!r}")

    manifest_table = pa.table(
        {
            "array": pa.array(arr_col, type=pa.string()),
            "chunk_index": pa.array(idx_col, type=pa.uint64()),
            "path": pa.array(path_col, type=pa.string()),
            "offset": pa.array(off_col, type=pa.uint64()),
            "length": pa.array(len_col, type=pa.uint64()),
            "inline": pa.array(inline_col, type=pa.binary()),
        }
    )
    metadata_json = json.dumps({"arrays": arrays_meta, "attributes": group_attrs})
    return label, metadata_json, manifest_table, registry_storage


def _group_arrays(group: Any) -> dict[str, Any]:
    arrays = getattr(group, "arrays", None)
    if isinstance(arrays, Mapping):
        return {str(k): v for k, v in arrays.items() if _is_manifest_array(v)}
    members_fn = getattr(group, "members", None)
    if callable(members_fn):
        found: dict[str, Any] = {}
        for name, member in members_fn():
            if _is_manifest_array(member):
                found[str(name)] = member
        return found
    return {}


def _manifest_array_metadata(
    name: str,
    marr: Any,
    *,
    dims: tuple[str, ...] | None,
    extra_attrs: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], tuple[int, ...]]:
    raw_meta = marr.metadata
    if isinstance(raw_meta, Mapping):
        doc = _json_safe(dict(raw_meta))
    elif hasattr(raw_meta, "to_dict") and callable(raw_meta.to_dict):
        doc = _json_safe(raw_meta.to_dict())
    else:
        raise TypeError(
            f"read_zarr: ManifestArray {name!r} metadata must be a mapping or implement to_dict()"
        )

    doc.setdefault("zarr_format", 3)
    doc.setdefault("node_type", "array")
    if dims and not doc.get("dimension_names"):
        doc["dimension_names"] = list(dims)
    if extra_attrs:
        merged_attrs = dict(doc.get("attributes") or {})
        merged_attrs.update(_json_safe(dict(extra_attrs)))
        doc["attributes"] = merged_attrs
    doc.setdefault("attributes", {})
    doc.setdefault("chunk_key_encoding", {"name": "default", "configuration": {"separator": "/"}})

    # Normalize data_type if a Zarr v3 metadata object returned {"name": "float32", ...}.
    dt = doc.get("data_type")
    if isinstance(dt, Mapping) and "name" in dt:
        doc["data_type"] = dt["name"]

    shape = [int(s) for s in doc["shape"]]
    chunk_shape = [int(c) for c in doc["chunk_grid"]["configuration"]["chunk_shape"]]
    grid_shape = tuple(
        (s + c - 1) // c if c > 0 else 0 for s, c in zip(shape, chunk_shape, strict=True)
    )
    return doc, grid_shape


def _inline_array_metadata(
    name: str,
    arr: np.ndarray[Any, Any],
    *,
    dims: tuple[str, ...],
    attrs: Mapping[str, Any],
) -> tuple[dict[str, Any], bytes]:
    dtype_map = {
        np.dtype("bool"): ("bool", "<b1", False),
        np.dtype("int8"): ("int8", "<i1", 0),
        np.dtype("int16"): ("int16", "<i2", 0),
        np.dtype("int32"): ("int32", "<i4", 0),
        np.dtype("int64"): ("int64", "<i8", 0),
        np.dtype("uint8"): ("uint8", "<u1", 0),
        np.dtype("uint16"): ("uint16", "<u2", 0),
        np.dtype("uint32"): ("uint32", "<u4", 0),
        np.dtype("uint64"): ("uint64", "<u8", 0),
        np.dtype("float32"): ("float32", "<f4", 0.0),
        np.dtype("float64"): ("float64", "<f8", 0.0),
    }
    base_dtype = arr.dtype.newbyteorder("=")
    if base_dtype not in dtype_map:
        raise ValueError(f"read_zarr: inline array {name!r} has unsupported dtype {arr.dtype}")
    zarr_dt, le_fmt, fill_value = dtype_map[base_dtype]
    le_arr = np.ascontiguousarray(arr.astype(le_fmt, copy=False))
    shape = [int(s) for s in le_arr.shape]
    doc: dict[str, Any] = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": shape,
        "data_type": zarr_dt,
        "chunk_grid": {
            "name": "regular",
            "configuration": {"chunk_shape": [max(1, s) for s in shape]},
        },
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": fill_value,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": list(dims) if dims else [name],
        "attributes": _json_safe(dict(attrs)),
    }
    return doc, le_arr.tobytes()


def _append_manifest_entries(
    name: str,
    manifest: Any,
    grid_shape: tuple[int, ...],
    arr_col: list[str],
    idx_col: list[int],
    path_col: list[str | None],
    off_col: list[int],
    len_col: list[int],
    inline_col: list[bytes | None],
) -> None:
    if (
        hasattr(manifest, "_paths")
        and hasattr(manifest, "_offsets")
        and hasattr(manifest, "_lengths")
    ):
        paths = np.asarray(manifest._paths).ravel(order="C")
        offsets = np.asarray(manifest._offsets).ravel(order="C")
        lengths = np.asarray(manifest._lengths).ravel(order="C")
        for flat_idx in range(len(paths)):
            p = paths[flat_idx]
            if p is None:
                continue
            p_str = str(p)
            if not p_str:
                continue
            arr_col.append(name)
            idx_col.append(flat_idx)
            path_col.append(p_str)
            off_col.append(int(offsets[flat_idx]))
            len_col.append(int(lengths[flat_idx]))
            inline_col.append(None)
        return

    dict_fn = getattr(manifest, "dict", None)
    if callable(dict_fn):
        entries = dict_fn()
        for key, entry in entries.items():
            if not isinstance(entry, Mapping):
                continue
            p = entry.get("path")
            if not p:
                continue
            coords = tuple(
                int(part) for part in str(key).replace("/", ".").split(".") if part != ""
            )
            flat_idx = _flatten_coords(coords, grid_shape)
            arr_col.append(name)
            idx_col.append(flat_idx)
            path_col.append(str(p))
            off_col.append(int(entry.get("offset", 0)))
            len_col.append(int(entry.get("length", 0)))
            inline_col.append(None)
        return

    raise TypeError(f"read_zarr: unsupported ChunkManifest on array {name!r}: {manifest!r}")


def _flatten_coords(coords: tuple[int, ...], shape: tuple[int, ...]) -> int:
    if len(coords) != len(shape):
        raise ValueError(f"chunk key {coords} does not match grid rank {len(shape)}")
    flat = 0
    for c, dim in zip(coords, shape, strict=True):
        flat = flat * dim + c
    return flat


def _extract_registry_storage(registry: Any) -> list[dict[str, Any]]:
    """Best-effort extraction of explicit S3 bucket settings from an ``ObjectStoreRegistry``."""
    entries: list[tuple[str, Any]] = []
    if isinstance(registry, Mapping):
        entries = [(str(k), v) for k, v in registry.items()]
    else:
        for attr in ("map", "_map", "_stores", "stores"):
            candidate = getattr(registry, attr, None)
            if isinstance(candidate, Mapping):
                entries = [(str(k), v) for k, v in candidate.items()]
                break

    out: list[dict[str, Any]] = []
    for prefix, store_obj in entries:
        bucket = s3_bucket_of(prefix)
        if bucket is None:
            continue
        cfg = _extract_store_config(bucket, store_obj)
        if cfg is not None:
            out.append(cfg)
    return out


def _extract_store_config(bucket: str, store_obj: Any) -> dict[str, Any] | None:
    raw: dict[str, Any] = {}
    if isinstance(store_obj, Mapping):
        raw = dict(store_obj)
    else:
        config_attr = getattr(store_obj, "config", None)
        if isinstance(config_attr, Mapping):
            raw = dict(config_attr)
        for key in (
            "region",
            "aws_region",
            "skip_signature",
            "aws_skip_signature",
            "anonymous",
            "anon",
            "endpoint",
            "aws_endpoint",
            "endpoint_url",
        ):
            val = getattr(store_obj, key, None)
            if val is not None and key not in raw:
                raw[key] = val

    entry: dict[str, Any] = {"bucket": bucket}
    region = raw.get("region") or raw.get("aws_region")
    if isinstance(region, str) and region:
        entry["region"] = region

    skip = (
        raw.get("skip_signature")
        or raw.get("aws_skip_signature")
        or raw.get("anonymous")
        or raw.get("anon")
    )
    if isinstance(skip, bool):
        if skip:
            entry["anonymous"] = True
    elif isinstance(skip, str) and skip.lower() in ("true", "1", "yes"):
        entry["anonymous"] = True

    endpoint = raw.get("endpoint") or raw.get("aws_endpoint") or raw.get("endpoint_url")
    if isinstance(endpoint, str) and endpoint:
        entry["endpoint"] = endpoint

    return entry if len(entry) > 1 else None


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _json_safe(value.to_dict())
    return str(value)
