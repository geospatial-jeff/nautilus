# Zarr v3, VirtualiZarr & Icechunk

Nautilus reads and writes **Zarr v3** natively over local disk, HTTP(S) (read-only), and Amazon S3 (`s3://`). It also
reads **VirtualiZarr `ManifestStore`** objects, **Kerchunk Parquet** reference stores, and **Icechunk** repositories
(Spec V1 and V2) directly through the same streaming Rust I/O engine — with no HDF5, NetCDF, or GRIB C libraries.

## Reading Zarr v3 (`read_zarr`)

`nt.read_zarr(source, *, missing=None, storage_options=None)` opens a Zarr v3 group (or a Kerchunk Parquet store, or an
in-memory VirtualiZarr `ManifestStore` / virtual `xarray.Dataset`) and exposes its data arrays, dimensions, and 1-D
coordinate arrays as dataset columns.

```python
import numpy as np
import zarr
import nautilus as nt
from nautilus import col

group = zarr.open_group("temperature.zarr", mode="w")
group.create_array("latitude", data=np.array([50.0, 40.0]), dimension_names=("latitude",))
group.create_array(
    "temperature",
    data=np.array([[[1, 3], [5, 7]], [[3, 5], [7, 9]]], dtype="float32"),
    chunks=(1, 2, 2),
    dimension_names=("time", "latitude", "longitude"),
)

nt.read_zarr("temperature.zarr").group_by("latitude").agg(
    mean=col("temperature").mean()
).collect().sort_by("latitude")
# [{'latitude': 40.0, 'mean': 7.0}, {'latitude': 50.0, 'mean': 3.0}]
```

### Reader details

- **Codecs:** Full Zarr v3 codec chains via `zarrs`: uncompressed, `zstd`, `gzip`, `blosc`, `sharding_indexed`,
  `transpose`, `crc32c`, `numcodecs.zlib`, `numcodecs.shuffle`, `numcodecs.fletcher32`, `numcodecs.bitround`, and
  little- or big-endian `bytes`.
- **Coordinates & dimensions:** 1-D coordinate arrays sharing a dimension name act as regular columns for filtering and
  `group_by`. Outer coordinates are constant per chunk split, allowing groups to close and free memory early.
- **Missing values:** Cells matching the array's `_FillValue` or `missing_value` attribute — or an explicit
  `missing=...` argument to `read_zarr` — are treated as null. Zarr's structural `fill_value` is treated as an ordinary
  value unless it matches one of those attributes.

## VirtualiZarr & Kerchunk Parquet

Virtual datasets index compressed byte ranges inside archival NetCDF4/HDF5, GRIB, or GeoTIFF files so Nautilus can
fetch and decode chunks directly via S3/HTTP range reads without installing legacy C libraries.

- **In-memory `ManifestStore` or virtual `xarray.Dataset`:** Pass the object directly to `nt.read_zarr(manifest_store)`.
  Nautilus serializes the chunk manifest table into the plan so both single-machine runs and distributed worker daemons
  read the referenced byte ranges in parallel. If the `ManifestStore` carries an `ObjectStoreRegistry` with S3 bucket
  settings (region, anonymous/unsigned access, custom endpoint), Nautilus extracts them automatically.
- **Kerchunk Parquet (`vds.vz.to_kerchunk(path, format="parquet")`):** Pass the reference directory path or `s3://` URI
  to `nt.read_zarr(path)`. Nautilus auto-detects `.zmetadata` + `refs.*.parq` partitions (converting Zarr v2 metadata
  to v3 codec chains internally) and reads both external byte ranges and inline `raw` chunks.

```python
# Kerchunk Parquet reference directory on S3 referencing public virtual chunks
# (pass a VirtualiZarr ManifestStore or virtual xarray.Dataset to read_zarr the same way)
ds = nt.read_zarr(
    "s3://my-bucket/goes16_refs.parquet",
    storage_options={
        "my-bucket": {"region": "us-west-2"},
        "noaa-goes16": {"region": "us-east-1", "anonymous": True},
    },
)
```

## Icechunk (`read_icechunk`)

`nt.read_icechunk(path, *, branch=None, tag=None, snapshot=None, group="/", virtual_chunk_containers=None, missing=None, storage_options=None)`
reads Icechunk repositories (Spec V1 and V2) natively in Rust, supporting native chunks, inline chunks, and authorized
virtual chunks.

- **Version pinning:** Pass at most one of `branch` (default `"main"`), `tag`, or `snapshot`.
- **Safe-by-default virtual chunks:** Virtual chunk references are refused unless their URL prefix is explicitly
  authorized in `virtual_chunk_containers`. Pass either a sequence of prefixes (`["s3://noaa-goes16/"]`) or a mapping
  carrying per-container S3 settings (and optional V2 container `"name"` for `vcc://<name>/...` refs).
- **Explicit per-bucket S3 auth:** Nautilus never silently falls back from `403` to unsigned requests; declare public
  buckets explicitly with `anonymous=True` (cross-region S3 redirects are handled automatically).

```python
monthly = (
    nt.read_icechunk(
        "s3://my-team-bucket/weather.icechunk",
        branch="main",
        virtual_chunk_containers={
            "s3://noaa-goes16/": {"region": "us-east-1", "anonymous": True},
        },
        storage_options={"region": "us-west-2"},
    )
    .group_by("latitude", "longitude")
    .agg(max_temp=col("temperature").max())
)
```

## Writing Zarr v3 (`write_zarr`)

Call `.write_zarr(path, *, shard_shape=None).run(...)` on an array-shaped dataset (e.g. a Zarr-to-Zarr transform, a Zarr
reduction retaining array dimensions, or a per-pixel GeoTIFF stack grouped by `("month", "y", "x")`).

```python
by_cell = (
    nt.read_zarr("weather.zarr")
    .group_by("latitude", "longitude")
    .agg(max_temp=col("temperature").max(), min_temp=col("temperature").min())
)
by_cell.write_zarr("weather_extremes.zarr").run()

out = zarr.open_group("weather_extremes.zarr")
print("arrays:", sorted(out.array_keys()))
print("max_temp shape:", out["max_temp"].shape)
```

```text
arrays: ['latitude', 'longitude', 'max_temp', 'min_temp']
max_temp shape: (8, 12)
```

### Sharded output (`shard_shape`)

Pass `shard_shape` (a sequence of positive integers, each a multiple of the corresponding chunk size) to pack multiple
inner chunks into Zarr v3 `sharding_indexed` shard objects with CRC32C indices — reducing S3 object count on large
outputs:

```python
by_cell.write_zarr("weather_sharded.zarr", shard_shape=(8, 12)).run()
print("sharded shape:", zarr.open_group("weather_sharded.zarr")["max_temp"].shape)
```

```text
sharded shape: (8, 12)
```

### Metadata, CRS, and direct S3 uploads

- **Metadata preservation:** `write_zarr` automatically writes 1-D coordinate arrays, `dimension_names`, CF / GeoZarr
  CRS and affine transform attributes (`proj:code`, `geo:transform`, `spatial_ref`), and inline consolidated metadata in
  root `zarr.json`.
- **Direct parallel worker-to-S3 writes:** In distributed runs writing unsharded, block-aligned `s3://` Zarr v3 stores,
  every worker uploads its finished chunks directly to S3 in parallel instead of funneling bytes through the
  coordinator. Once all workers finish, the coordinator commits the root and array `zarr.json` metadata last.
- **No overwrites:** Fails before scanning if the destination directory or S3 prefix already exists.
- **Tabular reductions:** If your `group_by` drops spatial dimensions (producing a 1-D summary table instead of a grid),
  use [`write_parquet`](parquet.md#writing-parquet-write_parquet) or `.collect()`.
