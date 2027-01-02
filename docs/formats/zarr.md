# Zarr v3

Nautilus supports **Zarr v3** groups natively for both reading and writing over local disk, HTTP(S) (read-only), and
Amazon S3 (`s3://`). Zarr v2 is not supported.

## Reading Zarr v3 (`read_zarr`)

`nt.read_zarr(path, *, missing=None)` opens a Zarr v3 group and exposes its data arrays, dimensions, and 1-D coordinate
arrays as dataset columns.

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

- **Codecs:** Uncompressed, Zstd, and `sharding_indexed` (Zarr v3 sharded stores with binary chunk indices).
- **Coordinates & dimensions:** 1-D coordinate arrays sharing a dimension name act as regular columns for filtering and
  `group_by`. Outer coordinates are constant per chunk split, allowing groups to close and free memory early.
- **Missing values:** Cells matching the array's `_FillValue` or `missing_value` attribute — or an explicit
  `missing=...` argument to `read_zarr` — are treated as null. Zarr's structural `fill_value` is treated as an ordinary
  value unless it matches one of those attributes.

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
