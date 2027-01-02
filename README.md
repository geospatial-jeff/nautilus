<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/nautilus-lockup-dark.svg">
    <img src="docs/nautilus-lockup.svg" alt="Nautilus" width="506">
  </picture>
</p>

<p align="center">
  <a href="https://geospatial-jeff.github.io/nautilus/"><strong>Documentation</strong></a>
</p>

Nautilus is a streaming Rust compute engine for chunked data, with a lazy Python API and built-in support for
**Parquet**, **Zarr v3**, and **GeoTIFF**. Pipelines compile to native execution plans with a hard process-wide memory
cap and scale from a single machine to multi-node clusters over S3, HTTP, or local storage.

## Examples

```python
import nautilus as nt
from nautilus import col

# Parquet: filter, aggregate, and write directly on S3
(
    nt.read_parquet("s3://my-bucket/trips/")
    .filter(col("fare_amount") > 0)
    .group_by("pickup_zone")
    .agg(revenue=col("fare_amount").sum(), trips=nt.count())
    .write_parquet("s3://my-bucket/revenue.parquet")
    .run(memory="2GB")
)

# GeoTIFF: compute NDVI from Sentinel-2 bands and write a Cloud-Optimized GeoTIFF
(
    nt.read_geotiff(
        {"red": "s3://sentinel-cogs/.../B04.tif", "nir": "s3://sentinel-cogs/.../B08.tif"},
        missing=0,
        dtype="float32",
    )
    .select(ndvi=(col("nir") - col("red")) / (col("nir") + col("red")))
    .write_geotiff("s3://my-bucket/ndvi.tif")
    .run(memory="2GB")
)

# Zarr v3: reduce a 3-D cube and write sharded Zarr v3
(
    nt.read_zarr("s3://my-bucket/era5.zarr")
    .group_by("latitude", "longitude")
    .agg(max_temp=col("temperature").max(), min_temp=col("temperature").min())
    .write_zarr("s3://my-bucket/extremes.zarr", shard_shape=(256, 256))
    .run(memory="2GB")
)
```

Multiple outputs derived from the same reader execute in a single pass with `nt.run([out1, out2], ...)`. See
[`examples/sentinel2_ndvi.py`](examples/sentinel2_ndvi.py) and
[`docs/formats/geotiff.md`](docs/formats/geotiff.md) for multi-scene stacks, zonal rasters, and custom `ImageSource`
adapters.

## CLI & distributed execution

```bash
# Single machine
nautilus run jobs:totals --threads 4 --memory 2GB --save report.json
nautilus explain jobs:totals

# Multi-node cluster (requires shared NAUTILUS_CLUSTER_SECRET)
nautilus worker --listen 0.0.0.0:9000 --advertise worker-0 --data-port 9001
nautilus run jobs:totals --daemons worker-0:9000,worker-1:9000
```

In Python: `output.run(daemons=["worker-0:9000", "worker-1:9000"])`. For `s3://` Zarr v3 outputs, workers upload
finished chunks directly to S3 in parallel while the coordinator commits metadata last.

Try a local 3-container cluster (2 workers + 1 coordinator) with `docker compose up --build` (report in
`.compose-out/`). See [`docs/deploy/cluster.md`](docs/deploy/cluster.md),
[`docs/deploy/kubernetes.md`](docs/deploy/kubernetes.md), and [`deploy/kubernetes/`](deploy/kubernetes/README.md)
for cluster, Docker, and Kubernetes setup.

## Capabilities

| Area | Supported |
|---|---|
| **Readers** | `read_parquet` (files, directories, Hive partitions, globs, path lists, schema union), `read_zarr` (Zarr v3 full codec chains via `zarrs`, `sharding_indexed`, VirtualiZarr `ManifestStore`, Kerchunk Parquet), `read_icechunk` (Spec V1/V2, native + inline + authorized virtual chunks), `read_geotiff` (optional `window`, non-block-aligned windows) — local, HTTP, `s3://` |
| **Expressions** | `filter`, `select`, `with_columns`, `with_column`, `drop`, `rename` with `+ - * / % **`, `-a`, `abs`, `sqrt`, `log`, comparisons, `between`, `& \| ~`, `is_in`, `is_null`, `is_not_null`, `fill_null`, `when`/`then`/`otherwise`, `lit`, `cast` |
| **Aggregations** | `group_by(*keys, drop_nulls=True).agg(...)` (incl. 0-key global) with `sum`, `count`, `min`, `max`, `mean`, `var`, `std`, `any`, `all`; post-agg `filter` (`HAVING`) and `select` |
| **Key layouts** | Flat array for narrow ints (≤ 65,536 span, sparse wire compaction); flat open-addressed `u64`/`u128`/arena hash tables (with range bit-packing + string interning) for wide ints, strings, dates/timestamps, and composites; per-block owners for 2-D/3-D arrays; `nt.raster` zonal labels |
| **Writers** | `write_parquet`, `write_zarr` (Zarr v3 with coordinates, CRS/transform attrs, consolidated metadata, optional `shard_shape`), `write_geotiff` (COG), `collect` — grouped or ungrouped, local or `s3://` |

Out of scope by design: joins, distributed sorts, and Python UDFs. See [`docs/formats/index.md`](docs/formats/index.md),
[`DESIGN.md`](DESIGN.md), and [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md).

## Benchmarks

Measured on AWS EKS across 1–16 dedicated `c7i-flex.large` nodes (`1 CPU`, `2 GiB`, `1500 MB` engine memory cap)
reading directly from S3 in `us-east-2`, validated with zero diffs against reference outputs:

| Workload | 1 pod: Nautilus vs single-node baseline | 16 pods: Nautilus vs Dask |
|---|---|---|
| `zone-revenue` (239M rows Parquet, 5.8 GB) | **7.97s** vs Polars 9.90s / DuckDB 21.16s | **0.66s** vs 18.13s (**27.7×**) |
| `airport-pickups` (239M rows Parquet, filtered) | **5.32s** vs Polars 5.85s / DuckDB 9.97s | **0.47s** vs 14.87s (**31.9×**) |
| `trips-od-matrix` (239M rows Parquet, 3-key hash) | **18.23s** vs Polars 20.94s / DuckDB 28.20s | **1.61s** vs 185.8s (**115.6×**) |
| `zonal-temperature` (1.5B-value ERA5 Zarr v3) | **16.65s** vs Zarr+NumPy 170.2s (**10.2×**) | **1.51s** vs 10.20s (**6.7×**) |
| `icechunk-roms-s3` (`source.coop` Icechunk V2, 2.12 GB) | **6.36s** vs `icechunk+zarr` 21.24s (**3.3×**) / Dask 151.9s | **3.47s** (2p) vs 64.28s; **8.17s** (16p) vs 10.10s |
| `monthly-means` (1,214 Sentinel-2 GeoTIFFs, 6.4 GB) | **18.04s** vs Rasterio 209.9s (**11.6×**) | **1.52s** vs 8.94s (**5.9×**) |
| `satellite-s3` (1.57B-px GeoTIFFs → S3 Zarr v3) | **38.50s** vs Rasterio 179.3s (**4.7×**) | **3.97s** vs 17.79s (**4.5×**) |

Full 1–16 pod tables and reproducing commands for Nautilus, Dask + Xarray + Rasterio, Polars, DuckDB, Zarr+NumPy, and
Rasterio live in [`docs/benchmarks.md`](docs/benchmarks.md), [`benchmarks/README.md`](benchmarks/README.md), and
[`infra/eks/README.md`](infra/eks/README.md).

## Development

Requires Rust 1.101+, [uv](https://docs.astral.sh/uv/), and macOS or Linux (`x86_64` / `arm64`):

```bash
uv venv --python '>=3.14' && uv sync
export PYO3_PYTHON=$PWD/.venv/bin/python; unset CONDA_PREFIX

uv run maturin develop --release    # build Rust extension into src/nautilus/
uv run pytest -q                    # Python + executable docs tests
cargo test                          # Rust workspace tests
uv run --group docs mkdocs serve    # preview docs at http://127.0.0.1:8000/nautilus/
```
