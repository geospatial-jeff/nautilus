# Benchmarks

Nineteen real-world workloads measuring single-node throughput and distributed scaling across 1 to 16 Kubernetes pods
(1 CPU per pod) reading directly from S3 (plus two live public Source Cooperative Icechunk V2 virtual repositories).
Every run is validated against reference outputs computed independently with PyArrow, NumPy, rasterio, or
`icechunk + zarr + numpy`.

| Test | Description | Input |
|---|---|---|
| `zone-revenue` | Trips and sums of fares, tips, driver pay, and miles per pickup zone | NYC FHVHV 2024: 12 Parquet files, 239M rows (5.8 GB) |
| `trip-minutes` | Trips and sums of miles and fares by trip duration (minutes) | Same |
| `airport-pickups` | Filtered airport pickups: trips and mean fare, miles, and duration per dropoff zone | Same |
| `congestion-surcharge` | Filtered surcharge trips: trips and sums of surcharge and fares per pickup zone | Same |
| `network-traffic` | Views, reloads, and mean screen width per `IPNetworkID` (4.19M span), written to Parquet | ClickBench: 100 Parquet files, 100M rows (14.7 GB) |
| `zonal-temperature` | Hourly mean temperature by latitude | ERA5 Zarr v3: 721 × 1,440 grid, 1.5B values |
| `temperature-extremes` | Per-grid-cell min, max, and mean temperature, written to local Zarr v3 | Same |
| `satellite-images` | Monthly per-pixel max NDVI, written to local Zarr v3 | 13 Sentinel-2 scenes (26 GeoTIFFs, 4.4 GB) |
| `crop-moisture` | Monthly mean moisture index per field polygon (`nt.raster`) | 13 Sentinel-2 scenes (26 infrared GeoTIFFs, 1.3 GB) |
| `monthly-means` | Monthly mean of two bands across three years | 607 Sentinel-2 scenes (1,214 GeoTIFFs, 6.4 GB) |
| `provider-zones` | Q1 `(provider, pickup zone)` composite hash `group_by` with `mean`, `std`, `any`, and `HAVING` | 3 NYC FHVHV Parquet files (~60M rows) |
| `high-fare-trips` | Ungrouped filter/projection (`when`/`sqrt`/`between` + pass-through strings/timestamps) → Parquet | 2 NYC FHVHV Parquet files (~40M rows) |
| `ndvi-cog` | Non-block-aligned Sentinel-2 window written in one scan to both COG (`write_geotiff`) and sharded Zarr v3 | 26 Sentinel-2 GeoTIFFs (4.4 GB) |
| `trips-od-matrix` | Full-year `(provider, pickup, dropoff)` composite hash `group_by` (~73k groups) with Welford `std`, `any`, and `HAVING` | 12 NYC FHVHV Parquet files (239M rows, 5.8 GB) |
| `clickbench-regions` | 100-file `(RegionID, OS, IsMobile)` composite hash `group_by` with `std`, `max`, `any`, and `HAVING` | 100 ClickBench Parquet files (100M rows, 14.7 GB) |
| `temperature-extremes-s3` | ERA5 1.5B-value grid written directly from all workers to `s3://` Zarr v3 | ERA5 Zarr v3 (1.5B values) |
| `satellite-s3` | Full 10,980×10,980 Sentinel-2 tile (`window=None`, 1.57B pixels) monthly max NDVI written directly to `s3://` Zarr v3 | 26 Sentinel-2 GeoTIFFs (4.4 GB) |
| `icechunk-roms-s3` | 4-D PacIOOS ROMS depth profile (`mean_temp`, `mean_salt`, `sqrt(u²+v²)` speed) via `read_icechunk` | `source.coop` Icechunk V2 virtual repo (2.12 GB, 530M cells, 4 vars) |
| `icechunk-noaa-ohc` | North Pacific zonal SST climatology across 241 latitude bands via `read_icechunk` | `source.coop` Icechunk V2 virtual repo (943 MB, 1,356 compressed NetCDF4 chunks) |

## Running the suite

On AWS, [`infra/eks/`](../infra/eks/README.md) provisions the cluster, S3 bucket, and ECR repository:

```bash
make -C infra/eks up        # provision cluster, nodes, bucket, and ECR (once)
make -C infra/eks expected  # compute GeoTIFF reference outputs locally via rasterio (once)
make -C infra/eks           # build, push, and run
```

On any other Kubernetes cluster, build `benchmarks/Dockerfile` on top of the root `nautilus` image, push it to your
registry, and ensure pods in namespace `nautilus-tests` have S3 read/write access to the benchmark bucket:

```bash
TESTS_STORE=s3://BUCKET PYTHONPATH=benchmarks python -m jobs expected satellite-images crop-moisture monthly-means
python benchmarks/run.py --image IMAGE --store s3://BUCKET > results.jsonl
```

Inputs are staged into the bucket automatically on first run. Pass `--tests`, `--pods`, and `--runs` to select a
subset. Always tag rebuilt images by digest (as `make ship` does) so Kubernetes pulls the new image.

Expected outputs are cached in the bucket; recompute one after modifying a job with `python -m jobs expected <TEST>`.

## Reading and comparing results

`benchmarks/run.py` logs median times to `stderr` and writes one JSON record per `(test, pods)` to `stdout` containing
`seconds`, `seconds_range`, `difference` (`null` on exact match), and full per-run `report` / `telemetry` payloads.
Any diff or failure exits with status `1`.

Compare two result files with:

```bash
python benchmarks/compare.py results/before.jsonl results/after.jsonl
```

## AWS EKS results (1–16 pods)

Median of 3 runs in seconds, with speedup over 1 pod (`T₁ / Tₙ`) in parentheses. Measured on 16 dedicated
`c7i-flex.large` nodes (`us-east-2`), one pod per node (`1 CPU`, `2 GiB`, `--memory 1500MB`, `--data-port 9001`),
reading from S3 in the same region. Zero correctness diffs and zero S3 retries across all runs.

| Test | 1 pod | 4 pods | 8 pods | 16 pods | 16p eff. |
|---|---:|---:|---:|---:|---:|
| `zone-revenue` | 7.97 | 2.15 (3.7×) | 1.17 (6.8×) | 0.66 (12.1×) | 75.5% |
| `monthly-means` | 18.04 | 4.64 (3.9×) | 2.61 (6.9×) | 1.52 (11.9×) | 74.2% |
| `airport-pickups` | 5.32 | 1.66 (3.2×) | 0.82 (6.5×) | 0.47 (11.4×) | 71.3% |
| `trips-od-matrix` | 18.23 | 5.19 (3.5×) | 2.66 (6.9×) | 1.61 (11.3×) | 70.8% |
| `zonal-temperature` | 16.65 | 4.51 (3.7×) | 2.51 (6.6×) | 1.51 (11.0×) | 68.8% |
| `satellite-s3` | 38.50 | 10.04 (3.8×) | 5.63 (6.8×) | 3.97 (9.7×) | 60.7% |
| `temperature-extremes` | 21.64 | 5.85 (3.7×) | 3.42 (6.3×) | 2.25 (9.6×) | 60.1% |
| `temperature-extremes-s3` | 22.02 | 6.19 (3.6×) | 3.71 (5.9×) | 2.58 (8.5×) | 53.4% |
| `clickbench-regions` | 4.59 | 1.43 (3.2×) | 0.84 (5.5×) | 0.60 (7.6×) | 47.6% |
| `satellite-images` | 8.82 | 2.78 (3.2×) | 1.81 (4.9×) | 1.31 (6.7×) | 42.1% |
| `network-traffic` | 2.04 | 0.71 (2.9×) | 0.50 (4.1×) | 0.42 (4.8×) | 30.1% |
| `high-fare-trips` | 1.25 | 0.51 (2.5×) | 0.35 (3.6×) | 0.28 (4.4×) | 27.7% |
| `ndvi-cog` | 3.00 | 1.36 (2.2×) | 1.12 (2.7×) | 1.03 (2.9×) | 18.2% |

Optimization notes:
- Typed open-addressed `HashFold` (`u64`/`u128`/arena with per-column `StringDict`) and routing integer spans wider than
  65,536 to `HashFold` cut `trips-od-matrix` 3.1× on 1 pod (`57.19s → 18.23s`), cut `clickbench-regions` ~2×
  (`9.09s → 4.59s`), and reduced 16-pod `network-traffic` from `4.31s` (2.08 GB dense wire transfer) to `0.42s` (19.8 MB).
- Parquet filter pushdown (row-group statistics pruning, dictionary-pushed predicate evaluation, conjunctive stage
  splitting, and direct RLE-skip payload gathering) cut `airport-pickups` 1.56× (`8.31s → 5.32s` at 1p, `0.72s → 0.47s`
  at 16p) and `high-fare-trips` 1.65× (`2.08s → 1.25s` at 1p, `0.37s → 0.28s` at 16p).

## Open-source baseline comparisons (`benchmarks/baselines/`)

Apples-to-apples comparisons run on the same EKS cluster, node type (`c7i-flex.large`), pod limits (`1 CPU`, `2 GiB`
RAM, `1500 MB` engine cap), and S3 bucket (`infra/eks/results/dask-16pod-sweep.jsonl` and
`infra/eks/results/single-node-1p.jsonl`):

```bash
make -C infra/eks up NODES=16
make -C infra/eks ship-baselines
make -C infra/eks test-single RESULTS=results/single-node-1p.jsonl
make -C infra/eks test-dask   RESULTS=results/dask-16pod-sweep.jsonl
make -C infra/eks down
```

- **Distributed (16 pods, Nautilus vs Dask + Xarray + Rasterio):** Nautilus is **4.5×–6.7× faster** on Zarr v3 and
  GeoTIFFs (`satellite-s3` 3.97s vs 17.79s, `monthly-means` 1.52s vs 8.94s, `temperature-extremes-s3` 2.58s vs 15.22s,
  `zonal-temperature` 1.51s vs 10.20s) and **21×–116× faster** on Parquet (`zone-revenue` 0.66s vs 18.13s,
  `airport-pickups` 0.47s vs 14.87s, `high-fare-trips` 0.28s vs 8.40s, `clickbench-regions` 0.60s vs 34.82s,
  `trips-od-matrix` 1.61s vs 185.81s).
- **Single-node (1 CPU / 2 GiB pod):** Nautilus outperforms DuckDB on all 6 Parquet jobs (**1.5×–7.8× faster**),
  outperforms Polars streaming on 5 of 6 Parquet jobs (**1.1×–4.2× faster**, including `airport-pickups` 5.32s vs 5.85s,
  and ties `high-fare-trips` 1.25s vs 1.23s), outperforms Zarr v3 + NumPy **8.0×–10.2×** on ERA5, outperforms
  Rasterio + NumPy **3.2×–11.6×** on Sentinel-2 GeoTIFFs, and on live `source.coop` virtual Icechunk repos (`icechunk-roms-s3`
  2.12 GB / 530M cells) runs **3.3× faster** than batched `icechunk + zarr + numpy` (6.36s vs 21.24s) and **23.9× faster**
  than `icechunk + xarray + dask` on 1 pod (6.36s vs 151.87s; 3.47s vs 64.28s at 2 pods). See `docs/benchmarks.md` for full tables.
