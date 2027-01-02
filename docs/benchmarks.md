# Benchmarks

All data-path decoding, expression evaluation, aggregation, compression, and object-store I/O run in compiled Rust with
zero Python per row or per batch, under a strict process memory cap.

## Testbed & methodology

Measured on AWS EKS (`infra/eks/`) across 1 to 16 dedicated `c7i-flex.large` nodes (`us-east-2`), one compute pod per
node (`1 CPU`, `2 GiB` container limit, `1500 MB` engine memory cap), reading directly from S3 in the same region.

Every engine is validated against the same reference outputs (`PyArrow`, `NumPy`, or `rasterio`) with zero diffs. Timing
covers only engine execution (opening input, planning, computing, and committing output) — never reference downloads or
cleanup.

## Nautilus vs Dask + Xarray + Rasterio (1–16 pods)

Apples-to-apples distributed sweep comparing Nautilus against **Dask** (`dask.dataframe` with PyArrow +
`split_row_groups=True` and explicit column/predicate pushdown, `xarray` + `dask.array` for Zarr v3, and chunked
`rasterio` with GDAL COG/S3 tuning over `dask.array` / `client.map` for GeoTIFFs). Median of 3 runs at 4–16 pods (1 run
for Dask at 1 pod).

| Workload | Format | 1 pod (N / D) | 4 pods (N / D) | 8 pods (N / D) | 16 pods (N / D) | 16p speedup |
|---|---|---:|---:|---:|---:|---:|
| `zone-revenue` | 239M rows Parquet (5.8 GB) | **7.97s** / 188.7s | **2.15s** / 26.05s | **1.17s** / 23.07s | **0.66s** / 18.13s | **27.7×** |
| `airport-pickups` | 239M rows Parquet, filtered | **5.32s** / 185.7s | **1.66s** / 49.52s | **0.82s** / 25.91s | **0.47s** / 14.87s | **31.9×** |
| `trips-od-matrix` | 239M rows Parquet, 3-key hash + `std` | **18.23s** / >360s | **5.19s** / >300s | **2.66s** / >300s | **1.61s** / 185.8s | **115.6×** |
| `clickbench-regions` | 100M rows ClickBench (100 files, 14.7 GB) | **4.59s** / 309.2s | **1.43s** / 84.67s | **0.84s** / 48.89s | **0.60s** / 34.82s | **57.7×** |
| `network-traffic` | 100M rows ClickBench, 4M-span key → Parquet | **2.04s** / 91.83s | **0.71s** / 22.91s | **0.50s** / 12.69s | **0.42s** / 8.77s | **20.7×** |
| `high-fare-trips` | 40M rows Parquet filter + project → Parquet | **1.25s** / 68.03s | **0.51s** / 21.65s | **0.35s** / 14.12s | **0.28s** / 8.40s | **29.7×** |
| `zonal-temperature` | 1.5B-value ERA5 Zarr v3 | **16.65s** / 194.4s | **4.51s** / 49.33s | **2.51s** / 22.51s | **1.51s** / 10.20s | **6.7×** |
| `temperature-extremes-s3` | 1.5B-value ERA5 Zarr v3 → S3 Zarr v3 | **22.02s** / 229.0s | **6.19s** / 65.25s | **3.71s** / 27.45s | **2.58s** / 15.22s | **5.9×** |
| `monthly-means` | 1,214 Sentinel-2 GeoTIFFs (6.4 GB) | **18.04s** / 233.7s | **4.64s** / 34.47s | **2.61s** / 16.85s | **1.52s** / 8.94s | **5.9×** |
| `satellite-s3` | 1.57B-pixel Sentinel-2 GeoTIFFs → S3 Zarr v3 | **38.50s** / 238.9s | **10.04s** / 63.90s | **5.63s** / 32.81s | **3.97s** / 17.79s | **4.5×** |

Across all 10 distributed workloads at 16 pods, Nautilus runs **4.5×–6.7× faster than Dask + Xarray + Rasterio** on Zarr
v3 and GeoTIFFs, and **21×–116× faster** on Parquet (where Dask's 3-key `trips-od-matrix` shuffle timed out at 1–8 pods
under the 1,500 MB worker memory cap).

## Single-node comparison (1 CPU / 2 GiB pod)

Comparing single-pod Nautilus (`--threads 1 --memory 1500MB`) against standard single-machine tools in the exact same
1-CPU / 2-GiB pod reading directly from S3 (median of 3 runs, zero diffs):

### Parquet (Nautilus vs Polars streaming & DuckDB)

| Benchmark | Nautilus | Polars (streaming) | DuckDB | Dask (1 worker) |
|---|---:|---:|---:|---:|
| `zone-revenue` (239M rows) | **7.97s** | 9.90s (1.24×) | 21.16s (2.65×) | 188.7s (23.7×) |
| `airport-pickups` (239M rows, filtered) | **5.32s** | 5.85s (1.10×) | 9.97s (1.88×) | 185.7s (34.9×) |
| `trips-od-matrix` (239M rows, 3-key hash) | **18.23s** | 20.94s (1.15×) | 28.20s (1.55×) | >360s |
| `clickbench-regions` (100M rows, 100 files) | **4.59s** | 11.82s (2.58×) | 35.59s (7.76×) | 309.2s (67.4×) |
| `network-traffic` (100M rows, 4M-span key) | **2.04s** | 8.49s (4.17×) | 10.68s (5.24×) | 91.8s (45.1×) |
| `high-fare-trips` (40M rows, ungrouped) | 1.25s | **1.23s** (0.98×) | 3.40s (2.71×) | 68.0s (54.2×) |

On 1 CPU, Nautilus beats DuckDB on all 6 Parquet workloads (**1.5×–7.8× faster**, while DuckDB peaked at 1,884 MB RSS
near the 2 GiB pod limit) and beats Polars on 5 of 6 (**1.1×–4.2× faster**, and within 0.02s on `high-fare-trips`).
Parquet filter pushdown combines row-group statistics pruning, dictionary-pushed predicate evaluation, conjunctive stage
splitting, and direct RLE-skip payload gathering with automatic early bailout on high-selectivity scans.

### Zarr v3 & GeoTIFF (Nautilus vs Zarr + NumPy & Rasterio + NumPy)

| Benchmark | Nautilus | Zarr v3 + NumPy | Rasterio + NumPy | Dask (1 worker) |
|---|---:|---:|---:|---:|
| `zonal-temperature` (1.5B Zarr v3) | **16.65s** | 170.16s (10.2×) | — | 194.4s (11.7×) |
| `temperature-extremes-s3` (1.5B Zarr v3 → S3) | **22.02s** | 176.09s (8.0×) | — | 229.0s (10.4×) |
| `monthly-means` (1,214 GeoTIFFs, 6.4 GB) | **18.04s** | — | 209.94s (11.6×) | 233.7s (13.0×) |
| `ndvi-cog` (26 GeoTIFFs → COG) | **3.00s** | — | 9.72s (3.2×) | — |
| `satellite-s3` (1.57B px → S3 Zarr v3) | **38.50s** | — | 179.32s (4.7×) | 238.9s (6.2×) |

Nautilus's coalesced async S3 range reads and pipelined Rust decoders outperform sequential Python/GDAL/Zarr loops by
**3.2×–11.6× on a single CPU** before adding a second pod.

## Icechunk virtual datasets (`source.coop`)

Tested on two live public **Source Cooperative** (`s3://us-west-2.opendata.source.coop`) Icechunk V2 virtual
repositories pointing at archival NetCDF/HDF5 chunks (zero HDF5/NetCDF C libraries in Nautilus; all engines validated
with zero diffs against independently computed `icechunk + zarr + numpy` references):

- **`icechunk-roms-s3`**: PacIOOS ROMS Hawaii 4-D reanalysis (`64 × 36 × 195 × 295`, 4 variables `temp`, `salt`, `u`,
  `v` = **2.12 GB / 530M float32 cells** across 256 virtual chunks via `https://data.source.coop`), masking land fill
  values, computing current speed $\sqrt{u^2 + v^2}$, and aggregating across 36 depth levels.
- **`icechunk-noaa-ohc`**: NOAA CoastWatch North Pacific daily Ocean Heat Content (`1,356 × 241 × 721` = **943 MB /
  236M float32 cells** across 1,356 compressed NetCDF4 chunks via `https://coastwatch.noaa.gov/`), masking `_FillValue`
  and aggregating SST across 241 latitude bands.

Both open-source baselines follow Earthmover's Icechunk read tuning (`icechunk 2.6.1`, `xarray >= 2025.1`,
`consolidated=False`, `zarr.config.set({"async.concurrency": 128})` on driver and every Dask worker, explicit virtual
chunk credentials, concurrent multi-chunk batching in `icechunk-zarr`, and `chunks={"time": 16}` in Dask on
`noaa-ohc`). Median of 2 runs per pod count on the same 1-CPU / 2-GiB EKS pods:

### `icechunk-roms-s3` (2.12 GB, 530M cells, 4 variables)

| Pods | Nautilus (`read_icechunk`) | `icechunk + zarr + numpy` | `icechunk + xarray + dask` | Nautilus vs Dask |
|---:|---:|---:|---:|---:|
| **1** | **6.36s** | 21.24s (3.3×) | 151.87s | **23.9×** |
| **2** | **3.47s** | — | 64.28s | **18.5×** |
| **4** | **13.13s** | — | 29.57s | **2.3×** |
| **8** | **8.50s** | — | 15.18s | **1.8×** |
| **16** | **8.17s** | — | 10.10s | **1.2×** |

### `icechunk-noaa-ohc` (943 MB, 236M cells, 1,356 compressed NetCDF4 chunks)

| Pods | Nautilus (`read_icechunk`) | `icechunk + zarr + numpy` | `icechunk + xarray + dask` | Nautilus vs Dask |
|---:|---:|---:|---:|---:|
| **1** | **8.92s** *(3.68s warm)* | 11.05s | 18.05s | **2.0×** *(4.9× warm)* |
| **2** | **5.02s** *(3.37s warm)* | — | 11.54s | **2.3×** *(3.4× warm)* |
| **4** | **6.41s** *(3.16s warm)* | — | 6.57s | **1.0×** *(2.1× warm)* |
| **8** | 6.88s *(3.25s warm)* | — | **5.86s** | 0.85× *(1.8× warm)* |
| **16** | 5.27s *(3.42s warm)* | — | **4.38s** | 0.83× *(1.3× warm)* |

Notes from telemetry:

- On 1 CPU (`icechunk-roms-s3`), Nautilus finishes in **6.36s** (~280 MB peak) vs **21.24s** (780 MB RSS) for
  hand-batched `icechunk + zarr + numpy` (**3.3× faster**) and **151.87s** for `icechunk + xarray + dask` (**23.9×
  faster** — Dask is CPU-bound across unfused masked NumPy passes and scales 15.0× across 16 pods).
- At 4–16 pods on `roms-s3`, Nautilus's compute drops to **0.07s/pod**, while `idle_store_micros` rises to 6.3s–12s on
  straggler pods (`0` failed/retried requests) because Nautilus opens 96 concurrent requests per pod against
  `https://data.source.coop`'s shared HTTP proxy; on `noaa-ohc`, warm runs plateau at ~3.2–3.7s across 1–16 pods at
  CoastWatch's outbound HTTP bandwidth ceiling.

## Nautilus 1–16 pod scaling summary

Median of 3 runs in seconds, with speedup over 1 pod ($T_1 / T_n$) in parentheses:

| Benchmark | Workload | 1 pod | 4 pods | 8 pods | 16 pods | 16p eff. |
|---|---|---:|---:|---:|---:|---:|
| `zone-revenue` | 239M rows Parquet (5.8 GB), `int16` zone key | 7.97s | 2.15s (3.7×) | 1.17s (6.8×) | 0.66s (12.1×) | 75.5% |
| `monthly-means` | 1,214 Sentinel-2 GeoTIFFs (6.4 GB) | 18.04s | 4.64s (3.9×) | 2.61s (6.9×) | 1.52s (11.9×) | 74.2% |
| `airport-pickups` | 239M rows Parquet (5.8 GB), filtered `int16` key | 5.32s | 1.66s (3.2×) | 0.82s (6.5×) | 0.47s (11.4×) | 71.3% |
| `trips-od-matrix` | 239M rows Parquet (5.8 GB), 3-key composite hash + `std` | 18.23s | 5.19s (3.5×) | 2.66s (6.9×) | 1.61s (11.3×) | 70.8% |
| `zonal-temperature` | 1.5B-value ERA5 Zarr v3 array | 16.65s | 4.51s (3.7×) | 2.51s (6.6×) | 1.51s (11.0×) | 68.8% |
| `satellite-s3` | 1.57B-pixel Sentinel-2 GeoTIFFs → direct S3 Zarr v3 | 38.50s | 10.04s (3.8×) | 5.63s (6.8×) | 3.97s (9.7×) | 60.7% |
| `temperature-extremes` | 1.5B-value ERA5 Zarr v3 → local Zarr v3 | 21.64s | 5.85s (3.7×) | 3.42s (6.3×) | 2.25s (9.6×) | 60.1% |
| `temperature-extremes-s3` | 1.5B-value ERA5 Zarr v3 → direct S3 Zarr v3 | 22.02s | 6.19s (3.6×) | 3.71s (5.9×) | 2.58s (8.5×) | 53.4% |
| `clickbench-regions` | 100M rows ClickBench (100 Parquet files, 14.7 GB), 3-key hash | 4.59s | 1.43s (3.2×) | 0.84s (5.5×) | 0.60s (7.6×) | 47.6% |
| `satellite-images` | 26 Sentinel-2 GeoTIFFs (4.4 GB) → local Zarr v3 | 8.82s | 2.78s (3.2×) | 1.81s (4.9×) | 1.31s (6.7×) | 42.1% |
| `network-traffic` | 100M rows ClickBench, 4M-span `IPNetworkID` → Parquet | 2.04s | 0.71s (2.9×) | 0.50s (4.1×) | 0.42s (4.8×) | 30.1% |
| `high-fare-trips` | 40M rows Parquet ungrouped filter + projection → Parquet | 1.25s | 0.51s (2.5×) | 0.35s (3.6×) | 0.28s (4.4×) | 27.7% |
| `ndvi-cog` | 26 Sentinel-2 GeoTIFFs → COG + sharded Zarr v3 in one scan | 3.00s | 1.36s (2.2×) | 1.12s (2.7×) | 1.03s (2.9×) | 18.2% |

## Reproducing

All Nautilus jobs, open-source baseline implementations, Dockerfiles, Kubernetes manifests, and OpenTofu IaC are
committed to the repository:

- [`benchmarks/jobs/`](https://github.com/geospatial-jeff/nautilus/tree/moonshot-native/benchmarks/jobs) & [`benchmarks/run.py`](https://github.com/geospatial-jeff/nautilus/blob/moonshot-native/benchmarks/run.py) — Nautilus workloads and Kubernetes runner
- [`benchmarks/baselines/`](https://github.com/geospatial-jeff/nautilus/tree/moonshot-native/benchmarks/baselines) — Dask + Xarray + Rasterio (`dask_jobs.py`), Polars / DuckDB / Zarr+NumPy / Rasterio (`single_jobs.py`), `Dockerfile`, `pods.yaml`, and runner (`run.py`)
- [`infra/eks/`](https://github.com/geospatial-jeff/nautilus/tree/moonshot-native/infra/eks) — OpenTofu IaC and `Makefile` for provisioning EKS, S3, ECR, and Pod Identity

### On AWS EKS (one-command Make targets)

```bash
# 1. Configure AWS profile and provision 16 worker nodes (once)
cp infra/eks/terraform.tfvars.example infra/eks/terraform.tfvars
make -C infra/eks up NODES=16
make -C infra/eks expected

# 2. Build and run Nautilus across 1–16 pods (auto-stages S3 inputs on first run)
make -C infra/eks ship
make -C infra/eks test ARGS="--pods 1 4 8 16 --runs 3" RESULTS=results/nautilus.jsonl

# 3. Build and run open-source baselines on the exact same cluster & bucket
make -C infra/eks ship-baselines
make -C infra/eks test-single RESULTS=results/single-node.jsonl
make -C infra/eks test-dask ARGS="--pods 1 4 8 16 --runs 3" RESULTS=results/dask.jsonl

# 4. Scale worker nodes back to 0 when done (or `make -C infra/eks destroy` to remove all AWS resources)
make -C infra/eks down
```

Use `ARGS` to run any subset cleanly — for example:

```bash
make -C infra/eks test ARGS="--tests airport-pickups high-fare-trips --pods 1 16 --runs 3"
make -C infra/eks test-single ARGS="--engines polars duckdb --tests zone-revenue airport-pickups"
make -C infra/eks test-dask ARGS="--tests satellite-s3 monthly-means --pods 4 16 --runs 3"

# Source Cooperative virtual Icechunk benchmarks (Nautilus vs icechunk+zarr+numpy vs icechunk+xarray+dask)
make -C infra/eks test ARGS="--tests icechunk-roms-s3 icechunk-noaa-ohc --pods 1 2 4 8 16 --runs 2"
make -C infra/eks test-single ARGS="--engines icechunk-zarr --tests icechunk-roms-s3 icechunk-noaa-ohc --runs 2"
make -C infra/eks test-dask ARGS="--tests icechunk-roms-s3 icechunk-noaa-ohc --pods 1 2 4 8 16 --runs 2"
```

### On any other Kubernetes cluster

Both runners depend only on `kubectl` and the Python standard library. Build and push `benchmarks/Dockerfile` (on top of
the root `Dockerfile`) and `benchmarks/baselines/Dockerfile` to your registry, ensure the `nautilus-tests` and
`dask-tests` namespaces can read/write `s3://BUCKET`, and run:

```bash
python3 benchmarks/run.py --image NAUTILUS_IMAGE --store s3://BUCKET --pods 1 4 8 16 --runs 3 > nautilus.jsonl
python3 benchmarks/baselines/run.py --mode single --image BASELINES_IMAGE --store s3://BUCKET > single.jsonl
python3 benchmarks/baselines/run.py --mode dask --image BASELINES_IMAGE --store s3://BUCKET --pods 1 4 8 16 > dask.jsonl
```
