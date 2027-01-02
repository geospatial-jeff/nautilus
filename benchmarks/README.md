# Benchmarks

Seventeen jobs on real data, run on one to sixteen pods of a Kubernetes cluster with one CPU each. They show how close a run
on N pods comes to taking an Nth of the time on one. Every result is compared with an expected one that pyarrow, numpy or
rasterio computed, and never nautilus.

The input is in one S3 bucket in the region of the cluster, and the pods read it from there, as in production. The daemons
keep what they have read, up to `--cache` in `pods.yaml`, so the later runs of a test ask the bucket for less.

| Test | The job | The input |
|---|---|---|
| `zone-revenue` | Per pickup zone: the trips, and the sums of fares, tips, drivers' pay and miles | 239 million trips of Uber and Lyft in New York City in 2024: 12 Parquet files, 5.8 GB |
| `trip-minutes` | Per length in whole minutes: the trips, and the sums of miles and fares | the same |
| `airport-pickups` | Of the trips from three airports, per zone of arrival: the trips, and the mean fare, miles and minutes | the same |
| `congestion-surcharge` | Of the trips that paid the surcharge, per pickup zone: the trips, and the sums of surcharge and fares | the same |
| `network-traffic` | Per network of the visitor: the views, the reloads and the mean width of the screen, written as Parquet | the 100 million page views of ClickBench: 100 Parquet files, 14.7 GB |
| `zonal-temperature` | The mean along each circle of latitude in every hour | the hourly temperature of two months on 721 x 1,440 points, from ERA5: a Zarr array of 1.5 billion values |
| `temperature-extremes` | The lowest, the highest and the mean temperature at every point, written as Zarr | the same |
| `satellite-images` | The largest NDVI of every pixel in each month, written as Zarr | two bands of 13 Sentinel-2 scenes: 26 GeoTIFFs, 4.4 GB |
| `crop-moisture` | The mean moisture index of every field in each month | two infrared bands of those scenes: 26 GeoTIFFs, 1.3 GB |
| `monthly-means` | The mean of two bands in each month of three years | 607 Sentinel-2 scenes of one tile: 1,214 small GeoTIFFs, 6.4 GB |
| `provider-zones` | Per `(provider, pickup zone)` across Q1: trips, mean & sample std of net fare, any fare > \$100, filtered to ≥ 1,000 trips (hash-table composite string+int64 `group_by`, S3 glob, post-agg `filter`/`select`) | 3 Parquet files of NYC FHVHV 2024 (~60M rows) |
| `high-fare-trips` | Ungrouped filter & projection of Jan–Feb trips over \$250 with `when`/`sqrt`/`between` and pass-through strings & timestamps, written to Parquet (multi-path list, streaming `Scan -> Encode`) | 2 Parquet files of NYC FHVHV 2024 (~40M rows) |
| `ndvi-cog` | Non-block-aligned Sentinel-2 window written in one scan as both a Cloud-Optimized GeoTIFF (`write_geotiff`) and a sharded Zarr v3 group (`shard_shape=[2048, 2048]`) with preserved CRS, affine transform, and 1-D pixel-center coordinates | 26 Sentinel-2 GeoTIFFs (red & nir), 4.4 GB |
| `trips-od-matrix` | Full-year per `(provider, pickup zone, dropoff zone)` hash-table `group_by` (~73k composite keys) with Welford `std`, `any`, and post-agg `filter`/`select` | 12 Parquet files of NYC FHVHV 2024 (239M rows, 5.8 GB) |
| `clickbench-regions` | All 100 ClickBench files: composite `(RegionID, OS, IsMobile)` hash-table `group_by` with `std`, `max`, `any`, and `HAVING` (100-file S3 footer cache + star relay) | 100 ClickBench Parquet files (100M rows, 14.7 GB) |
| `temperature-extremes-s3` | Same 1.5B-value ERA5 grid as `temperature-extremes`, written directly from all workers to `s3://` Zarr v3 | ERA5 Zarr v3 array (1.5B values) |
| `satellite-s3` | Full 10,980×10,980 Sentinel-2 tile (`window=None`, 1.57B pixels) monthly max NDVI written directly from all workers to `s3://` Zarr v3 | 26 Sentinel-2 GeoTIFFs (red & nir), 4.4 GB |

A new test belongs here if it runs a part of the engine that none of these does. What a verb means is tested in `tests/`.

## Run them

On AWS, [`infra/eks/`](../infra/eks/README.md) makes the cluster, the bucket and the image:

```sh
make -C infra/eks up        # once
make -C infra/eks expected  # once: the expected results of the tests on GeoTIFFs, which need rasterio
make -C infra/eks           # build, push and run
```

On another cluster, build `benchmarks/Dockerfile` on the nautilus image as `ship` in that Makefile does, and push it to where
the nodes can pull it. The pods of the namespace `nautilus-tests` must be able to read and write the bucket.

```sh
TESTS_STORE=s3://BUCKET PYTHONPATH=benchmarks python -m jobs expected satellite-images crop-moisture monthly-means
python benchmarks/run.py --image IMAGE --store s3://BUCKET > results.jsonl
```

The first call copies the input to the bucket from the servers that publish it, and the pods stay for the next call.
`--tests`, `--pods` and `--runs` choose what runs. An image that was built again under the same name is not taken, because
Kubernetes sees no change.

An expected result is computed only if the bucket has none. After a change to a job, compute it anew with
`python -m jobs expected TEST`, for the tests on GeoTIFFs as above and for the others in the calling pod.

## Read the results

`run.py` prints the median times to standard error, and to standard output one JSON line per test and number of pods. In a line, `seconds` is the median, `seconds_range` the fastest and the slowest run, and `difference` is `null` if
every result was the expected one. `runs` has each run with the summary of nautilus's report: what the time of every pod
went to is in `per_process`. A result that differs, or a run that fails, makes the exit status 1.

`compare.py BEFORE AFTER` puts two such files side by side and marks the differences that are larger than the noise.

## Times on EKS (1–16 pods)

Seconds, the median of three runs, with the speedup over 1 pod (`T_1 / T_N`) in parentheses. Measured on 2027-01-01 on
the cluster of `infra/eks/`: 16 dedicated `c7i-flex.large` nodes (2 vCPUs, 4 GiB, x86) in one zone of `us-east-2`,
every pod (`1 CPU`, `2 GiB`, `--memory 1500MB`, `--data-port 9001`) on a node of its own, reading from the bucket in
that region. All 195 runs passed with zero correctness differences and zero S3 retries.

| Test | 1 pod | 2 pods | 4 pods | 8 pods | 16 pods | 16-pod eff. |
|---|---|---|---|---|---|---|
| `trips-od-matrix` | 57.19 | 28.70 (2.0×) | 13.92 (4.1×) | 7.17 (8.0×) | 4.08 (14.0×) | 87.6% |
| `monthly-means` | 18.04 | 9.27 (1.9×) | 4.64 (3.9×) | 2.61 (6.9×) | 1.52 (11.9×) | 74.2% |
| `airport-pickups` | 8.31 | 4.34 (1.9×) | 2.29 (3.6×) | 1.22 (6.8×) | 0.72 (11.5×) | 72.0% |
| `zone-revenue` | 8.96 | 4.58 (2.0×) | 2.43 (3.7×) | 1.32 (6.8×) | 0.78 (11.5×) | 71.6% |
| `zonal-temperature` | 16.65 | 8.36 (2.0×) | 4.51 (3.7×) | 2.51 (6.6×) | 1.51 (11.0×) | 68.8% |
| `clickbench-regions` | 9.09 | 4.74 (1.9×) | 2.46 (3.7×) | 1.40 (6.5×) | 0.92 (9.9×) | 61.7% |
| `satellite-s3` | 38.50 | 19.87 (1.9×) | 10.04 (3.8×) | 5.63 (6.8×) | 3.97 (9.7×) | 60.7% |
| `temperature-extremes` | 21.64 | 11.25 (1.9×) | 5.85 (3.7×) | 3.42 (6.3×) | 2.25 (9.6×) | 60.1% |
| `temperature-extremes-s3` | 22.02 | 11.28 (2.0×) | 6.19 (3.6×) | 3.71 (5.9×) | 2.58 (8.5×) | 53.4% |
| `satellite-images` | 8.82 | 5.01 (1.8×) | 2.78 (3.2×) | 1.81 (4.9×) | 1.31 (6.7×) | 42.1% |
| `high-fare-trips` | 2.08 | 1.23 (1.7×) | 0.70 (3.0×) | 0.48 (4.3×) | 0.37 (5.6×) | 35.2% |
| `ndvi-cog` | 3.00 | 1.85 (1.6×) | 1.36 (2.2×) | 1.12 (2.7×) | 1.03 (2.9×) | 18.2% |
| `network-traffic` | 2.78 | 1.81 (1.5×) | 1.83 (1.5×) | 2.45 (1.1×) | 4.31 (0.6×) | 4.0% |

Note on `network-traffic`: `IPNetworkID` spans 4,194,304 slots in a dense `Range` array (~138 MB per worker), so at 16
pods 15 workers ship 2.08 GB of mostly empty slots into the calling process's single merger thread (3.18 s of wall time
spent waiting on peer transfer vs. 141 MB of S3 input read). Sparse wire serialization or routing sparse wide-span keys
to `HashFold` is the clear next optimization exposed by this sweep.
