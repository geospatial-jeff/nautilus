# Benchmarks

Thirteen jobs on real data, each run on one to four pods of a Kubernetes cluster with one CPU each. They show how close a run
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

## Times on EKS

Seconds, the median of three runs, with the time on one pod divided by it in brackets. Measured on 2026-12-31 on
the cluster of `infra/eks/`: `c7i-flex.large` nodes (2 vCPUs, 4 GiB, x86) in one zone of us-east-2, every pod on a
node of its own, and the bucket in that region. Every result was the expected one.

What the daemons keep saves requests and not time here: when `satellite-images` is repeated on the same four pods, the
three daemons read nothing from the bucket, and the run takes as long as before.

| Test | 1 pod | 2 pods | 3 pods | 4 pods |
|---|---|---|---|---|
| `zone-revenue` | 9.07 | 4.67 (1.94) | 3.10 (2.92) | 2.35 (3.85) |
| `trip-minutes` | 5.94 | 3.18 (1.87) | 2.24 (2.65) | 1.70 (3.49) |
| `airport-pickups` | 8.64 | 4.27 (2.02) | 2.94 (2.94) | 2.25 (3.84) |
| `congestion-surcharge` | 5.28 | 2.87 (1.84) | 1.99 (2.66) | 1.61 (3.27) |
| `network-traffic` | 2.82 | 1.74 (1.62) | 1.52 (1.86) | 1.53 (1.84) |
| `zonal-temperature` | 16.09 | 8.73 (1.84) | 5.84 (2.75) | 4.56 (3.53) |
| `temperature-extremes` | 21.66 | 11.19 (1.94) | 7.69 (2.82) | 5.96 (3.64) |
| `monthly-means` | 17.44 | 9.21 (1.89) | 5.97 (2.92) | 4.67 (3.74) |
