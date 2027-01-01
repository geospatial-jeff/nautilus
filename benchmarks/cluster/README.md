# The cluster tests

Tests of a run that is divided among the pods of a Kubernetes cluster. Each runs one job on one pod and then
divided among two, three and four pods with one CPU each. A run on N pods has N times the CPUs of a run on one, so
the time on one pod divided by N is what a divided run would take if dividing it cost nothing. Every result is
compared with an expected one, and a run with another result fails.

The input of every test is in one S3 bucket, in the region of the cluster. No pod has it on a disk of its own:
the pods read it from the bucket, as the machines of a job in production do, each byte once in a run. The three daemons
keep what they have read, up to `--cache` in `pods.yaml`, so the later runs of a test ask the bucket for less. The first
call of `run.py` has the calling pod copy the input to the bucket from the servers that publish it. The expected results
are in the bucket too, and none was computed with nautilus.

Together the tests use every kind of input, of key, of aggregate and of output that nautilus has. A new one belongs here
if it runs a part of the engine that no other does; what a verb means is tested in `tests/`, on one machine.

| | In the tests |
|---|---|
| Input | Parquet (`zone-revenue` and others), GeoTIFF (`satellite-images`, `crop-moisture`, `monthly-means`), Zarr (`zonal-temperature`, `temperature-extremes`) |
| Key with a few hundred values | the four on trip records |
| Key with values anywhere among millions | `network-traffic` with 90,000 of them, `address-traffic` with ten million |
| Key that is the same for a whole image or chunk | `satellite-images`, `crop-moisture`, `monthly-means`, `zonal-temperature` |
| Key that is a coordinate, a raster, the place of a cell | `zonal-temperature`; `satellite-images`, `crop-moisture`; `satellite-images`, `temperature-extremes` |
| Filter with and, or, not | `crop-moisture` |
| Output | a table in the calling process (most), Parquet (`network-traffic`, `address-traffic`, `satellite-images`), Zarr (`temperature-extremes`, `satellite-images`) |

## The four tests on trip records

Their input is every trip of Uber and Lyft in New York City in 2024, as the city's Taxi and Limousine Commission
publishes them under the name "High Volume For-Hire Vehicle" trip records: 12 Parquet files, one per month, with
239,470,448 trips, 24 columns and 5.8 GB. A run reads them as `nt.read_parquet("s3://BUCKET/fhvhv-2024")`: each pod is dealt some of the
236 row groups of the files, and asks the store for the columns of its job in them.

| Test | The job | What it reads |
|---|---|---|
| `zone-revenue` | For every pickup zone: the trips, and the sums of the fares, the tips, the drivers' pay and the miles. | 5 columns, 1.67 GB |
| `trip-minutes` | For every length of a trip in whole minutes: the trips, and the sums of the miles and the fares. | 3 columns, 1.27 GB |
| `airport-pickups` | Of the trips that start at Newark, Kennedy or LaGuardia airport, for every zone they end in: the trips, and the mean fare, miles and minutes. | 5 columns, 1.79 GB |
| `congestion-surcharge` | Of the trips that paid the state's congestion surcharge, for every pickup zone: the trips, and the sums of the surcharge and the fares. | 3 columns, 0.73 GB |

`trips.py` has the four programs. The expected result of each is what pyarrow computes from the same bucket.

The four jobs have one shape: read a few columns of every trip, keep some of the trips, and add them up by a key
with a few hundred values. The result of `zone-revenue` has 262 rows, and on four pods each of the other three
sends the calling pod 1.7 to 3.7 MB. So these tests show what reading from a shared store and dividing that
reading cost, and not what sending many rows between pods costs. `address-traffic` below shows that. Nautilus cannot yet run the other jobs that such records are
used for, such as writing out the trips that a filter keeps or counting the trips of each hour:
`IMPLEMENTATION_PLAN.md`, step 5, has them as items 1 and 3.

## The two tests on page views

`network-traffic` counts the page views that came from each network, with their reloads and the mean width of the
screens, and writes a Parquet file. The input is the 100 million page views of the ClickBench benchmark in 100 Parquet
files with 14.7 GB. The numbers of the networks span four million values, of which 89,907 occur, in no order. So
every pod meets most of them, and the pods merge them together, each its share.

`address-traffic` computes the same for each address that a visitor came from. There are about ten million, most of them
with a few views, so what the pods send each other and hold is large beside what they read.

The expected results are what pyarrow computes.

## The two tests on temperatures

Their input is the temperature 2 metres above the ground in every hour of July and August 2023, on a grid of 721 x 1,440
points, from the reanalysis ERA5 of the European weather centre ECMWF: 1.5 billion values in a Zarr array with a chunk
per hour. `climate.py` says where it comes from and why it is written anew.

- `zonal-temperature` is the mean along each circle of latitude in every hour, a table with a million rows.
- `temperature-extremes` is the lowest, the highest and the mean temperature at every point, written as Zarr. Every pod
  has a value for every point, so whole grids are sent and merged.

The expected results are what numpy computes from the numbers as they were published.

## The test on satellite images

`satellite-images` is the job of `benchmarks/targets/season/` at its scale S: the largest NDVI of every pixel in
each month and the mean NDVI of every field in each week, from 13 Sentinel-2 scenes, of which it reads a window of
6,144 x 6,144 pixels. `scenes.json` names the scenes. Of each the job needs two images, red and near infrared, which
makes 26 files and 4.4 GB in the public bucket `sentinel-cogs`. The calling pod writes both outputs, so what the other
pods computed crosses to it. The expected result is what rasterio and numpy compute from the public files.

## The test on images of two resolutions

`crop-moisture` is the lowest and the mean moisture index of every field in each month, without clouds and water. The
scenes, the window and the fields are those of `satellite-images`, and the images are others: two infrared bands with
pixels of 20 metres, and the picture for the eye, one file with three bands and pixels of 10 metres. They reach nautilus
through an `ImageSource` of the test's own. The 39 files have 3.9 GB. The expected result is what rasterio and numpy
compute from the public files.

## The test on many small images

`monthly-means` is the mean of two bands in each month of 2021 to 2023, from the 607 Sentinel-2 scenes of one tile
that the public bucket has of those years. `archive.json` names them. The bands have pixels of 60 metres, so the 1,214
files have 6.4 GB together, and the job reads a window of 1,024 x 1,024 pixels of each. There is little to compute in
an image, so the test shows what opening many of them and dividing them costs. The expected result is what rasterio and
numpy compute from the public files.

## Run them

On EKS, `infra/eks/` makes the cluster, the bucket and a repository for the image, and its Makefile builds the image,
pushes it and calls `run.py`:

```sh
make -C infra/eks up        # once
make -C infra/eks expected  # once: the expected results of the tests on images, which need the development environment
make -C infra/eks           # build, push and run the tests
```

On another cluster, build the nautilus image and on it the one of the tests, `benchmarks/cluster/Dockerfile`, as `ship`
in that Makefile does, push it to a registry that the nodes pull from, and name it and the bucket:

```sh
TESTS_STORE=s3://BUCKET python benchmarks/cluster/satellite.py expected   # once
TESTS_STORE=s3://BUCKET python benchmarks/cluster/moisture.py expected    # once
TESTS_STORE=s3://BUCKET python benchmarks/cluster/monthly.py expected     # once
python benchmarks/cluster/run.py --context NAME --image IMAGE --store s3://BUCKET > results.jsonl
```

The cluster must let the pods of the namespace `nautilus-tests` read and write the bucket, and have room for four pods
with one CPU and 2 GiB each. `run.py` needs `kubectl` and only the standard library of Python. The calling pod must
reach the two publishers, `d37ci6vzurychx.cloudfront.net` and `sentinel-cogs.s3.us-west-2.amazonaws.com`.

`run.py` makes the namespace with the four pods and the secret that they share. Then every test runs on 1, 2, 3 and 4
pods, three times each; `--tests`, `--pods` and `--runs` choose fewer.

The pods stay for the next call. A call with an `--image` of another name has them take it. An image that was built
again under the same name is not taken, because the cluster sees no change: before you run one, remove the pods with
`kubectl delete namespace nautilus-tests`. After a change to the calling pod in `pods.yaml`, which Kubernetes applies
to no pod that exists, `kubectl delete pod caller` is enough: the next call makes it again.

## Read the results

`run.py` prints a table of the median times to standard error, and to standard output one JSON line for each test
and number of pods. In a line, `seconds` is the median of the runs and `seconds_range` the fastest and the
slowest, `difference` is `null` if every result was the expected one, `image` is the digest of the image that
the pods ran, and `runs` has what `job.py` printed for each run. If a run failed, the line has `failed` with what
that run said, and `seconds` is of the runs that finished. The exit status is 1 if a run failed or a result
differed.

A run has three records of what happened in it:

- `telemetry` is what nautilus recorded of every pod; `facts` in `job.py` says what each number is. Compare the
  splits and rows of the pods of one run to see whether the deal was even: in `zone-revenue` on four pods, for
  example, the pods were dealt 59, 58, 60 and 59 row groups, and each had between 59.0 and 60.4 million trips.
- `timeline` is when the run reached each of its points, in seconds from its start; `timeline` in `job.py` names
  the points. A run that takes longer than any of its pods worked has that time between two of them.
- `sockets` is what the network stack of each pod counted during the run: the connections it opened and
  accepted, those that were reset, the TCP segments it sent again, and the UDP datagrams it sent and received,
  which in these pods are the questions to the name server and its answers. `run.py` reads them from the pod, so
  they hold what no process counts of itself; `_SOCKETS` and `Cluster.sockets` in `run.py` say where each comes
  from and which counts mean nothing.

`compare.py BEFORE AFTER` puts the times of two such files side by side and marks the differences that are larger
than those between two calls on one image.

## Times on EKS

Seconds, the median of three runs, with the time on one pod divided by it in brackets. Measured on 2026-12-31 on
the cluster of `infra/eks/`: `c7i-flex.large` nodes (2 vCPUs, 4 GiB, x86) in one zone of us-east-2, every pod on a
node of its own, and the bucket in that region. Every result was the expected one.

What the daemons keep saves requests and not time here: when `satellite-images` is repeated on the same four pods, the
three daemons read nothing from the bucket, and the run takes as long as before.

| Test | 1 pod | 2 pods | 3 pods | 4 pods |
|---|---|---|---|---|
| `zone-revenue` | 9.14 | 4.63 (1.97) | 3.15 (2.90) | 2.41 (3.80) |
| `trip-minutes` | 5.86 | 3.00 (1.95) | 2.16 (2.71) | 1.64 (3.57) |
| `airport-pickups` | 8.40 | 4.29 (1.96) | 2.98 (2.82) | 2.27 (3.70) |
| `congestion-surcharge` | 5.41 | 2.92 (1.85) | 1.99 (2.71) | 1.54 (3.50) |
| `satellite-images` | 9.13 | 5.15 (1.77) | 3.71 (2.46) | 3.05 (2.99) |
| `network-traffic` | 2.17 | 1.25 (1.74) | 0.97 (2.24) | 0.77 (2.83) |
| `zonal-temperature` | 16.30 | 8.39 (1.94) | 5.82 (2.80) | 4.49 (3.63) |
| `temperature-extremes` | 21.75 | 11.24 (1.93) | 7.57 (2.87) | 5.79 (3.76) |
| `crop-moisture` | 12.71 | 6.96 (1.83) | 4.94 (2.57) | 3.80 (3.34) |
| `monthly-means` | 17.62 | 9.09 (1.94) | 5.99 (2.94) | 4.69 (3.76) |
