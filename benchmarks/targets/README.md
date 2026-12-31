# The three target jobs

nautilus is judged by three jobs that a user could also do with a short program. Each folder here has one of
them: the input, programs that do the job without nautilus, and a runner that times them and checks every
result. Once `engine_job.py` is in a folder, the runner times nautilus in the same way.

| Line | The job | Programs to beat |
|---|---|---|
| `parquet/` | sum and count of a column by 1,000 integer keys, 2^28 rows | DuckDB |
| `zarr/` | mean per latitude of a float32 array, 240 x 721 x 1,440 cells | a numpy loop on 8 threads |
| `season/` | monthly maximum NDVI and weekly means per field from Sentinel-2 files over HTTP | the control and the tile loop |

## Run them

The runners need macOS, Python 3.14 and the packages of `requirements.txt`. The inputs stay outside the
repository, in the directory that `TARGETS_DATA` names.

```sh
uv venv --python 3.14 ENV && uv pip install --python ENV -r benchmarks/targets/requirements.txt
export TARGETS_DATA=/a/directory/with/2/GB/free

ENV/bin/python benchmarks/targets/parquet/generate.py
ENV/bin/python benchmarks/targets/parquet/run.py

ENV/bin/python benchmarks/targets/zarr/generate.py
ENV/bin/python benchmarks/targets/zarr/run.py

ENV/bin/python benchmarks/targets/season/run.py --scale M --delay-ms 25
```

A runner prints one JSON line per program. Times are the median and range of three runs (`--runs`), memory is
the largest of the runs, and `runs` has each of them. `--only engine` runs one program. The exit status is 1
when a result differs from the expected one, and `difference` then names the first difference.

The runner waits for a quiet machine before each run, and repeats a run during which other programs used more
than 2 cores (`--max-other-cores`). It gives up after 6 attempts and keeps the last, so read
`other_cores_busy` before you quote a time. The input is read once before every run, so no run waits for the
disk.

### The season's files

`generate.py` does not exist for the season, because its input is real: 5.7 GB of Sentinel-2 files of tile
14TPL. `$TARGETS_DATA/s2` must hold

- `manifest-S.json` (13 scenes) and `manifest-M.json` (64 scenes), of the form of `benchmarks/cluster/scenes.json`,
- `mirror/`, the files, of which only the header and the job's window were downloaded, and
  `mirror/coverage.json`, which says which bytes those are,
- `reference/S` and `reference/M`, which `season/run.py --scale S --write-reference` writes.

The scripts that chose the scenes and downloaded the files are on the branch `moonshot-records`.

The runner serves the files from 127.0.0.1 and waits `--delay-ms` before each answer, like a distant object
store. It sets no limit on bandwidth, and four processes share the serving. `server_cpu_seconds` tells how
busy they were: close to four times the wall time, a run measures the server and not the program.

## What is timed

- **Parquet and Zarr:** one call of `job`, from the path of the input to a finished Arrow table. Importing
  the libraries is not in it. Opening files, planning and starting threads are.
- **Season:** the whole process, from its start to its exit.

`rows_per_second` and `cells_per_second` divide the size of the input by the median time. The cells of the
season are the pixels of both bands in the window. `peak_rss_bytes` and `peak_footprint_bytes` are for
the whole process, imports included; `measure.py` says how the two differ.

## What dividing a run costs

nautilus can divide a run among the process that calls it and worker daemons. `scale_out.py` measures what
the division itself costs, with `engine_job.py` of a line and daemons that it starts on this machine:

```sh
ENV/bin/python benchmarks/targets/scale_out.py parquet --daemons 1 2 3 --threads 2
ENV/bin/python benchmarks/targets/scale_out.py season --daemons 1 2 --threads 4 --scale M --delay-ms 25
```

A program `PxT` is `P` processes, the calling one included, with `T` threads each (`--threads`). Daemons on
the same machine add no cores, so the run to compare `3x2` with is `1x6`, one process with the same six
threads, and the runner times that one too. The difference between the two is what the run pays for
planning in every process, for the connections, for merging the groups that lie in two processes, and for
results that cross to the calling process. What a second machine gains takes a second machine to measure,
and this runner does not do it.

Every run gets daemons of its own. Starting them is not timed, but what they use is in the record:
`cpu_seconds` includes theirs, and `other_cores_busy` does not count it. `peak_rss_bytes` and
`peak_footprint_bytes` are the sum over all processes. For the Parquet and Zarr lines that sum adds the
peak of the calling process to the largest sum of the daemons, sampled 20 times a second, so it can be
above what the processes held at any one moment.

`--memory BYTES` is the limit of each process. Without it the processes of the season get 2 GB each, and
those of the other lines half of the machine's memory each. `within_memory_limit` of the season compares
the sum with the limits of all processes together.

## What `engine_job.py` must do

It runs in the environment that runs the runner, so install nautilus there.

### `parquet/engine_job.py`

Defines `job(source: str, **options)`. `source` is a directory of `*.parquet` files with the columns `key`
(int64), `value` (float64) and `unused` (int64, not needed). There are no nulls. The line's runner gives no
`options`. `scale_out.py` gives `threads`, and `memory` and `daemons` when it has them, as `nautilus.run`
takes them; the job passes them to its run.

Returns one row per key, in any order, as a `pyarrow.Table` or any object with `__arrow_c_stream__`:

| Column | Type | Meaning |
|---|---|---|
| `key` | int64 | |
| `total` | float64 | sum of `value`; must be exact, which it is in any order of addition because the values are quarters |
| `n` | any integer | number of values |

### `zarr/engine_job.py`

Defines `job(source: str, **options)`, with `options` as for the Parquet line. `source` is a Zarr v3 group
with `temperature` (float32, dimensions `time`, `latitude`, `longitude`, one zstd chunk per time step) and a
coordinate array per dimension. There are no missing cells.

Returns one row per latitude, in any order, in the same forms:

| Column | Type | Meaning |
|---|---|---|
| `latitude` | float64 | the values of the array `latitude`, unchanged |
| `mean` | float64 | mean over time and longitude, within 1e-9 relative; adding in float32 misses this |

A `job` that starts other processes is refused, because the runner would not see their memory. The daemons
of `scale_out.py` are started by that runner, which measures them.

### `season/engine_job.py`

A program that is started without arguments, does the job and exits with status 0. It finds its job in the
environment:

| Variable | Meaning |
|---|---|
| `SEASON_MANIFEST` | path of the manifest: the ids of the scenes in time order, and the window in pixels |
| `SEASON_BASE_URL` | the address of the bucket: what to put before `/` and the name of a file |
| `SEASON_OUT` | an empty directory for the outputs |
| `SEASON_MEMORY_LIMIT` | bytes; set only when the runner got `--memory-limit` |
| `SEASON_THREADS` | threads of the process; set only by `scale_out.py` and the cluster tests |
| `SEASON_DAEMONS` | `host:port,...` of worker daemons to divide the run among; set only by `scale_out.py` and the cluster tests, for a run with daemons |

`job.load()` in `season/job.py` reads the first three. The program may use it, and `field_raster` from
`season/user_code.py`, before its plan starts.

For each scene it reads the window of the bands `red` and `nir` (uint16). A pixel of a scene is an observation
when neither band is 0 there, which is how the files store that they have no data. Clouds are not left out. The
NDVI is `(nir - red) / (nir + red)` on the stored values as float32. `ndvi_of` in `season/user_code.py` is the
definition, and `scene_of` in `season/job.py` has the month, the week and the files that the id of a scene stands
for.

**Output A**, for each calendar month with a scene, of the window's shape:

- `ndvi_max_YYYY-MM.npy`: float32, the largest NDVI of the month's observations, NaN without one.
- `observations_YYYY-MM.npy`: any integer type, the number of observations, 0 without one.

`.tif` files of the same names or one group `monthly.zarr` with the arrays `ndvi_max` and `observations` of
shape (month, y, x) will also do.

**Output B**, `field_week.parquet`, a file or a directory of files, with a row for every field in every week with a
scene, in any order:

| Column | Type | Meaning |
|---|---|---|
| `iso_year`, `iso_week` | integer | of the date of the scene |
| `field_id` | integer | 1 to 16,000, from `field_raster(height, width)`; its 0 is no field and gets no row |
| `mean_ndvi` | float64 | mean over the observations of all scenes of the week, not a mean of scene means; null without one |
| `pixels` | integer | number of those observations |

NDVI must be within 1e-6 of the reference. Counts, the places of NaN and null, and the set of rows must be equal.

With `--memory-limit BYTES`, `within_memory_limit` says whether both memory figures stayed below 1.1 times
the limit. The control and the tile loop have no such setting.

## Easy to get wrong

- The files already have the reflectance offset of -0.1 applied. Applying the `offset` of the STAC metadata
  gives a wrong NDVI.
- 2023-05-17 has two scenes. Both count, so a pixel can be counted twice that day.
- 48 of the 64 Parquet files are hard links to the other 16. An engine must read all 64 names.
