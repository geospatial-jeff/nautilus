# Performance

Because no Python code runs between the start of a run and its result, throughput is set by the compiled
engine. The numbers below are medians from the runners in `benchmarks/targets/` on an Apple M2 Pro (8 fast
and 4 slow cores), each beside a short program that does the same job without nautilus. Yours will differ
— run the benchmarks on your own hardware.

| Workload | Throughput | Program to beat | Benchmark |
|---|---|---|---|
| Parquet: sum and count by key, 2^28 rows, 8 threads | ~2,516M rows/s | DuckDB: ~1,002M rows/s | `parquet` |
| Zarr: mean per latitude, 249M cells, 8 threads | ~1,394M cells/s | numpy loop: ~1,147M cells/s | `zarr` |
| Satellite images over HTTP: a season of 64 Sentinel-2 scenes | 3.6 s | asyncio and numpy, 8 threads (`control.py`): 12.5 s | `season` |

The project's own builders measured these on 2026-12-28, on a machine where other programs also ran; they
used 1 to 2 cores while `control.py` was timed. Compare only within a row, and take the season's
comparison as rough: its two programs ran in different rounds of that day. nautilus ran the Zarr and
season jobs from plans written by hand, which the planner now makes itself. Since then each job was run
once more, while other programs used 3 of the 12 cores: 1,933M rows/s, 1,325M cells/s and 6.4 s.

All figures of the season, those of `control.py` included, are of a job that also read a third band of every scene, to
leave out clouds. The job in the repository reads two bands and leaves out nothing but missing pixels. It has not been
timed yet.

There is no row for Python per row or per batch, because there is no way to run it: a Python callable that
does nothing held an eight-thread native pipeline to about 70,000 batches a second.

??? note "Full results — every benchmark"
    The season at two distances: the runner serves the images from the same machine and waits before every answer,
    like a distant object store. The memory limit was 2 GB.

    | Benchmark | What it stresses | Median | Peak resident memory |
    |---|---|---|---|
    | `season`, 25 ms a request | Decoding, NDVI and a state per pixel and month | 3.6 s | up to 1.26 GB |
    | `season`, 100 ms a request | The same, with four times the wait for each request | 3.9 s | up to 1.26 GB |

    `control.py` took 15.3 s at 100 ms.

## Reading from a distant store

A process cannot begin before it has the headers of the images that it was dealt, and no run before the calling process
has the footers of all its Parquet files. In a run on several processes each header is read from the store once, by one
process, and the others get it from there; with a `--cache` that is too small for the headers, it is read again for each
that asks. Chunks are read by the process that decodes them. The worker daemons keep what they have read, up to
`--cache`, so a second run of the same job on the same daemons asks the store for less. The calling process reads its
part again, because its cache ends with the run. The metrics `cache.*` of the [telemetry reference](telemetry-reference.md) say how
much came from where.

During the run one request brings the bytes of several neighbouring [blocks](glossary.md). Each block is decoded as
soon as its own bytes are there, while the rest of the request still arrives, so the threads need not wait for its end.

## Distributed performance

Every figure on this page is of one process. What a run gains from worker daemons on other machines is in
`benchmarks/cluster/README.md`: ten tests of a run on one to four pods of a Kubernetes cluster with one CPU each,
and their times on EKS, where every pod has a machine of its own and the input is in S3. What a run pays for being
divided, without more cores, can be measured on one machine: `benchmarks/targets/scale_out.py` runs a target job on
one process, and then with the same number of threads spread over that process and daemons of the same machine
([below](#run-the-benchmarks)).

## Run the benchmarks

```bash
uv venv --python 3.14 ENV && uv pip install --python ENV -r benchmarks/targets/requirements.txt
export TARGETS_DATA=/a/directory/with/2/GB/free PYTHONPATH=$PWD/src   # nautilus, built as the README says

ENV/bin/python benchmarks/targets/parquet/generate.py
ENV/bin/python benchmarks/targets/parquet/run.py
```

A runner times nautilus and the programs to beat, checks every result, and reports the median of three
runs with their range; the jobs are in the table above. The same two commands with `zarr` in place of
`parquet` run the Zarr job. Add `--only engine` to time nautilus alone. The runners need macOS. The input
of the season is 5.4 GB of real images and is not in the repository; `benchmarks/targets/README.md` says
what it must hold.

`scale_out.py` takes the name of a job and the numbers of worker daemons to try. It starts the daemons itself,
on this machine, each with `--threads` threads, and beside every such run it times one process with as many
threads as all of them together:

```bash
ENV/bin/python benchmarks/targets/scale_out.py parquet --daemons 1 2 3 --threads 2
```

For a benchmark that makes its own input, use the command: `nautilus bench bench-keyed`. It reports the median of
repeated runs with their spread, and [`nautilus bench-check`](cli-reference.md#bench-check) compares all built-in
benchmarks with a recorded baseline.

The [performance changelog](https://github.com/geospatial-jeff/nautilus/blob/main/PERFORMANCE_CHANGELOG.md)
records each optimization and its measured effect.
