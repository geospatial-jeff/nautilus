# Nautilus CLI reference

The `nautilus` command-line interface runs pipelines, reads their telemetry, and starts the worker daemons among which
a run can be divided.

<!-- Maintainers: this file mirrors src/nautilus/cli.py — update it when commands, arguments, or options change. -->

## Invocation

- `nautilus <command> [options]` — the installed console script.
- `python -m nautilus <command> [options]` — equivalent.
- In this repository, prefix with `uv run` so the project environment is used:
  `uv run nautilus run bench-keyed`.
- Running `nautilus` with no command prints help.

## The PIPELINE argument

Several commands take a `PIPELINE`, which is one of:

- a built-in example name; `nautilus examples` lists them, or
- `module:function` — an importable, zero-argument function.

The function returns what to compute:

- a dataset, whose rows are the result, or
- a list of outputs, as `write_parquet` and `write_zarr` return them.

The module is looked up in the working directory first. With this as `jobs.py`, `jobs:totals` is a dataset and
`jobs:write` writes the same rows to a file:

```python
import nautilus as nt
from nautilus import col


def totals():
    readings = nt.read_parquet("readings.parquet")
    return readings.group_by("station").agg(mean=col("temperature").mean(), rows=nt.count())


def write():
    return [totals().write_parquet("totals.parquet")]
```

The built-in `readings` is tiny. The `bench-*` pipelines read synthetic data, which environment variables scale:

| variable | default | meaning |
|---|---|---|
| `NAUTILUS_BENCH_ROWS` | `10000000` | rows of `bench-keyed` and `bench-skew` |
| `NAUTILUS_BENCH_BATCH` | `131072` | rows per row group of their Parquet file |
| `NAUTILUS_BENCH_KEYS` | `1000` | their distinct keys |
| `NAUTILUS_BENCH_SKEW` | `1.2` | `bench-skew`: how much hotter the first keys are |
| `NAUTILUS_GEO_DAYS` / `NAUTILUS_GEO_NLAT` / `NAUTILUS_GEO_NLON` | `10` / `181` / `360` | days of hourly data, and the grid, of the `bench-geo-*` pipelines |
| `NAUTILUS_GEO_BATCH` | `65536` | rows per row group of `bench-geo-climatology`'s Parquet file |
| `NAUTILUS_BENCH_DIR` | `nautilus-bench` in the temporary folder | where the input files are written, once per scale; delete the folder to get the space back |

`sentinel2-ndvi` reads a real scene over the network, and needs a checkout of this repository.

## Telemetry tiers

The `--telemetry` option accepts one of:

| value | meaning |
|---|---|
| `off` | no telemetry |
| `counters` (default) | counters, gauges, histograms, and an event per planned run, written output and error |
| `events` | everything in `counters` plus an event per closed group, repeated request and wait for memory |
| `full` | everything in `events` plus the bytes that the stages pass on, and an event per split |

## Worker daemons

A run is one process unless `--daemons` names worker daemons, which [`nautilus worker`](#worker) starts. The run is
then divided among the process of the command and the daemons; [Deployment](deployment.md#several-machines) says what
each machine needs. `run`, `explain` and `dashboard` take `--daemons`. They and `worker` read these variables; the
last two rows are read by `worker` always, and by the other three only for a run with daemons:

| variable | read by | meaning |
|---|---|---|
| `NAUTILUS_DAEMONS` | `run`, `explain`, `dashboard` | the value of `--daemons`, if the option is not given |
| `NAUTILUS_ADVERTISE_HOST` | `worker` | the value of `--advertise`, if the option is not given |
| `NAUTILUS_CLUSTER_SECRET` | all four | the secret that the two ends of every connection prove to each other: the secret itself, or `@/path/to/file` to read it from a file. At least 16 bytes, and the same on every machine. Without one a daemon listens only on the local machine |
| `NAUTILUS_CLUSTER_TLS_CERT`, `NAUTILUS_CLUSTER_TLS_KEY`, `NAUTILUS_CLUSTER_TLS_CA` | all four | paths of PEM files: the certificate of this process, its key, and the authority that signed the certificates of all processes. With them every connection is encrypted and both ends show a certificate. Set all three or none, and the same choice on every machine |

## Commands

### run

Run a pipeline and print its output and telemetry.

```
nautilus run PIPELINE [options]
```

| argument / option | default | description |
|---|---|---|
| `PIPELINE` | required | built-in name or `module:function` |
| `--telemetry` | `counters` | `off` / `counters` / `events` / `full` |
| `--show` | `summary` | `summary` / `markdown` / `json` / `none` |
| `--save PATH` | none | write the full JSON report to `PATH`; also that of a run that fails, whose error `nautilus serve` then shows |
| `--head` | `5` | rows of pipeline output to preview: of the dataset, or of each Parquet file that was written (`0` for none) |
| `--threads` | one per core | threads that compute in this process |
| `--memory` | half of the machine's memory | limit on the whole of this process, in bytes or as `2GB`; a plan that cannot stay inside it is refused before any data is read |
| `--spill PATH` | the system's folder for temporary files | local folder for the state of a `group_by` whose integer key has more values than fit into `--memory`; nothing stays there after the run |
| `--daemons` | none | `host:port,...` of [worker daemons](#worker-daemons); the run is divided among them and this process, which writes the outputs |

With `--show json`, stdout holds only the JSON; the preview goes to stderr. The figures of the machine and the process, such as
CPU use, need `psutil`, which the extra `nautilus[system]` installs. With `--daemons` the summary has those figures for
each process, the highest memory of any one process, and the sum of their limits.

Example: `uv run nautilus run jobs:totals --show markdown --save report.json`
With limits: `uv run nautilus run jobs:write --threads 4 --memory 2GB`
On two daemons: `uv run nautilus run jobs:write --daemons worker-0:9000,worker-1:9000`

### explain

Print what a run would do, without running it: the stages, what is read, and the memory. It reads the headers
of the input but no data. A pipeline that needs more than the memory limit is explained too; `run` refuses it.

```
nautilus explain PIPELINE [options]
```

| argument / option | default | description |
|---|---|---|
| `PIPELINE` | required | built-in name or `module:function` |
| `--threads` | one per core | plan for this number of threads in this process |
| `--memory` | half of the machine's memory | plan for this limit on this process |
| `--daemons` | none | `host:port,...` of [worker daemons](#worker-daemons); plan for a run that is divided among them and this process |

With `--daemons` the daemons must be running, because each is asked for its threads and its memory limit; they read
nothing. The text then has a line per process with its parts of the input and about how much there is to read in them,
and the splits, the stages and the memory of this process.

Example: `uv run nautilus explain jobs:write --memory 2GB`

### worker

Make this process a worker daemon: it listens, prints `listening on HOST:PORT`, and takes part in the runs that name it
in `--daemons`, one run at a time, until it is stopped. [Deployment](deployment.md#several-machines) says what a daemon
must be able to reach.

```
nautilus worker [options]
```

| option | default | description |
|---|---|---|
| `--listen` | `0.0.0.0:9000` | `HOST:PORT` that a run dials, the one to name in `--daemons`; port `0` is any free one |
| `--advertise` | none | the host at which the other daemons of a run reach this one, or `$NAUTILUS_ADVERTISE_HOST`: its DNS name or its address in their network. Required unless `--healthcheck` is given |
| `--bind` | `0.0.0.0` | interface of a second port, which the system picks and which the other daemons dial |
| `--healthcheck` | none | do not start a daemon: connect to the `HOST:PORT` of one within two seconds, and exit with `0` if it accepts and `1` if not. Sends no secret |
| `--threads` | one per core | threads that compute in this process, in every run that it takes part in |
| `--memory` | half of the machine's memory | limit on the whole of this process, in bytes or as `2GB`; a run whose part here cannot stay inside it is refused before any data is read |
| `--cache` | an eighth of the memory limit | how much of `--memory` keeps what was read from distant stores, mostly for later runs; `0` keeps nothing |
| `--spill PATH` | the system's folder for temporary files | local folder for the state of a `group_by` whose integer key has more values than fit into `--memory`; nothing stays there after a run |

The defaults of `--listen` and `--bind` are `0.0.0.0`: every IPv4 address of the machine, and no IPv6 address. A daemon
refuses to listen there without `NAUTILUS_CLUSTER_SECRET`. Daemons that only this machine is to reach need no secret: give them `127.0.0.1` as the host
of `--listen`, and in `--advertise` and `--bind`.

Ctrl-C stops the daemon, and fails the run that it takes part in.

Example: `uv run nautilus worker --listen 0.0.0.0:9000 --advertise worker-0 --memory 3GB`

### examples

List the built-in example pipelines. No arguments.

```
nautilus examples
```

### catalog

Print the telemetry metrics: each metric's unit, tier, and meaning.

```
nautilus catalog [--md]
```

| option | default | description |
|---|---|---|
| `--md` | `false` | print the full markdown reference instead of the table |

### task

Print a prompt for an AI coding agent: the task you describe, plus — when `--on` is given — the
telemetry from a run and the definitions of the metrics it produced.

```
nautilus task DESCRIPTION [options]
```

| argument / option | default | description |
|---|---|---|
| `DESCRIPTION` | required | what you want the agent to do |
| `--on PIPELINE` | none | run this pipeline first and include its telemetry |
| `--telemetry` | `counters` | `off` / `counters` / `events` / `full` |
| `--threads` | one per core | threads that compute |
| `--memory` | half of the machine's memory | limit on the whole process, in bytes or as `2GB` |
| `--save PATH` | none | write the prompt to `PATH` instead of stdout |

Example: `uv run nautilus task "make this pipeline faster" --on jobs:totals`

### reference

Print, or regenerate, the telemetry reference document (`docs/telemetry-reference.md`).

```
nautilus reference [--write]
```

| option | default | description |
|---|---|---|
| `--write` | `false` | regenerate `docs/telemetry-reference.md` |

### dashboard

Run a pipeline and serve a live telemetry dashboard over HTTP. The [dashboard page](dashboard.md) says what the panels
show and how to set the token that a bind host other than the local machine needs.

```
nautilus dashboard PIPELINE [options]
```

| argument / option | default | description |
|---|---|---|
| `PIPELINE` | required | built-in name or `module:function` |
| `--port` | `8787` | port to serve on (`0` = OS-assigned) |
| `--host` | `127.0.0.1` | bind host (`0.0.0.0` exposes it; needs a token) |
| `--telemetry` | `counters` | `off` / `counters` / `events` / `full` |
| `--threads` | one per core | threads that compute in this process |
| `--memory` | half of the machine's memory | limit on the whole of this process, in bytes or as `2GB` |
| `--daemons` | none | `host:port,...` of [worker daemons](#worker-daemons); the run is divided among them and this process, and the page shows all of them |
| `--linger` / `--no-linger` | `--linger` | keep serving after the run, also if it failed |
| `--max-seconds` | none | stop after the given number of seconds, also in the middle of the run |
| `--open` / `--no-open` | `--no-open` | open the dashboard in a browser (best-effort; a no-op on a headless host) |

Ctrl-C ends the run if it is still under way, and it then leaves no output.

Example: `uv run nautilus dashboard bench-geo-climatology --open`

### serve

Serve a saved JSON report in the dashboard, without running a pipeline.

```
nautilus serve --report PATH [options]
```

| option | default | description |
|---|---|---|
| `--report PATH` | required | a saved JSON report (from `run --save`) |
| `--port` | `8787` | port to serve on (`0` = OS-assigned) |
| `--host` | `127.0.0.1` | bind host |

Example: `uv run nautilus serve --report report.json`

### version

Print the nautilus version. No arguments.

```
nautilus version
```

### bench

Measure a pipeline's throughput over repeated trials (median + IQR, not best-of-a-few), compare to a
baseline if one exists, and optionally update it. Throughput is the cells of the input per second of the run; writing
the synthetic input is not counted. Each result has the row counts and a digest of the values, which tell whether two
runs computed the same, up to the rounding of floats.

```
nautilus bench PIPELINE [options]
```

| argument / option | default | description |
|---|---|---|
| `PIPELINE` | required | built-in name or `module:function` |
| `--trials` | `5` | measured runs (median + IQR over these) |
| `--warmup` | `1` | discarded warmup runs |
| `--rows` | `10000000` | rows of `bench-keyed` and `bench-skew`; other pipelines ignore this and the next two |
| `--batch` | `131072` | rows per row group of their input |
| `--keys` | `1000` | their distinct keys |
| `--threads` | one per core | threads that compute |
| `--memory` | half of the machine's memory | limit on the whole process, in bytes or as `2GB` |
| `--telemetry` | `counters` | tier (must be ≥ `counters`) |
| `--json` | `false` | print the result as JSON |
| `--baseline PATH` | `benchmarks/baseline.json` | baseline to compare against / update |
| `--update` | `false` | write this result into the baseline (refused if nondeterministic) |
| `--label` | the pipeline | baseline entry name (keep a `--threads` variant alongside the default one) |

These options win over the environment variables of the same scale, and `NAUTILUS_BENCH_SKEW` is ignored. A pipeline of
yours that writes files writes them to a temporary folder here, because a run does not replace a file. The values of a
Zarr output are not compared, only their number.

### bench-check

Re-run every pipeline in the baseline at its recorded scale and fail on any regression or output change
— the CI regression gate. A change counts only when it clears both the threshold and twice the run-to-run
noise. On another machine than that of the baseline, only the output is compared.

```
nautilus bench-check [options]
```

| option | default | description |
|---|---|---|
| `--baseline PATH` | `benchmarks/baseline.json` | baseline to check against |
| `--threshold` | `0.07` | floor (fraction) a change must clear to count |
| `--update` | `false` | rewrite the baseline from this run instead of checking; if there is none, record one of all `bench-*` pipelines |

## Exit codes

| code | meaning |
|---|---|
| `0` | success |
| `1` | the engine refused the pipeline, or its run failed (`run`, `explain`, `task`, `dashboard`, `bench`, `bench-check`); the message is on stderr. With `--daemons` this includes a daemon that does not answer, refuses the run, has another secret or another version of nautilus, or is lost during the run, and certificate variables of which only some are set |
| `1` | could not bind `host:port` (`dashboard`, `serve`, `worker`); could not read the report (`serve`); a regression / output change (`bench-check`); or a nondeterministic `--update` (`bench`) |
| `1` | no daemon accepts at the address (`worker --healthcheck`); or a daemon could not end its part of a failed run (`worker`) |
| `2` | could not load the pipeline, which includes a mistake that a verb finds while your function runs; no baseline file exists (`bench-check`), or it cannot be read (`bench`, `bench-check`); no token for a bind host that is not the local machine (`dashboard`, `serve`); or a wrong option, which includes a `--daemons` that is not `host:port,...` |
| `2` | `NAUTILUS_CLUSTER_SECRET` cannot be read or has fewer than 16 bytes (`run`, `explain`, `dashboard` with `--daemons`, and `worker`) |
| `2` | no `--advertise`, or one that names no machine; no cluster secret for an address that other machines reach; only some of the three certificate variables; or a certificate file that cannot be read or used (`worker`) |
