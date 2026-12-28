# Nautilus CLI reference

The `nautilus` command-line interface runs pipelines and reads their telemetry.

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
| `--threads` | one per core | threads that compute |
| `--memory` | half of the machine's memory | limit on the whole process, in bytes or as `2GB`; a plan that cannot stay inside it is refused before any data is read |

With `--show json`, stdout holds only the JSON; the preview goes to stderr. The figures of the machine and the process, such as
CPU use, need `psutil`, which the extra `nautilus[system]` installs.

Example: `uv run nautilus run jobs:totals --show markdown --save report.json`
With limits: `uv run nautilus run jobs:write --threads 4 --memory 2GB`

### explain

Print what a run would do, without running it: the stages, what is read, and the memory. It reads the headers
of the input but no data. A pipeline that needs more than the memory limit is explained too; `run` refuses it.

```
nautilus explain PIPELINE [options]
```

| argument / option | default | description |
|---|---|---|
| `PIPELINE` | required | built-in name or `module:function` |
| `--threads` | one per core | plan for this number of threads |
| `--memory` | half of the machine's memory | plan for this limit |

Example: `uv run nautilus explain jobs:write --memory 2GB`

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
| `--threads` | one per core | threads that compute |
| `--memory` | half of the machine's memory | limit on the whole process, in bytes or as `2GB` |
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
| `1` | the engine refused the pipeline, or its run failed (`run`, `explain`, `task`, `dashboard`, `bench`, `bench-check`); the message is on stderr |
| `1` | could not bind `host:port` (`dashboard`, `serve`); could not read the report (`serve`); a regression / output change (`bench-check`); or a nondeterministic `--update` (`bench`) |
| `2` | could not load the pipeline, which includes a mistake that a verb finds while your function runs; no baseline file exists (`bench-check`), or it cannot be read (`bench`, `bench-check`); no token for a bind host that is not the local machine (`dashboard`, `serve`); or a wrong option |
