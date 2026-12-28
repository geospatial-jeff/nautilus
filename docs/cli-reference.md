# Nautilus CLI reference

The `nautilus` command-line interface runs pipelines and reads their telemetry.

<!-- Maintainers: this file mirrors src/nautilus/cli.py — update it when commands, arguments, or options change. -->

## Invocation

- `nautilus <command> [options]` — the installed console script.
- `python -m nautilus <command> [options]` — equivalent.
- In this repository, prefix with `uv run` so the project environment is used:
  `uv run nautilus run jobs:totals`.
- Running `nautilus` with no command prints help.

## The PIPELINE argument

Several commands take a `PIPELINE`, which is `module:function` — an importable, zero-argument function that
returns what to compute:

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
| `PIPELINE` | required | your pipeline, as `module:function` |
| `--telemetry` | `counters` | `off` / `counters` / `events` / `full` |
| `--show` | `summary` | `summary` / `markdown` / `json` / `none` |
| `--save PATH` | none | write the full JSON report to `PATH` |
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
| `PIPELINE` | required | your pipeline, as `module:function` |
| `--threads` | one per core | plan for this number of threads |
| `--memory` | half of the machine's memory | plan for this limit |

Example: `uv run nautilus explain jobs:write --memory 2GB`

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

### version

Print the nautilus version. No arguments.

```
nautilus version
```

## Exit codes

| code | meaning |
|---|---|
| `0` | success |
| `1` | the engine refused the pipeline, or its run failed (`run`, `explain`, `task`); the message is on stderr |
| `2` | could not load the pipeline, which includes a mistake that a verb finds while your function runs (`run`, `explain`, `task`); or a wrong option |
