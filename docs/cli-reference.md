# Nautilus CLI reference

The `nautilus` command-line interface runs pipelines, explains plans, and starts the worker daemons among which a run
can be divided.

<!-- Maintainers: this file mirrors src/nautilus/cli.py — update it when commands, arguments, or options change. -->

## Invocation

- `nautilus <command> [options]` — the installed console script.
- `python -m nautilus <command> [options]` — equivalent.
- In this repository, prefix with `uv run` so the project environment is used:
  `uv run nautilus run jobs:totals`.
- Running `nautilus` with no command prints help.

## The TARGET argument

`run` and `explain` take a `TARGET` of the form `module:function` — an importable, zero-argument function.

The function returns what to compute:

- a `Dataset`, whose rows are collected, or
- an `Output` or sequence of `Output`s, as `write_parquet`, `write_zarr`, and `write_geotiff` return them.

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

## Worker daemons

A run is one process unless `--daemons` names worker daemons, which [`nautilus worker`](#worker) starts. The run is
then divided among the process of the command and the daemons; [Deployment](deployment.md#several-machines) says what
each machine needs. `run` and `explain` take `--daemons`. They and `worker` read these variables; the last two rows are
read by `worker` always, and by `run` and `explain` only for a run with daemons:

| variable | read by | meaning |
|---|---|---|
| `NAUTILUS_DAEMONS` | `run`, `explain` | the value of `--daemons`, if the option is not given |
| `NAUTILUS_ADVERTISE_HOST` | `worker` | the value of `--advertise`, if the option is not given |
| `NAUTILUS_CLUSTER_SECRET` | all three | the secret that the two ends of every connection prove to each other: the secret itself, or `@/path/to/file` to read it from a file. At least 16 bytes, and the same on every machine. Without one a daemon listens only on the local machine |
| `NAUTILUS_CLUSTER_TLS_CERT`, `NAUTILUS_CLUSTER_TLS_KEY`, `NAUTILUS_CLUSTER_TLS_CA` | all three | paths of PEM files: the certificate of this process, its key, and the authority that signed the certificates of all processes. With them every connection is encrypted and both ends show a certificate. Set all three or none, and the same choice on every machine |
| `NAUTILUS_LOG` (fallback `RUST_LOG`) | all three | stderr log level (`off`, `error`, `warn`, `info`, `debug`, `trace`) or filter directive; `worker` defaults to `info`, `run` and `explain` default to `warn` |
| `NAUTILUS_LOG_FORMAT` | all three | stderr log format: `text` (default) or `json` (structured NDJSON for log collectors) |

## Commands

### run

Run a pipeline and print its output and telemetry.

```
nautilus run TARGET [options]
```

| argument / option | default | description |
|---|---|---|
| `TARGET` | required | `module:function` returning a `Dataset`, `Output`, or sequence of `Output`s |
| `--telemetry` (alias `--tier`) | `counters` | `off` / `counters` / `events` / `full` |
| `--show` | `summary` | `summary` / `json` / `none` |
| `--save PATH` | none | write the full JSON report to `PATH`; also written when a run fails |
| `--head` | `10` | rows of collected output to preview (`0` for none) |
| `--threads` | one per core | threads that compute in this process |
| `--memory` | half of the machine's (or Linux container's cgroup) memory | limit on the whole of this process, in bytes or as `2GB`; a plan that cannot stay inside it is refused before any data is read |
| `--daemons` | none | `host:port,...` of [worker daemons](#worker-daemons); the run is divided among them and this process (for `s3://` Zarr outputs every worker writes its own chunks directly to S3 and this process commits metadata; local, Parquet, and GeoTIFF outputs are written by this process) |
| `--log-level` | `$NAUTILUS_LOG`, `$RUST_LOG`, or `warn` | stderr log level (`off` / `error` / `warn` / `info` / `debug` / `trace`) or filter directive |
| `--log-format` | `$NAUTILUS_LOG_FORMAT` or `text` | stderr log format: `text` or `json` |

Example: `uv run nautilus run jobs:totals --show json --save report.json`
With limits: `uv run nautilus run jobs:write --threads 4 --memory 2GB`
On two daemons: `uv run nautilus run jobs:write --daemons worker-0:9000,worker-1:9000`

### explain

Print what a run would do, without running it: the stages, what is read, and the memory. It reads the headers
of the input but no data. A pipeline that needs more than the memory limit is explained too; `run` refuses it.

```
nautilus explain TARGET [options]
```

| argument / option | default | description |
|---|---|---|
| `TARGET` | required | `module:function` returning a `Dataset`, `Output`, or sequence of `Output`s |
| `--threads` | one per core | plan for this number of threads in this process |
| `--memory` | half of the machine's (or Linux container's cgroup) memory | plan for this limit on this process |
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
| `--listen` | `127.0.0.1:9000` | `HOST:PORT` that a run dials, the one to name in `--daemons`; port `0` is any free one |
| `--advertise` | `$NAUTILUS_ADVERTISE_HOST` or `--listen` host | the host at which the other daemons of a run reach this one: its DNS name or its address in their network |
| `--bind` | `--listen` host | interface for the peer-to-peer data listener that other daemons dial |
| `--data-port` | `0` | fixed port for peer-to-peer data connections (`0` lets the OS pick an ephemeral port); set to open a single port in firewalls or Kubernetes `NetworkPolicy` |
| `--healthcheck` | none | do not start a daemon: connect to the `HOST:PORT` of one within two seconds, and exit with `0` if it accepts and `1` if not. Sends no secret |
| `--threads` | one per core | threads that compute in this process, in every run that it takes part in |
| `--memory` | half of the machine's (or Linux container's cgroup) memory | limit on the whole of this process, in bytes or as `2GB`; a run whose part here cannot stay inside it is refused before any data is read |
| `--cache` | an eighth of the memory limit | how much of `--memory` keeps what was read from distant stores, mostly for later runs; `0` keeps nothing |
| `--log-level` | `$NAUTILUS_LOG`, `$RUST_LOG`, or `info` | stderr log level (`off` / `error` / `warn` / `info` / `debug` / `trace`) or filter directive |
| `--log-format` | `$NAUTILUS_LOG_FORMAT` or `text` | stderr log format: `text` or `json` |

A daemon refuses to listen beyond the local machine without `NAUTILUS_CLUSTER_SECRET`. Daemons that only this machine is
to reach need no secret: keep `127.0.0.1` as the host of `--listen`, `--advertise`, and `--bind`.

`SIGINT` (Ctrl-C) and `SIGTERM` stop the daemon cleanly (exit code `0`), notifying and failing any active run.

Example: `uv run nautilus worker --listen 0.0.0.0:9000 --advertise worker-0 --memory 3GB`

### version

Print the nautilus version. No arguments.

```
nautilus version
```

## Exit codes

| code | meaning |
|---|---|
| `0` | success (and clean `SIGINT`/`SIGTERM` shutdown of `nautilus worker`) |
| `1` | pipeline loading error, invalid option value, missing/invalid cluster secret or TLS configuration, refused or failed run, bind failure, or failed `--healthcheck` |
| `2` | CLI argument syntax error (from `argparse`) |
| `130` | `run` or `explain` interrupted by Ctrl-C |
