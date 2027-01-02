# CLI reference

<!-- Maintainers: mirrors src/nautilus/cli.py. -->

Invoke via `nautilus <command>`, `python -m nautilus <command>`, or `uv run nautilus <command>` in a checkout.

## Pipeline target syntax {#target-syntax}

`nautilus run` and `nautilus explain` accept `module:function` (imported from the current working directory first),
pointing to a zero-argument Python function returning a `Dataset`, an `Output`, or a sequence of `Output`s:

```py
# jobs.py
import nautilus as nt
from nautilus import col


def totals():
    return nt.read_parquet("readings.parquet").group_by("station").agg(
        mean=col("temperature").mean(),
        rows=nt.count(),
    )


def write():
    return [totals().write_parquet("totals.parquet")]
```

## Commands

### `nautilus run`

Execute a pipeline target and print a telemetry summary (plus a row preview for collected datasets).

```bash
nautilus run TARGET [options]
```

| Option | Default | Description |
|---|---|---|
| `--threads N` | CPU count | Coordinator compute threads |
| `--memory SIZE` | 50% of host/cgroup RAM | Coordinator memory budget (bytes or e.g. `2GB`) |
| `--daemons LIST` | `$NAUTILUS_DAEMONS` | Comma-separated `host:port` worker roster |
| `--telemetry` (`--tier`) | `counters` | Detail tier: `off`, `counters`, `events`, or `full` |
| `--show` | `summary` | Stdout telemetry format: `summary`, `json`, or `none` |
| `--save PATH` | none | Write full JSON `RunReport` to `PATH` (including on failure) |
| `--head N` | `10` | Collected rows to print (`0` suppresses) |
| `--log-level LEVEL` | `$NAUTILUS_LOG` / `warn` | Stderr log level or filter |
| `--log-format FMT` | `$NAUTILUS_LOG_FORMAT` / `text` | Stderr log format: `text` or `json` |

```bash
nautilus run jobs:totals --show json --save report.json
nautilus run jobs:write --threads 4 --memory 2GB --daemons worker-0:9000,worker-1:9000
```

### `nautilus explain`

Print the physical plan, split counts, key layouts, and memory estimate from file headers without reading data (works
even when the plan exceeds `--memory`):

```bash
nautilus explain TARGET [--threads N] [--memory SIZE] [--daemons LIST] [--log-level LEVEL] [--log-format FMT]
```

### `nautilus worker` {#worker}

Start a long-lived worker daemon (prints `listening on HOST:PORT` when ready) serving one run at a time. `SIGINT` and
`SIGTERM` trigger a clean shutdown (exit `0`).

```bash
nautilus worker [options]
```

| Option | Default | Description |
|---|---|---|
| `--listen HOST:PORT` | `127.0.0.1:9000` | Control listener (`0` = ephemeral port) |
| `--advertise HOST` | `$NAUTILUS_ADVERTISE_HOST` / `--listen` host | Address peer workers dial for state exchange |
| `--bind HOST` | `--listen` host | Interface for peer data listener |
| `--data-port PORT` | `0` | Fixed peer data port (`0` = ephemeral; set for firewalls / `NetworkPolicy`) |
| `--healthcheck HOST:PORT` | none | Probe a worker control port (2 s timeout); exit `0` if reachable, `1` otherwise |
| `--threads N` | CPU count | Compute threads for runs served by this worker |
| `--memory SIZE` | 50% of host/cgroup RAM | Worker memory budget |
| `--cache SIZE` | 12.5% of `--memory` | Remote store cache retained across runs (`0` disables) |
| `--log-level LEVEL` | `$NAUTILUS_LOG` / `info` | Stderr log level or filter |
| `--log-format FMT` | `$NAUTILUS_LOG_FORMAT` / `text` | Stderr log format: `text` or `json` |

```bash
nautilus worker --listen 0.0.0.0:9000 --advertise worker-0 --data-port 9001 --memory 3GB
```

### `nautilus version`

```bash
nautilus version
```

## Environment variables

| Variable | Commands | Purpose |
|---|---|---|
| `NAUTILUS_DAEMONS` | `run`, `explain` | Default `--daemons` roster (`host:port,...`) |
| `NAUTILUS_ADVERTISE_HOST` | `worker` | Default `--advertise` host |
| `NAUTILUS_CLUSTER_SECRET` | `worker`; `run`/`explain` with daemons | Shared secret (string or `@/path/to/file`, ≥ 16 bytes); required on non-loopback workers |
| `NAUTILUS_CLUSTER_TLS_CERT`, `_KEY`, `_CA` | `worker`; `run`/`explain` with daemons | PEM paths for mutual TLS (set all three or none) |
| `NAUTILUS_LOG` (fallback `RUST_LOG`) | all | Stderr log level (`off`/`error`/`warn`/`info`/`debug`/`trace`) or filter |
| `NAUTILUS_LOG_FORMAT` | all | Stderr log format: `text` (default) or `json` |

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Success (or clean `SIGINT`/`SIGTERM` shutdown of `worker`) |
| `1` | Import error, invalid option/secret/TLS, refused/failed run, bind failure, or failed `--healthcheck` |
| `2` | CLI argument syntax error |
| `130` | `run` or `explain` interrupted by `SIGINT` |
