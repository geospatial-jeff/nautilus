# Execution & telemetry

Nothing executes until you invoke a terminal call:

| Entry point | Returns | Use when |
|---|---|---|
| `dataset.collect(...)` | `pyarrow.Table` | You want the result rows directly in Python (grouped or ungrouped). |
| `dataset.run(...)` | `RunResult` | You want both `result.to_table()` and `result.telemetry`. |
| `output.run(...)` | `RunResult` | You are writing a single `Output` (`write_parquet`, `write_zarr`, `write_geotiff`). |
| `nt.run([out1, out2], ...)` | `RunResult` | You are writing multiple `Output`s sharing one scan. |
| `await output.run_async(...)` / `await nt.run_async(...)` | `RunResult` | You are running inside an `asyncio` event loop and want cooperative task cancellation. |
| `dataset.explain(...)` / `output.explain(...)` / `nt.explain(...)` | `str` | You want to inspect the physical plan, split count, and memory estimate from headers only. |
| `nt.plan(outputs)` | `dict` | You want the raw logical plan JSON without opening any files. |

## Single-pass multi-output execution

When multiple outputs passed to `nt.run([...])` derive from the same `Dataset` reader, Nautilus fuses them into a single
scan so input files are fetched and decoded once:

```python
import nautilus as nt
from nautilus import col

source = nt.read_parquet("readings.parquet")
by_station = source.group_by("station").agg(mean=col("temperature").mean())
overall = source.group_by().agg(total=nt.count(), max_temp=col("temperature").max())

result = nt.run(
    [
        by_station.write_parquet("by_station.parquet"),
        overall.write_parquet("overall.parquet"),
    ]
)
print("outputs:", result.telemetry.outputs)
```

```text
outputs: ('by_station.parquet', 'overall.parquet')
```

## Memory budgets and sizing

Every terminal accepts `threads` and `memory`:

- `threads`: defaults to available CPUs (respecting container CPU limits).
- `memory`: bytes or human string (`"512MB"`, `"2GB"`, `"4GiB"`). Defaults to 50% of `min(host RAM, Linux cgroup limit)`.

Before reading any data blocks, the planner estimates baseline process RSS, decoder/encoder buffers, in-flight store
requests, and peak open aggregation state. If the minimum required memory exceeds `memory`, `nt.run` raises
`MemoryError` immediately instead of running into the OS OOM killer.

Use `output.explain(memory="2GB")` (or `dataset.explain(memory="2GB")`) to inspect the breakdown even when a plan does
not fit.

## Inspecting `RunReport` telemetry

Every `RunResult` attaches an immutable `RunReport` at `.telemetry` (and failed runs attach it to `error.telemetry`):

```python
means = nt.read_parquet("readings.parquet").group_by("station").agg(mean=col("temperature").mean())
report = means.run(threads=2, memory="1GB").telemetry

s = report.summary
print(f"status={report.status} rows_in={s.total_rows_in} rows_out={s.total_rows_out} wall={s.wall_micros}us")
for stage in s.per_stage:
    print(f"  {stage.operator_id:7} subtasks={stage.num_subtasks:2} rows_in={stage.rows_in_total} busy={stage.busy_micros_total}us")
```
<!-- the numbers differ from run to run -->
```text
status=completed rows_in=6 rows_out=3 wall=420us
  scan    subtasks= 2 rows_in=6 busy=30us
  state   subtasks= 1 rows_in=3 busy=15us
  encode  subtasks= 2 rows_in=3 busy=18us
  sink    subtasks= 1 rows_in=3 busy=40us
```

Key helpers on `RunReport`:

- `report.summary`: wall time, split counts (`splits_done` / `splits_total`), total rows in/out, `per_stage`,
  `per_operator`, and `per_process` time breakdown (`busy_micros`, `file_read_micros`, `idle_*_micros`).
- `report.total("cache.hits")` / `report.total("store.bytes_read")`: sum any engine counter across all nodes.
- `report.peak("memory.leased_bytes")`: maximum value of any gauge across all nodes.
- `report.nodes`: tuple of participating nodes (`("local",)` or `("local", "worker-0@host", ...)`).
- `report.to_json(indent=2)` / `report.to_dict()`: serialize versioned telemetry (`schema_version == 5`).

Control detail level via `TelemetryConfig`:

```python
cfg = nt.TelemetryConfig(tier=nt.Tier.COUNTERS_PLUS_EVENTS, run_id="demo-run")
res = means.run(telemetry=cfg)
print(res.telemetry.run_id, len(res.telemetry.events))
```
<!-- the numbers differ from run to run -->
```text
demo-run 4
```

Tiers: `Tier.OFF`, `Tier.COUNTERS` (default), `Tier.COUNTERS_PLUS_EVENTS`, `Tier.FULL`.

## Live progress and cancellation

Pass a fresh `nt.RecorderRegistry()` as `registry=` to poll progress or cancel a run safely from another thread without
blocking the compute pool:

```py
import threading
import nautilus as nt

reg = nt.RecorderRegistry()

def monitor():
    while True:
        rep = reg.report()
        print(f"{rep.status}: {rep.progress() * 100:.1f}%")
        if rep.status in ("completed", "failed", "cancelled"):
            break

t = threading.Thread(target=monitor, daemon=True)
t.start()
result = nt.run([output], registry=reg)
t.join()
```

Calling `reg.cancel()` aborts the run cleanly across all local threads and worker daemons without committing partial
outputs (`nt.run` raises `RuntimeError`). In async code, cancelling the task returned by `nt.run_async(...)` invokes
`reg.cancel()` automatically and waits for clean teardown.
