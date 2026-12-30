# Getting started

From install to a running pipeline.

## Install

Each release has wheels for Python 3.14 on Linux (x86-64 and ARM) and on macOS 12 or later (Apple chips), which need no
compiler. Take the address of the one for your system from the
[releases page](https://github.com/geospatial-jeff/nautilus/releases):

```bash
pip install "nautilus @ https://github.com/geospatial-jeff/nautilus/releases/download/v0.2.0/nautilus-0.2.0-cp314-cp314-manylinux_2_28_x86_64.whl"
```

Until version 0.2.0 is released, and for other systems, build it. In a checkout of the repository, with Rust 1.101 or
later and [uv](https://docs.astral.sh/uv/), on macOS or Linux:

```bash
uv venv --python '>=3.14' && uv sync
export PYO3_PYTHON=$PWD/.venv/bin/python; unset CONDA_PREFIX
uv run maturin develop --release
```

This compiles the engine and installs it in `.venv`; `uv run python` starts a Python that has it.

## Average some temperatures

Write a small table to a file, read it, average the temperatures of each station:

```python
import nautilus as nt
import pyarrow as pa
import pyarrow.parquet as pq
from nautilus import col

readings = {"station": [1, 1, 2, 3, 1, 2], "temperature": [12.0, 15.0, 21.0, 9.5, 18.0, 23.0]}
pq.write_table(pa.table(readings), "readings.parquet")

temperature = col("temperature")
result = (
    nt.read_parquet("readings.parquet")                    # (1)!
    .group_by("station")                                   # (2)!
    .agg(mean=temperature.mean(), n=temperature.count())   # (3)!
    .collect()                                             # (4)!
)
for row in result.to_pylist():
    print(row)
```

1.  Start a dataset from a Parquet file. The engine reads files, not tables in memory.
2.  Group by `station`. A key column of a table holds integers; text has to be numbered first.
3.  One column per aggregate — many rows in, one out per station.
4.  Run it. Nothing executes until a terminal like `.collect()`, which returns a `pyarrow.Table`.

```text
{'station': 1, 'mean': 15.0, 'n': 3}
{'station': 2, 'mean': 22.0, 'n': 2}
{'station': 3, 'mean': 9.5, 'n': 1}
```

Three things worth noticing:

- **It streams.** The data flows through in columnar chunks of rows, never gathered into one table in the
  middle. Memory depends on the groups, not on the size of the input, and has a limit: `memory="2GB"`, or
  half of the machine's memory if you set none. A pipeline that cannot stay inside it is refused at the start.
- **It's lazy.** `read_parquet(...).group_by(...).agg(...)` only describes the pipeline. Nothing runs until
  a terminal — `.collect()` here, or `nt.run([...])` — asks for a result.
- **Keys converge.** Each thread adds up the rows it reads, and the partial sums are merged by key, so every
  row of station 1 ends up in one group. You get the same answer on one thread or many; only the last digits
  of a sum of floats can differ, because the order of adding does.

## Scale out

The same pipeline runs on more or fewer threads by passing `threads` — the rest is unchanged:

=== "One thread"

    ```python
    stations = nt.read_parquet("readings.parquet").group_by("station")
    stations.agg(mean=col("temperature").mean()).collect(threads=1)
    ```

=== "Four threads"

    ```python
    stations = nt.read_parquet("readings.parquet").group_by("station")
    stations.agg(mean=col("temperature").mean()).collect(threads=4)
    ```

Without `threads` there is one per core. All threads belong to one process and share its memory, so a script
needs no `if __name__ == "__main__":`.

The cores of other machines are one more argument. Start a worker daemon on each machine with `nautilus worker`,
and name the daemons in `daemons`:

```
stations.agg(mean=col("temperature").mean()).collect(daemons=[("worker-0", 9000), ("worker-1", 9000)])
```

The run is then divided among your process and the daemons, each reads a share of the input, and the result is
the same. [Deployment](deployment.md) says what the machines of such a run need, and how to run nautilus in a
container or on Kubernetes.

## See what it did

Every run records telemetry. `nt.run` returns it with the result, and a few lines print where the time went:

```python
stations = nt.read_parquet("readings.parquet").group_by("station")
means = stations.agg(mean=col("temperature").mean())
report = nt.run([means.write_parquet("means.parquet")]).telemetry

s = report.summary
print(f"summary   rows_in={s.total_rows_in} rows_out={s.total_rows_out} errors={s.total_errors}   wall {s.wall_micros}us")
print("stages in the order of the data")
print(" stage   instances  rows_in  busy_us")
for stage in s.per_stage:
    print(f" {stage.operator_id:7} {stage.num_subtasks:9} {stage.rows_in_total:8} {stage.busy_micros_total:8}")
```

<!-- the numbers differ from run to run -->

```text
summary   rows_in=6 rows_out=3 errors=0   wall 767us
stages in the order of the data
 stage   instances  rows_in  busy_us
 scan           12        6       37
 state           1        3       18
 encode         12        3       19
 sink            1        3      310
```

The `sink` did most of the work: creating a file takes longer than averaging six rows. The `scan` turned 6 rows
into 3 partial results, one per station. With a million rows the scan does most of the work, because it decodes the
input and adds it up. Reading telemetry like this is how you tune a pipeline; the
[telemetry reference](telemetry-reference.md) lists every metric.

From the command line, `nautilus run jobs:means --show markdown` runs the function `means` of `jobs.py` and prints
a digest of all of this; the [CLI reference](cli-reference.md) has every command. In Python the digest is
`report.to_markdown()`, which is meant for a coding agent, and `report.to_json()` is the full report, with the
meaning of every metric in it. For the rows and the report of one run call `means.run()` in place of
`means.collect()`. An output never replaces a file, so delete `means.parquet` before you run this again.

## Next

- [Examples](examples.md) — aggregations, reshaping, satellite images, joining results, threads.
- [Concepts](design.md) — design.
- [DSL reference](dsl-reference.md) — every verb.
- [Performance](performance.md) — benchmark numbers and how to run them.
