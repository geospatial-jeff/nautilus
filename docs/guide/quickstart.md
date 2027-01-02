# Quickstart

## Install

Prebuilt Python 3.14 wheels for Linux (`x86_64`, `aarch64`) and macOS 12+ (`arm64`) are published on
[GitHub Releases](https://github.com/geospatial-jeff/nautilus/releases):

```bash
pip install "nautilus @ https://github.com/geospatial-jeff/nautilus/releases/download/v0.2.0/nautilus-0.2.0-cp314-cp314-manylinux_2_28_x86_64.whl"
```

To build from source (requires Rust 1.101+ and [uv](https://docs.astral.sh/uv/)):

```bash
uv venv --python '>=3.14' && uv sync
export PYO3_PYTHON=$PWD/.venv/bin/python; unset CONDA_PREFIX
uv run maturin develop --release
```

## First pipeline

Every Nautilus query starts with a reader (`read_parquet`, `read_zarr`, or `read_geotiff`), chains lazy
transformations and aggregations, and finishes with `collect()` or a writer (`write_parquet`, `write_zarr`,
`write_geotiff`).

```python
import nautilus as nt
import pyarrow as pa
import pyarrow.parquet as pq
from nautilus import col

pq.write_table(
    pa.table({"station": [1, 1, 2, 3, 1, 2], "temperature": [12.0, 15.0, 21.0, 9.5, 18.0, 23.0]}),
    "sample.parquet",
)

temp = col("temperature")
result = (
    nt.read_parquet("sample.parquet")               # (1)!
    .filter(temp > 10.0)                            # (2)!
    .group_by("station")                            # (3)!
    .agg(mean=temp.mean(), count=temp.count())      # (4)!
    .collect()                                      # (5)!
)
for row in result.sort_by("station").to_pylist():
    print(row)
```

1. Lazy reader — accepts a file, directory, glob, list of paths, or `s3://` URI.
2. Row filter evaluated in compiled Rust.
3. Group by integer, string, date/timestamp, coordinate, raster, or composite keys.
4. Compute streaming reductions without loading the dataset into memory.
5. Execute and return a `pyarrow.Table`.

```text
{'station': 1, 'mean': 15.0, 'count': 3}
{'station': 2, 'mean': 22.0, 'count': 2}
```

## Writing to disk or S3

Call `.write_parquet(path).run(...)` (or `.write_zarr(...)`, `.write_geotiff(...)`) for a single output, or pass
multiple outputs to `nt.run([...])` to share one scan. Outputs commit atomically and never overwrite an existing path:

```python
means = nt.read_parquet("sample.parquet").group_by("station").agg(mean=col("temperature").mean())
report = means.write_parquet("station_means.parquet").run().telemetry

print("rows in:", report.summary.total_rows_in, "rows out:", report.summary.total_rows_out)
```

```text
rows in: 6 rows out: 3
```

See [Formats & I/O](../formats/index.md) for dedicated guides on [Parquet](../formats/parquet.md),
[Zarr v3](../formats/zarr.md), and [GeoTIFF & COG](../formats/geotiff.md).

## Inspecting a plan before running

`.explain(...)` reads file headers only and prints the physical stages, split count, key layout, and estimated peak
memory without reading any data:

```python
print(means.write_parquet("station_means_plan.parquet").explain(threads=4, memory="2GB"))
```
<!-- the numbers differ from run to run -->
```text
read Files(sample.parquet: 1 files, 1 row groups)
  columns   station, temperature
  parts     1 split, each of 1 item and at most 1 block
  requests  none; at most 0.1 MB from local files
  order     item after item
stages on 4 threads
  scan      4 instances: decode, filter, compute, fold small state
  state     1 instance: fold what the scan sends, or merge what it folded
  encode    4 instances: compress
  sink      1 instance: write, and make an output visible at the end
output station_means_plan.parquet
  key       station: an array indexed by value, from 1 to 3
  compute   mean: mean of temperature, as float64
  state     held by the scan: 0.1 MB a group for 5 copies, one per instance and a merged one
            at most 0.1 MB open; 0 of 1 close before the end
memory at least 113 MB of the limit of 2000 MB
  process   100 MB now
  buffers   13 MB for decoders and encoders
  requests  0 MB for 0 open at a time
  state     0.1 MB open at once, when split 1 of 1 is read (station_means_plan.parquet 0.1 MB)
  split     0.1 MB for that split
```

## Scaling threads, memory, and workers

Every terminal (`collect`, `run`, `nt.run`, `nt.run_async`) takes the same execution options — no code changes and no
`if __name__ == "__main__":` guard:

=== "Local"

    ```python
    means.collect(threads=4, memory="2GB")
    ```

=== "Distributed"

    ```py
    means.collect(
        memory="2GB",
        daemons=["worker-0:9000", "worker-1:9000"],
    )
    ```

Defaults: all available CPUs and 50% of host RAM (or Linux container cgroup limit).

## Next steps

- [Transformations & expressions](expressions.md) — filtering, projections, math, nulls, and conditionals
- [Aggregations & grouping](aggregations.md) — grouping keys, reductions, `HAVING`, and PyArrow interop
- [Formats & I/O](../formats/index.md) — reading and writing Parquet, Zarr v3, and GeoTIFF
- [Distributed clusters](../deploy/cluster.md) — running across `nautilus worker` daemons and Kubernetes
