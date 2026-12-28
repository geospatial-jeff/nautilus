<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/nautilus-lockup-dark.svg">
    <img src="docs/nautilus-lockup.svg" alt="Nautilus" width="506">
  </picture>
</p>

nautilus computes over large arrays and tables on all cores of one machine, inside a memory limit that you set. You
describe the computation in Python. A compiled engine plans it, reads and computes on threads that share memory, and
returns when the result is complete. No Python code runs in between.

```python
import nautilus as nt
from nautilus import col

value = col("value")
totals = nt.read_parquet("measurements/").group_by("key").agg(total=value.sum(), n=value.count())
table = totals.collect(memory="2GB")    # a pyarrow.Table with key, total and n
```

## Status

A prototype, being built. **This is all that Python can ask for today:** read Parquet files, group by one integer key
whose values lie in a narrow range, aggregate columns with `sum`, `count`, `min`, `max` and `mean`, and collect the
result or write it to a Parquet file. Anything else raises an error that names what is missing.

The engine also computes the mean of a Zarr array along an axis, and monthly and weekly NDVI from Cloud-Optimized
GeoTIFFs over HTTP. Those two plans are still written by hand inside the engine, and only the benchmarks run them.

On an Apple M2 Pro the three jobs are faster than the short programs a user could write instead, such as DuckDB or a
numpy loop. [`benchmarks/targets/`](benchmarks/targets/README.md) has the jobs and the programs, and
[`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) the figures and what is built next. [`DESIGN.md`](DESIGN.md) says
why the engine is built the way it is. The earlier engine, written in Python, is on the branch `main`.

## Build and test

You need Rust 1.101 or later, [uv](https://docs.astral.sh/uv/), and macOS or Linux.

```sh
uv venv --python '>=3.14' && uv sync                # Python and the tools, in .venv
export PYO3_PYTHON=$PWD/.venv/bin/python; unset CONDA_PREFIX    # maturin refuses to run beside an active conda

uv run maturin develop --release                    # builds the engine into src/nautilus/
uv run pytest -q                                    # tests of the Python side, through the engine
cargo test --manifest-path native/Cargo.toml        # tests of the engine
```

Build again after every change in `native/`; changes in `src/nautilus/` need no build. CI also runs the formatters,
clippy and mypy, as [`ci.yml`](.github/workflows/ci.yml) lists them.
