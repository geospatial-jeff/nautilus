<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/nautilus-lockup-dark.svg">
    <img src="docs/nautilus-lockup.svg" alt="Nautilus" width="506">
  </picture>
</p>

<p align="center">
  <a href="https://geospatial-jeff.github.io/nautilus/"><strong>Documentation</strong></a>
</p>

nautilus computes over large arrays and tables on all cores of one machine or of several, inside a memory limit that
you set. You describe the computation in Python. A compiled engine plans it, reads and computes on threads that share
memory, and returns when the result is complete. No Python code runs in between.

This finds, for a stack of satellite images, the largest vegetation index of every pixel and month, and the mean per
field and week. Both results come from one pass over the images:

```python
import nautilus as nt
from nautilus import col

scenes = nt.Sentinel2(["S2B_14TPL_20230517_0_L2A", "S2A_14TPL_20230601_0_L2A"], bands=["red", "nir"])
images = nt.read_geotiff(scenes, window=nt.Window(4096, 4096, 6144, 6144))
red, nir = col("red").cast("float32"), col("nir").cast("float32")
ndvi = images.select(
    "month", "iso_week", "y", "x",
    ndvi=(nir - red) / (nir + red),
    field=nt.raster(fields, missing=0),    # an array of integers in the shape of the window
)
monthly = ndvi.group_by("month", "y", "x").agg(greenest=col("ndvi").max())
weekly = ndvi.group_by("iso_week", "field").agg(mean=col("ndvi").mean(), pixels=col("ndvi").count())
nt.run([monthly.write_zarr("monthly.zarr"), weekly.write_parquet("weekly.parquet")], memory="2GB")
```

`Sentinel2` knows where the public archive has the images. For another archive you write a class with two methods that
says where its images are: [how to](docs/examples.md#read-images-of-another-archive).

Tables and arrays are described in the same way, and a small result can come back as a `pyarrow.Table`:

```python
nt.read_parquet("measurements/").group_by("key").agg(total=col("value").sum(), rows=nt.count()).collect()
nt.read_zarr("weather.zarr").group_by("latitude").agg(mean=col("temperature").mean()).collect()
```

## CLI

`nautilus run` takes a built-in example, which `nautilus examples` lists, or a function of yours, as
`module:function`, that returns a dataset or a list of outputs. With this as `jobs.py`:

```python
def totals():
    return nt.read_parquet("measurements/").group_by("key").agg(total=col("value").sum(), rows=nt.count())
```

```bash
nautilus run jobs:totals                    # run it; prints its first rows and a telemetry summary
nautilus run jobs:totals --threads 4 --memory 2GB
nautilus run jobs:totals --show markdown    # the telemetry digest formatted for an AI agent
nautilus run jobs:totals --save report.json
nautilus explain jobs:totals                # what a run would do, without running it
nautilus dashboard jobs:totals --open       # watch the run in a browser
nautilus bench jobs:totals                  # its throughput: the median of repeated runs, with their spread
nautilus catalog                            # every metric nautilus records, with its meaning

# Print a ready-to-paste prompt for an AI coding agent: your task plus the run's
# telemetry, what each metric means, and the relevant source files.
nautilus task "make this pipeline faster" --on jobs:totals
```

Full command reference: [`docs/cli-reference.md`](docs/cli-reference.md).

## Running on several machines

A run is one process unless you name worker daemons. Then it is divided among your process and them: each reads and
computes a share of the input, and your process writes the outputs.

```bash
# on each machine: a daemon that waits for runs, under the name at which the other daemons reach it
nautilus worker --listen 0.0.0.0:9000 --advertise worker-0
# where the outputs are to be written: the same pipeline, divided among this process and the daemons
nautilus run jobs:totals --daemons worker-0:9000,worker-1:9000
```

In Python the daemons are an argument: `nt.run(outputs, daemons=[("worker-0", 9000), ("worker-1", 9000)])`. Every
machine must find the inputs under the same path or address, and all need the same secret in
`NAUTILUS_CLUSTER_SECRET`, without which a daemon listens only on its own machine.
[`docs/deployment.md`](docs/deployment.md) has the rest.

## Running in a container

The `Dockerfile` builds an image with the engine and the `nautilus` command, and `docker-compose.yml` runs a job with it
on three containers, two worker daemons and the process that calls them. The job makes its own input:

```bash
docker compose up --build      # builds the image, starts the daemons, runs the job, leaves its report in .compose-out/
```

[`docs/deployment.md`](docs/deployment.md) says how to run your own pipeline in it and on Kubernetes.

## Status

A prototype, being built. **This is all that a computation can consist of today:**

| Step | What there is |
|---|---|
| Read | `read_geotiff`, `read_zarr` (format 3), `read_parquet` |
| Per cell | `filter` and `select` with `+ - * /`, comparisons, `& \| ~`, `is_in`, `cast` |
| Per group | `group_by(...).agg(...)` with `sum`, `count`, `min`, `max`, `mean` |
| Key | a column of the table of scenes, a dimension, a raster of labels, or one integer column whose values span at most 4,194,304 |
| Result | `write_zarr`, `write_parquet` or `collect`, each only after `group_by(...).agg(...)` |

There are no joins, no sorts and no functions of your own. A plan that cannot run raises an error before any data is
read, and `nt.explain(outputs)` shows what the engine would do with one that can. The
[DSL reference](docs/dsl-reference.md) has every verb and its rules.

On an Apple M2 Pro the three jobs are faster than the short programs a user could write instead, such as DuckDB or a
numpy loop. What a second machine adds has not been measured. [`benchmarks/targets/`](benchmarks/targets/README.md) has
the jobs and the programs, and [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) the figures and what is built next.
[`DESIGN.md`](DESIGN.md) says why the engine is built the way it is. The earlier engine, written in Python, is on the
branch `main`, and the published documentation describes that one until this branch is merged.

## Build and test

You need Rust 1.101 or later, [uv](https://docs.astral.sh/uv/), and macOS or Linux. So far the engine has only been
run on macOS.

```sh
uv venv --python '>=3.14' && uv sync                # Python and the tools, in .venv
export PYO3_PYTHON=$PWD/.venv/bin/python; unset CONDA_PREFIX    # maturin refuses to run beside an active conda

uv run maturin develop --release                    # builds the engine into src/nautilus/
uv run pytest -q                                    # tests of the Python side, through the engine
cargo test --manifest-path native/Cargo.toml        # tests of the engine
```

Build again after every change in `native/`, and after `uv sync`, which removes the engine from the environment. Changes
in `src/nautilus/` need no build. CI also runs the formatters, clippy and mypy, as
[`ci.yml`](.github/workflows/ci.yml) lists them.

To read the documentation of this branch, serve it at <http://127.0.0.1:8000/nautilus/>:

```sh
uv run --group docs mkdocs serve
```
