# DSL reference (`nautilus`)

The fluent `Dataset` DSL is the readable way to describe a computation. A `Dataset` is an **immutable**
description of a table with one row per cell: every combinator returns a *new* `Dataset` that adds one verb,
so a dataset value is reusable and side-effect-free. You start one with `read_parquet(...)`, `read_zarr(...)`
or `read_geotiff(...)`, extend it with combinators, and execute it with a terminal (`run` / `collect`). It
produces a [plan document](glossary.md) and nothing more — no file is opened until you call a terminal, so
building a dataset never starts the engine.

```python
import nautilus as nt
from nautilus import col

result = nt.read_parquet("readings.parquet").group_by("station").agg(mean=col("temperature").mean()).collect()
# [{'station': 1, 'mean': 15.0}, {'station': 2, 'mean': 30.0}, {'station': 3, 'mean': 19.0}]
```

This page is the readable overview — what each combinator does and when to reach for it. For exact
signatures and types, see the [API reference](api.md).

## Starting a dataset

| Function | What it does |
|---|---|
| `read_parquet(path)` | The rows of a Parquet file, or of all `*.parquet` files of a folder, on this machine or in an S3 bucket (`s3://bucket/folder`). |
| `read_zarr(path, missing=None)` | The cells of the largest arrays of a Zarr group (format 3), with its coordinates. `missing` is a stored number that means a missing cell, beside the one that the file declares. |
| `read_geotiff(source, window=…)` | The pixels of GeoTIFFs that show the same ground, a row per item and pixel. `window` is a `Window(row, column, height, width)` in pixels of the finest band, and a coarser band is repeated onto that grid. |

The `source` of `read_geotiff` says which images there are. `Sentinel2(scenes, bands)` is one: it finds the scenes of the
public archive by their names. For any other images, write an `ImageSource`, a class with two methods:

| Method | What it returns |
|---|---|
| `items()` | A `pyarrow.Table` with a row per item, such as a scene. It holds the addresses of the images, and what is known of the item, such as its month, which can be a key. |
| `bands()` | The columns of pixels by name, each a `Band(image, sample=1, missing=None, scale=1.0, offset=0.0)`. `image` is the column with the addresses, `sample` the place in a file that holds several bands, and `missing` a stored number that means a missing pixel, beside the one that the file declares. The column is `stored * scale + offset`. |

[Read images of another archive](examples.md#read-images-of-another-archive) has two of them.

The engine reads files only. To compute over a `pyarrow` table, write it with `pyarrow.parquet.write_table`
first.

## Combinators

Each returns a new `Dataset`. They take [expressions](#expressions) and not Python functions, because no
Python code runs between the start of a run and its result.

| Method | What it adds |
|---|---|
| `.filter(condition)` | Keep rows where `condition` is true. A row where it is missing is dropped. |
| `.select(*names, **columns)` | Replace all columns: keep those in `names`, and add each `name=expression`. |
| `.select(name=nt.raster(array, missing=None))` | Add a column with the label that a 2-D array of integers has at each cell's place, such as the number of a field. It can only be a key. `missing` is the label of cells that belong to no group, and so do the cells that a numpy masked array masks. |
| `.drop(*names)` | Remove these columns and keep the others. |
| `.rename({old: new})` | Rename columns and keep the others. |
| `.with_column(name, value)` | Add a column, or replace the one of this name, and keep the others. `value` is an expression or an `nt.raster`. |
| `.group_by(*keys).agg(name=…)` | Grouped `sum`/`count`/`mean`/`min`/`max` per key. Each keyword names an output column, e.g. `.group_by("lat").agg(mean=col("temp").mean(), hi=col("temp").max())`. `col("temp").count()` is `COUNT(col)` — the values of that column that are not missing; `nt.count()` is the separate `COUNT(*)`, rows per key. Rows with a missing key are left out. `.cast("uint16")` on an aggregate sets its type. |
| `.count_by(key, count_col="count")` | Rows per key: short for `.group_by(key).agg(count=nt.count())`. |

There is no `map`, `flat_map`, `apply`, `map_async`, `tokenize` or `explode`: the first four take a Python
function, and the last two need text or lists in a cell, which holds a number or a bool. The Python engine on
the branch `main` has them.

A name that is absent from the data raises at the verb if the verb before it says which columns there are, as
`.select` and `read_geotiff` do. Otherwise it raises when the dataset runs, once the headers of the files have been
read and before any data is.

`.drop`, `.rename` and `.with_column` become the `.select` of the columns that later verbs use, so a message about a
file that lacks one of these begins with `select`. If only the files say which columns there are, two mistakes are not
noticed: `.drop` of a column that they do not have, and `.rename` to a name that they do have, whose column is replaced.

```python
warm = nt.read_parquet("readings.parquet").rename({"station": "site"}).with_column("f", col("temperature") * 1.8 + 32)
warm.drop("temperature").group_by("site").agg(warmest=col("f").max()).collect()
# [{'site': 1, 'warmest': 68.0}, {'site': 2, 'warmest': 86.0}, {'site': 3, 'warmest': 75.2}]
```

### Expressions

`col("name")` is a value per cell, and operators make others from it. Two columns must have the same type;
nothing is converted unless you say so with `.cast`.

| Expression | What it gives |
|---|---|
| `a + b`, `a - b`, `a * b` | The type of the operands. A number takes the type of the column, so `col("n") * 0.5` needs a float column. Integers wrap around as in numpy. |
| `a / b` | The type of the operands for floats, float64 for integers. |
| `==`, `!=`, `<`, `<=`, `>`, `>=` | A bool. An integer column can also be compared with a number such as `0.5`. |
| `a & b`, `a \| b`, `~a` | A bool, from bools. Put each comparison in parentheses: `(col("a") > 0) & (col("b") < 5)`. |
| `.is_in([4, 5, 6])` | Whether the value is one of these numbers. |
| `.cast("float32")` | The value in another type, named and converted as in numpy. |

The result is missing where an operand is, except that false `&` missing is false and true `|` missing is
true. NaN is a value and not a missing one.

```python
rows = nt.read_parquet("readings.parquet").filter(col("temperature") > 12)
fahrenheit = rows.select("station", warm=col("temperature") * 1.8 + 32)
fahrenheit.group_by("station").agg(warmest=col("warm").max(), rows=nt.count()).collect()
# [{'station': 1, 'warmest': 68.0, 'rows': 1}, {'station': 2, 'warmest': 86.0, 'rows': 1},
#  {'station': 3, 'warmest': 75.2, 'rows': 2}]
```

### Which keys work

What a key can be depends on where its value changes. A key that cannot be used raises
`NotImplementedError` before any data is read.

| Key | Example | How many |
|---|---|---|
| A column of the items of images, of any type | `"month"` | any number, beside one of the rows below |
| The coordinate along which a Zarr array is read, if it has one value per chunk | `"time"` | one, beside one of the rows below |
| All other dimensions of the cells | `"y", "x"` | together; the result has one value per cell, for `.write_zarr` |
| Another coordinate of a Zarr group | `"latitude"` | one |
| A raster | `field=nt.raster(fields)` | one |
| An integer column, read or computed | `"station"` | one |

An integer column can have any number of different values. What does not fit into the memory limit is written to a
temporary file during the run; the argument `spill` of `nautilus.run` names the folder. Write such a result with
`.write_parquet`, because `.collect()` returns all of it in memory. Columns of the items, coordinates, dimensions and rasters can be keys and nothing else: they cannot stand in an expression.

## Joining

The native engine has no join. Collect both sides and join the `pyarrow` tables:

```python
import pyarrow as pa

means = nt.read_parquet("readings.parquet").group_by("station").agg(mean=col("temperature").mean())
stations = pa.table({"station": [1, 2], "name": ["Oslo", "Rome"]})

joined = means.collect().join(stations, keys="station", join_type="inner")
# [{'station': 1, 'mean': 15.0, 'name': 'Oslo'}, {'station': 2, 'mean': 30.0, 'name': 'Rome'}]
unmatched_kept = means.collect().join(stations, keys="station", join_type="left outer")
# [{'station': 1, 'mean': 15.0, 'name': 'Oslo'}, {'station': 2, 'mean': 30.0, 'name': 'Rome'},
#  {'station': 3, 'mean': 19.0, 'name': None}]
```

To give every pixel the number of its field, no join is needed: a raster of labels does it ([an example](examples.md)). `.join` is part of the Python engine on the branch `main`.

## Union

There is no `.union`. A folder of Parquet files is read as one table — every row from all files, duplicates
kept, like SQL `UNION ALL`. The files must have the same columns, in the same order and of the same types; a
mismatch raises when the dataset runs, not when you build it.

```python
import pathlib
import pyarrow.parquet as pq

pathlib.Path("events").mkdir()
pq.write_table(pa.table({"user": [1, 2]}), "events/clicks.parquet")
pq.write_table(pa.table({"user": [2, 2]}), "events/views.parquet")

all_events = nt.read_parquet("events").group_by("user").agg(n=nt.count()).collect()
# [{'user': 1, 'n': 1}, {'user': 2, 'n': 3}]
```

## Terminals

| Method | What it does |
|---|---|
| `.collect()` | Run and return the rows as a `pyarrow.Table`; `.to_pylist()` on it gives `{column: value}` dicts. Takes the options of `nt.run`. |
| `.run()` | The same, with the report beside the rows: returns a `RunResult`, whose `.to_table()` gives the rows and whose `.telemetry` is the [report](telemetry-reference.md). |
| `nt.run([outputs], threads=None, memory=None, telemetry=None, sink=None, registry=None, daemons=None)` | Synchronous: compute all outputs in one pass over their input and return a `RunResult`, which has the report and no rows. `threads` is one per core if left out. `memory` is a limit on the whole process, such as `"2GB"`, and half of the machine's memory if left out. `daemons` divides the run among this process and [worker daemons](deployment.md#several-machines), such as `[("worker-0", 9000)]`; `threads` and `memory` are then those of this process. |
| `await .run_async()`, `await nt.run_async([outputs])` | The same in a program with an event loop, which stays free during the run. Cancelling the task ends the run. |
| `.write_parquet(path)` | An output for `nt.run`: one Parquet file with a row per group. |
| `.write_zarr(path)` | An output for `nt.run`: a Zarr group with an array per aggregate, for a result with one value per cell. |
| `nt.explain([outputs])` | What a run would do, as text, without running it. Takes `threads`, `memory` and `daemons` of `nt.run`. |
| `nt.plan([outputs])` | The plan document as a dict, for a program to inspect, store or compare. It says what you asked for and not how the engine would do it, and opens no file. |

Only the result of `.group_by(…).agg(…)` can be collected or written, and no verb can follow it. All outputs
of a run must read the same input. An output that exists already is refused and not replaced.

There is no whole-dataset `count`, `sort`, or `limit` combinator. Get the rows with `.collect()`, then count,
sort, or slice the `pyarrow.Table`.

## Testing a pipeline

`nautilus.testing` writes small inputs and compares results. It needs no numpy, `zarr` or `rasterio`.

| Function | What it does |
|---|---|
| `batch(**columns)` | A `pyarrow.RecordBatch` from a list per column. |
| `from_batches(path, *batches)` | Writes a Parquet file, a row group per batch, and returns its dataset. |
| `from_arrays(path, arrays, dimensions=…, coordinates=None, chunks=None, missing=None)` | The same for a Zarr group, from numpy arrays or anything else with the buffer protocol. |
| `from_images(folder, items, bands=…, missing=None)` | The same for images: `items` is the table that an `ImageSource` returns, with arrays in place of addresses. |
| `assert_same_values(actual, expected, rel_tol=1e-12)` | Fails, and says what differs, unless both hold the same rows in any order. `rel_tol` is for floats, whose last bits depend on the order in which threads add them. |
| `value_digest(rows)` | A digest of the rows that ignores their order, to store and compare later. |
| `multiset(result)` | The rows with how often each occurs, to see which ones differ. |
| `op_counter(report, operator_id, name)` | A counter of the telemetry, summed over all instances of a stage. |

```python
from nautilus.testing import assert_same_values, batch, from_batches


def mean_per_station(readings):
    return readings.group_by("station").agg(mean=col("temperature").mean())


made_up = from_batches("made_up.parquet", batch(station=[1, 1], temperature=[4.0, 6.0]), batch(station=[2], temperature=[9.0]))
assert_same_values(mean_per_station(made_up).run(), [batch(station=[2, 1], mean=[9.0, 5.0])])
```

## When to use what

- **`.collect()`** is the default for a result that fits in memory as a table, such as one row per station.
- **`nt.run([...])`** writes files. Use it for a value per pixel, and for several outputs from one scan.
- **`nt.explain([...])`** goes before a long run: it shows the order of reading, where the state of every
  `group_by` is held, and the memory that the run needs at least.

```python
print(nt.explain([means.write_parquet("means.parquet")], threads=4, memory="2GB"))
```
<!-- the numbers differ from run to run -->
```text
read Files(readings.parquet: 1 files, 1 row groups)
  columns   station, temperature
  parts     1 split, each of 1 item and at most 1 block
  requests  none; at most 0.1 MB from local files
  order     item after item
stages on 4 threads
  scan      4 instances: decode, filter, compute, fold small state
  state     1 instance: fold what the scan sends, or merge what it folded
  encode    4 instances: compress
  sink      1 instance: write, and make an output visible at the end
output means.parquet
  key       station: an array indexed by value, from 1 to 3
  compute   mean: mean of temperature, as float64
  state     held by the scan: 0.1 MB a group for 5 copies, one per instance and a merged one
            at most 0.1 MB open; 0 of 1 close before the end
memory at least 113 MB of the limit of 2000 MB
  process   100 MB now
  buffers   13 MB for decoders and encoders
  requests  0 MB for 0 open at a time
  state     0.1 MB open at once, when split 1 of 1 is read (means.parquet 0.1 MB)
  split     0.1 MB for that split
```
