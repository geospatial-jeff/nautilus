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
| `read_parquet(path)` | The rows of one or more Parquet files, directories (including nested Hive partitions), or glob patterns (`*`, `**`, `?`, `[abc]`), on this machine or in S3 (`s3://bucket/prefix`). Accepts a single path/glob or a list of paths; differing file schemas are unioned by column name with nulls for missing optional columns. |
| `read_zarr(path, missing=None)` | The cells of the largest arrays of a Zarr v3 group (including `sharding_indexed` arrays), with its 1-D coordinates loaded in parallel. `missing` is a stored number that means a missing cell, beside the one that the file declares. |
| `read_geotiff(source, window=None)` | The pixels of GeoTIFFs that show the same ground, a row per item and pixel. `window` is an optional `Window(row, column, height, width)` in pixels of the finest band (defaulting to the full image extent), and a coarser band is repeated onto that grid. Arbitrary non-block-aligned windows are supported for tables, Zarr, and GeoTIFF outputs. |

The `source` of `read_geotiff` says which images there are. Write an `ImageSource`, a class with two methods:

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
| `.group_by(*keys, drop_nulls=True).agg(name=…)` | Grouped `sum`/`count`/`mean`/`var`/`std`/`min`/`max`/`any`/`all` per key, or global 0-key `.group_by().agg(…)`. Each keyword names an output column, e.g. `.group_by("lat").agg(mean=col("temp").mean(), sd=col("temp").std())`. `col("temp").count()` is `COUNT(col)` — non-missing values of that column; `nt.count()` is `COUNT(*)`. `drop_nulls=False` keeps missing keys as their own `null` group. `.cast("uint16")` on an aggregate sets its type. Post-aggregation `.filter(...)` (`HAVING`) and `.select(...)` are supported on both tables and Zarr arrays. |
| `.count_by(key, count_col="count")` | Rows per key: short for `.group_by(key).agg(count=nt.count())`. |

There is no `map`, `flat_map`, `apply`, `map_async`, `tokenize` or `explode`: the first four take a Python
function, and the last two need text manipulation or list cells (strings, dates, and timestamps are supported as
grouping keys and ungrouped pass-through columns, not inside per-cell expressions). The Python engine on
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

`col("name")` is a value per cell, `nt.lit(value)` wraps a scalar literal, and operators make others from them.
Mixed numeric types promote automatically when lossless (e.g. `int16 + int64 -> int64`, `uint8 * 0.5 -> float64`,
`float32 + float64 -> float64`); incompatible pairs such as `uint64 + int64` require an explicit `.cast(...)`.

| Expression | What it gives |
|---|---|
| `a + b`, `a - b`, `a * b`, `a % b` | Promoted numeric type of the operands. Integers wrap around as in numpy. |
| `a / b`, `a ** b` | Promoted float type (`float32` if both are `float32`, otherwise `float64`). |
| `-a`, `a.abs()` | Negation and absolute value (same numeric type). |
| `a.sqrt()`, `a.log()` | Square root and natural logarithm (`float32` for `float32`, otherwise `float64`). |
| `==`, `!=`, `<`, `<=`, `>`, `>=`, `a.between(lo, hi)` | A bool. An integer column can also be compared with a float literal such as `0.5`. |
| `a & b`, `a \| b`, `~a` | A bool, from bools. Put each comparison in parentheses: `(col("a") > 0) & (col("b") < 5)`. |
| `a.is_null()`, `a.is_not_null()`, `a.fill_null(v)` | Null predicates (bool) and null replacement. |
| `nt.when(cond).then(a).otherwise(b)` | Conditional expression (missing `cond` selects `otherwise`). |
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

| Key | Example | Notes |
|---|---|---|
| No keys (global aggregation) | `.group_by().agg(…)` | One summary row for the whole dataset |
| Narrow-range integer column (≤ 4,194,304 span) | `"station"` | Uses a fast flat-array state when single key with `drop_nulls=True` |
| Arbitrary-range integers, computed integers, strings (`Utf8`/`LargeUtf8`), `Date32`/`Date64`/`Timestamp` | `"city"`, `"acct_id"`, `"day"` | Uses a hash table, alone or in multi-column composite keys (`group_by("city", "day")`), and with `drop_nulls=False` |
| A column of the items of images, of any type | `"month"` | Constant within a split; any number beside the rows above or below |
| The coordinate along which a Zarr array is read, if it has one value per chunk | `"time"` | Constant within a split |
| All other dimensions of the cells | `"y", "x"` | One value per cell, for `.write_zarr` or `.write_geotiff` |
| Another coordinate of a Zarr group or a raster | `"latitude"`, `field=nt.raster(fields)` | Works alone or combined in multi-column keys |

String, date, and timestamp columns can be used as grouping keys and carried through ungrouped projections,
but cannot appear inside numeric expressions. Columns of items, coordinates, dimensions, and rasters can be
keys or ungrouped output columns.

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

There is no `.union`. `read_parquet` accepts a directory (including nested Hive-partitioned subdirectories),
a glob pattern (`data/**/*.parquet`), or a list of paths and reads them as one table — every row from all
files, duplicates kept, like SQL `UNION ALL`. Files with differing columns are unioned by column name with
nulls for missing optional columns; a type conflict on the same column name raises `NotImplementedError`.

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
| `.run()` | The same, with the report beside the rows: returns a `RunResult`, whose `.to_table()` gives the rows and whose `.telemetry` is the `RunReport`. |
| `nt.run([outputs], threads=None, memory=None, telemetry=None, registry=None, daemons=None)` | Synchronous: compute all outputs in one pass over their input and return a `RunResult`, which has the report and no rows. `threads` is one per core if left out. `memory` is a limit on the whole process, such as `"2GB"`, and half of the machine's (or Linux container's cgroup) memory if left out. `daemons` divides the run among this process and [worker daemons](deployment.md#several-machines), such as `[("worker-0", 9000)]`; `threads` and `memory` are then those of this process. |
| `await .run_async()`, `await nt.run_async([outputs])` | The same in a program with an event loop, which stays free during the run. Cancelling the task ends the run. |
| `.write_parquet(path)` | An output for `nt.run`: one Parquet file (`s3://bucket/key.parquet` or local path) with the rows of the dataset (grouped or ungrouped). |
| `.write_zarr(path, shard_shape=None)` | An output for `nt.run`: a Zarr v3 group (`s3://bucket/prefix.zarr` or local path) with an array per output column, preserved 1-D coordinate arrays, CF/GeoZarr CRS & affine transform attributes (`proj:code`, `geo:transform`), inline consolidated metadata, and optional Zarr v3 `sharding_indexed` sharding via `shard_shape`. |
| `.write_geotiff(path)` | An output for `nt.run`: a Cloud-Optimized GeoTIFF (`s3://bucket/out.tif` or local path) with a front-loaded IFD, Deflate-compressed tiles, and preserved CRS/affine geotransform tags, for a single- or multi-band 2-D array of uniform data type. |
| `nt.explain([outputs])` | What a run would do, as text, without running it. Takes `threads`, `memory` and `daemons` of `nt.run`. |
| `nt.plan([outputs])` | The plan document as a dict, for a program to inspect, store or compare. It says what you asked for and not how the engine would do it, and opens no file. |

Ungrouped pipelines (`filter`/`select`/`with_column`/`drop`/`rename`), `.group_by(…).agg(…)` (including
0-key global aggregations), and post-aggregation `.filter(…)` / `.select(…)` can all be collected or written.
All outputs of a run must read the same input. An output that exists already is refused and not replaced.

There is no whole-dataset `count`, `sort`, or `limit` combinator. Get the rows with `.collect()`, then count,
sort, or slice the `pyarrow.Table`.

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
