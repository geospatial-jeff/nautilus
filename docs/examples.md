# Examples

Runnable snippets for common tasks. Nearly all write a small file and read it with `read_parquet`,
`read_zarr` or `read_cog`; swap in the path of your own files for real data.

## Transform, filter, reshape

Chain per-row operations — `select` keeps the columns you name and adds computed ones, and `filter` keeps
the rows you want. Both take expressions over columns, not Python functions. Only the result of a
`group_by` can be collected or written, so the chain ends in one.

```python
import nautilus as nt
import pyarrow as pa, pyarrow.parquet as pq
from nautilus import col

orders = pa.table({"item": [1, 2, 3], "qty": [2.0, 5.0, 1.0], "price": [3.0, 1.5, 3.0]})
pq.write_table(orders, "orders.parquet")

result = (
    nt.read_parquet("orders.parquet")
    .select("item", total=col("qty") * col("price"))
    .filter(col("total") > 4.0)
    .group_by("item")
    .agg(total=col("total").sum())
    .collect()
)
# [{'item': 1, 'total': 6.0}, {'item': 2, 'total': 7.5}]
```

`collect` returns a `pyarrow.Table`; the comments on this page show its rows as `.to_pylist()` gives them.

## Group and aggregate

`group_by(...).agg(...)` groups by one or more keys and reduces each group. Each keyword names an output
column as `col(input_column).function()`, where the function is one of `sum`, `count`, `mean`, `min`, or
`max`. A row with a null key is left out. A key of a table is a column of integers in a narrow range, so
the cities have numbers here.

```python
readings = pa.table({"city": [1, 1, 2, None], "temp": [10.0, 20.0, 30.0, 40.0]})
pq.write_table(readings, "cities.parquet")

temp = col("temp")
nt.read_parquet("cities.parquet").group_by("city").agg(avg=temp.mean(), n=temp.count()).collect()
# [{'city': 1, 'avg': 15.0, 'n': 2}, {'city': 2, 'avg': 30.0, 'n': 1}]
```

The cells of a Zarr array are rows too, and the names of its dimensions are columns. This is the mean per
latitude, over all times and longitudes:

```python
import numpy as np, zarr

group = zarr.open_group("temperature.zarr", mode="w")
group.create_array("latitude", data=np.array([50.0, 40.0]), dimension_names=("latitude",))
group.create_array(
    "temperature",
    data=np.array([[[1, 3], [5, 7]], [[3, 5], [7, 9]]], dtype="float32"),
    chunks=(1, 2, 2),
    dimension_names=("time", "latitude", "longitude"),
)

nt.read_zarr("temperature.zarr").group_by("latitude").agg(mean=col("temperature").mean()).collect()
# [{'latitude': 50.0, 'mean': 3.0}, {'latitude': 40.0, 'mean': 7.0}]
```

## Average NDVI over satellite scenes

[`examples/sentinel2_ndvi.py`](https://github.com/geospatial-jeff/nautilus/blob/main/examples/sentinel2_ndvi.py) is a
complete program: Sentinel-2 item ids in, the mean vegetation index (NDVI) of each scene out, read from the public
archive with `read_cog`. It looks up the addresses of the images in a STAC catalog before the run. In a checkout:

```bash
python examples/sentinel2_ndvi.py S2B_2VMJ_20260629_0_L2A            # all 121 million pixels
python examples/sentinel2_ndvi.py --window 4096 4096 2048 2048       # a part of the default scene
python examples/sentinel2_ndvi.py --write means.parquet --threads 4
```

## Join two streams

The native engine has no joins; the Python engine, on the branch `main`, does. A grouped result is usually
small, so collect it and join it with pyarrow. `join_type` decides which non-matching rows survive:
`"inner"` drops them, and `"left outer"` (pyarrow's default) keeps unmatched left rows with the right
columns null.

```python
pq.write_table(pa.table({"cust": [1, 1, 2], "amount": [6.0, 1.5, 3.0]}), "purchases.parquet")
customers = pa.table({"cust": [1, 3], "name": ["Ada", "Lin"]})

spent = nt.read_parquet("purchases.parquet").group_by("cust").agg(total=col("amount").sum()).collect()

spent.join(customers, "cust", join_type="inner")
# [{'cust': 1, 'total': 7.5, 'name': 'Ada'}]

spent.join(customers, "cust")   # also keep unmatched customers of `spent`
# [{'cust': 1, 'total': 7.5, 'name': 'Ada'}, {'cust': 2, 'total': 3.0, 'name': None}]
```

What the engine can attach to pixels while it runs is a raster of labels, such as the number of the field
that each pixel lies in. Here `scenes.parquet` has a row per satellite scene with its month, its week and
the paths of its three images, and `fields.npy` holds the field of each of their 1,024 x 1,024 pixels, 0
for none. One pass over the images gives the largest vegetation index (NDVI) per pixel and month, and the
mean per field and week. The output below is from scenes of random pixels, so the means are close to 0:

```python
images = nt.read_cog(
    pq.read_table("scenes.parquet"),
    bands=["red", "nir", "scl"],
    window=nt.Window(0, 0, 1024, 1024),
    align_to="red",   # scl has half the resolution of red and is repeated onto its grid
)
red, nir = col("red").cast("float32"), col("nir").cast("float32")
clear = images.filter(col("scl").is_in([4, 5, 6, 7, 11]))   # the classes that count as clear
ndvi = clear.select(
    "month", "week", "y", "x",
    ndvi=(nir - red) / (nir + red),
    field=nt.raster(np.load("fields.npy"), missing=0),
)
monthly = ndvi.group_by("month", "y", "x").agg(greenest=col("ndvi").max())
weekly = ndvi.group_by("week", "field").agg(mean=col("ndvi").mean(), pixels=col("ndvi").count())
nt.run([monthly.write_zarr("monthly.zarr"), weekly.write_parquet("weekly.parquet")])

print("months, rows, columns:", zarr.open_group("monthly.zarr")["greenest"].shape)
by_week = pq.read_table("weekly.parquet").sort_by([("week", "ascending"), ("field", "ascending")])
for row in by_week.slice(0, 2).to_pylist():
    print(row)
```

<!-- the numbers differ from run to run -->

```text
months, rows, columns: (2, 1024, 1024)
{'week': 20, 'field': 1, 'mean': -0.0018496333190225294, 'pixels': 109606}
{'week': 20, 'field': 2, 'mean': 0.0008280735424289926, 'pixels': 108980}
```

!!! note
    A raster can only be a key of `group_by`, not part of an expression, and it must have the shape of the window.

## Concatenate streams

There is no `union`, but `read_parquet` of a folder reads all its `*.parquet` files as one table — every
row from each, duplicates kept, like SQL `UNION ALL`. The files must share a schema.

```python
import pathlib

pathlib.Path("events").mkdir()
pq.write_table(pa.table({"id": [1, 2], "ms": [30, 50]}), "events/clicks.parquet")
pq.write_table(pa.table({"id": [2, 3], "ms": [70, 90]}), "events/views.parquet")

nt.read_parquet("events").group_by("id").agg(n=nt.count(), ms=col("ms").sum()).collect()
# [{'id': 1, 'n': 1, 'ms': 30}, {'id': 2, 'n': 2, 'ms': 120}, {'id': 3, 'n': 1, 'ms': 90}]
```

## Explode a list column

The native engine has no `explode`: a cell holds one number or one bool, and a list column that a
computation uses is refused. The Python engine, on the branch `main`, has it.

## Enrich with async I/O

The native engine has no `map_async`, because no Python code runs between the start of a run and its
result. Look up what you need before the run: for images, a value per scene can be a column of the table
that `read_cog` is given, and then a key. The [program above](#average-ndvi-over-satellite-scenes) looks up the
addresses of its images like this. The Python engine, on the branch `main`, has `map_async`.

## Count the whole stream, sort, take top N

There is no `count`, `sort`, or `limit` verb for a whole dataset, and `group_by` needs a key. Count per
group, `collect`, then use pyarrow:

```python
pq.write_table(pa.table({"item": [1, 2, 3, 1], "amount": [4.0, 7.5, 3.0, 2.0]}), "sales.parquet")

sales = nt.read_parquet("sales.parquet").group_by("item").agg(amount=col("amount").sum(), n=nt.count())
rows  = sales.collect()
total = sum(rows["n"].to_pylist())                              # count every row -> 4
top2  = rows.sort_by([("amount", "descending")]).slice(0, 2)
# [{'item': 2, 'amount': 7.5, 'n': 1}, {'item': 1, 'amount': 6.0, 'n': 2}]
```

## Run on more or fewer threads

Any computation runs on another number of threads by passing `threads` — the description is unchanged.
Without it there is one thread per core. The threads belong to one process, so a script needs no `__main__` guard:

```python
pq.write_table(pa.table({"user": [1, 2, 1], "ms": [30, 50, 70]}), "actions.parquet")

actions = nt.read_parquet("actions.parquet").group_by("user").agg(n=nt.count())
actions.collect(threads=4, memory="2GB")   # memory limits the whole process
# [{'user': 1, 'n': 2}, {'user': 2, 'n': 1}]
```

## Run on several machines

`daemons` divides a run among your process and worker daemons, which `nautilus worker` starts on other machines.
The description is unchanged here too, but every machine must find the input under the same path or address;
[Deployment](deployment.md#several-machines) says what else they need. `threads` and `memory` are then those of
your process, and each daemon keeps the ones that it was started with:

```
actions.collect(threads=4, memory="2GB", daemons=[("worker-0", 9000), ("worker-1", 9000)])
```

[`examples/two_worker.py`](https://github.com/geospatial-jeff/nautilus/blob/main/examples/two_worker.py) starts two
daemons on your machine and runs one pipeline on the three processes:

```
python examples/two_worker.py
```

For every verb and its arguments, see the [DSL reference](dsl-reference.md).
