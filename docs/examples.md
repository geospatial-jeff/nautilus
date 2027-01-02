# Examples

Runnable snippets for common tasks. Nearly all write a small file and read it with `read_parquet`,
`read_zarr` or `read_geotiff`; swap in the path of your own files for real data.

## Transform, filter, reshape

Chain per-row operations — `select` keeps the columns you name and adds computed ones, and `filter` keeps
the rows you want. Both take expressions over columns, not Python functions. Ungrouped chains can be
collected or written directly, or followed by `group_by(...).agg(...)`:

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
    .collect()
)
# [{'item': 1, 'total': 6.0}, {'item': 2, 'total': 7.5}]
```

`collect` returns a `pyarrow.Table`; the comments on this page show its rows as `.to_pylist()` gives them.

## Group and aggregate

`group_by(...).agg(...)` groups by one or more keys and reduces each group. Each keyword names an output
column as `col(input_column).function()`, where the function is one of `sum`, `count`, `mean`, `var`, `std`,
`min`, `max`, `any`, or `all`. Keys can be integers, strings, dates, timestamps, or multiple columns. A row
with a null key is left out by default (`drop_nulls=False` keeps it as its own `null` group).

```python
readings = pa.table({"city": ["Oslo", "Oslo", "Rome", None], "temp": [10.0, 20.0, 30.0, 40.0]})
pq.write_table(readings, "cities.parquet")

temp = col("temp")
nt.read_parquet("cities.parquet").group_by("city").agg(avg=temp.mean(), n=temp.count()).collect()
# [{'city': 'Oslo', 'avg': 15.0, 'n': 2}, {'city': 'Rome', 'avg': 30.0, 'n': 1}]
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
complete program: the names of Sentinel-2 scenes in, the mean vegetation index (NDVI) of each scene out, read from the
public archive using a `Sentinel2` `ImageSource` defined in that script. In a checkout:

```bash
python examples/sentinel2_ndvi.py S2B_2VMJ_20260629_0_L2A            # all 121 million pixels
python examples/sentinel2_ndvi.py --window 0 4096 1024 1024          # a part of the default scene
python examples/sentinel2_ndvi.py --write means.parquet --threads 4
```

## Read images of another archive

`read_geotiff` takes the images from an `ImageSource`: any object with the methods `items`, a table with a row per
scene and the addresses of its images, and `bands`, the columns of pixels that the images become. This one is for a
folder of Landsat scenes. The archive stores reflectance as integers, with a scale and an offset, and 0 where there is
none:

```python
class Landsat:
    """Surface reflectance of one tile of Landsat Analysis Ready Data, with a folder per scene."""

    def __init__(self, folder, scenes):
        self.folder, self.scenes = folder, scenes

    def items(self):
        months = [scene[15:21] for scene in self.scenes]   # LC08_CU_016008_202305...
        files = {b: [f"{self.folder}/{s}/{s}_SR_{b}.TIF" for s in self.scenes] for b in ("B4", "B5")}
        return pa.table({"scene": self.scenes, "month": months} | files)

    def bands(self):
        stored = {"missing": 0, "scale": 0.0000275, "offset": -0.2}
        return {"red": nt.Band("B4", **stored), "nir": nt.Band("B5", **stored)}

scenes = ["LC08_CU_016008_20230517_20230524_02", "LC09_CU_016008_20230610_20230618_02"]
images = nt.read_geotiff(Landsat("landsat", scenes), window=nt.Window(0, 0, 256, 256))
by_month = images.group_by("month").agg(nir=col("nir").mean(), pixels=col("nir").count())
for row in by_month.collect().sort_by("month").to_pylist():
    print(f"{row['month']}: {row['nir']:.3f} over {row['pixels']} pixels")
```

```text
202305: 0.075 over 65536 pixels
202306: 0.350 over 49152 pixels
```

A file can hold several bands. Then they name the same column of addresses, and `sample` says which is which. Here
each flight of a drone has left one image with red, green and blue in it:

```python
class Flights:
    """Images of one field, a file per flight."""

    def __init__(self, files):
        self.files = files

    def items(self):
        return pa.table({"flight": self.files, "image": self.files})

    def bands(self):
        return {"red": nt.Band("image", sample=1), "green": nt.Band("image", sample=2)}

flights = nt.read_geotiff(Flights(["may.tif", "june.tif"]), window=nt.Window(0, 0, 64, 64))
flights.group_by("flight").agg(red=col("red").mean(), green=col("green").mean()).collect()
# [{'flight': 'may.tif', 'red': 90.0, 'green': 80.0}, {'flight': 'june.tif', 'red': 60.0, 'green': 120.0}]
```

!!! note
    All images of one `read_geotiff` must begin at the same corner and cover the same ground. The tiles of Sentinel-2 and
    of Landsat Analysis Ready Data do. Images of flights usually do not: cut them to one extent first, for example with
    `gdalwarp -te`.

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
the paths of its two images, and `fields.npy` holds the field of each of their 1,024 x 1,024 pixels, 0
for none. One pass over the images gives the largest vegetation index (NDVI) per pixel and month, and the
mean per field and week. The output below is from scenes of random pixels, so the means are close to 0:

```python
class Season:
    def items(self):
        return pq.read_table("scenes.parquet")

    def bands(self):
        return {"red": nt.Band("red"), "nir": nt.Band("nir")}

images = nt.read_geotiff(Season(), window=nt.Window(0, 0, 1024, 1024))
red, nir = col("red").cast("float32"), col("nir").cast("float32")
ndvi = images.select(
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
{'week': 20, 'field': 1, 'mean': -0.000834942464803666, 'pixels': 262078}
{'week': 20, 'field': 2, 'mean': 0.0006446644147842528, 'pixels': 262081}
```

!!! note
    A raster can only be a key of `group_by`, not part of an expression, and it must have the shape of the window.

## Concatenate streams

There is no `union`, but `read_parquet` accepts a folder (including nested Hive-partitioned subdirectories), a glob
pattern, or a list of paths and reads all matching `*.parquet` files as one table — every row from each, duplicates
kept, like SQL `UNION ALL`. Files with differing columns are unioned by column name with nulls for missing optional
columns.

```python
import pathlib

pathlib.Path("events").mkdir()
pq.write_table(pa.table({"id": [1, 2], "ms": [30, 50]}), "events/clicks.parquet")
pq.write_table(pa.table({"id": [2, 3], "ms": [70, 90]}), "events/views.parquet")

nt.read_parquet("events").group_by("id").agg(n=nt.count(), ms=col("ms").sum()).collect()
# [{'id': 1, 'n': 1, 'ms': 30}, {'id': 2, 'n': 2, 'ms': 120}, {'id': 3, 'n': 1, 'ms': 90}]
```

## Explode a list column

The native engine has no `explode`: list columns are refused. The Python engine, on the branch `main`, has it.

## Enrich with async I/O

The native engine has no `map_async`, because no Python code runs between the start of a run and its
result. Look up what you need before the run: for images, a value per scene can be a column of the table that
`items` of [an image source](#read-images-of-another-archive) returns, and then a key. The Python engine, on the branch `main`, has `map_async`.

## Count the whole stream, sort, take top N

Use `group_by().agg(...)` with no keys for a whole-dataset summary (count, sum, mean, min, max, var, std).
There is no `sort` or `limit` verb: collect the result, then sort or slice the `pyarrow.Table`:

```python
pq.write_table(pa.table({"item": [1, 2, 3, 1], "amount": [4.0, 7.5, 3.0, 2.0]}), "sales.parquet")

total = nt.read_parquet("sales.parquet").group_by().agg(n=nt.count()).collect()
# [{'n': 4}]

sales = nt.read_parquet("sales.parquet").group_by("item").agg(amount=col("amount").sum(), n=nt.count())
top2  = sales.collect().sort_by([("amount", "descending")]).slice(0, 2)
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
