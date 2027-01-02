# Aggregations & grouping

Call `.group_by(*keys, drop_nulls=True).agg(**aggregates)` to reduce datasets in bounded streaming memory.

## Aggregate functions

| Expression | Meaning | Empty / all-null group |
|---|---|---|
| `col("x").sum()` | Sum of non-null values | `null` |
| `col("x").count()` | Count of non-null values (`uint64`) | `0` |
| `nt.count()` | Count of all rows in the group (`uint64`) | `0` |
| `col("x").mean()` | Arithmetic mean (`float64`) | `null` |
| `col("x").var()` | Sample variance, $N - 1$ denominator (`float64`) | `null` (when $N < 2$) |
| `col("x").std()` | Sample standard deviation (`float64`) | `null` (when $N < 2$) |
| `col("x").min()` | Minimum non-null value | `null` |
| `col("x").max()` | Maximum non-null value | `null` |
| `col("x").any()` | `True` if any non-null bool is `True` | `null` |
| `col("x").all()` | `True` if all non-null bools are `True` | `null` |

Aggregates accept expressions as inputs (e.g. `(col("a") * col("b")).sum()`) and support `.cast(...)` on their output
(e.g. `col("x").mean().cast("float32")`).

```python
import nautilus as nt
from nautilus import col

temp = col("temperature")
summary = (
    nt.read_parquet("readings.parquet")
    .group_by("station")
    .agg(
        mean=temp.mean(),
        max=temp.max(),
        non_null=temp.count(),
        rows=nt.count(),
    )
)
summary.collect().sort_by("station")
# [{'station': 1, 'mean': 15.0, 'max': 20.0, 'non_null': 2, 'rows': 2},
#  {'station': 2, 'mean': 30.0, 'max': 30.0, 'non_null': 1, 'rows': 2},
#  {'station': 3, 'mean': 19.0, 'max': 24.0, 'non_null': 2, 'rows': 2}]
```

### Convenience and global aggregations

- **Global (0-key) aggregation:** Omit keys to reduce the entire dataset to one row:

```python
nt.read_parquet("readings.parquet").group_by().agg(
    rows=nt.count(),
    mean=col("temperature").mean(),
).collect()
# [{'rows': 6, 'mean': 19.6}]
```

- **Value counts:** `.count_by("col")` is shorthand for `.group_by("col").agg(count=nt.count())`:

```python
nt.read_parquet("readings.parquet").count_by("station").collect().sort_by("station")
# [{'station': 1, 'count': 2}, {'station': 2, 'count': 2}, {'station': 3, 'count': 2}]
```

## Null keys and post-aggregation filtering (`HAVING`)

By default `drop_nulls=True` excludes rows where any grouping key is null. Pass `drop_nulls=False` to keep nulls in
their own group.

Apply `.filter(...)` or `.select(...)` after `.agg(...)` to filter groups (`HAVING`) or reshape aggregate columns:

```python
import pyarrow as pa
import pyarrow.parquet as pq

pq.write_table(
    pa.table({"city": ["Oslo", "Oslo", "Rome", None], "temp": [10.0, 20.0, 30.0, 40.0]}),
    "cities.parquet",
)

by_city = (
    nt.read_parquet("cities.parquet")
    .group_by("city", drop_nulls=False)
    .agg(avg=col("temp").mean(), n=nt.count())
    .filter(col("avg") >= 15.0)
)
by_city.collect()
# [{'city': 'Oslo', 'avg': 15.0, 'n': 2}, {'city': 'Rome', 'avg': 30.0, 'n': 1}, {'city': None, 'avg': 40.0, 'n': 1}]
```

## Grouping key layouts

The planner selects a physical state layout automatically from file headers and schema types:

| Key pattern | Physical layout | Notes |
|---|---|---|
| No keys (`group_by().agg(...)`) | Single-slot scalar state | Global reduction |
| Single integer column, span ≤ 65,536 (`drop_nulls=True`) | Flat array | Direct index lookup; sparse states compact to active slot indices on close/wire |
| Wide integers (> 65,536 span), strings (`Utf8`/`LargeUtf8`), dates/timestamps (`Date32`/`Date64`/`Timestamp`), booleans, composite multi-column keys, or `drop_nulls=False` | Open-addressed typed hash table (`u64` / `u128` / arena) | Uses range bit-packing and per-column string interning for compact keys |
| Scene/item metadata or outer Zarr coordinate | Constant per split | Groups close and release memory as soon as their splits finish |
| Spatial dimensions (`"y", "x"`) | Per-block dense array | Owned by a single state task per spatial block for `write_zarr` / `write_geotiff` |
| `nt.raster(labels)` zonal array | Flat array or composite hash key | See [GeoTIFF & COG — Zonal aggregations](../formats/geotiff.md#zonal-aggregations-with-ntraster) |

## Joins, sorting, and post-processing

Distributed joins, distributed global sorts, and Python UDFs are intentionally outside Nautilus's streaming engine.
Reduce large inputs to a compact `pyarrow.Table` with Nautilus, then join or sort in PyArrow:

```python
pq.write_table(pa.table({"cust": [1, 1, 2], "amount": [6.0, 1.5, 3.0]}), "purchases.parquet")
customers = pa.table({"cust": [1, 3], "name": ["Ada", "Lin"]})

spent = nt.read_parquet("purchases.parquet").group_by("cust").agg(total=col("amount").sum()).collect()
spent.join(customers, "cust", join_type="inner").sort_by("cust")
# [{'cust': 1, 'total': 7.5, 'name': 'Ada'}]
```
