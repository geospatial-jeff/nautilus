# Parquet

Nautilus reads and writes Apache Parquet natively in Rust over local filesystems and Amazon S3 (`s3://`).

## Reading Parquet (`read_parquet`)

`nt.read_parquet(path)` accepts any of:

- A single `.parquet` file path or `s3://bucket/file.parquet`
- A directory (recursively discovers `.parquet` files, including Hive-style `key=value/` partition directories)
- A glob pattern (`*`, `**`, `?`, `[abc]`), local or `s3://`
- A Python sequence of explicit paths/URIs

```python
import pathlib
import nautilus as nt
import pyarrow as pa
import pyarrow.parquet as pq
from nautilus import col

pathlib.Path("events").mkdir()
pq.write_table(pa.table({"id": [1, 2], "ms": [30, 50]}), "events/clicks.parquet")
pq.write_table(pa.table({"id": [2, 3], "ms": [70, 90]}), "events/views.parquet")

nt.read_parquet("events").group_by("id").agg(n=nt.count(), ms=col("ms").sum()).collect().sort_by("id")
# [{'id': 1, 'n': 1, 'ms': 30}, {'id': 2, 'n': 2, 'ms': 120}, {'id': 3, 'n': 1, 'ms': 90}]
```

Multi-file examples on S3:

```py
nt.read_parquet("s3://my-bucket/taxi/year=2024/**/*.parquet")
nt.read_parquet(["s3://my-bucket/part-0.parquet", "s3://my-bucket/part-1.parquet"])
```

### Supported types, codecs, and schema evolution

- **Columns:** `int8`–`int64`, `uint8`–`uint64`, `float32`, `float64`, `bool`, `Utf8` / `LargeUtf8`, `Date32`,
  `Date64`, and `Timestamp`.
- **Compression:** Uncompressed, Snappy, and Zstd.
- **Projection pushdown:** Only columns referenced by your pipeline are fetched and decoded; unused column chunks are
  skipped at the byte-range level.
- **Schema union:** When files in a directory/glob/list have differing column sets, schemas are unioned by column name
  with nulls filled for missing columns. Conflicting column types across files raise `NotImplementedError`.

## Writing Parquet (`write_parquet`)

Call `.write_parquet(path).run(...)` on any tabular `Dataset` — grouped or ungrouped — or pass multiple outputs to
`nt.run([...])` to share a single scan.

```python
orders = pa.table({"item": [1, 2, 3], "qty": [2.0, 5.0, 1.0], "price": [3.0, 1.5, 3.0]})
pq.write_table(orders, "orders.parquet")

(
    nt.read_parquet("orders.parquet")
    .select("item", total=col("qty") * col("price"))
    .filter(col("total") > 4.0)
    .write_parquet("high_value.parquet")
    .run()
)

pq.read_table("high_value.parquet").sort_by("item")
# [{'item': 1, 'total': 6.0}, {'item': 2, 'total': 7.5}]
```

### Writer behavior

- **Local and S3:** Accepts local paths or `s3://bucket/path/out.parquet`. S3 writes stream via multipart upload without
  buffering the full file in memory.
- **Grouped and ungrouped:** Works after `.group_by(...).agg(...)` (including global 0-key aggregations and post-agg
  `filter`/`select`) as well as directly on ungrouped `filter`/`select`/`with_column` pipelines.
- **Row order:** Output row order is unspecified (streamed as row groups or aggregation groups finish).
- **Atomic & no-overwrite:** Fails up front if the target path already exists; commits only once the entire run
  succeeds.
- **Multi-output:** Combine `write_parquet` with other `write_parquet`, `write_zarr`, or `write_geotiff` outputs in one
  `nt.run([...])` call to reuse a single input scan.
