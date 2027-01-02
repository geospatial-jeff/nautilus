# GeoTIFF & COG

Nautilus reads GeoTIFFs and aligned Cloud-Optimized GeoTIFF (COG) stacks over local disk, HTTP(S), and `s3://`, and
writes Cloud-Optimized GeoTIFFs directly to local disk or `s3://`.

## Reading GeoTIFFs (`read_geotiff`)

`nt.read_geotiff(source, *, bands=None, window=None, missing=None, scale=1.0, offset=0.0, dtype=None)` accepts:

- **A single file path/URI:** `nt.read_geotiff("rgb.tif", bands=["red", "green", "blue"])` (omit `bands` for a
  single-band `"value"` column, or pass `bands={"red": 1, "nir": 4}` for explicit 1-based band indices).
- **A sequence of aligned paths/URIs:** `nt.read_geotiff(["may.tif", "june.tif"], bands={"red": 1, "green": 2})`.
  Exposes a `"path"` column alongside the bands so you can `group_by("path")`.
- **A band-to-path(s) dict:** `nt.read_geotiff({"red": "B04.tif", "nir": "B08.tif"}, missing=0, dtype="float32")` —
  for separate-file-per-band imagery like Sentinel-2 and Landsat.
- **A scene table (`pyarrow.Table` or column dict) + `bands=`:** `nt.read_geotiff(scenes, bands=["red", "nir"])`.
  Non-image columns (e.g. `month`, `week`) become scene metadata columns.
- **An `ImageSource` object:** custom class implementing `items()` and `bands()` for reusable catalog adapters.

### Single & multi-file GeoTIFFs

```python
import nautilus as nt
from nautilus import col

# Multi-band files: pass 1-based band indices or a list of band names.
flights = nt.read_geotiff(["may.tif", "june.tif"], bands={"red": 1, "green": 2})
flights.group_by("path").agg(red=col("red").mean(), green=col("green").mean()).collect().sort_by("path")
# [{'path': 'june.tif', 'red': 60.0, 'green': 120.0}, {'path': 'may.tif', 'red': 90.0, 'green': 80.0}]
```

### Separate-file-per-band imagery & writing a COG (`write_geotiff`)

Pass a `{band: path}` dict and `dtype="float32"` so unsigned integer bands (`uint16`) promote cleanly before spectral
arithmetic, then write directly to a Cloud-Optimized GeoTIFF with `.write_geotiff(path).run()`:

```python
import rasterio

(
    nt.read_geotiff(
        {"red": "0-red.tif", "nir": "0-nir.tif"},
        window=nt.Window(0, 0, 256, 256),
        missing=0,
        dtype="float32",
    )
    .select(ndvi=(col("nir") - col("red")) / (col("nir") + col("red")))
    .write_geotiff("ndvi.tif")
    .run()
)

with rasterio.open("ndvi.tif") as ds:
    print("bands:", ds.count, "shape:", (ds.height, ds.width), "dtype:", ds.dtypes[0], "compression:", ds.compression.name)
```

```text
bands: 1 shape: (256, 256) dtype: float32 compression: deflate
```

### COG writer details

- **COG layout:** Front-loaded IFD followed by Deflate-compressed planar tiles (`256×256` default), ready for range-read
  HTTP/S3 clients.
- **Georeferencing:** Automatically carries forward CRS (EPSG) and window-adjusted affine geotransform tags from the
  input GeoTIFF stack when present.
- **Band types:** All output bands in one GeoTIFF must share the same numeric dtype (set `dtype="float32"` on
  `read_geotiff` or `.cast("float32")` on aggregates if needed).
- **Local and S3:** Accepts local paths or `s3://bucket/key.tif`; never overwrites an existing file.

## Zonal aggregations & multi-output stacks {#zonal-aggregations-with-ntraster}

Pass a scene catalog table (such as a Parquet index or STAC result) directly to `read_geotiff(scenes, bands=...)`,
attach a 2-D integer label array with `nt.raster(array, missing=0)` via `.with_columns(...)`, and write both a Zarr v3
data cube and a per-field Parquet table in a single streaming pass:

```python
import numpy as np
import pyarrow.parquet as pq
import zarr

scenes = pq.read_table("scenes.parquet")
ndvi = (
    nt.read_geotiff(scenes, bands=["red", "nir"], dtype="float32")
    .with_columns(
        ndvi=(col("nir") - col("red")) / (col("nir") + col("red")),
        field=nt.raster(np.load("fields.npy"), missing=0),
    )
)

monthly = ndvi.group_by("month", "y", "x").agg(greenest=col("ndvi").max())
weekly = ndvi.group_by("week", "field").agg(mean=col("ndvi").mean(), pixels=col("ndvi").count())

nt.run([monthly.write_zarr("monthly.zarr"), weekly.write_parquet("weekly.parquet")])

print("zarr shape:", zarr.open_group("monthly.zarr")["greenest"].shape)
by_week = pq.read_table("weekly.parquet").sort_by([("week", "ascending"), ("field", "ascending")])
for row in by_week.slice(0, 2).to_pylist():
    print(row)
```

<!-- the numbers differ from run to run -->

```text
zarr shape: (2, 1024, 1024)
{'week': 20, 'field': 1, 'mean': -0.000834942464803666, 'pixels': 262078}
{'week': 20, 'field': 2, 'mean': 0.0006446644147842528, 'pixels': 262081}
```

`nt.raster` run-length-encodes labels in native memory and accepts any C-contiguous 2-D integer array except `uint64`
(including NumPy `MaskedArray`). Its shape must match the `read_geotiff` window (or the last two dimensions of a Zarr
array).

## Scaling, offsets, and reusable `ImageSource` adapters

For archives with scale/offset metadata (like Landsat ARD), pass `scale` and `offset` directly on `read_geotiff` or
wrap the catalog logic in a reusable `ImageSource` class:

```python
import pyarrow as pa

scenes_ids = ["LC08_CU_016008_20230517_20230524_02", "LC09_CU_016008_20230610_20230618_02"]
landsat_table = {
    "month": [s[15:21] for s in scenes_ids],
    "B4": [f"landsat/{s}/{s}_SR_B4.TIF" for s in scenes_ids],
    "B5": [f"landsat/{s}/{s}_SR_B5.TIF" for s in scenes_ids],
}

by_month = (
    nt.read_geotiff(
        landsat_table,
        bands={"red": "B4", "nir": "B5"},
        missing=0,
        scale=0.0000275,
        offset=-0.2,
    )
    .group_by("month")
    .agg(nir=col("nir").mean(), pixels=col("nir").count())
)
for row in by_month.collect().sort_by("month").to_pylist():
    print(f"{row['month']}: {row['nir']:.3f} over {row['pixels']} pixels")
```

```text
202305: 0.075 over 65536 pixels
202306: 0.350 over 49152 pixels
```

See [`examples/sentinel2_ndvi.py`](https://github.com/geospatial-jeff/nautilus/blob/main/examples/sentinel2_ndvi.py) for
a reusable Sentinel-2 `ImageSource` reading public COGs over HTTP.

### Reader details

- **Supported layouts & codecs:** Tiled and striped GeoTIFFs; Uncompressed, Deflate, LZW, JPEG, and Zstd compression.
- **Mixed-resolution bands:** Coarser bands in the same stack (e.g. 20 m SWIR alongside 10 m Red/NIR) align to the
  finest band by pixel repetition.
- **Windows:** `window=nt.Window(row, column, height, width)` supports arbitrary offsets and dimensions, including
  non-block-aligned windows; omit `window` to read the full scene extent.
- **Alignment requirement:** All scenes in one `read_geotiff` call must share the same grid extent and origin (align
  unaligned scenes beforehand with `gdalwarp -te`).
