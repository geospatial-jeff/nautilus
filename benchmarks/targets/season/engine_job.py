# Owner: package 2 (Python API and binding).
"""The season with nautilus."""

import json
import os

import job as jobs
import pyarrow as pa
from user_code import CLEAR_CLASSES, field_raster

import nautilus as nt
from nautilus import col


def main() -> None:
    job = jobs.load()
    scenes = pa.Table.from_pylist(
        [
            {"month": s.month, "iso_year": s.iso_year, "iso_week": s.iso_week, **s.urls}
            for s in job.scenes
        ]
    )
    window = nt.Window(job.row_off, job.col_off, job.height, job.width)
    images = nt.read_cog(scenes, bands=["red", "nir", "scl"], window=window, align_to="red")
    fields = nt.raster(field_raster(job.height, job.width), missing=0)

    red, nir = col("red"), col("nir")
    r, n = red.cast("float32"), nir.cast("float32")
    clear = col("scl").is_in(CLEAR_CLASSES) & (red != 0) & (nir != 0)
    keys = ("month", "iso_year", "iso_week", "y", "x")
    ndvi = images.filter(clear).select(*keys, ndvi=(n - r) / (n + r), field_id=fields)

    value = col("ndvi")
    monthly = ndvi.group_by("month", "y", "x").agg(
        ndvi_max=value.max(), clear_count=value.count().cast("uint16")
    )
    weekly = ndvi.group_by("iso_year", "iso_week", "field_id").agg(
        mean_ndvi=value.mean(), n_clear=value.count()
    )
    outputs = [
        monthly.write_zarr(job.out / "monthly.zarr"),
        weekly.write_parquet(job.out / "field_week.parquet"),
    ]
    memory = int(os.environ.get("SEASON_MEMORY_LIMIT", 2_000_000_000))
    report = nt.run(outputs, memory=memory)
    if "SEASON_REPORT" in os.environ:
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
