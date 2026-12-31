# Owner: package 2 (Python API and binding).
"""The season with nautilus."""

import os
from typing import Any

import job as jobs
from user_code import field_raster

import nautilus as nt
from nautilus import col


def main() -> None:
    job = jobs.load()
    scenes = nt.Sentinel2([scene.id for scene in job.scenes], bands=["red", "nir"], root=job.base)
    window = nt.Window(job.row_off, job.col_off, job.height, job.width)
    images = nt.read_geotiff(scenes, window=window)
    fields = nt.raster(field_raster(job.height, job.width), missing=0)

    red, nir = col("red").cast("float32"), col("nir").cast("float32")
    keys = ("month", "iso_year", "iso_week", "y", "x")
    ndvi = images.select(*keys, ndvi=(nir - red) / (nir + red), field_id=fields)

    value = col("ndvi")
    monthly = ndvi.group_by("month", "y", "x").agg(
        ndvi_max=value.max(), observations=value.count().cast("uint16")
    )
    weekly = ndvi.group_by("iso_year", "iso_week", "field_id").agg(
        mean_ndvi=value.mean(), pixels=value.count()
    )
    outputs = [
        monthly.write_zarr(job.out / "monthly.zarr"),
        weekly.write_parquet(job.out / "field_week.parquet"),
    ]
    memory = int(os.environ.get("SEASON_MEMORY_LIMIT", 2_000_000_000))
    # Set by scale_out.py and by benchmarks/cluster/job.py, and by nothing else. Without them the run has one
    # thread per core, on this process.
    options: dict[str, Any] = {}
    if "SEASON_THREADS" in os.environ:
        options["threads"] = int(os.environ["SEASON_THREADS"])
    if "SEASON_DAEMONS" in os.environ:
        daemons = [daemon.rpartition(":") for daemon in os.environ["SEASON_DAEMONS"].split(",")]
        options["daemons"] = [(host, int(port)) for host, _, port in daemons]
    result = nt.run(outputs, memory=memory, **options)
    if "SEASON_REPORT" in os.environ:
        print(result.telemetry.to_json(), flush=True)


if __name__ == "__main__":
    main()
