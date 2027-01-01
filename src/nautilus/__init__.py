"""Describe a computation over arrays and tables; a compiled engine runs it.

Nothing here computes. A verb returns a new ``Dataset`` that remembers what was asked for, ``run`` and
``collect`` hand the whole plan to the engine once, and no Python code runs until the result exists.

    import nautilus as nt
    from nautilus import col

    totals = nt.read_parquet("input").group_by("key").agg(total=col("value").sum())
    table = totals.collect()
"""

from nautilus._dataset import (
    Dataset,
    Grouped,
    Output,
    Window,
    explain,
    plan,
    raster,
    read_geotiff,
    read_parquet,
    read_zarr,
    run,
    run_async,
)
from nautilus._expr import Aggregate, Expr, col, count, lit, when
from nautilus._native import Raster
from nautilus._result import RunResult
from nautilus._sources import Band, ImageSource
from nautilus._version import __version__
from nautilus.telemetry import RecorderRegistry, TelemetryConfig, Tier

__all__ = [
    "Aggregate",
    "Band",
    "Dataset",
    "Expr",
    "Grouped",
    "ImageSource",
    "Output",
    "Raster",
    "RecorderRegistry",
    "RunResult",
    "TelemetryConfig",
    "Tier",
    "Window",
    "__version__",
    "col",
    "count",
    "explain",
    "lit",
    "plan",
    "raster",
    "read_geotiff",
    "read_parquet",
    "read_zarr",
    "run",
    "run_async",
    "when",
]
