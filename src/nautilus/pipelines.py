"""Runnable example pipelines, and a loader so the CLI can run them by name.

A *pipeline* is what a run takes: the outputs for ``nautilus.run``, or a ``Dataset`` whose rows are wanted. The CLI
can run a built-in example by name, or your own pipeline given as ``module:function`` (a zero-arg function that
returns one of the two).

The engine reads only files, so a built-in pipeline writes its input before it returns, once per scale;
``nautilus.benchmarks`` says where and how to choose the scale.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import nautilus as nt
from nautilus import Dataset, Output, col
from nautilus.benchmarks import (
    bench_params,
    geo_bench_params,
    grid_parquet,
    grid_zarr,
    keyed_rows,
    region_labels,
    station_readings,
)

Pipeline = Dataset | list[Output]
Builder = Callable[[], object]


def readings() -> Dataset:
    """Mean temperature per station over a small Parquet file, in which one value is missing."""
    celsius = col("celsius")
    stations = nt.read_parquet(station_readings()).group_by("station")
    return stations.agg(mean=celsius.mean(), measured=celsius.count(), rows=nt.count())


def _load_example_builder(filename: str, fn_name: str) -> Callable[..., Any]:
    """Load a builder defined in an ``examples/`` file by path. Those files aren't an installed package
    (and ship only in a source checkout, not the wheel)."""
    path = Path(__file__).resolve().parents[2] / "examples" / filename
    if not path.exists():
        raise ImportError(
            f"example file {path} not found (examples/ ships in a source checkout only)"
        )
    spec = importlib.util.spec_from_file_location(f"nautilus_example_{path.stem}", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # so the example's @dataclass can resolve its own annotations
    spec.loader.exec_module(module)
    builder: Callable[..., Any] = getattr(module, fn_name)
    return builder


def sentinel2_ndvi() -> Dataset:
    """Average NDVI over a Sentinel-2 L2A scene read straight from the public bucket.
    Needs a source checkout and network; see examples/sentinel2_ndvi.py."""
    scene: Dataset = _load_example_builder("sentinel2_ndvi.py", "sentinel2_ndvi")()
    return scene


def bench_keyed() -> Dataset:
    """Benchmark: a large keyed count over one Parquet column.
    Each thread keeps a small table of counts, so the time goes into reading. Scale via NAUTILUS_BENCH_* (default 10M rows, 1000 keys).
    """
    p = bench_params()
    path = keyed_rows(
        rows=p["rows"], batch_rows=p["batch_rows"], key_cardinality=p["key_cardinality"]
    )
    return nt.read_parquet(path).count_by("key")


def bench_skew() -> Dataset:
    """Benchmark: the count of ``bench-keyed`` with a few hot keys, as real data has them.
    Tune the skew with NAUTILUS_BENCH_SKEW (exponent; higher = hotter, default 1.2)."""
    p = bench_params()
    path = keyed_rows(
        rows=p["rows"],
        batch_rows=p["batch_rows"],
        key_cardinality=p["key_cardinality"],
        skew=float(os.environ.get("NAUTILUS_BENCH_SKEW", "1.2")),
    )
    return nt.read_parquet(path).count_by("key")


def _grid() -> Dataset:
    p = geo_bench_params()
    return nt.read_zarr(grid_zarr(n_days=p["n_days"], nlat=p["nlat"], nlon=p["nlon"]))


def bench_geo_ndvi() -> Dataset:
    """Benchmark: per-pixel NDVI ``(nir - red) / (nir + red)`` over a gridded field, and its mean per latitude.
    The mean is there because a run returns only what is grouped. Compare it with ``bench-geo-zonal`` for the cost of the arithmetic and of the
    second band. Scale via NAUTILUS_GEO_*."""
    red, nir = col("red"), col("nir")
    ndvi = _grid().select("latitude", ndvi=(nir - red) / (nir + red))
    return ndvi.group_by("latitude").agg(mean_ndvi=col("ndvi").mean())


def bench_geo_zonal() -> Dataset:
    """Benchmark: ``AVG(temperature) GROUP BY latitude`` over a Zarr array, a few huge groups.
    Scale via NAUTILUS_GEO_*."""
    return _grid().group_by("latitude").agg(mean_k=col("temperature").mean())


def bench_geo_climatology() -> Dataset:
    """Benchmark: ``AVG(temperature) GROUP BY (latitude, longitude, hour)``, more than a million small groups.
    One integer key ``gid`` stands for the three. The hardest aggregation here: the state of the
    groups is as large as what is read. Scale via NAUTILUS_GEO_* (``NAUTILUS_GEO_DAYS`` sets the group size);
    a grid can have at most 174,762 cells, because a key spans at most 4,194,304 values."""
    return (
        nt.read_parquet(grid_parquet(**geo_bench_params()))
        .group_by("gid")
        .agg(mean_k=col("value").mean())
    )


def bench_geo_zonal_vector() -> Dataset:
    """Benchmark: ``AVG(temperature) ... JOIN regions ON lat/lon BETWEEN``, a mean per region box.
    The range join is written as a raster of region labels that is the key; a cell outside all boxes is left out.
    Scale via NAUTILUS_GEO_*."""
    p = geo_bench_params()
    tagged = _grid().with_column("region_id", region_labels(p["nlat"], p["nlon"]))
    return tagged.group_by("region_id").agg(mean_k=col("temperature").mean())


EXAMPLES: dict[str, Builder] = {
    "readings": readings,
    "sentinel2-ndvi": sentinel2_ndvi,
    "bench-keyed": bench_keyed,
    "bench-skew": bench_skew,
    "bench-geo-ndvi": bench_geo_ndvi,
    "bench-geo-zonal": bench_geo_zonal,
    "bench-geo-climatology": bench_geo_climatology,
    "bench-geo-zonal-vector": bench_geo_zonal_vector,
}


def load_pipeline(spec: str) -> Pipeline:
    """Resolve ``spec`` to the ``Dataset`` or the outputs that it describes: a built-in example name, or
    ``module:function``."""
    if spec in EXAMPLES:
        name, builder = spec, EXAMPLES[spec]
    elif ":" in spec:
        # `python -m nautilus` looks for modules in the working directory, and the installed `nautilus` would not.
        if os.getcwd() not in sys.path:
            sys.path.insert(0, os.getcwd())
        module_name, name = spec.split(":", 1)
        builder = getattr(importlib.import_module(module_name), name)
    else:
        raise KeyError(
            f"unknown pipeline {spec!r}; use a built-in ({', '.join(EXAMPLES)}) or 'module:function'"
        )
    pipeline = builder()
    if isinstance(pipeline, Dataset):
        return pipeline
    outputs = [pipeline] if isinstance(pipeline, Output) else pipeline
    if isinstance(outputs, list | tuple) and outputs:
        written = [output for output in outputs if isinstance(output, Output)]
        if len(written) == len(outputs):
            return written
    raise TypeError(
        f"{name} must return a Dataset, or a list of what write_parquet and write_zarr return, "
        f"not {pipeline!r}"
    )
