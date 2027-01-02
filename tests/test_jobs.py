"""Whole jobs on small Parquet and Zarr inputs. The results are compared with what pyarrow and numpy compute, and no
job may run Python between start and result.
"""

import pathlib
import sys
import threading
from collections.abc import Callable
from types import CodeType
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import zarr

import nautilus as nt
from nautilus import _native, col


def python_frames_during(run: Callable[[], Any]) -> list[str]:
    """The Python functions that start or go on, on any thread, while ``run`` runs, without ``run`` itself and without
    the thread that samples the hardware figures, which takes no part in the run."""
    monitoring = sys.monitoring
    events = monitoring.events.PY_START | monitoring.events.PY_RESUME
    seen: list[str] = []

    def note(code: CodeType, _offset: int) -> None:
        sampler = threading.current_thread().name == "nautilus-sampler"
        if code is not getattr(run, "__code__", None) and not sampler:
            seen.append(code.co_qualname)

    monitoring.use_tool_id(monitoring.PROFILER_ID, "nautilus tests")
    try:
        for event in (monitoring.events.PY_START, monitoring.events.PY_RESUME):
            monitoring.register_callback(monitoring.PROFILER_ID, event, note)
        monitoring.set_events(monitoring.PROFILER_ID, events)
        run()
        monitoring.set_events(monitoring.PROFILER_ID, 0)
    finally:
        monitoring.free_tool_id(monitoring.PROFILER_ID)
    return seen


@pytest.fixture
def frames(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Gets, for every plan that the engine runs during the test, the Python frames that ran meanwhile."""
    during: list[list[str]] = []

    real = _native.run

    def counted(*arguments: Any) -> Any:
        results = []
        during.append(python_frames_during(lambda: results.append(real(*arguments))))
        return results[0]

    monkeypatch.setattr(_native, "run", counted)
    return during


def test_the_count_of_frames_finds_those_of_other_threads() -> None:
    other = threading.Thread(target=lambda: None)
    assert python_frames_during(lambda: (other.start(), other.join()))
    assert python_frames_during(lambda: sum([1, 2])) == []


def test_parquet(tmp_path: pathlib.Path, frames: list[list[str]]) -> None:
    random = np.random.default_rng(1)
    parts = []
    for number in range(4):
        size = 30_000
        columns = {
            "key": random.integers(0, 1000, size),
            "value": random.integers(-4000, 4000, size) / 4,
            "unused": np.zeros(size, np.int64),
        }
        parts.append(pa.table(columns))
        pq.write_table(parts[-1], tmp_path / f"{number}.parquet", row_group_size=10_000)
    grouped = pa.concat_tables(parts).group_by("key")
    expected = grouped.aggregate([("value", "sum"), ("value", "count")]).sort_by("key")

    value = col("value")
    totals = nt.read_parquet(str(tmp_path)).group_by("key").agg(total=value.sum(), n=value.count())
    found = totals.collect(threads=8).sort_by("key")
    for name, wanted in {"key": "key", "total": "value_sum", "n": "value_count"}.items():
        np.testing.assert_array_equal(found[name], expected[wanted])
    assert frames == [[]]


def test_zarr(tmp_path: pathlib.Path, frames: list[list[str]]) -> None:
    random = np.random.default_rng(2)
    cells = random.normal(280, 10, (6, 5, 40)).astype("float32")
    # Zeros are values. zarr-python does not write a chunk that holds nothing else.
    cells[3] = 0
    latitude = np.linspace(40, 60, 5)
    group = zarr.open_group(tmp_path / "input.zarr", mode="w")
    coordinates = {"time": np.arange(6), "latitude": latitude, "longitude": np.arange(40) / 4}
    for name, values in coordinates.items():
        group.create_array(name, data=values, dimension_names=(name,))
    group.create_array(
        "temperature", data=cells, chunks=(1, 5, 40), dimension_names=tuple(coordinates)
    )

    means = nt.read_zarr(str(tmp_path / "input.zarr")).group_by("latitude")
    found = means.agg(mean=col("temperature").mean()).collect(threads=8).sort_by("latitude")
    np.testing.assert_array_equal(found["latitude"], latitude)
    np.testing.assert_allclose(found["mean"], cells.mean(axis=(0, 2), dtype="f8"), rtol=1e-9)
    assert frames == [[]]


def cube(folder: pathlib.Path) -> str:
    """A Zarr group with float32 cells over time, latitude and longitude, and those cells at ``cells.npy``."""
    cells = np.random.default_rng(4).normal(280, 10, (6, 8, 12)).astype("float32")
    group = zarr.open_group(folder / "cube.zarr", mode="w")
    names = ("time", "latitude", "longitude")
    for name, size in zip(names, cells.shape, strict=True):
        group.create_array(name, data=np.arange(size) / 2, dimension_names=(name,))
    group.create_array("temperature", data=cells, chunks=(1, 4, 6), dimension_names=names)
    np.save(folder / "cells.npy", cells)
    return str(folder / "cube.zarr")


def test_the_mean_of_every_cell_over_time_is_an_array(tmp_path: pathlib.Path) -> None:
    source = cube(tmp_path)
    cells = nt.read_zarr(source).filter(col("temperature") > 275)
    grouped = cells.group_by("latitude", "longitude")
    result = grouped.agg(warmest=col("temperature").max(), n=nt.count())
    nt.run([result.write_zarr(tmp_path / "out.zarr")], threads=2)
    expected = np.load(tmp_path / "cells.npy")
    expected[expected <= 275] = np.nan
    out = zarr.open_group(tmp_path / "out.zarr", mode="r")
    np.testing.assert_array_equal(out["warmest"], np.nanmax(expected, axis=0))
    np.testing.assert_array_equal(out["n"], np.isfinite(expected).sum(axis=0))


def test_dimensions_that_only_the_store_knows(tmp_path: pathlib.Path) -> None:
    cells, warmest = nt.read_zarr(cube(tmp_path)), col("temperature").max()
    with pytest.raises(ValueError, match="^group_by: there is no column latitud"):
        cells.group_by("latitud").agg(warmest=warmest).collect()
    labels = nt.raster(np.zeros((8, 11), np.int32))
    with pytest.raises(ValueError, match="^select: .*8 x 11.*8 x 12"):
        cells.select("temperature", f=labels).group_by("f").agg(warmest=warmest).collect()
    with pytest.raises(ValueError, match="^write_zarr: .*latitude, longitude"):
        nt.run([cells.group_by("latitude").agg(warmest=warmest).write_zarr(tmp_path / "out")])
    assert not (tmp_path / "out").exists()
