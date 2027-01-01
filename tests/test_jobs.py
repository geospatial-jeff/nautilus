"""Whole jobs on small inputs, one for each kind of input. The results are compared with what pyarrow, numpy and
rasterio compute, and no job may run Python between start and result.
"""

import importlib
import pathlib
import sys
import threading
from collections.abc import Callable
from types import CodeType, ModuleType
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
import rasterio.transform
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


@pytest.fixture
def satellite(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """``benchmarks/jobs/satellite.py`` with six small scenes in two months, which lie below ``tmp_path / "mirror"``."""
    monkeypatch.setenv("TESTS_STORE", "s3://no-bucket")
    monkeypatch.syspath_prepend(pathlib.Path(__file__).parents[1] / "benchmarks")
    program = importlib.import_module("jobs.satellite")
    random = np.random.default_rng(3)
    scenes = []
    # The fifth is of another month than the two before it and of the same week.
    for number, day in enumerate(("0517", "0519", "0529", "0531", "0601", "0608")):
        scenes.append(f"S2B_14TPL_2023{day}_0_L2A")
        for band in ("B04", "B08"):
            # The window has 12 tiles.
            pixels = random.integers(0, 9000, (2048, 2048), dtype="uint16")
            pixels[: 256 * (number % 3)] = 0
            folder = f"sentinel-s2-l2a-cogs/14/T/PL/2023/{int(day[:2])}/{scenes[-1]}"
            path = tmp_path / "mirror" / folder / f"{band}.tif"
            path.parent.mkdir(parents=True, exist_ok=True)
            with rasterio.open(
                path,
                "w",
                driver="COG",
                count=1,
                height=2048,
                width=2048,
                dtype="uint16",
                nodata=0,
                transform=rasterio.transform.from_origin(0, 0, 10, 10),
                BLOCKSIZE=256,
                COMPRESS="DEFLATE",
                PREDICTOR="YES",
                OVERVIEWS="NONE",
            ) as file:
                file.write(pixels, 1)
    monkeypatch.setattr(program, "SCENES", scenes)
    monkeypatch.setattr(program, "WINDOW", nt.Window(256, 512, 1024, 768))
    return program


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


def test_satellite_images(
    satellite: ModuleType, tmp_path: pathlib.Path, frames: list[list[str]]
) -> None:
    images, out, expected = (tmp_path / name for name in ("mirror", "out", "expected"))
    out.mkdir()
    expected.mkdir()
    satellite.reference(str(images), expected)
    nt.run(satellite.outputs(str(images), out))
    assert satellite.first_difference(out, expected) is None
    assert frames == [[]]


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


def test_a_mistake_in_a_job_on_images_writes_nothing(
    satellite: ModuleType, tmp_path: pathlib.Path
) -> None:
    def largest(window: nt.Window, value: nt.Expr) -> None:
        images = nt.read_geotiff(satellite.images(str(tmp_path / "mirror")), window=window)
        pixels = images.select("month", value=value).group_by("month")
        nt.run([pixels.agg(largest=col("value").max()).write_parquet(tmp_path / "out.parquet")])

    with pytest.raises(ValueError, match="^select: value: .*uint16 and float32"):
        largest(nt.Window(0, 0, 256, 256), col("red") + col("red").cast("float32"))
    with pytest.raises(ValueError, match="^read_geotiff: .*beyond the image"):
        largest(nt.Window(1024, 0, 1280, 256), col("red"))
    assert not (tmp_path / "out.parquet").exists()
