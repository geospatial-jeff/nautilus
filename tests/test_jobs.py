# Owner: package 2 (Python API and binding).
"""The programs of the three target jobs, as they are in ``benchmarks/targets``, on small inputs.

The results are checked by the benchmark's own code, and every job must run no Python between start and result.
"""

import importlib.util
import json
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from types import CodeType, ModuleType
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
import rasterio.transform
import zarr

from nautilus import _native

TARGETS = pathlib.Path(__file__).parents[1] / "benchmarks/targets"


def load(place: str) -> ModuleType:
    """A program of the benchmark. The folders use the same names, so none is imported by name."""
    path = TARGETS / f"{place}.py"
    spec = importlib.util.spec_from_file_location(place.replace("/", "_"), path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def python_frames_during(run: Callable[[], Any]) -> list[str]:
    """The Python functions that start or go on, on any thread, while ``run`` runs, without ``run`` itself."""
    monitoring = sys.monitoring
    events = monitoring.events.PY_START | monitoring.events.PY_RESUME
    seen: list[str] = []

    def note(code: CodeType, _offset: int) -> None:
        if code is not getattr(run, "__code__", None):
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

    def count(name: str) -> None:
        real = getattr(_native, name)

        def counted(*arguments: Any) -> Any:
            results = []
            during.append(python_frames_during(lambda: results.append(real(*arguments))))
            return results[0]

        monkeypatch.setattr(_native, name, counted)

    count("run")
    count("hand_built")
    return during


def test_the_count_of_frames_finds_those_of_other_threads() -> None:
    other = threading.Thread(target=lambda: None)
    assert python_frames_during(lambda: (other.start(), other.join()))
    assert python_frames_during(lambda: sum([1, 2])) == []


def test_parquet(tmp_path: pathlib.Path, frames: list[list[str]]) -> None:
    random = np.random.default_rng(1)
    (tmp_path / "input").mkdir()
    parts = []
    for number in range(4):
        size = 30_000
        columns = {
            "key": random.integers(0, 1000, size),
            "value": random.integers(-4000, 4000, size) / 4,
            "unused": np.zeros(size, np.int64),
        }
        parts.append(pa.table(columns))
        pq.write_table(parts[-1], tmp_path / f"input/{number}.parquet", row_group_size=10_000)
    grouped = pa.concat_tables(parts).group_by("key")
    expected = grouped.aggregate([("value", "sum"), ("value", "count")]).sort_by("key")
    pq.write_table(expected.rename_columns(["key", "total", "n"]), tmp_path / "expected.parquet")

    source = str(tmp_path / "input")
    assert load("parquet/check").difference(load("parquet/engine_job").job(source), source) is None
    assert frames == [[]]


def test_zarr(tmp_path: pathlib.Path, frames: list[list[str]]) -> None:
    random = np.random.default_rng(2)
    cells = random.normal(280, 10, (6, 5, 40)).astype("float32")
    # Zeros are values. zarr-python does not write a chunk that holds nothing else.
    cells[3] = 0
    latitude = np.linspace(60, 40, 5)
    group = zarr.open_group(tmp_path / "input.zarr", mode="w")
    coordinates = {"time": np.arange(6), "latitude": latitude, "longitude": np.arange(40) / 4}
    for name, values in coordinates.items():
        group.create_array(name, data=values, dimension_names=(name,))
    group.create_array(
        "temperature", data=cells, chunks=(1, 5, 40), dimension_names=tuple(coordinates)
    )
    expected = {"latitude": latitude, "mean": cells.mean(axis=(0, 2), dtype=np.float64)}
    pq.write_table(pa.table(expected), tmp_path / "expected.parquet")

    source = str(tmp_path / "input.zarr")
    assert load("zarr/check").difference(load("zarr/engine_job").job(source), source) is None
    assert frames == [[]]


@pytest.fixture
def season(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Iterator[pathlib.Path]:
    """Six scenes in two months behind an HTTP server that waits before each answer, 2 ms unless the test says
    otherwise. The environment names them to a program, and the folder that is returned is where it writes.
    """
    random = np.random.default_rng(3)
    scenes, covered = [], {}
    for number, (month, week) in enumerate([(5, 20), (5, 20), (5, 22), (5, 22), (6, 22), (6, 23)]):
        bands = {}
        # The window has 12 tiles of red and nir, and 12 of scl on the same ground.
        for band, size, high in (("red", 2048, 9000), ("nir", 2048, 9000), ("scl", 1024, 12)):
            kind = "uint8" if band == "scl" else "uint16"
            pixels = random.integers(0, high, (size, size), dtype=kind)
            pixels[: size // 8 * (number % 3)] = 0
            path = tmp_path / f"mirror/{number}/{band}.tif"
            path.parent.mkdir(parents=True, exist_ok=True)
            ground = rasterio.transform.from_origin(0, 0, 20480 / size, 20480 / size)
            shape = {"count": 1, "height": size, "width": size, "dtype": kind}
            options = {"COMPRESS": "DEFLATE", "PREDICTOR": "YES", "OVERVIEWS": "NONE"}
            with rasterio.open(
                path,
                "w",
                driver="COG",
                nodata=0,
                transform=ground,
                BLOCKSIZE=size // 8,
                **shape,
                **options,
            ) as file:
                file.write(pixels, 1)
            bands[band] = {"key": f"{number}/{band}.tif"}
            covered[bands[band]["key"]] = [[0, path.stat().st_size]]
        about = {"id": str(number), "month": f"2023-0{month}", "iso_year": 2023, "iso_week": week}
        scenes.append(about | {"bands": bands})
    (tmp_path / "mirror/coverage.json").write_text(json.dumps(covered))
    window = {"row_off": 256, "col_off": 512, "height": 1024, "width": 768}
    (tmp_path / "manifest.json").write_text(json.dumps({"scenes": scenes, "window_10m": window}))
    delay = str(getattr(request, "param", 2))
    program = str(TARGETS / "season/range_server.py")
    server = [sys.executable, program, str(tmp_path / "mirror"), delay]
    with subprocess.Popen(server, stdout=subprocess.PIPE) as serving:
        assert serving.stdout is not None
        address = json.loads(serving.stdout.readline())["base_url"]
        monkeypatch.setenv("SEASON_MANIFEST", str(tmp_path / "manifest.json"))
        monkeypatch.setenv("SEASON_BASE_URL", f"{address}/sentinel-cogs")
        monkeypatch.setenv("SEASON_OUT", str(tmp_path / "out"))
        monkeypatch.syspath_prepend(TARGETS / "season")
        (tmp_path / "out").mkdir()
        yield tmp_path / "out"
        serving.terminate()


def test_season(season: pathlib.Path, tmp_path: pathlib.Path, frames: list[list[str]]) -> None:
    expected = tmp_path / "expected"
    expected.mkdir()
    # In a process of its own, because the reference changes the environment of its process.
    reference = [sys.executable, str(TARGETS / "season/reference.py")]
    subprocess.run(reference, env=os.environ | {"SEASON_OUT": str(expected)}, check=True)

    load("season/engine_job").main()
    months = ["2023-05", "2023-06"]
    assert load("season/compare").difference(season, expected, months) is None
    assert frames == [[]]


@pytest.mark.parametrize("season", [400], indirect=True)
def test_ctrl_c_ends_a_run_and_leaves_no_output(season: pathlib.Path) -> None:
    sent: list[float] = []

    def interrupt() -> None:
        sent.append(time.monotonic())
        os.kill(os.getpid(), signal.SIGINT)

    # The headers take 0.4 s and the first tiles as long, so this falls into the run.
    threading.Timer(0.6, interrupt).start()
    with pytest.raises(KeyboardInterrupt):
        load("season/engine_job").main()
    assert time.monotonic() - sent[0] < 1
    assert list(season.iterdir()) == []
