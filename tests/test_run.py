# Owner: package 2 (Python API and binding).
"""Small jobs through every layer: the verbs, the plan, the engine and back."""

import json
import os
import pathlib
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from compression import zstd
from types import CodeType
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import nautilus as nt
from nautilus import _native, col


@pytest.fixture
def rows(tmp_path: pathlib.Path) -> Iterator[tuple[str, pa.Table]]:
    """Three files with several row groups each, and all their rows."""
    random = np.random.default_rng(1)
    folder = tmp_path / "input"
    folder.mkdir()
    tables = []
    for number in range(3):
        size = 50_000 + number
        columns = {
            "unused": np.zeros(size, np.int32),
            "value": random.integers(-1000, 1000, size) / 4,
            "key": random.integers(-5, 300, size),
        }
        tables.append(pa.table(columns))
        pq.write_table(tables[-1], folder / f"{number}.parquet", row_group_size=20_000)
    yield str(folder), pa.concat_tables(tables)


def totals(source: str) -> nt.Dataset:
    value = col("value")
    return nt.read_parquet(source).group_by("key").agg(total=value.sum(), n=value.count())


def threads_of_this_process() -> int:
    """All of them, also those that Python does not know."""
    if sys.platform == "linux":
        return len(os.listdir("/proc/self/task"))
    listed = subprocess.run(["ps", "-M", str(os.getpid())], capture_output=True, check=True)
    return len(listed.stdout.splitlines()) - 1


def python_frames_during(run: Callable[[], Any]) -> list[str]:
    """The Python functions that start or go on, on any thread, while ``run`` runs, without ``run`` itself."""
    monitoring = sys.monitoring
    events = monitoring.events.PY_START | monitoring.events.PY_RESUME
    seen: list[str] = []

    def note(code: CodeType, _offset: int) -> None:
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


@pytest.mark.parametrize("threads", [1, 4, None])
def test_sum_and_count_equal_pyarrow(rows: tuple[str, pa.Table], threads: int | None) -> None:
    source, table = rows
    expected = table.group_by("key").aggregate([("value", "sum"), ("value", "count")])
    expected = expected.rename_columns(["key", "total", "n"]).sort_by("key")
    found = totals(source).collect(threads=threads).sort_by("key")
    # The engine also says that a key and a count are never null.
    assert found.cast(expected.schema).equals(expected)


def test_the_file_that_is_written_equals_what_collect_returns(
    rows: tuple[str, pa.Table], tmp_path: pathlib.Path
) -> None:
    source, _ = rows
    report = nt.run([totals(source).write_parquet(tmp_path / "out.parquet")], memory="4GB")
    assert report["splits"] == 9 and report["unreturned_bytes"] == 0
    assert pq.read_table(tmp_path / "out.parquet").equals(totals(source).collect())
    with pytest.raises(ValueError, match="exists already"):
        nt.run([totals(source).write_parquet(tmp_path / "out.parquet")])


def test_no_python_runs_between_start_and_result(
    rows: tuple[str, pa.Table], monkeypatch: pytest.MonkeyPatch
) -> None:
    source, _ = rows
    during: list[list[str]] = []
    real = _native.run

    def counted(*arguments: Any) -> Any:
        results = []
        during.append(python_frames_during(lambda: results.append(real(*arguments))))
        return results[0]

    monkeypatch.setattr(_native, "run", counted)
    totals(source).collect(threads=4)
    # The one frame is the lambda that calls the engine.
    assert [len(frames) for frames in during] == [1], during

    # The same count finds a frame on another thread, so it would have found one of the engine's.
    other = threading.Thread(target=lambda: None)
    assert len(python_frames_during(lambda: (other.start(), other.join()))) > 1


def test_an_operator_that_fails_raises_and_leaves_no_thread(
    rows: tuple[str, pa.Table], tmp_path: pathlib.Path
) -> None:
    source, _ = rows
    totals(source).collect()  # Whatever starts threads once has done so now.
    before = threads_of_this_process()

    damaged = pathlib.Path(source) / "1.parquet"
    column = pq.ParquetFile(damaged).metadata.row_group(1).column(1)
    content = bytearray(damaged.read_bytes())
    start = column.data_page_offset
    content[start : start + column.total_compressed_size // 2] = b"\xff" * (
        column.total_compressed_size // 2
    )
    damaged.write_bytes(content)

    with pytest.raises(ValueError, match="1.parquet"):
        totals(source).collect()
    with pytest.raises(ValueError, match="1.parquet"):
        nt.run([totals(source).write_parquet(tmp_path / "out.parquet")])
    assert os.listdir(tmp_path) == ["input"], "a failed run leaves no output"

    deadline = (
        time.monotonic() + 5
    )  # The system may list a thread for a moment after it was joined.
    while threads_of_this_process() > before and time.monotonic() < deadline:
        time.sleep(0.01)
    assert threads_of_this_process() <= before


def test_what_cannot_run_is_refused_before_the_run(rows: tuple[str, pa.Table]) -> None:
    source, _ = rows
    with pytest.raises(MemoryError):
        totals(source).collect(memory="1MB")
    with pytest.raises(ValueError, match="there is no column nothing"):
        nt.read_parquet(source).group_by("key").agg(n=col("nothing").count()).collect()
    with pytest.raises(NotImplementedError, match="value"):
        nt.read_parquet(source).group_by("value").agg(n=col("key").count()).collect()
    with pytest.raises(OSError):
        totals(source + "/none").collect()


def test_explain_names_columns_and_keys(rows: tuple[str, pa.Table], tmp_path: pathlib.Path) -> None:
    source, _ = rows
    text = nt.explain([totals(source).write_parquet(tmp_path / "out.parquet")], threads=2)
    assert "columns key, value" in text and "9 splits, 2 threads" in text
    assert not (tmp_path / "out.parquet").exists()


def test_the_hand_built_mean_per_latitude(tmp_path: pathlib.Path) -> None:
    random = np.random.default_rng(2)
    temperature = random.normal(280, 10, (6, 5, 40)).astype("float32")
    # Zeros are values. The chunk of the last step is not written, which stands for zeros.
    temperature[3], temperature[5] = 0, 0
    write_array(
        tmp_path / "temperature", temperature, [1, 5, 40], ["time", "latitude", "longitude"]
    )
    (tmp_path / "temperature/c/5/0/0").unlink()
    latitude = np.linspace(60, 40, 5)
    write_array(tmp_path / "latitude", latitude, [5], ["latitude"])

    tables, _ = _native.hand_built("zarr", json.dumps({"path": str(tmp_path)}), [], 3, None)
    found = pa.table(tables[0]).sort_by([("latitude", "descending")])
    assert np.array_equal(found["latitude"], latitude)
    expected = temperature.mean(axis=(0, 2), dtype=np.float64)
    np.testing.assert_allclose(found["mean"], expected, rtol=1e-12)


def write_array(
    path: pathlib.Path, cells: np.ndarray[Any, Any], chunk: list[int], names: list[str]
) -> None:
    """A Zarr array that is cut into chunks along its first dimension only."""
    document = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": cells.shape,
        "data_type": cells.dtype.name,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunk}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0.0,
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "zstd", "configuration": {"level": 0, "checksum": False}},
        ],
        "dimension_names": names,
    }
    path.mkdir(parents=True)
    (path / "zarr.json").write_text(json.dumps(document))
    for start in range(0, len(cells), chunk[0]):
        place = path.joinpath("c", str(start // chunk[0]), *["0"] * (len(chunk) - 1))
        place.parent.mkdir(parents=True, exist_ok=True)
        place.write_bytes(zstd.compress(cells[start : start + chunk[0]].tobytes()))
