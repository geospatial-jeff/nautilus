# Owner: package 2 (Python API and binding).
"""Small jobs through every layer: the verbs, the plan, the engine and back."""

import os
import pathlib
import subprocess
import sys
import time
from collections.abc import Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import nautilus as nt
from nautilus import col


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
