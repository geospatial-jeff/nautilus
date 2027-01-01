# Owner: package 2 (Python API and binding).
"""Small jobs through every layer: the verbs, the plan, the engine and back."""

import os
import pathlib
import subprocess
import sys
import time
from collections.abc import Callable, Iterator

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

import nautilus as nt
from nautilus import _dataset, col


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


def test_short_verbs_give_what_select_gives(rows: tuple[str, pa.Table]) -> None:
    source, table = rows
    short = nt.read_parquet(source).drop("unused").rename({"key": "k", "value": "key"})
    short = short.with_column("double", col("key") * 2.0)
    found = short.group_by("k").agg(total=col("double").sum(), n=nt.count()).collect().sort_by("k")
    expected = table.group_by("key").aggregate([("value", "sum"), ([], "count_all")]).sort_by("key")
    assert found["total"].to_pylist() == pc.multiply(expected["value_sum"], 2).to_pylist()
    assert found["n"].to_pylist() == expected["count_all"].to_pylist()
    counted = nt.read_parquet(source).count_by("key").collect().sort_by("key")
    assert counted["count"].to_pylist() == expected["count_all"].to_pylist()


def test_missing_cells_and_dropped_rows_are_counted_as_in_pyarrow(tmp_path: pathlib.Path) -> None:
    random = np.random.default_rng(5)
    size = 30_000
    a, b = (pa.array(random.normal(0, 1, size), mask=random.random(size) < 0.2) for _ in range(2))
    k = pa.array(random.integers(0, 50, size), mask=random.random(size) < 0.1)
    table = pa.table({"a": a, "b": b, "k": k})
    pq.write_table(table, tmp_path / "input.parquet", row_group_size=7_000)

    rows = nt.read_parquet(tmp_path / "input.parquet").filter((col("a") > -1) | (col("b") > 1))
    difference = col("a") - col("b")
    grouped = rows.group_by("k").agg(rows=nt.count(), n=difference.count(), least=difference.min())

    kept = table.filter((pc.field("a") > -1) | (pc.field("b") > 1))
    # A missing key makes no group.
    kept = kept.filter(pc.field("k").is_valid())
    kept = kept.append_column("d", pc.subtract(kept["a"], kept["b"]))
    expected = kept.group_by("k").aggregate([([], "count_all"), ("d", "count"), ("d", "min")])
    expected = expected.rename_columns(["k", "rows", "n", "least"]).sort_by("k")
    assert grouped.collect().sort_by("k").cast(expected.schema).equals(expected)


def test_results_have_the_types_that_the_verbs_expect(rows: tuple[str, pa.Table]) -> None:
    source, _ = rows
    types = ("int8", "uint16", "int32", "uint64", "float32", "float64")
    key = col("key") + 5  # The smallest is then 0, which every type holds.
    cells = {f"{t}": key.cast(t) for t in types}
    cells |= {f"half_{t}": key.cast(t) / 2 for t in types} | {"bool": key.cast("int32") > 0}
    known = nt.read_parquet(source).select(k=col("unused").cast("int16"), **cells)
    aggregates = {}
    for name in cells:
        value = col(name)
        aggregates |= {f"{name}_max": value.max(), f"{name}_count": value.count()}
        aggregates |= {f"{name}_sum": value.sum(), f"{name}_mean": value.mean()}
    totals = known.group_by("k").agg(**aggregates, rows=nt.count().cast("uint32"))
    assert totals._columns is not None
    expected = {name: column.type for name, column in totals._columns.items()}
    found = {field.name: _dataset._type_name(field.type) for field in totals.collect().schema}
    assert found == expected


def test_the_file_that_is_written_equals_what_collect_returns(
    rows: tuple[str, pa.Table], tmp_path: pathlib.Path
) -> None:
    source, _ = rows
    result = nt.run([totals(source).write_parquet(tmp_path / "out.parquet")], memory="4GB")
    assert result.telemetry.summary.splits_done == 9
    assert result.telemetry.peak("memory.unreturned_bytes") == 0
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
    with pytest.raises(OSError, match="read_parquet: "):
        totals(source + "/none").collect()
    with pytest.raises(ValueError, match="spill: /no/such/folder is no folder"):
        totals(source).collect(spill="/no/such/folder")
    with pytest.raises(NotImplementedError, match="only a local folder can be used"):
        totals(source).collect(spill="s3://bucket/spill")


# What only the files can tell: the mistake, the exception and its message, which begins with the verb.
table, value, key = nt.read_parquet, col("value"), col("key")
MISTAKES: list[tuple[Callable[[str], nt.Dataset | nt.Grouped], type[Exception], str]] = [
    (lambda source: table(source).filter(col("vlue") > 0), ValueError, "filter: there is no column vlue; the columns are unused, value, key"),
    (lambda source: table(source).filter(value), ValueError, "filter: "),
    (lambda source: table(source).filter(key | (value > 0)), ValueError, "filter: "),
    (lambda source: table(source).select("key", "ky"), ValueError, "select: there is no column ky"),
    (lambda source: table(source).select("key", a=key + col("unused")), ValueError, "select: a: .*int64 and int32"),
    (lambda source: table(source).select("key", a=key * 0.5), ValueError, "select: a: .*int64"),
    (lambda source: table(source).group_by("ky"), ValueError, "group_by: there is no column ky"),
    (lambda source: table(source).group_by("value"), NotImplementedError, "group_by: the key value of type float64"),
]  # fmt: skip


@pytest.mark.parametrize(("mistake", "exception", "message"), MISTAKES)
def test_a_mistake_that_the_files_show_names_its_verb_before_data_is_read(
    rows: tuple[str, pa.Table],
    mistake: Callable[[str], nt.Dataset | nt.Grouped],
    exception: type[Exception],
    message: str,
) -> None:
    source, _ = rows
    # Without its data every file still opens, and reading any of it would be another error.
    for path in pathlib.Path(source).iterdir():
        content = path.read_bytes()
        footer = int.from_bytes(content[-8:-4], "little") + 8
        path.write_bytes(b"PAR1" + b"\xff" * (len(content) - footer - 4) + content[-footer:])
    wrong = mistake(source)
    if isinstance(wrong, nt.Dataset):
        wrong = wrong.group_by("key")
    with pytest.raises(exception, match=f"^{message}"):
        wrong.agg(n=nt.count()).collect()


def test_explain_names_columns_and_keys(rows: tuple[str, pa.Table], tmp_path: pathlib.Path) -> None:
    source, _ = rows
    text = nt.explain([totals(source).write_parquet(tmp_path / "out.parquet")], threads=2)
    assert all(
        name in text for name in ("value, key", "sum of value", "from -5 to 299", "out.parquet")
    )
    assert not (tmp_path / "out.parquet").exists()
