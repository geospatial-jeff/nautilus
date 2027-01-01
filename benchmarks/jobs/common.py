"""What the jobs share: what a test is, the bucket, and the expected results.

Inputs and expected results are in a bucket and nowhere else. No input may be copied to the disk of a pod: the tests are
of pods that read over the network what they share. Nothing of nautilus may have a part in an expected result.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import os
import pathlib
import sys
import urllib.request
from collections.abc import Callable, Iterable
from typing import Any, Protocol

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs
import pyarrow.parquet as pq

import nautilus as nt

#: The bucket of the tests, or a folder in one: that of ``run.py --store``.
HOME = os.environ["TESTS_STORE"].rstrip("/")
#: By how much of its size a float may differ from the expected one. The last digits of a sum depend on the order of the
#: cells, which differs from run to run.
TOLERANCE = 1e-9


class Run(Protocol):
    def __call__(self, folder: pathlib.Path, **options: Any) -> pa.Table | None: ...


@dataclasses.dataclass(frozen=True)
class Test:
    #: Does the job, which is what is timed, with these options of ``nautilus.run``. Returns its table, or writes to the
    #: folder, which is empty.
    run: Run
    #: The first difference of what ``run`` wrote or returned from the expected result, or ``None``.
    difference: Callable[[pathlib.Path, pa.Table | None], str | None]


def collected(name: str, job: Callable[[], nt.Dataset], keys: list[str]) -> Test:
    """A test whose result comes back as a table. ``keys`` are the columns that tell its rows apart."""
    return Test(
        lambda _, **options: job().collect(**options),
        lambda _, table: difference(name, table, keys),
    )


def store() -> pa.fs.S3FileSystem:
    """The bucket as pyarrow reaches it, with the credentials that the cluster gives the pod."""
    # pyarrow gives up on a request that moves no byte for 3 seconds, and copying takes longer than that at times.
    return pa.fs.S3FileSystem(region=os.environ.get("AWS_REGION"), request_timeout=60)


def path_of(address: str) -> str:
    """An ``s3://`` address as pyarrow names it: the bucket and the name in it."""
    return address.removeprefix("s3://")


def copy_all(pairs: Iterable[tuple[str, str]], together: int) -> None:
    """Copies the file at each URL to its address in the bucket, ``together`` at a time, unless all of it is there."""
    files = store()

    def copy(pair: tuple[str, str]) -> int:
        url, path = pair[0], path_of(pair[1])
        # The servers of ClickHouse refuse the name that Python gives itself.
        named = {"User-Agent": "cluster-tests"}
        with urllib.request.urlopen(
            urllib.request.Request(url, method="HEAD", headers=named)
        ) as head:
            size = int(head.headers["Content-Length"])
        if files.get_file_info(path).size == size:
            return 0
        copied = 0
        whole = urllib.request.Request(url, headers=named)
        with urllib.request.urlopen(whole) as source, files.open_output_stream(path) as target:
            while block := source.read(1 << 23):
                target.write(block)
                copied += len(block)
        if copied != size:
            # The next call finds the size wrong and copies again.
            raise OSError(f"{url}: the answer ended after {copied} of {size} bytes")
        return size

    with concurrent.futures.ThreadPoolExecutor(together) as threads:
        copied = sum(threads.map(copy, pairs))
    print(f"copied {copied / 1e9:.1f} GB", file=sys.stderr, flush=True)


def expected_path(test: str) -> str:
    """Where the expected result of a test is in the bucket: a table, or for ``satellite-images`` a folder."""
    return f"{path_of(HOME)}/expected/{test}"


def has_expected(test: str) -> bool:
    places = store().get_file_info([expected_path(test), f"{expected_path(test)}.parquet"])
    return any(place.type != pa.fs.FileType.NotFound for place in places)


def write_expected(test: str, table: pa.Table) -> None:
    pq.write_table(table, f"{expected_path(test)}.parquet", filesystem=store())
    print(f"wrote the expected result of {test}", file=sys.stderr, flush=True)


def totals(tables: Iterable[pa.Table], key: str, columns: list[str]) -> pa.Table:
    """Per key of all tables together, with pyarrow: ``count_all``, the number of rows, and of each column ``X_sum`` and
    ``X_count``, the sum and the number of its values. The tables are taken one at a time, so they may be larger than
    memory together."""
    each = [(column, how) for column in columns for how in ("sum", "count")]
    parts = [table.group_by(key).aggregate([([], "count_all"), *each]) for table in tables]
    names = [name for name in parts[0].column_names if name != key]
    merged = pa.concat_tables(parts).group_by(key).aggregate([(name, "sum") for name in names])
    return merged.rename_columns({f"{name}_sum": name for name in names})


def mean(found: pa.Table, column: str) -> pa.ChunkedArray:
    """The mean of a column of :func:`totals`."""
    total, count = (pc.cast(found[f"{column}_{how}"], pa.float64()) for how in ("sum", "count"))
    return pc.divide(total, count)


def difference(test: str, result: pa.Table, keys: list[str]) -> str | None:
    """The first difference of a table from the expected one of the test, or ``None``. The rows may be in any order.
    Floats that are no key may differ by :data:`TOLERANCE`."""
    expected = pq.read_table(f"{expected_path(test)}.parquet", filesystem=store())
    if set(result.column_names) != set(expected.column_names):
        return f"columns {result.column_names}, expected {expected.column_names}"
    if result.num_rows != expected.num_rows:
        return f"{result.num_rows} rows, expected {expected.num_rows}"
    order = [(key, "ascending") for key in keys]
    result, expected = result.sort_by(order), expected.sort_by(order)
    for name in [*keys, *(name for name in expected.column_names if name not in keys)]:
        got, want = result[name].combine_chunks(), expected[name].combine_chunks()
        same = np.asarray(pc.equal(pc.is_null(got), pc.is_null(want)))
        if pa.types.is_floating(want.type) and name not in keys:
            a, b = (pc.fill_null(pc.cast(each, pa.float64()), 0.0) for each in (got, want))
            a, b = np.asarray(a), np.asarray(b)
            same &= np.abs(a - b) <= TOLERANCE * np.maximum(1.0, np.maximum(np.abs(a), np.abs(b)))
        else:
            same &= np.asarray(pc.fill_null(pc.equal(got, pc.cast(want, got.type)), True))
        if not same.all():
            at = int(np.argmin(same))
            row = {key: expected[key][at].as_py() for key in keys}
            return f"{name} of {row}: {got[at].as_py()}, expected {want[at].as_py()}"
    return None
