"""What the jobs share: what a test is, the bucket, and the expected results.

A run must read its input from the bucket and never from the disk of a pod: the tests are of pods that read over the
network what they share. Nothing of nautilus may have a part in an expected result.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import os
import pathlib
import shutil
import urllib.request
from collections.abc import Callable, Iterable

import numpy as np
import pyarrow as pa
import pyarrow.acero as acero
import pyarrow.compute as pc
import pyarrow.dataset
import pyarrow.fs
import pyarrow.parquet as pq

import nautilus as nt

#: The bucket of the tests, or a folder in one: that of ``run.py --store``.
HOME = os.environ["TESTS_STORE"].rstrip("/")
#: By how much of its size a float may differ from the expected one. The last digits of a sum depend on the order of the
#: cells, which differs from run to run.
TOLERANCE = 1e-9


@dataclasses.dataclass(frozen=True)
class Test:
    #: Does the job, which is what is timed, with these options of ``nautilus.run``. Returns its table, or writes to the
    #: folder, which is empty.
    run: Callable[..., pa.Table | None]
    #: The first difference of what ``run`` wrote or returned from the expected result, or ``None``.
    difference: Callable[[pathlib.Path, pa.Table | None], str | None]
    #: Name under ``expected/`` in S3 if different from the test name.
    expected_key: str | None = None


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

    def copy(pair: tuple[str, str]) -> None:
        url, path = pair[0], path_of(pair[1])
        # The servers of ClickHouse refuse the name that Python gives itself.
        request = urllib.request.Request(url, headers={"User-Agent": "cluster-tests"})
        with urllib.request.urlopen(request) as source:
            size = int(source.headers["Content-Length"])
            if files.get_file_info(path).size == size:
                return
            with files.open_output_stream(path) as target:
                shutil.copyfileobj(source, target, 1 << 23)
        if files.get_file_info(path).size != size:
            raise OSError(f"{url}: the answer ended before its {size} bytes")

    with concurrent.futures.ThreadPoolExecutor(together) as threads:
        list(threads.map(copy, pairs))


def expected_path(test: str) -> str:
    """Where the expected result of a test is in the bucket: a table, or for ``satellite-images`` a folder."""
    return f"{path_of(HOME)}/expected/{test}"


def has_expected(test: str) -> bool:
    places = store().get_file_info([expected_path(test), f"{expected_path(test)}.parquet"])
    return any(place.type != pa.fs.FileType.NotFound for place in places)


def write_expected(test: str, table: pa.Table) -> None:
    pq.write_table(table, f"{expected_path(test)}.parquet", filesystem=store())


def by_pyarrow(
    address: str,
    key: dict[str, pc.Expression],
    sums: dict[str, pc.Expression],
    means: dict[str, pc.Expression] | None = None,
    where: pc.Expression | None = None,
) -> pa.Table:
    """A ``group_by`` over the Parquet files at an address. pyarrow streams them, so they may be larger than memory."""
    means, where = means or {}, pc.scalar(True) if where is None else where
    columns = key | sums | means
    steps = {
        "scan": acero.ScanNodeOptions(
            pa.dataset.dataset(path_of(address), filesystem=store()), columns=columns, filter=where
        ),
        "filter": acero.FilterNodeOptions(where),
        "project": acero.ProjectNodeOptions(list(columns.values()), list(columns)),
        "aggregate": acero.AggregateNodeOptions(
            [(name, "hash_sum", None, name) for name in sums]
            + [(name, "hash_mean", None, name) for name in means],
            keys=list(key),
        ),
    }
    return acero.Declaration.from_sequence(
        [acero.Declaration(name, options) for name, options in steps.items()]
    ).to_table()


def difference(test: str, result: pa.Table, keys: list[str]) -> str | None:
    """The first difference of a table from the expected one of the test, or ``None``. The rows may be in any order."""
    expected = pq.read_table(f"{expected_path(test)}.parquet", filesystem=store())
    if result.num_rows != expected.num_rows:
        return f"{result.num_rows} rows, expected {expected.num_rows}"
    order = [(key, "ascending") for key in keys]
    result, expected = result.sort_by(order), expected.sort_by(order)
    for name in expected.column_names:
        got, want = result[name].to_numpy(), expected[name].to_numpy()
        if want.dtype.kind == "f":
            same = np.isclose(got, want, rtol=TOLERANCE, atol=TOLERANCE, equal_nan=True)
        else:
            same = got == want
        if not same.all():
            at = int(np.argmin(same))
            return f"{name} is {got[at]} in the row {expected.slice(at, 1).to_pylist()[0]}"
    return None
