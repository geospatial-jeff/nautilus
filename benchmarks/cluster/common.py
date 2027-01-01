"""What the programs of the cluster tests share: what a test is, the bucket, and the comparison of a result.

Every test but ``satellite-images`` is a :class:`Test` in the ``TESTS`` of one of the modules here, and ``job.py`` runs
it. Its input and its expected result are in a bucket and nowhere else. No input may be copied to the disk of a pod: the
tests are of pods that read over the network what they share. Nothing of nautilus may have a part in an expected result.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import hashlib
import os
import pathlib
import sys
import urllib.request
from collections.abc import Callable, Iterable
from typing import Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs
import pyarrow.parquet as pq

import nautilus as nt

#: The bucket of the tests, or a folder in one: that of ``run.py --store``, which tells it through this variable.
HOME = os.environ["TESTS_STORE"].rstrip("/")
EXPECTED = f"{HOME}/expected"
#: By how much of its size a float may differ from the expected one. The last digits of a sum depend on the order of the
#: cells, which differs from run to run.
TOLERANCE = 1e-9


@dataclasses.dataclass(frozen=True)
class Test:
    #: Makes the job. It is called inside the measured time.
    dataset: Callable[[], nt.Dataset]
    #: The columns that tell the rows of the result apart.
    keys: list[str]
    #: Where the result goes: back to the program, or into a file of this kind on the calling pod. The module of a test
    #: that writes ``zarr`` has a ``read_grid``, which makes a table of it.
    output: Literal["table", "parquet", "zarr"] = "table"


def store() -> pa.fs.S3FileSystem:
    """The bucket as pyarrow reaches it, with the credentials that the cluster gives the pod."""
    # pyarrow gives up on a request that moves no byte for 3 seconds, and copying takes longer than that at times.
    return pa.fs.S3FileSystem(region=os.environ.get("AWS_REGION"), request_timeout=60)


def path_of(address: str) -> str:
    """An ``s3://`` address as pyarrow names it: the bucket and the name in it."""
    return address.removeprefix("s3://")


def copy(files: pa.fs.FileSystem, url: str, address: str) -> int:
    """Copies the file at a URL to an address in the bucket, unless all of it is there. Returns the bytes it
    copied."""
    path = path_of(address)
    # The servers of ClickHouse refuse the name that Python gives itself.
    named = {"User-Agent": "cluster-tests"}
    ask = urllib.request.Request(url, method="HEAD", headers=named)
    with urllib.request.urlopen(ask) as head:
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
    return copied


def copy_all(files: pa.fs.FileSystem, pairs: Iterable[tuple[str, str]], together: int) -> None:
    """Copies each URL to its address, ``together`` at a time."""
    with concurrent.futures.ThreadPoolExecutor(together) as threads:
        copied = sum(threads.map(lambda pair: copy(files, *pair), pairs))
    print(f"copied {copied / 1e9:.1f} GB", file=sys.stderr, flush=True)


def read_expected(test: str) -> pa.Table:
    return pq.read_table(f"{path_of(EXPECTED)}/{test}.parquet", filesystem=store())


def write_expected(files: pa.fs.FileSystem, test: str, table: pa.Table) -> None:
    pq.write_table(table, f"{path_of(EXPECTED)}/{test}.parquet", filesystem=files)


def keep_expected(
    files: pa.fs.FileSystem, program: str, input: str, make: Callable[[], dict[str, pa.Table]]
) -> None:
    """Writes the expected result of each test of a program, which ``make`` computes, unless those in the bucket are of
    this version of the program and of this input. ``program`` is its ``__file__``, and ``input`` tells one input from
    another."""
    source = pathlib.Path(program)
    digest = hashlib.sha256(input.encode() + source.read_bytes()).hexdigest()
    stamp = f"{path_of(EXPECTED)}/{source.stem}.stamp"
    if files.get_file_info(stamp).type == pa.fs.FileType.File:
        with files.open_input_stream(stamp) as written:
            if written.read().decode() == digest:
                return
        # Removed first and written last, so that results of another input are never taken for these.
        files.delete_file(stamp)
    for test, table in make().items():
        write_expected(files, test, table)
    with files.open_output_stream(stamp) as written:
        written.write(digest.encode())
    print(f"wrote the expected results of {source.name}", file=sys.stderr, flush=True)


def listing(files: pa.fs.FileSystem, address: str) -> list[tuple[str, int]]:
    """The names and sizes of the objects of a folder in the bucket, in order."""
    found = files.get_file_info(pa.fs.FileSelector(path_of(address)))
    return sorted((info.base_name, info.size) for info in found)


def difference(result: pa.Table, expected: pa.Table, keys: list[str]) -> str | None:
    """The first difference between a result and the expected one, or ``None``. The rows of both may be in any order.
    Floats that are no key may differ by :data:`TOLERANCE`."""
    if set(result.column_names) != set(expected.column_names):
        return f"columns {result.column_names}, expected {expected.column_names}"
    if result.num_rows != expected.num_rows:
        return f"{result.num_rows} rows, expected {expected.num_rows}"
    by = [(key, "ascending") for key in keys]
    got_order, want_order = pc.sort_indices(result, by), pc.sort_indices(expected, by)
    for name in [*keys, *(name for name in expected.column_names if name not in keys)]:
        # One column at a time: sorted copies of two tables of ten million rows do not fit into a pod.
        got = result[name].combine_chunks().take(got_order)
        want = expected[name].combine_chunks().take(want_order)
        same = np.asarray(pc.equal(pc.is_null(got), pc.is_null(want)))
        if pa.types.is_floating(want.type) and name not in keys:
            a, b = (pc.fill_null(pc.cast(each, pa.float64()), 0.0) for each in (got, want))
            a, b = np.asarray(a), np.asarray(b)
            same &= np.abs(a - b) <= TOLERANCE * np.maximum(1.0, np.maximum(np.abs(a), np.abs(b)))
        else:
            same &= np.asarray(pc.fill_null(pc.equal(got, pc.cast(want, got.type)), True))
        if not same.all():
            at = int(np.argmin(same))
            row = {key: expected[key][want_order[at].as_py()].as_py() for key in keys}
            return f"{name} of {row}: {got[at].as_py()}, expected {want[at].as_py()}"
    return None


def command(prepare: Callable[[], None], expected: Callable[[], None] | None = None) -> None:
    """The command line of a program: ``prepare``, and ``expected`` if it has one."""
    calls = {"prepare": prepare} | ({"expected": expected} if expected else {})
    if len(sys.argv) != 2 or sys.argv[1] not in calls:
        sys.exit(f"usage: {pathlib.Path(sys.argv[0]).name} {' | '.join(calls)}")
    calls[sys.argv[1]]()
