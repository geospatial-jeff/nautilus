"""Write the inputs of the cluster tests and their expected results: ``generate.py FOLDER [STAMP]``.

Every pod of a test runs this, because every process of a run opens the input itself, and a daemon refuses a
run whose files are not laid out as the caller's are. So the files must come out the same in every pod: every
random number here is seeded, and nothing is used but pyarrow, which is all the nautilus image has.

An input is a folder of Parquet files with the columns ``key`` (int64) and ``value`` (float64). Most of its
names are hard links, because a test needs billions of rows to run for seconds and a pod has no room for them.
Neighbouring names are links to different files wherever the test allows it, so that a split which is read
twice, or not at all, changes the result.

The expected result of an input is computed with pyarrow from the files that differ and the number of names
each has. The values are quarters, so their sums are exact in whatever order they are added, and a result is
right only if it is equal.

``STAMP`` is written to ``FOLDER/stamp`` at the end, and the stamp of earlier inputs is removed at the start, so
a folder with a stamp has whole inputs. ``run.py`` chooses the stamp.
"""

from __future__ import annotations

import collections
import os
import pathlib
import shutil
import sys

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

#: Rows of a file and of each of its row groups, and the same of a small file. Nautilus reads a row group as one
#: split, so both kinds of file have 8 splits, and those of a small file have a sixteenth of the rows.
FILE_ROWS, GROUP_ROWS, SMALL_ROWS, SMALL_GROUP_ROWS = 1 << 23, 1 << 20, 1 << 19, 1 << 16
#: How many keys the files of each kind have together. The job keeps a sum and a count for every key from the
#: lowest to the highest, 16 bytes each, in every thread: 0.5 MB with ``MANY``. More keys in no order make four
#: pods on a kind cluster, whose nodes share the caches of one machine, slow each other: with 16 times as many,
#: each took up to half as long again for a row as one pod alone, so the four could not be four times as fast
#: whatever the engine did. ``SORTED`` can be that large, because rows in the order of their keys fill one place
#: after the next.
FEW, MANY, SORTED = 1000, 1 << 15, 1 << 19
#: How many files of each kind are written. The others are links.
FEW_FILES, MANY_FILES, SORTED_FILES, SMALL_FILES = 8, 4, 16, 4
#: How many names each input has, which sets how long its test runs. ``uneven-splits`` has ``UNEVEN_NAMES`` files
#: and then as many small ones.
FEW_NAMES, MANY_NAMES, SORTED_NAMES, UNEVEN_NAMES = 568, 348, 336, 576
SEED = 0xC1A5


def main() -> None:
    folder = pathlib.Path(sys.argv[1])
    (folder / "stamp").unlink(missing_ok=True)
    files = folder / "files"
    # Also the files of an earlier call, which may have been written with other constants.
    shutil.rmtree(files, ignore_errors=True)
    files.mkdir(parents=True)
    few = [_random(files / f"few-{at}.parquet", FEW, SEED + at) for at in range(FEW_FILES)]
    many = [
        _random(files / f"many-{at}.parquet", MANY, SEED + 100 + at) for at in range(MANY_FILES)
    ]
    ordered = [
        _sorted(files / f"sorted-{at:02}.parquet", at, SEED + 200 + at)
        for at in range(SORTED_FILES)
    ]
    small = [
        _random(files / f"small-{at}.parquet", FEW, SEED + 300 + at, SMALL_ROWS, SMALL_GROUP_ROWS)
        for at in range(SMALL_FILES)
    ]
    inputs = {
        "few-keys": [few[name % FEW_FILES] for name in range(FEW_NAMES)],
        "many-keys": [many[name % MANY_FILES] for name in range(MANY_NAMES)],
        # All names of one file before those of the next: the keys rise along the input.
        "sorted-keys": [
            ordered[name * SORTED_FILES // SORTED_NAMES] for name in range(SORTED_NAMES)
        ],
        "uneven-splits": [few[name % FEW_FILES] for name in range(UNEVEN_NAMES)]
        + [small[name % SMALL_FILES] for name in range(UNEVEN_NAMES)],
    }
    totals: dict[pathlib.Path, pa.Table] = {}
    for test, names in inputs.items():
        target = folder / test
        shutil.rmtree(target, ignore_errors=True)
        (target / "input").mkdir(parents=True)
        for number, file in enumerate(names):
            os.link(file, target / "input" / f"part-{number:04}.parquet")
        for file in set(names) - set(totals):
            totals[file] = _totals(pq.read_table(file))
        parts = [_times(totals[file], count) for file, count in collections.Counter(names).items()]
        summed = pa.concat_tables(parts).rename_columns(["key", "value", "n"])
        pq.write_table(_totals(summed, counted="n").sort_by("key"), target / "expected.parquet")
    if len(sys.argv) > 2:
        (folder / "stamp").write_text(sys.argv[2])


def _random(
    path: pathlib.Path, keys: int, seed: int, rows: int = FILE_ROWS, group_rows: int = GROUP_ROWS
) -> pathlib.Path:
    """A file whose rows have one of ``keys`` keys each, in no order."""
    random = pc.multiply(pc.random(rows, initializer=seed), float(keys))
    return _write(path, pc.cast(pc.floor(random), pa.int64()), seed, group_rows)


def _sorted(path: pathlib.Path, number: int, seed: int) -> pathlib.Path:
    """The file ``number`` of the sorted ones: its share of the ``SORTED`` keys in order, each on as many rows
    as the next. The keys of a file are above those of the file before."""
    keys = SORTED // SORTED_FILES
    row = pc.cumulative_sum(pa.repeat(pa.scalar(1, pa.int64()), FILE_ROWS))
    key = pc.add(pc.divide(pc.subtract(row, 1), FILE_ROWS // keys), number * keys)
    return _write(path, key, seed)


def _write(
    path: pathlib.Path, key: pa.Array, seed: int, group_rows: int = GROUP_ROWS
) -> pathlib.Path:
    """Writes ``key`` and a value for each row."""
    random = pc.random(len(key), initializer=seed + 1000)
    quarters = pc.multiply(pc.floor(pc.multiply(random, 1024.0)), 0.25)
    pq.write_table(pa.table({"key": key, "value": quarters}), path, row_group_size=group_rows)
    return path


def _totals(table: pa.Table, counted: str = "value") -> pa.Table:
    """Sum and count of ``value`` by ``key``, as the columns ``key``, ``total`` and ``n``. With ``counted`` the
    column of counts that are added up in place of counting rows."""
    how = "count" if counted == "value" else "sum"
    summed = table.group_by("key").aggregate([("value", "sum"), (counted, how)])
    names = ["key", "value_sum", f"{counted}_{how}"]
    return summed.select(names).rename_columns(["key", "total", "n"])


def _times(totals: pa.Table, count: int) -> pa.Table:
    """The totals of a file that the input has under ``count`` names."""
    return pa.table(
        {
            "key": totals["key"],
            "total": pc.multiply(totals["total"], float(count)),
            "n": pc.multiply(totals["n"], count),
        }
    )


if __name__ == "__main__":
    main()
