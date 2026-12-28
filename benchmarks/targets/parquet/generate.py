"""Write the Parquet input and its expected result, from the same arrays, so that no engine is trusted for it.

64 files of 4 row groups of 2**20 rows: 2**28 rows. Only 16 files differ; the others are hard links to them,
which keeps the input under 1 GB of disk. The expected sums count each file as often as it is linked.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))
from measure import data_dir

FILES, DISTINCT_FILES = 64, 16
GROUPS, GROUP_ROWS = 4, 1 << 20
FILE_ROWS = GROUPS * GROUP_ROWS
KEYS = 1_000
SEED = 0x5EED


def main() -> None:
    folder = data_dir() / "parquet"
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "input").mkdir(parents=True)
    total, n = np.zeros(KEYS), np.zeros(KEYS, dtype=np.int64)
    for f in range(FILES):
        path = folder / "input" / f"part-{f:04d}.parquet"
        if f >= DISTINCT_FILES:
            os.link(folder / "input" / f"part-{f % DISTINCT_FILES:04d}.parquet", path)
            continue
        rng = np.random.default_rng(SEED + f)
        key = rng.integers(0, KEYS, FILE_ROWS)
        # Quarters add up without rounding, so the sums do not depend on the order of the rows.
        value = rng.integers(0, 10_000, FILE_ROWS) / 4
        unused = rng.integers(0, 1 << 40, FILE_ROWS)
        table = pa.table({"key": key, "value": value, "unused": unused})
        pq.write_table(table, path, row_group_size=GROUP_ROWS)
        total += FILES // DISTINCT_FILES * np.bincount(key, weights=value, minlength=KEYS)
        n += FILES // DISTINCT_FILES * np.bincount(key, minlength=KEYS)
    expected = pa.table({"key": np.arange(KEYS), "total": total, "n": n})
    pq.write_table(expected, folder / "expected.parquet")


if __name__ == "__main__":
    main()
