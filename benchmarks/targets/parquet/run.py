"""Measure the Parquet line: sum and count of a column by 1,000 integer keys over 2**28 rows."""

from __future__ import annotations

import pathlib
import sys

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))
import table_line

if __name__ == "__main__":
    folder = pathlib.Path(__file__).resolve().parent
    sys.exit(table_line.main(folder, {"duckdb": "duckdb_job.py"}, *table_line.LINES["parquet"]))
