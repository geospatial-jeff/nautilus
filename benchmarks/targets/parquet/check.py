"""Compare a result of the Parquet line with the expected one. Both the sums and the counts must be exact."""

from __future__ import annotations

import pathlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def difference(result: pa.Table, source: str) -> str | None:
    """The first difference, or ``None``. The rows may be in any order."""
    expected = pq.read_table(pathlib.Path(source).parent / "expected.parquet")
    if set(result.column_names) != set(expected.column_names):
        return f"columns {result.column_names}, expected {expected.column_names}"
    if result.num_rows != expected.num_rows:
        return f"{result.num_rows} rows, expected {expected.num_rows}"
    result = result.sort_by("key")
    for name in expected.column_names:
        got, want = result[name].to_numpy(), expected[name].to_numpy()
        differs = np.flatnonzero(got != want)
        if len(differs):
            i = differs[0]
            return f"{name} of key {expected['key'][i]}: {got[i]}, expected {want[i]}"
    return None
