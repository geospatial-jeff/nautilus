"""Compare a result of the Zarr line with the expected one."""

from __future__ import annotations

import pathlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

#: Float sums depend on the order of addition. Adding in float64 stays far inside this; float32 does not.
RELATIVE_TOLERANCE = 1e-9


def difference(result: pa.Table, source: str) -> str | None:
    """The first difference, or ``None``. The rows may be in any order."""
    expected = pq.read_table(pathlib.Path(source).parent / "expected.parquet").sort_by("latitude")
    if set(result.column_names) != set(expected.column_names):
        return f"columns {result.column_names}, expected {expected.column_names}"
    if result.num_rows != expected.num_rows:
        return f"{result.num_rows} rows, expected {expected.num_rows}"
    result = result.sort_by("latitude")
    latitude = expected["latitude"].to_numpy()
    if (result["latitude"].to_numpy() != latitude).any():
        return "the latitudes differ from the store's"
    got, want = result["mean"].to_numpy(), expected["mean"].to_numpy()
    differs = np.flatnonzero(~(np.abs(got - want) <= RELATIVE_TOLERANCE * np.abs(want)))
    if len(differs):
        i = differs[0]
        return f"mean at latitude {latitude[i]}: {got[i]!r}, expected {want[i]!r}"
    return None
