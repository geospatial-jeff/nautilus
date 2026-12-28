"""The reference of the Zarr line: the loop that a user of zarr and numpy writes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import zarr


def job(source: str) -> pa.Table:
    group = zarr.open_group(source, mode="r")
    field = group["temperature"]

    def total(hour: int) -> np.ndarray:
        return field[hour].sum(axis=1, dtype=np.float64)

    with ThreadPoolExecutor(8) as pool:
        mean = sum(pool.map(total, range(field.shape[0]))) / (field.shape[0] * field.shape[2])
    return pa.table({"latitude": group["latitude"][:], "mean": mean})
