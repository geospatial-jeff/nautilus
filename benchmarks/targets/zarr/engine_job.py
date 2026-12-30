# Owner: package 2 (Python API and binding).
"""Mean per latitude with nautilus."""

from typing import Any

import pyarrow as pa

import nautilus as nt
from nautilus import col


def job(source: str, **options: Any) -> pa.Table:
    """``options`` are arguments of the run, in place of the line's own: 8 threads on one process."""
    means = nt.read_zarr(source).group_by("latitude").agg(mean=col("temperature").mean())
    return means.collect(**{"threads": 8} | options)
