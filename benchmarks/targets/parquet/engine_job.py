# Owner: package 2 (Python API and binding).
"""Sum and count by key with nautilus."""

from typing import Any

import pyarrow as pa

import nautilus as nt
from nautilus import col


def job(source: str, **options: Any) -> pa.Table:
    """``options`` are arguments of the run, in place of the line's own: 8 threads on one process."""
    value = col("value")
    totals = nt.read_parquet(source).group_by("key").agg(total=value.sum(), n=value.count())
    return totals.collect(**{"threads": 8} | options)
