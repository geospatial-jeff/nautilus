# Owner: package 2 (Python API and binding).
"""Sum and count by key with nautilus."""

import pyarrow as pa

import nautilus as nt
from nautilus import col


def job(source: str) -> pa.Table:
    value = col("value")
    totals = nt.read_parquet(source).group_by("key").agg(total=value.sum(), n=value.count())
    return totals.collect(threads=8)
