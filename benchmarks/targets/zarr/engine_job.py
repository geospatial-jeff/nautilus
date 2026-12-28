# Owner: package 2 (Python API and binding).
"""Mean per latitude with nautilus."""

import pyarrow as pa

import nautilus as nt
from nautilus import col


def job(source: str) -> pa.Table:
    means = nt.read_zarr(source).group_by("latitude").agg(mean=col("temperature").mean())
    return means.collect(threads=8)
