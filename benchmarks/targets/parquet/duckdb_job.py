"""The reference of the Parquet line."""

from __future__ import annotations

import duckdb
import pyarrow as pa


def job(source: str) -> pa.Table:
    query = (
        f"select key, sum(value) as total, count(value) as n from '{source}/*.parquet' group by key"
    )
    with duckdb.connect() as connection:
        connection.execute("set threads = 8")  # the fast cores of an M2 Pro
        return connection.sql(query).to_arrow_table()
