"""Self-contained Parquet aggregation job used by ``docker-compose.yml``."""

from __future__ import annotations

import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import nautilus as nt
from nautilus import col


def keyed() -> nt.Dataset:
    folder = Path(os.environ.get("NAUTILUS_BENCH_DIR", "/bench"))
    rows = int(os.environ.get("NAUTILUS_BENCH_ROWS", "1000000"))
    keys = int(os.environ.get("NAUTILUS_BENCH_KEYS", "1000"))
    path = folder / f"keyed_{rows}_{keys}.parquet"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        table = pa.table(
            {
                "key": [i % keys for i in range(rows)],
                "value": [float(i % 100) for i in range(rows)],
            }
        )
        pq.write_table(table, path, row_group_size=max(1, rows // 16))
    return nt.read_parquet(path).group_by("key").agg(total=col("value").sum(), n=nt.count())
