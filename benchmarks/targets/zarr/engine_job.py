# Owner: package 2 (Python API and binding).
"""Mean per latitude with nautilus, from the plan written by hand in the engine."""

import json

import pyarrow as pa

from nautilus import _native


def job(source: str) -> pa.Table:
    tables, _ = _native.hand_built("zarr", json.dumps({"path": source}), [], 8, None)
    return pa.table(tables[0])
