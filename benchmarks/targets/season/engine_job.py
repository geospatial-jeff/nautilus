# Owner: package 2 (Python API and binding).
"""The season with nautilus, from the plan written by hand in the engine."""

import json
import os

import job as jobs
import pyarrow as pa
from user_code import field_raster

from nautilus import _native


def main() -> None:
    job = jobs.load()
    scenes = pa.Table.from_pylist(
        [
            {"month": s.month, "iso_year": s.iso_year, "iso_week": s.iso_week, **s.urls}
            for s in job.scenes
        ]
    )
    arguments = {
        "window": {
            "row": job.row_off,
            "column": job.col_off,
            "height": job.height,
            "width": job.width,
        },
        "monthly": str(job.out / "monthly.zarr"),
        "weekly": str(job.out / "field_week.parquet"),
    }
    fields = _native.raster(field_raster(job.height, job.width), missing=0)
    memory = int(os.environ.get("SEASON_MEMORY_LIMIT", 2_000_000_000))
    _, report = _native.hand_built("season", json.dumps(arguments), [scenes, fields], None, memory)
    if "SEASON_REPORT" in os.environ:
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
