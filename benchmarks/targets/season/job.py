"""What a program of the season reads before it starts, and how the ones here write output B."""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


@dataclasses.dataclass(frozen=True)
class Scene:
    """One scene. ``urls`` maps "red", "nir" and "scl" to the address of a file."""

    id: str
    month: str
    iso_year: int
    iso_week: int
    urls: dict[str, str]


@dataclasses.dataclass(frozen=True)
class Job:
    """``scenes`` is in time order. The window counts pixels of red and nir; scl has half of each number."""

    scenes: list[Scene]
    row_off: int
    col_off: int
    height: int
    width: int
    out: pathlib.Path


def load() -> Job:
    """Read the job from the environment that ``run.py`` sets."""
    manifest = json.loads(pathlib.Path(os.environ["SEASON_MANIFEST"]).read_text())
    base = os.environ["SEASON_BASE_URL"]
    scenes = [
        Scene(
            id=s["id"],
            month=s["month"],
            iso_year=s["iso_year"],
            iso_week=s["iso_week"],
            urls={name: f"{base}/{band['key']}" for name, band in s["bands"].items()},
        )
        for s in manifest["scenes"]
    ]
    return Job(scenes=scenes, out=pathlib.Path(os.environ["SEASON_OUT"]), **manifest["window_10m"])


def write_fields(weeks: dict[tuple[int, int], tuple], out: pathlib.Path) -> None:
    """Write output B from the sum and the count per field id of each (ISO year, ISO week)."""
    tables = []
    for (year, week), (total, count) in sorted(weeks.items()):
        count = count.astype(np.int64)
        count[0] = 0  # id 0 is the border between fields
        ids = np.flatnonzero(count)
        tables.append(
            pa.table(
                {
                    "iso_year": np.full(len(ids), year, dtype=np.int32),
                    "iso_week": np.full(len(ids), week, dtype=np.int32),
                    "field_id": ids.astype(np.int32),
                    "mean_ndvi": total[ids] / count[ids],
                    "n_clear": count[ids],
                }
            )
        )
    pq.write_table(pa.concat_tables(tables), out / "field_week.parquet")
