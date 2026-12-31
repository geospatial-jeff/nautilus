"""What a program of the season reads before it starts, and how the ones here write output B."""

from __future__ import annotations

import dataclasses
import datetime
import json
import os
import pathlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


@dataclasses.dataclass(frozen=True)
class Scene:
    """One scene. ``keys`` maps "red" and "nir" to the name of a file in the bucket."""

    id: str
    month: str
    iso_year: int
    iso_week: int
    keys: dict[str, str]


@dataclasses.dataclass(frozen=True)
class Job:
    """``scenes`` is in time order, and ``base`` is the address of the bucket that has their files."""

    scenes: list[Scene]
    base: str
    row_off: int
    col_off: int
    height: int
    width: int
    out: pathlib.Path

    def url(self, scene: Scene, band: str) -> str:
        return f"{self.base}/{scene.keys[band]}"


def scene_of(id: str) -> Scene:
    """What the id of a scene tells. ``S2B_14TPL_20230517_0_L2A`` is of tile 14TPL, taken on 2023-05-17."""
    _, tile, taken, _, _ = id.split("_")
    date = datetime.date.fromisoformat(taken)
    week = date.isocalendar()
    place = f"{tile[:-3]}/{tile[-3]}/{tile[-2:]}"
    folder = f"sentinel-s2-l2a-cogs/{place}/{date.year}/{date.month}/{id}"
    return Scene(
        id=id,
        month=f"{date:%Y-%m}",
        iso_year=week.year,
        iso_week=week.week,
        keys={"red": f"{folder}/B04.tif", "nir": f"{folder}/B08.tif"},
    )


def load() -> Job:
    """Read the job from the environment that ``run.py`` sets."""
    manifest = json.loads(pathlib.Path(os.environ["SEASON_MANIFEST"]).read_text())
    return Job(
        scenes=[scene_of(scene["id"]) for scene in manifest["scenes"]],
        base=os.environ["SEASON_BASE_URL"],
        out=pathlib.Path(os.environ["SEASON_OUT"]),
        **manifest["window_10m"],
    )


def write_fields(weeks: dict[tuple[int, int], tuple], out: pathlib.Path) -> None:
    """Write output B from the sum and the count per field id of each (ISO year, ISO week)."""
    tables = []
    for (year, week), sums in sorted(weeks.items()):
        total, count = (each[1:] for each in sums)  # id 0 is the border between fields
        empty = count == 0
        mean = np.divide(total, count, out=np.zeros(len(total)), where=~empty)
        tables.append(
            pa.table(
                {
                    "iso_year": np.full(len(mean), year, dtype=np.int32),
                    "iso_week": np.full(len(mean), week, dtype=np.int32),
                    "field_id": np.arange(1, len(mean) + 1, dtype=np.int32),
                    "mean_ndvi": pa.array(mean, mask=empty),
                    "pixels": count.astype(np.int64),
                }
            )
        )
    pq.write_table(pa.concat_tables(tables), out / "field_week.parquet")
