"""The test ``crop-moisture``: the mean moisture index of every field in each month."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyarrow as pa

import nautilus as nt
from jobs.common import collected, write_expected
from jobs.sentinel import ADDRESS, SCENES, SOURCE, Sentinel2, copy_images, read
from nautilus import col

#: In the pixels of 20 metres that both bands have.
WINDOW = nt.Window(2048, 2048, 3072, 3072)
#: The fields are squares of this many pixels on a side, numbered row by row.
SIDE = 24
ROWS, COLUMNS = WINDOW.height // SIDE, WINDOW.width // SIDE


def images(root: str) -> Sentinel2:
    return Sentinel2(SCENES, ["nir08", "swir16"], root=root)


def moisture() -> nt.Dataset:
    numbers = np.arange(ROWS * COLUMNS, dtype="int32").reshape(ROWS, COLUMNS)
    fields = nt.raster(numbers.repeat(SIDE, axis=0).repeat(SIDE, axis=1))
    nir, swir = col("nir08").cast("float32"), col("swir16").cast("float32")
    pixels = nt.read_geotiff(images(ADDRESS), window=WINDOW)
    index = pixels.select("month", field=fields, moisture=(nir - swir) / (nir + swir))
    return index.group_by("month", "field").agg(moisture=col("moisture").mean())


TESTS = {"crop-moisture": collected("crop-moisture", moisture, ["month", "field"])}


def prepare() -> None:
    copy_images(images(SOURCE), images(ADDRESS), 4)


def expected() -> None:
    def moisture(scene: dict[str, Any]) -> np.ndarray:
        nir, swir = (read(scene[band], WINDOW).astype("f4") for band in ("nir08", "swir16"))
        # A band stores 0 where it has no data.
        nir[nir == 0] = swir[swir == 0] = np.nan
        return ((nir - swir) / (nir + swir)).reshape(ROWS, SIDE, COLUMNS, SIDE)

    scenes = images(SOURCE).items().to_pylist()
    tables = []
    for month in {scene["month"] for scene in scenes}:
        index = np.stack([moisture(scene) for scene in scenes if scene["month"] == month])
        means = np.nanmean(index, axis=(0, 2, 4), dtype="f8").ravel()
        fields = np.arange(len(means), dtype="int32")
        columns = {"month": [month] * len(means), "field": fields, "moisture": means}
        tables.append(pa.table(columns))
    write_expected("crop-moisture", pa.concat_tables(tables))
