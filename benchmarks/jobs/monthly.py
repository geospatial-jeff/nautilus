"""The test ``monthly-means``: a run over many images with little to compute in each, where ``satellite-images`` has few
with much. ``archive.json`` names the scenes, all of one tile in three years. The bands have pixels of 60 metres, so
their files are small."""

from __future__ import annotations

import concurrent.futures
import json
import pathlib

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

import nautilus as nt
from jobs.common import collected, write_expected
from jobs.sentinel import ADDRESS, SOURCE, Sentinel2, copy_images, read
from nautilus import col

SCENES: list[str] = json.loads((pathlib.Path(__file__).parent / "archive.json").read_text())
BANDS = ["coastal", "nir09"]
#: Of the 1830 x 1830 pixels of an image, the ones that a run reads.
WINDOW = nt.Window(400, 400, 1024, 1024)
#: How many files are copied, or read for the expected result, at a time. Most of the time of each is waiting for its
#: server.
TOGETHER = 16


def images(root: str) -> Sentinel2:
    return Sentinel2(SCENES, BANDS, root=root)


def means() -> nt.Dataset:
    """Per month: the mean of each band over all pixels of all scenes, and how many pixels were not missing."""
    months = nt.read_geotiff(images(ADDRESS), window=WINDOW).group_by("month")
    return months.agg(
        coastal=col("coastal").mean(), nir09=col("nir09").mean(), pixels=col("coastal").count()
    )


TESTS = {"monthly-means": collected("monthly-means", means, ["month"])}


def prepare() -> None:
    copy_images(images(SOURCE), images(ADDRESS), TOGETHER)


def expected() -> None:
    def pixels(address: str) -> np.ndarray:
        image = read(address, WINDOW).astype("f4")
        # A band stores 0 where it has no data.
        image[image == 0] = np.nan
        return image

    items = images(SOURCE).items()
    rows = []
    with concurrent.futures.ThreadPoolExecutor(TOGETHER) as threads:
        for month in sorted(set(items["month"].to_pylist())):
            scenes = items.filter(pc.field("month") == month)
            coastal, nir09 = (
                np.stack(list(threads.map(pixels, scenes[band].to_pylist()))) for band in BANDS
            )
            rows.append(
                {
                    "month": month,
                    "coastal": np.nanmean(coastal, dtype="f8"),
                    "nir09": np.nanmean(nir09, dtype="f8"),
                    "pixels": np.count_nonzero(~np.isnan(coastal)),
                }
            )
    write_expected("monthly-means", pa.Table.from_pylist(rows))
