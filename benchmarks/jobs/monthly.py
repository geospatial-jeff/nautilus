"""The test ``monthly-means``: a run over many images with little to compute in each, where ``satellite-images`` has few
with much. ``archive.json`` names the scenes, all of one tile in three years. The bands have pixels of 60 metres, so
their files are small."""

from __future__ import annotations

import collections
import concurrent.futures
import json
import pathlib

import pyarrow as pa

import nautilus as nt
from jobs.common import collected, write_expected
from jobs.sentinel import ADDRESS, SOURCE, copy_images, read
from nautilus import col

SCENES: list[str] = json.loads((pathlib.Path(__file__).parent / "archive.json").read_text())
BANDS = ["coastal", "nir09"]
#: Of the 1830 x 1830 pixels of an image, the ones that a run reads.
WINDOW = nt.Window(400, 400, 1024, 1024)
#: How many files are copied, or read for the expected result, at a time. Most of the time of each is waiting for its
#: server.
TOGETHER = 16


def images(root: str) -> nt.Sentinel2:
    return nt.Sentinel2(SCENES, BANDS, root=root)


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
    def total(address: str) -> tuple[int, int]:
        """The sum and the number of the pixels of an image that are not missing, which 0 means in these files."""
        pixels = read(address, WINDOW)
        return int(pixels.sum(dtype="int64")), int((pixels != 0).sum())

    items = images(SOURCE).items()
    sums: collections.Counter[tuple[str, str]] = collections.Counter()
    counts: collections.Counter[tuple[str, str]] = collections.Counter()
    with concurrent.futures.ThreadPoolExecutor(TOGETHER) as threads:
        for band in BANDS:
            found = threads.map(total, items[band].to_pylist())
            for month, (added, count) in zip(items["month"].to_pylist(), found, strict=True):
                sums[band, month] += added
                counts[band, month] += count
    months = sorted(set(items["month"].to_pylist()))
    result = {band: [sums[band, month] / counts[band, month] for month in months] for band in BANDS}
    pixels = [counts["coastal", month] for month in months]
    write_expected("monthly-means", pa.table({"month": months, **result, "pixels": pixels}))
