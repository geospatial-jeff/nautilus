"""The test ``crop-moisture``: images of two resolutions, one of them with three bands in a file, and a filter on them.

The scenes and the window are those of ``satellite-images``. The job takes other images of them: near and shortwave
infrared with pixels of 20 metres, and the picture for the eye, whose red, green and blue have pixels of 10 metres.
"""

from __future__ import annotations

import concurrent.futures
from collections.abc import Mapping

import numpy as np
import pyarrow as pa

import nautilus as nt
from jobs.common import collected, write_expected
from jobs.sentinel import ADDRESS, SCENES, SOURCE, WINDOW, copy_images, field_raster, read
from nautilus import col

#: The files of a scene that the job reads.
FILES = {"picture": "TCI", "nir": "B8A", "swir": "B11"}
#: What a band stores is reflectance times 10,000.
SCALE = 0.0001
#: A pixel is taken for cloud if red, green and blue are all above it, and for water if both infrareds are below theirs.
WHITE, WATER_NIR, WATER_SWIR = 220, 0.15, 0.1


class Images:
    """The images of the job below ``root``, as an ``ImageSource``."""

    def __init__(self, root: str) -> None:
        self._root = root

    def items(self) -> pa.Table:
        # The scenes have more bands than the job takes; any one tells their folders and months.
        known = nt.Sentinel2(SCENES, ["nir08"], root=self._root).items()
        folders = [address.rpartition("/")[0] for address in known["nir08"].to_pylist()]
        images = {
            name: [f"{folder}/{file}.tif" for folder in folders] for name, file in FILES.items()
        }
        return pa.table({"month": known["month"], **images})

    def bands(self) -> Mapping[str, nt.Band]:
        colors = {
            name: nt.Band("picture", sample=sample, missing=0)
            for sample, name in enumerate(("red", "green", "blue"), 1)
        }
        return colors | {name: nt.Band(name, missing=0, scale=SCALE) for name in ("nir", "swir")}


def moisture() -> nt.Dataset:
    """Per month and field, without clouds and water: the lowest and the mean moisture index, and its pixels."""
    pixels = nt.read_geotiff(Images(ADDRESS), window=WINDOW)
    is_cloud = (col("red") > WHITE) & (col("green") > WHITE) & (col("blue") > WHITE)
    is_land = (col("nir") > WATER_NIR) | (col("swir") > WATER_SWIR)
    fields = nt.raster(field_raster(WINDOW), missing=0)
    index = (col("nir") - col("swir")) / (col("nir") + col("swir"))
    kept = pixels.filter(~is_cloud & is_land).select("month", field=fields, moisture=index)
    value = col("moisture")
    return kept.group_by("month", "field").agg(
        driest=value.min(), mean=value.mean(), pixels=value.count()
    )


TESTS = {"crop-moisture": collected("crop-moisture", moisture, ["month", "field"])}


def prepare() -> None:
    copy_images(Images(SOURCE), Images(ADDRESS), 4)


def expected() -> None:
    fields = field_raster(WINDOW).ravel()
    size = int(fields.max()) + 1
    coarse = nt.Window(
        *(side // 2 for side in (WINDOW.row, WINDOW.column, WINDOW.height, WINDOW.width))
    )

    def scene(images: dict[str, str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per field: the sum of the index, its pixels and the lowest."""
        picture = read(images["picture"], WINDOW, [1, 2, 3])
        nir, swir = (
            read(images[name], coarse).repeat(2, axis=0).repeat(2, axis=1) * np.float32(SCALE)
            for name in ("nir", "swir")
        )
        # A color that is missing leaves it open whether the pixel is cloud, unless another is dark. Such a pixel is
        # dropped, and so is one that has both infrareds missing or one missing and the other dark.
        is_clear = ((picture > 0) & (picture <= WHITE)).any(axis=0)
        is_land = (nir > np.float32(WATER_NIR)) | (swir > np.float32(WATER_SWIR))
        kept = (is_clear & is_land & (nir > 0) & (swir > 0)).ravel() & (fields > 0)
        nir, swir, of = nir.ravel()[kept], swir.ravel()[kept], fields[kept]
        index = (nir - swir) / (nir + swir)
        lowest = np.full(size, np.inf, "f4")
        np.minimum.at(lowest, of, index)
        return np.bincount(of, index.astype("f8"), size), np.bincount(of, minlength=size), lowest

    scenes = Images(SOURCE).items().to_pylist()
    months: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    with concurrent.futures.ThreadPoolExecutor(4) as threads:
        for images, found in zip(scenes, threads.map(scene, scenes), strict=True):
            months.setdefault(images["month"], []).append(found)
    tables = []
    for month, parts in months.items():
        totals, pixels, lowest = zip(*parts, strict=True)
        total, count = np.sum(totals, axis=0), np.sum(pixels, axis=0)
        at = np.flatnonzero(count)
        columns = {
            "month": [month] * len(at),
            "field": at.astype("i4"),
            "driest": np.min(lowest, axis=0)[at],
            "mean": total[at] / count[at],
            "pixels": count[at],
        }
        tables.append(pa.table(columns))
    write_expected("crop-moisture", pa.concat_tables(tables))
