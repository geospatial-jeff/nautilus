"""The test ``crop-moisture``: images of two resolutions, one of them with three bands in a file, and a filter on them.

- ``moisture.py prepare`` runs in the calling pod before the first run and copies to the bucket the images that it lacks.
- ``moisture.py expected`` computes the expected result and puts it in the bucket. It needs rasterio, so it runs on the
  machine of a developer, as that of ``monthly.py`` does.

The scenes and the window are those of ``satellite-images``. The job takes other images of them: near and shortwave
infrared with pixels of 20 metres, and the picture for the eye, whose red, green and blue have pixels of 10 metres.

The expected result is what rasterio and numpy compute from the public files.
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
from collections.abc import Mapping

import numpy as np
import pyarrow as pa
from common import Test, command, copy_all, store, write_expected
from satellite import ADDRESS, PROGRAMS, SCENES, SOURCE

import nautilus as nt
from nautilus import col

sys.path.append(str(PROGRAMS))
from user_code import field_raster  # noqa: E402

TEST = "crop-moisture"
#: The files of a scene that the job reads.
FILES = {"picture": "TCI", "nir": "B8A", "swir": "B11"}
#: What a band stores is reflectance times 10,000.
SCALE = 0.0001
#: A pixel is taken for cloud if red, green and blue are all above it, and for water if both infrareds are below theirs.
WHITE, WATER_NIR, WATER_SWIR = 220, 0.15, 0.1
_JOB = json.loads(SCENES.read_text())
WINDOW = nt.Window(
    *(_JOB["window_10m"][side] for side in ("row_off", "col_off", "height", "width"))
)


class Scenes:
    """The images of the job below ``root``, as an ``ImageSource``."""

    def __init__(self, root: str) -> None:
        self._root = root

    def items(self) -> pa.Table:
        ids = [scene["id"] for scene in _JOB["scenes"]]
        # The scenes have more bands than the job takes; any one tells their folders and months.
        known = nt.Sentinel2(ids, ["nir08"], root=self._root).items()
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


def by_field() -> nt.Dataset:
    """Per month and field, without clouds and water: the lowest and the mean moisture index, and its pixels."""
    pixels = nt.read_geotiff(Scenes(ADDRESS), window=WINDOW)
    is_cloud = (col("red") > WHITE) & (col("green") > WHITE) & (col("blue") > WHITE)
    is_land = (col("nir") > WATER_NIR) | (col("swir") > WATER_SWIR)
    fields = nt.raster(field_raster(WINDOW.height, WINDOW.width), missing=0)
    index = (col("nir") - col("swir")) / (col("nir") + col("swir"))
    kept = pixels.filter(~is_cloud & is_land).select("month", field=fields, moisture=index)
    value = col("moisture")
    return kept.group_by("month", "field").agg(
        driest=value.min(), mean=value.mean(), pixels=value.count()
    )


TESTS = {TEST: Test(by_field, ["month", "field"])}


def prepare() -> None:
    public, ours = (Scenes(root).items() for root in (SOURCE, ADDRESS))
    pairs = [
        pair
        for name in FILES
        for pair in zip(public[name].to_pylist(), ours[name].to_pylist(), strict=True)
    ]
    copy_all(store(), pairs, 4)


def expected() -> None:
    import rasterio
    import rasterio.windows

    def read(address: str, bands: list[int], finer: int) -> np.ndarray:
        """The window of an image whose pixels are ``finer`` times as wide as those of the window."""
        place = (WINDOW.column, WINDOW.row, WINDOW.width, WINDOW.height)
        window = rasterio.windows.Window(*(side // finer for side in place))
        with rasterio.open(address) as image:
            cells = image.read(bands, window=window)
        return cells.repeat(finer, axis=1).repeat(finer, axis=2)

    fields = field_raster(WINDOW.height, WINDOW.width).ravel()
    size = int(fields.max()) + 1

    def scene(images: dict[str, str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per field: the sum of the index, its pixels and the lowest."""
        picture = read(images["picture"], [1, 2, 3], 1)
        nir, swir = (
            read(images[name], [1], 2)[0].astype("f4") * np.float32(SCALE)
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

    items = Scenes(SOURCE).items()
    months: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    with (
        rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"),
        concurrent.futures.ThreadPoolExecutor(4) as threads,
    ):
        for row, found in zip(
            items.to_pylist(), threads.map(scene, items.to_pylist()), strict=True
        ):
            months.setdefault(row["month"], []).append(found)
    tables = []
    for month, scenes in months.items():
        total, pixels = (np.sum([found[part] for found in scenes], axis=0) for part in (0, 1))
        lowest = np.min([found[2] for found in scenes], axis=0)
        at = np.flatnonzero(pixels)
        columns = {
            "month": [month] * len(at),
            "field": at.astype("i4"),
            "driest": lowest[at],
            "mean": total[at] / pixels[at],
            "pixels": pixels[at],
        }
        tables.append(pa.table(columns))
    write_expected(store(), TEST, pa.concat_tables(tables))
    print(f"wrote the expected result of {TEST}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    command(prepare, expected)
