"""The test ``satellite-images``: the largest NDVI of every pixel in each month, written as Zarr."""

from __future__ import annotations

import pathlib
from typing import Any

import numpy as np
import zarr

import nautilus as nt
from jobs.common import Test, expected_path, store
from jobs.sentinel import ADDRESS, SCENES, SOURCE, Sentinel2, copy_images, read
from nautilus import col

#: Of the 10,980 x 10,980 pixels of an image, the ones that a run reads.
WINDOW = nt.Window(4096, 4096, 6144, 6144)


def images(root: str) -> Sentinel2:
    return Sentinel2(SCENES, ["red", "nir"], root=root)


def run(folder: pathlib.Path, **options: Any) -> None:
    pixels = nt.read_geotiff(images(ADDRESS), window=WINDOW)
    red, nir = col("red").cast("float32"), col("nir").cast("float32")
    ndvi = pixels.select("month", "y", "x", ndvi=(nir - red) / (nir + red))
    largest = ndvi.group_by("month", "y", "x").agg(ndvi=col("ndvi").max())
    nt.run([largest.write_zarr(folder / "ndvi.zarr")], **options)


def expected_file(month: str) -> str:
    return f"{expected_path('satellite-images')}/ndvi_max_{month}.npy"


def difference(folder: pathlib.Path, _: None) -> str | None:
    made = zarr.open_array(folder / "ndvi.zarr" / "ndvi", mode="r")
    for at, month in enumerate(sorted(set(images(ADDRESS).items()["month"].to_pylist()))):
        with store().open_input_file(expected_file(month)) as file:
            want = np.load(file)
        # In strips, because comparing a whole month takes more memory than a pod has left.
        for top in range(0, len(want), 512):
            rows = slice(top, top + 512)
            if not np.allclose(made[at, rows], want[rows], rtol=0, atol=1e-6, equal_nan=True):
                return f"{month} differs in the 512 rows from {top}"
    return None


TESTS = {"satellite-images": Test(run, difference)}


def prepare() -> None:
    copy_images(images(SOURCE), images(ADDRESS), 4)


def expected() -> None:
    def ndvi(scene: dict[str, Any]) -> np.ndarray:
        red, nir = (read(scene[band], WINDOW).astype("f4") for band in ("red", "nir"))
        # A band stores 0 where it has no data.
        red[red == 0] = nir[nir == 0] = np.nan
        return (nir - red) / (nir + red)

    scenes = images(SOURCE).items().to_pylist()
    for month in {scene["month"] for scene in scenes}:
        largest = np.fmax.reduce([ndvi(scene) for scene in scenes if scene["month"] == month])
        with store().open_output_stream(expected_file(month)) as file:
            np.save(file, largest)
