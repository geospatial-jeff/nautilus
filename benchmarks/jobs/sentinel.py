"""What the three tests on Sentinel-2 images share.

A run reads the images from the bucket of the tests and not from the public one: that is in us-west-2, and pods in another
region would measure the way there. The files are copied whole and under their own names, so that a run asks our bucket
for what it would ask the public one for. The expected results are what rasterio and numpy compute from the public
files, so the copy has no part in them. No pod has rasterio: they are computed on the machine of a developer.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

import nautilus as nt
from jobs.common import HOME, copy_all

#: The public bucket, as anybody can read it, and our copy of what the tests need of it.
SOURCE = "https://sentinel-cogs.s3.us-west-2.amazonaws.com"
ADDRESS = f"{HOME}/sentinel-cogs"
#: The scenes of ``satellite-images`` and ``crop-moisture``, and the pixels of 10 metres that they read of each.
SCENES: list[str] = json.loads((pathlib.Path(__file__).parent / "scenes.json").read_text())
WINDOW = nt.Window(4096, 4096, 6144, 6144)
#: The fields lie in this many strips of the window, and in this many columns of each strip.
FIELD_ROWS, FIELD_COLS = 128, 125


def field_raster(window: nt.Window) -> np.ndarray:
    """An invented map of fields, the same on every call: int32 ids from 1, and 0 on the borders between fields."""
    rng = np.random.default_rng(20230517)

    def cuts(length: int, parts: int) -> np.ndarray:
        step = length / parts
        inner = np.arange(1, parts) * step + rng.uniform(-0.3, 0.3, parts - 1) * step
        return np.concatenate(([0], np.round(inner).astype(np.int64), [length]))

    fields = np.zeros((window.height, window.width), dtype=np.int32)
    rows = cuts(window.height, FIELD_ROWS)
    for strip in range(FIELD_ROWS):
        columns = cuts(window.width, FIELD_COLS)
        ids = np.arange(1, FIELD_COLS + 1, dtype=np.int32) + strip * FIELD_COLS
        line = np.repeat(ids, np.diff(columns))
        line[columns[:-1]] = 0
        fields[rows[strip] + 1 : rows[strip + 1]] = line
    return fields


def copy_images(public: nt.ImageSource, ours: nt.ImageSource, together: int) -> None:
    """Copies to the bucket the images of ``public`` that it lacks. ``ours`` has the same ones at their new addresses."""
    names = sorted({band.image for band in public.bands().values()})
    tables = [source.items().select(names) for source in (public, ours)]
    addresses = ([each for name in names for each in table[name].to_pylist()] for table in tables)
    copy_all(zip(*addresses, strict=True), together)


def read(address: str, window: nt.Window, bands: int | list[int] = 1) -> np.ndarray:
    """A window of an image, read by rasterio."""
    import rasterio
    import rasterio.windows

    place = rasterio.windows.Window(window.column, window.row, window.width, window.height)
    # Without the option GDAL asks the server for a listing of the folder of every file.
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(address) as image:
        return image.read(bands, window=place)
