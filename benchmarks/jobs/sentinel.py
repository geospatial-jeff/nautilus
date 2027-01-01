"""What the three tests on Sentinel-2 images share.

A run reads the images from the bucket of the tests and not from the public one: that is in us-west-2, and pods in
another region would measure the way there. The files are copied whole and under their own names, so that a run asks
our bucket for what it would ask the public one for. The expected results are what rasterio and numpy compute from the
public files, so the copy has no part in them. No pod has rasterio: they are computed on the machine of a developer.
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
#: The scenes of ``satellite-images`` and ``crop-moisture``.
SCENES: list[str] = json.loads((pathlib.Path(__file__).parent / "scenes.json").read_text())


def copy_images(public: nt.ImageSource, ours: nt.ImageSource, together: int) -> None:
    """Copies to the bucket the images of ``public`` that it lacks. ``ours`` has them at their new addresses."""
    names = sorted({band.image for band in public.bands().values()})
    tables = [source.items().select(names) for source in (public, ours)]
    addresses = ([each for name in names for each in table[name].to_pylist()] for table in tables)
    copy_all(zip(*addresses, strict=True), together)


def read(address: str, window: nt.Window) -> np.ndarray:
    """A window of an image, read by rasterio."""
    import rasterio
    import rasterio.windows

    place = rasterio.windows.Window(window.column, window.row, window.width, window.height)
    # Without the option GDAL asks the server for a listing of the folder of every file.
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(address) as image:
        return image.read(1, window=place)
