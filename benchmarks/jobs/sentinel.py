"""What the three tests on Sentinel-2 images share.

A run reads the images from the bucket of the tests and not from the public one: that is in us-west-2, and pods in
another region would measure the way there. The files are copied whole and under their own names, so that a run asks
our bucket for what it would ask the public one for. The expected results are what rasterio and numpy compute from the
public files, so the copy has no part in them. No pod has rasterio: they are computed on the machine of a developer.
"""

from __future__ import annotations

import datetime
import json
import pathlib
import re
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
import pyarrow as pa

import nautilus as nt
from jobs.common import HOME, copy_all

#: The public bucket, as anybody can read it, and our copy of what the tests need of it.
SOURCE = "https://sentinel-cogs.s3.us-west-2.amazonaws.com"
ADDRESS = f"{HOME}/sentinel-cogs"
#: The scenes of ``satellite-images`` and ``crop-moisture``.
SCENES: list[str] = json.loads((pathlib.Path(__file__).parent / "scenes.json").read_text())


class _Scene(NamedTuple):
    id: str
    tile: tuple[str, str, str]
    date: datetime.date


class Sentinel2:
    """Sentinel-2 L2A scenes of one tile, laid out as in ``sentinel-cogs``."""

    FILES: Mapping[str, str] = {
        "coastal": "B01",
        "blue": "B02",
        "green": "B03",
        "red": "B04",
        "rededge1": "B05",
        "rededge2": "B06",
        "rededge3": "B07",
        "nir": "B08",
        "nir08": "B8A",
        "nir09": "B09",
        "swir16": "B11",
        "swir22": "B12",
    }

    def __init__(self, scenes: Sequence[str], bands: Sequence[str], *, root: str = SOURCE) -> None:
        self._scenes = [_parse_scene(name) for name in scenes]
        self._bands = tuple(bands)
        self._root = root.rstrip("/")

    def items(self) -> pa.Table:
        dates = [scene.date for scene in self._scenes]
        weeks = [date.isocalendar() for date in dates]
        about = {
            "scene": pa.array([scene.id for scene in self._scenes], pa.string()),
            "date": pa.array(dates, pa.date32()),
            "month": pa.array([f"{date:%Y-%m}" for date in dates], pa.string()),
            "iso_year": pa.array([week.year for week in weeks], pa.int32()),
            "iso_week": pa.array([week.week for week in weeks], pa.int32()),
        }
        addresses = {
            band: pa.array([self._address(scene, band) for scene in self._scenes], pa.string())
            for band in self._bands
        }
        return pa.table(about | addresses)

    def bands(self) -> Mapping[str, nt.Band]:
        return {band: nt.Band(band, missing=0) for band in self._bands}

    def _address(self, scene: _Scene, band: str) -> str:
        zone, latitude, square = scene.tile
        folder = f"{zone}/{latitude}/{square}/{scene.date.year}/{scene.date.month}/{scene.id}"
        return f"{self._root}/sentinel-s2-l2a-cogs/{folder}/{self.FILES[band]}.tif"


def _parse_scene(name: str) -> _Scene:
    found = re.fullmatch(r"S2[A-Z]_([1-9]\d?)([C-X])([A-Z]{2})_(\d{8})_\d+_L2A", name, re.ASCII)
    if found is None:
        raise ValueError(f"Sentinel2: invalid scene name {name!r}")
    return _Scene(name, (found[1], found[2], found[3]), datetime.date.fromisoformat(found[4]))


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
