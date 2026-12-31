# Owner: package 2 (Python API and binding).
"""What ``read_geotiff`` is given: which images there are, and what is in them.

An archive has its own names for files, and the engine knows none of them. An :class:`ImageSource` turns those names into
a table of addresses before the plan is made, so support for another archive is a class and no change to the engine.
Nothing here opens a file or asks a server.
"""

from __future__ import annotations

import dataclasses
import datetime
import re
from collections.abc import Mapping, Sequence
from typing import NamedTuple, Protocol, runtime_checkable

import pyarrow as pa


@dataclasses.dataclass(frozen=True)
class Band:
    """A column of pixels, for :meth:`ImageSource.bands`.

    ``image`` is the column of ``items()`` with the addresses of its images; several bands may name the same one.
    ``sample`` says which sample of a pixel it is, counted from 1. ``missing`` is a stored number that means a missing
    pixel, beside the nodata value that a file declares.

    With a ``scale`` or an ``offset`` the column is ``stored * scale + offset``, computed as float32. With neither it
    has the numbers and the type that the images store.
    """

    image: str
    sample: int = 1
    missing: int | float | None = None
    scale: float = 1.0
    offset: float = 0.0


@runtime_checkable
class ImageSource(Protocol):
    """The images of an archive, for ``read_geotiff``. Any class with these two methods is one."""

    def items(self) -> pa.Table:
        """A row per item, which is what was imaged at once: a scene, a flight, a date.

        The columns that a :class:`Band` names hold the addresses of its images as strings: a path, or an ``http://``,
        ``https://`` or ``s3://`` address. A bucket is reached as for ``read_parquet``. Every other column, such as the
        month of a scene, has one value for all pixels of the item and can only be a key of ``group_by``.
        """
        ...

    def bands(self) -> Mapping[str, Band]:
        """The columns of pixels by their names. A name may be that of the column with the addresses."""
        ...


class _Scene(NamedTuple):
    id: str
    #: The UTM zone, the latitude band and the square, as the folders of the bucket have them: ``("14", "T", "PL")``.
    tile: tuple[str, str, str]
    date: datetime.date


class Sentinel2:
    """Sentinel-2 L2A scenes of one tile, as they lie in the public bucket ``sentinel-cogs``.

    ``scenes`` are the names of scenes, such as ``S2B_14TPL_20230517_0_L2A``. ``bands`` are names from
    :attr:`FILES`, such as ``red`` and ``nir``. ``root`` is the bucket or a copy of it: a local folder, or an
    address that has the same names below it.

    ``items()`` has the columns ``scene``, ``date``, ``month`` (``"2023-05"``), ``iso_year`` and ``iso_week``, and the
    addresses. The pixels are the stored numbers, which are reflectance times 10,000. In this bucket the offset that ESA
    adds since processing baseline 04.00 is taken off already. 0 means missing.

    A name that is not of these forms raises ``ValueError`` here, as do scenes of different tiles. That a scene is not in
    the bucket is an error of the run.
    """

    #: The file of each band.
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

    def __init__(
        self,
        scenes: Sequence[str],
        bands: Sequence[str],
        *,
        root: str = "https://sentinel-cogs.s3.us-west-2.amazonaws.com",
    ) -> None:
        for name, given in (("scenes", scenes), ("bands", bands)):
            if isinstance(given, str):
                raise TypeError(f"Sentinel2: {name} is a list of names, not {given!r}")
        self._scenes = [_scene(name) for name in scenes]
        tiles = sorted({"".join(scene.tile) for scene in self._scenes})
        if len(tiles) > 1:
            raise ValueError(
                f"Sentinel2: the scenes are of the tiles {', '.join(tiles)}; all images must show the same ground, so"
                " give the scenes of each tile a run of their own"
            )
        for at, band in enumerate(bands):
            if band not in self.FILES:
                known = ", ".join(self.FILES)
                raise ValueError(f"Sentinel2: there is no band {band}; the bands are {known}")
            if band in bands[:at]:
                raise ValueError(f"Sentinel2: the band {band} is there twice")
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

    def bands(self) -> Mapping[str, Band]:
        return {band: Band(band, missing=0) for band in self._bands}

    def _address(self, scene: _Scene, band: str) -> str:
        zone, latitude, square = scene.tile
        # The folder of a month has no leading zero.
        folder = f"{zone}/{latitude}/{square}/{scene.date.year}/{scene.date.month}/{scene.id}"
        return f"{self._root}/sentinel-s2-l2a-cogs/{folder}/{self.FILES[band]}.tif"


def _scene(name: str) -> _Scene:
    form = r"S2[A-Z]_([1-9]\d?)([C-X])([A-Z]{2})_(\d{8})_\d+_L2A"
    found = re.fullmatch(form, name, re.ASCII)
    try:
        if found is None:
            raise ValueError
        date = datetime.date.fromisoformat(found[4])
    except ValueError:
        raise ValueError(
            f"Sentinel2: {name!r} is no name of a scene such as S2B_14TPL_20230517_0_L2A"
        ) from None
    return _Scene(name, (found[1], found[2], found[3]), date)
