"""Average NDVI over Sentinel-2 scenes, read straight from the public bucket.

The names of scenes in, each scene's mean NDVI out, as one ``group_by``:

    Sentinel2              ->  read_geotiff           ->  select                ->  group_by("scene").agg
    the address of every       range-read + decode a      compute NDVI per          average over a
    image, by its name         scene's red and nir        pixel                     scene's pixels
    -- before the run --       ------------------------ in the engine ---------------------------------

A pixel that is fill in either band is missing, so its NDVI is missing too, and the mean leaves it out.

All scenes must be of one Sentinel-2 tile (``2VMJ`` in ``S2B_2VMJ_20260629_0_L2A``), because their pixels are laid on
top of each other. Run the program once per tile.

Run it with ``python examples/sentinel2_ndvi.py <scene> ... [--write means.parquet]``.
"""

from __future__ import annotations

import argparse
import datetime
import re
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import pyarrow as pa

import nautilus as nt
from nautilus import Band, col

DEFAULT_SCENES = ("S2B_2VMJ_20260629_0_L2A",)

#: All of a Sentinel-2 tile in its 10 m bands, which red and nir are.
WHOLE_TILE = nt.Window(0, 0, 10980, 10980)


class _Scene(NamedTuple):
    id: str
    tile: tuple[str, str, str]
    date: datetime.date


class Sentinel2:
    """Sentinel-2 L2A scenes of one tile in the public ``sentinel-cogs`` bucket."""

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
        self._scenes = [_parse_scene(name) for name in scenes]
        tiles = sorted({"".join(scene.tile) for scene in self._scenes})
        if len(tiles) > 1:
            raise ValueError(
                f"Sentinel2: the scenes are of the tiles {', '.join(tiles)}; all images must show the same ground"
            )
        seen: set[str] = set()
        for band in bands:
            if band not in self.FILES:
                raise ValueError(
                    f"Sentinel2: there is no band {band}; the bands are {', '.join(self.FILES)}"
                )
            if band in seen:
                raise ValueError(f"Sentinel2: the band {band} is there twice")
            seen.add(band)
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
        folder = f"{zone}/{latitude}/{square}/{scene.date.year}/{scene.date.month}/{scene.id}"
        return f"{self._root}/sentinel-s2-l2a-cogs/{folder}/{self.FILES[band]}.tif"


def _parse_scene(name: str) -> _Scene:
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


def sentinel2_ndvi(
    scenes: Sequence[str] = DEFAULT_SCENES,
    *,
    root: str | None = None,
    window: nt.Window = WHOLE_TILE,
) -> nt.Dataset:
    """The mean NDVI and the number of valid pixels of each scene."""
    bands = ["red", "nir"]
    source = Sentinel2(scenes, bands) if root is None else Sentinel2(scenes, bands, root=root)
    images = nt.read_geotiff(source, window=window)
    red, nir = col("red").cast("float32"), col("nir").cast("float32")
    ndvi = images.select("scene", ndvi=(nir - red) / (nir + red))
    return ndvi.group_by("scene").agg(mean_ndvi=col("ndvi").mean(), valid_count=col("ndvi").count())


def main() -> None:
    parser = argparse.ArgumentParser(description="Average NDVI over Sentinel-2 scenes")
    parser.add_argument("scenes", nargs="*", default=list(DEFAULT_SCENES))
    parser.add_argument("--write", metavar="PATH", help="write the means to a Parquet file instead")
    parser.add_argument("--threads", type=int, help="one per core if left out")
    parser.add_argument("--root", help="a folder or an address with a copy of the bucket")
    parser.add_argument(
        "--window",
        type=int,
        nargs=4,
        metavar=("ROW", "COLUMN", "HEIGHT", "WIDTH"),
        help="the pixels to read; the whole tile if left out",
    )
    args = parser.parse_args()
    window = nt.Window(*args.window) if args.window else WHOLE_TILE
    means = sentinel2_ndvi(args.scenes, root=args.root, window=window)
    if args.write:
        report = nt.run([means.write_parquet(args.write)], threads=args.threads).telemetry
        seconds = report.meta.wall_micros / 1e6
        print(f"wrote {args.write}: {report.total('io.bytes_read')} bytes read in {seconds:.2f} s")
        return
    for row in means.collect(threads=args.threads).sort_by("scene").to_pylist():
        if row["valid_count"]:
            mean = f"mean NDVI {row['mean_ndvi']:.4f} over {row['valid_count']} pixels"
        else:
            mean = "no valid pixel in the window"
        print(f"{row['scene']}: {mean}")


if __name__ == "__main__":
    main()
