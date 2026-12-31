"""Average NDVI over Sentinel-2 scenes, read straight from the public bucket.

The names of scenes in, each scene's mean NDVI out, as one ``group_by``:

    Sentinel2              ->  read_geotiff           ->  select                ->  group_by("scene").agg
    the address of every       range-read + decode a      compute NDVI per          average over a
    image, by its name         scene's red and nir        pixel                     scene's pixels
    -- before the run --       ------------------------ in the engine ---------------------------------

A pixel that is fill in either band is missing, so its NDVI is missing too, and the mean leaves it out.

The mean is over the pixels of a scene and not over its tiles, whose numbers of valid pixels differ. Each thread
adds up the pixels it decoded, so no more than sums and counts passes between threads.

All scenes must be of one Sentinel-2 tile (``2VMJ`` in ``S2B_2VMJ_20260629_0_L2A``), because their pixels are laid on
top of each other. Run the program once per tile.

Run it with ``python examples/sentinel2_ndvi.py <scene> ... [--write means.parquet]``. The default run prints each
scene's mean NDVI. ``--write`` ends in a Parquet file instead and prints what the run read.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import nautilus as nt
from nautilus import col

DEFAULT_SCENES = ("S2B_2VMJ_20260629_0_L2A",)

#: All of a Sentinel-2 tile in its 10 m bands, which red and nir are.
WHOLE_TILE = nt.Window(0, 0, 10980, 10980)


def sentinel2_ndvi(
    scenes: Sequence[str] = DEFAULT_SCENES,
    *,
    root: str | None = None,
    window: nt.Window = WHOLE_TILE,
) -> nt.Dataset:
    """The mean NDVI and the number of valid pixels of each scene. For a scene without a valid pixel in ``window`` they are
    missing and 0. ``root`` is a copy of the bucket, which is read in its place.
    """
    bands = ["red", "nir"]
    source = nt.Sentinel2(scenes, bands) if root is None else nt.Sentinel2(scenes, bands, root=root)
    images = nt.read_geotiff(source, window=window)
    # The bands are unsigned integers, in which nir - red would wrap around.
    red, nir = col("red").cast("float32"), col("nir").cast("float32")
    ndvi = images.select("scene", ndvi=(nir - red) / (nir + red))
    # Not `nt.count()`, which counts the pixels of fill as well.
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
