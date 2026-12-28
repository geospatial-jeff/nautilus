"""Average NDVI over Sentinel-2 scenes, read straight from cloud-optimized GeoTIFFs.

A table of scenes in, each scene's mean NDVI out, as one ``group_by``:

    read_cog               ->  filter, select             ->  group_by("item_id").agg
    range-read + decode a      drop fill pixels, compute      average over a
    scene's red and nir        NDVI per pixel                 scene's pixels

The mean is over the pixels of a scene and not over its tiles, whose numbers of valid pixels differ. Each thread
adds up the pixels it decoded, so no more than sums and counts passes between threads.

The scenes come from a Parquet file with a row per scene: ``item_id``, and in ``red`` and ``nir`` the path or
``https://`` address of the band's image. The engine has no catalog lookup, so writing this file, for example from
the answer of a STAC API, is a step of its own before the run. All scenes must be of one Sentinel-2 tile, because
``read_cog`` lays their pixels on top of each other.

Run it with ``python examples/sentinel2_ndvi.py scenes.parquet [--write means.parquet]``. ``--write`` ends in a
Parquet file in place of printed rows.
"""

from __future__ import annotations

import argparse

import pyarrow.parquet as pq

import nautilus as nt
from nautilus import col

#: All of a Sentinel-2 tile in its 10 m bands, which red (B04) and near-infrared (B08) are.
WHOLE_TILE = nt.Window(0, 0, 10980, 10980)


def sentinel2_ndvi(scenes: str, *, window: nt.Window = WHOLE_TILE) -> nt.Dataset:
    """The mean NDVI and the number of valid pixels of each scene in the Parquet file ``scenes``. A scene without a
    valid pixel in ``window`` has no row."""
    table = pq.read_table(scenes, columns=["item_id", "red", "nir"])
    images = nt.read_cog(table, bands=["red", "nir"], window=window, align_to="red")
    # Sentinel-2's fill is 0. A file that declares it as nodata has missing pixels there; one that does not has zeros.
    valid = images.filter((col("red") != 0) & (col("nir") != 0))
    # The bands are unsigned integers, in which nir - red would wrap around.
    red, nir = col("red").cast("float32"), col("nir").cast("float32")
    ndvi = valid.select("item_id", ndvi=(nir - red) / (nir + red))
    return ndvi.group_by("item_id").agg(mean_ndvi=col("ndvi").mean(), valid_count=nt.count())


def main() -> None:
    parser = argparse.ArgumentParser(description="Average NDVI over Sentinel-2 scenes")
    parser.add_argument("scenes", help="Parquet file with the columns item_id, red and nir")
    parser.add_argument("--write", metavar="PATH", help="write the means to a Parquet file instead")
    parser.add_argument("--threads", type=int, help="one per core if left out")
    parser.add_argument(
        "--window",
        type=int,
        nargs=4,
        metavar=("ROW", "COLUMN", "HEIGHT", "WIDTH"),
        help="the pixels to read; the whole tile if left out",
    )
    args = parser.parse_args()
    means = sentinel2_ndvi(
        args.scenes, window=nt.Window(*args.window) if args.window else WHOLE_TILE
    )
    if args.write:
        report = nt.run([means.write_parquet(args.write)], threads=args.threads).telemetry
        seconds = report.meta.wall_micros / 1e6
        print(f"wrote {args.write}: {report.total('io.bytes_read')} bytes read in {seconds:.2f} s")
    else:
        for row in means.collect(threads=args.threads).sort_by("item_id").to_pylist():
            print(
                f"{row['item_id']}: mean NDVI {row['mean_ndvi']:.4f} over {row['valid_count']} pixels"
            )


if __name__ == "__main__":
    main()
