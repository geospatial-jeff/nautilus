"""Average NDVI over Sentinel-2 scenes, read straight from cloud-optimized GeoTIFFs.

A list of sentinel-2-l2a STAC item ids in, each scene's mean NDVI out, as one ``group_by``:

    resolver           ->  read_cog               ->  filter, select            ->  group_by("item_id").agg
    look up red/nir        range-read + decode a      drop fill pixels, compute     average over a
    hrefs per item         scene's red and nir        NDVI per pixel                scene's pixels
    -- before the run --   ------------------------- in the engine ----------------------------------

The STAC lookup comes before the run, because the engine calls no Python and has to know every image when it starts.

The mean is over the pixels of a scene and not over its tiles, whose numbers of valid pixels differ. Each thread
adds up the pixels it decoded, so no more than sums and counts passes between threads.

All items must be of one Sentinel-2 tile (``2VMJ`` in ``S2B_2VMJ_20260629_0_L2A``), because ``read_cog`` lays their
pixels on top of each other and refuses images of different places. Run the program once per tile.

Run it with ``python examples/sentinel2_ndvi.py <item-id> ... [--write means.parquet]``. The default run prints each
scene's mean NDVI. ``--write`` ends in a Parquet file instead and prints what the run read.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any

import pyarrow as pa

import nautilus as nt
from nautilus import col

STAC_ENDPOINT = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-l2a"

#: Any sentinel-2-l2a item works; NDVI needs red (B04) and near-infrared (B08), 10 m bands with fill 0.
DEFAULT_ITEM_IDS = ("S2B_2VMJ_20260629_0_L2A",)

#: All of a Sentinel-2 tile in its 10 m bands.
WHOLE_TILE = nt.Window(0, 0, 10980, 10980)

#: Maps a STAC item id to the paths or ``https://`` addresses of its ``(red, nir)`` COGs. A test passes one of its own
#: and needs no network.
AssetResolver = Callable[[str], tuple[str, str]]


def sentinel2_ndvi(
    item_ids: Sequence[str] = DEFAULT_ITEM_IDS,
    *,
    resolver: AssetResolver | None = None,
    window: nt.Window = WHOLE_TILE,
) -> nt.Dataset:
    """The mean NDVI and the number of valid pixels of each scene. A scene without a valid pixel in ``window`` has no
    row. The assets are looked up here, and the images are read when the result is collected or written.
    """
    resolve = resolver or resolve_sentinel2_assets
    hrefs = [resolve(item_id) for item_id in item_ids]
    scenes = pa.table(
        {
            "item_id": pa.array(item_ids, pa.string()),
            "red": pa.array([red for red, _ in hrefs], pa.string()),
            "nir": pa.array([nir for _, nir in hrefs], pa.string()),
        }
    )
    images = nt.read_cog(scenes, bands=["red", "nir"], window=window, align_to="red")
    # Sentinel-2's fill is 0. A file that declares it as nodata has missing pixels there; one that does not has zeros.
    valid = images.filter((col("red") != 0) & (col("nir") != 0))
    # The bands are unsigned integers, in which nir - red would wrap around.
    red, nir = col("red").cast("float32"), col("nir").cast("float32")
    ndvi = valid.select("item_id", ndvi=(nir - red) / (nir + red))
    return ndvi.group_by("item_id").agg(mean_ndvi=col("ndvi").mean(), valid_count=nt.count())


def resolve_sentinel2_assets(item_id: str) -> tuple[str, str]:
    """Resolve an item id to its ``(red, nir)`` COG urls via the earth-search STAC API. They lie in a public bucket and
    need no credentials."""
    item = _get_json(f"{STAC_ENDPOINT}/collections/{COLLECTION}/items/{item_id}")
    assets = item["assets"]
    return assets["red"]["href"], assets["nir"]["href"]


def _get_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=30) as response:
        found: dict[str, Any] = json.load(response)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Average NDVI over Sentinel-2 scenes")
    parser.add_argument("item_ids", nargs="*", default=list(DEFAULT_ITEM_IDS))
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
    window = nt.Window(*args.window) if args.window else WHOLE_TILE
    means = sentinel2_ndvi(args.item_ids or list(DEFAULT_ITEM_IDS), window=window)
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
