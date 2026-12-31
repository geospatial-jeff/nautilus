"""The job, the input and the expected result of the test ``monthly-means``.

- ``monthly.py prepare`` runs in the calling pod before the first run and copies to the bucket the images that it lacks.
- ``monthly.py expected`` computes the expected result and puts it in the bucket. It needs rasterio, which no pod has,
  so it runs on the machine of a developer: once for a bucket, and again after a change to ``archive.json`` or to the
  job.

``archive.json`` names the scenes. The two bands of the job have pixels of 60 metres, so their files are small: the test
is of a run over many images with little to compute in each, where ``satellite-images`` has few with much.

The expected result is what rasterio and numpy compute from the public files, so neither nautilus nor the copy has a
part in it.
"""

from __future__ import annotations

import collections
import concurrent.futures
import json
import pathlib
import sys

import pyarrow as pa
import pyarrow.parquet as pq
from satellite import ADDRESS, SOURCE
from trips import EXPECTED, copy, path_of, store

import nautilus as nt
from nautilus import col

TEST = "monthly-means"
SCENES = pathlib.Path(__file__).resolve().parent / "archive.json"
BANDS = ["coastal", "nir09"]
#: Of the 1830 x 1830 pixels of an image, the ones that a run reads.
WINDOW = nt.Window(400, 400, 1024, 1024)
#: How many files are copied, or read for the expected result, at a time. They are small, so most of the time of each is
#: waiting for its server.
TOGETHER = 16


def images(root: str) -> nt.Sentinel2:
    """The images of the job below ``root``."""
    return nt.Sentinel2(json.loads(SCENES.read_text()), BANDS, root=root)


def means() -> nt.Dataset:
    """Per month: the mean of each band over all pixels of all scenes, and how many pixels were not missing."""
    pixels = nt.read_geotiff(images(ADDRESS), window=WINDOW)
    return pixels.group_by("month").agg(
        coastal=col("coastal").mean(),
        nir09=col("nir09").mean(),
        pixels=col("coastal").count(),
    )


def prepare() -> None:
    files = store()
    public, ours = (
        [address for band in BANDS for address in images(root).items()[band].to_pylist()]
        for root in (SOURCE, ADDRESS)
    )
    with concurrent.futures.ThreadPoolExecutor(TOGETHER) as threads:
        copied = sum(threads.map(lambda url, address: copy(files, url, address), public, ours))
    print(f"copied {copied / 1e9:.1f} GB to {ADDRESS}", file=sys.stderr, flush=True)
    if files.get_file_info(f"{path_of(EXPECTED)}/{TEST}.parquet").type == pa.fs.FileType.NotFound:
        sys.exit(f"the expected result of {TEST} is missing: `monthly.py expected` makes it")


def expected() -> None:
    import rasterio
    import rasterio.windows

    def total(address: str) -> tuple[int, int]:
        """The sum and the number of the pixels of one image that are not missing, which 0 means in these files."""
        window = rasterio.windows.Window(WINDOW.column, WINDOW.row, WINDOW.width, WINDOW.height)
        with rasterio.open(address) as image:
            pixels = image.read(1, window=window)
        return int(pixels.sum(dtype="int64")), int((pixels != 0).sum())

    items = images(SOURCE).items()
    months = items["month"].to_pylist()
    result: dict[str, list[float] | list[int] | list[str]] = {"month": sorted(set(months))}
    # Without it GDAL asks the server for a listing of the folder of every file.
    with (
        rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"),
        concurrent.futures.ThreadPoolExecutor(TOGETHER) as threads,
    ):
        for band in BANDS:
            sums: collections.Counter[str] = collections.Counter()
            counts: collections.Counter[str] = collections.Counter()
            totals = threads.map(total, items[band].to_pylist())
            for month, (added, count) in zip(months, totals, strict=True):
                sums[month] += added
                counts[month] += count
            result[band] = [sums[month] / counts[month] for month in sorted(counts)]
            if band == "coastal":
                result["pixels"] = [counts[month] for month in sorted(counts)]
    address = f"{EXPECTED}/{TEST}.parquet"
    pq.write_table(pa.table(result), path_of(address), filesystem=store())
    print(f"wrote the expected result to {address}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["expected"]:
        expected()
    else:
        sys.exit("usage: monthly.py prepare | expected")
