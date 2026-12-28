"""The season on one thread, a scene after the other: the program that the other results are compared with.

``run.py --write-reference`` keeps its output. A month is written when the first scene of the next one
arrives, which relies on the scenes being in time order.
"""

from __future__ import annotations

import os

import job as jobs
import numpy as np
import rasterio
from rasterio.windows import Window
from user_code import FIELD_COUNT, clear_ndvi, field_raster

# The settings GDAL's documentation gives for reading COGs over HTTP: do not look for sidecar files, only
# open .tif, join adjacent ranges into one request, and retry a failed request. Blocks beyond
# GDAL_MAX_RAW_BLOCK_CACHE_SIZE (10 MB unless set) are fetched in small requests one after the other, and
# the window of one file is up to 52 MB. The cache of decoded blocks is no help when each is read once.
GDAL_SETTINGS = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "1",
    "GDAL_MAX_RAW_BLOCK_CACHE_SIZE": "64000000",
    "GDAL_CACHEMAX": "64MB",
}


def read(url: str, row: int, col: int, rows: int, cols: int) -> np.ndarray:
    with rasterio.open(url) as file:
        return file.read(1, window=Window(col, row, cols, rows))


def main() -> None:
    os.environ.update(GDAL_SETTINGS)
    job = jobs.load()
    fields = field_raster(job.height, job.width)
    window = (job.row_off, job.col_off, job.height, job.width)
    half = tuple(n // 2 for n in window)
    weeks: dict = {}
    for month in sorted({scene.month for scene in job.scenes}):
        maximum = np.full(fields.shape, np.nan, np.float32)
        clear_count = np.zeros(fields.shape, np.uint16)
        for scene in (scene for scene in job.scenes if scene.month == month):
            red, nir = (read(scene.urls[band], *window) for band in ("red", "nir"))
            ndvi = clear_ndvi(red, nir, read(scene.urls["scl"], *half))
            clear = ~np.isnan(ndvi)
            np.fmax(maximum, ndvi, out=maximum)
            clear_count += clear
            sums = weeks.setdefault(
                (scene.iso_year, scene.iso_week), np.zeros((2, FIELD_COUNT + 1))
            )
            ids = fields[clear]
            sums[0] += np.bincount(ids, weights=ndvi[clear], minlength=FIELD_COUNT + 1)
            sums[1] += np.bincount(ids, minlength=FIELD_COUNT + 1)
        np.save(job.out / f"ndvi_max_{month}.npy", maximum)
        np.save(job.out / f"clear_count_{month}.npy", clear_count)
    jobs.write_fields(weeks, job.out)


if __name__ == "__main__":
    main()
