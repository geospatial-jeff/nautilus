"""Short program 2 of the season: one thread per output tile and month folds that tile's scenes in turn.

Other threads read the next scenes of the tile meanwhile. There is no asyncio, no lock and no count of the
scenes that are left. The number of threads and the read-ahead bound memory.
"""

from __future__ import annotations

import collections
import concurrent.futures as cf
import os

import job as jobs
import numpy as np
from reference import GDAL_SETTINGS, read
from user_code import FIELD_COUNT, field_raster, ndvi_of

THREADS = 10
SCENES_AHEAD = 2
ROWS, COLS = 1024, 2048  # whole blocks of the files


def bands_ahead(job: jobs.Job, scenes: list[jobs.Scene], window: tuple, readers: cf.Executor):
    """Yield (scene, [red, nir]) while up to ``SCENES_AHEAD`` later scenes are being read."""
    waiting: collections.deque = collections.deque()
    for scene in scenes:
        reads = [readers.submit(read, job.url(scene, band), *window) for band in ("red", "nir")]
        waiting.append((scene, reads))
        if len(waiting) > SCENES_AHEAD:
            first, reads = waiting.popleft()
            yield first, [done.result() for done in reads]
    for first, reads in waiting:
        yield first, [done.result() for done in reads]


def fold_tile(
    readers: cf.Executor,
    job: jobs.Job,
    scenes: list[jobs.Scene],
    fields: np.ndarray,
    top: int,
    left: int,
) -> dict:
    """Write one tile of one month and return its sums per field and week."""
    at = np.s_[top : min(top + ROWS, job.height), left : min(left + COLS, job.width)]
    ids = fields[at]
    window = (job.row_off + top, job.col_off + left, *ids.shape)
    maximum = np.full(ids.shape, np.nan, np.float32)
    observations = np.zeros(ids.shape, np.uint16)
    weeks: dict = {}
    for scene, bands in bands_ahead(job, scenes, window, readers):
        ndvi = ndvi_of(*bands)
        valid = ~np.isnan(ndvi)
        np.fmax(maximum, ndvi, out=maximum)
        observations += valid
        sums = weeks.setdefault((scene.iso_year, scene.iso_week), np.zeros((2, FIELD_COUNT + 1)))
        sums[0] += np.bincount(ids[valid], weights=ndvi[valid], minlength=FIELD_COUNT + 1)
        sums[1] += np.bincount(ids[valid], minlength=FIELD_COUNT + 1)
    for name, array in (("ndvi_max", maximum), ("observations", observations)):
        np.load(job.out / f"{name}_{scenes[0].month}.npy", mmap_mode="r+")[at] = array
    return weeks


def main() -> None:
    os.environ.update(GDAL_SETTINGS | {"CPL_VSIL_CURL_CACHE_SIZE": "200000000"})
    job = jobs.load()
    fields = field_raster(job.height, job.width)
    months: dict[str, list[jobs.Scene]] = {}
    for scene in job.scenes:
        months.setdefault(scene.month, []).append(scene)
    for month in months:
        for name, dtype in (("ndvi_max", np.float32), ("observations", np.uint16)):
            path = job.out / f"{name}_{month}.npy"
            np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=fields.shape)
    tiles = [
        (scenes, top, left)
        for scenes in months.values()
        for top in range(0, job.height, ROWS)
        for left in range(0, job.width, COLS)
    ]
    tiles.sort(key=lambda tile: -len(tile[0]))  # the longest first, so that none starts last
    weeks: dict = {}
    with (
        cf.ThreadPoolExecutor(2 * THREADS * SCENES_AHEAD) as readers,
        cf.ThreadPoolExecutor(THREADS) as pool,
    ):
        for result in pool.map(
            lambda tile: fold_tile(readers, job, tile[0], fields, *tile[1:]), tiles
        ):
            for week, sums in result.items():
                weeks[week] = weeks.get(week, 0) + sums
    jobs.write_fields(weeks, job.out)


if __name__ == "__main__":
    main()
