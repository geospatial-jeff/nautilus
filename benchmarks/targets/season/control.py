"""Short program 1 of the season, called the control: asyncio reads with async-geotiff, eight threads compute.

At most ``IN_FLIGHT`` chunks are anywhere between the start of their read and the end of their fold. That
bounds memory: so many chunks of bands and NDVI, plus the months that are open.
"""

from __future__ import annotations

import asyncio
import collections
import concurrent.futures as cf
import os
import threading
from datetime import timedelta

import job as jobs
import numpy as np
from async_geotiff import GeoTIFF, Window
from obstore.store import HTTPStore
from user_code import FIELD_COUNT, clear_ndvi, field_raster

CHUNK = 2048
THREADS = 8
IN_FLIGHT = 16
ARRAYS = {"ndvi_max": np.float32, "clear_count": np.uint16}


class Tile:
    """Running maximum and count of one chunk in one month; written and freed after its last scene."""

    def __init__(self, scenes: int, shape: tuple[int, int]) -> None:
        self.lock = threading.Lock()
        self.left = scenes
        self.maximum = np.full(shape, np.nan, np.float32)
        self.count = np.zeros(shape, np.uint16)


async def run(job: jobs.Job) -> dict:
    base = os.environ["SEASON_BASE_URL"]
    options = {"allow_http": True, "timeout": timedelta(minutes=5)}
    store = HTTPStore.from_url(base, client_options=options)

    def opened(url: str) -> asyncio.Task:
        return asyncio.create_task(GeoTIFF.open(url.removeprefix(f"{base}/"), store=store))

    async def band(file: asyncio.Task, row: int, col: int, rows: int, cols: int) -> np.ndarray:
        window = Window(col_off=col, row_off=row, width=cols, height=rows)
        return (await (await file).read(window=window)).data[0]

    fields = field_raster(job.height, job.width)
    scenes_in = collections.Counter(scene.month for scene in job.scenes)
    for month in scenes_in:
        for name, dtype in ARRAYS.items():
            path = job.out / f"{name}_{month}.npy"
            np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=(job.height, job.width))
    tiles: dict[tuple, Tile] = {}
    weeks: dict = {}
    guard = threading.Lock()

    def compute(scene: jobs.Scene, at: tuple[slice, slice], bands: list[np.ndarray]) -> None:
        ndvi = clear_ndvi(*bands)
        bands.clear()
        clear = ~np.isnan(ndvi)
        ids = fields[at][clear]
        total = np.bincount(ids, weights=ndvi[clear], minlength=FIELD_COUNT + 1)
        count = np.bincount(ids, minlength=FIELD_COUNT + 1)
        key = (scene.month, at[0].start, at[1].start)
        with guard:
            # Not `total * 0`: without a clear pixel, bincount returns integers in spite of its weights.
            empty = (np.zeros(FIELD_COUNT + 1), np.zeros(FIELD_COUNT + 1, dtype=np.int64))
            sums = weeks.setdefault((scene.iso_year, scene.iso_week), empty)
            sums[0][:] += total
            sums[1][:] += count
            if key not in tiles:
                tiles[key] = Tile(scenes_in[scene.month], ndvi.shape)
            tile = tiles[key]
        with tile.lock:
            np.fmax(tile.maximum, ndvi, out=tile.maximum)
            tile.count += clear
            tile.left -= 1
            if tile.left:
                return
        with guard:
            del tiles[key]
        for name, array in (("ndvi_max", tile.maximum), ("clear_count", tile.count)):
            np.load(job.out / f"{name}_{scene.month}.npy", mmap_mode="r+")[at] = array

    async def chunk(scene: jobs.Scene, files: dict, at: tuple[slice, slice]) -> None:
        try:
            top, left = at[0].start, at[1].start
            size = (at[0].stop - top, at[1].stop - left)
            window = (job.row_off + top, job.col_off + left, *size)
            half = tuple(n // 2 for n in window)
            red, nir, scl = files["red"], files["nir"], files["scl"]
            bands = list(
                await asyncio.gather(band(red, *window), band(nir, *window), band(scl, *half))
            )
            await loop.run_in_executor(pool, compute, scene, at, bands)
        finally:
            slots.release()

    loop = asyncio.get_running_loop()
    slots = asyncio.Semaphore(IN_FLIGHT)
    with cf.ThreadPoolExecutor(THREADS) as pool:
        async with asyncio.TaskGroup() as group:
            for scene in job.scenes:
                files = {name: opened(url) for name, url in scene.urls.items()}
                for top in range(0, job.height, CHUNK):
                    for left in range(0, job.width, CHUNK):
                        await slots.acquire()
                        bottom, right = min(top + CHUNK, job.height), min(left + CHUNK, job.width)
                        at = (slice(top, bottom), slice(left, right))
                        group.create_task(chunk(scene, files, at))
    return weeks


def main() -> None:
    job = jobs.load()
    jobs.write_fields(asyncio.run(run(job)), job.out)


if __name__ == "__main__":
    main()
