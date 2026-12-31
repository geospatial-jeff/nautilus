"""The two tests on a Zarr array: ``zonal-temperature`` and ``temperature-extremes``. ``climate.py prepare`` runs in the
calling pod before the first run.

The input is the temperature 2 metres above the ground in every hour of July and August 2023, on a grid of a quarter
degree, of the ERA5 reanalysis. ``ARCO-ERA5``, a public bucket of Google, has it as a Zarr array of format 2 with
Blosc. Nautilus reads format 3 with Zstandard, so ``prepare`` writes the same numbers anew, in the same chunks: one per
hour. The expected results are computed with numpy from the numbers as they came.
"""

from __future__ import annotations

import concurrent.futures
import datetime
import json
import pathlib
import sys
import tempfile
import urllib.request

import numcodecs
import numpy as np
import pyarrow as pa
import pyarrow.fs
import zarr
from common import HOME, Test, command, keep_expected, path_of, store

import nautilus as nt
from nautilus import col

SOURCE = (
    "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/"
    "full_37-1h-0p25deg-chunk-1.zarr-v3"
)
ADDRESS = f"{HOME}/era5-2023-summer.zarr"
#: The places along the time of the archive, which counts hours from the beginning of 1900.
FIRST = (datetime.datetime(2023, 7, 1) - datetime.datetime(1900, 1, 1)) // datetime.timedelta(
    hours=1
)
HOURS = 62 * 24
TOGETHER = 16


def zonal() -> nt.Dataset:
    """The mean temperature along every circle of latitude in every hour."""
    cells = nt.read_zarr(ADDRESS)
    return cells.group_by("time", "latitude").agg(temperature=col("temperature").mean())


def extremes() -> nt.Dataset:
    """The lowest, the highest and the mean temperature of the two months at every point of the grid."""
    value = col("temperature")
    by_point = nt.read_zarr(ADDRESS).group_by("latitude", "longitude")
    return by_point.agg(lowest=value.min(), highest=value.max(), mean=value.mean())


TESTS = {
    "zonal-temperature": Test(zonal, ["time", "latitude"]),
    "temperature-extremes": Test(extremes, ["row", "column"], "zarr"),
}


def _source(name: str) -> bytes:
    with urllib.request.urlopen(f"{SOURCE}/{name}", timeout=60) as answer:
        return answer.read()


def _numbers(array: str, chunk: str) -> np.ndarray:
    """A chunk of an array of the archive, in one dimension."""
    about = json.loads(_source(f"{array}/.zarray"))
    return np.frombuffer(
        numcodecs.get_codec(about["compressor"]).decode(_source(f"{array}/{chunk}")), about["dtype"]
    )


def prepare() -> None:
    files = store()
    keep_expected(files, __file__, f"{SOURCE} {FIRST} {HOURS}", lambda: _write(files))


def _write(files: pa.fs.FileSystem) -> dict[str, pa.Table]:
    """Writes the array to the bucket and returns the expected results."""
    latitude, longitude = _numbers("latitude", "0"), _numbers("longitude", "0")
    per_chunk = json.loads(_source("time/.zarray"))["chunks"][0]
    # The hours can lie on both sides of a boundary between two chunks.
    of_time = [_numbers("time", str(FIRST // per_chunk + next)) for next in (0, 1)]
    times = np.concatenate(of_time)[FIRST % per_chunk :][:HOURS]
    if times.tolist() != list(range(FIRST, FIRST + HOURS)):
        raise ValueError("the hours of the archive are not where they were")
    grid = (len(latitude), len(longitude))
    compressor = zarr.codecs.ZstdCodec(level=3)
    with tempfile.TemporaryDirectory() as made:
        group = zarr.open_group(made, mode="w", zarr_format=3)
        group.create_array(
            "temperature",
            shape=(HOURS, *grid),
            chunks=(1, *grid),
            dtype="float32",
            compressors=compressor,
            dimension_names=("time", "latitude", "longitude"),
            attributes={"units": "K"},
        )
        for name, values in (("time", times), ("latitude", latitude), ("longitude", longitude)):
            array = group.create_array(
                name,
                shape=values.shape,
                dtype=values.dtype,
                compressors=compressor,
                dimension_names=(name,),
            )
            array[:] = values
        zarr.consolidate_metadata(made)
        pa.fs.copy_files(made, path_of(ADDRESS), destination_filesystem=files)

    encode = numcodecs.Zstd(level=3).encode

    def hour(at: int) -> np.ndarray:
        cells = _numbers("2m_temperature", f"{FIRST + at}.0.0")
        with files.open_output_stream(f"{path_of(ADDRESS)}/temperature/c/{at}/0/0") as target:
            target.write(encode(cells))
        return cells.reshape(grid)

    means = np.empty((HOURS, len(latitude)))
    lowest, highest, total = (
        np.full(grid, np.inf, "f4"),
        np.full(grid, -np.inf, "f4"),
        np.zeros(grid),
    )
    with concurrent.futures.ThreadPoolExecutor(TOGETHER) as threads:
        # A few at a time, because what `map` has finished stays in memory until it is asked for.
        for start in range(0, HOURS, TOGETHER):
            for at, cells in enumerate(
                threads.map(hour, range(start, min(start + TOGETHER, HOURS))), start
            ):
                exact = cells.astype("f8")
                means[at] = exact.mean(axis=1)
                total += exact
                np.minimum(lowest, cells, out=lowest)
                np.maximum(highest, cells, out=highest)
    print(f"wrote {HOURS} hours to {ADDRESS}", file=sys.stderr, flush=True)
    return {
        "zonal-temperature": pa.table(
            {
                "time": np.repeat(times, len(latitude)),
                "latitude": np.tile(latitude, HOURS),
                "temperature": means.ravel(),
            }
        ),
        "temperature-extremes": _table(
            {"lowest": lowest, "highest": highest, "mean": total / HOURS}
        ),
    }


def _table(grids: dict[str, np.ndarray]) -> pa.Table:
    """A row per point. Points are told apart by their place, because nautilus writes no coordinates."""
    row, column = np.indices(next(iter(grids.values())).shape)
    values = {name: grid.ravel() for name, grid in grids.items()}
    return pa.table({"row": row.ravel(), "column": column.ravel(), **values})


def read_grid(path: pathlib.Path) -> pa.Table:
    """What ``temperature-extremes`` has written."""
    group = zarr.open_group(path, mode="r")
    return _table({name: group[name][:] for name in ("lowest", "highest", "mean")})


if __name__ == "__main__":
    command(prepare)
