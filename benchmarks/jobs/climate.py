"""The two tests on a Zarr array, ``zonal-temperature`` and ``temperature-extremes``.

The input is the temperature 2 metres above the ground in every hour of July and August 2023, on a grid of a quarter
degree, of the ERA5 reanalysis. ``ARCO-ERA5``, a public bucket of Google, has it as a Zarr array of format 2 with
Blosc. Nautilus reads format 3 with Zstandard, so ``prepare`` writes the same numbers anew, in the same chunks: one per
hour. The expected results are what numpy computes from the numbers as they came.
"""

from __future__ import annotations

import concurrent.futures
import datetime
import json
import pathlib
import tempfile
import urllib.request
from collections.abc import Callable, Iterator
from typing import Any

import numcodecs
import numpy as np
import pyarrow as pa
import pyarrow.fs
import zarr

import nautilus as nt
from jobs.common import HOME, Test, collected, difference, path_of, store, write_expected
from nautilus import col

SOURCE = (
    "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/"
    "full_37-1h-0p25deg-chunk-1.zarr-v3"
)
ADDRESS = f"{HOME}/era5-2023-summer.zarr"
#: The places along the time of the archive, which counts hours from the beginning of 1900.
HOURS = 62 * 24
FIRST = (datetime.date(2023, 7, 1) - datetime.date(1900, 1, 1)).days * 24
TIMES = np.arange(FIRST, FIRST + HOURS)
TOGETHER = 16


def zonal() -> nt.Dataset:
    """The mean temperature along every circle of latitude in every hour."""
    circles = nt.read_zarr(ADDRESS).group_by("time", "latitude")
    return circles.agg(temperature=col("temperature").mean())


def extremes(folder: pathlib.Path, **options: Any) -> None:
    """The lowest, the highest and the mean temperature of the two months at every point of the grid."""
    value = col("temperature")
    points = nt.read_zarr(ADDRESS).group_by("latitude", "longitude")
    grids = points.agg(lowest=value.min(), highest=value.max(), mean=value.mean())
    nt.run([grids.write_zarr(folder / "extremes.zarr")], **options)


def difference_of_extremes(folder: pathlib.Path, _: None) -> str | None:
    group = zarr.open_group(folder / "extremes.zarr", mode="r")
    grids = {name: group[name][:] for name in ("lowest", "highest", "mean")}
    return difference("temperature-extremes", by_point(grids), ["row", "column"])


def by_point(grids: dict[str, np.ndarray]) -> pa.Table:
    """A row per point, which its place in the grids names, because nautilus writes no coordinates."""
    row, column = np.indices(next(iter(grids.values())).shape)
    values = {name: grid.ravel() for name, grid in grids.items()}
    return pa.table({"row": row.ravel(), "column": column.ravel(), **values})


TESTS = {
    "zonal-temperature": collected("zonal-temperature", zonal, ["time", "latitude"]),
    "temperature-extremes": Test(extremes, difference_of_extremes),
}


def published(array: str, chunk: str) -> np.ndarray:
    """A chunk of an array of the archive, in one dimension."""

    def read(name: str) -> bytes:
        with urllib.request.urlopen(f"{SOURCE}/{array}/{name}", timeout=60) as answer:
            return answer.read()

    about = json.loads(read(".zarray"))
    return np.frombuffer(
        numcodecs.get_codec(about["compressor"]).decode(read(chunk)), about["dtype"]
    )


def each_hour[T](work: Callable[[int, np.ndarray], T]) -> Iterator[T]:
    """What ``work`` makes of the number and the cells of each hour, in order."""
    with concurrent.futures.ThreadPoolExecutor(TOGETHER) as threads:
        # Some at a time, because what `map` has finished stays in memory until it is asked for.
        for start in range(0, HOURS, TOGETHER):
            yield from threads.map(
                lambda hour: work(hour, published("2m_temperature", f"{FIRST + hour}.0.0")),
                range(start, min(start + TOGETHER, HOURS)),
            )


def prepare() -> None:
    """Writes the array to the bucket, unless it is there. Its metadata is written last, so an array that a call did not
    finish is written again."""
    files, path = store(), path_of(ADDRESS)
    if files.get_file_info(f"{path}/zarr.json").type == pa.fs.FileType.File:
        return
    encode = numcodecs.Zstd(level=3).encode

    def write(hour: int, cells: np.ndarray) -> None:
        with files.open_output_stream(f"{path}/temperature/c/{hour}/0/0") as target:
            target.write(encode(cells))

    for _ in each_hour(write):
        pass
    coordinates = {
        "time": TIMES,
        **{name: published(name, "0") for name in ("latitude", "longitude")},
    }
    shape = tuple(map(len, coordinates.values()))
    compressor = zarr.codecs.ZstdCodec(level=3)
    with tempfile.TemporaryDirectory() as made:
        group = zarr.open_group(made, mode="w", zarr_format=3)
        group.create_array(
            "temperature",
            shape=shape,
            chunks=(1, *shape[1:]),
            dtype="float32",
            compressors=compressor,
            dimension_names=tuple(coordinates),
            attributes={"units": "K"},
        )
        for name, values in coordinates.items():
            group.create_array(name, data=values, compressors=compressor, dimension_names=(name,))
        zarr.consolidate_metadata(made)
        pa.fs.copy_files(made, path, destination_filesystem=files)


def expected() -> None:
    latitude, longitude = published("latitude", "0"), published("longitude", "0")
    grid = (len(latitude), len(longitude))
    means = []
    lowest, highest = np.full(grid, np.inf, "f4"), np.full(grid, -np.inf, "f4")
    total = np.zeros(grid)
    for cells in each_hour(lambda _, cells: cells.reshape(grid)):
        exact = cells.astype("f8")
        means.append(exact.mean(axis=1))
        total += exact
        np.minimum(lowest, cells, out=lowest)
        np.maximum(highest, cells, out=highest)
    circles = {
        "time": np.repeat(TIMES, len(latitude)),
        "latitude": np.tile(latitude, HOURS),
        "temperature": np.concatenate(means),
    }
    write_expected("zonal-temperature", pa.table(circles))
    grids = {"lowest": lowest, "highest": highest, "mean": total / HOURS}
    write_expected("temperature-extremes", by_point(grids))
