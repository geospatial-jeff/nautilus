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
from collections.abc import Iterator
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
HOURS = 62 * 24
#: The archive counts hours from the beginning of 1900.
FIRST = (datetime.date(2023, 7, 1) - datetime.date(1900, 1, 1)).days * 24
TIMES = np.arange(FIRST, FIRST + HOURS)
GRID = (721, 1440)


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
    if "latitude" not in group or "longitude" not in group:
        return "missing latitude/longitude coordinate arrays in extremes.zarr"
    if group["latitude"].shape != (GRID[0],) or group["longitude"].shape != (GRID[1],):
        return (
            f"unexpected coordinate shapes: {group['latitude'].shape}, {group['longitude'].shape}"
        )
    grids = {name: group[name][:] for name in ("lowest", "highest", "mean")}
    return difference("temperature-extremes", by_point(grids), ["row", "column"])


def by_point(grids: dict[str, np.ndarray]) -> pa.Table:
    """A row per point, indexed by row and column for comparison against the saved reference."""
    row, column = np.indices(GRID)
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


def hours() -> Iterator[np.ndarray]:
    """The temperatures of each hour, in order."""
    with concurrent.futures.ThreadPoolExecutor(16) as threads:
        chunks = (f"{FIRST + hour}.0.0" for hour in range(HOURS))
        for cells in threads.map(
            lambda chunk: published("2m_temperature", chunk), chunks, buffersize=16
        ):
            yield cells.reshape(GRID)


def prepare() -> None:
    """Writes the array to the bucket, unless it is there."""
    files, path = store(), path_of(ADDRESS)
    if files.get_file_info(f"{path}/zarr.json").type == pa.fs.FileType.File:
        return
    compressor = zarr.codecs.ZstdCodec(level=3)
    coordinates = {
        "time": TIMES,
        "latitude": published("latitude", "0"),
        "longitude": published("longitude", "0"),
    }
    with tempfile.TemporaryDirectory() as made:
        group = zarr.open_group(made, mode="w", zarr_format=3)
        for name, values in coordinates.items():
            group.create_array(name, data=values, compressors=compressor, dimension_names=(name,))
        temperature = group.create_array(
            "temperature",
            shape=(HOURS, *GRID),
            chunks=(1, *GRID),
            dtype="float32",
            compressors=compressor,
            dimension_names=tuple(coordinates),
        )
        for hour, cells in enumerate(hours()):
            temperature[hour] = cells
        zarr.consolidate_metadata(made)
        # `zarr.json` is the last of them, so an array that a call did not finish is written again.
        for child in sorted(pathlib.Path(made).iterdir()):
            pa.fs.copy_files(str(child), f"{path}/{child.name}", destination_filesystem=files)


def expected() -> None:
    means = []
    lowest, highest = np.full(GRID, np.inf, "f4"), np.full(GRID, -np.inf, "f4")
    total = np.zeros(GRID)
    for cells in hours():
        means.append(cells.mean(axis=1, dtype="f8"))
        total += cells
        np.minimum(lowest, cells, out=lowest)
        np.maximum(highest, cells, out=highest)
    circles = {
        "time": np.repeat(TIMES, GRID[0]),
        "latitude": np.tile(published("latitude", "0"), HOURS),
        "temperature": np.concatenate(means),
    }
    write_expected("zonal-temperature", pa.table(circles))
    grids = {"lowest": lowest, "highest": highest, "mean": total / HOURS}
    write_expected("temperature-extremes", by_point(grids))
