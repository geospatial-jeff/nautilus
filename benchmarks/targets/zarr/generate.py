"""Write the Zarr input and its expected result, from the same arrays, so that no reader is trusted for it.

Ten days of hourly temperatures on a grid of 721 by 1,440, one chunk per hour. The values are a gradient over
latitude plus noise in hundredths, which compresses about as well as a real field.
"""

from __future__ import annotations

import pathlib
import shutil
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import zarr

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))
from measure import data_dir

SHAPE = HOURS, LATITUDES, LONGITUDES = 240, 721, 1440
DIMENSIONS = ("time", "latitude", "longitude")
SEED = 0x5EED


def main() -> None:
    folder = data_dir() / "zarr"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    latitude = np.linspace(90.0, -90.0, LATITUDES)
    coordinates = (np.arange(HOURS), latitude, np.linspace(0.0, 360.0, LONGITUDES, endpoint=False))
    group = zarr.open_group(folder / "input.zarr", mode="w")
    for name, values in zip(DIMENSIONS, coordinates, strict=True):
        group.create_array(name, data=values, dimension_names=(name,))
    field = group.create_array(
        "temperature",
        shape=SHAPE,
        chunks=(1, LATITUDES, LONGITUDES),
        dtype="f4",
        dimension_names=DIMENSIONS,
    )
    gradient = 273.15 + 30.0 * np.cos(np.deg2rad(latitude))[:, None]
    total = np.zeros(LATITUDES)
    for t in range(HOURS):
        noise = np.random.default_rng(SEED + t).integers(-300, 300, (LATITUDES, LONGITUDES))
        cells = (gradient + noise / 100).astype(np.float32)
        field[t] = cells
        total += cells.sum(axis=1, dtype=np.float64)
    expected = pa.table({"latitude": latitude, "mean": total / (HOURS * LONGITUDES)})
    pq.write_table(expected, folder / "expected.parquet")


if __name__ == "__main__":
    main()
