"""Synthetic inputs for performance work — the scale that a small example does not reach.

``readings`` in ``pipelines.py`` is tiny so that it runs instantly; it keeps no thread busy and holds little state. The
files written here have millions of rows.

The engine reads only files. So an input is written once per scale, before the run and outside the time that a run
measures, and used again by later runs. ``NAUTILUS_BENCH_DIR`` says in which folder, by default ``nautilus-bench`` in the
temporary folder; delete it to get the space back.

The values are **deterministic** — what looks random draws from a fixed seed — so a digest of the values that a run
returned shows whether a change of the code changed an output, on any machine. The temperatures are multiples of 1/64,
whose sums a float64 holds exactly, so not even the order in which threads add them up can change the last bits.

Scale is read from the environment so the same built-in pipeline serves both a quick check and a real benchmark without
code edits:

* ``NAUTILUS_BENCH_ROWS``  — rows (default 10,000,000)
* ``NAUTILUS_BENCH_BATCH`` — rows per row group of the Parquet file, which is what a thread takes at a time (default 131,072)
* ``NAUTILUS_BENCH_KEYS``  — distinct keys (default 1000)
* ``NAUTILUS_BENCH_SKEW``  — how much hotter the first keys are, for ``bench-skew`` (default 1.2)

The ``bench-geo-*`` pipelines read a gridded field sized by its own knobs — ``NAUTILUS_GEO_DAYS`` /
``NAUTILUS_GEO_NLAT`` / ``NAUTILUS_GEO_NLON`` / ``NAUTILUS_GEO_BATCH`` (see :func:`geo_bench_params`).

numpy is no dependency of nautilus, and these pipelines run wherever it is installed, so ``pyarrow.compute`` makes the
values.
"""

from __future__ import annotations

import os
import struct
import tempfile
from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import nautilus as nt
from nautilus.testing._files import write_zarr_array, write_zarr_group, write_zarr_metadata

#: Fixed so that a second run reads the same input, even where the data looks random.
_SEED = 0x5EED

#: Part of every file name. Raise it with any change to the values, or an old file is taken for the new one.
_VERSION = 1

# Default scale, shared by bench_params and the `nautilus bench` harness so both agree on one baseline.
DEFAULT_ROWS = 10_000_000
DEFAULT_BATCH = 131_072
DEFAULT_KEYS = 1000

# Default grid for the geospatial benchmarks (a time × lat × lon field): ten days of hourly data over a 181×360 grid —
# ~15.6M cells, and the (lat, lon, hour) climatology has ~1.6M groups of ten, the high-cardinality-small-group
# aggregation the `bench-geo-climatology` pipeline exists to stress.
GEO_DEFAULT_DAYS = 10
GEO_DEFAULT_NLAT = 181
GEO_DEFAULT_NLON = 360
GEO_DEFAULT_BATCH = 65_536

#: Five disjoint lat/lon boxes (name, lat_min, lat_max, lon_min, lon_max) — the vector side of
#: `bench-geo-zonal-vector`.
GEO_REGIONS: list[tuple[str, float, float, float, float]] = [
    ("Sahara", 18.0, 30.0, 0.0, 30.0),
    ("Amazon", -10.0, 5.0, 290.0, 310.0),
    ("Australia_Outback", -30.0, -20.0, 125.0, 140.0),
    ("Greenland", 65.0, 80.0, 300.0, 340.0),
    ("SE_Asia", 5.0, 20.0, 95.0, 110.0),
]


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be a whole number, not {raw!r}") from None


def bench_params() -> dict[str, int]:
    """Resolve the benchmark scale from the environment (with defaults). One place so every builder and
    any reporting agent reads the same knobs."""
    return {
        "rows": _env_int("NAUTILUS_BENCH_ROWS", DEFAULT_ROWS),
        "batch_rows": _env_int("NAUTILUS_BENCH_BATCH", DEFAULT_BATCH),
        "key_cardinality": _env_int("NAUTILUS_BENCH_KEYS", DEFAULT_KEYS),
    }


def geo_bench_params() -> dict[str, int]:
    """Grid scale for the geospatial benchmarks, from the environment (with defaults) — the geo analog of
    :func:`bench_params`. ``NAUTILUS_GEO_DAYS`` sets the number of hourly days (so timesteps = 24×days and
    a climatology group has ``days`` members), ``NAUTILUS_GEO_NLAT`` / ``NAUTILUS_GEO_NLON`` the spatial
    window, ``NAUTILUS_GEO_BATCH`` the rows per row group of the climatology's Parquet file."""
    return {
        "n_days": _env_int("NAUTILUS_GEO_DAYS", GEO_DEFAULT_DAYS),
        "nlat": _env_int("NAUTILUS_GEO_NLAT", GEO_DEFAULT_NLAT),
        "nlon": _env_int("NAUTILUS_GEO_NLON", GEO_DEFAULT_NLON),
        "rows_per_batch": _env_int("NAUTILUS_GEO_BATCH", GEO_DEFAULT_BATCH),
    }


# --- the inputs, each written once --------------------------------------------------------------


def _input(name: str, write: Callable[[Path], None]) -> Path:
    """The file or folder of this name, which ``write`` makes if it is not there yet. The name must tell its scale."""
    default = Path(tempfile.gettempdir()) / "nautilus-bench"
    folder = Path(os.environ.get("NAUTILUS_BENCH_DIR") or default)
    path = folder / f"v{_VERSION}-{name}"
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    # It gets its name when it is complete, so a run that is interrupted here leaves nothing that looks like an input.
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        made = Path(scratch) / name
        write(made)
        try:
            made.replace(path)
        except OSError:
            # Another process has made the same folder in the meantime.
            if not path.exists():
                raise
    return path


def _modulo(number: pa.Array, by: int) -> pa.Array:
    return pc.subtract(number, pc.multiply(pc.divide(number, by), by))


def keyed_rows(*, rows: int, batch_rows: int, key_cardinality: int, skew: float = 0.0) -> Path:
    """A Parquet file with an int64 column ``key`` from 0 to ``key_cardinality`` - 1.

    Without ``skew`` the keys go round, so all have as many rows. With it the rows of a key fall with its number, about
    as 1 / (key + 1) ** skew, so a few keys are hot.
    """
    if min(batch_rows, key_cardinality) < 1 or rows < 0:
        raise ValueError(
            f"expected at least one row per batch and one key, not {batch_rows} and {key_cardinality}"
        )

    def keys(first: int, count: int) -> pa.Array:
        if skew <= 0:
            return _modulo(pa.arange(first, first + count), key_cardinality)
        # The inverse of the distribution function of x ** -skew between 1 and the number of keys + 1.
        uniform = pc.random(count, initializer=_SEED + first)
        end = key_cardinality + 1.0
        if skew == 1:
            place = pc.power(end, uniform)
        else:
            power = 1.0 - skew
            place = pc.power(pc.add(pc.multiply(uniform, end**power - 1.0), 1.0), 1.0 / power)
        # Rounding can reach the end itself.
        return pc.min_element_wise(
            pc.subtract(pc.floor(place).cast(pa.int64()), 1), key_cardinality - 1
        )

    def write(path: Path) -> None:
        with pq.ParquetWriter(path, pa.schema([("key", pa.int64())])) as writer:
            for first in range(0, rows, batch_rows):
                writer.write_table(pa.table({"key": keys(first, min(batch_rows, rows - first))}))

    kind = f"skew{skew}" if skew > 0 else "even"
    return _input(f"keyed-{rows}-{batch_rows}-{key_cardinality}-{kind}.parquet", write)


def latitudes(nlat: int) -> list[float]:
    """From pole to pole, both included."""
    return [90.0 - 180.0 * at / max(1, nlat - 1) for at in range(nlat)]


def longitudes(nlon: int) -> list[float]:
    return [360.0 * at / nlon for at in range(nlon)]


def _temperatures(hour: int, nlat: int, nlon: int) -> pa.Array:
    """The field at one hour in K, as float32: warmer towards the equator, plus noise that depends on the hour alone, so
    that the Parquet and the Zarr input agree."""
    cells = nlat * nlon
    band = pc.divide(pa.arange(0, cells), nlon)
    latitude = pa.array(latitudes(nlat)).take(band)
    of_pole = pc.divide(latitude, 90.0)
    warm = pc.subtract(303.0, pc.multiply(30.0, pc.multiply(of_pole, of_pole)))
    noise = pc.multiply(pc.subtract(pc.random(cells, initializer=_SEED + hour), 0.5), 12.0)
    return pc.divide(pc.round(pc.multiply(pc.add(warm, noise), 64.0)), 64.0).cast(pa.float32())


def _reflectances(seed: int, low: float, high: float, cells: int) -> pa.Array:
    uniform = pc.random(cells, initializer=seed)
    return pc.add(pc.multiply(uniform, high - low), low).cast(pa.float32())


def _check_grid(n_days: int, nlat: int, nlon: int) -> None:
    if min(n_days, nlat, nlon) < 1:
        raise ValueError(f"expected at least one day and one cell, not {n_days} of {nlat} x {nlon}")


def grid_zarr(*, n_days: int, nlat: int, nlon: int) -> Path:
    """An ERA5-like field as a Zarr group: float32 arrays ``temperature``, ``red`` and ``nir`` over time, latitude and
    longitude, with a chunk per hour."""
    _check_grid(n_days, nlat, nlon)
    hours, cells = 24 * n_days, nlat * nlon

    def write(path: Path) -> None:
        write_zarr_group(path)
        dimensions = ("time", "latitude", "longitude")
        made: dict[str, Callable[[int], pa.Array]] = {
            "temperature": lambda hour: _temperatures(hour, nlat, nlon),
            "red": lambda hour: _reflectances(_SEED + hours + 2 * hour, 0.02, 0.3, cells),
            "nir": lambda hour: _reflectances(_SEED + hours + 2 * hour + 1, 0.2, 0.6, cells),
        }
        for name, plane in made.items():
            write_zarr_metadata(
                path / name,
                shape=(hours, nlat, nlon),
                chunks=(1, nlat, nlon),
                data_type="float32",
                dimensions=dimensions,
            )
            for hour in range(hours):
                file = path / name / "c" / str(hour) / "0" / "0"
                file.parent.mkdir(parents=True)
                file.write_bytes(memoryview(plane(hour).buffers()[1])[: 4 * cells])
        for name, values in (("latitude", latitudes(nlat)), ("longitude", longitudes(nlon))):
            packed = memoryview(struct.pack(f"{len(values)}d", *values)).cast("d")
            write_zarr_array(path / name, packed, dimensions=[name])

    return _input(f"grid-{n_days}-{nlat}-{nlon}.zarr", write)


def grid_parquet(*, n_days: int, nlat: int, nlon: int, rows_per_batch: int) -> Path:
    """The temperatures of :func:`grid_zarr` as a table with a row per cell: ``value``, and ``gid``, the number of its
    (latitude, longitude, hour of the day)."""
    _check_grid(n_days, nlat, nlon)

    def write(path: Path) -> None:
        cell = pc.multiply(pa.arange(0, nlat * nlon), 24)
        schema = pa.schema([("gid", pa.int64()), ("value", pa.float32())])
        with pq.ParquetWriter(path, schema) as writer:
            for hour in range(24 * n_days):
                gid = pc.add(cell, hour % 24)
                rows = pa.table({"gid": gid, "value": _temperatures(hour, nlat, nlon)})
                writer.write_table(rows, row_group_size=rows_per_batch)

    return _input(f"grid-{n_days}-{nlat}-{nlon}-{rows_per_batch}.parquet", write)


def region_labels(nlat: int, nlon: int) -> nt.Raster:
    """For each cell of the grid the place in :data:`GEO_REGIONS` of the box that it lies in, and none outside."""
    labels = bytearray(b"\xff" * (nlat * nlon))  # -1 as int8
    lon = longitudes(nlon)
    for row, latitude in enumerate(latitudes(nlat)):
        for region, (_, south, north, west, east) in enumerate(GEO_REGIONS):
            if south <= latitude <= north:
                for column, longitude in enumerate(lon):
                    if west <= longitude <= east:
                        labels[row * nlon + column] = region
    return nt.raster(memoryview(labels).cast("b", (nlat, nlon)), missing=-1)


def station_readings() -> Path:
    """Twelve temperatures of three stations, one of them missing."""

    def write(path: Path) -> None:
        celsius = [4.5, 11.0, 19.5, 6.0, None, 21.0, 5.5, 12.5, 20.0, 4.0, 12.0, 23.5]
        stations = pa.array([at % 3 + 1 for at in range(len(celsius))], pa.int32())
        pq.write_table(pa.table({"station": stations, "celsius": celsius}), path)

    return _input("readings.parquet", write)
