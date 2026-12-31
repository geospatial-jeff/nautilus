"""Compare a program's output of the season with the reference.

Accepted for output A, one maximum and one count per month:

- ``ndvi_max_YYYY-MM.npy`` and ``observations_YYYY-MM.npy``
- the same names with ``.tif``, one band each
- ``monthly.zarr``, a group with arrays ``ndvi_max`` and ``observations`` of shape (month, y, x)

Accepted for output B: ``field_week.parquet``, a file or a directory of files, with the rows in any order.
Values must agree within ``TOLERANCE``; counts, the places of NaN and null, and the set of rows must agree exactly.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

TOLERANCE = 1e-6
KEYS = ["iso_year", "iso_week", "field_id"]


class Different(Exception):
    """The first difference found."""


def monthly(root: pathlib.Path, name: str, index: int, months: list[str]) -> np.ndarray:
    stem = f"{name}_{months[index]}"
    if (path := root / f"{stem}.npy").exists():
        return np.load(path, mmap_mode="r")
    if (path := root / f"{stem}.tif").exists():
        import rasterio

        with rasterio.open(path) as source:
            return source.read(1)
    if (path := root / "monthly.zarr").exists():
        import zarr

        array = zarr.open_group(path, mode="r")[name]
        if array.shape[0] != len(months):
            raise Different(f"{path}/{name}: {array.shape[0]} months, expected {len(months)}")
        return array[index]
    raise Different(f"no {stem}.npy, {stem}.tif or monthly.zarr in {root}")


def check_array(what: str, got: np.ndarray, want: np.ndarray) -> None:
    """Raise on the first differing pixel."""
    if got.shape != want.shape:
        raise Different(f"{what}: shape {got.shape}, expected {want.shape}")
    for top in range(0, len(want), 1024):
        a = np.asarray(got[top : top + 1024], dtype=np.float64)
        b = np.asarray(want[top : top + 1024], dtype=np.float64)
        gap = np.abs(a - b)
        bad = (np.isnan(a) != np.isnan(b)) | (gap > TOLERANCE)
        if bad.any():
            row, col = np.argwhere(bad)[0]
            raise Different(
                f"{what}: at row {top + row}, column {col}: {a[row, col]!r}, expected {b[row, col]!r}"
                f" ({int(bad.sum())} differing pixels in these 1024 rows)"
            )


def field_rows(root: pathlib.Path) -> dict[str, np.ndarray]:
    path = root / "field_week.parquet"
    if not path.exists():
        raise Different(f"no field_week.parquet in {root}")
    table = pq.read_table(path)
    if missing := {*KEYS, "mean_ndvi", "pixels"} - set(table.column_names):
        raise Different(f"field_week.parquet lacks columns {sorted(missing)}")
    table = table.take(pc.sort_indices(table, sort_keys=[(key, "ascending") for key in KEYS]))
    return {
        name: table[name].to_numpy(zero_copy_only=False) for name in [*KEYS, "mean_ndvi", "pixels"]
    }


def check_fields(got: dict, want: dict) -> None:
    n = min(len(got["field_id"]), len(want["field_id"]))
    differs = np.zeros(n, dtype=bool)
    for key in KEYS:
        differs |= got[key][:n] != want[key][:n]
    if differs.any() or len(got["field_id"]) != len(want["field_id"]):
        at = int(np.argmax(differs)) if differs.any() else n
        row = [
            tuple(int(side[key][at]) for key in KEYS) if at < len(side["field_id"]) else None
            for side in (got, want)
        ]
        raise Different(
            f"field_week: {len(got['field_id'])} rows, expected {len(want['field_id'])}; first differing key"
            f" {row[0]}, expected {row[1]} (iso_year, iso_week, field_id)"
        )
    # to_numpy has made NaN of a mean that is null.
    a, b = got["mean_ndvi"], want["mean_ndvi"]
    bad = (np.isnan(a) != np.isnan(b)) | (np.abs(a - b) > TOLERANCE)
    bad |= got["pixels"] != want["pixels"]
    if bad.any():
        at = int(np.argmax(bad))
        raise Different(
            f"field_week: {[int(want[key][at]) for key in KEYS]}: mean {a[at]!r} of"
            f" {got['pixels'][at]} pixels, expected {b[at]!r} of {want['pixels'][at]}"
            f" ({int(bad.sum())} rows differ)"
        )


def difference(output: pathlib.Path, reference: pathlib.Path, months: list[str]) -> str | None:
    """The first difference, or ``None``. ``months`` is in order."""
    try:
        for name in ("observations", "ndvi_max"):
            for i, month in enumerate(months):
                got, want = (monthly(root, name, i, months) for root in (output, reference))
                check_array(f"{name} {month}", got, want)
        check_fields(field_rows(output), field_rows(reference))
    except Different as found:
        return str(found)
    return None
