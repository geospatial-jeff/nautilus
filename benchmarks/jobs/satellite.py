"""The test ``satellite-images``: two bands of some scenes, to an array per month and a table per week.

Its expected result has an array of numpy per month and output, and ``field_week.parquet``. All of it is too large for
the memory of a pod, so the comparison copies it to the pod's disk and maps it.
"""

from __future__ import annotations

import pathlib
import tempfile
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs
import pyarrow.parquet as pq

import nautilus as nt
from jobs.common import Test, expected_path, store
from jobs.sentinel import ADDRESS, SCENES, SOURCE, WINDOW, copy_images, field_raster, read
from nautilus import col

TEST = "satellite-images"
#: By how much an NDVI may differ from the expected one.
TOLERANCE = 1e-6


def images(root: str) -> nt.Sentinel2:
    return nt.Sentinel2(SCENES, ["red", "nir"], root=root)


def outputs(root: str, folder: pathlib.Path) -> list[nt.Output]:
    """The largest NDVI of every pixel in each month, and the mean NDVI of every field in each week."""
    pixels = nt.read_geotiff(images(root), window=WINDOW)
    fields = nt.raster(field_raster(WINDOW), missing=0)
    red, nir = col("red").cast("float32"), col("nir").cast("float32")
    keys = ("month", "iso_year", "iso_week", "y", "x")
    ndvi = pixels.select(*keys, ndvi=(nir - red) / (nir + red), field_id=fields)
    value = col("ndvi")
    monthly = ndvi.group_by("month", "y", "x").agg(
        ndvi_max=value.max(), observations=value.count().cast("uint16")
    )
    weekly = ndvi.group_by("iso_year", "iso_week", "field_id").agg(
        mean_ndvi=value.mean(), pixels=value.count()
    )
    return [
        monthly.write_zarr(folder / "monthly.zarr"),
        weekly.write_parquet(folder / "field_week.parquet"),
    ]


def reference(root: str, folder: pathlib.Path) -> None:
    """Computes the same with rasterio and numpy, a scene after the other."""
    fields = field_raster(WINDOW)
    size = int(fields.max()) + 1
    scenes = images(root).items().to_pylist()
    weeks: dict[tuple[int, int], np.ndarray] = {}
    for month in sorted({scene["month"] for scene in scenes}):
        largest = np.full(fields.shape, np.nan, "f4")
        observations = np.zeros(fields.shape, "u2")
        for scene in (scene for scene in scenes if scene["month"] == month):
            red, nir = (read(scene[band], WINDOW).astype("f4") for band in ("red", "nir"))
            # A band stores 0 where it has no data.
            valid = (red != 0) & (nir != 0)
            ndvi = np.full(fields.shape, np.nan, "f4")
            np.divide(nir - red, nir + red, out=ndvi, where=valid)
            np.fmax(largest, ndvi, out=largest)
            observations += valid
            sums = weeks.setdefault((scene["iso_year"], scene["iso_week"]), np.zeros((2, size)))
            sums[0] += np.bincount(fields[valid], ndvi[valid], size)
            sums[1] += np.bincount(fields[valid], minlength=size)
        np.save(folder / f"ndvi_max_{month}.npy", largest)
        np.save(folder / f"observations_{month}.npy", observations)
    tables = []
    for (year, week), (total, count) in sorted(weeks.items()):
        # Field 0 is the border.
        ids = np.flatnonzero(count[1:]) + 1
        columns = {
            "iso_year": np.full(len(ids), year, "i4"),
            "iso_week": np.full(len(ids), week, "i4"),
            "field_id": ids.astype("i4"),
            "mean_ndvi": total[ids] / count[ids],
            "pixels": count[ids].astype("i8"),
        }
        tables.append(pa.table(columns))
    pq.write_table(pa.concat_tables(tables), folder / "field_week.parquet")


def first_difference(made: pathlib.Path, expected: pathlib.Path) -> str | None:
    """The first difference between the files of :func:`outputs` and of :func:`reference`, or ``None``."""
    return _of_months(made, expected) or _of_fields(made, expected)


def _of_months(made: pathlib.Path, expected: pathlib.Path) -> str | None:
    import zarr

    group = zarr.open_group(made / "monthly.zarr", mode="r")
    for name in ("observations", "ndvi_max"):
        files = sorted(expected.glob(f"{name}_*.npy"))
        array = group[name]
        if array.shape[0] != len(files):
            return f"{name}: {array.shape[0]} months, expected {len(files)}"
        for month, file in enumerate(files):
            want = np.load(file, mmap_mode="r")
            # In strips, because a pod has no memory for a whole month in the types that this compares in.
            for top in range(0, len(want), 512):
                rows = slice(top, top + 512)
                same = np.isclose(array[month, rows], want[rows], 0, TOLERANCE, equal_nan=True)
                if not same.all():
                    row, column = np.argwhere(~same)[0]
                    return f"{file.stem}: first at row {top + row}, column {column}"
    return None


def _of_fields(made: pathlib.Path, expected: pathlib.Path) -> str | None:
    keys = ["iso_year", "iso_week", "field_id"]
    got, want = (
        # Older expected results have a row also for a field without pixels.
        pq.read_table(folder / "field_week.parquet", filters=pc.field("pixels") > 0).sort_by(
            [(key, "ascending") for key in keys]
        )
        for folder in (made, expected)
    )
    if got.num_rows != want.num_rows:
        return f"field_week: {got.num_rows} rows, expected {want.num_rows}"
    for name in [*keys, "pixels", "mean_ndvi"]:
        differs = ~np.isclose(got[name], want[name], 0, TOLERANCE)
        if differs.any():
            row = want.slice(int(np.argmax(differs)), 1).to_pylist()[0]
            return f"field_week: {name} differs first in the row {row}"
    return None


def run(folder: pathlib.Path, **options: Any) -> None:
    nt.run(outputs(ADDRESS, folder), **options)


def difference(folder: pathlib.Path, _: None) -> str | None:
    with tempfile.TemporaryDirectory() as copy:
        pa.fs.copy_files(expected_path(TEST), copy, source_filesystem=store())
        return first_difference(folder, pathlib.Path(copy))


TESTS = {TEST: Test(run, difference)}


def prepare() -> None:
    copy_images(images(SOURCE), images(ADDRESS), 4)


def expected() -> None:
    with tempfile.TemporaryDirectory() as made:
        reference(SOURCE, pathlib.Path(made))
        files = store()
        # A file of an older result would be taken for one of this.
        files.delete_dir_contents(expected_path(TEST), missing_dir_ok=True)
        pa.fs.copy_files(made, expected_path(TEST), destination_filesystem=files)
