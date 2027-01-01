"""The test ``satellite-images``: two bands of some scenes, to an array per month and a table per week.

- ``satellite.py prepare FOLDER`` runs in the calling pod before the first run.
- ``satellite.py expected`` computes the expected result and puts it in the bucket. It needs rasterio, which no pod
  has, so it runs on the machine of a developer: once for a bucket, and again after a change to ``scenes.json`` or to
  the job.

``scenes.json`` names the scenes of the job and the window that it reads of each. A run reads their images from the
bucket of the tests and not from the public one that they are copied from: that is in us-west-2, and pods in another
region would measure the way there. The files are copied whole and under their own names, so that a run asks our bucket
for what it would ask the public one for.

The expected result is what rasterio and numpy compute from the public files, so neither nautilus nor the copy has a
part in it.
"""

from __future__ import annotations

import json
import pathlib
import shutil
import sys
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs
import pyarrow.parquet as pq
from common import EXPECTED, HOME, copy_all, path_of, store

import nautilus as nt
from nautilus import col

_JOB = json.loads((pathlib.Path(__file__).resolve().parent / "scenes.json").read_text())
SCENES = [scene["id"] for scene in _JOB["scenes"]]
WINDOW = nt.Window(
    *(_JOB["window_10m"][side] for side in ("row_off", "col_off", "height", "width"))
)
#: The public bucket of Sentinel-2 images, as anybody can read it.
SOURCE = "https://sentinel-cogs.s3.us-west-2.amazonaws.com"
#: Where nautilus reads them.
ADDRESS = f"{HOME}/sentinel-cogs"
#: Where the expected result is kept.
KEPT = f"{EXPECTED}/satellite-images"
#: By how much an NDVI may differ from the expected one.
TOLERANCE = 1e-6
#: The fields lie in this many strips of the window, and in this many columns of each strip.
FIELD_ROWS, FIELD_COLS = 128, 125


def field_raster(height: int, width: int) -> np.ndarray:
    """An int32 raster of field ids, the same on every call: from 1 inside a field, and 0 on the borders between."""
    rng = np.random.default_rng(20230517)

    def cuts(length: int, parts: int) -> np.ndarray:
        step = length / parts
        inner = np.arange(1, parts) * step + rng.uniform(-0.3, 0.3, parts - 1) * step
        return np.concatenate(([0], np.round(inner).astype(np.int64), [length]))

    fields = np.zeros((height, width), dtype=np.int32)
    rows = cuts(height, FIELD_ROWS)
    for i in range(FIELD_ROWS):
        cols = cuts(width, FIELD_COLS)
        ids = np.arange(1, FIELD_COLS + 1, dtype=np.int32) + i * FIELD_COLS
        line = np.repeat(ids, np.diff(cols))
        line[cols[:-1]] = 0
        fields[rows[i] + 1 : rows[i + 1]] = line
    return fields


def images(root: str) -> nt.Sentinel2:
    """The images of the job below ``root``."""
    return nt.Sentinel2(SCENES, bands=["red", "nir"], root=root)


def outputs(root: str, out: pathlib.Path) -> list[nt.Output]:
    """The job: the largest NDVI of every pixel in each month, and the mean NDVI of every field in each week."""
    pixels = nt.read_geotiff(images(root), window=WINDOW)
    fields = nt.raster(field_raster(WINDOW.height, WINDOW.width), missing=0)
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
        monthly.write_zarr(out / "monthly.zarr"),
        weekly.write_parquet(out / "field_week.parquet"),
    ]


def reference(root: str, out: pathlib.Path) -> None:
    """Computes the same with rasterio and numpy, a scene after the other: an array of numpy per month and output, and
    ``field_week.parquet``."""
    import rasterio
    import rasterio.windows

    def read(address: str) -> np.ndarray:
        place = (WINDOW.column, WINDOW.row, WINDOW.width, WINDOW.height)
        with rasterio.open(address) as image:
            return image.read(1, window=rasterio.windows.Window(*place)).astype("f4")

    fields = field_raster(WINDOW.height, WINDOW.width)
    size = FIELD_ROWS * FIELD_COLS + 1
    scenes = images(root).items().to_pylist()
    weeks: dict[tuple[int, int], np.ndarray] = {}
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for month in sorted({scene["month"] for scene in scenes}):
            largest = np.full(fields.shape, np.nan, "f4")
            observations = np.zeros(fields.shape, "u2")
            for scene in (scene for scene in scenes if scene["month"] == month):
                red, nir = read(scene["red"]), read(scene["nir"])
                # A band stores 0 where it has no data.
                valid = (red != 0) & (nir != 0)
                ndvi = np.full(fields.shape, np.nan, "f4")
                np.divide(nir - red, nir + red, out=ndvi, where=valid)
                np.fmax(largest, ndvi, out=largest)
                observations += valid
                sums = weeks.setdefault((scene["iso_year"], scene["iso_week"]), np.zeros((2, size)))
                sums[0] += np.bincount(fields[valid], ndvi[valid], size)
                sums[1] += np.bincount(fields[valid], minlength=size)
            np.save(out / f"ndvi_max_{month}.npy", largest)
            np.save(out / f"observations_{month}.npy", observations)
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
    pq.write_table(pa.concat_tables(tables), out / "field_week.parquet")


def difference(out: pathlib.Path, expected: pathlib.Path) -> str | None:
    """The first difference between what :func:`outputs` and :func:`reference` wrote, or ``None``."""
    import zarr

    months = sorted(set(images(ADDRESS).items()["month"].to_pylist()))
    made = zarr.open_group(out / "monthly.zarr", mode="r")
    for name in ("observations", "ndvi_max"):
        if made[name].shape != (len(months), WINDOW.height, WINDOW.width):
            return f"{name}: shape {made[name].shape}"
        for index, month in enumerate(months):
            want = np.load(expected / f"{name}_{month}.npy", mmap_mode="r")
            differs = ~np.isclose(made[name][index], want, rtol=0, atol=TOLERANCE, equal_nan=True)
            if differs.any():
                row, column = np.argwhere(differs)[0]
                return f"{name} {month}: {differs.sum()} pixels, the first at row {row}, column {column}"

    keys = ["iso_year", "iso_week", "field_id"]
    found, wanted = (fields_of(folder, keys) for folder in (out, expected))
    if found.num_rows != wanted.num_rows:
        return f"field_week: {found.num_rows} rows, expected {wanted.num_rows}"
    for name in [*keys, "pixels", "mean_ndvi"]:
        got, want = (np.asarray(table[name], dtype="f8") for table in (found, wanted))
        differs = np.abs(got - want) > (TOLERANCE if name == "mean_ndvi" else 0)
        if differs.any():
            at = int(np.argmax(differs))
            row = {key: wanted[key][at].as_py() for key in keys}
            return f"field_week: {name} of {row}: {got[at]}, expected {want[at]}"
    return None


def fields_of(folder: pathlib.Path, keys: list[str]) -> pa.Table:
    """The fields of each week that have a pixel, in the order of the keys."""
    table = pq.read_table(folder / "field_week.parquet")
    return table.filter(pc.field("pixels") > 0).sort_by([(key, "ascending") for key in keys])


def folders(folder: str) -> tuple[pathlib.Path, pathlib.Path]:
    """In a folder of the calling pod: where the expected result is, and where a run writes its own."""
    home = pathlib.Path(folder) / "satellite"
    return home / "expected", home / "out"


def prepare(folder: str) -> None:
    """Copies to the bucket the images that it lacks, and the expected result from the bucket to ``folder``, because
    the comparison maps its files into memory."""
    files = store()
    public, ours = (
        [address for band in ("red", "nir") for address in images(root).items()[band].to_pylist()]
        for root in (SOURCE, ADDRESS)
    )
    copy_all(files, zip(public, ours, strict=True), 4)

    here, _ = folders(folder)
    shutil.rmtree(here, ignore_errors=True)
    here.mkdir(parents=True)
    if files.get_file_info(path_of(KEPT)).type == pa.fs.FileType.NotFound:
        sys.exit(f"{KEPT} is missing: `satellite.py expected` makes it")
    pa.fs.copy_files(path_of(KEPT), str(here), source_filesystem=files)


def expected() -> None:
    """Computes the expected result and puts it in the bucket, in place of the one that is there."""
    with tempfile.TemporaryDirectory() as made:
        reference(SOURCE, pathlib.Path(made))
        files = store()
        # Whatever is there would otherwise be copied to every calling pod with the new files.
        files.delete_dir_contents(path_of(KEPT), missing_dir_ok=True)
        pa.fs.copy_files(made, path_of(KEPT), destination_filesystem=files)
    print(f"wrote the expected result to {KEPT}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["expected"]:
        expected()
    elif len(sys.argv) == 3 and sys.argv[1] == "prepare":
        prepare(sys.argv[2])
    else:
        sys.exit("usage: satellite.py prepare FOLDER | expected")
