"""Shared S3 helpers, Sentinel-2 scene catalog, and exact reference validation for baseline benchmarks.

Validates every baseline engine against the exact same ``expected/`` files in ``TESTS_STORE`` that
Nautilus benchmarks validate against.
"""

from __future__ import annotations

import datetime
import json
import os
import pathlib
import re
import uuid
from typing import Any

import boto3
import numpy as np
import pyarrow as pa
import pyarrow.fs
import pyarrow.parquet as pq
import zarr

HOME = os.environ.get("TESTS_STORE", "").rstrip("/")
REGION = os.environ.get("AWS_REGION", "us-east-2")
TOLERANCE = 1e-9

JOBS_DIR = pathlib.Path(__file__).resolve().parent.parent / "jobs"
SCENES: list[str] = json.loads((JOBS_DIR / "scenes.json").read_text())
ARCHIVE: list[str] = json.loads((JOBS_DIR / "archive.json").read_text())

FHVHV_FILES = [f"fhvhv_tripdata_2024-{m:02d}.parquet" for m in range(1, 13)]
CLICKBENCH_FILES = [f"hits_{i}.parquet" for i in range(100)]
AIRPORTS = [1, 132, 138]
ERA5_GRID = (721, 1440)
S2_FULL_SHAPE = (10980, 10980)
S2_WINDOW = (4096, 4096, 6144, 6144)  # row, col, height, width
MONTHLY_WINDOW = (400, 400, 1024, 1024)
NDVI_COG_WINDOW = (4100, 4150, 2200, 2400)

S2_BANDS = {
    "coastal": "B01",
    "red": "B04",
    "nir": "B08",
    "nir09": "B09",
}


def home() -> str:
    val = os.environ["TESTS_STORE"].rstrip("/")
    return val


def path_of(uri: str) -> str:
    return uri.removeprefix("s3://")


def pa_s3() -> pa.fs.S3FileSystem:
    return pa.fs.S3FileSystem(region=REGION, request_timeout=60)


def s3_storage_options() -> dict[str, Any]:
    return {"anon": False, "client_kwargs": {"region_name": REGION}}


def boto_credentials() -> tuple[str, str, str | None]:
    session = boto3.Session(region_name=REGION)
    creds = session.get_credentials()
    if creds is None:
        raise RuntimeError("No AWS credentials available from environment / EKS Pod Identity")
    frozen = creds.get_frozen_credentials()
    return frozen.access_key, frozen.secret_key, frozen.token


def s2_scenes_table(scene_ids: list[str], bands: list[str]) -> list[dict[str, str]]:
    root = f"{home()}/sentinel-cogs/sentinel-s2-l2a-cogs"
    rows: list[dict[str, str]] = []
    for name in scene_ids:
        m = re.fullmatch(r"S2[A-Z]_([1-9]\d?)([C-X])([A-Z]{2})_(\d{8})_\d+_L2A", name, re.ASCII)
        if m is None:
            raise ValueError(f"invalid Sentinel-2 scene id: {name!r}")
        zone, lat, sq, ymd = m.group(1), m.group(2), m.group(3), m.group(4)
        date = datetime.date.fromisoformat(ymd)
        folder = f"{root}/{zone}/{lat}/{sq}/{date.year}/{date.month}/{name}"
        row = {"scene": name, "month": f"{date:%Y-%m}"}
        for b in bands:
            row[b] = f"{folder}/{S2_BANDS[b]}.tif"
        rows.append(row)
    return rows


def alloc_s3_prefix(prefix_name: str) -> str:
    return f"{home()}/runs/{prefix_name}-{uuid.uuid4().hex}.zarr"


def delete_s3_prefix(uri: str) -> None:
    files = pa_s3()
    prefix = path_of(uri)
    try:
        info = files.get_file_info(prefix)
        if info.type != pa.fs.FileType.NotFound:
            files.delete_dir(prefix)
    except OSError:
        pass


def expected_path(test: str) -> str:
    return f"{path_of(home())}/expected/{test}"


def check_table(
    test: str, result: pa.Table, keys: list[str], *, rtol: float = TOLERANCE
) -> str | None:
    """Compare a PyArrow table against ``expected/<test>.parquet`` (order-insensitive)."""
    expected = pq.read_table(f"{expected_path(test)}.parquet", filesystem=pa_s3())
    if result.num_rows != expected.num_rows:
        return f"{result.num_rows} rows, expected {expected.num_rows}"
    # Select only expected columns in expected order
    missing = set(expected.column_names) - set(result.column_names)
    if missing:
        return f"missing columns {sorted(missing)}"
    result = result.select(expected.column_names)
    order = [(k, "ascending") for k in keys]
    result, expected = result.sort_by(order), expected.sort_by(order)
    for name in expected.column_names:
        got, want = result[name].to_numpy(), expected[name].to_numpy()
        if want.dtype.kind == "f":
            same = np.isclose(
                got.astype("f8"), want.astype("f8"), rtol=rtol, atol=rtol, equal_nan=True
            )
        else:
            same = got == want
        if not same.all():
            at = int(np.argmin(same))
            return f"{name}: got {got[at]!r}, expected {want[at]!r} at row {at}"
    return None


def check_era5_extremes_s3(s3_uri: str, local_dir: pathlib.Path) -> str | None:
    """Verify an S3 Zarr v3 ERA5 extremes store against ``expected/temperature-extremes.parquet``."""
    files = pa_s3()
    prefix = path_of(s3_uri)
    local = local_dir / "extremes.zarr"
    pa.fs.copy_files(prefix, str(local), source_filesystem=files)
    group = zarr.open_group(local, mode="r")
    grids = {name: np.asarray(group[name][:]) for name in ("lowest", "highest", "mean")}
    row, col = np.indices(ERA5_GRID)
    table = pa.table(
        {"row": row.ravel(), "column": col.ravel(), **{k: v.ravel() for k, v in grids.items()}}
    )
    return check_table("temperature-extremes", table, ["row", "column"], rtol=1e-5)


def check_satellite_s3(s3_uri: str, local_dir: pathlib.Path) -> str | None:
    """Verify an S3 Zarr v3 full-tile Sentinel-2 NDVI store against ``expected/satellite-images/``."""
    files = pa_s3()
    prefix = path_of(s3_uri)
    local = local_dir / "verify.zarr"
    (local / "ndvi").mkdir(parents=True, exist_ok=True)
    for rel in ("zarr.json", "ndvi/zarr.json"):
        with files.open_input_file(f"{prefix}/{rel}") as src:
            (local / rel).write_bytes(src.read())
    months = sorted({r["month"] for r in s2_scenes_table(SCENES, ["red"])})
    for m in range(len(months)):
        for ty in range(4, 10):
            for tx in range(4, 10):
                rel = f"ndvi/c/{m}/{ty}/{tx}"
                if files.get_file_info(f"{prefix}/{rel}").type == pa.fs.FileType.File:
                    dst = local / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with files.open_input_file(f"{prefix}/{rel}") as src:
                        dst.write_bytes(src.read())
    made = zarr.open_array(local / "ndvi", mode="r")
    r0, c0, h, w = S2_WINDOW
    for at, month in enumerate(months):
        with files.open_input_file(
            f"{expected_path('satellite-images')}/ndvi_max_{month}.npy"
        ) as fh:
            want = np.load(fh)
        for top in range(0, h, 512):
            got_strip = np.asarray(made[at, r0 + top : r0 + top + 512, c0 : c0 + w])
            want_strip = want[top : top + 512]
            if not np.allclose(got_strip, want_strip, rtol=0, atol=1e-5, equal_nan=True):
                return f"{month} differs in 512 rows from {top}"
    return None


def check_ndvi_cog(cog_path: pathlib.Path) -> str | None:
    """Verify a 2-D NDVI GeoTIFF against ``expected/ndvi-cog/ndvi_max.npy``."""
    import rasterio

    with pa_s3().open_input_file(f"{expected_path('ndvi-cog')}/ndvi_max.npy") as fh:
        want = np.load(fh)
    with rasterio.open(cog_path) as ds:
        got = ds.read(1)
    if got.shape != want.shape:
        return f"shape {got.shape}, expected {want.shape}"
    if not np.allclose(got, want, rtol=0, atol=1e-5, equal_nan=True):
        return "COG pixel values differ from expected"
    return None
