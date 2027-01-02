"""Real-world Source Cooperative Icechunk virtual dataset benchmarks:

- ``icechunk-roms-s3``: PacIOOS ROMS Hawaii 4-D ocean reanalysis (64 x 36 x 195 x 295, 4 variables = 2.12 GB across
  256 virtual NetCDF chunks served directly from Source Cooperative S3).
- ``icechunk-noaa-ohc``: NOAA CoastWatch North Pacific daily Ocean Heat Content suite (1,356 x 241 x 721, 943 MB
  across 1,356 virtual compressed NetCDF4/HDF5 chunks).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import nautilus as nt
from jobs.common import Test, expected_path, store
from nautilus import col

ROMS_S3_REPO = "s3://us-west-2.opendata.source.coop/ocean-icechunks/test-repo/s3-vs-https/roms_reanalysis_8day/S"
NOAA_OHC_NP_REPO = "s3://us-west-2.opendata.source.coop/ocean-icechunks/noaa-ohc/np"


def roms_s3() -> nt.Dataset:
    """Vertical ocean temperature, salinity, and current-speed profile across 36 depth levels."""
    ds = nt.read_icechunk(
        ROMS_S3_REPO,
        virtual_chunk_containers={
            "s3://ocean-icechunks/": {
                "region": "us-west-2",
                "anonymous": True,
                "endpoint": "https://data.source.coop",
            }
        },
        storage_options={"region": "us-west-2", "anonymous": True},
    )
    speed = (col("u") * col("u") + col("v") * col("v")).sqrt()
    return (
        ds.filter(
            (col("temp") < 1e10) & (col("salt") < 1e10) & (col("u") < 1e10) & (col("v") < 1e10)
        )
        .group_by("depth")
        .agg(
            mean_temp=col("temp").mean(),
            mean_salt=col("salt").mean(),
            mean_speed=speed.mean(),
            max_speed=speed.max(),
            n=col("temp").count(),
        )
    )


def noaa_ohc() -> nt.Dataset:
    """Zonal North Pacific sea surface temperature climatology across 241 latitude bands."""
    ds = nt.read_icechunk(
        NOAA_OHC_NP_REPO,
        group="/daily",
        virtual_chunk_containers={"https://coastwatch.noaa.gov/": None},
        storage_options={"region": "us-west-2", "anonymous": True},
    )
    return (
        ds.filter(col("sst") == col("sst"))
        .group_by("latitude")
        .agg(
            mean_sst=col("sst").mean(),
            max_sst=col("sst").max(),
            n=col("sst").count(),
        )
    )


def _diff_tol(
    test: str, result: pa.Table | None, keys: list[str], rtol: float = 1e-5
) -> str | None:
    if result is None:
        return "no table returned"
    expected_tbl = pq.read_table(f"{expected_path(test)}.parquet", filesystem=store())
    if result.num_rows != expected_tbl.num_rows:
        return f"{result.num_rows} rows, expected {expected_tbl.num_rows}"
    order = [(k, "ascending") for k in keys]
    result = result.select(expected_tbl.column_names).sort_by(order)
    expected_tbl = expected_tbl.sort_by(order)
    for name in expected_tbl.column_names:
        got, want = result[name].to_numpy(), expected_tbl[name].to_numpy()
        if want.dtype.kind == "f":
            same = np.isclose(
                got.astype("f8"), want.astype("f8"), rtol=rtol, atol=rtol, equal_nan=True
            )
        else:
            same = got == want
        if not same.all():
            at = int(np.argmin(same))
            return f"{name} is {got[at]} in the row {expected_tbl.slice(at, 1).to_pylist()[0]}"
    return None


def _collected_tol(name: str, job: Callable[[], nt.Dataset], keys: list[str]) -> Test:
    return Test(
        lambda _, **options: job().collect(**options),
        lambda _, table: _diff_tol(name, table, keys),
    )


TESTS = {
    "icechunk-roms-s3": _collected_tol("icechunk-roms-s3", roms_s3, ["depth"]),
    "icechunk-noaa-ohc": _collected_tol("icechunk-noaa-ohc", noaa_ohc, ["latitude"]),
}


def prepare() -> None:
    """Public source.coop repositories require no staging into TESTS_STORE."""


def expected() -> None:
    """Expected tables are generated independently by standard Python icechunk + numpy (baselines)."""
