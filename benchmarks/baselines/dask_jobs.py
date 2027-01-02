"""Distributed Dask + Xarray + Rasterio implementations of the Nautilus EKS benchmark suite.

Each job is a ``(run, verify)`` pair so timing covers ONLY the engine work (opening input, planning,
executing, and committing output), never downloading reference outputs or cleaning up S3 prefixes.
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import boto3
import dask
import dask.array as da
import dask.dataframe as dd
import icechunk
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
import rasterio.session
import rasterio.windows
import xarray as xr
import zarr
from dask.distributed import Client

from baselines.common import (
    AIRPORTS,
    ARCHIVE,
    CLICKBENCH_FILES,
    FHVHV_FILES,
    MONTHLY_WINDOW,
    REGION,
    S2_FULL_SHAPE,
    SCENES,
    alloc_s3_prefix,
    check_era5_extremes_s3,
    check_satellite_s3,
    check_table,
    delete_s3_prefix,
    home,
    s2_scenes_table,
    s3_storage_options,
)


@dataclasses.dataclass(frozen=True)
class DaskJob:
    run: Callable[[Client, pathlib.Path], Any]
    verify: Callable[[pathlib.Path, Any], str | None]


def _fhvhv_uris(files: list[str] | None = None) -> list[str]:
    base = f"{home()}/fhvhv-2024"
    return [f"{base}/{name}" for name in (files or FHVHV_FILES)]


def _clickbench_uris() -> list[str]:
    base = f"{home()}/clickbench-hits"
    return [f"{base}/{name}" for name in CLICKBENCH_FILES]


# ---------------------------------------------------------------------------
# Parquet benchmarks (dask.dataframe + pyarrow)
# ---------------------------------------------------------------------------


def _zone_revenue(client: Client, workdir: pathlib.Path) -> pa.Table:
    df = dd.read_parquet(
        _fhvhv_uris(),
        columns=["PULocationID", "base_passenger_fare", "tips", "driver_pay", "trip_miles"],
        engine="pyarrow",
        split_row_groups=True,
        storage_options=s3_storage_options(),
    ).assign(_one=1)
    out = (
        df.groupby("PULocationID")
        .agg(
            trips=("_one", "sum"),
            fares=("base_passenger_fare", "sum"),
            tips=("tips", "sum"),
            driver_pay=("driver_pay", "sum"),
            miles=("trip_miles", "sum"),
        )
        .compute()
        .reset_index()
        .rename(columns={"PULocationID": "zone"})
    )
    return pa.Table.from_pandas(out, preserve_index=False)


def _airport_pickups(client: Client, workdir: pathlib.Path) -> pa.Table:
    df = dd.read_parquet(
        _fhvhv_uris(),
        columns=["PULocationID", "DOLocationID", "base_passenger_fare", "trip_miles", "trip_time"],
        filters=[("PULocationID", "in", AIRPORTS)],
        engine="pyarrow",
        split_row_groups=True,
        storage_options=s3_storage_options(),
    )
    df = df.assign(minutes=df["trip_time"].astype("float64") / 60.0, _one=1)
    out = (
        df.groupby("DOLocationID")
        .agg(
            trips=("_one", "sum"),
            fare=("base_passenger_fare", "mean"),
            miles=("trip_miles", "mean"),
            minutes=("minutes", "mean"),
        )
        .compute()
        .reset_index()
        .rename(columns={"DOLocationID": "zone"})
    )
    return pa.Table.from_pandas(out, preserve_index=False)


def _trips_od_matrix(client: Client, workdir: pathlib.Path) -> pa.Table:
    df = dd.read_parquet(
        _fhvhv_uris(),
        columns=[
            "hvfhs_license_num",
            "PULocationID",
            "DOLocationID",
            "trip_miles",
            "base_passenger_fare",
            "tips",
        ],
        filters=[("trip_miles", ">=", 0.5), ("trip_miles", "<=", 50.0)],
        engine="pyarrow",
        split_row_groups=True,
        storage_options=s3_storage_options(),
    )
    net_fare = df["base_passenger_fare"].abs() + df["tips"].fillna(0.0)
    df = df.assign(net_fare=net_fare, is_big=(net_fare > 100.0).astype("int8"), _one=1)
    grouped = (
        df.groupby(["hvfhs_license_num", "PULocationID", "DOLocationID"], dropna=True)
        .agg(
            trips=("_one", "sum"),
            total_fare=("net_fare", "sum"),
            sd_fare=("net_fare", "std"),
            any_big=("is_big", "max"),
        )
        .compute()
        .reset_index()
    )
    grouped = grouped[grouped["trips"] >= 100].copy()
    grouped["mean_fare"] = grouped["total_fare"] / grouped["trips"]
    grouped["any_big"] = grouped["any_big"].astype(bool)
    grouped = grouped.drop(columns=["total_fare"])
    return pa.Table.from_pandas(grouped, preserve_index=False)


def _clickbench_regions(client: Client, workdir: pathlib.Path) -> pa.Table:
    df = dd.read_parquet(
        _clickbench_uris(),
        columns=[
            "GoodEvent",
            "ResolutionWidth",
            "RegionID",
            "OS",
            "IsMobile",
            "IsRefresh",
            "FetchTiming",
            "HTTPError",
        ],
        filters=[("GoodEvent", "!=", 0), ("ResolutionWidth", ">", 0)],
        engine="pyarrow",
        split_row_groups=True,
        storage_options=s3_storage_options(),
    )
    df = df.assign(
        fetch_f64=df["FetchTiming"].astype("float64"),
        is_err=(df["HTTPError"] >= 500).astype("int8"),
        _one=1,
    )
    grouped = (
        df.groupby(["RegionID", "OS", "IsMobile"], dropna=True)
        .agg(
            views=("_one", "sum"),
            reloads=("IsRefresh", "sum"),
            mean_width=("ResolutionWidth", "mean"),
            sd_fetch=("fetch_f64", "std"),
            max_fetch=("FetchTiming", "max"),
            any_error=("is_err", "max"),
        )
        .compute()
        .reset_index()
    )
    grouped = grouped[grouped["views"] >= 50].copy()
    grouped["any_error"] = grouped["any_error"].astype(bool)
    return pa.Table.from_pandas(grouped, preserve_index=False)


def _network_traffic(client: Client, workdir: pathlib.Path) -> pathlib.Path:
    df = dd.read_parquet(
        _clickbench_uris(),
        columns=["IPNetworkID", "IsRefresh", "ResolutionWidth"],
        engine="pyarrow",
        split_row_groups=True,
        storage_options=s3_storage_options(),
    ).assign(_one=1)
    out = (
        df.groupby("IPNetworkID")
        .agg(
            views=("_one", "sum"),
            reloads=("IsRefresh", "sum"),
            width=("ResolutionWidth", "mean"),
        )
        .compute()
        .reset_index()
    )
    out_path = workdir / "traffic.parquet"
    pq.write_table(pa.Table.from_pandas(out, preserve_index=False), out_path)
    return out_path


def _high_fare_trips(client: Client, workdir: pathlib.Path) -> pathlib.Path:
    df = dd.read_parquet(
        _fhvhv_uris(FHVHV_FILES[:2]),
        columns=[
            "hvfhs_license_num",
            "PULocationID",
            "DOLocationID",
            "pickup_datetime",
            "base_passenger_fare",
            "tips",
            "trip_miles",
        ],
        filters=[
            ("base_passenger_fare", ">", 250.0),
            ("trip_miles", ">=", 5.0),
            ("trip_miles", "<=", 100.0),
        ],
        engine="pyarrow",
        split_row_groups=True,
        storage_options=s3_storage_options(),
    )
    res = df.assign(
        total=df["base_passenger_fare"] + df["tips"].fillna(0.0),
        tier=(df["base_passenger_fare"] > 400.0).astype("int64") + 1,
        sqrt_miles=np.sqrt(df["trip_miles"]),
    )[
        [
            "hvfhs_license_num",
            "PULocationID",
            "DOLocationID",
            "pickup_datetime",
            "total",
            "tier",
            "sqrt_miles",
        ]
    ]
    out_df = res.compute()
    out_path = workdir / "high_fare.parquet"
    pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), out_path)
    return out_path


# ---------------------------------------------------------------------------
# Zarr v3 benchmarks (Xarray + Dask Array)
# ---------------------------------------------------------------------------


def _zonal_temperature(client: Client, workdir: pathlib.Path) -> pa.Table:
    url = f"{home()}/era5-2023-summer.zarr"
    ds = xr.open_zarr(url, consolidated=True, storage_options=s3_storage_options())
    zonal = ds["temperature"].mean(dim="longitude", dtype="float64").compute()
    times = np.repeat(zonal["time"].to_numpy(), zonal.sizes["latitude"])
    lats = np.tile(zonal["latitude"].to_numpy(), zonal.sizes["time"])
    return pa.table({"time": times, "latitude": lats, "temperature": zonal.to_numpy().ravel()})


def _temperature_extremes_s3(client: Client, workdir: pathlib.Path) -> str:
    url = f"{home()}/era5-2023-summer.zarr"
    out_url = alloc_s3_prefix("dask-extremes")
    ds = xr.open_zarr(url, consolidated=True, storage_options=s3_storage_options())
    t = ds["temperature"]
    out = xr.Dataset(
        {
            "lowest": t.min(dim="time"),
            "highest": t.max(dim="time"),
            "mean": t.mean(dim="time", dtype="float64"),
        }
    )
    out.to_zarr(out_url, mode="w", zarr_format=3, storage_options=s3_storage_options())
    return out_url


def _verify_era5_s3(workdir: pathlib.Path, out_url: str) -> str | None:
    try:
        return check_era5_extremes_s3(out_url, workdir)
    finally:
        delete_s3_prefix(out_url)


# ---------------------------------------------------------------------------
# GeoTIFF benchmarks (Dask + Xarray + Rasterio)
# ---------------------------------------------------------------------------


def _read_monthly_scene(row: dict[str, str], region: str) -> tuple[str, float, int, float, int]:
    r0, c0, h, w = MONTHLY_WINDOW
    win = rasterio.windows.Window(c0, r0, w, h)
    env = rasterio.Env(
        rasterio.session.AWSSession(boto3.Session(region_name=region)),
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF",
    )
    with env:
        with rasterio.open(row["coastal"]) as ds_c:
            c = ds_c.read(1, window=win).astype("float64")
        with rasterio.open(row["nir09"]) as ds_n:
            n = ds_n.read(1, window=win).astype("float64")
    c_mask = c != 0
    n_mask = n != 0
    return (
        row["month"],
        float(c[c_mask].sum()),
        int(c_mask.sum()),
        float(n[n_mask].sum()),
        int(n_mask.sum()),
    )


def _monthly_means(client: Client, workdir: pathlib.Path) -> pa.Table:
    rows = s2_scenes_table(ARCHIVE, ["coastal", "nir09"])
    futures = client.map(_read_monthly_scene, rows, region=REGION)
    partials = client.gather(futures)
    agg: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    for month, c_sum, c_cnt, n_sum, n_cnt in partials:
        a = agg[month]
        a[0] += c_sum
        a[1] += c_cnt
        a[2] += n_sum
        a[3] += n_cnt
    out_rows = [
        {"month": m, "coastal": a[0] / a[1], "nir09": a[2] / a[3], "pixels": int(a[1])}
        for m, a in sorted(agg.items())
    ]
    return pa.Table.from_pylist(out_rows)


def _read_s2_ndvi_tile(
    red_uri: str, nir_uri: str, r0: int, c0: int, h: int, w: int, region: str
) -> np.ndarray:
    win = rasterio.windows.Window(c0, r0, w, h)
    env = rasterio.Env(
        rasterio.session.AWSSession(boto3.Session(region_name=region)),
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF",
    )
    with env:
        with rasterio.open(red_uri) as ds_r:
            red = ds_r.read(1, window=win).astype("float32")
        with rasterio.open(nir_uri) as ds_n:
            nir = ds_n.read(1, window=win).astype("float32")
    mask = (red == 0) | (nir == 0)
    red[mask] = np.nan
    nir[mask] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        return (nir - red) / (nir + red)


def _satellite_s3(client: Client, workdir: pathlib.Path) -> str:
    rows = s2_scenes_table(SCENES, ["red", "nir"])
    by_month: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_month[r["month"]].append(r)
    months = sorted(by_month)
    H, W = S2_FULL_SHAPE
    tile = 1024
    y_starts = list(range(0, H, tile))
    x_starts = list(range(0, W, tile))

    delayed_read = dask.delayed(_read_s2_ndvi_tile)
    month_arrays = []
    for m in months:
        scene_arrays = []
        for s in by_month[m]:
            grid_rows = []
            for r0 in y_starts:
                h = min(tile, H - r0)
                grid_cols = []
                for c0 in x_starts:
                    w = min(tile, W - c0)
                    blk = da.from_delayed(
                        delayed_read(s["red"], s["nir"], r0, c0, h, w, REGION),
                        shape=(h, w),
                        dtype=np.float32,
                    )
                    grid_cols.append(blk)
                grid_rows.append(grid_cols)
            scene_arrays.append(da.block(grid_rows))
        stacked = da.stack(scene_arrays, axis=0)
        month_arrays.append(da.nanmax(stacked, axis=0))

    full = da.stack(month_arrays, axis=0).rechunk((1, tile, tile))
    ds = xr.Dataset(
        {"ndvi": (("month", "y", "x"), full)},
        coords={
            "month": np.arange(len(months), dtype="int64"),
            "y": np.arange(H, dtype="int64"),
            "x": np.arange(W, dtype="int64"),
        },
    )
    out_url = alloc_s3_prefix("dask-satellite")
    ds.to_zarr(out_url, mode="w", zarr_format=3, storage_options=s3_storage_options())
    return out_url


def _verify_satellite_s3(workdir: pathlib.Path, out_url: str) -> str | None:
    try:
        return check_satellite_s3(out_url, workdir)
    finally:
        delete_s3_prefix(out_url)


# ---------------------------------------------------------------------------
# Icechunk + Xarray + Dask (source.coop virtual Icechunk repositories)
# ---------------------------------------------------------------------------


def _set_worker_zarr_concurrency() -> None:
    import zarr

    zarr.config.set({"async.concurrency": 128})


def _icechunk_roms_s3(client: Client, workdir: pathlib.Path) -> pa.Table:
    zarr.config.set({"async.concurrency": 128})
    client.run(_set_worker_zarr_concurrency)
    storage = icechunk.s3_storage(
        bucket="us-west-2.opendata.source.coop",
        prefix="ocean-icechunks/test-repo/s3-vs-https/roms_reanalysis_8day/S",
        region="us-west-2",
        anonymous=True,
    )
    repo = icechunk.Repository.open(storage)
    auth = icechunk.credentials.containers_credentials(
        {
            p: icechunk.s3_anonymous_credentials()
            for p in (repo.config.virtual_chunk_containers or [])
        }
    )
    session = repo.reopen(authorize_virtual_chunk_access=auth).readonly_session("main")
    ds = xr.open_zarr(session.store, consolidated=False, chunks={})
    t, s, u, v = ds["temp"], ds["salt"], ds["u"], ds["v"]
    valid = (t < 1e10) & (s < 1e10) & (u < 1e10) & (v < 1e10)
    speed = np.sqrt(u * u + v * v)
    t_v = t.where(valid)
    s_v = s.where(valid)
    sp_v = speed.where(valid)
    dims = ("time", "lat", "lon")
    out = xr.Dataset(
        {
            "mean_temp": t_v.mean(dim=dims, dtype="float64"),
            "mean_salt": s_v.mean(dim=dims, dtype="float64"),
            "mean_speed": sp_v.mean(dim=dims, dtype="float64"),
            "max_speed": sp_v.max(dim=dims),
            "n": valid.sum(dim=dims, dtype="int64"),
        }
    ).compute()
    return pa.table(
        {
            "depth": out["depth"].to_numpy(),
            "mean_temp": out["mean_temp"].to_numpy(),
            "mean_salt": out["mean_salt"].to_numpy(),
            "mean_speed": out["mean_speed"].to_numpy(),
            "max_speed": out["max_speed"].to_numpy().astype("float32"),
            "n": out["n"].to_numpy().astype("int64"),
        }
    )


def _icechunk_noaa_ohc(client: Client, workdir: pathlib.Path) -> pa.Table:
    zarr.config.set({"async.concurrency": 128})
    client.run(_set_worker_zarr_concurrency)
    storage = icechunk.s3_storage(
        bucket="us-west-2.opendata.source.coop",
        prefix="ocean-icechunks/noaa-ohc/np",
        region="us-west-2",
        anonymous=True,
    )
    repo = icechunk.Repository.open(storage)
    auth = {
        p: icechunk.credentials.HttpAccess for p in (repo.config.virtual_chunk_containers or [])
    }
    session = repo.reopen(authorize_virtual_chunk_access=auth).readonly_session("main")
    # Rechunk time into groups of 16 to reduce Dask task-graph overhead across 1,356 chunks.
    ds = xr.open_zarr(session.store, group="daily", consolidated=False, chunks={"time": 16})
    sst = ds["sst"]
    valid = sst.notnull()
    dims = ("time", "longitude")
    out = xr.Dataset(
        {
            "mean_sst": sst.mean(dim=dims, dtype="float64"),
            "max_sst": sst.max(dim=dims),
            "n": valid.sum(dim=dims, dtype="int64"),
        }
    ).compute()
    return pa.table(
        {
            "latitude": out["latitude"].to_numpy(),
            "mean_sst": out["mean_sst"].to_numpy(),
            "max_sst": out["max_sst"].to_numpy().astype("float32"),
            "n": out["n"].to_numpy().astype("int64"),
        }
    )


DASK_TESTS: dict[str, DaskJob] = {
    "zone-revenue": DaskJob(_zone_revenue, lambda _, t: check_table("zone-revenue", t, ["zone"])),
    "airport-pickups": DaskJob(
        _airport_pickups, lambda _, t: check_table("airport-pickups", t, ["zone"])
    ),
    "trips-od-matrix": DaskJob(
        _trips_od_matrix,
        lambda _, t: check_table(
            "trips-od-matrix", t, ["hvfhs_license_num", "PULocationID", "DOLocationID"], rtol=1e-7
        ),
    ),
    "clickbench-regions": DaskJob(
        _clickbench_regions,
        lambda _, t: check_table(
            "clickbench-regions", t, ["RegionID", "OS", "IsMobile"], rtol=1e-7
        ),
    ),
    "network-traffic": DaskJob(
        _network_traffic,
        lambda _, p: check_table("network-traffic", pq.read_table(p), ["IPNetworkID"]),
    ),
    "high-fare-trips": DaskJob(
        _high_fare_trips,
        lambda _, p: check_table(
            "high-fare-trips",
            pq.read_table(p),
            [
                "hvfhs_license_num",
                "PULocationID",
                "DOLocationID",
                "pickup_datetime",
                "total",
                "sqrt_miles",
            ],
        ),
    ),
    "zonal-temperature": DaskJob(
        _zonal_temperature,
        lambda _, t: check_table("zonal-temperature", t, ["time", "latitude"], rtol=1e-5),
    ),
    "temperature-extremes-s3": DaskJob(_temperature_extremes_s3, _verify_era5_s3),
    "monthly-means": DaskJob(
        _monthly_means, lambda _, t: check_table("monthly-means", t, ["month"], rtol=1e-5)
    ),
    "satellite-s3": DaskJob(_satellite_s3, _verify_satellite_s3),
    "icechunk-roms-s3": DaskJob(
        _icechunk_roms_s3,
        lambda _, t: check_table("icechunk-roms-s3", t, ["depth"], rtol=1e-5),
    ),
    "icechunk-noaa-ohc": DaskJob(
        _icechunk_noaa_ohc,
        lambda _, t: check_table("icechunk-noaa-ohc", t, ["latitude"], rtol=1e-5),
    ),
}
