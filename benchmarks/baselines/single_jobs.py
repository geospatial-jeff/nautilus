"""Single-node open-source baselines running inside a 1-CPU / 2-GiB pod (1500 MB limit).

Each job is a ``(run, verify)`` pair so timing covers ONLY engine execution, never downloading
reference outputs or cleaning up temporary S3 prefixes.
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import boto3
import duckdb
import icechunk
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
import rasterio.session
import rasterio.windows
import zarr
import zarr.storage

from baselines.common import (
    ARCHIVE,
    CLICKBENCH_FILES,
    ERA5_GRID,
    FHVHV_FILES,
    MONTHLY_WINDOW,
    NDVI_COG_WINDOW,
    REGION,
    S2_FULL_SHAPE,
    SCENES,
    alloc_s3_prefix,
    boto_credentials,
    check_era5_extremes_s3,
    check_ndvi_cog,
    check_satellite_s3,
    check_table,
    delete_s3_prefix,
    home,
    s2_scenes_table,
    s3_storage_options,
)


@dataclasses.dataclass(frozen=True)
class SingleJob:
    run: Callable[[pathlib.Path], Any]
    verify: Callable[[pathlib.Path, Any], str | None]


def _fhvhv_uris(files: list[str] | None = None) -> list[str]:
    base = f"{home()}/fhvhv-2024"
    return [f"{base}/{name}" for name in (files or FHVHV_FILES)]


def _clickbench_uris() -> list[str]:
    base = f"{home()}/clickbench-hits"
    return [f"{base}/{name}" for name in CLICKBENCH_FILES]


# ---------------------------------------------------------------------------
# DuckDB (1 thread, 1500 MB limit, direct S3 reads)
# ---------------------------------------------------------------------------


def _duckdb_conn(workdir: pathlib.Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute("SET threads = 1;")
    con.execute("SET memory_limit = '1500MB';")
    tmp = workdir / "duckdb.tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory = '{tmp}';")
    ak, sk, tok = boto_credentials()
    tok_sql = f", SESSION_TOKEN '{tok}'" if tok else ""
    con.execute(
        f"CREATE SECRET s3_bench (TYPE S3, KEY_ID '{ak}', SECRET '{sk}'{tok_sql}, REGION '{REGION}');"
    )
    return con


def _duckdb_zone_revenue(workdir: pathlib.Path) -> pa.Table:
    con = _duckdb_conn(workdir)
    glob = f"{home()}/fhvhv-2024/fhvhv_tripdata_2024-*.parquet"
    return con.sql(f"""
        SELECT
            PULocationID AS zone,
            COUNT(*)::BIGINT AS trips,
            SUM(base_passenger_fare) AS fares,
            SUM(tips) AS tips,
            SUM(driver_pay) AS driver_pay,
            SUM(trip_miles) AS miles
        FROM read_parquet('{glob}')
        WHERE PULocationID IS NOT NULL
        GROUP BY PULocationID
        """).to_arrow_table()


def _duckdb_airport_pickups(workdir: pathlib.Path) -> pa.Table:
    con = _duckdb_conn(workdir)
    glob = f"{home()}/fhvhv-2024/fhvhv_tripdata_2024-*.parquet"
    return con.sql(f"""
        SELECT
            DOLocationID AS zone,
            COUNT(*)::BIGINT AS trips,
            AVG(base_passenger_fare) AS fare,
            AVG(trip_miles) AS miles,
            AVG(trip_time::DOUBLE / 60.0) AS minutes
        FROM read_parquet('{glob}')
        WHERE PULocationID IN (1, 132, 138) AND DOLocationID IS NOT NULL
        GROUP BY DOLocationID
        """).to_arrow_table()


def _duckdb_trips_od_matrix(workdir: pathlib.Path) -> pa.Table:
    con = _duckdb_conn(workdir)
    glob = f"{home()}/fhvhv-2024/fhvhv_tripdata_2024-*.parquet"
    return con.sql(f"""
        WITH base AS (
            SELECT
                hvfhs_license_num,
                PULocationID,
                DOLocationID,
                ABS(base_passenger_fare) + COALESCE(tips, 0.0) AS net_fare
            FROM read_parquet('{glob}')
            WHERE trip_miles BETWEEN 0.5 AND 50.0
              AND hvfhs_license_num IS NOT NULL
              AND PULocationID IS NOT NULL
              AND DOLocationID IS NOT NULL
        )
        SELECT
            hvfhs_license_num,
            PULocationID,
            DOLocationID,
            COUNT(*)::BIGINT AS trips,
            STDDEV_SAMP(net_fare) AS sd_fare,
            BOOL_OR(net_fare > 100.0) AS any_big,
            SUM(net_fare) / COUNT(*) AS mean_fare
        FROM base
        GROUP BY hvfhs_license_num, PULocationID, DOLocationID
        HAVING COUNT(*) >= 100
        """).to_arrow_table()


def _duckdb_clickbench_regions(workdir: pathlib.Path) -> pa.Table:
    con = _duckdb_conn(workdir)
    glob = f"{home()}/clickbench-hits/hits_*.parquet"
    return con.sql(f"""
        SELECT
            RegionID,
            OS,
            IsMobile,
            COUNT(*)::BIGINT AS views,
            SUM(IsRefresh)::BIGINT AS reloads,
            AVG(ResolutionWidth) AS mean_width,
            STDDEV_SAMP(FetchTiming) AS sd_fetch,
            MAX(FetchTiming) AS max_fetch,
            BOOL_OR(HTTPError >= 500) AS any_error
        FROM read_parquet('{glob}')
        WHERE GoodEvent != 0 AND ResolutionWidth > 0
          AND RegionID IS NOT NULL AND OS IS NOT NULL AND IsMobile IS NOT NULL
        GROUP BY RegionID, OS, IsMobile
        HAVING COUNT(*) >= 50
        """).to_arrow_table()


def _duckdb_network_traffic(workdir: pathlib.Path) -> pathlib.Path:
    con = _duckdb_conn(workdir)
    glob = f"{home()}/clickbench-hits/hits_*.parquet"
    out_path = workdir / "traffic.parquet"
    con.execute(f"""
        COPY (
            SELECT
                IPNetworkID,
                COUNT(*)::BIGINT AS views,
                SUM(IsRefresh)::BIGINT AS reloads,
                AVG(ResolutionWidth) AS width
            FROM read_parquet('{glob}')
            WHERE IPNetworkID IS NOT NULL
            GROUP BY IPNetworkID
        ) TO '{out_path}' (FORMAT PARQUET)
        """)
    return out_path


def _duckdb_high_fare_trips(workdir: pathlib.Path) -> pathlib.Path:
    con = _duckdb_conn(workdir)
    files_sql = ", ".join(f"'{u}'" for u in _fhvhv_uris(FHVHV_FILES[:2]))
    out_path = workdir / "high_fare.parquet"
    con.execute(f"""
        COPY (
            SELECT
                hvfhs_license_num,
                PULocationID,
                DOLocationID,
                pickup_datetime,
                base_passenger_fare + COALESCE(tips, 0.0) AS total,
                CASE WHEN base_passenger_fare > 400.0 THEN 2::BIGINT ELSE 1::BIGINT END AS tier,
                SQRT(trip_miles) AS sqrt_miles
            FROM read_parquet([{files_sql}])
            WHERE base_passenger_fare > 250.0 AND trip_miles BETWEEN 5.0 AND 100.0
        ) TO '{out_path}' (FORMAT PARQUET)
        """)
    return out_path


# ---------------------------------------------------------------------------
# Polars (POLARS_MAX_THREADS=1, lazy streaming engine directly over S3)
# ---------------------------------------------------------------------------


def _polars_storage_opts() -> dict[str, str]:
    ak, sk, tok = boto_credentials()
    opts = {
        "aws_region": REGION,
        "aws_access_key_id": ak,
        "aws_secret_access_key": sk,
    }
    if tok:
        opts["aws_session_token"] = tok
    return opts


def _polars_zone_revenue(workdir: pathlib.Path) -> pa.Table:
    df = (
        pl.scan_parquet(_fhvhv_uris(), storage_options=_polars_storage_opts())
        .filter(pl.col("PULocationID").is_not_null())
        .group_by(pl.col("PULocationID").alias("zone"))
        .agg(
            pl.len().cast(pl.Int64).alias("trips"),
            pl.col("base_passenger_fare").sum().alias("fares"),
            pl.col("tips").sum().alias("tips"),
            pl.col("driver_pay").sum().alias("driver_pay"),
            pl.col("trip_miles").sum().alias("miles"),
        )
        .collect(engine="streaming")
    )
    return df.to_arrow()


def _polars_airport_pickups(workdir: pathlib.Path) -> pa.Table:
    df = (
        pl.scan_parquet(_fhvhv_uris(), storage_options=_polars_storage_opts())
        .filter(pl.col("PULocationID").is_in([1, 132, 138]) & pl.col("DOLocationID").is_not_null())
        .group_by(pl.col("DOLocationID").alias("zone"))
        .agg(
            pl.len().cast(pl.Int64).alias("trips"),
            pl.col("base_passenger_fare").mean().alias("fare"),
            pl.col("trip_miles").mean().alias("miles"),
            (pl.col("trip_time").cast(pl.Float64) / 60.0).mean().alias("minutes"),
        )
        .collect(engine="streaming")
    )
    return df.to_arrow()


def _polars_trips_od_matrix(workdir: pathlib.Path) -> pa.Table:
    net_fare = pl.col("base_passenger_fare").abs() + pl.col("tips").fill_null(0.0)
    df = (
        pl.scan_parquet(_fhvhv_uris(), storage_options=_polars_storage_opts())
        .filter(
            pl.col("trip_miles").is_between(0.5, 50.0)
            & pl.col("hvfhs_license_num").is_not_null()
            & pl.col("PULocationID").is_not_null()
            & pl.col("DOLocationID").is_not_null()
        )
        .with_columns(net_fare.alias("net_fare"))
        .group_by("hvfhs_license_num", "PULocationID", "DOLocationID")
        .agg(
            pl.len().cast(pl.Int64).alias("trips"),
            pl.col("net_fare").sum().alias("total_fare"),
            pl.col("net_fare").std(ddof=1).alias("sd_fare"),
            (pl.col("net_fare") > 100.0).any().alias("any_big"),
        )
        .filter(pl.col("trips") >= 100)
        .select(
            "hvfhs_license_num",
            "PULocationID",
            "DOLocationID",
            "trips",
            "sd_fare",
            "any_big",
            (pl.col("total_fare") / pl.col("trips")).alias("mean_fare"),
        )
        .collect(engine="streaming")
    )
    return df.to_arrow()


def _polars_clickbench_regions(workdir: pathlib.Path) -> pa.Table:
    df = (
        pl.scan_parquet(_clickbench_uris(), storage_options=_polars_storage_opts())
        .filter(
            (pl.col("GoodEvent") != 0)
            & (pl.col("ResolutionWidth") > 0)
            & pl.col("RegionID").is_not_null()
            & pl.col("OS").is_not_null()
            & pl.col("IsMobile").is_not_null()
        )
        .group_by("RegionID", "OS", "IsMobile")
        .agg(
            pl.len().cast(pl.Int64).alias("views"),
            pl.col("IsRefresh").sum().cast(pl.Int64).alias("reloads"),
            pl.col("ResolutionWidth").mean().alias("mean_width"),
            pl.col("FetchTiming").std(ddof=1).alias("sd_fetch"),
            pl.col("FetchTiming").max().alias("max_fetch"),
            (pl.col("HTTPError") >= 500).any().alias("any_error"),
        )
        .filter(pl.col("views") >= 50)
        .collect(engine="streaming")
    )
    return df.to_arrow()


def _polars_network_traffic(workdir: pathlib.Path) -> pathlib.Path:
    out_path = workdir / "traffic.parquet"
    (
        pl.scan_parquet(_clickbench_uris(), storage_options=_polars_storage_opts())
        .filter(pl.col("IPNetworkID").is_not_null())
        .group_by("IPNetworkID")
        .agg(
            pl.len().cast(pl.Int64).alias("views"),
            pl.col("IsRefresh").sum().cast(pl.Int64).alias("reloads"),
            pl.col("ResolutionWidth").mean().alias("width"),
        )
        .sink_parquet(out_path)
    )
    return out_path


def _polars_high_fare_trips(workdir: pathlib.Path) -> pathlib.Path:
    out_path = workdir / "high_fare.parquet"
    (
        pl.scan_parquet(_fhvhv_uris(FHVHV_FILES[:2]), storage_options=_polars_storage_opts())
        .filter(
            (pl.col("base_passenger_fare") > 250.0) & pl.col("trip_miles").is_between(5.0, 100.0)
        )
        .select(
            "hvfhs_license_num",
            "PULocationID",
            "DOLocationID",
            "pickup_datetime",
            (pl.col("base_passenger_fare") + pl.col("tips").fill_null(0.0)).alias("total"),
            pl.when(pl.col("base_passenger_fare") > 400.0)
            .then(2)
            .otherwise(1)
            .cast(pl.Int64)
            .alias("tier"),
            pl.col("trip_miles").sqrt().alias("sqrt_miles"),
        )
        .sink_parquet(out_path)
    )
    return out_path


# ---------------------------------------------------------------------------
# Zarr v3 + NumPy (streaming chunk loop directly over S3)
# ---------------------------------------------------------------------------


def _zarr_zonal_temperature(workdir: pathlib.Path) -> pa.Table:
    store = zarr.storage.FsspecStore.from_url(
        f"{home()}/era5-2023-summer.zarr", storage_options=s3_storage_options()
    )
    group = zarr.open_group(store=store, mode="r")
    times = np.asarray(group["time"][:])
    lats = np.asarray(group["latitude"][:])
    temp = group["temperature"]
    means = np.empty((len(times), len(lats)), dtype="float64")
    for h in range(len(times)):
        means[h] = np.asarray(temp[h]).mean(axis=1, dtype="float64")
    return pa.table(
        {
            "time": np.repeat(times, len(lats)),
            "latitude": np.tile(lats, len(times)),
            "temperature": means.ravel(),
        }
    )


def _zarr_temperature_extremes_s3(workdir: pathlib.Path) -> str:
    in_store = zarr.storage.FsspecStore.from_url(
        f"{home()}/era5-2023-summer.zarr", storage_options=s3_storage_options()
    )
    group = zarr.open_group(store=in_store, mode="r")
    lats = np.asarray(group["latitude"][:])
    lons = np.asarray(group["longitude"][:])
    temp = group["temperature"]
    hours = temp.shape[0]
    lowest = np.full(ERA5_GRID, np.inf, dtype="float32")
    highest = np.full(ERA5_GRID, -np.inf, dtype="float32")
    total = np.zeros(ERA5_GRID, dtype="float64")
    for h in range(hours):
        slab = np.asarray(temp[h])
        np.minimum(lowest, slab, out=lowest)
        np.maximum(highest, slab, out=highest)
        total += slab
    mean = total / hours

    out_url = alloc_s3_prefix("zarr-numpy-extremes")
    out_store = zarr.storage.FsspecStore.from_url(out_url, storage_options=s3_storage_options())
    out_group = zarr.open_group(store=out_store, mode="w", zarr_format=3)
    out_group.create_array("latitude", data=lats, dimension_names=("latitude",))
    out_group.create_array("longitude", data=lons, dimension_names=("longitude",))
    out_group.create_array("lowest", data=lowest, dimension_names=("latitude", "longitude"))
    out_group.create_array("highest", data=highest, dimension_names=("latitude", "longitude"))
    out_group.create_array("mean", data=mean, dimension_names=("latitude", "longitude"))
    return out_url


def _verify_era5_s3(workdir: pathlib.Path, out_url: str) -> str | None:
    try:
        return check_era5_extremes_s3(out_url, workdir)
    finally:
        delete_s3_prefix(out_url)


# ---------------------------------------------------------------------------
# Rasterio + NumPy (standard single-machine GeoTIFF stack)
# ---------------------------------------------------------------------------


def _rasterio_env() -> rasterio.Env:
    return rasterio.Env(
        rasterio.session.AWSSession(boto3.Session(region_name=REGION)),
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF",
    )


def _rasterio_monthly_means(workdir: pathlib.Path) -> pa.Table:
    rows = s2_scenes_table(ARCHIVE, ["coastal", "nir09"])
    r0, c0, h, w = MONTHLY_WINDOW
    win = rasterio.windows.Window(c0, r0, w, h)
    agg: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    with _rasterio_env():
        for row in rows:
            with rasterio.open(row["coastal"]) as ds_c:
                c = ds_c.read(1, window=win).astype("float64")
            with rasterio.open(row["nir09"]) as ds_n:
                n = ds_n.read(1, window=win).astype("float64")
            c_mask = c != 0
            n_mask = n != 0
            a = agg[row["month"]]
            a[0] += float(c[c_mask].sum())
            a[1] += int(c_mask.sum())
            a[2] += float(n[n_mask].sum())
            a[3] += int(n_mask.sum())
    out_rows = [
        {"month": m, "coastal": a[0] / a[1], "nir09": a[2] / a[3], "pixels": int(a[1])}
        for m, a in sorted(agg.items())
    ]
    return pa.Table.from_pylist(out_rows)


def _rasterio_ndvi_cog(workdir: pathlib.Path) -> pathlib.Path:
    rows = s2_scenes_table(SCENES, ["red", "nir"])
    r0, c0, h, w = NDVI_COG_WINDOW
    win = rasterio.windows.Window(c0, r0, w, h)
    largest = np.full((h, w), np.nan, dtype="float32")
    crs, transform = None, None
    with _rasterio_env():
        for row in rows:
            with rasterio.open(row["red"]) as ds_r:
                if crs is None:
                    crs = ds_r.crs
                    transform = ds_r.window_transform(win)
                red = ds_r.read(1, window=win).astype("float32")
            with rasterio.open(row["nir"]) as ds_n:
                nir = ds_n.read(1, window=win).astype("float32")
            mask = (red == 0) | (nir == 0)
            red[mask] = np.nan
            nir[mask] = np.nan
            with np.errstate(divide="ignore", invalid="ignore"):
                ndvi = (nir - red) / (nir + red)
            np.fmax(largest, ndvi, out=largest)
    out_tif = workdir / "ndvi.tif"
    with rasterio.open(
        out_tif,
        "w",
        driver="GTiff",
        count=1,
        height=h,
        width=w,
        dtype="float32",
        crs=crs,
        transform=transform,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="DEFLATE",
    ) as dst:
        dst.write(largest, 1)
    return out_tif


def _rasterio_satellite_s3(workdir: pathlib.Path) -> str:
    rows = s2_scenes_table(SCENES, ["red", "nir"])
    by_month: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_month[r["month"]].append(r)
    months = sorted(by_month)
    H, W = S2_FULL_SHAPE
    tile = 1024

    out_url = alloc_s3_prefix("rasterio-satellite")
    out_store = zarr.storage.FsspecStore.from_url(out_url, storage_options=s3_storage_options())
    out_group = zarr.open_group(store=out_store, mode="w", zarr_format=3)
    arr = out_group.create_array(
        "ndvi",
        shape=(len(months), H, W),
        chunks=(1, tile, tile),
        dtype="float32",
        dimension_names=("month", "y", "x"),
    )
    with _rasterio_env():
        for m_idx, m in enumerate(months):
            m_scenes = by_month[m]
            red_handles = [rasterio.open(s["red"]) for s in m_scenes]
            nir_handles = [rasterio.open(s["nir"]) for s in m_scenes]
            try:
                for r0 in range(0, H, tile):
                    h = min(tile, H - r0)
                    for c0 in range(0, W, tile):
                        w = min(tile, W - c0)
                        win = rasterio.windows.Window(c0, r0, w, h)
                        best = np.full((h, w), np.nan, dtype="float32")
                        for ds_r, ds_n in zip(red_handles, nir_handles, strict=True):
                            red = ds_r.read(1, window=win).astype("float32")
                            nir = ds_n.read(1, window=win).astype("float32")
                            mask = (red == 0) | (nir == 0)
                            red[mask] = np.nan
                            nir[mask] = np.nan
                            with np.errstate(divide="ignore", invalid="ignore"):
                                ndvi = (nir - red) / (nir + red)
                            np.fmax(best, ndvi, out=best)
                        arr[m_idx, r0 : r0 + h, c0 : c0 + w] = best
            finally:
                for ds in red_handles + nir_handles:
                    ds.close()
    return out_url


def _verify_satellite_s3(workdir: pathlib.Path, out_url: str) -> str | None:
    try:
        return check_satellite_s3(out_url, workdir)
    finally:
        delete_s3_prefix(out_url)


# ---------------------------------------------------------------------------
# Icechunk + Zarr + NumPy (standard single-node Python icechunk on source.coop)
# ---------------------------------------------------------------------------


def _open_roms_icechunk_store():
    zarr.config.set({"async.concurrency": 128})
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
    repo = repo.reopen(authorize_virtual_chunk_access=auth)
    return repo.readonly_session("main").store


def _open_noaa_ohc_icechunk_store():
    zarr.config.set({"async.concurrency": 128})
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
    repo = repo.reopen(authorize_virtual_chunk_access=auth)
    return repo.readonly_session("main").store


def _icechunk_roms_s3(workdir: pathlib.Path) -> pa.Table:
    store = _open_roms_icechunk_store()
    group = zarr.open_group(store=store, mode="r")
    depths = np.asarray(group["depth"][:])
    n_depth = len(depths)
    t_arr, s_arr, u_arr, v_arr = group["temp"], group["salt"], group["u"], group["v"]
    nt_steps = t_arr.shape[0]

    sum_t = np.zeros(n_depth, dtype="float64")
    sum_s = np.zeros(n_depth, dtype="float64")
    sum_sp = np.zeros(n_depth, dtype="float64")
    max_sp = np.full(n_depth, -np.inf, dtype="float32")
    cnt = np.zeros(n_depth, dtype="int64")

    # Batch 8 timesteps at a time (~264 MB) so icechunk's async Rust runtime runs concurrently within 1500 MB.
    batch = 8
    for t0 in range(0, nt_steps, batch):
        sl = slice(t0, min(t0 + batch, nt_steps))
        t = np.asarray(t_arr[sl])
        s = np.asarray(s_arr[sl])
        u = np.asarray(u_arr[sl])
        v = np.asarray(v_arr[sl])
        valid = (t < 1e10) & (s < 1e10) & (u < 1e10) & (v < 1e10)
        sp = np.sqrt(u * u + v * v, dtype="float32")
        for d in range(n_depth):
            m = valid[:, d, :, :]
            c = int(m.sum())
            if c:
                sum_t[d] += float(t[:, d, :, :][m].sum(dtype="float64"))
                sum_s[d] += float(s[:, d, :, :][m].sum(dtype="float64"))
                spd = sp[:, d, :, :][m]
                sum_sp[d] += float(spd.sum(dtype="float64"))
                mx = float(spd.max())
                if mx > max_sp[d]:
                    max_sp[d] = mx
                cnt[d] += c

    return pa.table(
        {
            "depth": depths,
            "mean_temp": sum_t / cnt,
            "mean_salt": sum_s / cnt,
            "mean_speed": sum_sp / cnt,
            "max_speed": max_sp,
            "n": cnt,
        }
    )


def _icechunk_noaa_ohc(workdir: pathlib.Path) -> pa.Table:
    store = _open_noaa_ohc_icechunk_store()
    group = zarr.open_group(store=store, path="daily", mode="r")
    lats = np.asarray(group["latitude"][:])
    n_lat = len(lats)
    sst = group["sst"]
    nt_steps = sst.shape[0]

    sum_sst = np.zeros(n_lat, dtype="float64")
    max_sst = np.full(n_lat, -np.inf, dtype="float32")
    cnt = np.zeros(n_lat, dtype="int64")

    # Batch 64 timesteps (~45 MB) to keep icechunk's async HTTP concurrency saturated within 1500 MB.
    fill_val = sst.attrs.get("_FillValue", sst.fill_value)
    batch = 64
    for t0 in range(0, nt_steps, batch):
        arr = np.asarray(sst[t0 : min(t0 + batch, nt_steps)])
        valid = ~np.isnan(arr)
        if fill_val is not None and not np.isnan(fill_val):
            valid &= arr != fill_val
        c = valid.sum(axis=(0, 2), dtype="int64")
        s = np.where(valid, arr, 0.0).sum(axis=(0, 2), dtype="float64")
        mx = np.where(valid, arr, -np.inf).max(axis=(0, 2))
        sum_sst += s
        np.maximum(max_sst, mx, out=max_sst)
        cnt += c

    return pa.table(
        {
            "latitude": lats,
            "mean_sst": sum_sst / cnt,
            "max_sst": max_sst,
            "n": cnt,
        }
    )


SINGLE_TESTS: dict[str, dict[str, SingleJob]] = {
    "duckdb": {
        "zone-revenue": SingleJob(
            _duckdb_zone_revenue, lambda _, t: check_table("zone-revenue", t, ["zone"])
        ),
        "airport-pickups": SingleJob(
            _duckdb_airport_pickups, lambda _, t: check_table("airport-pickups", t, ["zone"])
        ),
        "trips-od-matrix": SingleJob(
            _duckdb_trips_od_matrix,
            lambda _, t: check_table(
                "trips-od-matrix",
                t,
                ["hvfhs_license_num", "PULocationID", "DOLocationID"],
                rtol=1e-7,
            ),
        ),
        "clickbench-regions": SingleJob(
            _duckdb_clickbench_regions,
            lambda _, t: check_table(
                "clickbench-regions", t, ["RegionID", "OS", "IsMobile"], rtol=1e-7
            ),
        ),
        "network-traffic": SingleJob(
            _duckdb_network_traffic,
            lambda _, p: check_table("network-traffic", pq.read_table(p), ["IPNetworkID"]),
        ),
        "high-fare-trips": SingleJob(
            _duckdb_high_fare_trips,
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
    },
    "polars": {
        "zone-revenue": SingleJob(
            _polars_zone_revenue, lambda _, t: check_table("zone-revenue", t, ["zone"])
        ),
        "airport-pickups": SingleJob(
            _polars_airport_pickups, lambda _, t: check_table("airport-pickups", t, ["zone"])
        ),
        "trips-od-matrix": SingleJob(
            _polars_trips_od_matrix,
            lambda _, t: check_table(
                "trips-od-matrix",
                t,
                ["hvfhs_license_num", "PULocationID", "DOLocationID"],
                rtol=1e-7,
            ),
        ),
        "clickbench-regions": SingleJob(
            _polars_clickbench_regions,
            lambda _, t: check_table(
                "clickbench-regions", t, ["RegionID", "OS", "IsMobile"], rtol=1e-7
            ),
        ),
        "network-traffic": SingleJob(
            _polars_network_traffic,
            lambda _, p: check_table("network-traffic", pq.read_table(p), ["IPNetworkID"]),
        ),
        "high-fare-trips": SingleJob(
            _polars_high_fare_trips,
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
    },
    "zarr-numpy": {
        "zonal-temperature": SingleJob(
            _zarr_zonal_temperature,
            lambda _, t: check_table("zonal-temperature", t, ["time", "latitude"], rtol=1e-5),
        ),
        "temperature-extremes-s3": SingleJob(_zarr_temperature_extremes_s3, _verify_era5_s3),
    },
    "rasterio": {
        "monthly-means": SingleJob(
            _rasterio_monthly_means,
            lambda _, t: check_table("monthly-means", t, ["month"], rtol=1e-5),
        ),
        "ndvi-cog": SingleJob(_rasterio_ndvi_cog, lambda _, p: check_ndvi_cog(p)),
        "satellite-s3": SingleJob(_rasterio_satellite_s3, _verify_satellite_s3),
    },
    "icechunk-zarr": {
        "icechunk-roms-s3": SingleJob(
            _icechunk_roms_s3,
            lambda _, t: check_table("icechunk-roms-s3", t, ["depth"], rtol=1e-5),
        ),
        "icechunk-noaa-ohc": SingleJob(
            _icechunk_noaa_ohc,
            lambda _, t: check_table("icechunk-noaa-ohc", t, ["latitude"], rtol=1e-5),
        ),
    },
}
