"""Large-scale distributed integration & scaling benchmarks (designed for 1..16+ pods on EKS).

Uses datasets already staged in the benchmark S3 bucket (NYC FHVHV 2024 239M rows, ClickBench 100M rows / 100 files,
ERA5 1.5B values, Sentinel-2 full 10,980x10,980 tiles = 1.57B pixels) to stress-test:
- High-cardinality composite hash-table ``group_by`` and distributed merging across pods (``trips-od-matrix``,
  ``clickbench-regions``)
- 100-file S3 Parquet footer caching and 2-hop star cache relay (``clickbench-regions``)
- Direct parallel worker-to-S3 Zarr v3 writes vs. local caller sinks (``temperature-extremes-s3``, ``satellite-s3``)
- Full-extent non-block-aligned GeoTIFF ``window=None`` with preserved CRS/transform/1-D coordinates (``satellite-s3``)
"""

from __future__ import annotations

import json
import pathlib
import uuid
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.acero as acero
import pyarrow.compute as pc
import pyarrow.dataset
import pyarrow.fs
import zarr

import nautilus as nt
from jobs import climate, satellite, traffic, trips
from jobs.common import HOME, Test, collected, path_of, store, write_expected
from nautilus import col, count

ALL_TRIPS_GLOB = f"{trips.ADDRESS}/fhvhv_tripdata_2024-*.parquet"
ALL_TRIPS_FILES = [f"{trips.ADDRESS}/{name}" for name in trips.FILES]


def trips_od_matrix() -> nt.Dataset:
    """Full-year 239M-row composite (provider, pickup, dropoff) hash-table group_by with Welford std, any, and HAVING."""
    return (
        nt.read_parquet(ALL_TRIPS_GLOB)
        .filter(col("trip_miles").between(0.5, 50.0))
        .with_column("net_fare", col("base_passenger_fare").abs() + col("tips").fill_null(0.0))
        .group_by("hvfhs_license_num", "PULocationID", "DOLocationID")
        .agg(
            trips=count(),
            total_fare=col("net_fare").sum(),
            sd_fare=col("net_fare").std(ddof=1),
            any_big=(col("net_fare") > 100.0).any(),
        )
        .filter(col("trips") >= 100)
        .select(
            "hvfhs_license_num",
            "PULocationID",
            "DOLocationID",
            "trips",
            "sd_fare",
            "any_big",
            mean_fare=col("total_fare") / col("trips"),
        )
    )


def clickbench_regions() -> nt.Dataset:
    """All 100 ClickBench Parquet files (14.7 GB, 100M rows): composite hash group_by over (RegionID, OS, IsMobile)."""
    return (
        nt.read_parquet(traffic.ADDRESS)
        .filter((col("GoodEvent") != 0) & (col("ResolutionWidth") > 0))
        .group_by("RegionID", "OS", "IsMobile")
        .agg(
            views=count(),
            reloads=col("IsRefresh").sum(),
            mean_width=col("ResolutionWidth").mean(),
            sd_fetch=col("FetchTiming").std(ddof=1),
            max_fetch=col("FetchTiming").max(),
            any_error=(col("HTTPError") >= 500).any(),
        )
        .filter(col("views") >= 50)
    )


def _s3_run_prefix(folder: pathlib.Path, test_name: str) -> str:
    """Allocate a unique temporary ``s3://`` output prefix and record it in ``folder`` for verification & cleanup."""
    address = f"{HOME}/runs/{test_name}-{uuid.uuid4().hex}.zarr"
    (folder / "s3_output.txt").write_text(address)
    return address


def _delete_s3_prefix(address: str) -> None:
    files = store()
    prefix = path_of(address)
    try:
        info = files.get_file_info(prefix)
        if info.type != pa.fs.FileType.NotFound:
            files.delete_dir(prefix)
    except OSError:
        pass


def temperature_extremes_s3(folder: pathlib.Path, **options: Any) -> None:
    """Direct parallel worker-to-S3 Zarr v3 write of the 1.5B-value ERA5 temperature extremes grid."""
    address = _s3_run_prefix(folder, "temperature-extremes-s3")
    value = col("temperature")
    grids = (
        nt.read_zarr(climate.ADDRESS)
        .group_by("latitude", "longitude")
        .agg(lowest=value.min(), highest=value.max(), mean=value.mean())
    )
    nt.run([grids.write_zarr(address)], **options)


def difference_temperature_extremes_s3(folder: pathlib.Path, _: pa.Table | None) -> str | None:
    address = (folder / "s3_output.txt").read_text().strip()
    files = store()
    prefix = path_of(address)
    try:
        if files.get_file_info(f"{prefix}/.nautilus-writing").type != pa.fs.FileType.NotFound:
            return "leftover .nautilus-writing marker after commit"
        with files.open_input_file(f"{prefix}/zarr.json") as fh:
            root_meta = json.loads(fh.read())
        if "consolidated_metadata" not in root_meta:
            return "missing consolidated_metadata in root zarr.json"
        local = folder / "extremes.zarr"
        pa.fs.copy_files(prefix, str(local), source_filesystem=files)
        return climate.difference_of_extremes(folder, None)
    finally:
        _delete_s3_prefix(address)


def satellite_s3(folder: pathlib.Path, **options: Any) -> None:
    """Full 10,980x10,980 Sentinel-2 tile (1.57B pixels, window=None) written directly from workers to S3 Zarr v3."""
    address = _s3_run_prefix(folder, "satellite-s3")
    pixels = nt.read_geotiff(satellite.images(satellite.ADDRESS))
    red, nir = col("red").cast("float32"), col("nir").cast("float32")
    largest = (
        pixels.select("month", "y", "x", ndvi=(nir - red) / (nir + red))
        .group_by("month", "y", "x")
        .agg(ndvi=col("ndvi").max())
    )
    nt.run([largest.write_zarr(address)], **options)


def difference_satellite_s3(folder: pathlib.Path, _: pa.Table | None) -> str | None:
    address = (folder / "s3_output.txt").read_text().strip()
    files = store()
    prefix = path_of(address)
    try:
        if files.get_file_info(f"{prefix}/.nautilus-writing").type != pa.fs.FileType.NotFound:
            return "leftover .nautilus-writing marker after commit"
        with files.open_input_file(f"{prefix}/zarr.json") as fh:
            root_meta = json.loads(fh.read())
        attrs = root_meta.get("attributes", {})
        if attrs.get("proj:code") != "EPSG:32614":
            return f"expected proj:code EPSG:32614, got {attrs.get('proj:code')!r}"
        transform = attrs.get("geo:transform")
        if not isinstance(transform, list) or len(transform) != 6:
            return f"unexpected geo:transform: {transform!r}"
        cm = root_meta.get("consolidated_metadata", {}).get("metadata", {})
        if "y" not in cm or "x" not in cm or "ndvi" not in cm:
            return f"consolidated_metadata missing arrays: {sorted(cm)}"
        if cm["ndvi"]["shape"][1:] != [10980, 10980]:
            return f"unexpected ndvi shape: {cm['ndvi']['shape']}"

        # Copy metadata + overlapping 6144x6144 chunks (tile indices 4..9 in y and x) to verify exact pixel values.
        local = folder / "verify.zarr"
        (local / "ndvi").mkdir(parents=True)
        for rel in ("zarr.json", "ndvi/zarr.json"):
            with files.open_input_file(f"{prefix}/{rel}") as src:
                (local / rel).write_bytes(src.read())
        months = sorted(set(satellite.images(satellite.ADDRESS).items()["month"].to_pylist()))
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
        r0, c0 = satellite.WINDOW.row, satellite.WINDOW.column
        h, w = satellite.WINDOW.height, satellite.WINDOW.width
        for at, month in enumerate(months):
            with files.open_input_file(satellite.expected_file(month)) as fh:
                want = np.load(fh)
            for top in range(0, h, 512):
                got_strip = made[at, r0 + top : r0 + top + 512, c0 : c0 + w]
                want_strip = want[top : top + 512]
                if not np.allclose(got_strip, want_strip, rtol=0, atol=1e-6, equal_nan=True):
                    return f"{month} differs in the 512 rows from {top}"
        return None
    finally:
        _delete_s3_prefix(address)


TESTS = {
    "trips-od-matrix": collected(
        "trips-od-matrix",
        trips_od_matrix,
        ["hvfhs_license_num", "PULocationID", "DOLocationID"],
    ),
    "clickbench-regions": collected(
        "clickbench-regions",
        clickbench_regions,
        ["RegionID", "OS", "IsMobile"],
    ),
    "temperature-extremes-s3": Test(
        temperature_extremes_s3,
        difference_temperature_extremes_s3,
        expected_key="temperature-extremes",
    ),
    "satellite-s3": Test(
        satellite_s3,
        difference_satellite_s3,
        expected_key="satellite-images",
    ),
}


def prepare() -> None:
    trips.prepare()
    traffic.prepare()
    climate.prepare()
    satellite.prepare()


def expected() -> None:
    files = store()

    # 1) trips-od-matrix via streaming PyArrow Acero across all 12 NYC FHVHV 2024 files
    trips_ds = pyarrow.dataset.dataset([path_of(f) for f in ALL_TRIPS_FILES], filesystem=files)
    miles = pc.field("trip_miles")
    where_trips = (miles >= 0.5) & (miles <= 50.0)
    net_fare = pc.add(
        pc.abs(pc.field("base_passenger_fare")),
        pc.coalesce(pc.field("tips"), pc.scalar(0.0)),
    )
    t_cols = {
        "hvfhs_license_num": pc.field("hvfhs_license_num"),
        "PULocationID": pc.field("PULocationID"),
        "DOLocationID": pc.field("DOLocationID"),
        "net_fare": net_fare,
        "big": pc.greater(net_fare, pc.scalar(100.0)),
    }
    agg_t = acero.Declaration.from_sequence(
        [
            acero.Declaration(
                "scan", acero.ScanNodeOptions(trips_ds, columns=t_cols, filter=where_trips)
            ),
            acero.Declaration("filter", acero.FilterNodeOptions(where_trips)),
            acero.Declaration(
                "project", acero.ProjectNodeOptions(list(t_cols.values()), list(t_cols))
            ),
            acero.Declaration(
                "aggregate",
                acero.AggregateNodeOptions(
                    [
                        ([], "hash_count_all", None, "trips"),
                        ("net_fare", "hash_sum", None, "total_fare"),
                        ("net_fare", "hash_stddev", pc.VarianceOptions(ddof=1), "sd_fare"),
                        ("big", "hash_any", None, "any_big"),
                    ],
                    keys=["hvfhs_license_num", "PULocationID", "DOLocationID"],
                ),
            ),
        ]
    ).to_table()
    valid_t = pc.and_(
        pc.and_(pc.is_valid(agg_t["hvfhs_license_num"]), pc.is_valid(agg_t["PULocationID"])),
        pc.and_(pc.is_valid(agg_t["DOLocationID"]), pc.greater_equal(agg_t["trips"], 100)),
    )
    agg_t = agg_t.filter(valid_t)
    write_expected(
        "trips-od-matrix",
        pa.table(
            {
                "hvfhs_license_num": agg_t["hvfhs_license_num"],
                "PULocationID": agg_t["PULocationID"],
                "DOLocationID": agg_t["DOLocationID"],
                "trips": agg_t["trips"],
                "sd_fare": agg_t["sd_fare"],
                "any_big": agg_t["any_big"],
                "mean_fare": pc.divide(agg_t["total_fare"], pc.cast(agg_t["trips"], pa.float64())),
            }
        ),
    )

    # 2) clickbench-regions via streaming PyArrow Acero across all 100 ClickBench files
    cb_ds = pyarrow.dataset.dataset(path_of(traffic.ADDRESS), filesystem=files)
    where_cb = (pc.field("GoodEvent") != 0) & (pc.field("ResolutionWidth") > 0)
    cb_cols = {
        "RegionID": pc.field("RegionID"),
        "OS": pc.field("OS"),
        "IsMobile": pc.field("IsMobile"),
        "IsRefresh": pc.field("IsRefresh"),
        "ResolutionWidth": pc.field("ResolutionWidth"),
        "FetchTiming": pc.field("FetchTiming"),
        "is_err": pc.greater_equal(pc.field("HTTPError"), pc.scalar(500)),
    }
    agg_cb = acero.Declaration.from_sequence(
        [
            acero.Declaration(
                "scan", acero.ScanNodeOptions(cb_ds, columns=cb_cols, filter=where_cb)
            ),
            acero.Declaration("filter", acero.FilterNodeOptions(where_cb)),
            acero.Declaration(
                "project", acero.ProjectNodeOptions(list(cb_cols.values()), list(cb_cols))
            ),
            acero.Declaration(
                "aggregate",
                acero.AggregateNodeOptions(
                    [
                        ([], "hash_count_all", None, "views"),
                        ("IsRefresh", "hash_sum", None, "reloads"),
                        ("ResolutionWidth", "hash_mean", None, "mean_width"),
                        ("FetchTiming", "hash_stddev", pc.VarianceOptions(ddof=1), "sd_fetch"),
                        ("FetchTiming", "hash_max", None, "max_fetch"),
                        ("is_err", "hash_any", None, "any_error"),
                    ],
                    keys=["RegionID", "OS", "IsMobile"],
                ),
            ),
        ]
    ).to_table()
    valid_cb = pc.and_(
        pc.and_(pc.is_valid(agg_cb["RegionID"]), pc.is_valid(agg_cb["OS"])),
        pc.and_(pc.is_valid(agg_cb["IsMobile"]), pc.greater_equal(agg_cb["views"], 50)),
    )
    agg_cb = agg_cb.filter(valid_cb)
    write_expected("clickbench-regions", agg_cb)
