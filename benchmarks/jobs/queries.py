"""Phase 2 query-engine benchmarks on NYC FHVHV 2024 trip records:

- ``provider-zones``: S3 glob input, composite ``(Utf8, Int64)`` hash-table ``group_by``, Welford ``std``, boolean
  ``any``, and post-aggregation ``filter`` (``HAVING``) + ``select``.
- ``high-fare-trips``: explicit multi-path list input, ungrouped streaming (``HeldBy::Stream``) with ``when``/``lit``/
  ``sqrt``/``between``/``fill_null``, zero-copy ``Utf8`` and ``Timestamp`` pass-through, and Parquet output.
"""

from __future__ import annotations

import pathlib
from typing import Any

import pyarrow as pa
import pyarrow.acero as acero
import pyarrow.compute as pc
import pyarrow.dataset
import pyarrow.parquet as pq

import nautilus as nt
from jobs import trips
from jobs.common import Test, collected, difference, path_of, store, write_expected
from nautilus import col, count, lit, when

Q1_FILES = [f"{trips.ADDRESS}/fhvhv_tripdata_2024-{month:02d}.parquet" for month in (1, 2, 3)]
Q1_GLOB = f"{trips.ADDRESS}/fhvhv_tripdata_2024-0[1-3].parquet"
JAN_FEB_FILES = Q1_FILES[:2]

HIGH_FARE_KEYS = [
    "hvfhs_license_num",
    "PULocationID",
    "DOLocationID",
    "pickup_datetime",
    "total",
    "sqrt_miles",
]


def provider_zones() -> nt.Dataset:
    """Per (provider, pickup zone) across Q1 2024: trips, mean & std of net fare, and whether any fare exceeded $100,
    filtered to pairs with at least 1,000 trips."""
    return (
        nt.read_parquet(Q1_GLOB)
        .filter(col("trip_miles").between(0.5, 50.0))
        .with_column("net_fare", col("base_passenger_fare").abs() + col("tips").fill_null(0.0))
        .group_by("hvfhs_license_num", "PULocationID")
        .agg(
            trips=count(),
            total_fare=col("net_fare").sum(),
            sd_fare=col("net_fare").std(ddof=1),
            any_big=(col("net_fare") > 100.0).any(),
        )
        .filter(col("trips") >= 1000)
        .select(
            "hvfhs_license_num",
            "PULocationID",
            "trips",
            "sd_fare",
            "any_big",
            mean_fare=col("total_fare") / col("trips"),
        )
    )


def high_fare_trips(folder: pathlib.Path, **options: Any) -> None:
    """Ungrouped filter + projection over Jan–Feb 2024 trips costing over $250, written to Parquet."""
    ds = (
        nt.read_parquet(JAN_FEB_FILES)
        .filter((col("base_passenger_fare") > 250.0) & col("trip_miles").between(5.0, 100.0))
        .select(
            "hvfhs_license_num",
            "PULocationID",
            "DOLocationID",
            "pickup_datetime",
            total=col("base_passenger_fare") + col("tips").fill_null(0.0),
            tier=when(col("base_passenger_fare") > 400.0).then(lit(2)).otherwise(lit(1)),
            sqrt_miles=col("trip_miles").sqrt(),
        )
    )
    nt.run([ds.write_parquet(folder / "high_fare.parquet")], **options)


def difference_high_fare(folder: pathlib.Path, _: pa.Table | None) -> str | None:
    return difference(
        "high-fare-trips", pq.read_table(folder / "high_fare.parquet"), HIGH_FARE_KEYS
    )


TESTS = {
    "provider-zones": collected(
        "provider-zones", provider_zones, ["hvfhs_license_num", "PULocationID"]
    ),
    "high-fare-trips": Test(high_fare_trips, difference_high_fare),
}


def prepare() -> None:
    trips.prepare()


def expected() -> None:
    files = store()

    # 1) provider-zones via streaming PyArrow Acero over Q1 files
    q1_ds = pyarrow.dataset.dataset([path_of(f) for f in Q1_FILES], filesystem=files)
    miles = pc.field("trip_miles")
    where_q1 = (miles >= 0.5) & (miles <= 50.0)
    net_fare = pc.add(
        pc.abs(pc.field("base_passenger_fare")),
        pc.coalesce(pc.field("tips"), pc.scalar(0.0)),
    )
    q1_cols = {
        "hvfhs_license_num": pc.field("hvfhs_license_num"),
        "PULocationID": pc.field("PULocationID"),
        "net_fare": net_fare,
        "big": pc.greater(net_fare, pc.scalar(100.0)),
    }
    agg = acero.Declaration.from_sequence(
        [
            acero.Declaration(
                "scan", acero.ScanNodeOptions(q1_ds, columns=q1_cols, filter=where_q1)
            ),
            acero.Declaration("filter", acero.FilterNodeOptions(where_q1)),
            acero.Declaration(
                "project", acero.ProjectNodeOptions(list(q1_cols.values()), list(q1_cols))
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
                    keys=["hvfhs_license_num", "PULocationID"],
                ),
            ),
        ]
    ).to_table()
    # Drop null keys (matching drop_nulls=True) and apply HAVING trips >= 1000
    valid_keys = pc.and_(
        pc.is_valid(agg["hvfhs_license_num"]),
        pc.and_(pc.is_valid(agg["PULocationID"]), pc.greater_equal(agg["trips"], 1000)),
    )
    agg = agg.filter(valid_keys)
    mean_fare = pc.divide(agg["total_fare"], pc.cast(agg["trips"], pa.float64()))
    expected_pz = pa.table(
        {
            "hvfhs_license_num": agg["hvfhs_license_num"],
            "PULocationID": agg["PULocationID"],
            "trips": agg["trips"],
            "sd_fare": agg["sd_fare"],
            "any_big": agg["any_big"],
            "mean_fare": mean_fare,
        }
    )
    write_expected("provider-zones", expected_pz)

    # 2) high-fare-trips via PyArrow over Jan–Feb files
    hf_ds = pyarrow.dataset.dataset([path_of(f) for f in JAN_FEB_FILES], filesystem=files)
    fare = pc.field("base_passenger_fare")
    where_hf = (fare > 250.0) & (miles >= 5.0) & (miles <= 100.0)
    raw = hf_ds.to_table(
        columns=[
            "hvfhs_license_num",
            "PULocationID",
            "DOLocationID",
            "pickup_datetime",
            "base_passenger_fare",
            "tips",
            "trip_miles",
        ],
        filter=where_hf,
    )
    expected_hf = pa.table(
        {
            "hvfhs_license_num": raw["hvfhs_license_num"],
            "PULocationID": raw["PULocationID"],
            "DOLocationID": raw["DOLocationID"],
            "pickup_datetime": raw["pickup_datetime"],
            "total": pc.add(raw["base_passenger_fare"], pc.fill_null(raw["tips"], 0.0)),
            "tier": pc.if_else(
                pc.greater(raw["base_passenger_fare"], 400.0),
                pa.scalar(2, pa.int64()),
                pa.scalar(1, pa.int64()),
            ),
            "sqrt_miles": pc.sqrt(raw["trip_miles"]),
        }
    )
    write_expected("high-fare-trips", expected_hf)
