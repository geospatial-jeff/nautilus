"""End-to-end tests for Parquet row-group statistics pruning and late-materialization filter pushdown."""

from __future__ import annotations

import pathlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import nautilus as nt
from nautilus import col


def test_row_group_stats_pruning_skips_non_matching_groups(tmp_path: pathlib.Path) -> None:
    # 4 distinct row groups with disjoint `fare` ranges: [0..99], [100..199], [200..299], [300..399]
    path = tmp_path / "rgs.parquet"
    schema = pa.schema([("id", pa.int64()), ("fare", pa.float64()), ("tag", pa.string())])
    with pq.ParquetWriter(path, schema) as writer:
        for rg in range(4):
            base = rg * 100
            writer.write_table(
                pa.table(
                    {
                        "id": list(range(base, base + 100)),
                        "fare": [float(base + i) for i in range(100)],
                        "tag": [f"rg-{rg}-{i}" for i in range(100)],
                    }
                )
            )

    # Filter matches only row group 3 (fare >= 350.0) -> 3 of 4 row groups pruned!
    q = nt.read_parquet(path).filter(col("fare") >= 350.0).select("id", "tag", "fare")
    res = q.run(threads=2)
    assert res.telemetry.summary.splits_total == 1
    tbl = res.to_table().sort_by("id")
    assert tbl.num_rows == 50
    assert tbl["id"][0].as_py() == 350
    assert tbl["tag"][-1].as_py() == "rg-3-99"

    # Filter matches zero row groups -> 0 splits, empty valid table!
    empty = nt.read_parquet(path).filter(col("fare") > 500.0).select("id", "tag").run(threads=2)
    assert empty.telemetry.summary.splits_total == 0
    assert empty.to_table().num_rows == 0


def test_late_materialization_grouped_and_ungrouped_selective_filters(
    tmp_path: pathlib.Path,
) -> None:
    rng = np.random.default_rng(42)
    n = 200_000
    pu = rng.integers(1, 265, size=n, dtype="int64")
    do = rng.integers(1, 265, size=n, dtype="int64")
    fare = rng.uniform(5.0, 300.0, size=n)
    miles = rng.uniform(0.2, 60.0, size=n)
    tips = np.where(rng.random(n) < 0.1, np.nan, rng.uniform(0.0, 20.0, size=n))
    tips_arr = pa.array([None if np.isnan(x) else float(x) for x in tips], type=pa.float64())
    lic = pa.array([f"HV{i % 4:04d}" for i in range(n)], type=pa.string())

    path = tmp_path / "trips.parquet"
    pq.write_table(
        pa.table(
            {
                "hvfhs_license_num": lic,
                "PULocationID": pu,
                "DOLocationID": do,
                "base_passenger_fare": fare,
                "trip_miles": miles,
                "tips": tips_arr,
            }
        ),
        path,
        row_group_size=100_000,
    )

    # 1) Selective grouped query (~1.1% selectivity, airport-pickups pattern)
    got_g = (
        nt.read_parquet(path)
        .filter(col("PULocationID").is_in([1, 132, 138]))
        .with_columns(zone=col("DOLocationID").cast("int16"))
        .group_by("zone")
        .agg(
            trips=nt.count(),
            mean_fare=col("base_passenger_fare").mean(),
            sum_miles=col("trip_miles").sum(),
        )
        .collect(threads=2)
        .sort_by("zone")
    )
    mask_g = np.isin(pu, [1, 132, 138])
    assert sum(got_g["trips"].to_pylist()) == int(mask_g.sum())
    for row in got_g.to_pylist():
        z_mask = mask_g & (do == row["zone"])
        assert row["trips"] == int(z_mask.sum())
        assert np.isclose(row["mean_fare"], fare[z_mask].mean(), rtol=1e-9)
        assert np.isclose(row["sum_miles"], miles[z_mask].sum(), rtol=1e-9)

    # 2) Ultra-selective ungrouped query with Utf8 pass-through + nulls (high-fare-trips pattern)
    out_pq = tmp_path / "high_fare.parquet"
    (
        nt.read_parquet(path)
        .filter((col("base_passenger_fare") > 295.0) & col("trip_miles").between(5.0, 50.0))
        .select(
            "hvfhs_license_num",
            "PULocationID",
            "DOLocationID",
            total=col("base_passenger_fare") + col("tips").fill_null(0.0),
            sqrt_miles=col("trip_miles").sqrt(),
        )
        .write_parquet(out_pq)
        .run(threads=2)
    )
    got_u = pq.read_table(out_pq)
    mask_u = (fare > 295.0) & (miles >= 5.0) & (miles <= 50.0)
    assert got_u.num_rows == int(mask_u.sum())
    expected_totals = sorted(fare[mask_u] + np.where(np.isnan(tips[mask_u]), 0.0, tips[mask_u]))
    np.testing.assert_allclose(sorted(got_u["total"].to_pylist()), expected_totals, rtol=1e-9)

    # 3) High-selectivity filter (>70% kept -> exercises early bailout path)
    got_hi = (
        nt.read_parquet(path)
        .filter(col("trip_miles").between(0.5, 55.0))
        .group_by("hvfhs_license_num")
        .agg(n=nt.count(), total=col("base_passenger_fare").sum())
        .collect(threads=2)
        .sort_by("hvfhs_license_num")
    )
    mask_hi = (miles >= 0.5) & (miles <= 55.0)
    assert sum(got_hi["n"].to_pylist()) == int(mask_hi.sum())


def test_multi_output_different_filters_do_not_cross_prune(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "multi.parquet"
    pq.write_table(
        pa.table({"k": [1, 1, 2, 2], "v": [10.0, 200.0, 30.0, 400.0]}),
        path,
        row_group_size=2,
    )
    src = nt.read_parquet(path)
    low = src.filter(col("v") < 50.0).group_by("k").agg(n=nt.count())
    high = src.filter(col("v") > 100.0).group_by("k").agg(n=nt.count())
    nt.run(
        [low.write_parquet(tmp_path / "low.parquet"), high.write_parquet(tmp_path / "high.parquet")]
    )
    assert pq.read_table(tmp_path / "low.parquet").sort_by("k").to_pylist() == [
        {"k": 1, "n": 1},
        {"k": 2, "n": 1},
    ]
    assert pq.read_table(tmp_path / "high.parquet").sort_by("k").to_pylist() == [
        {"k": 1, "n": 1},
        {"k": 2, "n": 1},
    ]


def test_stats_free_nullable_dictionary_columns_fast_path_and_null_fallback(
    tmp_path: pathlib.Path,
) -> None:
    """Parquet files written without column statistics (like NYC TLC) must use page-level
    def-level verification and still handle actual nulls accurately."""
    rng = np.random.default_rng(7)
    n = 120_000
    pu = rng.integers(1, 265, size=n, dtype="int32")
    do = rng.integers(1, 265, size=n, dtype="int32")
    fare = rng.choice(np.arange(1, 500, dtype="float64") * 0.5, size=n)
    # Optional column with actual nulls (5%) written WITHOUT statistics
    with_nulls = pa.array(
        [None if i % 20 == 0 else float(i % 17) for i in range(n)], type=pa.float64()
    )
    path = tmp_path / "nostats.parquet"
    pq.write_table(
        pa.table({"pu": pu, "do": do, "fare": fare, "tip": with_nulls}),
        path,
        row_group_size=60_000,
        compression="zstd",
        use_dictionary=True,
        write_statistics=False,
    )
    got = (
        nt.read_parquet(path)
        .filter(col("pu").is_in([1, 132, 138]))
        .with_columns(zone=col("do").cast("int16"))
        .group_by("zone")
        .agg(
            n=nt.count(),
            sum_fare=col("fare").sum(),
            sum_tip=col("tip").fill_null(0.0).sum(),
        )
        .collect(threads=2)
        .sort_by("zone")
    )
    mask = np.isin(pu, [1, 132, 138])
    assert sum(got["n"].to_pylist()) == int(mask.sum())
    tip_np = np.array([0.0 if i % 20 == 0 else float(i % 17) for i in range(n)])
    for row in got.to_pylist():
        z = mask & (do == row["zone"])
        assert row["n"] == int(z.sum())
        assert np.isclose(row["sum_fare"], fare[z].sum(), rtol=1e-9)
        assert np.isclose(row["sum_tip"], tip_np[z].sum(), rtol=1e-9)
