"""End-to-end tests for Phase 2: ungrouped outputs, 0-key group_by, post-agg filter/select,
new expressions & stats, hash-table group_by (wide ints, strings, dates/timestamps, composite keys,
drop_nulls), broader Parquet inputs (lists, globs, nested dirs, schema union), and multi-process
cluster execution."""

from __future__ import annotations

import datetime as dt
import math
import pathlib
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import zarr

import nautilus as nt
from nautilus import col, count, lit, when


def _sorted_rows(table: pa.Table, key_cols: list[str]) -> list[dict[str, object]]:
    rows = table.to_pylist()
    return sorted(
        rows,
        key=lambda r: tuple((r[k] is None, "" if r[k] is None else str(r[k])) for k in key_cols),
    )


@contextmanager
def _workers(n: int, tmp_path: pathlib.Path) -> Iterator[list[tuple[str, int]]]:
    """Starts `n` local `nautilus worker` daemons on loopback ports and terminates them on exit."""
    import os
    import socket

    ports: list[int] = []
    for _ in range(n):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            ports.append(s.getsockname()[1])

    secret = "phase2-test-cluster-secret-0123456789"
    env = os.environ.copy()
    env["NAUTILUS_CLUSTER_SECRET"] = secret
    old_secret = os.environ.get("NAUTILUS_CLUSTER_SECRET")
    os.environ["NAUTILUS_CLUSTER_SECRET"] = secret

    procs: list[subprocess.Popen[bytes]] = []
    try:
        for port in ports:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "nautilus",
                    "worker",
                    "--listen",
                    f"127.0.0.1:{port}",
                    "--threads",
                    "2",
                    "--memory",
                    "512MB",
                ],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            procs.append(proc)
        deadline = time.monotonic() + 10.0
        for port in ports:
            while True:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        break
                except OSError:
                    if time.monotonic() > deadline:
                        raise RuntimeError(f"worker on port {port} did not start") from None
                    time.sleep(0.05)
        yield [("127.0.0.1", p) for p in ports]
    finally:
        for proc in procs:
            proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        if old_secret is None:
            os.environ.pop("NAUTILUS_CLUSTER_SECRET", None)
        else:
            os.environ["NAUTILUS_CLUSTER_SECRET"] = old_secret


# ---------------------------------------------------------------------------
# 2A: Ungrouped outputs, 0-key global group_by, post-agg filter & select
# ---------------------------------------------------------------------------


def test_ungrouped_parquet_collect_and_write(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "in.parquet"
    tbl = pa.table(
        {
            "id": pa.array([1, 2, 3, 4, 5], pa.int64()),
            "city": pa.array(["NYC", "LA", None, "NYC", "CHI"], pa.string()),
            "val": pa.array([-4.0, 9.0, 16.0, None, 25.0], pa.float64()),
        }
    )
    pq.write_table(tbl, src)

    # Filter + with_column + drop + rename -> collect()
    ds = (
        nt.read_parquet(src)
        .filter(col("id") >= 2)
        .with_column("clean", col("val").fill_null(0.0).abs().sqrt())
        .drop("val")
        .rename({"city": "metro"})
    )
    got = ds.collect()
    assert set(got.column_names) == {"id", "metro", "clean"}
    rows = _sorted_rows(got, ["id"])
    assert rows == [
        {"id": 2, "metro": "LA", "clean": 3.0},
        {"id": 3, "metro": None, "clean": 4.0},
        {"id": 4, "metro": "NYC", "clean": 0.0},
        {"id": 5, "metro": "CHI", "clean": 5.0},
    ]

    # Ungrouped write_parquet
    out_pq = tmp_path / "out.parquet"
    nt.run([ds.write_parquet(out_pq)], threads=2)
    written = pq.read_table(out_pq)
    assert _sorted_rows(written, ["id"]) == rows


def test_ungrouped_zarr_write(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "in.zarr"
    root = zarr.open_group(src, mode="w", zarr_format=3)
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    root.create_array("a", data=a, chunks=(1, 3, 4), dimension_names=["t", "y", "x"])
    root.create_array("t", data=np.array([0, 1], np.int32), chunks=(1,), dimension_names=["t"])
    root.create_array(
        "y", data=np.array([10, 20, 30], np.int32), chunks=(3,), dimension_names=["y"]
    )
    root.create_array(
        "x", data=np.array([1, 2, 3, 4], np.int32), chunks=(4,), dimension_names=["x"]
    )

    out = tmp_path / "out.zarr"
    ds = nt.read_zarr(src).filter(col("a") >= 5.0).select(doubled=col("a") * 2.0)
    nt.run([ds.write_zarr(out)], threads=2)

    got = np.asarray(zarr.open_group(out, mode="r")["doubled"])
    expected = np.where(a >= 5.0, a * 2.0, np.nan).astype(np.float32)
    np.testing.assert_allclose(got, expected, equal_nan=True)


def test_global_zero_key_group_by(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "vals.parquet"
    vals = np.array([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0], dtype=np.float64)
    pq.write_table(
        pa.table(
            {
                "x": pa.array(vals),
                "ok": pa.array([True, True, False, True, None, True, False, True], pa.bool_()),
            }
        ),
        src,
    )
    res = (
        nt.read_parquet(src)
        .group_by()
        .agg(
            n=count(),
            total=col("x").sum(),
            avg=col("x").mean(),
            v_pop=col("x").var(ddof=0),
            v_samp=col("x").var(ddof=1),
            s_pop=col("x").std(ddof=0),
            s_samp=col("x").std(ddof=1),
            any_ok=col("ok").any(),
            all_ok=col("ok").all(),
        )
        .collect()
    )
    assert res.num_rows == 1
    row = res.to_pylist()[0]
    assert row["n"] == 8
    assert row["total"] == pytest.approx(vals.sum())
    assert row["avg"] == pytest.approx(vals.mean())
    assert row["v_pop"] == pytest.approx(vals.var(ddof=0))
    assert row["v_samp"] == pytest.approx(vals.var(ddof=1))
    assert row["s_pop"] == pytest.approx(vals.std(ddof=0))
    assert row["s_samp"] == pytest.approx(vals.std(ddof=1))
    assert row["any_ok"] is True
    assert row["all_ok"] is False


def test_post_agg_filter_and_select_table_and_zarr(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "orders.parquet"
    pq.write_table(
        pa.table(
            {
                "dept": pa.array(["a", "a", "a", "b", "c", "c"], pa.string()),
                "amount": pa.array([10.0, 20.0, 30.0, 5.0, 100.0, 200.0], pa.float64()),
            }
        ),
        src,
    )
    got = (
        nt.read_parquet(src)
        .group_by("dept")
        .agg(total=col("amount").sum(), n=count())
        .filter(col("n") >= 2)
        .select("dept", "n", avg=col("total") / col("n"))
        .collect()
    )
    assert _sorted_rows(got, ["dept"]) == [
        {"dept": "a", "n": 3, "avg": 20.0},
        {"dept": "c", "n": 2, "avg": 150.0},
    ]

    # Post-agg select on Zarr block output
    z_in = tmp_path / "temps.zarr"
    root = zarr.open_group(z_in, mode="w", zarr_format=3)
    temps = np.array([[[10.0, 20.0], [30.0, 40.0]], [[15.0, 25.0], [20.0, 60.0]]], np.float32)
    root.create_array("temp", data=temps, chunks=(1, 2, 2), dimension_names=["t", "y", "x"])
    root.create_array("t", data=np.array([0, 1], np.int32), chunks=(1,), dimension_names=["t"])
    root.create_array("y", data=np.array([0, 1], np.int32), chunks=(2,), dimension_names=["y"])
    root.create_array("x", data=np.array([0, 1], np.int32), chunks=(2,), dimension_names=["x"])

    z_out = tmp_path / "span.zarr"
    ds = (
        nt.read_zarr(z_in)
        .group_by("y", "x")
        .agg(hi=col("temp").max(), lo=col("temp").min())
        .select(span=col("hi") - col("lo"))
    )
    nt.run([ds.write_zarr(z_out)], threads=2)
    span = np.asarray(zarr.open_group(z_out, mode="r")["span"])
    np.testing.assert_allclose(span, np.array([[5.0, 5.0], [10.0, 20.0]], np.float32))


# ---------------------------------------------------------------------------
# 2B: Expressions, safe numeric promotion, and variance/std/any/all edge cases
# ---------------------------------------------------------------------------


def test_phase2_expressions_and_promotion(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "exprs.parquet"
    pq.write_table(
        pa.table(
            {
                "i16": pa.array([-3, 0, 4, None, 9], pa.int16()),
                "i64": pa.array([10, 20, 30, 40, 50], pa.int64()),
                "f32": pa.array([1.0, 4.0, 9.0, 16.0, None], pa.float32()),
            }
        ),
        src,
    )
    res = (
        nt.read_parquet(src)
        .select(
            neg=-col("i16"),
            ab=col("i16").abs(),
            sq=col("f32").sqrt(),
            lg=col("f32").log(),
            isn=col("i16").is_null(),
            isnn=col("f32").is_not_null(),
            filled=col("i16").fill_null(-1),
            btw=col("i64").between(20, 40),
            rem=col("i64") % 7,
            pw=col("f32") ** 2.0,
            mixed_int=col("i16") + col("i64"),
            mixed_flt=col("i16") * 0.5 + col("f32"),
            cond=when(col("i64") > 25).then(col("i64") + lit(100)).otherwise(lit(0)),
        )
        .collect()
    )
    d = res.to_pydict()
    assert d["neg"] == [3, 0, -4, None, -9]
    assert d["ab"] == [3, 0, 4, None, 9]
    assert d["sq"][:4] == pytest.approx([1.0, 2.0, 3.0, 4.0])
    assert d["sq"][4] is None
    assert d["lg"][:4] == pytest.approx([math.log(x) for x in (1.0, 4.0, 9.0, 16.0)], rel=1e-5)
    assert d["isn"] == [False, False, False, True, False]
    assert d["isnn"] == [True, True, True, True, False]
    assert d["filled"] == [-3, 0, 4, -1, 9]
    assert d["btw"] == [False, True, True, True, False]
    assert d["rem"] == [3, 6, 2, 5, 1]
    assert d["pw"][:4] == pytest.approx([1.0, 16.0, 81.0, 256.0])
    assert d["mixed_int"] == [7, 20, 34, None, 59]
    assert d["mixed_flt"][:3] == pytest.approx([-0.5, 4.0, 11.0])
    assert d["mixed_flt"][3] is None and d["mixed_flt"][4] is None
    assert d["cond"] == [0, 0, 130, 140, 150]


def test_welford_single_element_and_any_all_nulls(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "stats.parquet"
    pq.write_table(
        pa.table(
            {
                "g": pa.array(["one", "two", "two", "empty"], pa.string()),
                "x": pa.array([42.0, 10.0, 20.0, None], pa.float64()),
                "b": pa.array([False, True, None, None], pa.bool_()),
            }
        ),
        src,
    )
    rows = {
        r["g"]: r
        for r in nt.read_parquet(src)
        .group_by("g")
        .agg(
            v1=col("x").var(ddof=1),
            v0=col("x").var(ddof=0),
            s1=col("x").std(ddof=1),
            s0=col("x").std(ddof=0),
            a=col("b").any(),
            l=col("b").all(),
        )
        .collect()
        .to_pylist()
    }
    assert rows["one"]["v1"] is None and rows["one"]["s1"] is None
    assert rows["one"]["v0"] == pytest.approx(0.0) and rows["one"]["s0"] == pytest.approx(0.0)
    assert rows["one"]["a"] is False and rows["one"]["l"] is False
    assert rows["two"]["v1"] == pytest.approx(50.0) and rows["two"]["v0"] == pytest.approx(25.0)
    assert rows["two"]["a"] is True and rows["two"]["l"] is True
    assert rows["empty"]["v1"] is None and rows["empty"]["v0"] is None
    assert rows["empty"]["a"] is None and rows["empty"]["l"] is None


# ---------------------------------------------------------------------------
# 2C: Hash-table group_by (wide ints, strings, dates/timestamps, composite, drop_nulls)
# ---------------------------------------------------------------------------


def test_hash_group_by_wide_strings_dates_composite_and_drop_nulls(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "hash.parquet"
    d1, d2 = dt.date(2025, 1, 1), dt.date(2025, 6, 15)
    ts1 = dt.datetime(2025, 1, 1, 12, 0, tzinfo=dt.UTC)
    ts2 = dt.datetime(2025, 1, 2, 12, 0, tzinfo=dt.UTC)
    pq.write_table(
        pa.table(
            {
                "wide": pa.array([0, 10**12, 10**12, -5 * 10**11, None], pa.int64()),
                "city": pa.array(["NYC", "LA", "LA", None, "NYC"], pa.string()),
                "day": pa.array([d1, d2, d2, d1, d1], pa.date32()),
                "ts": pa.array([ts1, ts2, ts2, ts1, ts1], pa.timestamp("us", tz="UTC")),
                "val": pa.array([1.0, 2.0, 6.0, 10.0, 5.0], pa.float64()),
            }
        ),
        src,
    )

    # Wide int64 key
    wide = nt.read_parquet(src).group_by("wide").agg(s=col("val").sum(), n=count()).collect()
    assert _sorted_rows(wide, ["wide"]) == [
        {"wide": -5 * 10**11, "s": 10.0, "n": 1},
        {"wide": 0, "s": 1.0, "n": 1},
        {"wide": 10**12, "s": 8.0, "n": 2},
    ]

    # String key with drop_nulls=True vs drop_nulls=False
    s_drop = nt.read_parquet(src).group_by("city").agg(s=col("val").sum()).collect()
    assert _sorted_rows(s_drop, ["city"]) == [
        {"city": "LA", "s": 8.0},
        {"city": "NYC", "s": 6.0},
    ]
    s_keep = (
        nt.read_parquet(src).group_by("city", drop_nulls=False).agg(s=col("val").sum()).collect()
    )
    assert _sorted_rows(s_keep, ["city"]) == [
        {"city": "LA", "s": 8.0},
        {"city": "NYC", "s": 6.0},
        {"city": None, "s": 10.0},
    ]

    # Date32 & Timestamp keys + composite key (city, day, ts) with drop_nulls=False
    comp = (
        nt.read_parquet(src)
        .group_by("city", "day", "ts", drop_nulls=False)
        .agg(s=col("val").sum(), n=count())
        .collect()
    )
    assert _sorted_rows(comp, ["city", "day", "ts"]) == [
        {"city": "LA", "day": d2, "ts": ts2, "s": 8.0, "n": 2},
        {"city": "NYC", "day": d1, "ts": ts1, "s": 6.0, "n": 2},
        {"city": None, "day": d1, "ts": ts1, "s": 10.0, "n": 1},
    ]

    # Computed int64 key (previously refused without cast to int8/int16)
    comp_key = (
        nt.read_parquet(src)
        .with_column("bucket", col("wide") + 1)
        .group_by("bucket")
        .agg(n=count())
        .collect()
    )
    assert _sorted_rows(comp_key, ["bucket"]) == [
        {"bucket": -5 * 10**11 + 1, "n": 1},
        {"bucket": 1, "n": 1},
        {"bucket": 10**12 + 1, "n": 2},
    ]


# ---------------------------------------------------------------------------
# 2D: Broader Parquet inputs (lists, globs, nested dirs, schema union)
# ---------------------------------------------------------------------------


def test_parquet_lists_globs_nested_dirs_and_schema_union(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "hive"
    (root / "year=2024" / "month=01").mkdir(parents=True)
    (root / "year=2024" / "month=02").mkdir(parents=True)
    p1 = root / "year=2024" / "month=01" / "part_1.parquet"
    p2 = root / "year=2024" / "month=02" / "part_2.parquet"
    p3 = root / "year=2024" / "month=02" / "other.parquet"

    # p1 has (k, x, tag); p2 has (k, x, extra_num); p3 has (k, x) -> schema union!
    pq.write_table(
        pa.table(
            {
                "k": pa.array(["a", "b"], pa.string()),
                "x": pa.array([10, 20], pa.int64()),
                "tag": pa.array(["t1", "t2"], pa.string()),
            }
        ),
        p1,
    )
    pq.write_table(
        pa.table(
            {
                "k": pa.array(["a", "c"], pa.string()),
                "x": pa.array([30, 40], pa.int64()),
                "extra_num": pa.array([1.5, 2.5], pa.float64()),
            }
        ),
        p2,
    )
    pq.write_table(
        pa.table({"k": pa.array(["b"], pa.string()), "x": pa.array([5], pa.int64())}),
        p3,
    )

    # 1) Nested Hive directory auto-discovery + schema union
    got_dir = (
        nt.read_parquet(root)
        .group_by("k")
        .agg(sx=col("x").sum(), se=col("extra_num").sum(), n=count())
        .collect()
    )
    assert _sorted_rows(got_dir, ["k"]) == [
        {"k": "a", "sx": 40, "se": 1.5, "n": 2},
        {"k": "b", "sx": 25, "se": None, "n": 2},
        {"k": "c", "sx": 40, "se": 2.5, "n": 1},
    ]

    # 2) Glob pattern (`**` + `part_*.parquet`) excludes `other.parquet`
    got_glob = (
        nt.read_parquet(f"{root}/**/part_*.parquet")
        .group_by("tag", drop_nulls=False)
        .agg(sx=col("x").sum(), se=col("extra_num").sum())
        .collect()
    )
    assert _sorted_rows(got_glob, ["tag"]) == [
        {"tag": "t1", "sx": 10, "se": None},
        {"tag": "t2", "sx": 20, "se": None},
        {"tag": None, "sx": 70, "se": 4.0},
    ]

    # 3) Explicit list of paths
    got_list = nt.read_parquet([p1, p3]).group_by("k").agg(sx=col("x").sum()).collect()
    assert _sorted_rows(got_list, ["k"]) == [
        {"k": "a", "sx": 10},
        {"k": "b", "sx": 25},
    ]

    # 4) Type conflict across files is refused clearly
    bad = tmp_path / "conflict"
    bad.mkdir()
    pq.write_table(pa.table({"x": pa.array([1], pa.int64())}), bad / "a.parquet")
    pq.write_table(pa.table({"x": pa.array(["1"], pa.string())}), bad / "b.parquet")
    with pytest.raises(NotImplementedError, match="different types for column x"):
        nt.read_parquet(bad).collect()


# ---------------------------------------------------------------------------
# Distributed multi-process cluster execution of Phase 2 features
# ---------------------------------------------------------------------------


def test_phase2_distributed_cluster(tmp_path: pathlib.Path) -> None:
    data = tmp_path / "cluster_data"
    data.mkdir()
    # 6 files with schema union (missing optional `bonus` in odd files) and string + wide-int keys
    for i in range(6):
        cols: dict[str, pa.Array] = {
            "region": pa.array(["east", "west", "north", None] * 100, pa.string()),
            "acct": pa.array([10**11 + (j % 5) for j in range(400)], pa.int64()),
            "amt": pa.array([float((i + 1) * ((j % 7) + 1)) for j in range(400)], pa.float64()),
        }
        if i % 2 == 0:
            cols["bonus"] = pa.array([float(i + 1)] * 400, pa.float64())
        pq.write_table(pa.table(cols), data / f"part_{i:02d}.parquet")

    query = (
        nt.read_parquet(f"{data}/part_*.parquet")
        .with_column("eff", col("amt") + col("bonus").fill_null(0.0))
        .group_by("region", "acct", drop_nulls=False)
        .agg(
            n=count(),
            total=col("eff").sum(),
            sd=col("eff").std(ddof=1),
            any_big=(col("eff") > 30.0).any(),
        )
        .filter(col("n") > 0)
        .select("region", "acct", "n", "any_big", "sd", mean_eff=col("total") / col("n"))
    )

    single = query.collect(threads=2)
    with _workers(2, tmp_path) as daemons:
        dist = query.collect(threads=2, daemons=daemons)

        # Also test ungrouped distributed write_parquet across workers
        ungrouped_out = tmp_path / "ungrouped_cluster.parquet"
        ungrouped = (
            nt.read_parquet(f"{data}/part_*.parquet")
            .filter(col("amt") > 35.0)
            .select("region", "acct", eff=col("amt") + col("bonus").fill_null(0.0))
        )
        nt.run([ungrouped.write_parquet(ungrouped_out)], threads=2, daemons=daemons)

    s_rows = _sorted_rows(single, ["region", "acct"])
    d_rows = _sorted_rows(dist, ["region", "acct"])
    assert len(s_rows) == len(d_rows) == 20  # 4 regions (incl None) * 5 accts
    for sr, dr in zip(s_rows, d_rows, strict=True):
        assert sr["region"] == dr["region"]
        assert sr["acct"] == dr["acct"]
        assert sr["n"] == dr["n"]
        assert sr["any_big"] == dr["any_big"]
        assert sr["mean_eff"] == pytest.approx(dr["mean_eff"], rel=1e-12)
        assert sr["sd"] == pytest.approx(dr["sd"], rel=1e-12)

    u_single = ungrouped.collect(threads=2)
    u_dist = pq.read_table(ungrouped_out)
    assert u_dist.num_rows == u_single.num_rows > 0
    assert _sorted_rows(u_dist, ["region", "acct", "eff"]) == _sorted_rows(
        u_single, ["region", "acct", "eff"]
    )
