"""End-to-end tests for Phase 4: cluster reliability at larger scale.

- Fixed ``--data-port`` binding on ``nautilus worker`` (including worker-to-worker peer traffic).
- ``SIGTERM`` handled identically to ``SIGINT`` (clean exit 0, graceful shutdown).
- Sparse peer mesh & multiplexed cache over an 8-worker (9-process) loopback cluster:
  zero worker-to-worker connections on ungrouped & single-group jobs, and exact results on
  multi-group cross-worker merges.
"""

from __future__ import annotations

import os
import pathlib
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import nautilus as nt
from nautilus import col, count
from nautilus.cluster import run_daemon


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def _workers(
    n: int, *, fixed_data_ports: bool = False, memory: str = "512MB"
) -> Iterator[tuple[list[tuple[str, int]], list[int], list[subprocess.Popen[bytes]]]]:
    """Spawns ``n`` worker daemons, optionally binding each to an explicit ``--data-port``."""
    listen_ports = [_free_port() for _ in range(n)]
    data_ports = [_free_port() for _ in range(n)] if fixed_data_ports else [0] * n

    secret = "phase4-test-cluster-secret-0123456789"
    env = os.environ.copy()
    env["NAUTILUS_CLUSTER_SECRET"] = secret
    old_secret = os.environ.get("NAUTILUS_CLUSTER_SECRET")
    os.environ["NAUTILUS_CLUSTER_SECRET"] = secret

    procs: list[subprocess.Popen[bytes]] = []
    try:
        for lp, dp in zip(listen_ports, data_ports, strict=True):
            cmd = [
                sys.executable,
                "-m",
                "nautilus",
                "worker",
                "--listen",
                f"127.0.0.1:{lp}",
                "--threads",
                "1",
                "--memory",
                memory,
            ]
            if dp > 0:
                cmd.extend(["--data-port", str(dp)])
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            procs.append(proc)

        deadline = time.monotonic() + 15.0
        for lp in listen_ports:
            while True:
                try:
                    with socket.create_connection(("127.0.0.1", lp), timeout=0.2):
                        break
                except OSError:
                    if time.monotonic() > deadline:
                        raise RuntimeError(f"worker on port {lp} did not start") from None
                    time.sleep(0.05)

        yield [("127.0.0.1", p) for p in listen_ports], data_ports, procs
    finally:
        for proc in procs:
            if proc.poll() is None:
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


def test_worker_sigterm_exits_cleanly() -> None:
    """``SIGTERM`` shuts down ``nautilus worker`` cleanly with exit status 0, matching ``SIGINT``."""
    with _workers(1) as (_, _, procs):
        proc = procs[0]
        proc.send_signal(signal.SIGTERM)
        code = proc.wait(timeout=10)
        assert code == 0, f"expected clean exit 0 on SIGTERM, got {code}"


def test_worker_fixed_data_port_and_validation(tmp_path: pathlib.Path) -> None:
    """``--data-port`` binds the exact peer data port and rejects out-of-range values."""
    with pytest.raises(ValueError, match="data_port"):
        run_daemon("127.0.0.1", 0, "127.0.0.1", "127.0.0.1", data_port=70000)

    # Create a multi-file Parquet dataset with multiple groups spanning workers so peer data ports are used.
    rng = np.random.default_rng(42)
    files = []
    expected_sum = 0
    for i in range(6):
        p = tmp_path / f"part_{i}.parquet"
        vals = rng.integers(1, 100, size=2000, dtype="i8")
        keys = rng.integers(0, 8, size=2000, dtype="i8")
        pq.write_table(pa.table({"k": keys, "v": vals}), p, row_group_size=500)
        files.append(str(p))
        expected_sum += int(vals.sum())

    with _workers(3, fixed_data_ports=True) as (daemons, data_ports, _):
        # Verify every worker actually bound its requested fixed --data-port!
        for dp in data_ports:
            with socket.create_connection(("127.0.0.1", dp), timeout=2.0):
                pass

        res = (
            nt.read_parquet(files)
            .group_by("k")
            .agg(total=col("v").sum(), n=count())
            .collect(daemons=daemons, threads=1, memory="512MB")
        )
        assert sum(res["total"].to_pylist()) == expected_sum
        assert sum(res["n"].to_pylist()) == 6 * 2000


def test_sparse_peer_mesh_on_eight_workers(tmp_path: pathlib.Path) -> None:
    """On an 8-worker (9-process) cluster, ungrouped and single-group jobs open ZERO worker-to-worker
    TCP connections (star topology: 8 connections instead of 144) while producing exact results."""
    rng = np.random.default_rng(99)
    files = []
    all_vals = []
    for i in range(12):
        p = tmp_path / f"shard_{i:02d}.parquet"
        vals = rng.integers(1, 500, size=1000, dtype="i8")
        keys = rng.integers(0, 5, size=1000, dtype="i8")
        pq.write_table(pa.table({"k": keys, "v": vals}), p, row_group_size=500)
        files.append(str(p))
        all_vals.append(vals)
    expected_total = int(np.concatenate(all_vals).sum())

    with _workers(8) as (daemons, _, _):
        # 1) Ungrouped streaming output -> zero worker-to-worker connections!
        reg_stream = nt.RecorderRegistry()
        out_pq = tmp_path / "filtered.parquet"
        ds_stream = nt.read_parquet(files).filter(col("v") > 250).select("k", doubled=col("v") * 2)
        nt.run(
            [ds_stream.write_parquet(out_pq)],
            daemons=daemons,
            threads=1,
            memory="512MB",
            registry=reg_stream,
        )
        written = pq.read_table(out_pq)
        expected_filtered = np.concatenate([v[v > 250] * 2 for v in all_vals])
        assert written.num_rows == len(expected_filtered)
        assert sum(written["doubled"].to_pylist()) == int(expected_filtered.sum())

        worker_conns = [
            ev["fields"]["connections"]
            for ev in reg_stream.report().to_dict()["events"]
            if ev["name"] == "run.connected" and ev["node"] != "local"
        ]
        assert len(worker_conns) == 8
        assert all(
            c == 0 for c in worker_conns
        ), f"expected 0 worker-to-worker conns, got {worker_conns}"

        # 2) Global 0-key aggregation -> also zero worker-to-worker connections (home is process 0)!
        reg_global = nt.RecorderRegistry()
        res_global = (
            nt.read_parquet(files)
            .group_by()
            .agg(total=col("v").sum(), n=count())
            .collect(daemons=daemons, threads=1, memory="512MB", registry=reg_global)
        )
        assert res_global["total"].to_pylist() == [expected_total]
        assert res_global["n"].to_pylist() == [12_000]
        worker_conns_global = [
            ev["fields"]["connections"]
            for ev in reg_global.report().to_dict()["events"]
            if ev["name"] == "run.connected" and ev["node"] != "local"
        ]
        assert len(worker_conns_global) == 8
        assert all(
            c == 0 for c in worker_conns_global
        ), f"expected 0 worker-to-worker conns, got {worker_conns_global}"


def test_sparse_wide_range_key_compacts_wire_state(tmp_path: pathlib.Path) -> None:
    """Wide sparse integer keys (both 50k Range and 1M HashFold) ship compact wire state instead of empty slots."""
    rng = np.random.default_rng(7)
    for label, max_key in (("range_50k", 50_000), ("hash_1m", 1_000_000)):
        sub = tmp_path / label
        sub.mkdir()
        distinct_keys = np.linspace(0, max_key, 500, dtype=np.int32)
        files: list[str] = []
        for i in range(4):
            p = sub / f"net_{i}.parquet"
            keys = rng.choice(distinct_keys, size=5_000)
            vals = rng.uniform(1.0, 100.0, size=5_000)
            pq.write_table(pa.table({"net_id": keys, "val": vals}), p)
            files.append(str(p))

        query = (
            nt.read_parquet(files)
            .group_by("net_id")
            .agg(
                n=count(),
                total=col("val").sum(),
                avg=col("val").mean(),
                sd=col("val").std(ddof=1),
            )
        )
        single = query.collect(threads=2, memory="512MB").sort_by("net_id")

        with _workers(3, memory="512MB") as (daemons, _, _):
            reg = nt.RecorderRegistry()
            dist = query.collect(daemons=daemons, threads=1, memory="512MB", registry=reg).sort_by(
                "net_id"
            )

        assert dist.num_rows == single.num_rows == 500
        assert dist["net_id"].to_pylist() == single["net_id"].to_pylist()
        assert dist["n"].to_pylist() == single["n"].to_pylist()
        for name in ("total", "avg", "sd"):
            assert np.allclose(
                dist[name].to_numpy(), single[name].to_numpy(), rtol=1e-9, atol=1e-9, equal_nan=True
            )

        tx_bytes = sum(
            c["value"]
            for op in reg.report().to_dict()["operators"]
            for c in op["counters"]
            if c["name"] == "transport.bytes_sent"
        )
        assert (
            0 < tx_bytes < 500_000
        ), f"{label}: expected < 500 KB wire state, got {tx_bytes} bytes"
