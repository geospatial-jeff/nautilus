"""Live Kubernetes Phase 4 checks run inside an EKS pod via ``python -m jobs.phase4_check``.

Verifies:
1. Linux cgroup v2 ``memory.max`` detection when ``memory=None`` (sizes to half the pod limit, not node RAM).
2. Sparse peer mesh + fixed ``--data-port`` across an arbitrary list of daemon ``HOST:PORT`` endpoints (4 or 16 pods).
"""

from __future__ import annotations

import os
import pathlib
import re
import sys
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

import nautilus as nt
from nautilus import col, count


def check_cgroup_memory_limit() -> None:
    """Verify ``nt.explain`` with ``memory=None`` uses the container's cgroup memory limit, not host RAM."""
    cgroup_max_path = pathlib.Path("/sys/fs/cgroup/memory.max")
    if not cgroup_max_path.exists():
        print("cgroup_check: skipped (no /sys/fs/cgroup/memory.max)")
        return
    raw = cgroup_max_path.read_text().strip()
    if raw == "max":
        print("cgroup_check: skipped (memory.max is 'max')")
        return
    cgroup_bytes = int(raw)
    expected_mb = round((cgroup_bytes / 2) / 1e6)

    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "tiny.parquet"
        pq.write_table(pa.table({"k": [1, 2, 3], "v": [10.0, 20.0, 30.0]}), path)
        ds = nt.read_parquet(path).group_by("k").agg(s=col("v").sum())
        plan = nt.explain([ds.write_parquet(pathlib.Path(tmp) / "out.parquet")], threads=1)

    m = re.search(r"of the limit of (\d+) MB", plan)
    assert m is not None, f"could not find memory limit in explain output:\n{plan}"
    actual_mb = int(m.group(1))
    assert (
        abs(actual_mb - expected_mb) <= 5
    ), f"expected limit ~{expected_mb} MB from cgroup memory.max={cgroup_bytes}, got {actual_mb} MB"
    print(f"cgroup_check: OK (memory.max={cgroup_bytes} -> default limit={actual_mb} MB)")


def check_cluster_scale(daemon_specs: list[str]) -> None:
    """Run a real S3 Parquet job across all given daemons and verify sparse peer mesh connection count."""
    if not daemon_specs:
        return
    from jobs import trips

    daemons = [(h, int(p)) for h, _, p in (s.rpartition(":") for s in daemon_specs)]
    jan = f"{trips.ADDRESS}/fhvhv_tripdata_2024-01.parquet"
    memory = os.environ.get("MEMORY", "300MB")

    reg = nt.RecorderRegistry()
    res = (
        nt.read_parquet(jan)
        .filter(col("trip_miles") > 0.0)
        .group_by()
        .agg(trips=count(), total_fare=col("base_passenger_fare").sum())
        .collect(daemons=daemons, threads=1, memory=memory, registry=reg)
    )
    trips = res["trips"].to_pylist()[0]
    assert trips > 15_000_000, f"unexpected trip count: {trips}"

    events = reg.report().to_dict()["events"]
    worker_conns = [
        ev["fields"]["connections"]
        for ev in events
        if ev["name"] == "run.connected" and ev["node"] != "local"
    ]
    assert len(worker_conns) == len(
        daemons
    ), f"expected {len(daemons)} workers, got {len(worker_conns)}"
    assert all(
        c == 0 for c in worker_conns
    ), f"expected 0 worker-to-worker conns, got {worker_conns}"
    print(
        f"scale_check ({len(daemons) + 1} pods): OK "
        f"(trips={trips}, worker_to_worker_conns=0 across all {len(daemons)} workers)"
    )


def main() -> None:
    check_cgroup_memory_limit()
    check_cluster_scale(sys.argv[1:])


if __name__ == "__main__":
    main()
