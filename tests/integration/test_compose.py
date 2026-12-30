"""The image runs one job on three containers: two worker daemons and the process that calls them.

This is the proof that nautilus works where it is deployed: the image builds, the engine in it loads on the image's
Linux, the ``nautilus`` command finds a pipeline, the daemons accept the job over the network between the containers,
every process reads a share of the input inside the limits of docker-compose.yml, and the report with the rows of all
three reaches the mounted volume. It looks only at the exit code and the report of the job's container, so nautilus
need not be installed here.

Marked ``docker`` and skipped by default (``addopts = -m 'not docker and not network'`` in pyproject), so the unit suite
stays hermetic; run it with ``pytest -m docker``. It also self-skips when ``docker compose`` is absent.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.docker

_ROOT = Path(__file__).resolve().parents[2]
_OUT = _ROOT / ".compose-out"

#: The size of the job, set here so that the numbers below do not depend on the defaults of docker-compose.yml.
_ROWS, _KEYS = 1_000_000, 1_000

#: The processes of the run as the report names them: the one that called it, and each daemon by its place in
#: ``--daemons`` and the host that it advertises.
_NODES = {"local", "worker-0@worker-0", "worker-1@worker-1"}


def _docker_compose_available() -> bool:
    try:
        return (
            subprocess.run(
                ["docker", "compose", "version"], capture_output=True, timeout=20
            ).returncode
            == 0
        )
    except (OSError, subprocess.SubprocessError):
        return False


def _counter(report: dict[str, Any], name: str, operator_id: str | None = None) -> dict[str, int]:
    """A counter of the report per process, summed over the instances and labels of the rows of
    ``operator_id``, or of all rows."""
    totals: dict[str, int] = {}
    for row in report["operators"]:
        if operator_id in (None, row["operator_id"]):
            for point in row["counters"]:
                if point["name"] == name:
                    totals[row["node"]] = totals.get(row["node"], 0) + point["value"]
    return totals


@pytest.mark.skipif(not _docker_compose_available(), reason="docker compose not available")
def test_the_image_runs_a_job_across_containers_inside_their_limits() -> None:
    _OUT.mkdir(exist_ok=True)
    for stale in _OUT.glob("*"):
        stale.unlink()
    size = {"NAUTILUS_BENCH_ROWS": str(_ROWS), "NAUTILUS_BENCH_KEYS": str(_KEYS)}
    try:
        up = subprocess.run(
            [
                "docker",
                "compose",
                "up",
                "--build",
                "--abort-on-container-exit",
                "--exit-code-from",
                "job",
            ],
            cwd=_ROOT,
            env=os.environ | size,
            capture_output=True,
            text=True,
            # The image compiles the engine, which takes many minutes on a machine with few cores.
            timeout=3600,
        )
        assert up.returncode == 0, f"compose run failed:\n{up.stdout[-3000:]}\n{up.stderr[-3000:]}"

        report = json.loads((_OUT / "report.json").read_text())
        # Every row was read once, and there is one group per key, as in a run on one process.
        assert report["summary"]["total_rows_in"] == _ROWS
        assert report["summary"]["total_rows_out"] == _KEYS
        assert report["summary"]["total_errors"] == 0
        # Each of the three processes read a share of the rows, so the input was divided among the containers.
        read = _counter(report, "operator.rows_in", "scan")
        assert set(read) == _NODES, read
        assert all(read.values()), read
        assert sum(read.values()) == _ROWS, read
        # The shares became one result only if what the daemons folded reached another container.
        assert sum(_counter(report, "transport.bytes_sent").values()) > 0
        # The report adds the threads and the limits of the processes: one thread per core of each container
        # (`cpus: 2`), not of the machine, and `--memory 1500MB` three times.
        assert report["meta"]["threads"] == 6
        assert report["meta"]["memory_limit_bytes"] == 3 * 1_500_000_000
    finally:
        subprocess.run(
            ["docker", "compose", "down", "-v"],
            cwd=_ROOT,
            capture_output=True,
            timeout=120,
        )
