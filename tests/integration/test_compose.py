"""The image runs a job, in a container whose cores and memory are limited.

This is the proof that nautilus works where it is deployed: the image builds, the engine in it loads on the image's
Linux, the ``nautilus`` command finds a pipeline, the run stays inside the limits of docker-compose.yml, and the report
reaches the mounted volume. It looks only at the container's exit code and report, so nautilus need not be installed here.

Marked ``docker`` and skipped by default (``addopts = -m 'not docker and not network'`` in pyproject), so the unit suite
stays hermetic; run it with ``pytest -m docker``. It also self-skips when ``docker compose`` is absent.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.docker

_ROOT = Path(__file__).resolve().parents[2]
_OUT = _ROOT / ".compose-out"

#: The size of the job, set here so that the numbers below do not depend on the defaults of docker-compose.yml.
_ROWS, _KEYS = 1_000_000, 1_000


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


@pytest.mark.skipif(not _docker_compose_available(), reason="docker compose not available")
def test_the_image_runs_a_job_inside_its_limits() -> None:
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
        # Every row was read, and there is one group per key.
        assert report["summary"]["total_rows_in"] == _ROWS
        assert report["summary"]["total_rows_out"] == _KEYS
        assert report["summary"]["total_errors"] == 0
        # One thread per core of the container (`cpus: 2`), not of the machine.
        assert report["meta"]["threads"] == 2
        assert report["meta"]["memory_limit_bytes"] == 1_500_000_000
    finally:
        subprocess.run(
            ["docker", "compose", "down", "-v"],
            cwd=_ROOT,
            capture_output=True,
            timeout=120,
        )
