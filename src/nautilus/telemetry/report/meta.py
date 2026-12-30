"""The run metadata and its config digest.

They are made in one place for the report of a finished run and for one asked for while the run is under way, so that
two reports of the same run compare.
"""

from __future__ import annotations

import hashlib
import json
import platform
from collections.abc import Sequence

from nautilus._version import __version__
from nautilus.telemetry.catalog import Tier
from nautilus.telemetry.model import Snapshot
from nautilus.telemetry.report.report import RunMeta


def config_digest(
    document: str,
    *,
    threads: int | None,
    memory: int | None,
    tier: Tier,
    daemons: Sequence[tuple[str, int]] | None = None,
) -> str:
    """A short, stable hash of what was asked for (the plan document, threads, memory, tier, and the worker daemons
    of a run on several processes) — so two runs of the same configured pipeline carry the same digest, and a change
    is visible at a glance. The document has the verbs with their arguments, but of a table or a raster that was
    passed in only its place. Of the daemons it has the addresses and their order, not the threads and the memory
    that each was started with."""
    canonical: dict[str, object] = {
        "plan": document,
        "threads": threads,
        "memory": memory,
        "tier": int(tier),
    }
    # Not for a run on one process: its digest stays comparable with the reports of earlier versions.
    if daemons is not None:
        canonical["daemons"] = [f"{host}:{port}" for host, port in daemons]
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def make_run_meta(snapshot: Snapshot, *, run_id: str | None, config_digest: str) -> RunMeta:
    """Assemble a :class:`RunMeta`. ``ended_at_micros`` is the moment of the snapshot while the run is under way."""
    started_at = snapshot.started_at_micros
    return RunMeta(
        run_id=run_id or f"run-{started_at}",
        started_at_micros=started_at,
        ended_at_micros=started_at + snapshot.wall_micros,
        wall_micros=snapshot.wall_micros,
        nautilus_version=__version__,
        python_version=platform.python_version(),
        config_digest=config_digest,
        threads=snapshot.threads,
        cores=snapshot.cores,
        memory_limit_bytes=snapshot.memory_limit_bytes,
    )
