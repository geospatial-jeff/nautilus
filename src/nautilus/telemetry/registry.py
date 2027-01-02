"""What is recorded of one run: how to read it from Python, also while the run is under way.

The engine writes its own counters without a lock and lets any thread read them, so asking does not
hold up the run. No Python code takes part in counting.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from nautilus import _native
from nautilus.telemetry.model import Snapshot, Tier, read_snapshot

if TYPE_CHECKING:
    from nautilus.telemetry.report import RunReport


@dataclass(frozen=True, slots=True)
class TelemetryConfig:
    """Telemetry settings passed as ``telemetry=`` to :func:`nautilus.run`."""

    tier: Tier = Tier.COUNTERS
    #: Maximum events retained in the bounded ring buffer before older entries are dropped.
    event_log_capacity: int = 1024
    #: Optional custom run ID (auto-generated as ``run-<timestamp>`` when omitted).
    run_id: str | None = None


DEFAULT_CONFIG = TelemetryConfig()


class RecorderRegistry:
    """Thread-safe handle for live telemetry inspection and cooperative cancellation of a run.

    Pass a fresh instance as ``registry=`` to :func:`nautilus.run`. Calling :meth:`report` from another thread is
    lock-free and returns the latest metrics (worker daemon counters update roughly every 500 ms).
    """

    def __init__(self) -> None:
        self._native: _native.RecorderRegistry | None = None
        self._config = DEFAULT_CONFIG
        self._digest = ""
        self._cancelled = False

    def snapshot(self) -> Snapshot:
        """Return the raw point-in-time :class:`Snapshot` recorded so far."""
        if self._native is None:
            return Snapshot()
        return read_snapshot(self._native.snapshot())

    def report(self) -> RunReport:
        """Build a point-in-time :class:`RunReport` (check ``.status`` and :meth:`RunReport.progress`)."""
        from nautilus.telemetry.report import build_report, make_run_meta

        snapshot = self.snapshot()
        meta = make_run_meta(snapshot, run_id=self._config.run_id, config_digest=self._digest)
        return build_report(snapshot, meta=meta)

    def cancel(self) -> None:
        """Request cancellation of the associated run from another thread.

        Causes :func:`nautilus.run` to abort without committing outputs and raise ``RuntimeError``. Safe to call
        before a run starts or after it finishes.
        """
        self._cancelled = True
        if self._native is not None:
            self._native.cancel()

    def _begin(
        self,
        config: TelemetryConfig,
        document: str,
        *,
        threads: int | None,
        memory: int | None,
        daemons: Sequence[tuple[str, int]] | None = None,
    ) -> _native.RecorderRegistry:
        """For :func:`nautilus.run`: the recorder that the engine writes to."""
        if self._native is not None:
            raise ValueError("registry: this RecorderRegistry has served a run already")
        from nautilus.telemetry.report.meta import config_digest

        self._config = config
        self._digest = config_digest(
            document, threads=threads, memory=memory, tier=config.tier, daemons=daemons
        )
        # Last, because a reader on another thread takes a registry with a recorder as one that is complete.
        self._native = _native.RecorderRegistry(int(config.tier), config.event_log_capacity)
        # After the line above, as `cancel` does the two in the other order: so one of them sees what the other did.
        if self._cancelled:
            self._native.cancel()
        return self._native
