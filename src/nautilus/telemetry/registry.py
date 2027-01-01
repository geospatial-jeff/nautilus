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
    """Run-level telemetry settings, for the argument ``telemetry`` of :func:`nautilus.run`."""

    tier: Tier = Tier.COUNTERS
    #: The most events that are kept. Beyond it the oldest go, and ``RunReport.events_dropped`` counts them.
    event_log_capacity: int = 1024
    #: Names the report. ``run-`` and the time of the start if left out.
    run_id: str | None = None


DEFAULT_CONFIG = TelemetryConfig()


class RecorderRegistry:
    """Pass one as ``registry`` to :func:`nautilus.run`, and ask it from another thread how far the run is.

    ``report()`` may be called at any time, also before the run, when it says ``waiting``, and after it. Each run needs
    a registry of its own.

    Of a run with worker daemons it has what all processes recorded. Asking still waits for nobody: the figures of a
    daemon are those it sent last, up to half a second before.
    """

    def __init__(self) -> None:
        self._native: _native.RecorderRegistry | None = None
        self._config = DEFAULT_CONFIG
        self._digest = ""
        self._cancelled = False

    def snapshot(self) -> Snapshot:
        """Everything recorded up to this moment, unprocessed."""
        if self._native is None:
            return Snapshot()
        return read_snapshot(self._native.snapshot())

    def report(self) -> RunReport:
        """The report of this moment. Its ``status`` and :meth:`RunReport.progress` say how far the run is."""
        from nautilus.telemetry.report import build_report, make_run_meta

        snapshot = self.snapshot()
        meta = make_run_meta(snapshot, run_id=self._config.run_id, config_digest=self._digest)
        return build_report(snapshot, meta=meta)

    def cancel(self) -> None:
        """End the run from another thread. :func:`nautilus.run` then raises ``RuntimeError`` and leaves no output.

        It takes effect within a fraction of a second. A run that has not begun ends as soon as it does. One that is
        over, or is making its outputs visible already, is not affected.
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
