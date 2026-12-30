"""What is recorded of one run: the way to read it from Python, also while the run is under way.

The engine writes its own counters without a lock and lets any thread read them, so asking does not hold up the run.
No Python code takes part in counting.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from nautilus import _native
from nautilus.telemetry.catalog import Tier
from nautilus.telemetry.model import Snapshot, read_snapshot
from nautilus.telemetry.system import SystemSampler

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
    #: Sample CPU, memory, threads and network of the process and the host (only when tier > OFF, and only with
    #: ``psutil``, which the extra ``system`` installs). Excluded from the config digest, because it changes no result.
    #: It is for the process that calls :func:`nautilus.run`: a worker daemon samples itself whenever it has
    #: ``psutil`` and the tier of the run is above OFF.
    sample_system: bool = True
    sample_interval_micros: int = 500_000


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
        self._sampler: SystemSampler | None = None
        self._config = DEFAULT_CONFIG
        self._digest = ""
        self._cancelled = False

    def snapshot(self) -> Snapshot:
        """Everything recorded up to this moment, unprocessed. The sampler's row comes after the other rows of this
        process, as the row that a worker daemon samples comes after the other rows of the daemon.
        """
        if self._native is None:
            return Snapshot()
        snapshot = read_snapshot(self._native.snapshot())
        process = self._sampler.snapshot() if self._sampler is not None else None
        if process is not None:
            rows = snapshot.instances
            # The rows of this process come first. Those of the daemons follow, if the run has any.
            own = sum(1 for row in rows if row.node == process.node)
            snapshot = replace(snapshot, instances=(*rows[:own], process, *rows[own:]))
        return snapshot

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
    ) -> tuple[_native.RecorderRegistry, SystemSampler | None]:
        """For :func:`nautilus.run`: the recorder that the engine writes to, and the sampler to start. ``daemons``
        are those of the run, for the config digest."""
        if self._native is not None:
            raise ValueError("registry: this RecorderRegistry has served a run already")
        from nautilus.telemetry.report.meta import config_digest

        self._config = config
        self._digest = config_digest(
            document, threads=threads, memory=memory, tier=config.tier, daemons=daemons
        )
        if config.tier > Tier.OFF and config.sample_system:
            self._sampler = SystemSampler(interval_micros=config.sample_interval_micros)
        # Last, because a reader on another thread takes a registry with a recorder as one that is complete.
        self._native = _native.RecorderRegistry(int(config.tier), config.event_log_capacity)
        # After the line above, as `cancel` does the two in the other order: so one of them sees what the other did.
        if self._cancelled:
            self._native.cancel()
        return self._native, self._sampler
