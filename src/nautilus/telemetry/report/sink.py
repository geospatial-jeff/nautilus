"""A Sink consumes an assembled :class:`RunReport` at the end of a run.

The engine never touches a Sink, so adding a reader of the telemetry is purely additive. To read a run while it is
under way ask a :class:`~nautilus.telemetry.RecorderRegistry` instead.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from nautilus.telemetry.report.report import RunReport


class Sink(ABC):
    """A receiver of your own for the argument ``sink`` of :func:`nautilus.run`, for example to send every report to
    your monitoring."""

    @abstractmethod
    def emit_report(self, report: RunReport) -> None:
        """Called once per run on the calling thread, after the outputs are there or the run has failed; see
        ``report.status``. What it raises, ``run`` raises, but the error of a failed run comes first.
        """


class NullSink(Sink):
    """The default: do nothing. The report is still returned in-process via ``RunResult.telemetry``."""

    def emit_report(self, report: RunReport) -> None:
        pass


class BufferSink(Sink):
    """Captures emitted reports in memory (tests / programmatic use)."""

    def __init__(self) -> None:
        self.reports: list[RunReport] = []

    def emit_report(self, report: RunReport) -> None:
        self.reports.append(report)
