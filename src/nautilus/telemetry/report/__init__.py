"""The telemetry BOUNDARY layer: aggregate per-instance snapshots into a versioned run report,
serialize it for agents, and generate the self-describing reference.

Assembling a report is a concern of whoever asks for one. The engine only ever counts.
"""

from nautilus.telemetry.report.meta import make_run_meta
from nautilus.telemetry.report.report import (
    REPORT_SCHEMA_VERSION,
    CounterPoint,
    Edge,
    EdgeStats,
    ErrorRecord,
    GaugePoint,
    HistogramPoint,
    OperatorNode,
    OperatorStats,
    OperatorSummary,
    ProcessTimes,
    RunMeta,
    RunReport,
    RunSummary,
    StageSummary,
    Topology,
    build_report,
)
from nautilus.telemetry.report.sink import BufferSink, NullSink, Sink

__all__ = [
    "REPORT_SCHEMA_VERSION",
    "CounterPoint",
    "Edge",
    "EdgeStats",
    "ErrorRecord",
    "GaugePoint",
    "HistogramPoint",
    "OperatorNode",
    "OperatorStats",
    "OperatorSummary",
    "ProcessTimes",
    "RunMeta",
    "RunReport",
    "RunSummary",
    "StageSummary",
    "Topology",
    "build_report",
    "make_run_meta",
    "Sink",
    "NullSink",
    "BufferSink",
]
