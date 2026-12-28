"""Nautilus telemetry — what a run records (catalog, model, registry) and how to ask for it.

The layer that aggregates across instances and serializes reports lives in :mod:`nautilus.telemetry.report`. This
package deliberately does NOT import it, so ``import nautilus`` never drags in report assembly.
"""

from nautilus.telemetry.catalog import (
    EVENT_SPECS,
    METRIC_SPECS,
    EventSpec,
    MetricKind,
    MetricSpec,
    Reduction,
    Stability,
    Tier,
)
from nautilus.telemetry.registry import DEFAULT_CONFIG, RecorderRegistry, TelemetryConfig

__all__ = [
    "METRIC_SPECS",
    "EVENT_SPECS",
    "MetricSpec",
    "EventSpec",
    "MetricKind",
    "Reduction",
    "Stability",
    "Tier",
    "TelemetryConfig",
    "DEFAULT_CONFIG",
    "RecorderRegistry",
]
