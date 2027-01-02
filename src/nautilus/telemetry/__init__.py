"""Nautilus telemetry — what a run records and how to read it.

Report aggregation lives in :mod:`nautilus.telemetry.report`. This package deliberately does NOT
import it so ``import nautilus`` stays fast.
"""

from nautilus.telemetry.model import Tier
from nautilus.telemetry.registry import DEFAULT_CONFIG, RecorderRegistry, TelemetryConfig

__all__ = [
    "DEFAULT_CONFIG",
    "RecorderRegistry",
    "TelemetryConfig",
    "Tier",
]
