"""Telemetry value types — what the engine hands over when it is asked what it has recorded.

The engine counts in ``crates/nautilus-runtime`` and returns a plain dict whose shape ``RecorderRegistry.snapshot`` in
``_native.pyi`` documents. :func:`read_snapshot` turns it into the frozen :class:`Snapshot` that the report layer reads.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

#: A label set, normalized to a sorted tuple of ``(name, value)`` string pairs so it is hashable
#: and deterministic.
Labels = tuple[tuple[str, str], ...]


class Tier(IntEnum):
    """Telemetry recording detail level."""

    OFF = 0
    COUNTERS = 1
    COUNTERS_PLUS_EVENTS = 2
    FULL = 3


@dataclass(frozen=True, slots=True)
class HistogramData:
    """An immutable read of a histogram: per-bucket counts plus the boundaries they correspond to.
    ``boundaries`` are upper-inclusive edges: a value equal to a boundary is in that bucket."""

    boundaries: tuple[int, ...]
    buckets: tuple[int, ...]  # length == len(boundaries) + 1 (last is the overflow bucket)
    count: int
    sum: int
    min: int | None
    max: int | None


@dataclass(frozen=True, slots=True)
class EventRecord:
    """A discrete, structured event."""

    seq: int
    at_micros: int
    operator_id: str
    name: str
    fields: tuple[tuple[str, object], ...]
    #: The process that recorded it, named as the ``node`` of its rows is. ``seq`` counts per process.
    node: str = "local"

    def as_dict(self) -> dict[str, object]:
        return dict(self.fields)


@dataclass(frozen=True, slots=True)
class InstanceSnapshot:
    """A frozen point-in-time read of one instance's instruments.

    ``operator_id``, ``subtask_index`` and ``node`` together name one row of a snapshot.
    """

    operator_id: str
    op_class: str
    kind: str
    subtask_index: int
    node: str
    counters: dict[tuple[str, Labels], int] = field(default_factory=dict)
    gauges: dict[tuple[str, Labels], tuple[float, float, float]] = field(default_factory=dict)
    histograms: dict[tuple[str, Labels], HistogramData] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Everything the engine has recorded of one run up to a moment."""

    #: ``waiting`` until the run begins, ``planning``, ``running``, then ``completed``, ``failed`` or ``cancelled``.
    status: str = "waiting"
    started_at_micros: int = 0
    wall_micros: int = 0
    threads: int = 0
    cores: int = 0
    memory_limit_bytes: int = 0
    #: The names of the outputs. The label ``output`` of a metric is a place in this tuple.
    outputs: tuple[str, ...] = ()
    #: What ``nautilus.explain`` prints for the run; empty until it is planned.
    plan: str = ""
    instances: tuple[InstanceSnapshot, ...] = ()
    events: tuple[EventRecord, ...] = ()
    events_dropped: int = 0


def read_snapshot(raw: Mapping[str, Any]) -> Snapshot:
    """The dict of ``_native.RecorderRegistry.snapshot`` as a :class:`Snapshot`."""
    instances = tuple(
        InstanceSnapshot(
            **{
                **one,
                "histograms": {key: HistogramData(**h) for key, h in one["histograms"].items()},
            }
        )
        for one in raw["instances"]
    )
    events = tuple(_event(one) for one in raw["events"])
    outputs = tuple(raw["outputs"])
    return Snapshot(**{**raw, "outputs": outputs, "instances": instances, "events": events})


def _event(raw: Mapping[str, Any]) -> EventRecord:
    fields = dict(raw["fields"])
    node = str(raw["node"]) if "node" in raw else str(fields.pop("node", "local"))
    return EventRecord(
        seq=raw["seq"],
        at_micros=raw["at_micros"],
        operator_id=raw["operator_id"],
        name=raw["name"],
        fields=tuple(sorted(fields.items())),
        node=node,
    )
