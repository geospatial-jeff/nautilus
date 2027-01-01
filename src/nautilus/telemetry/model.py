"""Telemetry value types — what the engine hands over when it is asked what it has recorded.

The engine counts in ``crates/nautilus-runtime`` and gives a plain dict, whose form ``RecorderRegistry.snapshot`` in
``_native.pyi`` states. :func:`read_snapshot` turns it into the frozen, picklable :class:`Snapshot`, which the report
layer reads. The only instrument that is written from Python is the :class:`Gauge`, for the hardware figures.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

#: A label set, normalized to a sorted tuple of ``(name, value)`` string pairs so it is hashable,
#: deterministic, and picklable. Build with :func:`make_labels`.
Labels = tuple[tuple[str, str], ...]


def make_labels(values: Mapping[str, object]) -> Labels:
    """Normalize a label mapping into a sorted, stringified :data:`Labels` tuple."""
    return tuple(sorted((k, str(v)) for k, v in values.items()))


class Gauge:
    """A level that can move up and down. Tracks last/min/max so a rollup can reduce per spec."""

    __slots__ = ("last", "min", "max")

    def __init__(self, v: float) -> None:
        self.last = self.min = self.max = v

    def set(self, v: float) -> None:
        self.last = v
        self.min = min(self.min, v)
        self.max = max(self.max, v)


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
    """A discrete, structured event. ``fields`` is a sorted tuple (closed per its EventSpec)."""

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
    """A frozen, picklable point-in-time read of one instance's instruments.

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
    # The engine names the process of an event among its fields, and only for an event of a worker daemon. Here the
    # name is no field: the catalog declares the fields of an event, and where it was recorded is none of them.
    node = str(fields.pop("node", "local"))
    return EventRecord(**{**raw, "fields": tuple(sorted(fields.items())), "node": node})
