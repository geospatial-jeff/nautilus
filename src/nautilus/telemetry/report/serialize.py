"""Deterministic serialization of a :class:`RunReport` to dict and JSON."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import TYPE_CHECKING

from nautilus.telemetry.model import Labels

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from nautilus.telemetry.report.report import RunReport


def _plain(record: DataclassInstance) -> object:
    """A dataclass as JSON will have it: dicts, and lists in place of tuples."""

    def lists(value: object) -> object:
        if isinstance(value, dict):
            return {k: lists(v) for k, v in value.items()}
        return [lists(v) for v in value] if isinstance(value, list | tuple) else value

    return lists(asdict(record))


def _labels(labels: Labels) -> dict[str, str]:
    return {k: v for k, v in labels}


def report_to_dict(report: RunReport) -> dict[str, object]:
    operators = [
        {
            "operator_id": o.operator_id,
            "op_class": o.op_class,
            "kind": o.kind,
            "subtask_index": o.subtask_index,
            "node": o.node,
            "error_count": o.error_count,
            "counters": [
                {"name": p.name, "labels": _labels(p.labels), "value": p.value} for p in o.counters
            ],
            "gauges": [
                {
                    "name": g.name,
                    "labels": _labels(g.labels),
                    "last": g.last,
                    "min": g.min,
                    "max": g.max,
                }
                for g in o.gauges
            ],
            "histograms": [
                {
                    "name": h.name,
                    "labels": _labels(h.labels),
                    "boundaries": list(h.boundaries),
                    "buckets": list(h.buckets),
                    "count": h.count,
                    "sum": h.sum,
                    "min": h.min,
                    "max": h.max,
                }
                for h in o.histograms
            ],
        }
        for o in report.operators
    ]

    events = [
        {
            "seq": ev.seq,
            "at_micros": ev.at_micros,
            "operator_id": ev.operator_id,
            "name": ev.name,
            "node": ev.node,
            "fields": ev.as_dict(),
        }
        for ev in report.events
    ]

    return {
        "schema_version": report.schema_version,
        "nautilus_version": report.nautilus_version,
        "run_id": report.run_id,
        "status": report.status,
        "meta": _plain(report.meta),
        "outputs": list(report.outputs),
        "plan": report.plan,
        "topology": _plain(report.topology) if report.topology is not None else None,
        "operators": operators,
        "edges": [_plain(e) for e in report.edges],
        "events": events,
        "events_dropped": report.events_dropped,
        "errors": [_plain(e) for e in report.errors],
        "summary": _plain(report.summary),
    }


def report_to_json(report: RunReport, *, indent: int | None = None) -> str:
    return json.dumps(report_to_dict(report), sort_keys=True, indent=indent)
