"""Deterministic serialization of a :class:`RunReport` to dict, JSON, and a token-budgeted markdown
digest.

The JSON is the complete machine-readable surface (sorted keys, stable shapes). A report embeds the
catalog slice for the metrics and events it actually used, plus a ``catalog_version``, so an agent can
read one report on its own — without the rest of the catalog — while the payload stays lean.
"""

from __future__ import annotations

import json
from dataclasses import asdict, fields
from typing import TYPE_CHECKING

from nautilus.telemetry.catalog import (
    EVENT_SPECS,
    METRIC_SPECS,
    EventSpec,
    MetricSpec,
)
from nautilus.telemetry.model import Labels
from nautilus.telemetry.report.report import ProcessTimes

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from nautilus.telemetry.report.report import RunReport

# v4: run.wall_micros, run.plan_micros and runtime.idle_micros, which say what the time of a process went to
# (v3: the metrics transport.*, and the entries that say what holds in a run on several processes)
CATALOG_VERSION = 4


def _plain(record: DataclassInstance) -> object:
    """A dataclass as JSON will have it: dicts, and lists in place of tuples."""

    def lists(value: object) -> object:
        if isinstance(value, dict):
            return {k: lists(v) for k, v in value.items()}
        return [lists(v) for v in value] if isinstance(value, list | tuple) else value

    return lists(asdict(record))


def _labels(labels: Labels) -> dict[str, str]:
    return {k: v for k, v in labels}


def _metric_spec_dict(spec: MetricSpec) -> dict[str, object]:
    return {
        "name": spec.name,
        "kind": str(spec.kind),
        "unit": spec.unit,
        "labels": list(spec.labels),
        "reduction": str(spec.reduction),
        "meaning": spec.meaning,
        "relates_to": list(spec.relates_to),
        "derivation": spec.derivation,
        "stability": str(spec.stability),
        "deterministic": spec.deterministic,
        "min_tier": int(spec.min_tier),
        "boundaries": list(spec.boundaries),
    }


def _event_spec_dict(spec: EventSpec) -> dict[str, object]:
    return {
        "name": spec.name,
        "fields": list(spec.fields),
        "meaning": spec.meaning,
        "stability": str(spec.stability),
        "min_tier": int(spec.min_tier),
    }


def report_to_dict(report: RunReport) -> dict[str, object]:
    present_metrics: set[str] = set()

    operators = []
    for o in report.operators:
        for p in o.counters:
            present_metrics.add(p.name)
        for g in o.gauges:
            present_metrics.add(g.name)
        for h in o.histograms:
            present_metrics.add(h.name)
        operators.append(
            {
                "operator_id": o.operator_id,
                "op_class": o.op_class,
                "kind": o.kind,
                "subtask_index": o.subtask_index,
                "node": o.node,
                "error_count": o.error_count,
                "counters": [
                    {"name": p.name, "labels": _labels(p.labels), "value": p.value}
                    for p in o.counters
                ],
                "gauges": [
                    {
                        "name": p.name,
                        "labels": _labels(p.labels),
                        "last": p.last,
                        "min": p.min,
                        "max": p.max,
                    }
                    for p in o.gauges
                ],
                "histograms": [
                    {
                        "name": p.name,
                        "labels": _labels(p.labels),
                        "boundaries": list(p.boundaries),
                        "buckets": list(p.buckets),
                        "count": p.count,
                        "sum": p.sum,
                        "min": p.min,
                        "max": p.max,
                    }
                    for p in o.histograms
                ],
            }
        )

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
    present_events = {ev.name for ev in report.events}

    out: dict[str, object] = {
        "schema_version": report.schema_version,
        "nautilus_version": report.nautilus_version,
        "run_id": report.run_id,
        "status": report.status,
        "catalog_version": CATALOG_VERSION,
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
        "catalog": {
            "metrics": [
                _metric_spec_dict(METRIC_SPECS[n])
                for n in sorted(present_metrics)
                if n in METRIC_SPECS
            ],
            "events": [
                _event_spec_dict(EVENT_SPECS[n]) for n in sorted(present_events) if n in EVENT_SPECS
            ],
        },
    }
    return out


def report_to_json(report: RunReport, *, indent: int | None = None) -> str:
    return json.dumps(report_to_dict(report), sort_keys=True, indent=indent)


#: Cap on the ranking line so it stays bounded on a wide parallel run (per-subtask entries).
_MARKDOWN_RANK_TOP = 16


def _of_node(report: RunReport, node: str, operator_id: str, name: str) -> int:
    """A figure that a process has once, in its row ``operator_id``: the counter ``name``, or the last level of the
    gauge ``name``. 0 if the process has not recorded it."""
    row = report.operator(operator_id, node=node)
    if row is None:
        return 0
    for counter in row.counters:
        if counter.name == name:
            return counter.value
    for gauge in row.gauges:
        if gauge.name == name:
            return int(gauge.last)
    return 0


def _processes(report: RunReport) -> list[str]:
    """The table of the processes, for the digest of a run on several."""
    lines = [
        "",
        "## processes",
        "| node | splits_done | splits_total | requests | bytes_read | memory_wait_us |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    for node in report.nodes:
        figures = [
            _of_node(report, node, "run", "run.splits_done"),
            _of_node(report, node, "run", "run.splits_total"),
            _of_node(report, node, "store", "io.requests"),
            _of_node(report, node, "store", "io.bytes_read"),
            _of_node(report, node, "run", "memory.wait_micros"),
        ]
        lines.append(f"| {node} | " + " | ".join(str(figure) for figure in figures) + " |")
    return lines


def _times(report: RunReport) -> list[str]:
    """The table of what the time of each process went to. The digest of a run on one process does not name it."""
    several = len(report.nodes) > 1
    columns = [f.name for f in fields(ProcessTimes)][0 if several else 1 :]
    names = [column.removesuffix("_micros") for column in columns]
    lines = [
        "",
        "## time in us — wall and plan by the clock, the rest added up over the compute threads",
        f"| {' | '.join(names)} |",
        "|" + "--:|" * len(columns),
    ]
    lines += [
        f"| {' | '.join(str(getattr(of, column)) for column in columns)} |"
        for of in report.summary.per_process
    ]
    return lines


def report_to_markdown(report: RunReport, *, token_budget: int = 4000) -> str:
    """A compact, token-bounded digest for an agent to read. It surfaces raw facts (every number here
    also appears in ``to_json()``) under axis-explicit rankings; it draws no conclusions. RunSummary,
    stages and errors are always shown in full; the per-instance table leaves out instances
    that handled nothing, and truncates to fit the budget.

    Of a run on several processes the digest names the process of every instance and error, and has one table more
    with a line per process. That table takes the place of the requests and bytes read of the whole run, which are
    sums that the JSON does not have."""
    max_chars = token_budget * 4
    m, s = report.meta, report.summary
    several = len(report.nodes) > 1

    head = [
        f"# nautilus run {report.run_id}",
        f"schema {report.schema_version} · nautilus {report.nautilus_version} · {report.status} · "
        f"wall {m.wall_micros}us · threads {m.threads} · memory limit {m.memory_limit_bytes} bytes",
    ]
    if several:
        head.append(
            f"processes: {', '.join(report.nodes)} · threads and memory limit are sums over them"
        )
    head += [
        "",
        "## summary",
        f"rows_in={s.total_rows_in} rows_out={s.total_rows_out} errors={s.total_errors}",
        f"splits_done={s.splits_done} splits_total={s.splits_total} "
        f"memory_wait_us={s.memory_wait_micros}",
    ]
    if not several:
        head.append(
            f"requests={report.total('io.requests')} bytes_read={report.total('io.bytes_read')}"
        )
    head.append(
        # Derivation hints (no numbers — the digest stays a pure projection of raw facts): the reader
        # computes these ratios from the facts above and the tables below.
        "derive: throughput = rows_in / wall · busy% = busy_us / wall"
    )
    if s.deepest_queue:
        edge, depth = s.deepest_queue
        head.append(f"deepest_queue {edge} depth={depth}")
    if report.events_dropped:
        head.append(f"events_dropped={report.events_dropped} (event log truncated)")
    if several:
        head += _processes(report)
    if report.operators:
        head += _times(report)
    if s.per_stage:
        head += [
            "",
            "## stages — in the order of the data" + (", over all processes" if several else ""),
            "| stage | instances | rows_in | rows_out | busy_us | busiest instance us | errors |",
            "|---|--:|--:|--:|--:|--:|--:|",
        ]
        head += [
            f"| {of.operator_id} | {of.num_subtasks} | {of.rows_in_total} | {of.rows_out_total} | "
            f"{of.busy_micros_total} | {of.busiest_micros} | {of.error_count} |"
            for of in s.per_stage
        ]

    errors: list[str] = []
    if report.errors:
        errors.append("")
        errors.append("## errors")
        for e in report.errors:  # errors are never dropped
            where = f"{e.node} {e.operator_id}" if several else e.operator_id
            errors.append(f"- {where} {e.phase} {e.exc_type}: {e.message}")

    # The ranking is bounded to a fixed number of entries so it cannot grow without limit on
    # a wide parallel run (per_operator has one entry per subtask), and is then charged against the
    # budget like the rest of the always-shown sections — so the final digest actually honors token_budget.
    ranked = [s for s in report.by_io_wait() if s.io_wait_micros_total]
    top = ranked[:_MARKDOWN_RANK_TOP]
    order = ", ".join(
        (f"{r.node}/" if several else "") + f"{r.operator_id}#{r.subtask_index}" for r in top
    )
    if len(ranked) > _MARKDOWN_RANK_TOP:
        order += ", …"
    tail = [
        "",
        f"rankings · by io-wait: {order or 'none waited'}",
        "",
        "full data: result.telemetry.to_json()",
    ]

    table_header = [
        "",
        "## operators — by self-time (runtime.step_micros)",
        ("| node " if several else "")
        + "| operator | subtask | rows_in | rows_out | busy_us | cpu_us | io_wait_us | errors |",
        ("|---" if several else "") + "|---|--:|--:|--:|--:|--:|--:|--:|",
    ]
    # head/errors/table-header/tail are always shown; budget only the per-operator rows against what
    # remains. Track a running char count instead of re-joining the table each iteration (was O(n^2)).
    rows: list[str] = []
    used = len("\n".join(head + errors + table_header + tail)) + 40  # +margin for joins
    truncated = False
    for stat in report.by_self_time():
        if not (stat.busy_micros_total or stat.rows_in_total or stat.error_count):
            continue
        row = (
            (f"| {stat.node} " if several else "")
            + f"| {stat.operator_id} | {stat.subtask_index} | {stat.rows_in_total} | "
            f"{stat.rows_out_total} | {stat.busy_micros_total} | {stat.cpu_micros_total} | "
            f"{stat.io_wait_micros_total} | {stat.error_count} |"
        )
        if used + len(row) + 1 > max_chars:
            truncated = True
            break
        rows.append(row)
        used += len(row) + 1
    if truncated:
        rows.append("… more operators omitted; see to_json()")

    return "\n".join(head + errors + table_header + rows + tail)
