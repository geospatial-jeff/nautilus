"""build_report aggregates a snapshot into a versioned report; JSON is well-formed and stable; the query
helpers divide by nothing that can be zero."""

import json
import pickle
from typing import Any

import pytest

import nautilus as nt
from nautilus.telemetry.model import (
    EventRecord,
    HistogramData,
    InstanceSnapshot,
    Snapshot,
    make_labels,
    read_snapshot,
)
from nautilus.telemetry.report import (
    REPORT_SCHEMA_VERSION,
    RunReport,
    build_report,
    make_run_meta,
)


def stage(operator_id: str, kind: str, subtask_index: int = 0, **counters: int) -> InstanceSnapshot:
    named = {(name.replace("__", "."), ()): value for name, value in counters.items()}
    return InstanceSnapshot(
        operator_id, operator_id.capitalize(), kind, subtask_index, "local", named
    )


def depth(src: str, dst: str) -> tuple[str, tuple[tuple[str, str], ...]]:
    return "edge.queue_depth", make_labels({"edge_src": src, "edge_dst": dst})


def snapshot(wall_micros: int = 100, **more: Any) -> Snapshot:
    """A job whose scan has two instances, half done."""
    run = InstanceSnapshot(
        "run",
        "Run",
        "run",
        0,
        "local",
        counters={("run.splits_done", ()): 2, ("memory.wait_micros", ()): 7},
        gauges={
            ("run.splits_total", ()): (4, 4, 4),
            depth("scan", "state"): (0, 0, 9),
            depth("reader", "scan"): (1, 0, 3),
        },
    )
    written = {("output.rows_written", make_labels({"output": 0})): 30}
    instances = (
        stage("scan", "source", 0, operator__rows_in=10, runtime__step_micros=60),
        stage("scan", "source", 1, operator__rows_in=25, runtime__step_micros=80),
        stage("state", "one_input", 0, operator__rows_in=6, operator__batches_in=2),
        InstanceSnapshot("sink", "Write", "sink", 0, "local", counters=written),
        run,
        stage("store", "store", io__requests=5),
    )
    given = {"status": "running", "instances": instances, "outputs": ("collect",)} | more
    return Snapshot(started_at_micros=1_000, wall_micros=wall_micros, threads=2, **given)


def report(run_id: str | None = "run-0", **more: Any) -> RunReport:
    taken = snapshot(**more)
    return build_report(
        taken, meta=make_run_meta(taken, run_id=run_id, config_digest="0123456789abcdef")
    )


def test_build_report_and_json() -> None:
    found = report()
    assert found.schema_version == REPORT_SCHEMA_VERSION == 5
    assert found.summary.total_rows_in == 35, "cells of the input, not the rows of every stage"
    assert found.summary.total_rows_out == 30
    assert (found.summary.splits_done, found.summary.splits_total) == (2, 4)
    doc = json.loads(found.to_json())
    assert doc == found.to_dict()
    assert doc["schema_version"] == 5 and doc["catalog_version"] == 4
    assert doc["status"] == "running" and doc["events_dropped"] == 0
    assert doc["nautilus_version"] == nt.__version__
    assert doc["meta"]["ended_at_micros"] == 1_100
    assert {o["operator_id"] for o in doc["operators"]} == {
        "scan",
        "state",
        "sink",
        "run",
        "store",
    }
    # the report embeds the catalog slice for metrics that appear
    metric_names = {m["name"] for m in doc["catalog"]["metrics"]}
    assert "operator.rows_in" in metric_names and "operator.rows_out" not in metric_names


def test_stages_are_summed_in_the_order_of_the_data() -> None:
    found = report()
    assert [s.operator_id for s in found.summary.per_stage] == ["scan", "state", "sink"]
    scan = found.summary.per_stage[0]
    assert (scan.num_subtasks, scan.rows_in_total) == (2, 35)
    assert (scan.busy_micros_total, scan.busiest_micros) == (140, 80)
    assert {s.operator_id for s in found.summary.per_operator} == {"scan", "state", "sink"}


def test_topology_edges_resolve_to_nodes() -> None:
    topology = report().topology
    assert topology is not None
    assert [(n.operator_id, n.num_subtasks) for n in topology.nodes] == [
        ("scan", 2),
        ("state", 1),
        ("sink", 1),
    ]
    node_ids = {n.operator_id for n in topology.nodes}
    for e in topology.edges:
        assert e.src_operator_id in node_ids and e.dst_operator_id in node_ids


def test_deepest_queue_picks_max_depth_edge() -> None:
    found = report()
    assert [(e.src_operator_id, e.dst_operator_id) for e in found.edges] == [
        ("reader", "scan"),
        ("scan", "state"),
    ]
    edge = found.edge("scan", "state")
    assert edge is not None and (edge.batches_received_total, edge.rows_received_total) == (2, 6)
    assert found.summary.deepest_queue == ("scan->state", 9)
    assert report(instances=()).summary.deepest_queue is None


def test_totals_and_peaks_by_the_name_of_the_metric() -> None:
    found = report()
    assert found.total("operator.rows_in") == 41 and found.total("io.requests") == 5
    assert found.total("io.requests_repeated") == 0
    assert found.peak("edge.queue_depth") == 9 and found.peak("memory.paid_bytes") is None


def test_ranked_by_rejects_unknown_axis() -> None:
    assert [s.subtask_index for s in report().by_self_time()][:2] == [1, 0]
    with pytest.raises(KeyError):
        report().ranked_by("busy_micros")  # not a real OperatorSummary field


def test_progress_and_ratios() -> None:
    assert report().progress() == 0.5
    assert report(status="completed").progress() == 1.0
    assert report(instances=(), status="waiting").progress() == 0.0
    assert report().throughput_rows_per_sec() == pytest.approx(350_000)
    assert report().by_occupancy()[0] == ("scan", 0.8)
    assert report().by_rows_per_sec()[0] == ("scan", 25 / 80e-6)


def test_zero_wall_and_zero_busy_ratios_are_zero_not_nan() -> None:
    found = report(wall_micros=0)
    assert found.throughput_rows_per_sec() == 0.0
    assert {fraction for _, fraction in found.by_occupancy()} == {0.0}
    assert dict(found.by_rows_per_sec())["state"] == 0.0


def _error_event(seq: int, at_micros: int, **fields: object) -> EventRecord:
    return EventRecord(seq, at_micros, "scan", "operator.error", tuple(sorted(fields.items())))


def test_errors_are_sorted_and_missing_optionals_become_none() -> None:
    late = _error_event(
        0,
        500,
        operator_id="scan",
        op_class="Scan",
        subtask_index=3,
        phase="process",
        exc_type="ValueError",
        message="boom late",
        batch_rows=7,
        split=11,
    )
    early = _error_event(1, 100, operator_id="run", phase="plan", exc_type="OSError", message="m")
    first, second = report(events=(late, early), status="failed").errors
    assert (first.at_micros, first.exc_type, first.operator_id) == (100, "OSError", "run")
    assert first.batch_rows is None and first.split is None and first.subtask_index is None
    assert (second.subtask_index, second.batch_rows, second.split) == (3, 7, 11)
    assert (first.node, second.node) == ("local", "local")


def test_events_dropped_is_surfaced_in_report() -> None:
    found = report(events_dropped=3)
    assert found.events_dropped == 3
    assert json.loads(found.to_json())["events_dropped"] == 3
    assert "events_dropped=3" in found.to_markdown()


def test_report_json_is_byte_identical_and_its_keys_are_sorted() -> None:
    text = report().to_json()
    assert text == report().to_json()
    assert json.dumps(json.loads(text), sort_keys=True) == text


def test_run_id_defaults_to_the_time_of_the_start() -> None:
    assert report(run_id=None).run_id == "run-1000"


def test_make_labels_sorts_by_key_and_stringifies_values() -> None:
    assert make_labels({"b": 2, "a": True, "c": None}) == (
        ("a", "True"),
        ("b", "2"),
        ("c", "None"),
    )


def test_a_snapshot_is_read_from_the_plain_dict_of_the_engine() -> None:
    histogram = {"boundaries": (1, 2), "buckets": (0, 1, 0), "count": 1, "sum": 2, "min": 2, "max": 2}  # fmt: skip
    raw = {
        "status": "completed",
        "started_at_micros": 5,
        "wall_micros": 9,
        "threads": 1,
        "cores": 8,
        "memory_limit_bytes": 100,
        "outputs": ["collect"],
        "plan": "read x",
        "instances": [
            {
                "operator_id": "scan",
                "op_class": "Scan",
                "kind": "source",
                "subtask_index": 0,
                "node": "local",
                "counters": {("operator.rows_in", ()): 2},
                "gauges": {("state.bytes", ()): (1, 0, 4)},
                "histograms": {("operator.batch_rows", ()): histogram},
            }
        ],
        "events": [
            {
                "seq": 0,
                "at_micros": 6,
                "operator_id": "run",
                "name": "run.planned",
                "fields": {"splits": 1, "bytes": 2},
            }
        ],
        "events_dropped": 0,
    }
    taken = read_snapshot(raw)
    (scan,) = taken.instances
    assert scan.histograms[("operator.batch_rows", ())] == HistogramData((1, 2), (0, 1, 0), 1, 2, 2, 2)  # fmt: skip
    assert taken.events[0].fields == (("bytes", 2), ("splits", 1))
    assert taken.events[0].node == "local"
    assert pickle.loads(pickle.dumps(taken)) == taken


def test_the_process_of_an_event_is_no_field_of_it() -> None:
    # The engine names the worker daemon that recorded an event among the fields of the event.
    finished = {"seq": 4, "at_micros": 6, "operator_id": "run", "name": "split.finished"}
    raw = {
        "outputs": [],
        "instances": [],
        "events": [finished | {"fields": {"split": 1, "node": "worker-1@b"}}],
    }
    (event,) = read_snapshot(raw).events
    assert (event.node, event.fields) == ("worker-1@b", (("split", 1),))
