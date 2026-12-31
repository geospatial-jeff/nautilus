"""The report of a run on several processes: the rows of each process stay apart, the stages are summed over all of
them, and a run on two worker daemons reports what every process recorded."""

import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import nautilus as nt
from nautilus import RecorderRegistry, TelemetryConfig, Tier, col
from nautilus.cluster import WorkerCrashed
from nautilus.telemetry import METRIC_SPECS, MetricKind
from nautilus.telemetry.model import EventRecord, InstanceSnapshot, Labels, Snapshot, make_labels
from nautilus.telemetry.report import RunReport, build_report, make_run_meta
from nautilus.telemetry.report.meta import config_digest
from test_telemetry_runtime import check_against_the_catalog, damage

FULL = TelemetryConfig(tier=Tier.FULL)
WORKER = "worker-0@a"
#: How long a daemon may take to start and to end, and a run on daemons to be over.
PATIENCE = 60.0
#: Read by a run with daemons and by a daemon. The tests run without them, on this machine alone.
SETTINGS = (
    "NAUTILUS_CLUSTER_SECRET",
    "NAUTILUS_CLUSTER_TLS_CERT",
    "NAUTILUS_CLUSTER_TLS_KEY",
    "NAUTILUS_CLUSTER_TLS_CA",
)

#: A gauge of a row: its name and labels, and its last, lowest and highest level.
Level = tuple[tuple[str, Labels], tuple[float, float, float]]


def row(
    node: str, operator_id: str, kind: str, at: int = 0, *levels: Level, **counters: int
) -> InstanceSnapshot:
    named = {(name.replace("__", "."), ()): value for name, value in counters.items()}
    op_class = operator_id.capitalize()
    return InstanceSnapshot(operator_id, op_class, kind, at, node, named, dict(levels))


def depth(src: str, dst: str, most: int) -> Level:
    return ("edge.queue_depth", make_labels({"edge_src": src, "edge_dst": dst})), (0, 0, most)


def splits(total: int) -> Level:
    return ("run.splits_total", ()), (total, total, total)


def local_rows(*queues: Level) -> list[InstanceSnapshot]:
    """The calling process: it has the sink and merges nothing."""
    levels = (splits(2), depth("reader", "scan", 1), depth("scan", "state", 2), *queues)
    return [
        row("local", "scan", "source", operator__rows_in=10, runtime__step_micros=5),
        row("local", "state", "one_input", operator__rows_in=4),
        row("local", "encode", "one_input", operator__rows_in=3, operator__batches_in=2),
        row("local", "sink", "sink", operator__rows_in=3),
        row("local", "run", "run", 0, *levels, run__splits_done=2, memory__wait_micros=7),
        row("local", "store", "store", io__requests=5, io__bytes_read=100),
    ]


def worker_rows(*queues: Level) -> list[InstanceSnapshot]:
    """A worker daemon with two threads and no sink."""
    levels = (splits(3), depth("reader", "scan", 4), depth("scan", "state", 1), *queues)
    return [
        row(WORKER, "scan", "source", 0, operator__rows_in=20, runtime__step_micros=9),
        row(WORKER, "scan", "source", 1, operator__rows_in=30, runtime__step_micros=8),
        row(WORKER, "state", "one_input", operator__rows_in=6),
        row(WORKER, "encode", "one_input", operator__rows_in=2, operator__batches_in=1),
        row(WORKER, "run", "run", 0, *levels, run__splits_done=3, memory__wait_micros=11),
        row(WORKER, "store", "store", io__requests=6, io__bytes_read=250),
    ]


def report_of(instances: list[InstanceSnapshot], **more: Any) -> RunReport:
    given: dict[str, Any] = {"status": "completed", "instances": tuple(instances)} | more
    taken = Snapshot(started_at_micros=1_000, wall_micros=100, threads=3, **given)
    meta = make_run_meta(taken, run_id="run-0", config_digest="0123456789abcdef")
    return build_report(taken, meta=meta)


def merged(**more: Any) -> RunReport:
    """A run on two processes of which only the worker merges groups."""
    local = local_rows(depth("merge", "encode", 1), depth("encode", "sink", 1))
    worker = worker_rows(depth("state", "merge", 3), depth("merge", "encode", 5))
    worker.insert(3, row(WORKER, "merge", "one_input", operator__rows_in=2))
    return report_of(local + worker, **more)


def test_the_stages_of_several_processes_are_in_the_order_of_the_data() -> None:
    found = merged()
    assert found.nodes == ("local", WORKER)
    # The calling process has no merge stage and comes first; the worker has no sink.
    stages = found.summary.per_stage
    assert [s.operator_id for s in stages] == ["scan", "state", "merge", "encode", "sink"]
    assert [s.num_subtasks for s in stages] == [3, 2, 1, 2, 1]
    scan = stages[0]
    assert (scan.rows_in_total, scan.busy_micros_total, scan.busiest_micros) == (60, 22, 9)
    assert found.topology is not None
    assert [(n.operator_id, n.num_subtasks) for n in found.topology.nodes] == [
        ("scan", 3),
        ("state", 2),
        ("merge", 1),
        ("encode", 2),
        ("sink", 1),
    ]
    assert len(found.summary.per_operator) == 9 and len(found.operators) == 13
    assert (found.summary.splits_done, found.summary.splits_total) == (5, 5)
    assert (found.summary.total_rows_in, found.summary.memory_wait_micros) == (60, 18)


def test_a_first_stage_that_only_a_later_process_has_is_put_in_front() -> None:
    worker = worker_rows()
    worker.insert(0, row(WORKER, "fetch", "source"))
    found = report_of(local_rows() + worker)
    assert [s.operator_id for s in found.summary.per_stage] == [
        "fetch",
        "scan",
        "state",
        "encode",
        "sink",
    ]


def test_one_edge_stands_for_the_queues_of_all_processes() -> None:
    found = merged()
    assert [(e.src_operator_id, e.dst_operator_id) for e in found.edges] == [
        ("reader", "scan"),
        ("scan", "state"),
        ("state", "merge"),
        ("merge", "encode"),
        ("encode", "sink"),
    ]
    # The deepest queue of one process, and what the stage received in all of them.
    assert [e.max_queue_depth for e in found.edges] == [4, 2, 3, 5, 1]
    encode = found.edge("merge", "encode")
    assert encode is not None
    assert (encode.batches_received_total, encode.rows_received_total) == (3, 5)
    assert found.summary.deepest_queue == ("merge->encode", 5)


def test_the_queue_behind_a_stage_without_instances_names_the_stage_before() -> None:
    # No group has splits in both processes, so neither has an instance of the merge stage. Each still names it.
    local = local_rows(depth("merge", "encode", 1), depth("encode", "sink", 1))
    found = report_of(local + worker_rows(depth("merge", "encode", 5)))
    assert [s.operator_id for s in found.summary.per_stage] == ["scan", "state", "encode", "sink"]
    assert [(e.src_operator_id, e.dst_operator_id, e.max_queue_depth) for e in found.edges] == [
        ("reader", "scan", 4),
        ("scan", "state", 2),
        ("state", "encode", 5),
        ("encode", "sink", 1),
    ]


def test_a_queue_before_a_stage_without_instances_is_left_out() -> None:
    found = report_of(local_rows(depth("state", "merge", 2), depth("merge", "encode", 1)))
    assert [(e.src_operator_id, e.dst_operator_id) for e in found.edges] == [
        ("reader", "scan"),
        ("scan", "state"),
        ("state", "encode"),
    ]


def test_a_row_is_found_by_its_process() -> None:
    found = merged()
    first, of_worker = found.operator("run"), found.operator("run", node=WORKER)
    assert first is not None and of_worker is not None
    assert (first.node, of_worker.node) == ("local", WORKER)
    second = found.operator("scan", 1)
    assert second is not None and second.node == WORKER, "the calling process has one scan"
    assert found.operator("scan", 1, "local") is None
    assert found.operator("merge", node="local") is None
    assert found.operator("sink", node=WORKER) is None
    assert found.operator("run", node="worker-9@z") is None
    assert found.total("io.requests") == 11 and found.peak("edge.queue_depth") == 5


def _failure(node: str, seq: int, at_micros: int, message: str) -> EventRecord:
    fields = {"operator_id": "run", "phase": "runtime", "exc_type": "ValueError"}
    fields["message"] = message
    return EventRecord(seq, at_micros, "run", "operator.error", tuple(sorted(fields.items())), node)


def test_events_and_errors_name_their_process() -> None:
    told = _failure("local", 3, 520, f"{WORKER}: no such column")
    happened = _failure(WORKER, 3, 500, "no such column")
    found = merged(events=(told, happened), status="failed")
    # By the time, and two processes may have counted to the same number.
    assert [(e.node, e.seq) for e in found.events] == [(WORKER, 3), ("local", 3)]
    assert [(e.node, e.message) for e in found.errors] == [
        (WORKER, "no such column"),
        ("local", f"{WORKER}: no such column"),
    ]
    doc = json.loads(found.to_json())
    assert [e["node"] for e in doc["events"]] == [WORKER, "local"]
    assert [e["node"] for e in doc["errors"]] == [WORKER, "local"]
    assert "node" not in doc["events"][0]["fields"]
    text = found.to_markdown()
    assert f"- {WORKER} run runtime ValueError: no such column\n" in text
    assert f"- local run runtime ValueError: {WORKER}: no such column\n" in text


def test_the_digest_of_several_processes_names_each() -> None:
    found = merged()
    text = found.to_markdown()
    assert f"processes: local, {WORKER} · threads and memory limit are sums over them" in text
    table = [
        "## processes",
        "| node | splits_done | splits_total | requests | bytes_read | memory_wait_us |",
        "|---|--:|--:|--:|--:|--:|",
        "| local | 2 | 2 | 5 | 100 | 7 |",
        f"| {WORKER} | 3 | 3 | 6 | 250 | 11 |",
    ]
    assert "\n".join(table) in text
    assert "| node | wall | plan_store |" in text and "\n| local | 0 | 0 | 0 | 0 | 5 | 0 |" in text
    assert "requests=" not in text, "a sum over the processes, which the JSON does not have"
    assert "## stages — in the order of the data, over all processes" in text
    assert "| scan | 3 | 60 | 0 | 22 | 9 | 0 |" in text
    assert "| node | operator | subtask |" in text
    assert f"| {WORKER} | scan | 0 | 20 | 0 | 9 | 0 | 0 | 0 |" in text
    assert "| local | scan | 0 | 10 | 0 | 5 | 0 | 0 | 0 |" in text
    data = found.to_json()
    for number in set(re.findall(r"\d+", text)):
        assert number in data, f"number {number!r} in markdown is not present in the JSON report"


def test_the_digest_of_one_process_names_no_process() -> None:
    text = report_of(local_rows()).to_markdown()
    assert "processes" not in text and "| node |" not in text
    assert "requests=5 bytes_read=100" in text
    assert "| operator | subtask |" in text and "| scan | 0 | 10 | 0 | 5 | 0 | 0 | 0 |" in text


def test_the_daemons_of_a_run_are_part_of_what_was_asked_for() -> None:
    def digest(daemons: list[tuple[str, int]] | None) -> str:
        return config_digest("plan", threads=2, memory=None, tier=Tier.COUNTERS, daemons=daemons)

    alone = config_digest("plan", threads=2, memory=None, tier=Tier.COUNTERS)
    two, swapped = digest([("a", 9000), ("b", 9000)]), digest([("b", 9000), ("a", 9000)])
    assert digest(None) == alone and len({alone, two, swapped, digest([("a", 9000)])}) == 4
    assert two == digest([("a", 9000), ("b", 9000)])


# --- A run on two worker daemons ----------------------------------------------------------------------------------

#: A daemon on this machine with two threads. It writes the port that the system gave it to the file named as its
#: argument: beside it first and then renamed, so that nobody reads half a number.
_DAEMON = """
import os, sys
from nautilus.cluster import run_daemon

def bound(port):
    with open(sys.argv[1] + ".part", "w") as file:
        file.write(str(port))
    os.replace(sys.argv[1] + ".part", sys.argv[1])

run_daemon("127.0.0.1", 0, "127.0.0.1", "127.0.0.1", threads=2, on_bound=bound)
"""


def _port(process: subprocess.Popen[bytes], file: pathlib.Path, log: pathlib.Path) -> int:
    deadline = time.monotonic() + PATIENCE
    while not file.exists():
        if process.poll() is not None or time.monotonic() > deadline:
            pytest.fail(f"a worker daemon did not start: {log.read_text()}")
        time.sleep(0.05)
    return int(file.read_text())


@pytest.fixture(scope="module")
def daemons(tmp_path_factory: pytest.TempPathFactory) -> Iterator[list[tuple[str, int]]]:
    """Two worker daemons on this machine, which serve one run after the other until the module is done."""
    folder = tmp_path_factory.mktemp("daemons")
    # No browser, whatever a daemon may come to load.
    settings = {k: v for k, v in os.environ.items() if k not in SETTINGS} | {"BROWSER": "true"}
    started: list[subprocess.Popen[bytes]] = []
    try:
        ports = []
        for at in range(2):
            file, log = folder / f"port-{at}", folder / f"daemon-{at}.log"
            with log.open("wb") as output:
                command = [sys.executable, "-c", _DAEMON, str(file)]
                process = subprocess.Popen(
                    command, env=settings, stdin=subprocess.DEVNULL, stdout=output, stderr=output
                )
            started.append(process)
            ports.append(_port(process, file, log))
        yield [("127.0.0.1", port) for port in ports]
    finally:
        for process in started:
            process.kill()
        for process in started:
            process.wait(PATIENCE)


@pytest.fixture(autouse=True)
def on_this_machine_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in SETTINGS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def source(tmp_path: pathlib.Path) -> str:
    """Twelve splits, so that each of three processes reads some. The keys are in no order, so the state of
    :func:`totals` closes at the last split of each process, and one of them merges the three parts.
    """
    random = np.random.default_rng(1)
    value = random.integers(-1000, 1000, 120_000) / 4
    table = pa.table({"value": value, "key": random.integers(0, 40, 120_000)})
    path = tmp_path / "input.parquet"
    pq.write_table(table, path, row_group_size=10_000)
    return str(path)


def totals(source: str) -> nt.Dataset:
    kept = nt.read_parquet(source).filter(col("value") > 0)
    return kept.group_by("key").agg(total=col("value").sum())


def on_daemons(dataset: nt.Dataset, daemons: list[tuple[str, int]], **how: Any) -> nt.RunResult:
    """``dataset.run`` on the daemons with two threads here.

    A run that is not over in time is ended, so that a process that waits for another one for ever fails its test and
    not the whole session. A daemon that is still ending its part of a run that failed is waited for: it takes part
    in one run at a time, and until it is free a new run is told that the daemon is lost.
    """
    deadline = time.monotonic() + PATIENCE
    while True:
        registry = RecorderRegistry()
        timer = threading.Timer(PATIENCE, registry.cancel)
        timer.start()
        try:
            return dataset.run(threads=2, daemons=daemons, registry=registry, **how)
        except WorkerCrashed as busy:
            assert time.monotonic() < deadline, busy
            time.sleep(0.05)
        finally:
            timer.cancel()


def of_process(report: RunReport, operator_id: str, node: str) -> Any:
    found = report.operator(operator_id, node=node)
    assert found is not None, (node, operator_id)
    return found


def test_a_run_on_daemons_reports_every_process(
    source: str, daemons: list[tuple[str, int]]
) -> None:
    expected = totals(source).collect().sort_by("key")
    result = on_daemons(totals(source), daemons, telemetry=FULL)
    assert result.to_table().sort_by("key").equals(expected)
    report = result.telemetry
    workers = ("worker-0@127.0.0.1", "worker-1@127.0.0.1")
    assert report.status == "completed" and report.nodes == ("local", *workers)

    # The rows of a process stand together, its hardware row last.
    nodes = [o.node for o in report.operators]
    assert nodes == sorted(nodes, key=report.nodes.index)
    for node in report.nodes:
        for name in ("scan", "state", "encode", "run", "store", "transport", "process"):
            of_process(report, name, node)
        last = [o for o in report.operators if o.node == node][-1]
        assert (last.operator_id, last.kind) == ("process", "process")
    assert report.operator("sink", node="local") is not None
    for worker in workers:
        assert report.operator("sink", node=worker) is None
        assert of_process(report, "encode", worker).kind == "one_input", "it writes nothing"

    summary = report.summary
    stages = [s.operator_id for s in summary.per_stage]
    assert stages == ["scan", "state", "merge", "encode", "sink"]
    assert (summary.splits_done, summary.splits_total) == (12, 12) and report.progress() == 1.0
    assert summary.total_rows_in == 120_000 and summary.total_rows_out == expected.num_rows
    assert summary.total_errors == 0 and report.errors == ()
    # Two threads here and two in each daemon.
    assert report.meta.threads == 6 and summary.per_stage[0].num_subtasks == 6
    for node in report.nodes:
        counted = {p.name: p.value for p in of_process(report, "run", node).counters}
        assert counted["run.splits_done"] > 0, f"{node} read nothing"
    edges = [(e.src_operator_id, e.dst_operator_id) for e in report.edges]
    assert edges == [
        ("reader", "scan"),
        ("scan", "state"),
        ("state", "merge"),
        ("merge", "encode"),
        ("encode", "sink"),
    ]

    names = check_against_the_catalog(report)
    assert {name for name in METRIC_SPECS if name.startswith("transport.")} <= names

    def by_peer(node: str, name: str) -> dict[str, int]:
        counters = of_process(report, "transport", node).counters
        return {dict(p.labels)["peer"]: p.value for p in counters if p.name == name}

    # Every worker sent something to the calling process, which names the worker as it names its rows.
    received = by_peer("local", "transport.bytes_received")
    assert set(received) == set(workers) and all(count > 0 for count in received.values())
    for worker in workers:
        assert by_peer(worker, "transport.bytes_sent").get("local", 0) > 0, worker

    assert {ev.node for ev in report.events} == set(report.nodes)
    assert list(report.events) == sorted(report.events, key=lambda ev: (ev.at_micros, ev.seq))
    # The events that only a run on several processes has.
    recorded = {(ev.node, ev.name) for ev in report.events}
    assert {("local", name) for name in ("run.connected", "run.ready", "run.closed")} <= recorded
    assert {(worker, "run.connected") for worker in workers} <= recorded
    doc = json.loads(report.to_json())
    assert doc["schema_version"] == 5 and {o["node"] for o in doc["operators"]} == set(report.nodes)
    text = report.to_markdown()
    assert "## processes" in text and f"| {workers[1]} | scan | " in text


def test_counts_that_are_called_deterministic_are_on_daemons_too(
    source: str, daemons: list[tuple[str, int]]
) -> None:
    def counted() -> dict[str, float]:
        report = on_daemons(totals(source), daemons).telemetry
        return {
            name: report.total(name) if spec.kind is MetricKind.COUNTER else report.peak(name) or 0
            for name, spec in METRIC_SPECS.items()
            if spec.deterministic
        }

    first = counted()
    assert first == counted()
    # A group that is merged counts where each part of it closes and where it is merged.
    alone = totals(source).run(threads=2).telemetry
    assert first["output.groups_closed"] > alone.total("output.groups_closed")
    assert first["run.splits_done"] == alone.total("run.splits_done") == 12
    assert first["output.rows_kept"] == alone.total("output.rows_kept")


def test_nothing_is_recorded_on_daemons_when_recording_is_off(
    source: str, daemons: list[tuple[str, int]]
) -> None:
    result = on_daemons(totals(source), daemons, telemetry=TelemetryConfig(tier=Tier.OFF))
    assert result.to_table().sort_by("key").equals(totals(source).collect().sort_by("key"))
    report = result.telemetry
    assert (report.operators, report.events, report.topology) == ((), (), None)


def test_an_error_on_daemons_is_reported_by_the_processes_it_ended(
    source: str, daemons: list[tuple[str, int]]
) -> None:
    damage(source)
    with pytest.raises(ValueError, match="input.parquet") as caught:
        on_daemons(totals(source), daemons, telemetry=FULL)
    report = caught.value.telemetry  # type: ignore[attr-defined]
    check_against_the_catalog(report)
    assert report.status == "failed" and report.summary.total_errors >= 1
    # The calling process has the error: its own, or the one that a worker told it. Of a worker the report has what
    # the worker sent last, which may be from before the error.
    assert "local" in {error.node for error in report.errors}
    assert {error.node for error in report.errors} <= set(report.nodes)
    assert {error.exc_type for error in report.errors} == {"ValueError"}
