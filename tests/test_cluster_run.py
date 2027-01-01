"""A run on this process and worker daemons: that it gives what the run on this process alone gives, that the daemons
do their part of it, and that it ends in every process when one of them fails or the run is stopped.

The daemons are those of ``tests/test_cluster_daemon.py``: processes of their own on this machine. How the processes
talk to each other has its tests in ``native/``; here is what a caller of ``nautilus.run`` sees.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import zarr

import nautilus as nt
import test_cluster_daemon
import test_recording
from nautilus import col
from nautilus.cluster import WorkerCrashed
from nautilus.pipelines import EXAMPLES, load_pipeline
from nautilus.telemetry.report import RunReport
from nautilus.testing import assert_same_values, from_arrays
from test_cluster_daemon import SECRET, SETTINGS, Daemons
from test_recording import SCENES, Gate

ROOT = pathlib.Path(__file__).resolve().parent.parent

daemons = test_cluster_daemon.daemons  # the fixture
gate = test_recording.gate  # the fixture

#: The processes of a run on two daemons as a report names them: this one, then the daemons in the order of the roster.
NODES = ("local", "worker-0@127.0.0.1", "worker-1@127.0.0.1")
#: Of ``rows.parquet``. With twelve row groups each of three processes has several to read.
ROWS, GROUPS, KEYS = 60_000, 12, 70
#: Of ``cells.zarr``: one chunk for each time.
TIMES, HEIGHT, WIDTH = 6, 40, 30
#: Longer than anything here takes, so that a test which waits for nothing fails and does not stand still.
PATIENCE = 30
#: All built-in pipelines but the one that reads a real scene from the network.
BUILT_IN = [name for name in EXAMPLES if name != "sentinel2-ndvi"]


@pytest.fixture(autouse=True)
def settings(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """This process has no setting of a cluster, and the built-in pipelines have a small input in ``tmp_path``."""
    for name in SETTINGS:
        monkeypatch.delenv(name, raising=False)
    scale = {"BENCH_ROWS": 8000, "BENCH_BATCH": 1000, "BENCH_KEYS": 50, "BENCH_DIR": tmp_path}
    scale |= {"GEO_DAYS": 2, "GEO_NLAT": 19, "GEO_NLON": 36, "GEO_BATCH": 500}
    for name, value in scale.items():
        monkeypatch.setenv(f"NAUTILUS_{name}", str(value))
    monkeypatch.delenv("NAUTILUS_BENCH_SKEW", raising=False)


@pytest.fixture
def rows(tmp_path: pathlib.Path) -> nt.Dataset:
    """``rows.parquet``, with values whose sums are exact in any order, so that two results can be compared for
    equality."""
    random = np.random.default_rng(7)
    key, value = random.integers(0, KEYS, ROWS), random.integers(-1000, 1000, ROWS) / 4
    table = pa.table({"key": key, "value": value})
    pq.write_table(table, tmp_path / "rows.parquet", row_group_size=ROWS // GROUPS)
    return nt.read_parquet(tmp_path / "rows.parquet")


def totals(rows: nt.Dataset) -> nt.Dataset:
    value = col("value")
    return rows.group_by("key").agg(total=value.sum(), most=value.max(), n=nt.count())


def cells_read(report: RunReport) -> dict[str, int]:
    """How many cells of the input each process of the run has decoded."""
    read = dict.fromkeys(report.nodes, 0)
    for row in report.operators:
        if row.operator_id == "scan":
            read[row.node] += sum(c.value for c in row.counters if c.name == "operator.rows_in")
    return read


def all_take_part(report: RunReport) -> bool:
    """Whether the run is under way and both daemons have sent what they recorded, which they do twice a second."""
    return report.status == "running" and report.nodes == NODES


def until(registry: nt.RecorderRegistry, holds: Callable[[RunReport], bool]) -> RunReport:
    """The first report for which this holds, of a run that is not over."""
    deadline = time.monotonic() + PATIENCE
    while not holds(report := registry.report()):
        assert report.status in ("waiting", "planning", "running"), report.to_markdown()
        assert time.monotonic() < deadline, report.to_markdown()
        time.sleep(0.01)
    return report


def once_all_take_part(
    registry: nt.RecorderRegistry, act: Callable[[], object]
) -> threading.Thread:
    """Starts a thread that calls ``act`` once every process takes part in the run of ``registry``.

    For a test that waits for the run on the main thread, where Ctrl-C arrives. The run must end in any case, so the
    thread cancels it if the processes do not get that far, and the test then fails on what it expected.
    """

    def watch() -> None:
        try:
            until(registry, all_take_part)
        except AssertionError:
            registry.cancel()
        else:
            act()

    watcher = threading.Thread(target=watch)
    watcher.start()
    return watcher


def next_run(dataset: nt.Dataset, roster: list[tuple[str, int]]) -> pa.Table:
    """The table of ``dataset``, computed with daemons whose last caller left them without a run that completed: it
    stopped the run, the run failed, or it only asked for an ``explain``.

    Such a daemon is free a moment after its caller has returned, and not before. It takes part in one run at a time,
    so until then a new run is told that the daemon is lost.
    """
    deadline = time.monotonic() + PATIENCE
    while True:
        try:
            return dataset.collect(threads=2, daemons=roster).sort_by("key")
        except WorkerCrashed as busy:
            assert time.monotonic() < deadline, busy
            time.sleep(0.05)


@pytest.mark.parametrize("name", BUILT_IN)
def test_a_built_in_pipeline_gives_what_it_gives_on_one_process(
    name: str, daemons: Daemons
) -> None:
    pipeline = load_pipeline(name)
    assert isinstance(pipeline, nt.Dataset)
    alone = pipeline.run(threads=2)
    together = pipeline.run(threads=2, daemons=daemons.roster)
    # Also for a small input, of which a daemon gets nothing to read.
    assert_same_values(together, alone)
    assert together.telemetry.status == "completed"
    assert together.telemetry.nodes == NODES
    read = cells_read(together.telemetry)
    assert sum(read.values()) == sum(cells_read(alone.telemetry).values()) > 0


def test_many_values_anywhere_are_merged_by_all_processes(
    daemons: Daemons, tmp_path: pathlib.Path
) -> None:
    """The values are too far apart for an array, and more of them than an instance of the scan holds."""
    random = np.random.default_rng(11)
    key = random.integers(0, 200_000, 600_000) * (2**40 + 1) - 2**57
    table = pa.table({"key": key, "value": random.integers(-1000, 1000, len(key)) / 4})
    pq.write_table(table, tmp_path / "wide.parquet", row_group_size=50_000)
    sums = totals(nt.read_parquet(tmp_path / "wide.parquet"))
    expected = table.group_by("key").aggregate(
        [("value", "sum"), ("value", "max"), ([], "count_all")]
    )
    expected = expected.rename_columns(["key", "total", "most", "n"]).sort_by("key")
    for roster in (None, daemons.roster):
        found = sums.collect(threads=2, daemons=roster).sort_by("key")
        assert found.equals(expected.select(found.column_names).cast(found.schema))


def test_every_process_reads_and_this_one_writes_the_outputs(
    rows: nt.Dataset, tmp_path: pathlib.Path, daemons: Daemons
) -> None:
    random = np.random.default_rng(8)
    values = random.integers(0, 500, (TIMES, HEIGHT, WIDTH)).astype("float32")
    layout: dict[str, Any] = {"dimensions": ["time", "y", "x"], "chunks": (1, HEIGHT, WIDTH)}
    cells = from_arrays(tmp_path / "cells.zarr", {"value": values}, **layout)
    means = cells.group_by("y", "x").agg(mean=col("value").mean(), n=nt.count())

    reports: dict[tuple[str, str], RunReport] = {}
    for name, roster in (("alone", None), ("together", daemons.roster)):
        folder = tmp_path / name
        folder.mkdir()
        table = [totals(rows).write_parquet(folder / "totals.parquet")]
        array = [means.write_zarr(folder / "means.zarr")]
        for kind, outputs in (("table", table), ("array", array)):
            reports[name, kind] = nt.run(outputs, threads=2, daemons=roster).telemetry

    alone, together = tmp_path / "alone", tmp_path / "together"
    written = pq.read_table(together / "totals.parquet").sort_by("key")
    assert written.num_rows == KEYS
    assert written.equals(pq.read_table(alone / "totals.parquet").sort_by("key"))
    arrays = zarr.open_group(together / "means.zarr", mode="r")
    expected = zarr.open_group(alone / "means.zarr", mode="r")
    for name in ("mean", "n"):
        np.testing.assert_array_equal(arrays[name][:], expected[name][:])
    np.testing.assert_array_equal(arrays["n"][:], np.full((HEIGHT, WIDTH), TIMES))

    for kind, cells_in_all in (("table", ROWS), ("array", values.size)):
        report = reports["together", kind]
        assert report.nodes == NODES and report.meta.threads == 6
        assert sum(cells_read(report).values()) == cells_in_all
        # A daemon sends what it has compressed to this process, which alone has the files.
        assert {row.node for row in report.operators if row.operator_id == "sink"} == {"local"}
    # Twelve row groups for three processes with two threads each: every process has some to read.
    assert all(cells_read(reports["together", "table"]).values())


def test_explain_names_the_processes_and_starts_nothing(
    rows: nt.Dataset, tmp_path: pathlib.Path, daemons: Daemons
) -> None:
    outputs = [totals(rows).write_parquet(tmp_path / "out.parquet")]
    lines = nt.explain(outputs, threads=2, daemons=daemons.roster).splitlines()
    assert any(line.startswith("run on 3 processes") for line in lines)
    for node in NODES:
        # Every process has a line with its threads, its limit and its part of the splits.
        assert any(line.strip().startswith(node) and "2 threads" in line for line in lines), node
    assert "run on " not in nt.explain(outputs, threads=2)
    assert not (tmp_path / "out.parquet").exists()
    # The daemons were only asked for their threads and their limits, and take a run.
    assert next_run(totals(rows), daemons.roster).num_rows == KEYS


def test_a_roster_that_cannot_be_one_is_refused_before_the_run(rows: nt.Dataset) -> None:
    registry = nt.RecorderRegistry()
    with pytest.raises(ValueError, match="^daemons roster is empty$"):
        rows.run(daemons=[], registry=registry)
    with pytest.raises(ValueError, match="^daemons roster is empty$"):
        nt.explain([nt.Output(rows, "collect")], daemons=[])
    pair = r"expected pairs such as \('worker-0', 9000\), not"
    wrong: list[tuple[type[Exception], str, Any]] = [
        (TypeError, f"{pair} 'worker-0:9000'", "worker-0:9000"),
        (TypeError, f"{pair} .'worker-0', '9000'.", ("worker-0", "9000")),
        (TypeError, f"{pair} .'worker-0', True.", ("worker-0", True)),
        (ValueError, "0 is no port; a port is between 1 and 65535", ("worker-0", 0)),
        (ValueError, "65536 is no port", ("worker-0", 65536)),
    ]
    for kind, message, daemon in wrong:
        with pytest.raises(kind, match=f"^daemons: {message}"):
            rows.run(daemons=[("127.0.0.1", 9000), daemon], registry=registry)
    with pytest.raises(ValueError, match="^daemons: worker-0:9000 is there twice$"):
        rows.run(daemons=[("worker-0", 9000), ("worker-0", 9000)], registry=registry)
    # Nothing was dialled and no run began: the registry is still there for one.
    assert registry.report().status == "waiting"


def test_a_daemon_reads_the_inputs_itself(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    here, there = tmp_path / "here", tmp_path / "there"
    table = pa.table({"key": [row % 7 for row in range(4000)], "value": [1.0] * 4000})
    for folder, groups in ((here, 4), (there, 2)):
        folder.mkdir()
        pq.write_table(table, folder / "rows.parquet", row_group_size=4000 // groups)
    monkeypatch.chdir(here)
    counted = nt.read_parquet("rows.parquet").count_by("key")
    expected = counted.collect(threads=2).sort_by("key")

    with Daemons(tmp_path / "logs", count=1, cwd=there) as started:
        # A relative path is a file in the working folder of each process, and here the two files differ.
        with pytest.raises(ValueError, match="worker-0@127.0.0.1.*reads other inputs"):
            counted.collect(threads=2, daemons=started.roster)
        (there / "rows.parquet").unlink()
        # What a daemon cannot do is the error that it would be in this process, with the daemon's name.
        with pytest.raises(OSError, match="worker-0@127.0.0.1"):
            next_run(counted, started.roster)
        shutil.copy(here / "rows.parquet", there)
        assert next_run(counted, started.roster).equals(expected)


def test_a_run_must_have_the_secret_of_its_daemons(
    rows: nt.Dataset, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = totals(rows).collect(threads=2).sort_by("key")
    with Daemons(tmp_path / "logs", env={"NAUTILUS_CLUSTER_SECRET": SECRET}) as started:
        monkeypatch.setenv("NAUTILUS_CLUSTER_SECRET", "another-secret-of-these-tests")
        with pytest.raises(ValueError, match="handshake|authenticat"):
            totals(rows).collect(threads=2, daemons=started.roster)
        # The daemons stay up for a run that has it, which reads it from a file here.
        (tmp_path / "secret").write_text(f"{SECRET}\n")
        monkeypatch.setenv("NAUTILUS_CLUSTER_SECRET", f"@{tmp_path / 'secret'}")
        assert next_run(totals(rows), started.roster).equals(expected)


def test_the_report_has_the_daemons_while_the_run_is_under_way(
    gate: Gate, daemons: Daemons
) -> None:
    pytest.importorskip("psutil")  # With it a daemon samples its hardware, as this process does.
    registry = nt.RecorderRegistry()
    outcome: list[object] = []

    def compute() -> None:
        try:
            outcome.append(gate.largest().run(threads=2, registry=registry, daemons=daemons.roster))
        except BaseException as error:
            outcome.append(error)

    def is_sampled(report: RunReport) -> bool:
        return all(report.operator("process", node=node) is not None for node in NODES)

    runner = threading.Thread(target=compute)
    runner.start()
    try:
        # No scene has its pixels yet, so the run stands still in all three processes.
        report = until(registry, lambda now: all_take_part(now) and is_sampled(now))
        assert not outcome and report.summary.splits_done == 0
        for node in NODES:
            assert report.operator("scan", node=node) is not None
            hardware = report.operator("process", node=node)
            assert hardware is not None and "process.rss_bytes" in {g.name for g in hardware.gauges}
        assert report.meta.threads == 6
    finally:
        gate.permits.release(1000)
        runner.join(PATIENCE)
    (result,) = outcome
    assert isinstance(result, nt.RunResult), result
    assert result.telemetry.status == "completed" and result.telemetry.nodes == NODES
    assert sum(cells_read(result.telemetry).values()) == SCENES * test_recording.SIDE**2
    # The table of the scenes went to the daemons with the plan.
    assert_same_values(result, gate.largest().run(threads=2))


def test_a_daemon_that_is_killed_fails_the_run_everywhere(
    gate: Gate, rows: nt.Dataset, tmp_path: pathlib.Path
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    registry = nt.RecorderRegistry()
    killed: list[float] = []
    started = Daemons(tmp_path / "logs")

    def kill() -> None:
        killed.append(time.monotonic())
        started.processes[1].kill()

    with started:
        watcher = once_all_take_part(registry, kill)
        outputs = [gate.largest().write_parquet(out / "largest.parquet")]
        with pytest.raises(WorkerCrashed) as crashed:
            nt.run(outputs, threads=2, registry=registry, daemons=started.roster)
        ended = time.monotonic()
        watcher.join(PATIENCE)
        assert killed and ended - killed[0] < PATIENCE / 2

        report = crashed.value.telemetry  # type: ignore[attr-defined]
        # Of the daemon that is gone the report keeps what it sent last.
        assert report.status == "failed" and report.nodes == NODES
        assert list(out.iterdir()) == []
        # The other daemon has ended its part of the run, and takes the next one.
        expected = totals(rows).collect(threads=2).sort_by("key")
        assert next_run(totals(rows), started.roster[:1]).equals(expected)
        assert started.processes[0].poll() is None


def test_stopping_a_run_stops_it_in_the_daemons_which_take_the_next_one(
    gate: Gate, rows: nt.Dataset, tmp_path: pathlib.Path
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    registry = nt.RecorderRegistry()
    stopped: list[float] = []

    def stop() -> None:
        stopped.append(time.monotonic())
        registry.cancel()

    with Daemons(tmp_path / "logs") as started:
        watcher = once_all_take_part(registry, stop)
        outputs = [gate.largest().write_parquet(out / "largest.parquet")]
        with pytest.raises(RuntimeError) as raised:
            nt.run(outputs, threads=2, registry=registry, daemons=started.roster)
        ended = time.monotonic()
        watcher.join(PATIENCE)
        assert stopped and ended - stopped[0] < PATIENCE / 2
        assert not isinstance(raised.value, WorkerCrashed)

        report = raised.value.telemetry  # type: ignore[attr-defined]
        assert report.status == "cancelled" and report.nodes == NODES
        assert list(out.iterdir()) == []
        expected = totals(rows).collect(threads=2).sort_by("key")
        assert next_run(totals(rows), started.roster).equals(expected)
        assert [process.poll() for process in started.processes] == [None, None]


def test_the_example_runs_on_two_daemons() -> None:
    environment = {name: value for name, value in os.environ.items() if name not in SETTINGS}
    done = subprocess.run(
        [sys.executable, str(ROOT / "examples/two_worker.py")],
        env=environment | {"BROWSER": "true"},
        capture_output=True,
        text=True,
        timeout=4 * PATIENCE,
    )
    assert done.returncode == 0, done.stderr
    assert "worker-0@127.0.0.1" in done.stdout and "worker-1@127.0.0.1" in done.stdout
    assert done.stdout.rstrip().endswith("the same as on this process alone: True")
