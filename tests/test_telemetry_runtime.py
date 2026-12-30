"""Every run ships a telemetry report end-to-end, which agrees with the data and describes itself from the catalog."""

import json
import os
import pathlib
import signal
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
import rasterio

import nautilus as nt
from nautilus import RecorderRegistry, TelemetryConfig, Tier, col
from nautilus.telemetry import EVENT_SPECS, METRIC_SPECS, MetricKind
from nautilus.telemetry.report import BufferSink, NullSink, RunReport, Sink

FULL = TelemetryConfig(tier=Tier.FULL)


@pytest.fixture
def table() -> pa.Table:
    random = np.random.default_rng(1)
    value = random.integers(-1000, 1000, 100_000) / 4
    return pa.table({"value": value, "key": random.integers(-5, 300, 100_000)})


@pytest.fixture
def source(tmp_path: pathlib.Path, table: pa.Table) -> str:
    path = tmp_path / "input.parquet"
    pq.write_table(table, path, row_group_size=20_000)
    return str(path)


def totals(source: str) -> nt.Dataset:
    kept = nt.read_parquet(source).filter(col("value") > 0)
    return kept.group_by("key").agg(total=col("value").sum())


def damage(path: str) -> None:
    """The footer stays, so the plan is made and the scan fails."""
    file = pathlib.Path(path)
    content = file.read_bytes()
    footer = int.from_bytes(content[-8:-4], "little") + 8
    file.write_bytes(b"PAR1" + b"\xff" * (len(content) - footer - 4) + content[-footer:])


def check_against_the_catalog(report: RunReport) -> set[str]:
    """That every metric and event is declared, with this kind, these labels and these fields. Returns the names."""
    names = set()
    for o in report.operators:
        kinds = {
            MetricKind.COUNTER: o.counters,
            MetricKind.GAUGE: o.gauges,
            MetricKind.HISTOGRAM: o.histograms,
        }
        for kind, points in kinds.items():
            for p in points:
                assert p.name in METRIC_SPECS, f"{p.name} is not declared"
                spec = METRIC_SPECS[p.name]
                assert spec.kind is kind, p.name
                assert {k for k, _ in p.labels} == set(spec.labels), p.name
                assert spec.min_tier <= Tier.FULL
                names.add(p.name)
        for h in o.histograms:
            assert h.boundaries == METRIC_SPECS[h.name].boundaries, h.name
            assert len(h.buckets) == len(h.boundaries) + 1 and sum(h.buckets) == h.count
    for ev in report.events:
        assert ev.name in EVENT_SPECS, f"{ev.name} is not declared"
        assert {k for k, _ in ev.fields} <= set(EVENT_SPECS[ev.name].fields), ev
    return names


def test_run_returns_result_with_telemetry_and_batches(source: str) -> None:
    result = totals(source).run()
    assert isinstance(result, nt.RunResult)
    # iterates and indexes over the emitted batches
    assert len(result) >= 1 and result[0] is result.batches[0]
    assert sum(batch.num_rows for batch in result) == result.to_table().num_rows
    assert set(result.to_pydict()) == {"key", "total"}
    assert result.to_table().sort_by("key").equals(totals(source).collect().sort_by("key"))
    assert result.telemetry.status == "completed" and result.telemetry.errors == ()
    with pytest.raises(TypeError, match="slicing"):
        result[0:1]  # type: ignore[index]


def test_a_collected_dataset_without_rows_keeps_its_columns(source: str) -> None:
    none = nt.read_parquet(source).filter(col("value") > 1e9)
    result = none.group_by("key").agg(total=col("value").sum()).run()
    assert result.to_table().column_names == ["key", "total"]
    assert result.to_table().num_rows == 0


def test_the_report_agrees_with_the_data(
    source: str, table: pa.Table, tmp_path: pathlib.Path
) -> None:
    out = tmp_path / "out.parquet"
    result = nt.run([totals(source).write_parquet(out)], threads=3, telemetry=FULL)
    assert len(result) == 0 and result.to_table().num_columns == 0
    report, written = result.telemetry, pq.read_table(out)

    kept = pc.sum(pc.greater(table["value"], 0)).as_py()
    assert report.summary.total_rows_in == table.num_rows
    assert report.summary.total_rows_out == written.num_rows
    assert report.total("output.rows_kept") == kept
    assert report.total("output.bytes_written") == out.stat().st_size
    assert report.total("io.bytes_read") > 0 and report.total("io.requests") == 0
    assert (report.summary.splits_done, report.summary.splits_total) == (5, 5)
    assert report.outputs == (str(out),)
    # What one stage sends the next receives.
    stages = report.summary.per_stage
    assert [s.operator_id for s in stages] == ["scan", "state", "encode", "sink"]
    for before, after in zip(stages, stages[1:], strict=False):
        assert before.rows_out_total == after.rows_in_total
    assert stages[0].num_subtasks == 3
    assert (report.meta.threads, report.peak("memory.unreturned_bytes")) == (3, 0)
    assert 0 < stages[0].busiest_micros <= report.meta.wall_micros
    assert report.meta.ended_at_micros - report.meta.started_at_micros == report.meta.wall_micros
    assert "sum of value" in report.plan


def test_a_report_describes_itself(source: str) -> None:
    report = totals(source).run(telemetry=FULL).telemetry
    names = check_against_the_catalog(report)
    doc = json.loads(report.to_json())
    assert {m["name"] for m in doc["catalog"]["metrics"]} == names
    assert {e["name"] for e in doc["catalog"]["events"]} == {e.name for e in report.events}


def test_everything_in_the_catalog_is_recorded_by_some_run(
    source: str, served: str, tmp_path: pathlib.Path
) -> None:
    _Files.failures = 1
    _Files.open.set()
    written = nt.run([totals(source).write_parquet(tmp_path / "out.parquet")], telemetry=FULL)
    fetched = pixels(served).run(telemetry=FULL)
    damage(source)
    with pytest.raises(ValueError) as caught:
        totals(source).run(telemetry=FULL)
    reports = [written.telemetry, fetched.telemetry, caught.value.telemetry]  # type: ignore[attr-defined]
    missing = set(METRIC_SPECS) - set().union(*map(check_against_the_catalog, reports))
    # What the processes of a run send each other needs a run on several; test_telemetry_several.py has one.
    missing -= {name for name in METRIC_SPECS if name.startswith("transport.")}
    assert missing <= {"host.cpu_percent"}, "macOS has a new figure only about once a second"
    events = {ev.name for report in reports for ev in report.events}
    # The first needs a run that is too large for a test; the second has a test of its own.
    assert events == set(EVENT_SPECS) - {"memory.waited", "run.cancelled"}


def test_step_micros_covers_payloads_and_advances(source: str) -> None:
    report = totals(source).run().telemetry
    for o in report.operators:
        step = next((p.value for p in o.counters if p.name == "runtime.step_micros"), None)
        if step is None:
            continue
        timed = [h for h in o.histograms if h.name.endswith("_micros")]
        # step accumulates in nanoseconds, so it exceeds the truncated sums by at most a microsecond per call.
        assert sum(h.sum for h in timed) <= step + 1
        assert step <= sum(h.sum + h.count for h in timed) + 1


def test_state_and_groups_are_visible(source: str) -> None:
    report = totals(source).run().telemetry
    assert (report.peak("state.stage_bytes") or 0) > 0 and report.peak("state.groups_open") == 1
    assert report.peak("output.groups_total") == report.total("output.groups_closed") == 1


def test_counts_that_are_called_deterministic_are(source: str) -> None:
    def counted(threads: int) -> dict[str, float]:
        report = totals(source).run(threads=threads).telemetry
        return {
            name: report.total(name) if spec.kind is MetricKind.COUNTER else report.peak(name) or 0
            for name, spec in METRIC_SPECS.items()
            if spec.deterministic
        }

    assert counted(1) == counted(4)


def test_each_level_has_what_it_promises(source: str) -> None:
    expected = totals(source).collect().sort_by("key")
    for tier in Tier:
        result = totals(source).run(telemetry=TelemetryConfig(tier=tier))
        assert result.to_table().sort_by("key").equals(expected)
        report = result.telemetry
        assert report.status == "completed" and report.meta.wall_micros > 0
        if tier is Tier.OFF:
            assert (report.operators, report.events, report.topology) == ((), (), None)
            assert report.summary.total_rows_in == 0  # nothing recorded
            assert "## summary" in report.to_markdown()
            continue
        names = check_against_the_catalog(report)
        assert names <= {name for name, spec in METRIC_SPECS.items() if spec.min_tier <= tier}
        assert ("operator.bytes_in" in names) == (tier is Tier.FULL)
        events = {ev.name for ev in report.events}
        assert events <= {name for name, spec in EVENT_SPECS.items() if spec.min_tier <= tier}
        assert {"run.planned", "output.committed"} <= events
        assert ("group.closed" in events) == (tier >= Tier.COUNTERS_PLUS_EVENTS)
        assert ("split.finished" in events) == (tier is Tier.FULL)


def test_the_event_log_drops_the_oldest_and_counts_them(source: str) -> None:
    config = TelemetryConfig(tier=Tier.FULL, event_log_capacity=2)
    report = totals(source).run(telemetry=config).telemetry
    assert len(report.events) == 2 and report.events_dropped >= 5
    assert report.events[-1].name == "output.committed"


def test_a_sink_receives_the_report_of_every_run(source: str) -> None:
    sink = BufferSink()
    totals(source).collect(sink=sink)
    totals(source).run(sink=NullSink())
    damage(source)
    with pytest.raises(ValueError):
        totals(source).collect(sink=sink)
    assert [report.status for report in sink.reports] == ["completed", "failed"]


def test_the_error_of_a_failed_run_has_its_report(source: str) -> None:
    damage(source)
    with pytest.raises(ValueError, match="input.parquet") as caught:
        totals(source).collect(telemetry=FULL)
    report = caught.value.telemetry  # type: ignore[attr-defined]
    check_against_the_catalog(report)
    assert report.status == "failed"
    (error,) = report.errors
    assert (error.operator_id, error.phase, error.exc_type) == ("scan", "process", "ValueError")
    assert error.message in str(caught.value) and error.split is not None
    assert report.summary.total_errors == 1
    assert report.operator("scan", error.subtask_index or 0).error_count == 1
    assert "## errors\n- scan process ValueError: " in report.to_markdown()


def test_a_run_that_is_refused_has_a_report_too(source: str) -> None:
    with pytest.raises(ValueError, match="vlue") as caught:
        nt.read_parquet(source).group_by("vlue").agg(n=nt.count()).collect()
    report = caught.value.telemetry  # type: ignore[attr-defined]
    assert report.status == "failed" and report.errors[0].phase == "plan"


def test_a_sink_that_fails_does_not_hide_the_error_of_the_run(source: str) -> None:
    class Broken(Sink):
        def emit_report(self, report: RunReport) -> None:
            raise ConnectionError("no monitoring")

    with pytest.raises(ConnectionError):
        totals(source).collect(sink=Broken())
    damage(source)
    with pytest.raises(ValueError, match="input.parquet") as caught:
        totals(source).collect(sink=Broken())
    assert "no monitoring" in caught.value.__notes__[0]


def test_two_runs_can_be_told_apart_and_compared(source: str) -> None:
    first, second = (totals(source).run(threads=2).telemetry for _ in range(2))
    assert first.run_id != second.run_id
    assert first.meta.config_digest == second.meta.config_digest
    named = totals(source).run(threads=1, telemetry=TelemetryConfig(run_id="nightly")).telemetry
    assert named.run_id == "nightly" and named.meta.config_digest != first.meta.config_digest


def test_hardware_row_present_with_sampling_absent_when_off(source: str) -> None:
    on = totals(source).run().telemetry
    proc = on.operator("process")
    assert proc is not None
    assert {"process.rss_bytes", "process.cpu_percent", "host.mem_percent"} <= {
        g.name for g in proc.gauges
    }
    # ...and it stays OUT of the dataflow operator ranking
    assert "process" not in {s.operator_id for s in on.by_self_time()}

    off = totals(source).run(telemetry=TelemetryConfig(sample_system=False)).telemetry
    assert off.operator("process") is None and off.operator("scan") is not None


class _Files(BaseHTTPRequestHandler):
    """Serves ranges of ``content``. While ``open`` is not set it answers only for the header."""

    protocol_version = "HTTP/1.1"
    content = b""
    failures = 0
    open = threading.Event()

    def do_GET(self) -> None:
        first, last = self.headers["Range"].removeprefix("bytes=").split("-")
        start, end = int(first), min(int(last) + 1, len(self.content))
        if start > 0:
            self.open.wait(30)
            if _Files.failures > 0:
                _Files.failures -= 1
                self.send_error(503)
                return
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end - 1}/{len(self.content)}")
        self.send_header("Content-Length", str(end - start))
        self.end_headers()
        self.wfile.write(self.content[start:end])

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def served(tmp_path: pathlib.Path) -> Iterator[str]:
    """The address of an image of 1024 x 1024 pixels."""
    cells = np.random.default_rng(1).integers(1, 9000, (1, 1024, 1024), dtype="uint16")
    profile: dict[str, Any] = {"driver": "COG", "count": 1, "height": 1024, "width": 1024}
    place = rasterio.transform.from_origin(0, 0, 10, 10)
    with rasterio.open(
        tmp_path / "image.tif", "w", dtype="uint16", transform=place, BLOCKSIZE=256,
        COMPRESS="DEFLATE", OVERVIEWS="NONE", **profile,
    ) as file:  # fmt: skip
        file.write(cells)
    _Files.content = (tmp_path / "image.tif").read_bytes()
    _Files.failures = 0
    _Files.open.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Files)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/image.tif"
    _Files.open.set()
    server.shutdown()
    server.server_close()


def pixels(address: str) -> nt.Dataset:
    window, scenes = nt.Window(0, 0, 1024, 1024), {"scene": ["a"], "red": [address]}
    images = nt.read_cog(scenes, bands=["red"], window=window, align_to="red")
    return images.group_by("scene").agg(largest=col("red").max())


def test_progress_can_be_asked_for_while_a_run_is_under_way(served: str) -> None:
    registry = RecorderRegistry()
    assert registry.report().status == "waiting" and registry.report().progress() == 0.0

    result: list[nt.RunResult] = []
    run = threading.Thread(target=lambda: result.append(pixels(served).run(registry=registry)))
    run.start()
    deadline = time.monotonic() + 30
    # The server holds back the pixels, so the run stands still where it can be looked at.
    while registry.report().summary.splits_total == 0 or not registry.report().peak("io.in_flight"):
        assert run.is_alive() and time.monotonic() < deadline
        time.sleep(0.005)
    during = registry.report()
    assert not result
    assert during.status == "running" and during.progress() == 0.0
    assert during.summary.total_rows_in == 0 and during.meta.wall_micros > 0
    _Files.open.set()
    run.join(30)

    after = registry.report()
    assert after.status == "completed" and after.progress() == 1.0
    assert after.summary.total_rows_in == 1024 * 1024
    assert after.to_dict() == result[0].telemetry.to_dict(), "it stands still once the run is over"
    assert after.total("io.requests") >= 2


def test_a_run_that_is_cancelled_has_a_report(served: str) -> None:
    registry = RecorderRegistry()

    def interrupt() -> None:
        while not registry.report().peak("io.in_flight"):
            time.sleep(0.005)
        os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=interrupt, daemon=True).start()
    with pytest.raises(KeyboardInterrupt) as caught:
        pixels(served).run(registry=registry)
    report = caught.value.telemetry  # type: ignore[attr-defined]
    assert (report.status, report.errors) == ("cancelled", ())
    assert "run.cancelled" in {ev.name for ev in report.events}
    check_against_the_catalog(report)


def test_a_registry_serves_one_run(source: str) -> None:
    registry = RecorderRegistry()
    totals(source).collect(registry=registry)
    with pytest.raises(ValueError, match="registry"):
        totals(source).collect(registry=registry)
