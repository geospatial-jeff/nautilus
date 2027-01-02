"""Every run ships a telemetry report end-to-end that agrees with the data."""

import dataclasses
import json
import pathlib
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


def test_run_returns_result_with_telemetry_and_batches(source: str) -> None:
    result = totals(source).run()
    assert isinstance(result, nt.RunResult)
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
    stages = report.summary.per_stage
    assert [s.operator_id for s in stages] == ["scan", "state", "encode", "sink"]
    for before, after in zip(stages, stages[1:], strict=False):
        assert before.rows_out_total == after.rows_in_total
    assert stages[0].num_subtasks == 3
    assert (report.meta.threads, report.peak("memory.unreturned_bytes")) == (3, 0)
    assert 0 < stages[0].busiest_micros <= report.meta.wall_micros
    assert report.meta.ended_at_micros - report.meta.started_at_micros == report.meta.wall_micros
    assert "sum of value" in report.plan
    assert json.loads(report.to_json()) == report.to_dict()


def test_step_micros_covers_payloads_and_advances(source: str) -> None:
    report = totals(source).run().telemetry
    for o in report.operators:
        step = next((p.value for p in o.counters if p.name == "runtime.step_micros"), None)
        if step is None:
            continue
        timed = [h for h in o.histograms if h.name.endswith("_micros")]
        assert sum(h.sum for h in timed) <= step + 1
        assert step <= sum(h.sum + h.count for h in timed) + 1


def test_state_and_groups_are_visible(source: str) -> None:
    report = totals(source).run().telemetry
    assert (report.peak("state.stage_bytes") or 0) > 0 and report.peak("state.groups_open") == 1
    assert report.peak("output.groups_total") == report.total("output.groups_closed") == 1


def test_each_level_has_what_it_promises(source: str) -> None:
    expected = totals(source).collect().sort_by("key")
    for tier in Tier:
        result = totals(source).run(telemetry=TelemetryConfig(tier=tier))
        assert result.to_table().sort_by("key").equals(expected)
        report = result.telemetry
        assert report.status == "completed" and report.meta.wall_micros > 0
        if tier is Tier.OFF:
            assert (report.operators, report.events, report.topology) == ((), (), None)
            assert report.summary.total_rows_in == 0
            continue
        names = {p.name for o in report.operators for p in o.counters}
        assert ("operator.bytes_in" in names) == (tier is Tier.FULL)
        events = {ev.name for ev in report.events}
        assert {"run.planned", "output.committed"} <= events
        assert ("group.closed" in events) == (tier >= Tier.COUNTERS_PLUS_EVENTS)
        assert ("split.finished" in events) == (tier is Tier.FULL)


def test_the_event_log_drops_the_oldest_and_counts_them(source: str) -> None:
    config = TelemetryConfig(tier=Tier.FULL, event_log_capacity=2)
    report = totals(source).run(telemetry=config).telemetry
    assert len(report.events) == 2 and report.events_dropped >= 5
    assert report.events[-1].name == "output.committed"


def test_the_error_of_a_failed_run_has_its_report(source: str) -> None:
    damage(source)
    with pytest.raises(ValueError, match="input.parquet") as caught:
        totals(source).collect(telemetry=FULL)
    report = caught.value.telemetry  # type: ignore[attr-defined]
    assert report.status == "failed"
    (error,) = report.errors
    assert (error.operator_id, error.phase, error.exc_type) == ("scan", "process", "ValueError")
    assert error.message in str(caught.value) and error.split is not None
    assert report.summary.total_errors == 1
    assert report.operator("scan", error.subtask_index or 0).error_count == 1


def test_a_run_that_is_refused_has_a_report_too(source: str) -> None:
    with pytest.raises(ValueError, match="vlue") as caught:
        nt.read_parquet(source).group_by("vlue").agg(n=nt.count()).collect()
    report = caught.value.telemetry  # type: ignore[attr-defined]
    assert report.status == "failed" and report.errors[0].phase == "plan"


def test_two_runs_can_be_told_apart_and_compared(source: str) -> None:
    first, second = (totals(source).run(threads=2).telemetry for _ in range(2))
    assert first.run_id != second.run_id
    assert first.meta.config_digest == second.meta.config_digest
    named = totals(source).run(threads=1, telemetry=TelemetryConfig(run_id="nightly")).telemetry
    assert named.run_id == "nightly" and named.meta.config_digest != first.meta.config_digest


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


@dataclasses.dataclass
class Scene:
    """One item with one image."""

    address: str

    def items(self) -> pa.Table:
        return pa.table({"scene": ["a"], "red": [self.address]})

    def bands(self) -> dict[str, nt.Band]:
        return {"red": nt.Band("red")}


def pixels(address: str) -> nt.Dataset:
    images = nt.read_geotiff(Scene(address), window=nt.Window(0, 0, 1024, 1024))
    return images.group_by("scene").agg(largest=col("red").max())


def test_progress_can_be_asked_for_while_a_run_is_under_way(served: str) -> None:
    registry = RecorderRegistry()
    assert registry.report().status == "waiting" and registry.report().progress() == 0.0

    result: list[nt.RunResult] = []
    run = threading.Thread(target=lambda: result.append(pixels(served).run(registry=registry)))
    run.start()
    deadline = time.monotonic() + 30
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


def test_a_registry_serves_one_run(source: str) -> None:
    registry = RecorderRegistry()
    totals(source).collect(registry=registry)
    with pytest.raises(ValueError, match="registry"):
        totals(source).collect(registry=registry)
