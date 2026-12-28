"""What the engine records about a run: that a reader sees it while the run goes on, that it adds up, and that it is there
after a run that failed. ``nautilus.telemetry`` makes a report of it, which has its own tests."""

import asyncio
import os
import pathlib
import signal
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
import rasterio.transform
import zarr

import nautilus as nt
from nautilus import _dataset, _native, col

#: Of the file that ``values`` writes, which has one row group per split.
ROWS, SPLITS = 40_000, 20
#: Images of one tile each, so that every scene is one split and one request.
SCENES, SIDE = 20, 128


class Gate(ThreadingHTTPServer):
    """Serves one image under every name. An answer with pixels waits until the test lets it through."""

    daemon_threads = True

    def __init__(self, content: bytes) -> None:
        super().__init__(("127.0.0.1", 0), Answer)
        self.content = content
        self.permits = threading.Semaphore(0)

    def largest(self) -> nt.Dataset:
        """The largest pixel of every scene."""
        address = f"http://127.0.0.1:{self.server_address[1]}"
        addresses = [f"{address}/{scene}.tif" for scene in range(SCENES)]
        scenes = {"scene": list(range(SCENES)), "red": addresses}
        window = nt.Window(0, 0, SIDE, SIDE)
        images = nt.read_cog(scenes, bands=["red"], window=window, align_to="red")
        return images.group_by("scene").agg(largest=col("red").max())


class Answer(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: Gate

    def do_GET(self) -> None:
        content = self.server.content
        start, last = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
        end = min(last + 1, len(content))
        if start > 0:  # What begins at 0 is the header.
            self.server.permits.acquire()
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end - 1}/{len(content)}")
        self.send_header("Content-Length", str(end - start))
        self.end_headers()
        self.wfile.write(content[start:end])

    def log_message(self, *arguments: object) -> None:
        pass


@pytest.fixture
def gate(tmp_path: pathlib.Path) -> Iterator[Gate]:
    pixels = np.random.default_rng(3).integers(1, 9000, (1, SIDE, SIDE), dtype="uint16")
    path, shape = tmp_path / "image.tif", {"count": 1, "height": SIDE, "width": SIDE}
    place = rasterio.transform.from_origin(0, 0, 10, 10)
    tiles: dict[str, Any] = {"tiled": True, "blockxsize": SIDE, "blockysize": SIDE}
    tiles["compress"] = "deflate"
    with rasterio.open(
        path, "w", driver="GTiff", dtype="uint16", transform=place, **shape, **tiles
    ) as file:
        file.write(pixels)
    server = Gate(path.read_bytes())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.permits.release(1000)  # For requests of a run that was given up.
    server.shutdown()
    server.server_close()


@pytest.fixture
def values(tmp_path: pathlib.Path) -> np.ndarray:
    """The values of ``rows.parquet``."""
    random = np.random.default_rng(3)
    value = random.integers(-1000, 1000, ROWS) / 4
    table = pa.table({"key": random.integers(0, 70, ROWS), "value": value})
    pq.write_table(table, tmp_path / "rows.parquet", row_group_size=ROWS // SPLITS)
    return value


def totals(source: str | pathlib.Path, least: float = 0) -> nt.Dataset:
    kept = nt.read_parquet(source).filter(col("value") > least)
    return kept.group_by("key").agg(total=col("value").sum())


def run(
    outputs: list[nt.Output], registry: _native.RecorderRegistry, threads: int = 3
) -> list[Any]:
    return _native.run(*_dataset._plan(outputs), threads, None, registry)


def total(record: _native.Snapshot, operator: str, name: str, **labels: str) -> int:
    """The sum of a counter over the instances of a stage."""
    series = (name, tuple(sorted(labels.items())))
    of = [i for i in record["instances"] if i["operator_id"] == operator]
    assert of, f"{operator} is not there"
    return sum(instance["counters"].get(series, 0) for instance in of)


def level(record: _native.Snapshot, operator: str, name: str) -> tuple[int, int, int]:
    """The last, the lowest and the highest level."""
    (instance,) = (i for i in record["instances"] if i["operator_id"] == operator)
    return instance["gauges"][name, ()]


def counters(record: _native.Snapshot) -> dict[tuple[Any, ...], int]:
    return {
        (instance["operator_id"], instance["subtask_index"], *series): value
        for instance in record["instances"]
        for series, value in instance["counters"].items()
    }


def until(
    registry: _native.RecorderRegistry, holds: Callable[[_native.Snapshot], bool]
) -> _native.Snapshot:
    """The first snapshot for which this holds, of a run that is not over."""
    deadline = time.monotonic() + 30
    while not holds(record := registry.snapshot()):
        assert record["status"] in ("waiting", "planning", "running"), record["events"]
        assert time.monotonic() < deadline, record
        time.sleep(0.001)
    return record


def test_another_thread_sees_the_figures_advance_to_the_final_ones(gate: Gate) -> None:
    registry = _native.RecorderRegistry()
    assert registry.snapshot()["status"] == "waiting"
    tables: list[Any] = []
    output = nt.Output(gate.largest(), "collect")
    runner = threading.Thread(target=lambda: tables.extend(run([output], registry)))
    runner.start()

    def stands_still(record: _native.Snapshot) -> bool:
        """Whether as many scenes are done as the server has let through, and all others were asked for."""
        if record["status"] != "running":
            return False
        done = total(record, "run", "run.splits_done")
        waiting, *_ = level(record, "store", "io.in_flight")
        return done == len(seen) and waiting == SCENES - done

    seen: list[_native.Snapshot] = []
    while len(seen) < SCENES:
        record = until(registry, stands_still)
        assert not tables and record["wall_micros"] > 0
        assert level(record, "run", "run.splits_total")[0] == SCENES
        seen.append(record)
        gate.permits.release()
    runner.join(30)
    seen.append(registry.snapshot())

    for before, after in zip(seen, seen[1:], strict=False):
        now = counters(after)
        assert all(now[series] >= value for series, value in counters(before).items())
        assert after["wall_micros"] >= before["wall_micros"]
    rows = [total(record, "scan", "operator.rows_in") for record in seen]
    assert rows == [scenes * SIDE * SIDE for scenes in range(SCENES + 1)]
    last = seen[-1]
    assert last["status"] == "completed"
    assert total(last, "sink", "output.rows_written", output="0") == SCENES
    assert pa.table(tables[0]).num_rows == SCENES
    # One request for the header of each image and one for its pixels.
    assert total(last, "store", "io.requests") == 2 * SCENES
    assert registry.snapshot() == last, "nothing changes once the run is over"


def test_the_figures_of_a_finished_run_add_up(tmp_path: pathlib.Path, values: np.ndarray) -> None:
    source = tmp_path / "rows.parquet"
    rows = nt.read_parquet(source)  # Both outputs begin with it, so it is read once.
    limits = (0, 200)
    grouped = [
        rows.filter(col("value") > least).group_by("key").agg(n=nt.count()) for least in limits
    ]
    outputs = [grouped[0].write_parquet(tmp_path / "out.parquet"), nt.Output(grouped[1], "collect")]
    registry = _native.RecorderRegistry(3)
    written, collected = run(outputs, registry)
    record = registry.snapshot()

    assert written is None and record["outputs"] == [str(tmp_path / "out.parquet"), "collect"]
    assert total(record, "run", "run.splits_admitted") == SPLITS
    assert (
        total(record, "run", "run.splits_done")
        == level(record, "run", "run.splits_total")[0]
        == SPLITS
    )
    assert total(record, "scan", "operator.batches_in") == SPLITS
    assert total(record, "scan", "operator.rows_in") == ROWS
    for output, least in enumerate(limits):
        kept = total(record, "scan", "output.rows_kept", output=str(output))
        assert kept == np.count_nonzero(values > least)
    results = [pq.read_table(tmp_path / "out.parquet"), pa.table(collected)]
    for output, result in enumerate(results):
        assert total(record, "sink", "output.rows_written", output=str(output)) == result.num_rows
    size = (tmp_path / "out.parquet").stat().st_size
    assert total(record, "sink", "output.bytes_written", output="0") == size
    assert total(record, "store", "io.requests") == 0 < total(record, "store", "io.bytes_read")
    assert level(record, "run", "memory.unreturned_bytes") == (0, 0, 0)
    assert level(record, "run", "state.groups_open")[::2] == (0, 2)
    # What a stage sends the next one receives, and nothing waits any more.
    stages = ["scan", "state", "encode", "sink"]
    for before, after in zip(stages, stages[1:], strict=False):
        for name in ("batches", "rows", "bytes"):
            sent = total(record, before, f"operator.{name}_out")
            assert sent == total(record, after, f"operator.{name}_in") > 0
    queues = record["instances"][-2]["gauges"].items()
    assert all(depth == 0 for (name, _), (depth, *_) in queues if name == "edge.queue_depth")
    for instance in record["instances"]:
        times = instance["histograms"].get(("operator.process_micros", ()))
        if times is not None:
            calls = instance["counters"]["operator.batches_in", ()]
            assert sum(times["buckets"]) == times["count"] == calls

    events = [event["name"] for event in record["events"]]
    assert [events.count(name) for name in ("run.planned", "output.committed", "group.closed")] == [
        1,
        2,
        2,
    ]
    assert events.count("split.finished") == SPLITS
    assert [event["seq"] for event in record["events"]] == list(range(len(events)))
    committed = {
        e["fields"]["name"]: e["fields"]
        for e in record["events"]
        if e["name"] == "output.committed"
    }
    assert committed["collect"]["rows"] == results[1].num_rows
    assert committed[str(tmp_path / "out.parquet")]["bytes"] == size


def test_cells_that_go_to_an_owner_are_counted_once(tmp_path: pathlib.Path) -> None:
    """The result is an array, so the scan sends the cells to the owners of its blocks and folds none itself."""
    random = np.random.default_rng(4)
    cells = random.normal(280, 10, (6, 300, 200)).astype("float32")
    group = zarr.open_group(tmp_path / "cube.zarr", mode="w")
    dimensions = {"time": np.arange(6), "latitude": np.arange(300.0), "longitude": np.arange(200.0)}
    for name, places in dimensions.items():
        group.create_array(name, data=places, dimension_names=(name,))
    group.create_array(
        "warmth", data=cells, chunks=(1, 100, 100), dimension_names=tuple(dimensions)
    )

    kept = nt.read_zarr(tmp_path / "cube.zarr").filter(col("warmth") > 285)
    most = kept.group_by("latitude", "longitude").agg(most=col("warmth").max())
    registry = _native.RecorderRegistry(2)
    run([most.write_zarr(tmp_path / "out.zarr")], registry)
    record = registry.snapshot()
    assert total(record, "scan", "operator.rows_in") == cells.size
    assert total(record, "scan", "output.rows_kept", output="0") == np.count_nonzero(cells > 285)
    assert total(record, "state", "operator.rows_in") == np.count_nonzero(cells > 285)
    # One group in each of the six blocks.
    assert total(record, "state", "output.groups_closed", output="0") == 6
    closed = [
        event["fields"]["block"] for event in record["events"] if event["name"] == "group.closed"
    ]
    assert sorted(closed) == list(range(6))
    assert total(record, "sink", "output.rows_written", output="0") == 300 * 200
    assert level(record, "run", "state.groups_open")[0] == 0


def test_a_run_that_fails_hands_over_its_record(tmp_path: pathlib.Path, values: np.ndarray) -> None:
    path = tmp_path / "rows.parquet"
    column = pq.ParquetFile(path).metadata.row_group(SPLITS // 2).column(1)
    start, size = column.data_page_offset, column.total_compressed_size
    content = bytearray(path.read_bytes())
    content[start : start + size // 2] = b"\xff" * (size // 2)
    path.write_bytes(content)

    registry = _native.RecorderRegistry()
    with pytest.raises(ValueError, match="rows.parquet") as caught:
        run([totals(path).write_parquet(tmp_path / "out.parquet")], registry, threads=1)
    record = registry.snapshot()
    assert record["status"] == "failed"
    # One thread takes the splits in their order.
    assert total(record, "run", "run.splits_done") == SPLITS // 2
    assert total(record, "scan", "operator.batches_in") == SPLITS // 2 + 1
    assert total(record, "scan", "operator.errors", exc_type="ValueError") == 1
    assert total(record, "sink", "output.rows_written", output="0") == 0
    planned, error = record["events"]
    assert (planned["name"], error["name"]) == ("run.planned", "operator.error")
    fields = error["fields"]
    assert fields["message"] == str(caught.value)
    assert (fields["operator_id"], fields["phase"], fields["split"]) == (
        "scan",
        "process",
        SPLITS // 2,
    )


def test_a_plan_that_is_refused_leaves_a_record(tmp_path: pathlib.Path, values: np.ndarray) -> None:
    registry = _native.RecorderRegistry()
    with pytest.raises(ValueError, match="vlue"):
        rows = nt.read_parquet(tmp_path / "rows.parquet").group_by("vlue").agg(n=nt.count())
        run([nt.Output(rows, "collect")], registry)
    record = registry.snapshot()
    assert (record["status"], record["outputs"], record["plan"]) == ("failed", [], "")
    (error,) = record["events"]
    assert (error["operator_id"], error["fields"]["phase"]) == ("run", "plan")
    assert total(record, "run", "operator.errors", exc_type="ValueError") == 1
    assert total(record, "store", "io.bytes_read") > 0, "the footer was read"


def test_a_run_that_is_cancelled_hands_over_its_record(gate: Gate) -> None:
    registry = _native.RecorderRegistry()

    def interrupt() -> None:
        gate.permits.release(SCENES // 2)
        until(registry, half_is_done)
        os.kill(os.getpid(), signal.SIGINT)

    def half_is_done(record: _native.Snapshot) -> bool:
        return total(record, "run", "run.splits_done") == SCENES // 2

    threading.Thread(target=interrupt).start()
    with pytest.raises(KeyboardInterrupt):
        run([nt.Output(gate.largest(), "collect")], registry)
    record = registry.snapshot()
    assert record["status"] == "cancelled" and half_is_done(record)
    assert total(record, "scan", "operator.rows_in") == SCENES // 2 * SIDE * SIDE
    assert [event["name"] for event in record["events"]] == ["run.planned", "run.cancelled"]
    assert not any(series[2] == "operator.errors" for series in counters(record))
    # The requests that were given up are no longer open.
    assert level(record, "store", "io.in_flight")[0] == 0


def test_nothing_is_recorded_when_it_is_off(tmp_path: pathlib.Path, values: np.ndarray) -> None:
    source, registry = tmp_path / "rows.parquet", _native.RecorderRegistry(0)
    (table,) = run([nt.Output(totals(source), "collect")], registry)
    assert pa.table(table).equals(totals(source).collect())
    record = registry.snapshot()
    assert (record["status"], record["outputs"]) == ("completed", ["collect"])
    assert (record["instances"], record["events"], record["events_dropped"]) == ([], [], 0)
    # Making the text of the plan is work too.
    assert record["plan"] == ""


def test_each_level_adds_events(tmp_path: pathlib.Path, values: np.ndarray) -> None:
    once, rare = {"run.planned", "output.committed"}, {"group.closed"}
    for tier, expected in [(1, once), (2, once | rare), (3, once | rare | {"split.finished"})]:
        registry = _native.RecorderRegistry(tier)
        run([nt.Output(totals(tmp_path / "rows.parquet"), "collect")], registry)
        record = registry.snapshot()
        assert {event["name"] for event in record["events"]} == expected
        assert (total(record, "state", "operator.bytes_in") > 0) == (tier == 3)


def test_a_full_log_keeps_the_last_events_and_counts_the_others(
    tmp_path: pathlib.Path, values: np.ndarray
) -> None:
    registry = _native.RecorderRegistry(3, event_log_capacity=2)
    run([nt.Output(totals(tmp_path / "rows.parquet"), "collect")], registry)
    record = registry.snapshot()
    assert [event["name"] for event in record["events"]] == ["group.closed", "output.committed"]
    assert record["events_dropped"] == record["events"][0]["seq"] == 1 + SPLITS


def test_a_registry_is_for_one_run(tmp_path: pathlib.Path, values: np.ndarray) -> None:
    with pytest.raises(ValueError, match="tier: expected 0 to 3, not 4"):
        _native.RecorderRegistry(4)
    registry = _native.RecorderRegistry()
    output = nt.Output(totals(tmp_path / "rows.parquet"), "collect")
    run([output], registry)
    before = registry.snapshot()
    with pytest.raises(ValueError, match="make one for each run"):
        run([output], registry)
    assert registry.snapshot() == before


def test_the_event_loop_is_free_during_a_run(gate: Gate) -> None:
    async def watch() -> nt.RunResult:
        running = asyncio.create_task(gate.largest().run_async(threads=1))
        await asyncio.sleep(0.2)  # The run waits for pixels, and this returns all the same.
        assert not running.done()
        gate.permits.release(SCENES)
        return await asyncio.wait_for(running, 30)

    assert asyncio.run(watch()).to_table().num_rows == SCENES


def test_cancelling_the_task_ends_the_run(gate: Gate, tmp_path: pathlib.Path) -> None:
    registry = nt.RecorderRegistry()
    outputs = [gate.largest().write_parquet(tmp_path / "out.parquet")]

    async def give_up() -> None:
        running = asyncio.create_task(nt.run_async(outputs, threads=1, registry=registry))
        while registry.snapshot().status != "running":
            await asyncio.sleep(0.001)
        running.cancel()
        await asyncio.wait_for(running, 30)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(give_up())
    assert registry.report().status == "cancelled"
    assert not (tmp_path / "out.parquet").exists()


def test_run_async_raises_what_run_raises(tmp_path: pathlib.Path) -> None:
    absent = nt.read_parquet(tmp_path / "absent.parquet").count_by("key")
    with pytest.raises(OSError) as raised:
        asyncio.run(absent.run_async())
    assert raised.value.telemetry.status == "failed"  # type: ignore[attr-defined]
