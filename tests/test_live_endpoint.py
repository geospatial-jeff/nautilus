"""The live HTTP endpoint serves the evolving report mid-run, and whatever ends the session ends the run.

The run reads from the server of ``test_recording``, which holds back every scene until a permit is released. So it
stands still where a test looks at it.
"""

import asyncio
import contextlib
import json
import pathlib
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import nautilus as nt
import test_recording
from nautilus import RecorderRegistry, TelemetryConfig, Tier
from nautilus.telemetry.live import serve_graph
from test_recording import SCENES, Gate

gate = test_recording.gate  # the fixture

#: Longer than anything here takes, so that a test which waits for nothing fails and does not stand still.
PATIENCE = 30


def _get(url: str) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


async def _serve(graph: Any, **options: Any) -> tuple[asyncio.Task[None], str]:
    """The session, and its address once it can be reached."""
    ready: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(serve_graph(graph, port=0, on_ready=ready.set_result, **options))
    return task, await asyncio.wait_for(ready, 5)


async def _report(url: str) -> dict[str, Any]:
    status, body = await asyncio.to_thread(_get, url + "api/telemetry.json")
    assert status == 200, body
    doc: dict[str, Any] = json.loads(body)
    return doc


async def _until(url: str, holds: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    """The first report for which this holds."""
    async with asyncio.timeout(PATIENCE):
        while not holds(doc := await _report(url)):
            await asyncio.sleep(0.02)
    return doc


async def _end(task: asyncio.Task[None]) -> None:
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await asyncio.wait_for(task, PATIENCE)


def _is_reading(doc: dict[str, Any]) -> bool:
    return doc["status"] == "running" and doc["summary"]["splits_total"] == SCENES


def test_endpoint_serves_the_run_and_its_end(gate: Gate) -> None:
    async def watch() -> None:
        config = TelemetryConfig(sample_interval_micros=10_000)
        task, url = await _serve(gate.largest(), telemetry=config, threads=2)
        try:
            # healthz + a 404
            assert await asyncio.to_thread(_get, url + "healthz") == (200, b"ok")
            assert (await asyncio.to_thread(_get, url + "nope"))[0] == 404

            first = await _until(url, _is_reading)
            assert first["summary"]["splits_done"] == 0 and first["plan"]
            assert first["meta"]["threads"] == 2 and first["sampled_at_micros"] > 0
            half = SCENES // 2
            gate.permits.release(half)
            during = await _until(url, lambda doc: doc["summary"]["splits_done"] == half)
            assert during["status"] == "running"
            gate.permits.release(SCENES - half)
            last = await _until(url, lambda doc: doc["status"] != "running")
            assert last["status"] == "completed"
            assert last["summary"]["total_rows_out"] == SCENES
            assert any(o["kind"] == "process" for o in last["operators"])
            # It lingers on the final report, whose wall time stands still.
            await asyncio.sleep(0.05)
            assert (await _report(url))["meta"] == last["meta"] and not task.done()
        finally:
            await _end(task)

    asyncio.run(watch())


def test_concurrent_polls_never_race(gate: Gate) -> None:
    # Everything is recorded, and the run goes on between and during the reads.
    async def watch() -> None:
        task, url = await _serve(gate.largest(), telemetry=TelemetryConfig(tier=Tier.FULL))
        try:
            for _ in range(SCENES):
                gate.permits.release()
                docs = await asyncio.gather(*[_report(url) for _ in range(4)])
                assert all(doc["schema_version"] == 4 for doc in docs)
            await _until(url, lambda doc: doc["status"] == "completed")
        finally:
            await _end(task)

    asyncio.run(watch())


def test_serve_returns_without_linger(gate: Gate, tmp_path: pathlib.Path) -> None:
    # The outputs that `nautilus.run` takes, where the tests above serve a dataset.
    out = tmp_path / "out.parquet"
    gate.permits.release(SCENES)
    session = serve_graph([gate.largest().write_parquet(out)], linger=False, port=0)
    asyncio.run(asyncio.wait_for(session, PATIENCE))
    assert pq.read_table(out).num_rows == SCENES


def test_what_ends_the_session_ends_the_run(gate: Gate, tmp_path: pathlib.Path) -> None:
    outputs = [gate.largest().write_parquet(tmp_path / "out.parquet")]
    before = set(tmp_path.iterdir())

    async def cancelled() -> str:
        task, url = await _serve(outputs)
        await _until(url, _is_reading)
        await _end(task)
        assert task.cancelled()
        return url

    # The server never lets a scene through, so this returns only if the run was given up.
    url = asyncio.run(cancelled())
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(url, timeout=5)
    asyncio.run(asyncio.wait_for(serve_graph(outputs, port=0, max_seconds=0.5), PATIENCE))
    assert set(tmp_path.iterdir()) == before, "a run that was given up leaves no output"


@pytest.fixture
def refused(tmp_path: pathlib.Path) -> nt.Dataset:
    """A dataset with a mistake that the planner finds."""
    source = tmp_path / "rows.parquet"
    pq.write_table(pa.table({"key": [1]}), source)
    return nt.read_parquet(source).group_by("kye").agg(n=nt.count())


def test_a_run_that_fails_stays_visible(refused: nt.Dataset) -> None:
    told: list[tuple[Exception, str]] = []

    async def watch() -> str:
        task, url = await _serve(refused, on_failed=lambda *what: told.append(what))
        doc = await _until(url, lambda doc: doc["status"] == "failed" and bool(told))
        (error,) = doc["errors"]
        assert error["exc_type"] == "ValueError" and "kye" in error["message"]
        assert not task.done()
        task.cancel()
        with pytest.raises(ValueError, match="kye") as caught:  # and not CancelledError
            await asyncio.wait_for(task, PATIENCE)
        assert told == [(caught.value, url)]
        assert caught.value.telemetry.status == "failed"  # type: ignore[attr-defined]
        return url

    url = asyncio.run(watch())
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(url, timeout=5)


def test_a_failure_is_printed_if_nobody_asks_for_it(
    refused: nt.Dataset, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(ValueError, match="kye"):
        asyncio.run(asyncio.wait_for(serve_graph(refused, port=0, max_seconds=1), PATIENCE))
    error, *_, stays = capsys.readouterr().err.splitlines()
    assert error.startswith("ValueError: ") and "kye" in error
    assert "stays up at http://127.0.0.1:" in stays and "Ctrl-C" in stays


@pytest.mark.parametrize("options", [{"linger": False}, {"telemetry": TelemetryConfig(Tier.OFF)}])
def test_a_failure_ends_the_session_if_it_is_not_to_be_shown(
    refused: nt.Dataset, options: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(ValueError, match="kye"):
        asyncio.run(asyncio.wait_for(serve_graph(refused, port=0, **options), PATIENCE))
    with pytest.raises(ValueError, match="at least one output"):  # refused before the run began
        asyncio.run(asyncio.wait_for(serve_graph([], port=0), PATIENCE))
    assert capsys.readouterr().err == ""


def test_another_thread_can_cancel_a_run(gate: Gate) -> None:
    registry = RecorderRegistry()

    def cancel() -> None:
        while not registry.report().peak("io.in_flight"):
            time.sleep(0.005)
        registry.cancel()

    threading.Thread(target=cancel, daemon=True).start()
    with pytest.raises(RuntimeError, match="cancelled"):
        gate.largest().run(registry=registry)
    assert (registry.report().status, registry.report().errors) == ("cancelled", ())

    early = RecorderRegistry()
    early.cancel()
    with pytest.raises(RuntimeError, match="cancelled"):
        gate.largest().run(registry=early)
