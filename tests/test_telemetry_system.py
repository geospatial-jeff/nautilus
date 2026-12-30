"""Hardware sampling flows through the existing seam and degrades gracefully."""

import json
import sys
import time
from typing import NamedTuple

import pytest

from nautilus.telemetry.system import SystemSampler


class _FakeMem:
    rss = 123_456


class _FakeProc:
    def memory_info(self) -> _FakeMem:
        return _FakeMem()

    def num_threads(self) -> int:
        return 7

    def num_fds(self) -> int:
        return 11

    def cpu_percent(self, interval: float | None) -> float:
        return 42.0


class _FakeVM:
    percent = 55.5


class _FakeNetIO:
    def __init__(self, sent: int, recv: int) -> None:
        self.bytes_sent = sent
        self.bytes_recv = recv


class _FakeCpuTimes(NamedTuple):
    user: float
    idle: float


class _FakePsutil:
    """Stands in for the psutil module for host sampling: cpu_times, virtual_memory, net counters."""

    def __init__(self) -> None:
        self._net_calls = 0
        self._cpu_calls = 0
        self.moves = True

    def cpu_times(self) -> _FakeCpuTimes:
        self._cpu_calls += self.moves
        return _FakeCpuTimes(user=3.0 * self._cpu_calls, idle=1.0 * self._cpu_calls)

    def virtual_memory(self) -> _FakeVM:
        return _FakeVM()

    def net_io_counters(self) -> _FakeNetIO:
        # rising cumulative counters, so the second sample yields a positive delta
        self._net_calls += 1
        return _FakeNetIO(1000 * self._net_calls, 400 * self._net_calls)


def _gauges(sampler: SystemSampler) -> dict[str, float]:
    snapshot = sampler.snapshot()
    return {} if snapshot is None else {name: last for (name, _), (last, _, _) in snapshot.gauges.items()}  # fmt: skip


def test_sample_once_writes_process_and_host_gauges() -> None:
    sampler = SystemSampler(proc=_FakeProc(), psutil_mod=_FakePsutil())
    sampler.sample_once()  # primes what is measured from one sample to the next
    sampler.sample_once()
    gauges = _gauges(sampler)
    assert gauges["process.rss_bytes"] == 123_456.0
    assert gauges["process.num_threads"] == 7.0
    assert gauges["process.num_fds"] == 11.0
    assert gauges["process.cpu_percent"] == 42.0
    assert gauges["host.cpu_percent"] == 75.0
    assert gauges["host.mem_percent"] == 55.5


def test_without_psutil_there_is_no_row_and_no_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "psutil", None)  # makes `import psutil` raise
    sampler = SystemSampler()
    sampler.start()
    assert sampler._thread is None
    sampler.stop()
    assert sampler.snapshot() is None


def test_the_row_for_a_worker_daemon_is_json_with_whole_numbers() -> None:
    sampler = SystemSampler(proc=_FakeProc(), psutil_mod=_FakePsutil())
    # Asked before the first sample, it reads the levels, and not what is measured from one sample to the next.
    first = sampler.row_json()
    assert first is not None
    assert {name for name, _, _ in json.loads(first)["gauges"]} == {
        "process.rss_bytes",
        "process.num_threads",
        "process.num_fds",
        "host.mem_percent",
    }
    sampler.sample_once()
    sampler.sample_once()
    text = sampler.row_json()
    assert text is not None
    row = json.loads(text)
    # The fields of `Row` in native/nautilus-engine/src/figures.rs, which reads this text.
    gauges = {name: (labels, levels) for name, labels, levels in row.pop("gauges")}
    about = {"operator_id": "process", "op_class": "SystemSampler", "kind": "process"}
    assert row == about | {"subtask_index": 0, "counters": [], "histograms": []}
    assert gauges["process.rss_bytes"] == ([], [123_456, 123_456, 123_456])
    # 55.5 percent, which the engine holds as a whole number.
    assert gauges["host.mem_percent"] == ([], [56, 56, 56])
    assert all(type(level) is int for _, levels in gauges.values() for level in levels)
    assert {"process.cpu_percent", "host.cpu_percent", "host.net_bytes_sent"} <= set(gauges)


def test_without_psutil_a_worker_daemon_has_no_row(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "psutil", None)  # makes `import psutil` raise
    assert SystemSampler().row_json() is None


def test_denied_readings_are_omitted_not_fatal() -> None:
    class _Denied(_FakeProc):
        def memory_info(self) -> _FakeMem:
            raise PermissionError("denied")

        def num_fds(self) -> int:
            raise PermissionError("denied")

    sampler = SystemSampler(proc=_Denied())
    sampler.sample_once()  # must not raise
    assert set(_gauges(sampler)) == {"process.num_threads", "process.cpu_percent"}


def test_a_last_sample_leaves_out_what_covers_an_interval() -> None:
    sampler = SystemSampler(proc=_FakeProc(), psutil_mod=_FakePsutil())
    sampler.sample_once(sample_cpu=False)
    gauges = _gauges(sampler)
    assert gauges["host.mem_percent"] == 55.5 and gauges["process.rss_bytes"] == 123_456.0
    assert "host.cpu_percent" not in gauges and "process.cpu_percent" not in gauges
    assert "host.net_bytes_sent" not in gauges


def test_host_cpu_is_left_out_while_the_system_has_no_new_figures() -> None:
    fake = _FakePsutil()
    sampler = SystemSampler(proc=_FakeProc(), psutil_mod=fake)
    sampler.sample_once()
    fake.moves = False
    sampler.sample_once()
    assert "host.cpu_percent" not in _gauges(sampler)


def test_net_delta_recorded_across_two_samples() -> None:
    sampler = SystemSampler(proc=_FakeProc(), psutil_mod=_FakePsutil())
    sampler.sample_once()  # primes the baseline (net_io_counters call #1)
    assert "host.net_bytes_sent" not in _gauges(sampler)
    sampler.sample_once()  # call #2 → the delta since the baseline is emitted
    gauges = _gauges(sampler)
    assert gauges["host.net_bytes_sent"] == 1000.0
    assert gauges["host.net_bytes_recv"] == 400.0


def test_a_run_shorter_than_an_interval_still_has_its_cpu_reading() -> None:
    sampler = SystemSampler(proc=_FakeProc(), psutil_mod=_FakePsutil(), interval_micros=60_000_000)
    sampler.start()
    sampler.stop()
    assert _gauges(sampler)["process.cpu_percent"] == 42.0


def test_samples_are_taken_while_the_thread_runs_and_not_after() -> None:
    fake = _FakePsutil()
    sampler = SystemSampler(proc=_FakeProc(), psutil_mod=fake, interval_micros=1_000)
    sampler.start()
    deadline = time.monotonic() + 5
    while fake._net_calls < 3 and time.monotonic() < deadline:
        time.sleep(0.001)
    sampler.stop()
    calls = fake._net_calls
    assert calls >= 3
    time.sleep(0.02)
    assert fake._net_calls == calls
