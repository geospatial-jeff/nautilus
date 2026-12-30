"""Process and host resource sampling.

A :class:`SystemSampler` periodically reads process CPU/memory/fd/thread gauges and host CPU/memory and network
gauges, and hands them to the registry as one more instance (``operator_id="process"``), so the readings reach the
report with no special-casing. A worker daemon has no registry: it hands the same row to the engine as JSON
(:meth:`SystemSampler.row_json`), and the engine sends it to the calling process with what it has recorded itself.

``psutil`` is imported lazily and every call is guarded: if the library is absent or a reading is denied, that gauge
is omitted (not zeroed) and sampling continues.

This is the only Python code that may run while the engine computes: the sampling thread, for well under a millisecond
per interval, and in a worker daemon :meth:`SystemSampler.row_json`, which the engine calls each time the daemon sends
what it has recorded. It reads nothing of the engine and changes nothing in it.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from typing import Any

from nautilus.telemetry.catalog import MetricKind, metric_spec
from nautilus.telemetry.model import Gauge, InstanceSnapshot, Labels


def _guard(fn: Callable[[], None]) -> None:
    try:
        fn()
    except Exception:
        pass  # a denied/absent reading is omitted, never fatal


class SystemSampler:
    """Samples this process and its host between :meth:`start` and :meth:`stop`.

    A registry makes one for its run. A worker daemon makes one for all its runs, so the lowest and highest level of
    a gauge there can be from before a run. The calling process does not show those: ``Others::set`` in
    ``native/nautilus-engine/src/figures.rs`` says what it shows in their place.
    """

    def __init__(
        self, *, interval_micros: int = 500_000, proc: Any = None, psutil_mod: Any = None
    ) -> None:
        self._interval_s = interval_micros / 1_000_000
        self._proc = proc
        self._psutil = psutil_mod
        self._loaded = proc is not None or psutil_mod is not None
        self._gauges: dict[str, Gauge] = {}
        # The sampling thread writes the gauges and whoever asks for a report reads them.
        self._lock = threading.Lock()
        # Cumulative (all, idle) CPU seconds of the host at the start of the interval.
        self._prev_cpu: tuple[float, float] | None = None
        # Cumulative (bytes_sent, bytes_recv) at the start of the interval, so a sample can emit the delta since it.
        self._prev_net: tuple[int, int] | None = None
        self._has_interval_readings = False
        self._over = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Begin the first interval, and sample at the end of each until :meth:`stop`."""
        self._load()
        if self._proc is None and self._psutil is None:
            return
        self._thread = threading.Thread(target=self._run, name="nautilus-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """End the sampling thread and take a last sample."""
        if self._thread is None:
            return
        self._over.set()
        self._thread.join()
        self._thread = None
        # A CPU or network reading covers the time since the one before. After a periodic one that may be an instant,
        # which says nothing; in a run shorter than one interval it is the whole run.
        self.sample_once(sample_cpu=not self._has_interval_readings)

    def snapshot(self) -> InstanceSnapshot | None:
        """The samples so far, or ``None`` if there is none."""
        with self._lock:
            gauges: dict[tuple[str, Labels], tuple[float, float, float]] = {
                (name, ()): (g.last, g.min, g.max) for name, g in self._gauges.items()
            }
        if not gauges:
            return None
        return InstanceSnapshot("process", "SystemSampler", "process", 0, "local", gauges=gauges)

    def row_json(self) -> str | None:
        """:meth:`snapshot` as JSON, for the argument ``sample`` of ``_native.serve``; ``None`` if no reading succeeds.

        The engine reads the text as a ``Row`` of ``native/nautilus-engine/src/figures.rs``, so the keys are the
        fields of that struct, and every level is rounded to a whole number, which is all a ``Row`` holds. The row
        has no node: the engine knows which process it comes from.
        """
        row = self.snapshot()
        if row is None:
            # Asked within the first interval, by a run that began as soon as the daemon did. Not the CPU and the
            # network: the sampling thread measures them from one of its samples to the next.
            self.sample_once(sample_cpu=False)
            row = self.snapshot()
        if row is None:
            return None
        gauges = [
            [name, [list(label) for label in labels], [max(0, round(level)) for level in levels]]
            for (name, labels), levels in row.gauges.items()
        ]
        return json.dumps(
            {
                "operator_id": row.operator_id,
                "op_class": row.op_class,
                "kind": row.kind,
                "subtask_index": row.subtask_index,
                "counters": [],
                "gauges": gauges,
                "histograms": [],
            }
        )

    def sample_once(self, *, sample_cpu: bool = True) -> None:
        """One fully-guarded sample. Records whatever psutil readings succeed. ``sample_cpu`` is for the readings that
        cover an interval, those of CPU and network."""
        self._load()
        proc = self._proc
        if proc is not None:
            _guard(lambda: self._set("process.rss_bytes", proc.memory_info().rss))
            _guard(lambda: self._set("process.num_threads", proc.num_threads()))
            _guard(lambda: self._set("process.num_fds", proc.num_fds()))
            if sample_cpu:
                _guard(lambda: self._set("process.cpu_percent", proc.cpu_percent(None)))
        ps = self._psutil
        if ps is not None:
            _guard(lambda: self._set("host.mem_percent", ps.virtual_memory().percent))
            if sample_cpu:
                _guard(lambda: self._sample_host_cpu(ps))
                _guard(lambda: self._sample_net(ps))
        self._has_interval_readings |= sample_cpu

    def _load(self) -> None:
        """Lazily import psutil and begin the first interval. Never imported at OFF (the sampler isn't made)."""
        if self._loaded:
            return
        self._loaded = True
        try:
            import psutil  # type: ignore[import-untyped]
        except Exception:
            return
        self._psutil = psutil
        try:
            self._proc = psutil.Process()
            self._proc.cpu_percent(None)  # prime: the first call always returns 0.0
        except Exception:
            self._proc = None
        # Prime the host readings independently of the process probe, so a host-reading failure never disables
        # process sampling.
        _guard(lambda: self._sample_host_cpu(psutil))
        _guard(lambda: self._sample_net(psutil))

    def _run(self) -> None:
        while not self._over.wait(self._interval_s):
            self.sample_once()

    def _set(self, name: str, value: float) -> None:
        if metric_spec(name).kind is not MetricKind.GAUGE:
            raise TypeError(f"{name} is not a gauge")
        with self._lock:
            if name in self._gauges:
                self._gauges[name].set(float(value))
            else:
                self._gauges[name] = Gauge(float(value))

    def _sample_host_cpu(self, ps: Any) -> None:
        """Emit the host's CPU utilization since the previous sample. The first sample only primes the baseline.

        Not ``psutil.cpu_percent``: it remembers its previous reading per thread, and a run is sampled from two. It
        also gives 0 when the system's figures have not moved, which macOS can leave for a second.
        """
        times = ps.cpu_times()
        # Linux counts the time of guests in user time already.
        total = sum(times) - getattr(times, "guest", 0) - getattr(times, "guest_nice", 0)
        cur = (total, times.idle + getattr(times, "iowait", 0))
        prev = self._prev_cpu
        if prev is not None and cur[0] <= prev[0]:
            return
        self._prev_cpu = cur
        if prev is not None:
            idle = (cur[1] - prev[1]) / (cur[0] - prev[0])
            self._set("host.cpu_percent", min(100.0, max(0.0, 100 * (1 - idle))))

    def _sample_net(self, ps: Any) -> None:
        """Emit bytes sent/received across all host NICs since the previous sample. The first sample only
        primes the baseline (no prior reading to diff), so nothing is emitted until the second."""
        io = ps.net_io_counters()
        cur = (int(io.bytes_sent), int(io.bytes_recv))
        prev = self._prev_net
        self._prev_net = cur
        if prev is not None:  # max(0, ...) guards a counter reset/rollover between samples
            self._set("host.net_bytes_sent", max(0, cur[0] - prev[0]))
            self._set("host.net_bytes_recv", max(0, cur[1] - prev[1]))
