"""Measure the season: monthly maximum NDVI and weekly means per field, from Sentinel-2 files over HTTP.

Every run gets a server of its own on 127.0.0.1 that waits before it answers each request. The wall time is
that of the whole process, from its start to its exit: importing, planning, reading, computing and writing.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Iterator
from typing import Any

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))
import compare
import measure
import psutil

FOLDER = pathlib.Path(__file__).resolve().parent
PROGRAMS = {"control": "control.py", "tile_loop": "tile_loop.py"}
_TIMEOUT_S = 600
#: How far memory may exceed --memory-limit.
_LIMIT_TOLERANCE = 1.1


class PeakMemory(threading.Thread):
    """Samples a process and its descendants, and keeps the largest sums."""

    def __init__(self, pid: int) -> None:
        super().__init__(daemon=True)
        self._pid = pid
        self._done = threading.Event()
        self.rss = self.footprint = 0

    def run(self) -> None:
        while not self._done.wait(0.05):
            try:
                children = psutil.Process(self._pid).children(recursive=True)
            except psutil.Error:
                continue
            pids = [self._pid, *(child.pid for child in children)]
            found = [usage for pid in pids if (usage := measure.process_usage(pid))]
            if not found:
                continue
            # The kernel keeps the exact peak of one process. Peaks of several need not coincide.
            footprint = (
                found[0].peak_footprint if len(found) == 1 else sum(u.footprint for u in found)
            )
            self.rss = max(self.rss, sum(usage.rss for usage in found))
            self.footprint = max(self.footprint, footprint)

    def stop(self) -> None:
        self._done.set()
        self.join()


class Season:
    def __init__(self, scale: str, delay_ms: float, memory_limit: int | None) -> None:
        self.data = measure.data_dir() / "s2"
        self.manifest = self.data / f"manifest-{scale}.json"
        if not self.manifest.exists():
            sys.exit(
                f"{self.manifest} is missing; README.md says where the season's files come from"
            )
        self.reference = self.data / "reference" / scale
        self.delay_ms = delay_ms
        self.memory_limit = memory_limit
        described = json.loads(self.manifest.read_text())
        self.keys = [band["key"] for s in described["scenes"] for band in s["bands"].values()]
        self.months = sorted({scene["month"] for scene in described["scenes"]})
        height, width = (described["window_10m"][name] for name in ("height", "width"))
        # Pixels of red and nir, and a quarter as many of scl.
        self.cells = len(described["scenes"]) * height * width * 9 // 4

    def _covered(self) -> Iterator[tuple[pathlib.Path, int, int]]:
        coverage = json.loads((self.data / "mirror" / "coverage.json").read_text())
        for key in self.keys:
            for start, end in coverage[key]:
                yield self.data / "mirror" / key, start, end

    def execute(self, program: pathlib.Path, out: pathlib.Path) -> dict[str, Any]:
        """Run ``program`` once into the empty directory ``out`` and return what it took."""
        measure.warm(self._covered())
        server = subprocess.Popen(
            [
                sys.executable,
                str(FOLDER / "range_server.py"),
                str(self.data / "mirror"),
                str(self.delay_ms),
            ],
            stdout=subprocess.PIPE,
        )
        try:
            assert server.stdout is not None
            address = json.loads(server.stdout.readline())["base_url"]
            added = {
                "SEASON_MANIFEST": str(self.manifest),
                "SEASON_OUT": str(out),
                "SEASON_BASE_URL": f"{address}/sentinel-cogs",
            }
            if self.memory_limit:
                added["SEASON_MEMORY_LIMIT"] = str(self.memory_limit)
            return self._timed(program, address, measure.child_environment(**added))
        finally:
            server.terminate()
            server.wait()

    def _timed(
        self, program: pathlib.Path, address: str, environment: dict[str, str]
    ) -> dict[str, Any]:
        machine = measure.machine_cpu_seconds()
        start = time.perf_counter()
        child = subprocess.Popen([sys.executable, str(program)], env=environment)
        peak = PeakMemory(child.pid)
        peak.start()
        timer = threading.Timer(_TIMEOUT_S, child.kill)
        timer.start()
        _, status, usage = os.wait4(child.pid, 0)
        wall = time.perf_counter() - start
        machine = measure.machine_cpu_seconds() - machine
        timer.cancel()
        peak.stop()
        child.returncode = os.waitstatus_to_exitcode(status)
        with urllib.request.urlopen(f"{address}/_report", timeout=30) as response:
            served = json.load(response)
        cpu = measure.cpu_seconds(usage)
        return {
            "wall_seconds": round(wall, 3),
            "cpu_seconds": round(cpu, 1),
            "peak_rss_bytes": max(peak.rss, usage.ru_maxrss),
            "peak_footprint_bytes": peak.footprint,
            "other_cores_busy": round((machine - cpu - served["server_cpu_seconds"]) / wall, 2),
            "server_cpu_seconds": round(served["server_cpu_seconds"], 1),
            "requests": served["requests"],
            "requests_by_status": served["by_status"],
            "max_requests_in_flight": served["max_in_flight"],
            "bytes_served": served["bytes"],
            "uncovered_bytes": served["uncovered_bytes"],
            "exit_status": child.returncode,
        }

    def run(self, name: str, program: pathlib.Path) -> dict[str, Any]:
        out = self.data.parent / "out" / f"season-{name}-{os.getpid()}"
        out.mkdir(parents=True)
        try:
            record = self.execute(program, out)
            if record["exit_status"]:
                difference: str | None = f"exit status {record['exit_status']}"
            else:
                difference = compare.difference(out, self.reference, self.months)
        finally:
            shutil.rmtree(out)
        if self.memory_limit:
            largest = max(record["peak_rss_bytes"], record["peak_footprint_bytes"])
            record["within_memory_limit"] = largest <= _LIMIT_TOLERANCE * self.memory_limit
        return record | {"equal": difference is None, "difference": difference}

    def write_reference(self) -> None:
        shutil.rmtree(self.reference, ignore_errors=True)
        self.reference.mkdir(parents=True)
        print(json.dumps(self.execute(FOLDER / "reference.py", self.reference)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=["S", "M"], default="M")
    parser.add_argument("--delay-ms", type=float, default=25, help="wait before each answer")
    parser.add_argument(
        "--memory-limit",
        type=int,
        metavar="BYTES",
        help="passed on as SEASON_MEMORY_LIMIT; each record then says whether memory stayed within 10%% of it",
    )
    parser.add_argument(
        "--write-reference",
        action="store_true",
        help="replace the reference of this scale instead of measuring",
    )
    parsed = measure.options(parser, FOLDER, PROGRAMS)
    season = Season(parsed.scale, parsed.delay_ms, parsed.memory_limit)
    if parsed.write_reference:
        season.write_reference()
        return 0
    about = {"scale": parsed.scale, "delay_ms": parsed.delay_ms}
    if parsed.memory_limit:
        about["memory_limit_bytes"] = parsed.memory_limit
    return measure.rounds(parsed, "season", ("cells", season.cells), season.run, about)


if __name__ == "__main__":
    sys.exit(main())
