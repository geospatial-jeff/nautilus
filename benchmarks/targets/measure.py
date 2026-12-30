"""How every runner here measures a program: which runs count, and what a process and the machine used.

macOS only: the memory figures come from ``proc_pid_rusage``. Two sizes are kept, because each misses
something. The resident size (RSS) leaves out memory that macOS compressed, and counts mapped files. The
physical footprint counts compressed memory, and leaves out mapped files.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import pathlib
import resource
import statistics
import sys
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any, NamedTuple

import psutil

HERE = pathlib.Path(__file__).resolve().parent

#: A run counts when other programs used at most this many cores while it ran.
MAX_OTHER_CORES = 2.0
_ATTEMPTS = 6

#: conda points these at files of its own, which costs rasterio 35 ms of CPU per file it opens.
_REMOVED = ("PROJ_DATA", "PROJ_LIB", "GDAL_DATA", "GDAL_DRIVER_PATH", "GDAL_NUM_THREADS")
#: No program here may reach a cloud store with the credentials of whoever runs it.
_NO_CREDENTIALS = {
    "AWS_SHARED_CREDENTIALS_FILE": "/dev/null",
    "AWS_CONFIG_FILE": "/dev/null",
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_NO_SIGN_REQUEST": "YES",
}


def data_dir() -> pathlib.Path:
    """The directory of the inputs, named by ``TARGETS_DATA``."""
    if "TARGETS_DATA" not in os.environ:
        sys.exit("set TARGETS_DATA to a directory outside the repository; see README.md")
    return pathlib.Path(os.environ["TARGETS_DATA"]).resolve()


def child_environment(**added: str) -> dict[str, str]:
    kept = {k: v for k, v in os.environ.items() if k not in _REMOVED}
    kept.pop("GOOGLE_APPLICATION_CREDENTIALS", None)
    return kept | _NO_CREDENTIALS | {"BROWSER": "true"} | added


# --- what a process and the machine used ---


class Usage(NamedTuple):
    rss: int
    footprint: int
    peak_footprint: int


def process_usage(pid: int) -> Usage | None:
    """The sizes of a process in bytes, or ``None`` when it is gone."""
    info = (
        ctypes.c_uint64 * 64
    )()  # struct rusage_info_v4 in <sys/resource.h>, after a 16-byte uuid
    if ctypes.CDLL(None).proc_pid_rusage(pid, 4, ctypes.byref(info)):
        return None
    return Usage(rss=info[8], footprint=info[9], peak_footprint=info[30])


def descendants(pid: int) -> list[int]:
    """The processes that ``pid`` started and those that they started. psutil's ``children`` looks at every
    process of the machine for this, which takes 5 ms, too long for something called 20 times a second.
    """
    found = (ctypes.c_int * 1024)()
    n = ctypes.CDLL(None).proc_listchildpids(pid, found, ctypes.sizeof(found))
    return [each for child in found[: max(n, 0)] for each in (child, *descendants(child))]


class PeakMemory(threading.Thread):
    """Samples processes and their descendants 20 times a second, and keeps the largest sums."""

    def __init__(self, pids: Sequence[int]) -> None:
        super().__init__(daemon=True)
        self._pids = list(pids)
        self._done = threading.Event()
        self.rss = self.footprint = 0

    def run(self) -> None:
        while not self._done.wait(0.05):
            pids = [each for pid in self._pids for each in (pid, *descendants(pid))]
            found = [usage for pid in pids if (usage := process_usage(pid))]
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


def cpu_seconds(usage: resource.struct_rusage) -> float:
    return usage.ru_utime + usage.ru_stime


def cpu_of(pids: Iterable[int]) -> float:
    """CPU seconds that these processes have used since each started, without those of processes that
    they started. A process that is gone counts as 0."""
    total = 0.0
    for pid in pids:
        try:
            times = psutil.Process(pid).cpu_times()
        except psutil.Error:
            continue
        total += times.user + times.system
    return total


def machine_cpu_seconds() -> float:
    """CPU seconds that all programs together have used since the machine started."""
    # Per core, because macOS repeats an old total for up to a second, and a run can be shorter.
    return sum(core.user + core.system + core.nice for core in psutil.cpu_times(percpu=True))


def wait_until_quiet(cores: float, seconds: float = 60) -> None:
    """Return once other programs use at most ``cores``, or after ``seconds``."""
    give_up = time.monotonic() + seconds
    while time.monotonic() < give_up:
        before = machine_cpu_seconds()
        time.sleep(2)
        if (machine_cpu_seconds() - before) / 2 <= cores:
            return


def warm(ranges: Iterable[tuple[pathlib.Path, int, int]]) -> None:
    """Read these byte ranges once, so that every run finds its input in the file cache."""
    for path, start, end in ranges:
        with open(path, "rb", buffering=0) as file:
            file.seek(start)
            while start < end and (got := file.read(min(1 << 22, end - start))):
                start += len(got)


def warm_files(paths: Iterable[pathlib.Path]) -> None:
    # Many names can be links to one file, which the cache holds once.
    files = {path.stat().st_ino: path for path in paths if path.is_file()}
    warm((path, 0, path.stat().st_size) for path in files.values())


# --- rounds ---


def round_options(parser: argparse.ArgumentParser) -> None:
    """Add the options that :func:`rounds` reads: how many runs count, and which do."""
    parser.add_argument("--runs", type=int, default=3, help="runs of each program that must count")
    parser.add_argument(
        "--max-other-cores",
        type=float,
        default=MAX_OTHER_CORES,
        help="repeat a run during which other programs used more cores than this",
    )


def options(parser: argparse.ArgumentParser, folder: pathlib.Path, programs: dict[str, str]) -> Any:
    """Parse the command line and keep the programs it asks for: ``programs`` maps a name to a file of
    ``folder``, and ``engine_job.py`` joins them as ``engine`` once it exists."""
    if (folder / "engine_job.py").exists():
        programs = programs | {"engine": "engine_job.py"}
    round_options(parser)
    parser.add_argument("--only", choices=programs, help="run one program instead of all")
    parsed = parser.parse_args()
    parsed.programs = {
        name: folder / file for name, file in programs.items() if parsed.only in (None, name)
    }
    return parsed


def rounds(
    parsed: Any,
    line: str,
    size: tuple[str, int],
    run: Callable[[str, Any], dict[str, Any]],
    about: dict[str, Any] | None = None,
) -> int:
    """Run the programs in turns, print one JSON line for each and return the exit status: 1 when a result
    was wrong or a program failed.

    ``run`` is called with a name of ``parsed.programs`` and what that maps it to, and returns one run's
    record. ``size`` is what a run goes through, as (unit, number). A program with a wrong result stops at
    once; a run on a busy machine is repeated.
    """
    records: dict[str, list[dict[str, Any]]] = {name: [] for name in parsed.programs}
    repeated = dict.fromkeys(records, 0)
    names = list(records)
    for i in range(parsed.runs):
        for name in names[i % len(names) :] + names[: i % len(names)]:
            if any(not record["equal"] for record in records[name]):
                continue
            for attempt in range(1, _ATTEMPTS + 1):
                wait_until_quiet(parsed.max_other_cores)
                record = run(name, parsed.programs[name])
                print(f"{line} {name}: {json.dumps(record)}", file=sys.stderr, flush=True)
                quiet = record["other_cores_busy"] <= parsed.max_other_cores
                if quiet or not record["equal"] or attempt == _ATTEMPTS:
                    records[name].append(record)
                    break
                repeated[name] += 1
    for name in names:
        summary = _summary(records[name], size)
        summary["repeated_runs"] = repeated[name]
        print(json.dumps({"line": line, "program": name} | (about or {}) | summary), flush=True)
    return int(any(not record["equal"] for done in records.values() for record in done))


def _summary(records: list[dict[str, Any]], size: tuple[str, int]) -> dict[str, Any]:
    """Times are medians; memory and other programs' cores are the worst of the runs."""
    unit, number = size
    walls = [record["wall_seconds"] for record in records]
    wall = statistics.median(walls)
    summary = {
        "wall_seconds": round(wall, 4),
        "wall_seconds_range": [min(walls), max(walls)],
        f"{unit}_per_second": round(number / wall),
        "equal": all(record["equal"] for record in records),
        "difference": next((r["difference"] for r in records if r["difference"]), None),
    }
    for name in ("peak_rss_bytes", "peak_footprint_bytes", "other_cores_busy"):
        summary[name] = max(record[name] for record in records)
    return summary | {"runs": records}
