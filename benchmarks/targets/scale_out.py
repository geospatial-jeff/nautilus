"""Measure what dividing a run costs: a target job on one process, and on that process and worker daemons.

``scale_out.py LINE`` times the ``engine_job.py`` of a line in several configurations. ``PxT`` is ``P``
processes, the calling one included, with ``T`` threads each. The daemons run on this machine, so they add
no cores. Beside every configuration with daemons, ``1xN`` is the same job on one process with as many
threads as those processes have together, and the difference between the two is what the run pays for
being divided: planning in every process, the connections, merging the groups that the deal cut, and
results that cross to the calling process. What a second machine gains takes a second machine to measure,
which this runner does not do.

Every run gets daemons of its own, started before the job and stopped after it. Starting them is not in
the time, because a daemon is running before a run calls it. Their CPU and memory are in the record.
"""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from typing import Any

import measure
import table_line

sys.path.append(str(measure.HERE / "season"))
from run import Season

#: The daemons listen here, where only this machine reaches them, so they need no cluster secret.
_HOST = "127.0.0.1"
_TIMEOUT_S = 600
#: How long a daemon may take until it listens, and until it has stopped.
_START_S, _STOP_S = 60, 15
#: The limit of each process of the season: that of ``season/engine_job.py`` on one process.
_SEASON_MEMORY = 2_000_000_000

#: The number of daemons, and the threads of each process.
Configuration = tuple[int, int]
#: One run of a configuration, by its name, as ``measure.rounds`` calls it.
Run = Callable[[str, Configuration], dict[str, Any]]


class Daemons:
    """The worker daemons of one run, on this machine: started on entry, stopped on exit."""

    def __init__(self, count: int, threads: int, memory: int | None) -> None:
        self._count = count
        self._command = [sys.executable, "-m", "nautilus", "worker", "--threads", str(threads)]
        self._command += ["--listen", f"{_HOST}:0", "--advertise", _HOST, "--bind", _HOST]
        if memory:
            self._command += ["--memory", str(memory)]
        self._processes: list[subprocess.Popen[str]] = []
        #: Where a run dials each daemon, as ``daemons`` of ``nautilus.run`` takes it.
        self.roster: list[tuple[str, int]] = []

    @property
    def pids(self) -> list[int]:
        return [daemon.pid for daemon in self._processes]

    def __enter__(self) -> Daemons:
        try:
            for _ in range(self._count):
                self.roster.append((_HOST, self._start()))
        except BaseException:
            self._stop()
            raise
        return self

    def __exit__(self, *_: object) -> None:
        self._stop()

    def _start(self) -> int:
        """Start one daemon and return the port that it listens on, which it prints when it does."""
        daemon = subprocess.Popen(
            self._command, env=measure.child_environment(), stdout=subprocess.PIPE, text=True
        )
        self._processes.append(daemon)
        assert daemon.stdout is not None
        # A daemon that never listens is killed, which ends the wait for its line.
        timer = threading.Timer(_START_S, daemon.kill)
        timer.start()
        line = daemon.stdout.readline()
        timer.cancel()
        said, _, port = line.strip().rpartition(":")
        if not (said.startswith("listening on ") and port.isdecimal()):
            sys.exit(f"a worker daemon did not start; it printed {line!r}")
        # It prints nothing else. If it ever did, it would wait for a reader once the pipe is full.
        threading.Thread(target=daemon.stdout.read, daemon=True).start()
        return int(port)

    def _stop(self) -> None:
        for daemon in self._processes:
            # What Ctrl-C sends, on which a daemon ends.
            daemon.send_signal(signal.SIGINT)
        for daemon in self._processes:
            try:
                daemon.wait(_STOP_S)
            except subprocess.TimeoutExpired:
                daemon.kill()
                daemon.wait()
        self._processes.clear()


def configurations(daemons: list[int], threads: int) -> dict[str, Configuration]:
    """The configurations to measure, by name. Each one with daemons follows the one process with as
    many threads that it is compared with."""
    found = {f"1x{threads}": (0, threads)}
    for count in sorted(set(daemons)):
        processes = count + 1
        found[f"1x{processes * threads}"] = (0, processes * threads)
        found[f"{processes}x{threads}"] = (count, threads)
    return found


def table(parsed: Any) -> tuple[tuple[str, int], Run]:
    """The size of the ``parquet`` or the ``zarr`` line, and how to run it once."""
    folder = measure.HERE / parsed.line
    source, size = table_line.LINES[parsed.line]
    path = measure.data_dir() / parsed.line / source
    if not path.exists():
        sys.exit(f"{path} is missing; write it with {folder / 'generate.py'}")
    inputs = list(path.rglob("*"))

    def run(name: str, configuration: Configuration) -> dict[str, Any]:
        count, threads = configuration
        options: dict[str, Any] = {"threads": threads}
        if parsed.memory:
            options["memory"] = parsed.memory
        measure.warm_files(inputs)
        with Daemons(count, threads, parsed.memory) as daemons:
            if count:
                options["daemons"] = daemons.roster
            command = [sys.executable, str(measure.HERE / "time_job.py")]
            command += [str(folder / "engine_job.py"), str(path), json.dumps(options)]
            environment = measure.child_environment()
            used = measure.cpu_of(daemons.pids)
            peak = measure.PeakMemory(daemons.pids)
            peak.start()
            try:
                done = subprocess.run(
                    command, env=environment, stdout=subprocess.PIPE, text=True, timeout=_TIMEOUT_S
                )
            finally:
                peak.stop()
            used = measure.cpu_of(daemons.pids) - used
        if done.returncode:
            sys.exit(f"{parsed.line}: {name} failed with exit status {done.returncode}")
        record: dict[str, Any] = json.loads(done.stdout.splitlines()[-1])
        # time_job.py measured the calling process alone, and took the CPU of the daemons for that
        # of other programs.
        record["cpu_seconds"] = round(record["cpu_seconds"] + used, 2)
        others = record["other_cores_busy"] - used / record["wall_seconds"]
        record["other_cores_busy"] = round(others, 2)
        # Its peak and the daemons' largest sum need not coincide, so this can be more than the
        # processes ever held together.
        record["peak_rss_bytes"] += peak.rss
        record["peak_footprint_bytes"] += peak.footprint
        return {"processes": count + 1, "threads": threads} | record

    return size, run


def season(parsed: Any) -> tuple[tuple[str, int], Run]:
    """The size of the season, and how to run it once. Every process gets the same memory limit."""
    line = Season(parsed.scale, parsed.delay_ms, parsed.memory or _SEASON_MEMORY)
    program = measure.HERE / "season" / "engine_job.py"

    def run(name: str, configuration: Configuration) -> dict[str, Any]:
        count, threads = configuration
        added = {"SEASON_THREADS": str(threads)}
        with Daemons(count, threads, line.memory_limit) as daemons:
            if count:
                roster = (f"{host}:{port}" for host, port in daemons.roster)
                added["SEASON_DAEMONS"] = ",".join(roster)
            record = line.run(name, program, added, daemons.pids)
        return {"processes": count + 1, "threads": threads} | record

    return ("cells", line.cells), run


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure what dividing a run costs.")
    parser.add_argument("line", choices=[*table_line.LINES, "season"], help="the target job")
    parser.add_argument(
        "--daemons",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        metavar="N",
        help="numbers of worker daemons to measure",
    )
    parser.add_argument("--threads", type=int, default=2, help="threads of each process")
    parser.add_argument(
        "--memory",
        type=int,
        metavar="BYTES",
        help="limit of each process; without it 2 GB for the season, and for the other lines "
        "half of the machine's memory",
    )
    parser.add_argument("--scale", choices=["S", "M"], default="M", help="of the season")
    parser.add_argument(
        "--delay-ms", type=float, default=25, help="of the season: wait before each answer"
    )
    measure.round_options(parser)
    parsed = parser.parse_args()
    if min(parsed.daemons) < 1 or parsed.threads < 1:
        parser.error("--daemons and --threads take numbers from 1")
    parsed.programs = configurations(parsed.daemons, parsed.threads)
    about: dict[str, Any] = {"runner": "scale_out"}
    if parsed.line == "season":
        size, run = season(parsed)
        about |= {"scale": parsed.scale, "delay_ms": parsed.delay_ms}
    else:
        size, run = table(parsed)
    if parsed.line == "season" or parsed.memory:
        about["memory_limit_bytes_each"] = parsed.memory or _SEASON_MEMORY
    return measure.rounds(parsed, parsed.line, size, run, about)


if __name__ == "__main__":
    sys.exit(main())
