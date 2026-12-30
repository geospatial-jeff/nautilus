"""One run on three processes: this one and two worker daemons.

A worker daemon is the program ``nautilus worker``. On a cluster each machine starts its own, and a run names them all
in ``daemons``. Here this script starts two on this machine, where only this machine reaches them, so they need no
secret.

Every process opens the input itself. So the input has an absolute path here, under which the daemons find the same
file; on a cluster it would be a path or an address that every machine reaches.

Run with:  python examples/two_worker.py
"""

from __future__ import annotations

import contextlib
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import nautilus as nt
from nautilus import col
from nautilus.telemetry.report import RunReport
from nautilus.testing import value_digest

#: A daemon that only this machine reaches. With port 0 it listens on any free port and prints which.
WORKER = [sys.executable, "-m", "nautilus", "worker", "--listen", "127.0.0.1:0"]
WORKER += ["--bind", "127.0.0.1", "--advertise", "127.0.0.1", "--threads", "2"]

STATIONS, READINGS = 40, 80_000


def write_readings(path: Path) -> None:
    """Readings of 40 stations in eight row groups. A row group is what a process is given to read at a time, so three
    processes have several each."""
    station = [reading % STATIONS for reading in range(READINGS)]
    # Quarters of a degree, whose sums are exact in any order: the processes then agree to the last bit.
    celsius = [(reading * 7 % 160) / 4 for reading in range(READINGS)]
    table = pa.table({"station": station, "celsius": celsius})
    pq.write_table(table, path, row_group_size=READINGS // 8)


@contextlib.contextmanager
def worker_daemons(count: int) -> Iterator[list[tuple[str, int]]]:
    """Starts ``count`` worker daemons on this machine, and stops them at the end. Gives the address of each, which is
    what ``daemons=`` takes."""
    started = [subprocess.Popen(WORKER, stdout=subprocess.PIPE, text=True) for _ in range(count)]
    try:
        roster = []
        for daemon in started:
            assert daemon.stdout is not None
            # "listening on 127.0.0.1:<port>", or nothing if the daemon has ended, which then said why.
            line = daemon.stdout.readline()
            if not line.startswith("listening on "):
                raise SystemExit("a worker daemon did not start")
            host, _, port = line.split()[-1].rpartition(":")
            roster.append((host, int(port)))
        yield roster
    finally:
        for daemon in started:
            daemon.terminate()
        for daemon in started:
            daemon.wait()


def decoded_by(report: RunReport, node: str) -> int:
    """The rows that the process ``node`` has decoded, from the report of the run."""
    scans = [row for row in report.operators if row.node == node and row.operator_id == "scan"]
    return sum(
        counter.value
        for row in scans
        for counter in row.counters
        if counter.name == "operator.rows_in"
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "readings.parquet"
        write_readings(source)
        celsius = col("celsius")
        stations = nt.read_parquet(source).group_by("station")
        summary = stations.agg(mean=celsius.mean(), warmest=celsius.max(), readings=nt.count())

        with worker_daemons(2) as roster:
            result = summary.run(threads=2, daemons=roster)
        report = result.telemetry

        print(f"{result.to_table().num_rows} stations from {READINGS} readings")
        print("readings that each process decoded:")
        for node in report.nodes:
            print(f"  {node:<20} {decoded_by(report, node):>6}")

        alone = summary.run(threads=2)
        same = value_digest(result) == value_digest(alone)
        print(f"the same as on this process alone: {same}")


if __name__ == "__main__":
    main()
