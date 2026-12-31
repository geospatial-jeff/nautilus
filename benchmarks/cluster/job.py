"""Run one cluster test once in this pod and print one JSON line about it: ``job.py FOLDER TEST [HOST:PORT ...]``.

This pod divides the run among itself and the daemons that are named, which must reach the input under the address
at which this pod reaches it. Without a daemon it does the run alone.

``seconds`` is the run alone: importing nautilus and comparing the result are not in it, and :func:`table` and
:func:`satellite` say where it starts and ends. ``timeline`` is when the run reached each of its points in those
seconds (:func:`timeline`). ``difference`` is ``null`` if the result is the expected one, and names the first
difference otherwise. ``telemetry`` is what nautilus recorded of each process (:func:`facts`).
"""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
import pathlib
import shutil
import sys
import time
from typing import Any

import pyarrow.parquet as pq

import nautilus as nt

#: Of the process that calls. The daemons get theirs from their ``args`` in ``pods.yaml``, and a pod with more
#: threads is dealt more of a run: keep the two the same.
THREADS, MEMORY = 1, "1500MB"
#: The test whose job is the program of ``benchmarks/targets/season``.
SATELLITE = "satellite-images"

#: The counters of a report that a record keeps for each process, the name it has there, and what divides it.
_COUNTERS = {
    "run.wall_micros": ("wall_seconds", 1e6),
    "memory.wait_micros": ("memory_wait_seconds", 1e6),
    "transport.bytes_sent": ("bytes_sent", 1),
    "transport.bytes_received": ("bytes_received", 1),
    "process.cpu_user_micros": ("cpu_user_seconds", 1e6),
    "process.cpu_kernel_micros": ("cpu_kernel_seconds", 1e6),
    "process.cpu_throttled_micros": ("cpu_throttled_seconds", 1e6),
    "io.bytes_read": ("bytes_read", 1),
    "io.requests": ("requests", 1),
    "io.requests_repeated": ("requests_repeated", 1),
    "io.connections": ("connections", 1),
    "io.lookups": ("lookups", 1),
    "cache.gets": ("cache_gets", 1),
    "cache.hits": ("cache_hits", 1),
    "cache.peer_loads": ("cache_peer_loads", 1),
    "cache.peer_errors": ("cache_peer_errors", 1),
    "cache.peer_bytes": ("cache_peer_bytes", 1),
}
#: The counters that a record keeps by the value of their label, and the name they have there.
_BY_LABEL = {"run.plan_micros": "plan_seconds", "runtime.idle_micros": "idle_seconds"}
#: The same for the largest value of a gauge and of a histogram.
_LARGEST = {
    "io.in_flight": ("requests_open", 1),
    "io.request_micros": ("longest_request_seconds", 1e6),
    "io.lookup_micros": ("longest_lookup_seconds", 1e6),
}


def main() -> None:
    folder, test, daemons = sys.argv[1], sys.argv[2], sys.argv[3:]
    run = satellite if test == SATELLITE else table
    began, seconds, differs, report = run(folder, test, daemons)
    record = {
        "test": test,
        "pods": 1 + len(daemons),
        "seconds": round(seconds, 4),
        "timeline": timeline(report, began, seconds),
        "difference": differs,
        "telemetry": facts(report),
    }
    print(json.dumps(record), flush=True)


def table(
    folder: str, test: str, daemons: list[str]
) -> tuple[float, float, str | None, dict[str, Any]]:
    """A test of one of the modules beside this file. Returns when the measure started, by the clock that the times of a
    report are of; the seconds from the making of the job to its finished table or file, so listing a folder of the
    bucket, reading footers or making the table of images are in them; the difference of the result from the expected
    one; and the report of the run.
    """
    from common import difference, read_expected
    from run import PREPARE

    # Only its own module, because what the others import would take memory from the run.
    (program,) = (program for (program, *_), tests in PREPARE.items() if test in tests)
    module = importlib.import_module(program.removesuffix(".py"))
    job = module.TESTS[test]
    registry = nt.RecorderRegistry()
    options: dict[str, Any] = {"threads": THREADS, "memory": MEMORY, "registry": registry}
    if daemons:
        named = (daemon.rpartition(":") for daemon in daemons)
        options["daemons"] = [(host, int(port)) for host, _, port in named]
    out = pathlib.Path(folder) / f"{test}.{job.output}"
    # What a run that was broken off has left.
    remove(out)
    began, start = time.time(), time.perf_counter()
    if job.output == "table":
        result = job.dataset().collect(**options)
    elif job.output == "parquet":
        nt.run([job.dataset().write_parquet(out)], **options)
    else:
        nt.run([job.dataset().write_zarr(out)], **options)
    seconds = time.perf_counter() - start
    if job.output == "parquet":
        result = pq.read_table(out)
    elif job.output == "zarr":
        result = module.read_grid(out)
    remove(out)
    return (
        began,
        seconds,
        difference(result, read_expected(test), job.keys),
        registry.report().to_dict(),
    )


def remove(output: pathlib.Path) -> None:
    """Removes a file or a folder, if it is there."""
    if output.is_dir():
        shutil.rmtree(output)
    else:
        output.unlink(missing_ok=True)


def satellite(
    folder: str, test: str, daemons: list[str]
) -> tuple[float, float, str | None, dict[str, Any]]:
    """The job of ``benchmarks/targets/season`` on the images in the bucket, as ``satellite.py`` prepared it. Returns
    what :func:`table` does, where the seconds are those of the program's ``main``, which makes the raster of
    the fields, plans, runs and writes both outputs."""
    from satellite import ADDRESS, PROGRAMS, folders, months, variables

    expected, out = folders(folder)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    os.environ |= variables(ADDRESS, out) | {
        "SEASON_THREADS": str(THREADS),
        # MEMORY in bytes, which is how the program takes it.
        "SEASON_MEMORY_LIMIT": "1500000000",
        "SEASON_REPORT": "1",
    }
    if daemons:
        os.environ["SEASON_DAEMONS"] = ",".join(daemons)
    # First, because the program has a module `job` of its own.
    sys.path.insert(0, str(PROGRAMS))
    import compare
    import engine_job

    printed = io.StringIO()
    began, start = time.time(), time.perf_counter()
    with contextlib.redirect_stdout(printed):
        engine_job.main()
    seconds = time.perf_counter() - start
    differs = compare.difference(out, expected, months())
    shutil.rmtree(out)
    return began, seconds, differs, json.loads(printed.getvalue())


def timeline(report: dict[str, Any], began: float, seconds: float) -> dict[str, float]:
    """When the run reached each point, in seconds from the start of the measure. The times of a daemon are by the
    clock of its pod, so they are as exact as the clocks of the nodes agree.

    - ``began``: nautilus started the run in this pod. Before it the program is made.
    - ``planned``: the last pod had its part of the plan and started its stages.
    - ``committed``: the last output was complete, which is when the work of the run is done.
    - ``ended``: this pod's stages had ended and it had let go of what they held.
    - ``returned``: the measure ends. Since ``ended`` every daemon has said that it is finished, and the
      connections to them are closed.

    A point is left out if the report has no event of it.
    """

    def at(micros: float) -> float:
        return round(micros / 1e6 - began, 3)

    def last(name: str) -> dict[str, float]:
        times = [event["at_micros"] for event in report["events"] if event["name"] == name]
        return {name.split(".")[1]: at(max(times))} if times else {}

    meta = report["meta"]
    return {
        "began": at(meta["started_at_micros"]),
        **last("run.planned"),
        **last("output.committed"),
        "ended": at(meta["ended_at_micros"]),
        "returned": round(seconds, 3),
    }


def facts(report: dict[str, Any]) -> list[dict[str, Any]]:
    """What the report of a run says of each of its processes, in seconds and bytes:

    - ``wall_seconds``: the run in that process. ``plan_seconds`` until its stages start and, with one thread,
      ``busy_seconds``, ``read_seconds`` and ``idle_seconds`` together are nearly all of it.
    - ``plan_seconds`` and ``idle_seconds``: by the values that the catalog gives for ``run.plan_micros`` and
      ``runtime.idle_micros``.
    - ``splits`` and ``rows_in``: its share, the splits it was dealt and the rows in them.
    - ``busy_seconds``: per stage, the time its thread spent in it, without reading local files.
    - ``read_seconds``: the time its thread spent reading local files.
    - ``cpu_user_seconds``, ``cpu_kernel_seconds`` and ``cpu_throttled_seconds``: the CPU time of all its
      threads in its own code and in the kernel, and how long its container was held back at its CPU limit.
      ``busy_seconds`` is the wall time of one thread in the stages; these also have the threads that take in
      what a store answers.
    - ``memory_wait_seconds``: how long its reader held a split back for memory.
    - ``bytes_sent`` and ``bytes_received``: what crossed to and from the other processes.
    - ``requests``, ``requests_repeated``, ``requests_open`` and ``longest_request_seconds``: the requests it sent
      to a store or a server, how many of them it had to send again, the most that were open at once, which is
      also the most connections it needed, and the longest that one took.
    - ``connections``: the connections it opened for them. The others it had from the run before.
    - ``lookups`` and ``longest_lookup_seconds``: how often it asked for the addresses of a server's name, and the
      longest that an answer took. A lookup that had not ended when the run did is counted and not timed.
    """
    processes: dict[str, dict[str, Any]] = {}

    def of(node: str) -> dict[str, Any]:
        new = {"name": node, "rows_in": 0, "busy_seconds": {}, "read_seconds": 0.0}
        return processes.setdefault(node, new)

    for row in report["summary"]["per_operator"]:
        process, stage = of(row["node"]), row["operator_id"]
        busy = process["busy_seconds"]
        busy[stage] = round(busy.get(stage, 0.0) + row["busy_micros_total"] / 1e6, 3)
        read = process["read_seconds"] + row["io_wait_micros_total"] / 1e6
        process["read_seconds"] = round(read, 3)
        if stage == "scan":
            process["rows_in"] += row["rows_in_total"]
    for event in report["events"]:
        if event["name"] == "run.planned":
            of(event["node"])["splits"] = event["fields"]["splits"]
    for row in report["operators"]:
        process = of(row["node"])
        for counter in row["counters"]:
            if counter["name"] in _COUNTERS:
                name, per = _COUNTERS[counter["name"]]
                process[name] = round(process.get(name, 0) + counter["value"] / per, 3)
            elif counter["name"] in _BY_LABEL:
                (label,) = counter["labels"].values()
                parts = process.setdefault(_BY_LABEL[counter["name"]], {})
                parts[label] = round(counter["value"] / 1e6, 3)
        for measure in (*row["gauges"], *row["histograms"]):
            if measure["name"] in _LARGEST:
                name, per = _LARGEST[measure["name"]]
                process[name] = round(max(process.get(name, 0), measure["max"] / per), 3)
    return list(processes.values())


if __name__ == "__main__":
    main()
