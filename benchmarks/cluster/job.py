"""Run one cluster test once in this pod and print one JSON line about it: ``job.py FOLDER TEST [HOST:PORT ...]``.

This pod divides the run among itself and the daemons that are named, which must find the input that this pod
finds. Without a daemon it does the run alone.

``seconds`` is the run alone: importing nautilus and comparing the result are not in it, and :func:`sums` and
:func:`satellite` say where it starts and ends. ``difference`` is ``null`` if the result is the expected one, and
names the first difference otherwise. ``telemetry`` is what nautilus recorded of each process (:func:`facts`).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import shutil
import sys
import time
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import nautilus as nt
from nautilus import col

#: Of the process that calls. The daemons get theirs from their ``args`` in ``pods.yaml``, and a pod with more
#: threads is dealt more of a run: keep the two the same.
THREADS, MEMORY = 1, "1500MB"
#: The test whose job is the program of ``benchmarks/targets/season``, and where the pod ``images`` serves its
#: files.
SATELLITE, IMAGES = "satellite-images", "http://images:8000/sentinel-cogs"

#: The counters of a report that a record keeps for each process, the name it has there, and what divides it.
_COUNTERS = {
    "memory.wait_micros": ("memory_wait_seconds", 1e6),
    "transport.bytes_sent": ("bytes_sent", 1),
    "transport.bytes_received": ("bytes_received", 1),
}


def main() -> None:
    folder, test, daemons = sys.argv[1], sys.argv[2], sys.argv[3:]
    run = satellite if test == SATELLITE else sums
    seconds, differs, report = run(folder, test, daemons)
    record = {
        "test": test,
        "pods": 1 + len(daemons),
        "seconds": round(seconds, 4),
        "difference": differs,
        "telemetry": facts(report),
    }
    print(json.dumps(record), flush=True)


def sums(folder: str, test: str, daemons: list[str]) -> tuple[float, str | None, dict[str, Any]]:
    """The sum and the count of ``value`` by ``key`` over the input that ``generate.py`` wrote for a test, which
    the daemons must have under the same ``folder``. Returns the seconds from the call to the finished table, the
    difference of the table from the expected one, and the report of the run."""
    value = col("value")
    totals = (
        nt.read_parquet(f"{folder}/{test}/input")
        .group_by("key")
        .agg(total=value.sum(), n=value.count())
    )
    registry = nt.RecorderRegistry()
    options: dict[str, Any] = {"threads": THREADS, "memory": MEMORY, "registry": registry}
    if daemons:
        named = (daemon.rpartition(":") for daemon in daemons)
        options["daemons"] = [(host, int(port)) for host, _, port in named]
    start = time.perf_counter()
    result = totals.collect(**options)
    seconds = time.perf_counter() - start
    expected = pq.read_table(f"{folder}/{test}/expected.parquet")
    return seconds, difference(result, expected), registry.report().to_dict()


def satellite(
    folder: str, test: str, daemons: list[str]
) -> tuple[float, str | None, dict[str, Any]]:
    """The job of ``benchmarks/targets/season`` on the images that the pod ``images`` serves, with the program,
    the manifest and the reference that ``run.py`` put in ``folder/satellite``. Returns the seconds of the
    program's ``main``, which makes the raster of the fields, plans, runs and writes both outputs; the difference
    of the outputs from the reference; and the report of the run."""
    home = pathlib.Path(folder) / "satellite"
    out = home / "out"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    os.environ |= {
        "SEASON_MANIFEST": str(home / "manifest.json"),
        "SEASON_BASE_URL": IMAGES,
        "SEASON_OUT": str(out),
        "SEASON_THREADS": str(THREADS),
        # MEMORY in bytes, which is how the program takes it.
        "SEASON_MEMORY_LIMIT": "1500000000",
        "SEASON_REPORT": "1",
    }
    if daemons:
        os.environ["SEASON_DAEMONS"] = ",".join(daemons)
    # Neither is in the image: `run.py` copied them to this pod, with the numpy and zarr that they import.
    sys.path.insert(0, str(home / "program"))
    import compare
    import engine_job

    printed = io.StringIO()
    start = time.perf_counter()
    with contextlib.redirect_stdout(printed):
        engine_job.main()
    seconds = time.perf_counter() - start
    scenes = json.loads((home / "manifest.json").read_text())["scenes"]
    differs = compare.difference(out, home / "reference", sorted({s["month"] for s in scenes}))
    shutil.rmtree(out)
    return seconds, differs, json.loads(printed.getvalue())


def difference(result: pa.Table, expected: pa.Table) -> str | None:
    """The first difference between a result and the expected one, or ``None``. The rows of a result may be in
    any order; the expected ones are sorted by key."""
    if set(result.column_names) != set(expected.column_names):
        return f"columns {result.column_names}, expected {expected.column_names}"
    if result.num_rows != expected.num_rows:
        return f"{result.num_rows} rows, expected {expected.num_rows}"
    result = result.sort_by("key")
    for name in expected.column_names:
        want = expected[name].combine_chunks()
        got = result[name].combine_chunks().cast(want.type)
        # A null differs too: no expected value is null, and without this a null would be passed over.
        differs = pc.index(pc.fill_null(pc.equal(got, want), False), pa.scalar(False)).as_py()
        if differs >= 0:
            return f"{name} of key {expected['key'][differs]}: {got[differs]}, expected {want[differs]}"
    return None


def facts(report: dict[str, Any]) -> list[dict[str, Any]]:
    """What the report of a run says of each of its processes, in seconds and bytes:

    - ``plan_seconds``: from the start of the run in that process until its stages start. For this pod it
      includes dialing the daemons and waiting until they are ready.
    - ``splits`` and ``rows_in``: its share, the splits it was dealt and the rows it decoded.
    - ``busy_seconds``: per stage, the time its thread spent in it, without reading the files.
    - ``read_seconds``: the time its thread spent reading the files.
    - ``memory_wait_seconds``: how long its reader held a split back for memory.
    - ``bytes_sent`` and ``bytes_received``: what crossed to and from the other processes.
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
            fields = event["fields"]
            of(event["node"]).update(
                plan_seconds=fields["plan_micros"] / 1e6, splits=fields["splits"]
            )
    for row in report["operators"]:
        process = of(row["node"])
        for counter in row["counters"]:
            if counter["name"] in _COUNTERS:
                name, per = _COUNTERS[counter["name"]]
                process[name] = round(process.get(name, 0) + counter["value"] / per, 3)
    return list(processes.values())


if __name__ == "__main__":
    main()
