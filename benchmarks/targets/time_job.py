"""Time one call of ``job(input)`` in a process of its own: ``time_job.py JOB_FILE INPUT [OPTIONS]``.

The runners of the ``parquet`` and ``zarr`` lines start this once per run. Those jobs take a third of a
second, so importing the libraries is left out of the time. Everything else is in it, up to the finished
Arrow table: opening the input, planning, starting threads. Memory is the peak of the whole process at the
end of the job, so it includes the imports but not the check of the result.

``OPTIONS`` is a JSON object of keyword arguments for ``job``. ``scale_out.py`` names the threads and the
worker daemons of a run with it. Those daemons are other processes, of which this program measures nothing.
"""

from __future__ import annotations

import importlib
import json
import os
import pathlib
import resource
import sys
import time

import pyarrow as pa
from measure import cpu_seconds, machine_cpu_seconds, process_usage


def main() -> None:
    file, source = pathlib.Path(sys.argv[1]), sys.argv[2]
    options = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    sys.path.insert(1, str(file.parent))
    job = importlib.import_module(file.stem).job
    machine, own = machine_cpu_seconds(), cpu_seconds(resource.getrusage(resource.RUSAGE_SELF))
    start = time.perf_counter()
    # The conversion is timed, so a job that returns something not yet computed gains nothing.
    result = pa.table(job(source, **options))
    wall = time.perf_counter() - start
    usage = resource.getrusage(resource.RUSAGE_SELF)
    cpu = cpu_seconds(usage) - own
    other = machine_cpu_seconds() - machine - cpu
    peak = process_usage(os.getpid())
    assert peak is not None
    if cpu_seconds(resource.getrusage(resource.RUSAGE_CHILDREN)):
        sys.exit("the job started other processes, whose memory this program does not see")
    difference = importlib.import_module("check").difference(result, source)
    record = {
        "wall_seconds": round(wall, 4),
        "cpu_seconds": round(cpu, 2),
        "peak_rss_bytes": usage.ru_maxrss,
        "peak_footprint_bytes": peak.peak_footprint,
        "other_cores_busy": round(other / wall, 2),
        "equal": difference is None,
        "difference": difference,
    }
    print("\n" + json.dumps(record))


if __name__ == "__main__":
    main()
