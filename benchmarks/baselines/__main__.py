"""In-pod entrypoint for baseline comparison runs:

python -m baselines dask <test> --scheduler tcp://dask-scheduler:8786 --expected-workers 4
python -m baselines single <engine> <test>
"""

from __future__ import annotations

import argparse
import json
import pathlib
import resource
import sys
import tempfile
import time
import traceback
from typing import Any


def _max_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _run_dask(test_name: str, scheduler: str, expected_workers: int) -> dict[str, Any]:
    from dask.distributed import Client

    from baselines.dask_jobs import DASK_TESTS

    job = DASK_TESTS[test_name]
    with Client(scheduler, timeout="60s") as client:
        client.wait_for_workers(expected_workers, timeout=120)
        with tempfile.TemporaryDirectory(prefix="dask-run-", dir="/tmp/bench-scratch") as tmp:
            workdir = pathlib.Path(tmp)
            t0 = time.perf_counter()
            result = job.run(client, workdir)
            elapsed = time.perf_counter() - t0
            worker_mem = {
                w: round(info["metrics"]["memory"] / (1024 * 1024), 1)
                for w, info in client.scheduler_info()["workers"].items()
            }
            diff = job.verify(workdir, result)
    return {
        "engine": "dask",
        "test": test_name,
        "pods": expected_workers,
        "seconds": elapsed,
        "difference": diff,
        "error": None,
        "peak_worker_mb": max(worker_mem.values(), default=0.0),
    }


def _run_single(engine: str, test_name: str) -> dict[str, Any]:
    from baselines.single_jobs import SINGLE_TESTS

    job = SINGLE_TESTS[engine][test_name]
    with tempfile.TemporaryDirectory(prefix="single-run-", dir="/tmp/bench-scratch") as tmp:
        workdir = pathlib.Path(tmp)
        t0 = time.perf_counter()
        result = job.run(workdir)
        elapsed = time.perf_counter() - t0
        rss = _max_rss_mb()
        diff = job.verify(workdir, result)
    return {
        "engine": engine,
        "test": test_name,
        "pods": 1,
        "seconds": elapsed,
        "difference": diff,
        "error": None,
        "peak_rss_mb": rss,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)

    p_dask = sub.add_parser("dask")
    p_dask.add_argument("test")
    p_dask.add_argument("--scheduler", default="tcp://dask-scheduler:8786")
    p_dask.add_argument("--expected-workers", type=int, required=True)

    p_single = sub.add_parser("single")
    p_single.add_argument("engine")
    p_single.add_argument("test")

    args = parser.parse_args()
    try:
        if args.mode == "dask":
            res = _run_dask(args.test, args.scheduler, args.expected_workers)
        else:
            res = _run_single(args.engine, args.test)
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        res = {
            "engine": "dask" if args.mode == "dask" else args.engine,
            "test": args.test,
            "pods": args.expected_workers if args.mode == "dask" else 1,
            "seconds": None,
            "difference": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
    print(json.dumps(res))


if __name__ == "__main__":
    main()
