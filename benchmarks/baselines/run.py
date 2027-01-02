"""Host-side Kubernetes runner for open-source baseline benchmarks (Dask + Xarray + single-node tools).

Uses only Python stdlib + kubectl (mirroring ``benchmarks/run.py``). Applies ``benchmarks/baselines/pods.yaml``
into namespace ``dask-tests``, scales the Dask worker StatefulSet per pod count, executes tests in ``deployment/runner``,
handles OOMs/failures cleanly without aborting the sweep, and emits one JSONL summary per ``(engine, test, pods)``.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import subprocess
import sys
import time
from typing import Any

IMAGE_PLACEHOLDER = "nautilus:baselines"

ALL_DASK_TESTS = [
    "zone-revenue",
    "airport-pickups",
    "trips-od-matrix",
    "clickbench-regions",
    "network-traffic",
    "high-fare-trips",
    "zonal-temperature",
    "temperature-extremes-s3",
    "monthly-means",
    "satellite-s3",
    "icechunk-roms-s3",
    "icechunk-noaa-ohc",
]

ALL_SINGLE_SPECS: list[tuple[str, str]] = [
    ("duckdb", "zone-revenue"),
    ("duckdb", "airport-pickups"),
    ("duckdb", "trips-od-matrix"),
    ("duckdb", "clickbench-regions"),
    ("duckdb", "network-traffic"),
    ("duckdb", "high-fare-trips"),
    ("polars", "zone-revenue"),
    ("polars", "airport-pickups"),
    ("polars", "trips-od-matrix"),
    ("polars", "clickbench-regions"),
    ("polars", "network-traffic"),
    ("polars", "high-fare-trips"),
    ("zarr-numpy", "zonal-temperature"),
    ("zarr-numpy", "temperature-extremes-s3"),
    ("rasterio", "monthly-means"),
    ("rasterio", "ndvi-cog"),
    ("rasterio", "satellite-s3"),
    ("icechunk-zarr", "icechunk-roms-s3"),
    ("icechunk-zarr", "icechunk-noaa-ohc"),
]


class Cluster:
    def __init__(self, context: str | None, namespace: str, store: str) -> None:
        self._kubectl = ["kubectl", *(["--context", context] if context else [])]
        self._namespace = namespace
        self._store = store

    def kubectl(
        self, *args: str, stdin: str | None = None, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        cmd = [*self._kubectl, "--namespace", self._namespace, *args]
        return subprocess.run(cmd, input=stdin, capture_output=True, text=True, check=check)

    def set_up(self, image: str, workers: int, *, need_scheduler: bool) -> None:
        ns_yaml = self.kubectl(
            "create", "--dry-run=client", "--output=yaml", "namespace", self._namespace
        ).stdout
        self.kubectl("apply", "-f-", stdin=ns_yaml)
        pods = (pathlib.Path(__file__).parent / "pods.yaml").read_text()
        pods = pods.replace(f"image: {IMAGE_PLACEHOLDER}", f"image: {image}")
        pods = pods.replace("  replicas: 4\n", f"  replicas: {workers}\n", 1)
        if not need_scheduler:
            pods = pods.replace("  replicas: 1\n", "  replicas: 0\n", 1)
        self.kubectl("apply", "-f-", stdin=pods)
        self.kubectl("rollout", "status", "deployment/runner", "--timeout=600s")
        if need_scheduler:
            self.kubectl("rollout", "status", "deployment/dask-scheduler", "--timeout=600s")
        if workers > 0:
            self.kubectl("rollout", "status", "statefulset/dask-worker", "--timeout=600s")

    def scale_workers(self, workers: int) -> None:
        self.kubectl("scale", "statefulset/dask-worker", f"--replicas={workers}")
        if workers > 0:
            self.kubectl("rollout", "status", "statefulset/dask-worker", "--timeout=600s")
        else:
            # Wait for workers to terminate so runner has the node cleanly in single mode.
            for _ in range(30):
                out = self.kubectl(
                    "get", "pods", "-l", "app.kubernetes.io/component=worker", "-o", "name"
                ).stdout
                if not out.strip():
                    break
                time.sleep(2)

    def restart_dask(self, workers: int) -> None:
        """Restart scheduler and workers cleanly (e.g. after an OOM or between pod scales)."""
        self.kubectl("rollout", "restart", "deployment/dask-scheduler")
        self.kubectl("rollout", "status", "deployment/dask-scheduler", "--timeout=300s")
        if workers > 0:
            self.kubectl("rollout", "restart", "statefulset/dask-worker")
            self.kubectl("rollout", "status", "statefulset/dask-worker", "--timeout=300s")

    def exec_baseline(self, *args: str, timeout: int = 600) -> dict[str, Any]:
        cmd = [
            *self._kubectl,
            "--namespace",
            self._namespace,
            "exec",
            "deployment/runner",
            "--",
            "env",
            f"TESTS_STORE={self._store}",
            "python",
            "-m",
            "baselines",
            *args,
        ]
        try:
            done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {
                "seconds": None,
                "difference": None,
                "error": f"TimeoutExpired after {timeout}s",
            }
        if done.returncode != 0:
            # Exit 137 = OOMKilled in the runner container
            err = (
                done.stderr.strip().splitlines()[-1]
                if done.stderr.strip()
                else f"exit code {done.returncode}"
            )
            if done.returncode == 137:
                err = f"OOMKilled (exit 137): {err}"
            # Ensure runner deployment is healthy again if OOMKilled
            self.kubectl("rollout", "status", "deployment/runner", "--timeout=300s", check=False)
            return {"seconds": None, "difference": None, "error": err}
        lines = [line for line in done.stdout.splitlines() if line.strip()]
        if not lines:
            return {
                "seconds": None,
                "difference": None,
                "error": f"empty output: {done.stderr.strip()[-300:]}",
            }
        return dict(json.loads(lines[-1]))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Dask distributed or single-node baseline benchmarks on K8s"
    )
    parser.add_argument("--mode", choices=["dask", "single"], required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--store", required=True)
    parser.add_argument("--context", help="kubectl context")
    parser.add_argument("--namespace", default="dask-tests")
    parser.add_argument("--pods", nargs="+", type=int, default=[1, 4, 8, 16])
    parser.add_argument("--tests", nargs="+", help="Subset of test names")
    parser.add_argument(
        "--engines",
        nargs="+",
        choices=["duckdb", "polars", "zarr-numpy", "rasterio", "icechunk-zarr"],
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    cluster = Cluster(args.context, args.namespace, args.store)

    if args.mode == "dask":
        tests = args.tests or ALL_DASK_TESTS
        pods_list = sorted(args.pods)
        cluster.set_up(args.image, workers=pods_list[0], need_scheduler=True)
        for pods in pods_list:
            print(f"=== Dask sweep: {pods} worker pod(s) ===", file=sys.stderr, flush=True)
            cluster.scale_workers(pods)
            for test in tests:
                results: list[dict[str, Any]] = []
                for r in range(args.runs):
                    res = cluster.exec_baseline(
                        "dask", test, "--expected-workers", str(pods), timeout=args.timeout
                    )
                    res.setdefault("engine", "dask")
                    res.setdefault("test", test)
                    res.setdefault("pods", pods)
                    results.append(res)
                    if res.get("error"):
                        print(
                            f"  dask {test} ({pods}p) run {r+1}: ERROR {res['error']}",
                            file=sys.stderr,
                            flush=True,
                        )
                        # Restart Dask cluster so subsequent tests start with fresh workers
                        cluster.restart_dask(pods)
                        break
                    print(
                        f"  dask {test} ({pods}p) run {r+1}: {res['seconds']:.2f}s"
                        f" (diff={res['difference']}, peak_worker={res.get('peak_worker_mb')}MB)",
                        file=sys.stderr,
                        flush=True,
                    )
                ok = [x["seconds"] for x in results if x.get("seconds") is not None]
                summary = {
                    "engine": "dask",
                    "test": test,
                    "pods": pods,
                    "image": args.image,
                    "seconds": statistics.median(ok) if ok else None,
                    "seconds_range": [min(ok), max(ok)] if ok else None,
                    "difference": next(
                        (x["difference"] for x in results if x.get("difference")), None
                    ),
                    "error": next((x["error"] for x in results if x.get("error")), None),
                    "runs": results,
                }
                print(json.dumps(summary), flush=True)
    else:
        specs = ALL_SINGLE_SPECS
        if args.engines:
            specs = [s for s in specs if s[0] in args.engines]
        if args.tests:
            specs = [s for s in specs if s[1] in args.tests]
        cluster.set_up(args.image, workers=0, need_scheduler=False)
        for engine, test in specs:
            results = []
            for r in range(args.runs):
                res = cluster.exec_baseline("single", engine, test, timeout=args.timeout)
                res.setdefault("engine", engine)
                res.setdefault("test", test)
                res.setdefault("pods", 1)
                results.append(res)
                if res.get("error"):
                    print(
                        f"  {engine} {test} run {r+1}: ERROR {res['error']}",
                        file=sys.stderr,
                        flush=True,
                    )
                    break
                print(
                    f"  {engine} {test} run {r+1}: {res['seconds']:.2f}s"
                    f" (diff={res['difference']}, rss={res.get('peak_rss_mb')}MB)",
                    file=sys.stderr,
                    flush=True,
                )
            ok = [x["seconds"] for x in results if x.get("seconds") is not None]
            summary = {
                "engine": engine,
                "test": test,
                "pods": 1,
                "image": args.image,
                "seconds": statistics.median(ok) if ok else None,
                "seconds_range": [min(ok), max(ok)] if ok else None,
                "difference": next((x["difference"] for x in results if x.get("difference")), None),
                "error": next((x["error"] for x in results if x.get("error")), None),
                "runs": results,
            }
            print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
