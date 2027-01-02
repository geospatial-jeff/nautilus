"""Run the benchmarks on the pods of a Kubernetes cluster: ``run.py --image IMAGE --store s3://BUCKET``.

It needs ``kubectl`` and only the standard library of Python. A call is safe to repeat: it makes what is missing, such
as the pods and the input in the bucket. All runs of a round come before those of the next, so that a machine that
slows down for a while slows every test alike.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import secrets
import statistics
import subprocess
import sys
from typing import Any

from jobs import TESTS

#: As ``pods.yaml`` names them.
CALLER, DAEMONS, IMAGE, SECRET = "deployment/caller", 3, "nautilus:tests", "nautilus-cluster-secret"


class Cluster:
    """The pods of the benchmarks, in one namespace of one cluster."""

    def __init__(self, context: str | None, namespace: str, store: str) -> None:
        self._kubectl = ["kubectl", *(["--context", context] if context else [])]
        self._namespace = namespace
        self._store = store

    def kubectl(self, *arguments: str, stdin: str | None = None) -> str:
        """What ``kubectl`` prints, for the namespace. Raises ``CalledProcessError`` if it fails."""
        command = [*self._kubectl, "--namespace", self._namespace, *arguments]
        done = subprocess.run(command, input=stdin, stdout=subprocess.PIPE, text=True, check=True)
        return done.stdout

    def set_up(self, image: str, daemons: int = DAEMONS) -> None:
        """Makes the namespace, the secret and the pods as far as they are missing, scales the daemon StatefulSet to
        ``daemons`` replicas, and waits until all pods are ready with this image."""
        make = ("create", "--dry-run=client", "--output=yaml")
        self.kubectl("apply", "-f-", stdin=self.kubectl(*make, "namespace", self._namespace))
        if not self.kubectl("get", "secret", SECRET, "--ignore-not-found"):
            # From standard input, so that the secret is in no command line.
            key = "--from-file=secret=/dev/stdin"
            self.kubectl("create", "secret", "generic", SECRET, key, stdin=secrets.token_hex(32))
        pods = (pathlib.Path(__file__).parent / "pods.yaml").read_text()
        pods = pods.replace(f"image: {IMAGE}", f"image: {image}")
        pods = pods.replace(f"  replicas: {DAEMONS}\n", f"  replicas: {daemons}\n", 1)
        self.kubectl("apply", "-f-", stdin=pods)
        for name in ("statefulset/daemon", CALLER):
            self.kubectl("rollout", "status", name, "--timeout=600s")

    def jobs(self, *arguments: str) -> str:
        """What ``python -m jobs`` prints in the calling pod."""
        store = f"TESTS_STORE={self._store}"
        return self.kubectl("exec", CALLER, "--", "env", store, "python", "-m", "jobs", *arguments)

    def run(self, test: str, pods: int) -> dict[str, Any]:
        daemons = [f"daemon-{number}.daemons:9000" for number in range(pods - 1)]
        result: dict[str, Any] = json.loads(self.jobs("run", test, *daemons))
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    add = parser.add_argument
    add("--image", required=True, help="what `Dockerfile` builds, where the nodes can pull it")
    add("--store", required=True, help="a bucket, or a folder in one, that the pods may write to")
    add("--tests", nargs="+", choices=TESTS, default=list(TESTS), metavar="TEST")
    add("--pods", nargs="+", type=int, default=[1, 2, 3, 4])
    add("--runs", type=int, default=3, help="of each test on each number of pods")
    add("--context", help="of kubectl; without it the current one")
    add("--namespace", default="nautilus-tests")
    parsed = parser.parse_args()
    if any(p < 1 for p in parsed.pods):
        parser.error("--pods values must be >= 1")

    cluster = Cluster(parsed.context, parsed.namespace, parsed.store)
    runs: dict[tuple[str, int], list[dict[str, Any]]] = {
        (test, pods): [] for test in parsed.tests for pods in parsed.pods
    }
    failed = False
    cluster.set_up(parsed.image, daemons=max(max(parsed.pods) - 1, DAEMONS))
    cluster.jobs("prepare", *parsed.tests)
    for _ in range(parsed.runs):
        for (test, pods), results in runs.items():
            try:
                results.append(cluster.run(test, pods))
            except subprocess.CalledProcessError:
                # The pod has written what went wrong to standard error.
                print(f"{test} on {pods}: a run failed", file=sys.stderr)
                failed = True

    for (test, pods), results in runs.items():
        if not results:
            continue
        seconds = [result["seconds"] for result in results]
        line = {
            "test": test,
            "pods": pods,
            "image": parsed.image,
            "seconds": statistics.median(seconds),
            "seconds_range": [min(seconds), max(seconds)],
            "difference": next(filter(None, (result["difference"] for result in results)), None),
            "runs": results,
        }
        print(json.dumps(line))
        print(
            f"{test} on {pods}: {line['seconds']:.2f} {line['difference'] or ''}", file=sys.stderr
        )
        failed |= line["difference"] is not None
    sys.exit(int(failed))


if __name__ == "__main__":
    main()
