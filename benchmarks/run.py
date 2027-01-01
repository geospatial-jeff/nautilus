"""Run the benchmarks on the pods of a Kubernetes cluster: ``run.py --image IMAGE --store s3://BUCKET``.

It needs ``kubectl`` and only the standard library of Python. A call is safe to repeat: it makes what is missing, such as
the pods and the input in the bucket. All runs of a round come before those of the next, so that a machine that slows
down for a while slows every test alike.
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

    def set_up(self, image: str) -> None:
        """Makes the namespace, the secret and the pods as far as they are missing, and waits until all pods are ready
        with this image."""
        make = ("create", "--dry-run=client", "--output=yaml")
        self.kubectl("apply", "-f-", stdin=self.kubectl(*make, "namespace", self._namespace))
        if not self.kubectl("get", "secret", SECRET, "--ignore-not-found"):
            # From standard input, so that the secret is in no command line.
            key = "--from-file=secret=/dev/stdin"
            self.kubectl("create", "secret", "generic", SECRET, key, stdin=secrets.token_hex(32))
        pods = (pathlib.Path(__file__).parent / "pods.yaml").read_text()
        self.kubectl("apply", "-f-", stdin=pods.replace(f"image: {IMAGE}", f"image: {image}"))
        for name in ("statefulset/daemon", CALLER):
            self.kubectl("rollout", "status", name, "--timeout=300s")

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
    add("--pods", nargs="+", type=int, choices=range(1, DAEMONS + 2), default=[1, 2, 3, 4])
    add("--runs", type=int, default=3, help="of each test on each number of pods")
    add("--context", help="of kubectl; without it the current one")
    add("--namespace", default="nautilus-tests")
    parsed = parser.parse_args()

    cluster = Cluster(parsed.context, parsed.namespace, parsed.store)
    runs: dict[tuple[str, int], list[dict[str, Any]]] = {
        (test, pods): [] for test in parsed.tests for pods in parsed.pods
    }
    try:
        cluster.set_up(parsed.image)
        cluster.jobs("prepare", *parsed.tests)
        for _ in range(parsed.runs):
            for (test, pods), results in runs.items():
                results.append(cluster.run(test, pods))
                print(f"{test} on {pods}: {results[-1]['seconds']:.2f}", file=sys.stderr)
    except subprocess.CalledProcessError as failed:
        # What went wrong is on standard error already: kubectl and the pod have written it there.
        sys.exit(failed.returncode)

    medians = {}
    for (test, pods), results in runs.items():
        seconds = [result["seconds"] for result in results]
        medians[test, pods] = statistics.median(seconds)
        line = {
            "test": test,
            "pods": pods,
            "image": parsed.image,
            "seconds": medians[test, pods],
            "seconds_range": [min(seconds), max(seconds)],
            "difference": next(filter(None, (result["difference"] for result in results)), None),
            "runs": results,
        }
        print(json.dumps(line))

    print(f"\n{'seconds':<22}" + "".join(f"{pods:>8}" for pods in parsed.pods), file=sys.stderr)
    for test in parsed.tests:
        cells = "".join(f"{medians[test, pods]:>8.2f}" for pods in parsed.pods)
        print(f"{test:<22}{cells}", file=sys.stderr)
    wrong = [test for (test, _), results in runs.items() if any(r["difference"] for r in results)]
    if wrong:
        sys.exit(f"wrong results: {', '.join(dict.fromkeys(wrong))}")


if __name__ == "__main__":
    main()
