"""Run the cluster tests on the pods of a Kubernetes cluster:
``run.py --image IMAGE --store ADDRESS [--pods 1 2 3 4] [--tests ...]``.
``README.md`` says what the tests are, what a call makes in the cluster and what it prints.

A call must be safe to repeat: whatever it makes, it makes only if that is missing, so that a second call finds
the pods and the files in the store and only runs. What a call with another ``--image`` changes is the image of
the pods, and nothing that took long to copy is copied again for it. All runs of one round come
before those of the next, so that a machine that slows down for a while slows every test alike.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import secrets
import statistics
import subprocess
import sys
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
#: The volume of the calling pod, and where the image has the programs of this folder.
DATA, PROGRAMS = "/data", "/tests/cluster"
#: Per call that puts the input of some tests in the store, the tests it does so for.
PREPARE = {
    ("trips.py", "prepare"): [
        "zone-revenue",
        "trip-minutes",
        "airport-pickups",
        "congestion-surcharge",
    ],
    ("traffic.py", "prepare"): ["network-traffic", "address-traffic"],
    ("climate.py", "prepare"): ["zonal-temperature", "temperature-extremes"],
    ("satellite.py", "prepare", DATA): ["satellite-images"],
    ("moisture.py", "prepare"): ["crop-moisture"],
    ("monthly.py", "prepare"): ["monthly-means"],
}
TESTS = [test for tests in PREPARE.values() for test in tests]
#: As ``pods.yaml`` names them.
CALLER, DAEMONS, IMAGE, SECRET = "caller", 3, "nautilus:tests", "nautilus-cluster-secret"
#: What the network stack of a pod counts, as the files ``snmp`` and ``netstat`` of ``/proc/net`` name it, and the
#: name it has in a record.
_SOCKETS = {
    "Tcp.ActiveOpens": "opened",
    "Tcp.PassiveOpens": "accepted",
    "Tcp.AttemptFails": "failed_to_open",
    "Tcp.EstabResets": "reset",
    "TcpExt.TCPAbortOnData": "data_after_close",
    "Tcp.RetransSegs": "segments_resent",
    "Udp.OutDatagrams": "datagrams_sent",
    "Udp.InDatagrams": "datagrams_received",
}


class Cluster:
    """``kubectl`` for one namespace of one cluster."""

    def __init__(self, context: str | None, namespace: str, store: str) -> None:
        self._command = [
            "kubectl",
            *(["--context", context] if context else []),
            "--namespace",
            namespace,
        ]
        self.namespace = namespace
        #: Starts a program of this folder in the calling pod, which ``common.py`` gets the bucket of
        #: ``--store`` for from this variable.
        self._python = ["env", f"TESTS_STORE={store}", "python"]

    def kubectl(
        self, *arguments: str, stdin: str | None = None, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        done = subprocess.run(
            [*self._command, *arguments], input=stdin, capture_output=True, text=True
        )
        if check and done.returncode:
            sys.exit(f"kubectl {' '.join(arguments)} failed:\n{done.stderr.strip()}")
        return done

    def set_up(self, image: str) -> str:
        """Makes the namespace, the secret and the pods, if they are not there, has the pods take ``image`` if they
        run one of another name, and waits until all are ready. Returns the digest of the image that the pods run.
        An image that was built again under the name that the pods started from is not taken, because the cluster
        sees no change.
        """
        namespace = self.kubectl(
            "create", "namespace", self.namespace, "--dry-run=client", "--output=yaml"
        )
        self.kubectl("apply", "--filename=-", stdin=namespace.stdout)
        # From standard input, so that the secret is in no command line.
        if self.kubectl("get", "secret", SECRET, check=False).returncode:
            made = ["create", "secret", "generic", SECRET, "--from-file=secret=/dev/stdin"]
            self.kubectl(*made, stdin=secrets.token_hex(32))
        pods = (HERE / "pods.yaml").read_text().replace(f"image: {IMAGE}", f"image: {image}")
        self.kubectl("apply", "--filename=-", stdin=pods)
        self.kubectl("rollout", "status", "statefulset/daemon", "--timeout=300s")
        return self._one_image()

    def _one_image(self) -> str:
        """Waits until the pods are ready and run one image, and returns its digest. The calling pod takes another
        image in place, so that it keeps its volume, and does so a moment after ``apply`` returns: until then it is
        ready with the image it had."""
        ours = "--selector=app.kubernetes.io/name=nautilus-tests"
        digests = '{range .items[*]}{.status.containerStatuses[0].imageID}{"\\n"}{end}'
        for _ in range(150):
            ready = ["wait", "--for=condition=Ready", "pod", ours, "--timeout=2s"]
            waited = self.kubectl(*ready, check=False)
            found = self.kubectl("get", "pods", ours, f"--output=jsonpath={digests}")
            running = set(found.stdout.split())
            if not waited.returncode and len(running) == 1:
                return running.pop()
            time.sleep(2)
        sys.exit(
            f"the pods do not come to run one image: delete the namespace {self.namespace} and call again"
        )

    def prepare(self, tests: list[str]) -> None:
        """Has the calling pod copy to the store the input of these tests that it lacks. The files go from the servers
        that publish them to the store and never pass this machine."""
        for (program, *arguments), needed_by in PREPARE.items():
            if not set(tests) & set(needed_by):
                continue
            print(f"{program}: copying what the store lacks", file=sys.stderr, flush=True)
            command = [*self._python, f"{PROGRAMS}/{program}", *arguments]
            done = self.kubectl("exec", CALLER, "--", *command, check=False)
            if done.returncode:
                sys.exit(f"{program} failed:\n{done.stderr.strip()[-2000:]}")
            print(done.stderr.strip(), file=sys.stderr, flush=True)

    def run(self, test: str, pods: int) -> dict[str, Any]:
        """One run of a test on this many pods: what ``job.py`` printed and, as ``sockets``, what the network
        stack of each pod of the run counted meanwhile (:meth:`sockets`); or ``failed`` with what ``job.py`` said
        instead."""
        names = [f"daemon-{number}" for number in range(pods - 1)]
        job = [
            *self._python,
            f"{PROGRAMS}/job.py",
            DATA,
            test,
            *(f"{name}.daemons:9000" for name in names),
        ]
        before = self.sockets([CALLER, *names])
        done = self.kubectl("exec", CALLER, "--", *job, check=False)
        after = self.sockets([CALLER, *names])
        lines = done.stdout.strip().splitlines()
        if done.returncode or not lines:
            return {
                "test": test,
                "pods": pods,
                "failed": (done.stderr or done.stdout).strip()[-2000:],
            }
        record: dict[str, Any] = json.loads(lines[-1])
        record["sockets"] = [
            {"pod": pod, **{name: count - before[pod][name] for name, count in counts.items()}}
            for pod, counts in after.items()
        ]
        return record

    def sockets(self, pods: list[str]) -> dict[str, dict[str, int]]:
        """What the network stack of each of these pods has counted since the pod started, under the names of
        ``_SOCKETS``. A pod has a network stack of its own, so the difference of two calls is what the pod did
        between them, whichever of its processes did it and whoever dialed it: a daemon is also dialed by the
        probe of ``pods.yaml`` every 2 seconds, and each of those connections counts as one ``accepted`` and one
        ``reset``. ``data_after_close`` counts nearly every connection to S3: a pod closes one without waiting
        for the server's answer to the closing message of TLS, which then arrives at a closed connection.
        """

        def of(pod: str) -> dict[str, int]:
            files = self.kubectl("exec", pod, "--", "cat", "/proc/net/snmp", "/proc/net/netstat")
            lines = files.stdout.splitlines()
            counts: dict[str, int] = {}
            # Each kind of count has two lines that start with its name: one of names and one of values.
            for names, values in zip(lines[::2], lines[1::2], strict=True):
                kind = names.split(":")[0]
                for name, value in zip(names.split()[1:], values.split()[1:], strict=True):
                    if f"{kind}.{name}" in _SOCKETS:
                        counts[_SOCKETS[f"{kind}.{name}"]] = int(value)
            return counts

        with concurrent.futures.ThreadPoolExecutor(len(pods)) as together:
            return dict(zip(pods, together.map(of, pods), strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--tests",
        nargs="+",
        choices=TESTS,
        metavar="TEST",
        default=TESTS,
        help=f"any of {', '.join(TESTS)}; without it all",
    )
    parser.add_argument(
        "--pods",
        nargs="+",
        type=int,
        choices=range(1, DAEMONS + 2),
        default=[1, 2, 3, 4],
        metavar="N",
    )
    parser.add_argument("--runs", type=int, default=3, help="of each test on each number of pods")
    parser.add_argument(
        "--image", required=True, help="what ``Dockerfile`` builds, where the nodes can pull it"
    )
    parser.add_argument(
        "--store",
        metavar="ADDRESS",
        required=True,
        help="a bucket, or a folder in one, that the cluster lets the pods read and write, as s3://BUCKET[/FOLDER]",
    )
    parser.add_argument("--context", help="of kubectl; without it the current one")
    parser.add_argument("--namespace", default="nautilus-tests")
    parsed = parser.parse_args()

    tests = parsed.tests
    if not parsed.store.startswith("s3://"):
        parser.error("--store is an address as s3://BUCKET[/FOLDER]")
    cluster = Cluster(parsed.context, parsed.namespace, parsed.store)
    image = cluster.set_up(parsed.image)
    cluster.prepare(tests)
    runs: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for _ in range(parsed.runs):
        for test in tests:
            for pods in parsed.pods:
                record = cluster.run(test, pods)
                runs.setdefault((test, pods), []).append(record)
                print(
                    f"{test} on {pods}: {record.get('seconds', 'failed')}",
                    file=sys.stderr,
                    flush=True,
                )

    wrong = False
    medians: dict[tuple[str, int], float] = {}
    for (test, pods), records in runs.items():
        seconds = [record["seconds"] for record in records if "seconds" in record]
        failures = [record["failed"] for record in records if "failed" in record]
        differences = [record["difference"] for record in records if record.get("difference")]
        line: dict[str, Any] = {"test": test, "pods": pods, "image": image}
        if seconds:
            medians[test, pods] = statistics.median(seconds)
            line |= {"seconds": medians[test, pods], "seconds_range": [min(seconds), max(seconds)]}
        if failures:
            line["failed"] = failures[0]
        line |= {"difference": differences[0] if differences else None, "runs": records}
        wrong = wrong or bool(failures or differences)
        print(json.dumps(line), flush=True)

    header = "".join(f"{f'{pods} pods' if pods > 1 else '1 pod':>10}" for pods in parsed.pods)
    width = max(len(test) for test in tests) + 2
    print(f"\n{'seconds':<{width}}{header}", file=sys.stderr)
    for test in tests:
        cells = (medians.get((test, pods)) for pods in parsed.pods)
        row = "".join(f"{cell:>10.2f}" if cell is not None else f"{'failed':>10}" for cell in cells)
        print(f"{test:<{width}}{row}", file=sys.stderr)
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
