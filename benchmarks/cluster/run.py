"""Run the cluster tests on the pods of a Kubernetes cluster:
``run.py [--pods 1 2 3 4] [--tests ...] [--images FOLDER]``.
``README.md`` says what the tests are, what a call makes in the cluster and what it prints.

A call must be safe to repeat: whatever it makes, it makes only if that is missing, so that a second call finds
the pods and their inputs and only runs. All runs of one round come before those of the next, so that a machine
that slows down for a while slows every test alike.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import pathlib
import secrets
import statistics
import subprocess
import sys
import tarfile
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
TESTS = ["few-keys", "many-keys", "sorted-keys", "uneven-splits"]
#: As ``pods.yaml`` names them.
CALLER, DAEMONS, IMAGE, SECRET = "caller", 3, "nautilus:tests", "nautilus-cluster-secret"
#: Where every pod has the inputs.
DATA = "/data"
#: The test that ``generate.py`` writes no input for: the job of ``benchmarks/targets/season`` at its scale S, the
#: one of its two scales that takes about as long on one pod as the other tests. Its files are real images, which
#: ``--images`` names. ``PROGRAM`` is what the calling pod needs of that folder.
SATELLITE, SEASON, SCALE = "satellite-images", HERE.parent / "targets" / "season", "S"
PROGRAM = ("engine_job.py", "job.py", "user_code.py", "compare.py")
#: Runs in the pod of the images and writes what ``Cluster._send_images`` sends to the folder it is given: for
#: each stretch of a file a line of JSON with the file's name and size, where the stretch starts and how many
#: bytes it has, and then those bytes.
_RECEIVE = """
import json, os, sys
source = sys.stdin.buffer
while line := source.readline():
    stretch = json.loads(line)
    path = os.path.join(sys.argv[1], stretch["key"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "r+b" if os.path.exists(path) else "w+b") as file:
        file.truncate(stretch["size"])
        file.seek(stretch["start"])
        left = stretch["bytes"]
        while left:
            block = source.read(min(left, 1 << 20))
            if not block:
                sys.exit("the stream ended early")
            file.write(block)
            left -= len(block)
"""


class Cluster:
    """``kubectl`` for one namespace of one cluster."""

    def __init__(self, context: str | None, namespace: str) -> None:
        self._command = [
            "kubectl",
            *(["--context", context] if context else []),
            "--namespace",
            namespace,
        ]
        self.namespace = namespace

    def kubectl(
        self, *arguments: str, stdin: str | None = None, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        done = subprocess.run(
            [*self._command, *arguments], input=stdin, capture_output=True, text=True
        )
        if check and done.returncode:
            sys.exit(f"kubectl {' '.join(arguments)} failed:\n{done.stderr.strip()}")
        return done

    def python(
        self, pod: str, program: pathlib.Path, *arguments: str
    ) -> subprocess.CompletedProcess[str]:
        """Runs a program of this folder in a pod. The pods have the image and nothing of this repository, so the
        program goes in on standard input."""
        command = ["exec", "-i", pod, "--", "python", "-", *arguments]
        return self.kubectl(*command, stdin=program.read_text(), check=False)

    def set_up(self, image: str) -> str:
        """Makes the namespace, the secret and the pods, if they are not there, and waits until the pods are ready.
        Returns the digest of the image that the pods run. Pods that are there keep the image they started from,
        also when another has been built under its name since."""
        namespace = self.kubectl(
            "create", "namespace", self.namespace, "--dry-run=client", "--output=yaml"
        )
        self.kubectl("apply", "--filename=-", stdin=namespace.stdout)
        if self.kubectl("get", "secret", SECRET, check=False).returncode:
            # From standard input, so that the secret is in no command line.
            made = ["create", "secret", "generic", SECRET, "--from-file=secret=/dev/stdin"]
            self.kubectl(*made, stdin=secrets.token_hex(32))
        pods = (HERE / "pods.yaml").read_text().replace(f"image: {IMAGE}", f"image: {image}")
        self.kubectl("apply", "--filename=-", stdin=pods)
        self.kubectl("rollout", "status", "statefulset/daemon", "--timeout=300s")
        self.kubectl("wait", "--for=condition=Ready", f"pod/{CALLER}", "--timeout=300s")
        digests = '{range .items[*]}{.status.containerStatuses[0].imageID}{"\\n"}{end}'
        running = set(self.kubectl("get", "pods", f"--output=jsonpath={digests}").stdout.split())
        if len(running) != 1:
            sys.exit(
                f"the pods run {len(running)} images: delete the namespace {self.namespace} and call again"
            )
        return running.pop()

    def set_up_satellite(self, image: str, digest: str, data: pathlib.Path) -> None:
        """Makes what ``satellite-images`` needs beside the pods of the other tests, if it is not there: the pod
        of ``images.yaml`` with the images of ``data``, and in the calling pod the program of the job, its
        manifest, the reference to compare with, and numpy and zarr, which the program and the comparison
        import."""
        manifest = data / f"manifest-{SCALE}.json"
        stamp = hashlib.sha256(manifest.read_bytes() + digest.encode()).hexdigest()
        pod = (HERE / "images.yaml").read_text().replace(f"image: {IMAGE}", f"image: {image}")
        self.kubectl("apply", "--filename=-", stdin=pod)
        running = "--for=jsonpath={.status.phase}=Running"
        self.kubectl("wait", running, "pod/images", "--timeout=300s")
        served = self.kubectl("exec", "images", "--", "cat", f"{DATA}/ready", check=False).stdout
        if served and served != stamp:
            # It serves other files, and reads which bytes it has only when it starts: begin with a new pod.
            self.kubectl("delete", "pod", "images", "--wait")
            self.kubectl("apply", "--filename=-", stdin=pod)
            self.kubectl("wait", running, "pod/images", "--timeout=300s")
        if served != stamp:
            self._send_images(data / "mirror", manifest)
            server = {
                "range_server.py": SEASON / "range_server.py",
                "mirror/coverage.json": data / "mirror" / "coverage.json",
            }
            self._send("images", DATA, server)
            self._write("images", f"{DATA}/ready", stamp)
        self.kubectl("wait", "--for=condition=Ready", "pod/images", "--timeout=300s")

        home = f"{DATA}/satellite"
        has = self.kubectl("exec", CALLER, "--", "cat", f"{home}/stamp", check=False).stdout
        if has != stamp:
            install = ["pip", "install", "--quiet", "--root-user-action=ignore", "numpy", "zarr"]
            self.kubectl("exec", CALLER, "--", *install)
            self.kubectl("exec", CALLER, "--", "rm", "-rf", home)
            self.kubectl("exec", CALLER, "--", "mkdir", "-p", home)
            files = {f"program/{name}": SEASON / name for name in PROGRAM}
            files["manifest.json"] = manifest
            for file in sorted((data / "reference" / SCALE).iterdir()):
                files[f"reference/{file.name}"] = file
            self._send(CALLER, home, files)
            self._write(CALLER, f"{home}/stamp", stamp)

    def _write(self, pod: str, path: str, text: str) -> None:
        self.kubectl("exec", "-i", pod, "--", "sh", "-c", f"cat > {path}", stdin=text)

    def _stream(self, pod: str, *command: str) -> subprocess.Popen[bytes]:
        """Starts a command in a pod. The caller writes its standard input and closes it."""
        started = [*self._command, "exec", "-i", pod, "--", *command]
        return subprocess.Popen(started, stdin=subprocess.PIPE)

    def _send(self, pod: str, folder: str, files: dict[str, pathlib.Path]) -> None:
        """Copies files to a folder of a pod, each under the name it is given."""
        unpack = self._stream(pod, "tar", "--extract", "--no-same-owner", f"--directory={folder}")
        assert unpack.stdin is not None
        with tarfile.open(fileobj=unpack.stdin, mode="w|") as archive:
            for name, file in files.items():
                archive.add(file, arcname=name)
        unpack.stdin.close()
        if unpack.wait():
            sys.exit(f"copying files to the pod {pod} failed")

    def _send_images(self, mirror: pathlib.Path, manifest: pathlib.Path) -> None:
        """Copies to the pod of the images the bytes that the mirror has of the files of a manifest. Most of
        each file is a hole, because only its header and the window of the job were downloaded, and a copy of
        whole files would write the holes as zeros, four times as many bytes."""
        coverage = json.loads((mirror / "coverage.json").read_text())
        scenes = json.loads(manifest.read_text())["scenes"]
        receive = self._stream("images", "python", "-c", _RECEIVE, f"{DATA}/mirror")
        assert receive.stdin is not None
        for key in (band["key"] for scene in scenes for band in scene["bands"].values()):
            with open(mirror / key, "rb") as file:
                size = (mirror / key).stat().st_size
                for start, end in coverage[key]:
                    stretch = {"key": key, "size": size, "start": start, "bytes": end - start}
                    receive.stdin.write(json.dumps(stretch).encode() + b"\n")
                    file.seek(start)
                    left = end - start
                    while left:
                        block = file.read(min(left, 1 << 20))
                        if not block:
                            sys.exit(f"{mirror / key} is shorter than coverage.json says")
                        receive.stdin.write(block)
                        left -= len(block)
        receive.stdin.close()
        if receive.wait():
            sys.exit("copying the images to the pod images failed")

    def write_inputs(self, image: str) -> None:
        """Writes the inputs in every pod that does not have those of this ``generate.py``, all pods at once."""
        program = HERE / "generate.py"
        # Also of the image, whose pyarrow writes the files: two versions lay the same rows out differently, and a
        # pod that was given another image may still have the files of the one before.
        stamp = hashlib.sha256(program.read_bytes() + image.encode()).hexdigest()
        pods = [CALLER, *(f"daemon-{number}" for number in range(DAEMONS))]

        def write(pod: str) -> str | None:
            if self.kubectl("exec", pod, "--", "cat", f"{DATA}/stamp", check=False).stdout == stamp:
                return None
            done = self.python(pod, program, DATA, stamp)
            return f"{pod}: {done.stderr.strip()}" if done.returncode else None

        with concurrent.futures.ThreadPoolExecutor(len(pods)) as threads:
            failed = [failure for failure in threads.map(write, pods) if failure]
        if failed:
            sys.exit("generate.py failed in " + "\n".join(failed))

    def run(self, test: str, pods: int) -> dict[str, Any]:
        """One run of a test on this many pods: what ``job.py`` printed, or ``failed`` with what it said instead."""
        # Every pod of the run reads its files once before, so that no run waits for a disk. The images of
        # the satellite job are not read: they are in another pod, which has just been sent them.
        read = ["sh", "-c", f"cat {DATA}/files/* > /dev/null"]
        taking_part = [CALLER, *(f"daemon-{number}" for number in range(pods - 1))]
        unread = []
        if test != SATELLITE:
            with concurrent.futures.ThreadPoolExecutor(pods) as threads:
                reads = threads.map(
                    lambda pod: self.kubectl("exec", pod, "--", *read, check=False), taking_part
                )
                unread = [done for done in reads if done.returncode]
        daemons = [f"daemon-{number}.daemons:9000" for number in range(pods - 1)]
        done = unread[0] if unread else self.python(CALLER, HERE / "job.py", DATA, test, *daemons)
        lines = done.stdout.strip().splitlines()
        if done.returncode or not lines:
            return {
                "test": test,
                "pods": pods,
                "failed": (done.stderr or done.stdout).strip()[-2000:],
            }
        record: dict[str, Any] = json.loads(lines[-1])
        return record


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--tests",
        nargs="+",
        choices=[*TESTS, SATELLITE],
        metavar="TEST",
        help=f"{', '.join(TESTS)}, and {SATELLITE} if --images is given",
    )
    parser.add_argument(
        "--images",
        type=pathlib.Path,
        metavar="FOLDER",
        help=f"the folder s2 of the files of benchmarks/targets/season, which {SATELLITE} needs",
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
        "--image", default=IMAGE, help="the nautilus image that the nodes have or can pull"
    )
    parser.add_argument("--context", help="of kubectl; without it the current one")
    parser.add_argument("--namespace", default="nautilus-tests")
    parsed = parser.parse_args()

    cluster = Cluster(parsed.context, parsed.namespace)
    tests = parsed.tests or [*TESTS, *([SATELLITE] if parsed.images else [])]
    if SATELLITE in tests and not parsed.images:
        parser.error(f"{SATELLITE} needs --images")
    image = cluster.set_up(parsed.image)
    if set(tests) - {SATELLITE}:
        cluster.write_inputs(image)
    if SATELLITE in tests:
        cluster.set_up_satellite(parsed.image, image, parsed.images)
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
    print(f"\n{'seconds':<18}{header}", file=sys.stderr)
    for test in tests:
        cells = (medians.get((test, pods)) for pods in parsed.pods)
        row = "".join(f"{cell:>10.2f}" if cell is not None else f"{'failed':>10}" for cell in cells)
        print(f"{test:<18}{row}", file=sys.stderr)
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
