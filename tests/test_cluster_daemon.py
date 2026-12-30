"""The worker daemon as a process: where it says it listens, what it refuses before it listens, and how it stops.

``Daemons`` starts daemons as a user does, with ``nautilus worker``, each a process of its own that only this machine
reaches, so that they need no secret. ``tests/test_cluster_run.py`` and ``tests/test_cli.py`` run pipelines on them.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import queue
import signal
import socket
import subprocess
import sys
import threading
from collections.abc import Iterator, Mapping
from typing import Any

import pytest

from nautilus import _native, cluster
from nautilus.security.secret import SecretError

#: What the environment of the test run must not decide for a daemon or for a run.
SETTINGS = (
    "NAUTILUS_CLUSTER_SECRET",
    "NAUTILUS_CLUSTER_TLS_CERT",
    "NAUTILUS_CLUSTER_TLS_KEY",
    "NAUTILUS_CLUSTER_TLS_CA",
    "NAUTILUS_ADVERTISE_HOST",
    "NAUTILUS_DAEMONS",
)
#: A daemon that only this machine reaches, on a port that the system chooses.
LOCAL = ["--listen", "127.0.0.1:0", "--bind", "127.0.0.1", "--advertise", "127.0.0.1"]
SECRET = "the-secret-of-these-tests"


class Daemons:
    """Worker daemons on this machine for the time of a ``with`` block, each with two threads.

    ``roster`` has their addresses in the order of ``processes``, which is what ``daemons=`` takes. ``folder`` gets
    what each daemon writes to stderr, as ``worker-<i>.log``. ``cwd`` is their working folder, in which they look for
    the inputs that a plan names by a relative path, and ``env`` is added to their environment.
    """

    def __init__(
        self,
        folder: pathlib.Path,
        count: int = 2,
        *,
        cwd: pathlib.Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.folder, self.count, self.cwd = folder, count, cwd
        # Without the settings of whoever runs the tests, and with nothing that could open a browser.
        self.env = {name: value for name, value in os.environ.items() if name not in SETTINGS}
        self.env |= {"BROWSER": "true", **(env or {})}
        self.processes: list[subprocess.Popen[str]] = []
        self.roster: list[tuple[str, int]] = []

    def log(self, number: int) -> pathlib.Path:
        return self.folder / f"worker-{number}.log"

    def __enter__(self) -> Daemons:
        self.folder.mkdir(parents=True, exist_ok=True)
        try:
            # All are started before the first is waited for, so that they load side by side.
            for number in range(self.count):
                self.processes.append(self._start(number))
            for number, process in enumerate(self.processes):
                line = announced(process)
                said = f"worker {number} printed {line!r} and wrote: {self.log(number).read_text()}"
                assert line.startswith("listening on 127.0.0.1:"), said
                self.roster.append(("127.0.0.1", int(line.rpartition(":")[2])))
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, *raised: object) -> None:
        self.stop()

    def _start(self, number: int) -> subprocess.Popen[str]:
        command = [sys.executable, "-m", "nautilus", "worker", *LOCAL, "--threads", "2"]
        with self.log(number).open("w") as log:
            return subprocess.Popen(
                command, cwd=self.cwd, env=self.env, stdout=subprocess.PIPE, stderr=log, text=True
            )

    def stop(self) -> None:
        """Ends the daemons that still run. At once, because none of them may outlive its test."""
        for process in self.processes:
            process.kill()
        for process in self.processes:
            process.wait()
            if process.stdout is not None:
                process.stdout.close()


def announced(process: subprocess.Popen[str], seconds: float = 60) -> str:
    """The first line that a daemon prints, or nothing if it ends without one or ``seconds`` pass first."""
    lines: queue.Queue[str] = queue.Queue()
    stdout = process.stdout
    assert stdout is not None
    # On a thread, because reading a pipe has no time limit of its own. It ends when the daemon does.
    threading.Thread(target=lambda: lines.put(stdout.readline()), daemon=True).start()
    try:
        return lines.get(timeout=seconds).strip()
    except queue.Empty:
        return ""


@pytest.fixture(scope="module")
def daemons(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Daemons]:
    """Two daemons for all tests of a module that leave them without a run, as they found them."""
    with Daemons(tmp_path_factory.mktemp("daemons")) as started:
        yield started


@pytest.fixture
def no_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """This process has none of the settings of a cluster, whatever the environment of the test run has."""
    for name in SETTINGS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[tuple[tuple[Any, ...], dict[str, Any]]]:
    """The arguments of each call of ``_native.serve``, which returns at once here and listens on nothing."""
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    monkeypatch.setattr(_native, "serve", lambda *given, **named: calls.append((given, named)))
    return calls


def test_a_daemon_prints_where_it_listens_and_answers_the_probe(tmp_path: pathlib.Path) -> None:
    with Daemons(tmp_path, count=1) as started:
        ((host, port),) = started.roster
        assert port > 0
        assert cluster.healthcheck(host, port)
        # The probe is a caller that says nothing. The daemon stays up and takes the next one.
        assert cluster.healthcheck(host, port)
        assert started.processes[0].poll() is None
    assert not cluster.healthcheck(host, port)


def test_ctrl_c_stops_a_daemon_without_a_run(tmp_path: pathlib.Path) -> None:
    with Daemons(tmp_path, count=1) as started:
        (process,) = started.processes
        process.send_signal(signal.SIGINT)
        # Typer ends the command for Ctrl-C with 130; its older versions said "Aborted!" and exited with 1.
        assert process.wait(10) in (1, 130)
        assert not cluster.healthcheck(*started.roster[0])


@pytest.mark.usefixtures("no_settings")
def test_nothing_listens_for_other_machines_without_a_secret(
    served: list[tuple[tuple[Any, ...], dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    refused = "refusing to bind '{}' .* without a cluster secret"
    with pytest.raises(SecretError, match=refused.format("0.0.0.0")):
        cluster.run_daemon("0.0.0.0", 9000, "127.0.0.1", "worker-0")
    # The second port counts as well: the other daemons of a run connect to it.
    with pytest.raises(SecretError, match=refused.format("192.0.2.1")):
        cluster.run_daemon("127.0.0.1", 9000, "192.0.2.1", "worker-0")
    monkeypatch.setenv("NAUTILUS_CLUSTER_SECRET", "short")
    with pytest.raises(SecretError, match="cluster secret is 5 bytes"):
        cluster.run_daemon("127.0.0.1", 9000, "127.0.0.1", "worker-0")
    assert served == []


@pytest.mark.usefixtures("no_settings")
def test_some_of_the_certificate_files_are_refused_before_anything_listens(
    served: list[tuple[tuple[Any, ...], dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NAUTILUS_CLUSTER_TLS_CERT", "node.crt")
    with pytest.raises(ValueError, match="TLS is half-configured"):
        cluster.run_daemon("127.0.0.1", 9000, "127.0.0.1", "worker-0")
    assert served == []


@pytest.mark.usefixtures("no_settings")
@pytest.mark.parametrize("host", ["0.0.0.0", "::", ""])
def test_a_host_that_names_no_machine_cannot_be_advertised(
    served: list[tuple[tuple[Any, ...], dict[str, Any]]], host: str
) -> None:
    # The other daemons of a run would dial it, and reach themselves or nothing.
    with pytest.raises(ValueError, match=f"worker advertised non-routable host {host!r}; set a"):
        cluster.run_daemon("127.0.0.1", 9000, "127.0.0.1", host)
    assert served == []


@pytest.mark.usefixtures("no_settings")
def test_the_engine_gets_the_addresses_the_limits_and_the_settings(
    served: list[tuple[tuple[Any, ...], dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster.run_daemon("127.0.0.1", 0, "127.0.0.1", "worker-0")
    monkeypatch.setenv("NAUTILUS_CLUSTER_SECRET", SECRET)
    files = ("node.crt", "node.key", "ca.crt")
    for name, file in zip(SETTINGS[1:4], files, strict=True):
        monkeypatch.setenv(name, file)
    limits: dict[str, Any] = {"threads": 3, "memory": "1GB"}
    cluster.run_daemon("0.0.0.0", 9000, "0.0.0.0", "worker-1", on_bound=print, **limits)

    (alone, _), (given, named) = served
    assert alone == ("127.0.0.1", 0, "127.0.0.1", "worker-0", None, None, None, None)
    assert given == ("0.0.0.0", 9000, "0.0.0.0", "worker-1", 3, 10**9, SECRET.encode(), files)
    assert named["on_bound"] is print
    # The daemon samples its hardware if it can, and the engine asks it for the row.
    assert (named["sample"] is None) == (importlib.util.find_spec("psutil") is None)
    if named["sample"] is not None:
        row = json.loads(named["sample"]())
        assert (row["operator_id"], row["kind"]) == ("process", "process")


def test_the_probe_says_no_where_nothing_listens() -> None:
    with socket.create_server(("127.0.0.1", 0)) as listening:
        port = listening.getsockname()[1]
        assert cluster.healthcheck("127.0.0.1", port)
    assert not cluster.healthcheck("127.0.0.1", port)
    # The time that it waits is an argument, as on main.
    assert not cluster.healthcheck("127.0.0.1", port, timeout=0.5)
    with pytest.raises(ValueError, match="timeout"):
        cluster.healthcheck("127.0.0.1", port, timeout=-1)


def test_importing_nautilus_does_not_import_what_a_daemon_needs() -> None:
    code = "import sys, nautilus; print('nautilus.cluster' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "False"


def test_worker_crashed_is_the_exception_of_the_engine() -> None:
    assert cluster.WorkerCrashed is _native.WorkerCrashed
    assert issubclass(cluster.WorkerCrashed, RuntimeError)
    assert sorted(cluster.__all__) == ["WorkerCrashed", "healthcheck", "run_daemon"]
