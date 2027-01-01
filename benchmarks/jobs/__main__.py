"""The command line of the jobs:

- ``python -m jobs prepare TEST ...`` copies the input of the tests to the bucket, and computes the expected results,
  as far as they are missing there.
- ``python -m jobs expected TEST ...`` computes the expected results anew.
- ``python -m jobs run TEST [HOST:PORT ...]`` runs a test on this process and these daemons, and prints one JSON line.
"""

from __future__ import annotations

import argparse
import importlib
import json
import pathlib
import sys
import tempfile
import time
from types import ModuleType
from typing import Any

import nautilus as nt
from jobs import TESTS
from jobs.common import has_expected

#: Of this process. The daemons get theirs in ``pods.yaml``, and a process with more threads is dealt more of a run: keep
#: the two the same.
THREADS, MEMORY = 1, "1500MB"


def modules_of(tests: list[str]) -> dict[ModuleType, list[str]]:
    """The modules of these tests, each with the tests that it has among them."""
    modules: dict[ModuleType, list[str]] = {}
    for test in tests:
        modules.setdefault(importlib.import_module(f"jobs.{TESTS[test]}"), []).append(test)
    return modules


def prepare(tests: list[str]) -> None:
    for module, its_tests in modules_of(tests).items():
        module.prepare()
        if not all(map(has_expected, its_tests)):
            module.expected()


def expected(tests: list[str]) -> None:
    for module in modules_of(tests):
        module.expected()


def run(name: str, daemons: list[str]) -> None:
    """``seconds`` are those of the job: to open its input, plan, run and complete its output. ``difference`` is the first
    from the expected result, or ``null``. ``report`` is the summary of nautilus's report."""
    (module,) = modules_of([name])
    test = module.TESTS[name]
    registry = nt.RecorderRegistry()
    options: dict[str, Any] = {"threads": THREADS, "memory": MEMORY, "registry": registry}
    if daemons:
        addresses = (daemon.rpartition(":") for daemon in daemons)
        options["daemons"] = [(host, int(port)) for host, _, port in addresses]
    with tempfile.TemporaryDirectory() as made:
        folder = pathlib.Path(made)
        start = time.perf_counter()
        table = test.run(folder, **options)
        seconds = time.perf_counter() - start
        difference = test.difference(folder, table)
    summary = registry.report().to_dict()["summary"]
    print(json.dumps({"seconds": seconds, "difference": difference, "report": summary}))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m jobs")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "expected"):
        commands.add_parser(name).add_argument("tests", nargs="+", choices=TESTS, metavar="TEST")
    running = commands.add_parser("run")
    running.add_argument("test", choices=TESTS, metavar="TEST")
    running.add_argument("daemons", nargs="*", metavar="HOST:PORT")
    parsed = parser.parse_args()
    if parsed.command == "run":
        run(parsed.test, parsed.daemons)
        return
    try:
        (prepare if parsed.command == "prepare" else expected)(parsed.tests)
    except ModuleNotFoundError as missing:
        sys.exit(f"this machine has no {missing.name}: run `make -C infra/eks expected` on yours")


if __name__ == "__main__":
    main()
