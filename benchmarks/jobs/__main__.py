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
import os
import pathlib
import tempfile
import time
from types import ModuleType
from typing import Any

import nautilus as nt
from jobs import TESTS
from jobs.common import has_expected


def prepare(tests: list[str]) -> None:
    for module in modules_of(tests):
        module.prepare()
        if not all(map(has_expected, module.TESTS)):
            module.expected()


def expected(tests: list[str]) -> None:
    for module in modules_of(tests):
        module.expected()


def modules_of(tests: list[str]) -> set[ModuleType]:
    return {importlib.import_module(f"jobs.{TESTS[test]}") for test in tests}


def run(name: str, daemons: list[str]) -> None:
    """``seconds`` are those of the job: to open its input, plan, run and complete its output. ``difference`` is the
    first from the expected result, or ``null``. ``report`` is the summary of nautilus's report."""
    test = importlib.import_module(f"jobs.{TESTS[name]}").TESTS[name]
    registry = nt.RecorderRegistry()
    options: dict[str, Any] = {
        "threads": int(os.environ["THREADS"]),
        "memory": os.environ["MEMORY"],
        "registry": registry,
    }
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
    elif parsed.command == "prepare":
        prepare(parsed.tests)
    else:
        expected(parsed.tests)


if __name__ == "__main__":
    main()
