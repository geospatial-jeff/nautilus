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
        keys = {test.expected_key or name for name, test in module.TESTS.items()}
        if not all(map(has_expected, keys)):
            module.expected()


def expected(tests: list[str]) -> None:
    for module in modules_of(tests):
        module.expected()


def modules_of(tests: list[str]) -> set[ModuleType]:
    return {importlib.import_module(f"jobs.{TESTS[test]}") for test in tests}


def _extract_telemetry(full: dict[str, Any]) -> dict[str, Any]:
    """Compact structured telemetry across all nodes: connections, I/O, cache, transport, memory, and events."""
    counters: dict[str, int] = {}
    per_node_counters: dict[str, dict[str, int]] = {}
    gauges_max: dict[str, float] = {}
    gauges_min: dict[str, float] = {}
    per_node_gauges_max: dict[str, dict[str, float]] = {}

    for op in full.get("operators", []):
        node = op["node"]
        node_c = per_node_counters.setdefault(node, {})
        for c in op.get("counters", []):
            name, val = c["name"], c["value"]
            counters[name] = counters.get(name, 0) + val
            node_c[name] = node_c.get(name, 0) + val
        node_g = per_node_gauges_max.setdefault(node, {})
        for g in op.get("gauges", []):
            name, mx, mn = g["name"], g["max"], g["min"]
            gauges_max[name] = max(gauges_max[name], mx) if name in gauges_max else mx
            gauges_min[name] = min(gauges_min[name], mn) if name in gauges_min else mn
            node_g[name] = max(node_g[name], mx) if name in node_g else mx

    connections: dict[str, int] = {}
    connect_micros: dict[str, int] = {}
    event_counts: dict[str, int] = {}
    for ev in full.get("events", []):
        ev_name = ev["name"]
        event_counts[ev_name] = event_counts.get(ev_name, 0) + 1
        if ev_name == "run.connected":
            connections[ev["node"]] = ev["fields"].get("connections", 0)
            connect_micros[ev["node"]] = ev["at_micros"]

    return {
        "meta": full.get("meta", {}),
        "counters": counters,
        "per_node_counters": per_node_counters,
        "gauges_max": gauges_max,
        "gauges_min": gauges_min,
        "per_node_gauges_max": per_node_gauges_max,
        "connections": connections,
        "connect_micros": connect_micros,
        "event_counts": event_counts,
        "events_dropped": full.get("events_dropped", 0),
    }


def run(name: str, daemons: list[str]) -> None:
    """``seconds`` are those of the job: to open its input, plan, run and complete its output. ``difference`` is the
    first from the expected result, or ``null``. ``report`` is the summary of nautilus's report, and ``telemetry``
    holds per-node counters, gauges, connection counts, and event totals."""
    test = importlib.import_module(f"jobs.{TESTS[name]}").TESTS[name]
    registry = nt.RecorderRegistry()
    options: dict[str, Any] = {
        "threads": int(os.environ["THREADS"]),
        "memory": os.environ["MEMORY"],
        "registry": registry,
        "telemetry": nt.TelemetryConfig(tier=nt.Tier.COUNTERS_PLUS_EVENTS),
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
    full = registry.report().to_dict()
    print(
        json.dumps(
            {
                "seconds": seconds,
                "difference": difference,
                "report": full["summary"],
                "telemetry": _extract_telemetry(full),
            }
        )
    )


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
