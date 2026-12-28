# Owner: package 2 (Python API and binding).
"""What :func:`nautilus.run` returns, made of what the run has recorded."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    # They are the names of forms, which only the stub has.
    from nautilus._native import Instance, Snapshot


class Stage(TypedDict):
    """The work of one step of a run, such as decoding. It is divided among ``instances`` that work side by side, each
    on one thread at a time."""

    instances: int
    calls: int
    #: Of all instances together.
    busy_seconds: float
    #: Of the instance that worked most. Near the seconds of the run, more threads cannot make it faster.
    busiest_seconds: float


class Report(TypedDict):
    """``seconds``, and what they and the memory were used for.

    ``peak_paid_bytes`` is the most that the engine had reserved under the limit at one time,
    ``peak_live_bytes`` the most it had allocated, and ``peak_resident_bytes`` the most that the
    whole process had in memory, before the run included. ``unreturned_bytes`` is 0 unless the
    engine has a fault.
    """

    seconds: float
    threads: int
    #: By name: ``scan`` decodes, filters and computes, ``state`` groups, ``encode`` compresses, and ``sink`` writes.
    stages: dict[str, Stage]
    #: Time that the threads spent reading local files, together. No stage counts it.
    reading_seconds: float
    #: Pieces of the input that were read.
    splits: int
    #: How often a stage was told that groups are complete.
    advances: int
    #: How long reading paused because of the memory limit. Much of it is normal: a store delivers faster than the
    #: threads compute.
    waited_for_memory_seconds: float
    requests: int
    bytes_read: int
    peak_paid_bytes: int
    peak_live_bytes: int
    peak_resident_bytes: int
    unreturned_bytes: int


def report_of(snapshot: Snapshot) -> Report:
    """The figures of a run that is over."""
    stages: dict[str, list[Instance]] = {}
    for instance in snapshot["instances"]:
        stages.setdefault(instance["operator_id"], []).append(instance)
    (run,), (store,) = stages.pop("run"), stages.pop("store")

    def count(instance: Instance, name: str) -> int:
        return instance["counters"].get((name, ()), 0)

    def peak(name: str) -> int:
        return run["gauges"][name, ()][2]

    def stage(instances: list[Instance]) -> Stage:
        busy = [count(instance, "runtime.step_micros") / 1e6 for instance in instances]
        calls = ("operator.batches_in", "operator.on_advance_calls")
        return {
            "instances": len(instances),
            "calls": sum(count(instance, name) for instance in instances for name in calls),
            "busy_seconds": sum(busy),
            "busiest_seconds": max(busy),
        }

    return {
        "seconds": snapshot["wall_micros"] / 1e6,
        "threads": snapshot["threads"],
        "stages": {name: stage(instances) for name, instances in stages.items()},
        "reading_seconds": sum(count(scan, "io.wait_micros") for scan in stages["scan"]) / 1e6,
        "splits": count(run, "run.splits_done"),
        "advances": count(run, "run.advances"),
        "waited_for_memory_seconds": count(run, "memory.wait_micros") / 1e6,
        "requests": count(store, "io.requests"),
        "bytes_read": count(store, "io.bytes_read"),
        "peak_paid_bytes": peak("memory.paid_bytes"),
        "peak_live_bytes": peak("memory.live_bytes"),
        "peak_resident_bytes": peak("memory.resident_bytes"),
        "unreturned_bytes": peak("memory.unreturned_bytes"),
    }
