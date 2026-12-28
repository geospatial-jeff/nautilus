# Owner: package 2 (Python API and binding).
"""What :func:`nautilus.run` returns. ``describe`` in ``native/nautilus-py/src/lib.rs`` fills it."""

from typing import TypedDict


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
