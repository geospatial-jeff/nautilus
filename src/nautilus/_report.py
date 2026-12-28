# Owner: package 2 (Python API and binding).
"""What :func:`nautilus.run` returns. ``describe`` in ``native/nautilus-py/src/lib.rs`` fills it."""

from typing import TypedDict


class Report(TypedDict):
    """Seconds are wall time, except ``busy_seconds``, which adds up the threads.

    ``peak_paid_bytes`` is the most that the engine had reserved under the limit at one time,
    ``peak_live_bytes`` the most it had allocated, and ``peak_resident_bytes`` the most that the
    whole process had in memory. ``unreturned_bytes`` is 0 unless the engine has a fault.
    """

    seconds: float
    splits: int
    advances: int
    waited_for_memory_seconds: float
    requests: int
    bytes_read: int
    peak_paid_bytes: int
    peak_live_bytes: int
    peak_resident_bytes: int
    unreturned_bytes: int
    busy_seconds: dict[str, float]
