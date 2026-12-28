# Owner: package 2 (Python API and binding).
"""The compiled module, ``native/nautilus-py``."""

from typing import Any, TypedDict

import pyarrow as pa

type Labels = tuple[tuple[str, str], ...]
type Series = tuple[str, Labels]

class Histogram(TypedDict):
    """How often a number fell between which edges. An edge belongs to the bucket below it, and the last bucket counts
    what is above all edges."""

    boundaries: tuple[int, ...]
    buckets: tuple[int, ...]
    count: int
    sum: int
    min: int
    max: int

class Instance(TypedDict):
    """What one recorder has counted. A series is named by its metric and its labels, which are sorted.

    What was never written to is left out, except the counters that every recorder of its kind has.
    """

    operator_id: str
    op_class: str
    kind: str
    subtask_index: int
    node: str
    counters: dict[Series, int]
    #: The last, the lowest and the highest level.
    gauges: dict[Series, tuple[int, int, int]]
    histograms: dict[Series, Histogram]

class Event(TypedDict):
    #: Counts all events of the run, also those that were dropped.
    seq: int
    #: Since 1970.
    at_micros: int
    operator_id: str
    name: str
    fields: dict[str, int | str]

class Snapshot(TypedDict):
    """What a run has recorded until now."""

    #: ``waiting``, ``planning``, ``running``, ``completed``, ``failed`` or ``cancelled``.
    status: str
    #: Since 1970; 0 while the run waits.
    started_at_micros: int
    #: Since the start. It stands still once the run is over.
    wall_micros: int
    threads: int
    cores: int
    memory_limit_bytes: int
    #: The names of the outputs. A label ``output`` holds a place in this list.
    outputs: list[str]
    #: What ``explain`` says about the run, once it is planned.
    plan: str
    #: The instances of the stages, in the order in which data passes them, then ``run`` and ``store``.
    instances: list[Instance]
    events: list[Event]
    events_dropped: int

class RecorderRegistry:
    """What a run records, for whoever wants to read it during the run or after."""

    def __init__(self, tier: int = 1, event_log_capacity: int = 1024) -> None:
        """``tier`` is a number of :class:`nautilus.telemetry.Tier`. A registry serves one run."""

    def snapshot(self) -> Snapshot:
        """May be called from any thread at any time, also after a run that failed. The run does not wait for it.

        Numbers that are written while they are read can be a moment apart: a cell may be counted as read and not yet
        as kept. Those of a run that is over belong together.
        """

class Raster:
    """Labels of the cells of a window. Holds no reference to the array it was made from."""

    @property
    def shape(self) -> tuple[int, int]: ...

def raster(array: Any, *, missing: int | None = None) -> Raster:
    """Labels for :meth:`nautilus.Dataset.select`, from an array of integers with two dimensions.

    ``array`` is a numpy array or anything else with the buffer protocol, stored row by row. ``missing`` is the label of
    the cells that belong to no group. The labels are turned into runs of equal ones at once and the array is not kept,
    so pass it without a name of your own if its memory is to be free during the run.
    """

def run(
    document: str,
    constants: list[pa.Table | Raster],
    threads: int | None,
    memory: int | None,
    registry: RecorderRegistry,
) -> list[Any]:
    """Runs a plan. One entry per output: a table for one that is collected, else ``None``."""

def explain(
    document: str,
    constants: list[pa.Table | Raster],
    threads: int | None,
    memory: int | None,
) -> str: ...
