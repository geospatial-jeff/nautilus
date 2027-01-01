# Owner: package 2 (Python API and binding).
"""The compiled module, ``native/nautilus-py``."""

from collections.abc import Callable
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
    #: The process that the recorder is in: ``local`` for the one that called :func:`run`, and ``worker-<i>@<host>``
    #: for the daemon at place ``i`` of ``daemons``, with the host that it advertises.
    node: str
    counters: dict[Series, int]
    #: The last, the lowest and the highest level.
    gauges: dict[Series, tuple[int, int, int]]
    histograms: dict[Series, Histogram]

class Event(TypedDict):
    #: Counts all events of the process that recorded this one, also those that were dropped.
    seq: int
    #: Since 1970, by the clock of that process.
    at_micros: int
    operator_id: str
    name: str
    #: An event that a daemon recorded has a field ``node`` more, which names the daemon as :class:`Instance` does.
    fields: dict[str, int | str]

class Snapshot(TypedDict):
    """What a run has recorded until now, in all its processes.

    What a daemon recorded is as it was when the daemon last sent it, so it is a moment older than the rest. Until a
    daemon has sent something, the snapshot has no row and no event of it, and the sums leave it out. Of a daemon that
    was lost, what it sent last stays.
    """

    #: ``waiting``, ``planning``, ``running``, ``completed``, ``failed`` or ``cancelled``.
    status: str
    #: Since 1970; 0 while the run waits.
    started_at_micros: int
    #: Since the start. It stands still once the run is over.
    wall_micros: int
    #: The sum over the processes, as are ``cores`` and ``memory_limit_bytes``.
    threads: int
    cores: int
    memory_limit_bytes: int
    #: The names of the outputs. A label ``output`` holds a place in this list.
    outputs: list[str]
    #: What ``explain`` says about the run, once it is planned.
    plan: str
    #: The rows of the process that called :func:`run`, then those of each daemon in the order of ``daemons``. The
    #: rows of one process are the instances of its stages, in the order in which data passes them, then ``run`` and
    #: ``store``. In a run with daemons ``transport`` follows, and then a daemon's hardware row if it samples one.
    instances: list[Instance]
    #: Oldest first. In a run with daemons they are the events of all processes, by ``at_micros`` and then by ``seq``.
    events: list[Event]
    #: The sum over the processes.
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

    def cancel(self) -> None:
        """Ends the run as Ctrl-C does, from any thread. :func:`run` then raises ``RuntimeError``.

        The run looks a few times a second. One that begins later ends as soon as it looks; one that is over, or is
        making its outputs visible, is not affected.
        """

class Raster:
    """Labels of the cells of a window. Holds no reference to the array it was made from."""

    @property
    def shape(self) -> tuple[int, int]: ...

class WorkerCrashed(RuntimeError):
    """Another process of the run is gone or cannot be reached any more: a hard crash or a lost connection. An error
    that a process reports itself is raised as its own exception instead."""

def raster(array: Any, *, missing: int | None = None) -> Raster: ...
def run(
    document: str,
    constants: list[pa.Table | Raster],
    threads: int | None,
    memory: int | None,
    spill: str | None,
    registry: RecorderRegistry,
    daemons: list[tuple[str, int]] | None = None,
    secret: bytes | None = None,
    tls: tuple[str, str, str] | None = None,
) -> list[Any]:
    """Runs a plan. One entry per output: a table for one that is collected, else ``None``.

    ``daemons`` are the addresses, as host and port, of the processes that share the run; each of them must
    :func:`serve` there. ``threads``, ``memory`` and ``spill``, the folder for state that does not fit into it, are
    then those of this process, and a daemon has the ones it serves with. ``secret`` is the cluster secret, and ``tls`` the files of the certificate, the key and the CA in
    PEM; neither is looked at without ``daemons``.

    Raises :class:`WorkerCrashed` if a daemon is gone or cannot be reached any more.
    """

def explain(
    document: str,
    constants: list[pa.Table | Raster],
    threads: int | None,
    memory: int | None,
    daemons: list[tuple[str, int]] | None = None,
    secret: bytes | None = None,
    tls: tuple[str, str, str] | None = None,
) -> str:
    """What :func:`run` would do with the same arguments, as text. It asks each daemon for its threads and its memory
    and starts nothing there."""

def serve(
    listen_host: str,
    listen_port: int,
    bind: str,
    advertise: str,
    threads: int | None,
    memory: int | None,
    cache: int | None,
    spill: str | None,
    secret: bytes | None,
    tls: tuple[str, str, str] | None,
    sample: Callable[[], str | None] | None = None,
    on_bound: Callable[[int], object] | None = None,
) -> None:
    """Makes this process a daemon: it takes part in the runs of the processes that name it in ``daemons``, one run at
    a time, with these ``threads`` and this ``memory``, of which ``cache`` bytes keep what it has read from distant
    stores, an eighth if it is ``None``. ``spill`` is as in :func:`run`.

    Those processes reach it at ``listen_host`` and ``listen_port``; port 0 is any free one. The other daemons of a
    run reach it on a second port, which it opens on the interface ``bind`` and tells them together with the host
    ``advertise``. ``secret`` and ``tls`` are as in :func:`run`. Without a secret it listens on this machine only,
    and any other ``listen_host`` or ``bind`` raises ``ValueError``.

    ``on_bound`` is called once with the port that it listens on, before the first run. What it raises ends the
    daemon and is raised here.

    ``sample`` is called while a run is under way, each time the daemon sends what it has recorded, on a thread that
    is not the caller's. It returns the hardware row of this process as
    :meth:`nautilus.telemetry.system.SystemSampler.row_json` writes it, or ``None``. If it raises, there is no row;
    its first exception goes to ``sys.unraisablehook`` and the later ones nowhere.

    It returns only by raising. Called on the main thread, it ends when a signal handler raises, as the one for
    Ctrl-C does with ``KeyboardInterrupt``: it ends its part of a run that is under way, and then raises the same.
    On another thread no signal reaches it. An address that it cannot listen on raises ``OSError``.
    """

def healthcheck(host: str, port: int, timeout: float = 2.0) -> bool:
    """Whether something accepts connections at this address, which a daemon does while it serves. Waits ``timeout``
    seconds at most and needs no secret. ``ValueError`` for a ``timeout`` that is negative or no number.
    """
