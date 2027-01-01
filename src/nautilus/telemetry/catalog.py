"""The declarative catalog of nautilus metrics and events.

Every metric and event nautilus emits is declared here exactly once. The engine records them by these names in
``native/``, and a test runs jobs and fails if one of them is not declared here or has another kind or other labels
than declared, so the report schema can never drift from the data. For each number it states what it measures (a
fact) and which other metrics relate to it — never what a value indicates, never a cause, never a remedy. A unit test
checks every metric/event name, meaning, and derivation string against :data:`BANNED_ANALYSIS_WORDS`, so analysis
language cannot creep into the catalog: nautilus records the data; the analysis is done separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, StrEnum


class MetricKind(StrEnum):
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"


class Reduction(StrEnum):
    """How a series *should* roll up across instances/subtasks. Advisory metadata exported in the JSON
    catalog and the reference table for report consumers — ``build_report`` does NOT read it: the report
    keeps every instance apart.
    """

    SUM = "sum"
    MAX = "max"
    MIN = "min"
    LAST = "last"


class Stability(StrEnum):
    STABLE = "stable"
    EXPERIMENTAL = "experimental"


class Tier(IntEnum):
    """Verbosity tiers. A metric/event activates once the configured tier reaches its ``min_tier``."""

    OFF = 0
    COUNTERS = (
        1  # default: counters, gauges, histograms + the events that occur once per run or output
    )
    COUNTERS_PLUS_EVENTS = 2  # + an event per closed group, repeated request and wait for memory
    FULL = 3  # + byte accounting of payloads, and an event per split


# Fixed histogram boundaries (upper-inclusive edges). ``native/`` has the same ones. Power-of-two range covers µs..~1s
# and 1..16M rows.
DURATION_US_BUCKETS: tuple[int, ...] = (
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
    262144,
    1048576,
)
ROWS_BUCKETS: tuple[int, ...] = (
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    512,
    1024,
    4096,
    16384,
    65536,
    262144,
    1048576,
    4194304,
    16777216,
)

#: Words that would turn a fact into a verdict. The catalog must contain none of these (CI-enforced).
BANNED_ANALYSIS_WORDS: frozenset[str] = frozenset(
    {
        "bottleneck",
        "slow",
        "slower",
        "slowest",
        "bug",
        "leak",
        "leaks",
        "oom",
        "hang",
        "hangs",
        "cause",
        "causes",
        "caused",
        "fix",
        "fixes",
        "should",
        "problem",
        "issue",
        "optimize",
        "optimization",
        "regression",
        "culprit",
        "blame",
        "wrong",
        "bad",
        "unhealthy",
        "indicates",
        "implies",
        "suspect",
        "anomaly",
        "degraded",
        "starved",
        "overloaded",
    }
)


@dataclass(frozen=True, slots=True)
class MetricSpec:
    name: str
    kind: MetricKind
    unit: str
    labels: tuple[str, ...]
    reduction: Reduction
    meaning: str
    relates_to: tuple[str, ...] = ()
    derivation: str | None = None
    stability: Stability = Stability.STABLE
    #: Whether the same plan over the same input gives the same total over all instances in every run on one process,
    #: and in every run that divides the splits among several processes in the same way.
    deterministic: bool = False
    min_tier: Tier = Tier.COUNTERS
    boundaries: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class EventSpec:
    name: str
    fields: tuple[str, ...]
    meaning: str
    stability: Stability = Stability.STABLE
    min_tier: Tier = Tier.COUNTERS


_OUTPUT = ("output",)
_EDGE = ("edge_src", "edge_dst")
_PEER = ("peer",)

METRIC_SPECS: dict[str, MetricSpec] = {
    s.name: s
    for s in [
        # --- operator throughput -------------------------------------------------------------
        MetricSpec(
            "operator.batches_in",
            MetricKind.COUNTER,
            "batches",
            (),
            Reduction.SUM,
            "Number of data payloads received. For the scan a payload is a block of a split.",
        ),
        MetricSpec(
            "operator.rows_in",
            MetricKind.COUNTER,
            "rows",
            (),
            Reduction.SUM,
            "Rows of the payloads received. For the scan a row is a cell of the input. For the state stage it is a "
            "cell that a filter kept, or an entry of the partial results that the scan folded itself. For the merge "
            "stage of a run on several processes it is an entry of the state that a process closed. After that it is "
            "a row of a result table or a cell of a result array. The result of a group whose state was spilled counts "
            "0 until the encode stage has made its rows.",
            relates_to=("operator.rows_out", "output.rows_kept"),
        ),
        MetricSpec(
            "operator.batches_out",
            MetricKind.COUNTER,
            "batches",
            (),
            Reduction.SUM,
            "Number of data payloads sent on: to a later stage, or in a run on several processes to a stage of "
            "another process.",
        ),
        MetricSpec(
            "operator.rows_out",
            MetricKind.COUNTER,
            "rows",
            (),
            Reduction.SUM,
            "Rows of the payloads sent on. The sink sends none; output.rows_written counts its rows. In a run on "
            "several processes the encode stage of a process without sinks sends its parts to the encode stage of the "
            "calling process, so the encode stages together send more rows than the sink receives.",
            relates_to=("operator.rows_in", "output.rows_written"),
        ),
        MetricSpec(
            "operator.bytes_in",
            MetricKind.COUNTER,
            "bytes",
            (),
            Reduction.SUM,
            "Bytes in memory of the payloads received.",
            relates_to=("operator.rows_in",),
            stability=Stability.EXPERIMENTAL,
            min_tier=Tier.FULL,
        ),
        MetricSpec(
            "operator.bytes_out",
            MetricKind.COUNTER,
            "bytes",
            (),
            Reduction.SUM,
            "Bytes in memory of the payloads sent on.",
            relates_to=("operator.rows_out",),
            stability=Stability.EXPERIMENTAL,
            min_tier=Tier.FULL,
        ),
        # --- operator timing -----------------------------------------------------------------
        MetricSpec(
            "operator.process_micros",
            MetricKind.HISTOGRAM,
            "microseconds",
            (),
            Reduction.SUM,
            "Wall time of handling one data payload. Reading the input from a local file is not in it.",
            relates_to=("operator.batch_rows", "io.wait_micros"),
            boundaries=DURATION_US_BUCKETS,
        ),
        MetricSpec(
            "operator.on_advance_micros",
            MetricKind.HISTOGRAM,
            "microseconds",
            (),
            Reduction.SUM,
            "Wall time of one advance: closing the groups whose last split is done, and for a sink making its "
            "output visible at the end.",
            relates_to=("operator.on_advance_calls",),
            boundaries=DURATION_US_BUCKETS,
        ),
        MetricSpec(
            "operator.batch_rows",
            MetricKind.HISTOGRAM,
            "rows",
            (),
            Reduction.SUM,
            "Rows of each payload received.",
            relates_to=("operator.process_micros",),
            boundaries=ROWS_BUCKETS,
        ),
        MetricSpec(
            "operator.on_advance_calls",
            MetricKind.COUNTER,
            "calls",
            (),
            Reduction.SUM,
            "Number of advances the instance was told. Every instance of a stage is told each advance.",
            relates_to=("run.advances",),
        ),
        # --- runtime occupancy ---------------------------------------------------------------
        MetricSpec(
            "runtime.step_micros",
            MetricKind.COUNTER,
            "microseconds",
            (),
            Reduction.SUM,
            "Summed wall time a thread spent in the instance: its payloads and its advances. An instance has at most "
            "one thread at a time, so this is at most the wall time of the run. Reading the input from a local file is not in it.",
            relates_to=("runtime.cpu_micros", "io.wait_micros", "runtime.idle_micros"),
        ),
        MetricSpec(
            "runtime.idle_micros",
            MetricKind.COUNTER,
            "microseconds",
            ("ended_by",),
            Reduction.SUM,
            "Time the compute threads of a process had nothing to do, added up over the threads, by where the work "
            "came from that ended the wait. store: the bytes of a block had arrived. reader: a split of local files "
            "was admitted. process: another process of the run sent a payload, or the word that it had sent all. "
            "thread: another compute thread of the process handed it over. end: none came, because the run was over. "
            "A thread that waits can lack several of them at once, and only the first that came is named; a split "
            "can also have been held back for memory before it was asked for. A wait is counted when it is over.",
            relates_to=(
                "runtime.step_micros",
                "io.request_micros",
                "memory.wait_micros",
                "run.wall_micros",
            ),
            derivation="threads * (run.wall_micros - run.plan_micros) - step_micros - io.wait_micros - idle_micros = "
            "time between the calls, which is not measured",
        ),
        MetricSpec(
            "run.wall_micros",
            MetricKind.COUNTER,
            "microseconds",
            (),
            Reduction.MAX,
            "Wall time of the run in this process: in the calling process from its start, in a worker daemon from "
            "the arrival of its job.",
            relates_to=("run.plan_micros", "runtime.idle_micros"),
        ),
        MetricSpec(
            "run.plan_micros",
            MetricKind.COUNTER,
            "microseconds",
            ("part",),
            Reduction.SUM,
            "Time from the start of the run in a process until its stages started, by what it went to; plan_micros "
            "of the event run.planned is the sum. store: the thread that plans waited for headers and listings, "
            "which come from servers or local files. process: the process waited for the others of the run, to "
            "connect to them and until all were ready. compute: the rest. Absent until the stages start.",
            relates_to=("run.wall_micros", "io.requests"),
        ),
        MetricSpec(
            "runtime.cpu_micros",
            MetricKind.COUNTER,
            "microseconds",
            (),
            Reduction.SUM,
            "CPU time of the same calls that runtime.step_micros times by the wall clock.",
            relates_to=("runtime.step_micros",),
            derivation="step_micros - cpu_micros = time the thread was in a call and had no core, or waited for the "
            "operating system",
        ),
        MetricSpec(
            "process.cpu_user_micros",
            MetricKind.COUNTER,
            "microseconds",
            (),
            Reduction.SUM,
            "CPU time that all threads of a process spent in its own code from the start of the run in that "
            "process: the compute threads, the reader, the io threads, which take in and decrypt what a store "
            "answers, and in the calling process the Python program. A process that has another run under way "
            "counts that one's time too.",
            relates_to=("process.cpu_kernel_micros", "runtime.cpu_micros"),
            derivation="cpu_user_micros + cpu_kernel_micros - sum of runtime.cpu_micros = CPU time outside the "
            "calls of operators",
        ),
        MetricSpec(
            "process.cpu_kernel_micros",
            MetricKind.COUNTER,
            "microseconds",
            (),
            Reduction.SUM,
            "CPU time that the kernel spent for the threads of a process from the start of the run in that "
            "process: reading sockets and files, and mapping memory.",
            relates_to=("process.cpu_user_micros", "io.bytes_read", "transport.bytes_received"),
        ),
        MetricSpec(
            "process.cpu_throttled_micros",
            MetricKind.COUNTER,
            "microseconds",
            (),
            Reduction.SUM,
            "Time from the start of the run in which threads of a process's container were kept from running "
            "because the container had used up its CPU limit. Absent where nothing counts it: outside Linux, "
            "without a container, and under control groups of version 1.",
            relates_to=("process.cpu_user_micros", "runtime.step_micros"),
        ),
        # --- waiting before a stage ----------------------------------------------------------
        MetricSpec(
            "edge.queue_depth",
            MetricKind.GAUGE,
            "count",
            _EDGE,
            Reduction.MAX,
            "Payloads and advances waiting before the stage edge_dst of one process. The queues have no limit of "
            "their own: the reader is what waits. In front of the scan edge_src is reader, and the payloads are blocks "
            "read or, for local files, ready to be read. Elsewhere edge_src is the stage before edge_dst; in a run on "
            "several processes a payload can also come from an earlier stage or from another process.",
            relates_to=("memory.wait_micros", "runtime.step_micros"),
        ),
        # --- the input and its groups --------------------------------------------------------
        MetricSpec(
            "run.splits_total",
            MetricKind.GAUGE,
            "count",
            (),
            Reduction.SUM,
            "Splits that a process reads: the pieces in which the input is read, known before the first is read. In a "
            "run on several processes each has a share of the splits of the plan, and the shares add up to all of "
            "them.",
            relates_to=("run.splits_done",),
            derivation="splits_done / splits_total = progress",
            deterministic=True,
        ),
        MetricSpec(
            "run.splits_admitted",
            MetricKind.COUNTER,
            "count",
            (),
            Reduction.SUM,
            "Splits the reader of a process has paid memory for and started to read.",
            relates_to=("run.splits_done", "memory.wait_micros"),
            derivation="splits_admitted - splits_done = splits under way",
            deterministic=True,
        ),
        MetricSpec(
            "run.splits_done",
            MetricKind.COUNTER,
            "count",
            (),
            Reduction.SUM,
            "Splits that every stage of the process that read them has finished with. What that process has sent to "
            "another one because of them can still be under way there.",
            relates_to=("run.splits_total", "run.splits_admitted"),
            deterministic=True,
        ),
        MetricSpec(
            "run.advances",
            MetricKind.COUNTER,
            "count",
            (),
            Reduction.SUM,
            "How often a stage was told that groups are complete. One advance can close several groups.",
            relates_to=("operator.on_advance_calls", "output.groups_closed"),
        ),
        MetricSpec(
            "output.groups_total",
            MetricKind.GAUGE,
            "count",
            _OUTPUT,
            Reduction.SUM,
            "Groups of an output that close at a split known beforehand. State kept per block counts a group once "
            "per block, and state divided by a hash of the key once per bucket. In a run on several processes a group whose splits lie in several of them counts once in each "
            "of those, and once more in the process that merges it.",
            relates_to=("output.groups_closed",),
            deterministic=True,
        ),
        MetricSpec(
            "output.groups_closed",
            MetricKind.COUNTER,
            "count",
            _OUTPUT,
            Reduction.SUM,
            "Groups of an output whose state has been closed: turned into a result, or in a run on several processes "
            "sent to the process that merges the group, which counts the group again when it has merged all parts. "
            "Counted as output.groups_total counts them.",
            relates_to=("output.groups_total", "state.groups_open"),
            deterministic=True,
        ),
        # --- what each output keeps and writes -----------------------------------------------
        MetricSpec(
            "output.rows_kept",
            MetricKind.COUNTER,
            "rows",
            _OUTPUT,
            Reduction.SUM,
            "Cells of the input that the filter of an output kept. All of them if it has none.",
            relates_to=("operator.rows_in",),
            derivation="rows_kept / rows_in of the scan = selectivity",
            deterministic=True,
        ),
        MetricSpec(
            "output.rows_written",
            MetricKind.COUNTER,
            "rows",
            _OUTPUT,
            Reduction.SUM,
            "Rows of the table, or cells of the arrays, that the sink of an output took in.",
            relates_to=("output.bytes_written",),
            deterministic=True,
        ),
        MetricSpec(
            "output.bytes_written",
            MetricKind.COUNTER,
            "bytes",
            _OUTPUT,
            Reduction.SUM,
            "Bytes an output has in its file or files. 0 for a table that is returned to Python.",
            relates_to=("output.rows_written",),
        ),
        # --- state ---------------------------------------------------------------------------
        MetricSpec(
            "state.bytes",
            MetricKind.GAUGE,
            "bytes",
            (),
            Reduction.SUM,
            "State the instance holds for groups that are open. Only the scan and the state stage hold any, and in a "
            "run on several processes the merge stage.",
            relates_to=("state.stage_bytes", "memory.paid_bytes"),
        ),
        MetricSpec(
            "state.stage_bytes",
            MetricKind.GAUGE,
            "bytes",
            ("operator_id",),
            Reduction.MAX,
            "State that all instances of a stage in one process hold together. Its max is the most at one time, which "
            "the maxima of state.bytes do not add up to.",
            relates_to=("state.bytes", "state.groups_open"),
        ),
        MetricSpec(
            "state.groups_open",
            MetricKind.GAUGE,
            "count",
            (),
            Reduction.MAX,
            "Groups with a split admitted in a process whose state has not been closed there yet, over all outputs. A "
            "group that waits in the merge stage for the parts of other processes is not among them; "
            "state.stage_bytes of that stage has its bytes.",
            relates_to=("state.stage_bytes", "output.groups_total"),
        ),
        # --- memory --------------------------------------------------------------------------
        MetricSpec(
            "memory.paid_bytes",
            MetricKind.GAUGE,
            "bytes",
            (),
            Reduction.MAX,
            "What is reserved under the memory limit of a process: fixed buffers, what the process held before the "
            "run, the splits under way and open state. In a run on several processes also the state of the groups that "
            "the process merges, room for what other processes send it, and what it has sent that the receiver has "
            "not taken in yet. The reader admits a split only if it fits.",
            relates_to=("memory.wait_micros", "memory.resident_bytes", "transport.waiting_bytes"),
        ),
        MetricSpec(
            "memory.live_bytes",
            MetricKind.GAUGE,
            "bytes",
            (),
            Reduction.MAX,
            "What the engine has allocated, in blocks of 64 KiB and more. The least is not measured: min is the level "
            "at the snapshot.",
            relates_to=("memory.paid_bytes",),
        ),
        MetricSpec(
            "memory.resident_bytes",
            MetricKind.GAUGE,
            "bytes",
            (),
            Reduction.MAX,
            "Memory of the whole process as the operating system counts it, the Python interpreter included. Its max "
            "is the most the process ever had, which can be from before the run. The least is not measured: min is the "
            "level at the snapshot.",
            relates_to=("memory.paid_bytes", "process.rss_bytes"),
        ),
        MetricSpec(
            "memory.unreturned_bytes",
            MetricKind.GAUGE,
            "bytes",
            (),
            Reduction.LAST,
            "Bytes reserved during the run and not given back at its end. 0 in every completed run; the engine checks "
            "itself with it.",
            relates_to=("memory.paid_bytes",),
        ),
        MetricSpec(
            "memory.wait_micros",
            MetricKind.COUNTER,
            "microseconds",
            (),
            Reduction.SUM,
            "Time the reader of a process held back the next split because it did not fit into the memory limit of "
            "that process. The reader is the only part of the engine that waits for memory; the threads go on with "
            "what was admitted.",
            relates_to=("memory.waits", "memory.paid_bytes", "edge.queue_depth"),
        ),
        MetricSpec(
            "memory.waits",
            MetricKind.COUNTER,
            "count",
            (),
            Reduction.SUM,
            "How often the reader of a process held back a split for memory.",
            relates_to=("memory.wait_micros",),
        ),
        # --- input and output ----------------------------------------------------------------
        MetricSpec(
            "io.wait_micros",
            MetricKind.COUNTER,
            "microseconds",
            (),
            Reduction.SUM,
            "Wall time the scan spent reading local files. What comes from a server is read by other threads, and "
            "io.request_micros times it.",
            relates_to=("runtime.step_micros", "io.bytes_read"),
        ),
        MetricSpec(
            "io.requests",
            MetricKind.COUNTER,
            "count",
            (),
            Reduction.SUM,
            "Requests sent to servers, those for headers and the repeated ones included.",
            relates_to=("io.requests_repeated", "io.request_micros"),
        ),
        MetricSpec(
            "io.requests_repeated",
            MetricKind.COUNTER,
            "count",
            (),
            Reduction.SUM,
            "Requests sent again after an attempt that failed.",
            relates_to=("io.requests", "io.requests_failed"),
        ),
        MetricSpec(
            "io.requests_failed",
            MetricKind.COUNTER,
            "count",
            (),
            Reduction.SUM,
            "Requests that ended without their bytes, whether they were repeated or not.",
            relates_to=("io.requests", "io.requests_repeated"),
        ),
        MetricSpec(
            "io.bytes_read",
            MetricKind.COUNTER,
            "bytes",
            (),
            Reduction.SUM,
            "Bytes read from servers and local files, headers included.",
            relates_to=("io.requests",),
        ),
        MetricSpec(
            "io.request_micros",
            MetricKind.HISTOGRAM,
            "microseconds",
            (),
            Reduction.SUM,
            "Wall time of one request, from sending it until its last byte or its failure. Many are open at once, so "
            "the sum can exceed the wall time of the run.",
            relates_to=("io.requests", "io.in_flight"),
            boundaries=DURATION_US_BUCKETS,
        ),
        MetricSpec(
            "io.connections",
            MetricKind.COUNTER,
            "count",
            (),
            Reduction.SUM,
            "Connections that a request began to open. A request opens none when a connection of an earlier "
            "request to its server is free, also one of an earlier run of the process. Compare with "
            "io.in_flight: each request that is open holds a connection. A server that is addressed by an IP "
            "address is not counted.",
            relates_to=("io.requests", "io.in_flight", "io.lookups"),
        ),
        MetricSpec(
            "io.lookups",
            MetricKind.COUNTER,
            "count",
            (),
            Reduction.SUM,
            "Lookups of a server's name that a request started. A connection that is opened starts none when "
            "the process has the addresses already or another connection is looking them up, so a run that "
            "counts many reaches many servers, or its lookups fail.",
            relates_to=("io.lookup_micros", "io.connections"),
        ),
        MetricSpec(
            "io.lookup_micros",
            MetricKind.HISTOGRAM,
            "microseconds",
            (),
            Reduction.SUM,
            "Wall time of one lookup of a server's name, from asking the system until it answered. The requests "
            "that wait for the name are open meanwhile, so this time is also in io.request_micros.",
            relates_to=("io.lookups", "io.request_micros"),
            boundaries=DURATION_US_BUCKETS,
        ),
        MetricSpec(
            "io.in_flight",
            MetricKind.GAUGE,
            "count",
            (),
            Reduction.MAX,
            "Requests open at once.",
            relates_to=("io.capacity", "io.requests"),
        ),
        MetricSpec(
            "io.capacity",
            MetricKind.GAUGE,
            "count",
            (),
            Reduction.LAST,
            "The most requests a process keeps open at once.",
            relates_to=("io.in_flight",),
        ),
        # --- the cache that the processes of a run share ---------------------------------------
        MetricSpec(
            "cache.gets",
            MetricKind.COUNTER,
            "count",
            (),
            Reduction.SUM,
            "Byte ranges of distant stores that a process asked its cache for: those that it "
            "needs, and those that another process asked it for.",
            relates_to=(
                "cache.hits",
                "cache.peer_loads",
            ),
        ),
        MetricSpec(
            "cache.hits",
            MetricKind.COUNTER,
            "count",
            (),
            Reduction.SUM,
            "Those of cache.gets that the process had kept, from this run or an earlier one.",
            relates_to=("cache.gets",),
        ),
        MetricSpec(
            "cache.peer_loads",
            MetricKind.COUNTER,
            "count",
            (),
            Reduction.SUM,
            "Byte ranges of headers that a process asked another process for, which owns them.",
            relates_to=(
                "cache.gets",
                "cache.peer_bytes",
                "cache.peer_errors",
            ),
        ),
        MetricSpec(
            "cache.peer_errors",
            MetricKind.COUNTER,
            "count",
            (),
            Reduction.SUM,
            "Those of cache.peer_loads that the other process did not give. The process that "
            "asked has read them from the store itself.",
            relates_to=("cache.peer_loads",),
        ),
        MetricSpec(
            "cache.peer_bytes",
            MetricKind.COUNTER,
            "bytes",
            (),
            Reduction.SUM,
            "Bytes of headers that a process got from the caches of other processes. "
            "transport.bytes_received does not count them.",
            relates_to=(
                "cache.peer_loads",
                "io.bytes_read",
            ),
        ),
        MetricSpec(
            "cache.bytes",
            MetricKind.GAUGE,
            "bytes",
            (),
            Reduction.MAX,
            "What the cache of a process keeps. A worker daemon keeps it for the next run.",
            relates_to=(
                "cache.hits",
                "memory.resident_bytes",
            ),
        ),
        # --- state that does not fit into memory -----------------------------------------------
        MetricSpec(
            "spill.bytes_written",
            MetricKind.COUNTER,
            "bytes",
            (),
            Reduction.SUM,
            "State of a group_by that a process wrote to its spill folder, because it had more "
            "different integers than its memory has room for. Rows that come again after that are "
            "written again.",
            relates_to=(
                "spill.bytes_read",
                "memory.paid_bytes",
            ),
        ),
        MetricSpec(
            "spill.bytes_read",
            MetricKind.COUNTER,
            "bytes",
            (),
            Reduction.SUM,
            "Those of spill.bytes_written that were read again to merge them.",
            relates_to=("spill.bytes_written",),
        ),
        MetricSpec(
            "spill.wait_micros",
            MetricKind.COUNTER,
            "microseconds",
            (),
            Reduction.SUM,
            "Time that the compute threads of a process took to write and read spilled state, added "
            "up. It is a part of runtime.step_micros.",
            relates_to=(
                "spill.bytes_written",
                "runtime.step_micros",
            ),
        ),
        # --- errors --------------------------------------------------------------------------
        MetricSpec(
            "operator.errors",
            MetricKind.COUNTER,
            "count",
            ("exc_type",),
            Reduction.SUM,
            "Number of errors, by the Python exception that the run raises. A run ends at its first one. In a run on "
            "several processes each process counts the error that ended its part: the first one where it happened, "
            "and the same one in every process that was told of it.",
        ),
        # --- between the processes of a run ---------------------------------------------------
        # Only a run on several processes records these, in the row `transport` of each process. peer is the other
        # process, by the name that its own rows have as their node.
        MetricSpec(
            "transport.bytes_sent",
            MetricKind.COUNTER,
            "bytes",
            _PEER,
            Reduction.SUM,
            "Bytes of the frames written to the connection to the process peer: closed states for the groups that "
            "peer merges, compressed results for the process that has the sinks, and the words and figures that go "
            "with them. Counted at every tier, unlike operator.bytes_out: the length of a frame is known without a "
            "look at its payload.",
            relates_to=(
                "transport.bytes_received",
                "transport.frames_sent",
                "operator.bytes_out",
                "host.net_bytes_sent",
            ),
            stability=Stability.EXPERIMENTAL,
        ),
        MetricSpec(
            "transport.bytes_received",
            MetricKind.COUNTER,
            "bytes",
            _PEER,
            Reduction.SUM,
            "Bytes of the frames read from the connection to the process peer.",
            relates_to=("transport.bytes_sent", "transport.frames_received", "host.net_bytes_recv"),
            stability=Stability.EXPERIMENTAL,
        ),
        MetricSpec(
            "transport.frames_sent",
            MetricKind.COUNTER,
            "count",
            _PEER,
            Reduction.SUM,
            "Frames written to the connection to the process peer. A frame is one payload or one word, such as that "
            "a payload has been taken in or that a process has sent all its parts.",
            relates_to=("transport.bytes_sent", "transport.frames_received"),
            stability=Stability.EXPERIMENTAL,
        ),
        MetricSpec(
            "transport.frames_received",
            MetricKind.COUNTER,
            "count",
            _PEER,
            Reduction.SUM,
            "Frames read from the connection to the process peer.",
            relates_to=("transport.bytes_received", "transport.frames_sent"),
            stability=Stability.EXPERIMENTAL,
        ),
        MetricSpec(
            "transport.encode_micros",
            MetricKind.COUNTER,
            "microseconds",
            _PEER,
            Reduction.SUM,
            "Wall time spent turning what is sent to the process peer into the bytes of frames (Arrow IPC for a "
            "table). The threads of the connections spend it and no thread that computes, so it is in no "
            "runtime.step_micros.",
            relates_to=("transport.bytes_sent", "transport.decode_micros"),
            stability=Stability.EXPERIMENTAL,
        ),
        MetricSpec(
            "transport.decode_micros",
            MetricKind.COUNTER,
            "microseconds",
            _PEER,
            Reduction.SUM,
            "Wall time spent turning the frames read from the process peer into payloads. The threads of the "
            "connections spend it, as they do transport.encode_micros.",
            relates_to=("transport.bytes_received", "transport.encode_micros"),
            stability=Stability.EXPERIMENTAL,
        ),
        MetricSpec(
            "transport.waiting_bytes",
            MetricKind.GAUGE,
            "bytes",
            _PEER,
            Reduction.MAX,
            "Bytes of the payloads sent to the process peer that it has not taken in yet. Until it has, they stay "
            "reserved under the memory limit of the sender.",
            relates_to=("memory.paid_bytes", "memory.wait_micros", "transport.bytes_sent"),
            stability=Stability.EXPERIMENTAL,
        ),
        # --- hardware / process resources (sampled periodically by the SystemSampler) --------
        # Process-scoped: CPU/memory are shared across operators in one process, so these are not
        # attributed per-operator. They need psutil and are omitted without it. In a run on several processes each
        # process has a row of its own, told apart by its node, so these carry no labels. A worker daemon sends its
        # readings as whole numbers.
        MetricSpec(
            "process.cpu_percent",
            MetricKind.GAUGE,
            "percent",
            (),
            Reduction.LAST,
            "psutil.Process.cpu_percent() over the interval since the previous sample, where 100 "
            "equals one fully used CPU core.",
            relates_to=("runtime.cpu_micros",),
            stability=Stability.EXPERIMENTAL,
        ),
        MetricSpec(
            "process.rss_bytes",
            MetricKind.GAUGE,
            "bytes",
            (),
            Reduction.LAST,
            "psutil.Process.memory_info().rss: resident set size of this process at the sample.",
            relates_to=("memory.resident_bytes",),
            stability=Stability.EXPERIMENTAL,
        ),
        MetricSpec(
            "process.num_fds",
            MetricKind.GAUGE,
            "count",
            (),
            Reduction.LAST,
            "psutil.Process.num_fds(): open file descriptors at the sample (POSIX; omitted elsewhere).",
            stability=Stability.EXPERIMENTAL,
        ),
        MetricSpec(
            "process.num_threads",
            MetricKind.GAUGE,
            "count",
            (),
            Reduction.LAST,
            "psutil.Process.num_threads(): OS threads in this process at the sample.",
            stability=Stability.EXPERIMENTAL,
        ),
        MetricSpec(
            "host.cpu_percent",
            MetricKind.GAUGE,
            "percent",
            (),
            Reduction.LAST,
            "Host-wide CPU utilization since the previous sample, from psutil.cpu_times(), of all processes. Omitted "
            "while the operating system has not updated its figures. Processes of a run on one machine each report "
            "the reading of that machine.",
            stability=Stability.EXPERIMENTAL,
        ),
        MetricSpec(
            "host.mem_percent",
            MetricKind.GAUGE,
            "percent",
            (),
            Reduction.LAST,
            "psutil.virtual_memory().percent: fraction of host physical memory in use at the sample. Processes of a "
            "run on one machine each report the reading of that machine.",
            stability=Stability.EXPERIMENTAL,
        ),
        MetricSpec(
            "host.net_bytes_sent",
            MetricKind.GAUGE,
            "bytes",
            (),
            Reduction.LAST,
            "Bytes sent across all host network interfaces since the previous sample "
            "(psutil.net_io_counters delta), by all processes; the OS-level counterpart to transport.bytes_sent, "
            "which counts what one process of the run sent the others.",
            relates_to=("transport.bytes_sent",),
            stability=Stability.EXPERIMENTAL,
        ),
        MetricSpec(
            "host.net_bytes_recv",
            MetricKind.GAUGE,
            "bytes",
            (),
            Reduction.LAST,
            "Bytes received across all host network interfaces since the previous sample "
            "(psutil.net_io_counters delta), by all processes; the OS-level counterpart to io.bytes_read and "
            "transport.bytes_received.",
            relates_to=("io.bytes_read", "transport.bytes_received"),
            stability=Stability.EXPERIMENTAL,
        ),
    ]
}

EVENT_SPECS: dict[str, EventSpec] = {
    s.name: s
    for s in [
        EventSpec(
            "run.planned",
            ("splits", "groups", "bytes", "plan_micros"),
            "The headers are read and the plan is made: how many splits and groups it has, and at most how many "
            "bytes it reads.",
        ),
        EventSpec(
            "run.connected",
            ("connections", "micros"),
            "In a run on several processes, a process has its connections to the daemons. The calling process "
            "records it when every daemon has answered that it takes part: connections counts the daemons, and "
            "micros the time since the run began. A daemon records it when it has planned its part and has a "
            "connection to every other daemon: connections counts those, and micros the time since its job arrived.",
        ),
        EventSpec(
            "run.ready",
            ("micros",),
            "In a run on several processes, every daemon has told the calling process that it is ready. micros is "
            "how long the calling process waited for that after it had planned its own part and created the outputs.",
        ),
        EventSpec(
            "run.closed",
            ("finished", "micros"),
            "In a run on several processes, the calling process has closed its connections to the daemons. micros "
            "is the time since its own part of the run ended, which the wall time of the run leaves out. finished "
            "counts the daemons that had said by then that their part was over. A run that failed before its own part "
            "began has no such event.",
        ),
        EventSpec(
            "output.committed",
            ("output", "name", "rows", "bytes"),
            "An output became visible. output is its place among the outputs of the run.",
        ),
        EventSpec(
            "run.cancelled",
            (),
            "The run ended because of Ctrl-C or another signal whose handler raised.",
        ),
        EventSpec(
            "operator.error",
            (
                "operator_id",
                "op_class",
                "subtask_index",
                "phase",
                "exc_type",
                "message",
                "batch_rows",
                "split",
            ),
            "The error that ended the run. phase is plan, open, process, on_advance, read or runtime. batch_rows is "
            "the size of the payload at hand and split its rank, if there was one. In a run on several processes "
            "every process records the error that ended its part. One that was told the error of another process has "
            "phase runtime, and the name of that process in front of the message.",
        ),
        EventSpec(
            "group.closed",
            ("output", "group", "key", "block", "bucket", "rows", "split"),
            "The state of a group was turned into a result, because every split up to the one given is done. key has "
            "the values of the group; block is there if the state is kept per block, and bucket if it is divided by a hash "
            "of the key. rows is the size of the result, 0 "
            "for a group that got no row, and is left out if state of the group was spilled, because its rows are made "
            "later. In a run on several processes split counts within the splits of the "
            "process, and a group that was merged has none: it is done when the part of every process has arrived.",
            min_tier=Tier.COUNTERS_PLUS_EVENTS,
        ),
        EventSpec(
            "request.repeated",
            ("object", "attempt", "reason"),
            "A request to a server failed and was sent again.",
            min_tier=Tier.COUNTERS_PLUS_EVENTS,
        ),
        EventSpec(
            "memory.waited",
            ("split", "micros"),
            "The reader held back a split until it fitted into the memory limit.",
            min_tier=Tier.COUNTERS_PLUS_EVENTS,
        ),
        EventSpec(
            "split.finished",
            ("split",),
            "Every stage has finished with a split.",
            min_tier=Tier.FULL,
        ),
    ]
}


def metric_spec(name: str) -> MetricSpec:
    try:
        return METRIC_SPECS[name]
    except KeyError:
        raise KeyError(f"undeclared metric {name!r}; add a MetricSpec to METRIC_SPECS") from None
