"""The RunReport tree and ``build_report`` — aggregate per-instance snapshots into one versioned report.

The report is a tree of frozen dataclasses. The schema is treated as a public API
(:data:`REPORT_SCHEMA_VERSION`) so a benchmark/diff tool can consume it. Only *raw* facts are
stored — ratios like rows/sec and busy % are computed on demand by the query helpers, never persisted,
so warmup differences cannot create false regressions in a diff. (Selectivity is not computed here at
all; it is emitted only as a derivation hint for consumers — see the markdown digest.)

A run on several processes gives one report. ``operators`` keeps the rows of every process apart, each with its
``node``. What is summed over the instances of a stage (the topology, ``edges``, ``summary.per_stage``) is summed over
the processes as well, because a stage does the same work in each of them.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast

from nautilus.telemetry.model import EventRecord, InstanceSnapshot, Labels, Snapshot

# v5: the rows and events of several processes — `node` on events and errors, the kind `transport`
# (v4: the native engine — stages, splits and one memory limit; v3: main)
REPORT_SCHEMA_VERSION = 5

#: The numeric :class:`OperatorSummary` fields that :meth:`RunReport.ranked_by` may sort on.
RANKABLE_FIELDS: frozenset[str] = frozenset(
    {
        "busy_micros_total",
        "cpu_micros_total",
        "io_wait_micros_total",
        "rows_in_total",
        "rows_out_total",
        "error_count",
    }
)

#: The kinds of the instances that data passes through. Of the others each process has one row: ``run`` for its part
#: of the run as a whole, ``store`` for what fetches the input, ``transport`` for what it exchanges with the other
#: processes of the run, and ``process`` for the hardware figures.
STAGE_KINDS: frozenset[str] = frozenset({"source", "one_input", "sink"})


# --- Topology ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OperatorNode:
    """A stage. Its ``num_subtasks`` instances, counted over all processes, do the same work side by side, each on one
    thread at a time."""

    operator_id: str
    op_class: str
    kind: str
    num_subtasks: int = 1


@dataclass(frozen=True, slots=True)
class Edge:
    src_operator_id: str
    dst_operator_id: str


@dataclass(frozen=True, slots=True)
class Topology:
    nodes: tuple[OperatorNode, ...]
    edges: tuple[Edge, ...]


# --- Per-operator series -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CounterPoint:
    name: str
    labels: Labels
    value: int


@dataclass(frozen=True, slots=True)
class GaugePoint:
    name: str
    labels: Labels
    last: float
    min: float
    max: float


@dataclass(frozen=True, slots=True)
class HistogramPoint:
    name: str
    labels: Labels
    boundaries: tuple[int, ...]
    buckets: tuple[int, ...]
    count: int
    sum: int
    min: int | None
    max: int | None


@dataclass(frozen=True, slots=True)
class OperatorStats:
    """Everything one instance has recorded, each series under its name in the catalog."""

    operator_id: str
    op_class: str
    kind: str
    subtask_index: int
    node: str
    counters: tuple[CounterPoint, ...]
    gauges: tuple[GaugePoint, ...]
    histograms: tuple[HistogramPoint, ...]
    error_count: int


@dataclass(frozen=True, slots=True)
class EdgeStats:
    """What went into a stage, over all its instances. Blocks reach the first stage from ``reader``.

    Each process has a queue of its own in front of a stage. One entry stands for those of all processes.
    """

    src_operator_id: str
    dst_operator_id: str
    batches_received_total: int
    rows_received_total: int
    #: The most that waited at one time in one process. The queues of two processes are not added up, because their
    #: highest levels need not fall together.
    max_queue_depth: int


@dataclass(frozen=True, slots=True)
class ErrorRecord:
    operator_id: str
    op_class: str
    subtask_index: int | None
    phase: str
    exc_type: str
    message: str
    at_micros: int
    batch_rows: int | None
    split: int | None
    #: The process that recorded it. A run on several processes has one record of an error from each process whose
    #: part the error ended.
    node: str = "local"


@dataclass(frozen=True, slots=True)
class RunMeta:
    run_id: str
    started_at_micros: int
    ended_at_micros: int
    wall_micros: int
    #: The versions are those of the process that called :func:`nautilus.run`.
    nautilus_version: str
    python_version: str
    config_digest: str
    #: ``threads``, ``cores`` and ``memory_limit_bytes`` are sums over the processes of the run.
    threads: int
    cores: int
    memory_limit_bytes: int


@dataclass(frozen=True, slots=True)
class OperatorSummary:
    """One instance of a stage."""

    operator_id: str
    subtask_index: int
    node: str
    busy_micros_total: int
    cpu_micros_total: int
    io_wait_micros_total: int
    rows_in_total: int
    rows_out_total: int
    error_count: int


@dataclass(frozen=True, slots=True)
class StageSummary:
    """All instances of a stage together, those of every process, and of the busiest one its busy time."""

    operator_id: str
    num_subtasks: int
    batches_in_total: int
    rows_in_total: int
    rows_out_total: int
    busy_micros_total: int
    #: Near the wall time of the run, more threads cannot make the stage faster.
    busiest_micros: int
    error_count: int


@dataclass(frozen=True, slots=True)
class ProcessTimes:
    """What the time of one process went to. How the figures add up is in the catalog, at ``runtime.idle_micros``."""

    node: str
    #: ``run.wall_micros``.
    wall_micros: int
    #: ``run.plan_micros`` by its parts.
    plan_store_micros: int
    plan_process_micros: int
    plan_compute_micros: int
    #: ``runtime.step_micros`` and ``io.wait_micros`` of all stages.
    busy_micros: int
    file_read_micros: int
    #: ``runtime.idle_micros`` by what ended the wait.
    idle_store_micros: int
    idle_process_micros: int
    idle_reader_micros: int
    idle_thread_micros: int
    idle_end_micros: int


@dataclass(frozen=True, slots=True)
class RunSummary:
    wall_micros: int
    splits_total: int
    splits_done: int
    #: Cells of the input that were decoded.
    total_rows_in: int
    #: Rows, or cells of arrays, that all outputs together have.
    total_rows_out: int
    #: An error that ended the parts of several processes counts once for each of them.
    total_errors: int
    #: How long the readers held back the next split for the memory limit of their process, added up.
    memory_wait_micros: int
    #: In the order in which data passes them.
    per_stage: tuple[StageSummary, ...]
    per_operator: tuple[OperatorSummary, ...]
    #: In the order of :attr:`RunReport.nodes`.
    per_process: tuple[ProcessTimes, ...]
    deepest_queue: tuple[str, int] | None


@dataclass(frozen=True, slots=True)
class RunReport:
    schema_version: int
    nautilus_version: str
    run_id: str
    #: ``completed``, ``failed`` or ``cancelled``; of a run under way ``waiting``, ``planning`` or ``running``.
    status: str
    meta: RunMeta
    #: The names of the outputs. The label ``output`` of a metric is a place in this tuple.
    outputs: tuple[str, ...]
    #: What :func:`nautilus.explain` prints for this run.
    plan: str
    topology: Topology | None
    operators: tuple[OperatorStats, ...]
    edges: tuple[EdgeStats, ...]
    events: tuple[EventRecord, ...]
    #: Events discarded because the bounded event log overflowed (0 = the log is complete).
    events_dropped: int
    errors: tuple[ErrorRecord, ...]
    summary: RunSummary

    def to_dict(self) -> dict[str, object]:
        """The report as plain values, with the catalog entries of the metrics and events in it."""
        from nautilus.telemetry.report.serialize import report_to_dict

        return report_to_dict(self)

    def to_json(self, *, indent: int | None = None) -> str:
        """:meth:`to_dict` as text, with sorted keys."""
        from nautilus.telemetry.report.serialize import report_to_json

        return report_to_json(self, indent=indent)

    def to_markdown(self, *, token_budget: int = 4000) -> str:
        """A compact digest for an agent to read. Every number in it is also in :meth:`to_json`."""
        from nautilus.telemetry.report.serialize import report_to_markdown

        return report_to_markdown(self, token_budget=token_budget)

    # --- Query helpers: sort / filter / project. They surface facts; they never diagnose. --------

    @property
    def nodes(self) -> tuple[str, ...]:
        """The processes that the report has rows of, the calling process first: ``local``, then the worker daemons
        of the run as ``worker-<i>@<host>``."""
        return tuple(dict.fromkeys(o.node for o in self.operators))

    def operator(
        self, operator_id: str, subtask_index: int = 0, node: str | None = None
    ) -> OperatorStats | None:
        """One instance of a stage, or the row ``run``, ``store``, ``transport`` or ``process``.

        ``node`` names the process, as :attr:`nodes` lists them. Without it the first process that has such a row
        is taken, which is the calling process if it has one.
        """
        return next(
            (
                o
                for o in self.operators
                if o.operator_id == operator_id
                and o.subtask_index == subtask_index
                and node in (None, o.node)
            ),
            None,
        )

    def edge(self, src: str, dst: str) -> EdgeStats | None:
        return next(
            (e for e in self.edges if e.src_operator_id == src and e.dst_operator_id == dst), None
        )

    def total(self, name: str) -> int:
        """A counter of the catalog, summed over all instances of all processes and all labels. 0 if nothing recorded
        it."""
        return sum(_point_total(o.counters, name) for o in self.operators)

    def peak(self, name: str) -> float | None:
        """The largest value that a gauge of the catalog had in any instance of any process. ``None`` if nothing
        recorded it."""
        return max(
            (g.max for o in self.operators for g in o.gauges if g.name == name), default=None
        )

    def progress(self) -> float:
        """The part of the splits that is done, from 0 to 1. All splits can be done a moment before the outputs
        are visible; ``status`` then still says ``running``."""
        s = self.summary
        if self.status == "completed":
            return 1.0
        return s.splits_done / s.splits_total if s.splits_total else 0.0

    def ranked_by(self, field: str) -> list[OperatorSummary]:
        """Instances sorted descending by one named raw field of :class:`OperatorSummary`."""
        if field not in RANKABLE_FIELDS:
            raise KeyError(f"unknown rank axis {field!r}; choose one of {sorted(RANKABLE_FIELDS)}")
        return sorted(self.summary.per_operator, key=lambda s: getattr(s, field), reverse=True)

    def by_self_time(self) -> list[OperatorSummary]:
        return self.ranked_by("busy_micros_total")

    def by_io_wait(self) -> list[OperatorSummary]:
        """By the time an instance read local files. Nothing else in the engine waits inside a stage."""
        return self.ranked_by("io_wait_micros_total")

    def throughput_rows_per_sec(self) -> float:
        """End-to-end throughput: cells of the input per wall-clock second (derived on demand, never
        persisted). The headline number for comparing two runs of the same pipeline."""
        return (
            self.summary.total_rows_in / (self.meta.wall_micros / 1_000_000)
            if self.meta.wall_micros
            else 0.0
        )

    def by_occupancy(self) -> list[tuple[str, float]]:
        """Per-instance occupancy — self-time (``runtime.step_micros``) as a fraction of wall — highest
        first (derived on demand, never persisted). Returns ``(operator_id, busy_fraction)``."""
        wall = self.meta.wall_micros
        ranked = [
            (s.operator_id, (s.busy_micros_total / wall if wall else 0.0))
            for s in self.summary.per_operator
        ]
        return sorted(ranked, key=lambda kv: kv[1], reverse=True)

    def by_rows_per_sec(self) -> list[tuple[str, float]]:
        """Instances ranked by rows_in per second of self-time (a derived ratio, computed on demand
        and never persisted). Returns ``(operator_id, rows_per_sec)``."""
        ranked = [
            (
                s.operator_id,
                (
                    s.rows_in_total / (s.busy_micros_total / 1_000_000)
                    if s.busy_micros_total
                    else 0.0
                ),
            )
            for s in self.summary.per_operator
        ]
        return sorted(ranked, key=lambda kv: kv[1], reverse=True)


# --- Aggregation helpers -----------------------------------------------------------------------


def _point_total(points: tuple[CounterPoint, ...], name: str) -> int:
    return sum(p.value for p in points if p.name == name)


def _operator_stats(s: InstanceSnapshot) -> OperatorStats:
    counters = tuple(CounterPoint(n, lbls, v) for (n, lbls), v in sorted(s.counters.items()))
    gauges = tuple(
        GaugePoint(n, lbls, float(last), float(mn), float(mx))
        for (n, lbls), (last, mn, mx) in sorted(s.gauges.items())
    )
    histograms = tuple(
        HistogramPoint(n, lbls, h.boundaries, h.buckets, h.count, h.sum, h.min, h.max)
        for (n, lbls), h in sorted(s.histograms.items(), key=lambda item: item[0])
    )
    return OperatorStats(
        operator_id=s.operator_id,
        op_class=s.op_class,
        kind=s.kind,
        subtask_index=s.subtask_index,
        node=s.node,
        counters=counters,
        gauges=gauges,
        histograms=histograms,
        error_count=_point_total(counters, "operator.errors"),
    )


def _operator_summary(o: OperatorStats) -> OperatorSummary:
    return OperatorSummary(
        operator_id=o.operator_id,
        subtask_index=o.subtask_index,
        node=o.node,
        busy_micros_total=_point_total(o.counters, "runtime.step_micros"),
        cpu_micros_total=_point_total(o.counters, "runtime.cpu_micros"),
        io_wait_micros_total=_point_total(o.counters, "io.wait_micros"),
        rows_in_total=_point_total(o.counters, "operator.rows_in"),
        rows_out_total=_point_total(o.counters, "operator.rows_out"),
        error_count=o.error_count,
    )


def _stage_summary(instances: list[OperatorStats]) -> StageSummary:
    summaries = [_operator_summary(o) for o in instances]
    return StageSummary(
        operator_id=instances[0].operator_id,
        num_subtasks=len(instances),
        batches_in_total=sum(_point_total(o.counters, "operator.batches_in") for o in instances),
        rows_in_total=sum(s.rows_in_total for s in summaries),
        rows_out_total=sum(s.rows_out_total for s in summaries),
        busy_micros_total=sum(s.busy_micros_total for s in summaries),
        busiest_micros=max(s.busy_micros_total for s in summaries),
        error_count=sum(s.error_count for s in summaries),
    )


def _stages(operators: tuple[OperatorStats, ...]) -> dict[str, list[OperatorStats]]:
    """The instances of each stage over all processes, the stages in the order in which data passes them.

    The rows of one process have that order, but a process can be without a stage that another has: only some
    merge, and only the calling process has sinks. So a stage that the processes before did not have is put behind
    the stage that it follows in its own process.
    """
    order: list[str] = []
    stages: dict[str, list[OperatorStats]] = {}
    # The stage of the last row of each process.
    before: dict[str, str] = {}
    for o in operators:
        if o.kind not in STAGE_KINDS:
            continue
        if o.operator_id not in stages:
            follows = before.get(o.node)
            order.insert(order.index(follows) + 1 if follows is not None else 0, o.operator_id)
        stages.setdefault(o.operator_id, []).append(o)
        before[o.node] = o.operator_id
    return {name: stages[name] for name in order}


def _build_edges(
    operators: tuple[OperatorStats, ...], per_stage: tuple[StageSummary, ...]
) -> tuple[EdgeStats, ...]:
    """The figures of the queues, which are labelled with the stages on both sides of them: one entry for the
    queues of all processes that have the same two stages."""
    received = {stage.operator_id: stage for stage in per_stage}
    order = list(received)
    deepest: dict[tuple[str, str], int] = {}
    for o in operators:
        for g in o.gauges:
            if g.name != "edge.queue_depth":
                continue
            labels = dict(g.labels)
            src, dst = labels["edge_src"], labels["edge_dst"]
            if dst not in received:
                continue
            at = order.index(dst)
            # A process names the stage before in its own list of stages, also when no process has an instance of
            # that one, as with the merge stage of a run in which no group has splits in two processes. The entry
            # then names the stage before that has instances. `reader` in front of the first stage is none.
            if at > 0 and src not in received:
                src = order[at - 1]
            deepest[src, dst] = max(deepest.get((src, dst), 0), int(g.max))
    # By the stage that receives; `sorted` keeps two queues in front of one stage in the order of the rows.
    return tuple(
        EdgeStats(
            src_operator_id=src,
            dst_operator_id=dst,
            batches_received_total=received[dst].batches_in_total,
            rows_received_total=received[dst].rows_in_total,
            max_queue_depth=depth,
        )
        for (src, dst), depth in sorted(deepest.items(), key=lambda edge: order.index(edge[0][1]))
    )


def _build_topology(stages: dict[str, list[OperatorStats]]) -> Topology | None:
    if not stages:
        return None
    nodes = tuple(
        OperatorNode(name, of[0].op_class, of[0].kind, num_subtasks=len(of))
        for name, of in stages.items()
    )
    ids = [n.operator_id for n in nodes]
    return Topology(nodes, tuple(Edge(a, b) for a, b in zip(ids, ids[1:], strict=False)))


def _build_errors(events: tuple[EventRecord, ...]) -> tuple[ErrorRecord, ...]:
    errors: list[ErrorRecord] = []
    for ev in events:
        if ev.name != "operator.error":
            continue
        f = ev.as_dict()
        errors.append(
            ErrorRecord(
                operator_id=str(f.get("operator_id", ev.operator_id)),
                op_class=str(f.get("op_class", "")),
                subtask_index=_opt_int(f.get("subtask_index")),
                phase=str(f.get("phase", "")),
                exc_type=str(f.get("exc_type", "")),
                message=str(f.get("message", "")),
                at_micros=ev.at_micros,
                batch_rows=_opt_int(f.get("batch_rows")),
                split=_opt_int(f.get("split")),
                node=ev.node,
            )
        )
    return tuple(errors)


def _opt_int(v: object) -> int | None:
    return None if v is None else cast(int, v)


def _process_times(node: str, operators: Iterable[OperatorStats]) -> ProcessTimes:
    counters = [c for o in operators if o.node == node for c in o.counters]

    def of(name: str, label: str | None = None) -> int:
        return sum(
            c.value
            for c in counters
            if c.name == name and label in (None, *(v for _, v in c.labels))
        )

    return ProcessTimes(
        node=node,
        wall_micros=of("run.wall_micros"),
        plan_store_micros=of("run.plan_micros", "store"),
        plan_process_micros=of("run.plan_micros", "process"),
        plan_compute_micros=of("run.plan_micros", "compute"),
        busy_micros=of("runtime.step_micros"),
        file_read_micros=of("io.wait_micros"),
        idle_store_micros=of("runtime.idle_micros", "store"),
        idle_process_micros=of("runtime.idle_micros", "process"),
        idle_reader_micros=of("runtime.idle_micros", "reader"),
        idle_thread_micros=of("runtime.idle_micros", "thread"),
        idle_end_micros=of("runtime.idle_micros", "end"),
    )


def build_report(snapshot: Snapshot, *, meta: RunMeta) -> RunReport:
    """Aggregate what the engine has recorded into one immutable :class:`RunReport`."""
    operators = tuple(_operator_stats(s) for s in snapshot.instances)
    stages = _stages(operators)
    per_stage = tuple(_stage_summary(of) for of in stages.values())
    edges = _build_edges(operators, per_stage)
    events = tuple(sorted(snapshot.events, key=lambda e: (e.at_micros, e.seq)))

    def total(name: str, kind: str | None = None) -> int:
        return sum(_point_total(o.counters, name) for o in operators if kind in (None, o.kind))

    splits = [g.last for o in operators for g in o.gauges if g.name == "run.splits_total"]
    summary = RunSummary(
        wall_micros=meta.wall_micros,
        splits_total=int(sum(splits)),
        splits_done=total("run.splits_done"),
        total_rows_in=total("operator.rows_in", "source"),
        total_rows_out=total("output.rows_written"),
        total_errors=sum(o.error_count for o in operators),
        memory_wait_micros=total("memory.wait_micros"),
        per_stage=per_stage,
        # The run, store, transport and process rows are not dataflow stages; report.operator("process") and the like
        # have them.
        per_operator=tuple(_operator_summary(o) for o in operators if o.kind in STAGE_KINDS),
        per_process=tuple(
            _process_times(node, operators) for node in dict.fromkeys(o.node for o in operators)
        ),
        deepest_queue=max(
            ((f"{e.src_operator_id}->{e.dst_operator_id}", e.max_queue_depth) for e in edges),
            key=lambda kv: kv[1],
            default=None,
        ),
    )
    return RunReport(
        schema_version=REPORT_SCHEMA_VERSION,
        nautilus_version=meta.nautilus_version,
        run_id=meta.run_id,
        status=snapshot.status,
        meta=meta,
        outputs=snapshot.outputs,
        plan=snapshot.plan,
        topology=_build_topology(stages),
        operators=operators,
        edges=edges,
        events=events,
        events_dropped=snapshot.events_dropped,
        errors=_build_errors(events),
        summary=summary,
    )
