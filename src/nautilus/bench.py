"""The benchmark harness: measure a pipeline's throughput with enough rigor to tell a real change from
run-to-run noise, and compare against a committed baseline so a regression fails loudly.

One run's rows/sec proves nothing — it is noisy, and on a shared laptop the noise can swamp a real 1.2x.
So :func:`measure` runs a pipeline ``trials`` times (after discarding a ``warmup``), reports the
**median** with the **interquartile range** as the spread, and records the machine it ran on, because a
throughput figure is only comparable on the same hardware. :func:`compare` calls a change real only when
it clears both a floor and twice the observed noise, so the harness never claims a win it cannot
distinguish from jitter. Each result also carries the row counts and a digest of the values that the run
returned, so a baseline check catches an output change that looks like a speed change — a correctness
regression, which does not depend on the machine and always fails.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

import nautilus
from nautilus import Dataset, Output, RunResult, TelemetryConfig, Tier
from nautilus.benchmarks import DEFAULT_BATCH, DEFAULT_KEYS, DEFAULT_ROWS
from nautilus.pipelines import Pipeline, load_pipeline
from nautilus.telemetry.report import RunReport
from nautilus.value_digest import ValueDigest, value_digest

DEFAULT_TRIALS = 5
DEFAULT_WARMUP = 1
#: A change smaller than this fraction of the baseline median is never called real, regardless of noise.
DEFAULT_THRESHOLD = 0.07
DEFAULT_BASELINE = Path("benchmarks/baseline.json")

#: A wider regression floor for individual benchmarks that swing more than the global floor allows on the
#: pinned runner. Applied per-benchmark, never to the whole gate. Give the reason beside each entry, and
#: drop it once the cause is found and fixed. Empty until the runner has shown such a benchmark.
PER_BENCHMARK_FLOOR: dict[str, float] = {}


# --- statistics --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Stats:
    """A measured metric reduced to a robust center and a spread. ``rel_spread`` (IQR / median) is the
    run-to-run noise as a fraction — the thing a real change must beat to be believed."""

    samples: tuple[float, ...]
    median: float
    iqr: float
    rel_spread: float
    min: float
    max: float


def summarize(samples: Sequence[float]) -> Stats:
    s = sorted(float(x) for x in samples)
    if not s:
        raise ValueError("cannot summarize zero samples")
    median = statistics.median(s)
    # Inclusive quartiles work for the small sample count a benchmark uses; IQR is the robust,
    # outlier-tolerant spread (a single hiccuped run moves the max but not the median or the quartiles).
    if len(s) >= 2:
        q1, _q2, q3 = statistics.quantiles(s, n=4, method="inclusive")
        iqr = q3 - q1
    else:
        iqr = 0.0
    return Stats(tuple(s), median, iqr, (iqr / median if median else 0.0), s[0], s[-1])


# --- environment (a throughput number is only comparable on the same machine) -------------------


@dataclass(frozen=True)
class Environment:
    nautilus_version: str
    python_version: str
    platform: str
    processor: str
    commit: str | None


def _cpu_model() -> str:
    """The CPU model, recorded so :func:`_same_machine` can tell whether a run is on the same hardware as
    the baseline (the pinned benchmark runner). ``platform.processor()`` is empty on Linux, so read
    ``/proc/cpuinfo``'s ``model name``; fall back to the architecture, then ``"unknown"``."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def current_environment() -> Environment:
    return Environment(
        nautilus_version=nautilus.__version__,
        python_version=platform.python_version(),
        platform=platform.platform(),
        processor=_cpu_model(),
        commit=_git_commit(),
    )


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5
        )
        return (out.stdout.strip() or None) if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


# --- a single measured result ------------------------------------------------------------------


@dataclass(frozen=True)
class BenchResult:
    pipeline: str
    #: rows, batch, keys, threads, memory (in bytes) and tier. ``None`` for threads and memory is the default of ``run``.
    scale: dict[str, int | None]
    trials: int
    throughput_rows_per_sec: Stats
    rows_in: int
    rows_out: int
    #: One per table that the run returned or wrote to Parquet. A Zarr output has none.
    value_digests: tuple[ValueDigest, ...]
    #: The output was the same in every trial but for the rounding of floats (a comparison is meaningless otherwise).
    deterministic: bool
    environment: Environment
    recorded_at: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def result_from_dict(d: dict[str, Any]) -> BenchResult:
    t, e = d["throughput_rows_per_sec"], d["environment"]
    return BenchResult(
        pipeline=str(d["pipeline"]),
        scale={k: None if v is None else int(v) for k, v in d["scale"].items()},
        trials=int(d["trials"]),
        throughput_rows_per_sec=Stats(
            tuple(float(x) for x in t["samples"]),
            float(t["median"]),
            float(t["iqr"]),
            float(t["rel_spread"]),
            float(t["min"]),
            float(t["max"]),
        ),
        rows_in=int(d["rows_in"]),
        rows_out=int(d["rows_out"]),
        value_digests=tuple(ValueDigest.from_dict(v) for v in d["value_digests"]),
        deterministic=bool(d["deterministic"]),
        environment=Environment(
            str(e["nautilus_version"]),
            str(e["python_version"]),
            str(e["platform"]),
            str(e["processor"]),
            (None if e["commit"] is None else str(e["commit"])),
        ),
        recorded_at=str(d["recorded_at"]),
    )


# --- running a pipeline ------------------------------------------------------------------------


@dataclass(frozen=True)
class _Produced:
    """What a run read and returned, to tell whether two runs computed the same."""

    rows_in: int
    rows_out: int
    digests: tuple[ValueDigest, ...]

    def is_same_as(self, other: _Produced) -> bool:
        """But for the last bits of floats, which depend on the order in which threads add them up."""
        return (
            (self.rows_in, self.rows_out) == (other.rows_in, other.rows_out)
            and len(self.digests) == len(other.digests)
            and all(a.close_to(b) for a, b in zip(self.digests, other.digests, strict=True))
        )


def _produced(result: BenchResult) -> _Produced:
    return _Produced(result.rows_in, result.rows_out, result.value_digests)


@contextmanager
def scaled_env(rows: int, batch: int, keys: int) -> Iterator[None]:
    """Set the scale of the synthetic inputs for the duration (restored after). A pipeline reads it when it is
    loaded. One with an input of its own ignores it, so the harness works for any pipeline."""
    overrides = {
        "NAUTILUS_BENCH_ROWS": str(rows),
        "NAUTILUS_BENCH_BATCH": str(batch),
        "NAUTILUS_BENCH_KEYS": str(keys),
    }
    # The scale dict does NOT record the knob that bench-skew reads, so clear any ambient value for the
    # duration — the pipeline falls back to its built-in default. Otherwise a stray env var would leak into a bench-check and make a deterministic baseline
    # look changed on one machine but not another.
    pinned = ("NAUTILUS_BENCH_SKEW",)
    saved = {k: os.environ.get(k) for k in (*overrides, *pinned)}
    os.environ.update(overrides)
    for k in pinned:
        os.environ.pop(k, None)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def run_once(
    loaded: Pipeline,
    *,
    threads: int | None,
    memory: int | None,
    tier: Tier,
    daemons: list[tuple[str, int]] | None = None,
    spill: str | None = None,
) -> RunResult:
    """Run an already-loaded pipeline. The CLI's ``run`` and this bench harness share it, so the two cannot
    drift. ``daemons`` and ``spill`` are those of :func:`nautilus.run`; only the CLI passes them, because a throughput
    that the harness records is that of this machine in memory."""
    outputs = [Output(loaded, "collect")] if isinstance(loaded, Dataset) else loaded
    config = TelemetryConfig(tier=tier)
    return nautilus.run(
        outputs, threads=threads, memory=memory, spill=spill, telemetry=config, daemons=daemons
    )


def _trial(
    loaded: Pipeline, *, threads: int | None, memory: int | None, tier: Tier
) -> tuple[RunReport, tuple[ValueDigest, ...]]:
    """Run once and digest what came out.

    A run refuses to replace a file, so outputs go to a temporary folder in place of their own paths.
    """
    if isinstance(loaded, Dataset):
        result = run_once(loaded, threads=threads, memory=memory, tier=tier)
        return result.telemetry, (value_digest(result),)
    with tempfile.TemporaryDirectory(prefix="nautilus-bench-") as folder:
        outputs, tables = [], []
        for at, output in enumerate(loaded):
            assert isinstance(output.sink, dict)  # A pipeline has no "collect" in a list.
            [verb] = output.sink
            path = str(Path(folder) / f"output-{at}")
            outputs.append(Output(output.dataset, {verb: {"path": path}}))
            if verb == "write_parquet":
                tables.append(path)
        report = run_once(outputs, threads=threads, memory=memory, tier=tier).telemetry
        return report, tuple(value_digest(pq.read_table(path)) for path in tables)


def measure(
    pipeline: str,
    *,
    rows: int = DEFAULT_ROWS,
    batch: int = DEFAULT_BATCH,
    keys: int = DEFAULT_KEYS,
    threads: int | None = None,
    memory: int | None = None,
    tier: Tier = Tier.COUNTERS,
    trials: int = DEFAULT_TRIALS,
    warmup: int = DEFAULT_WARMUP,
    environment: Environment | None = None,
    recorded_at: str = "",
    loaded: Pipeline | None = None,
) -> BenchResult:
    """Run ``pipeline`` ``warmup`` + ``trials`` times and reduce the trials to a :class:`BenchResult`.

    The row counts and the throughput need telemetry, so ``tier`` must be at least ``COUNTERS`` (the default). A
    caller that has loaded the pipeline already, at the same scale, passes it as ``loaded``."""
    if tier <= Tier.OFF:
        raise ValueError(
            "bench needs tier >= COUNTERS, because the rows that a run read are counted by its telemetry"
        )
    if loaded is None:
        with scaled_env(rows, batch, keys):
            loaded = load_pipeline(pipeline)
    for _ in range(warmup):
        _trial(loaded, threads=threads, memory=memory, tier=tier)
    throughputs: list[float] = []
    outputs: list[_Produced] = []
    for _ in range(trials):
        report, digests = _trial(loaded, threads=threads, memory=memory, tier=tier)
        throughputs.append(report.throughput_rows_per_sec())
        summary = report.summary
        outputs.append(_Produced(summary.total_rows_in, summary.total_rows_out, digests))
    throughput = summarize(throughputs)
    first = outputs[0]
    return BenchResult(
        pipeline=pipeline,
        scale={
            "rows": rows,
            "batch": batch,
            "keys": keys,
            "threads": threads,
            "memory": memory,
            "tier": int(tier),
        },
        trials=trials,
        throughput_rows_per_sec=throughput,
        rows_in=first.rows_in,
        rows_out=first.rows_out,
        value_digests=first.digests,
        deterministic=all(first.is_same_as(other) for other in outputs[1:]),
        environment=environment or current_environment(),
        recorded_at=recorded_at,
    )


def measure_like(result: BenchResult, **overrides: Any) -> BenchResult:
    """Re-measure at exactly a recorded result's scale (what ``bench-check`` does, so the comparison is
    apples-to-apples)."""
    scale: dict[str, Any] = {**result.scale, "tier": Tier(result.scale["tier"] or 0)}
    return measure(result.pipeline, **{**scale, "trials": result.trials, **overrides})


# --- comparison (the honesty: only beat-the-noise changes count) -------------------------------

# A comparison status. Order of precedence when classifying:
#   nondeterministic  either run's output wobbled across trials, so there is no stable correctness
#                     anchor — reported, never failed (checked first, before the outputs are compared).
#   OUTPUT-CHANGED  row counts or values differ — the change altered results. Machine-independent,
#                   always a failure (a "faster" run that computes something else is not faster).
#   machine-differs outputs match but the baseline ran on different hardware — a different CPU model or
#                   OS image — so throughput is not comparable — reported, never failed.
#   REGRESSED       median throughput fell by more than the noise-aware threshold.
#   IMPROVED        median throughput rose by more than the threshold.
#   unchanged       within the noise floor — no claim either way.


@dataclass(frozen=True)
class Comparison:
    pipeline: str
    status: str
    delta: float  # signed relative change in median throughput (new - base) / base
    threshold: float  # the bar the change had to clear, = max(floor, 2 x noise)
    base_median: float
    new_median: float
    noise: float


def _same_machine(a: Environment, b: Environment) -> bool:
    """Whether two runs are on comparable hardware, so a throughput delta is meaningful. The baseline is
    recorded on the pinned benchmark runner; a run on any other machine (a dev laptop, a shared CI runner)
    differs in OS image (``platform``) or CPU model (``processor``), and a memory-bound pipeline's
    throughput swings with the CPU — so a mismatch reads as ``machine-differs`` (throughput skipped,
    output still checked) rather than a false regression."""
    return a.platform == b.platform and a.processor == b.processor


def compare(
    base: BenchResult, current: BenchResult, *, min_threshold: float = DEFAULT_THRESHOLD
) -> Comparison:
    b, c = base.throughput_rows_per_sec, current.throughput_rows_per_sec
    delta = (c.median - b.median) / b.median if b.median else 0.0
    noise = max(b.rel_spread, c.rel_spread)
    threshold = max(min_threshold, 2 * noise)
    if not base.deterministic or not current.deterministic:
        # A run whose output wobbled across trials has no stable correctness anchor, so a
        # mismatch is not evidence the output changed — report it, never fail on it.
        status = "nondeterministic"
    elif not _produced(base).is_same_as(_produced(current)):
        status = "OUTPUT-CHANGED"
    elif not _same_machine(base.environment, current.environment):
        status = "machine-differs"
    elif delta < -threshold:
        status = "REGRESSED"
    elif delta > threshold:
        status = "IMPROVED"
    else:
        status = "unchanged"
    return Comparison(current.pipeline, status, delta, threshold, b.median, c.median, noise)


def is_failure(status: str) -> bool:
    """A status that should fail a regression check (and a CI exit code)."""
    return status in ("OUTPUT-CHANGED", "REGRESSED")


def threshold_for(pipeline: str, base: float) -> float:
    """The regression floor to gate ``pipeline`` on: the caller's ``base`` floor, widened for a benchmark
    with a known wider swing on the runner (see :data:`PER_BENCHMARK_FLOOR`), but never narrowed."""
    return max(base, PER_BENCHMARK_FLOOR.get(pipeline, 0.0))


# --- baseline file -----------------------------------------------------------------------------

#: Version 1 is the baseline of the Python engine, which has other fields.
BASELINE_VERSION = 2


def load_baseline(path: Path) -> dict[str, BenchResult]:
    """The recorded results by name. Raises ``ValueError`` for a file that this version cannot compare with."""
    raw = json.loads(path.read_text())
    if raw.get("version") != BASELINE_VERSION:
        raise ValueError(
            f"{path} has version {raw.get('version')} and not {BASELINE_VERSION}; delete it and record a new one"
        )
    return {name: result_from_dict(d) for name, d in raw.get("results", {}).items()}


def save_baseline(path: Path, results: dict[str, BenchResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": BASELINE_VERSION,
        "note": (
            "Throughput is recorded on the pinned benchmark runner and gated only on matching hardware "
            "(see each entry's environment); the row counts and value_digests are portable and anchor output "
            "correctness on any machine. Maintained by `nautilus bench-check --update`."
        ),
        "results": {name: r.to_dict() for name, r in sorted(results.items())},
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
