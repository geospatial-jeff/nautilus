"""The ``nautilus`` command-line interface.

Run pipelines and read their telemetry. ``nautilus task`` prints a prompt for an AI coding agent: the
task, a run's telemetry, what each metric means, and which files to read. ``nautilus worker`` makes the process a
worker daemon, and ``--daemons`` divides a run among such daemons and the process of the command.
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import typer
from pyarrow.dataset import dataset
from rich.console import Console
from rich.filesize import decimal
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

import nautilus
from nautilus import Dataset, Output, RunResult
from nautilus._dataset import _bytes
from nautilus.bench import (
    DEFAULT_BASELINE,
    DEFAULT_THRESHOLD,
    DEFAULT_TRIALS,
    DEFAULT_WARMUP,
    BenchResult,
    Comparison,
    compare,
    is_failure,
    load_baseline,
    measure,
    measure_like,
    run_once,
    save_baseline,
    scaled_env,
    threshold_for,
)
from nautilus.benchmarks import DEFAULT_BATCH, DEFAULT_KEYS, DEFAULT_ROWS
from nautilus.pipelines import EXAMPLES, Pipeline, load_pipeline
from nautilus.security.secret import SecretError
from nautilus.telemetry import METRIC_SPECS, TelemetryConfig, Tier
from nautilus.telemetry.report.reference import render_reference, write_reference
from nautilus.telemetry.report.report import OperatorStats, RunReport

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Nautilus — a streaming engine for computations over arrays and tables, with built-in telemetry.",
)
console = Console()
# status/diagnostics go here so that the JSON of --show json and bench --json is alone on stdout
err_console = Console(stderr=True)

_TIERS = {
    "off": Tier.OFF,
    "counters": Tier.COUNTERS,
    "events": Tier.COUNTERS_PLUS_EVENTS,
    "full": Tier.FULL,
}

_THREADS_HELP = "Threads that compute in this process; defaults to one per core."
_MEMORY_HELP = (
    "Limit on the whole process, in bytes or as '2GB'; defaults to half of the machine's memory."
)
_SPILL_HELP = "Folder for state that does not fit into --memory; defaults to the system's for temporary files."
_DAEMONS_HELP = (
    "host:port,... of worker daemons to dial (or $NAUTILUS_DAEMONS); "
    "the run is divided among them and this process."
)


def _tier(name: str) -> Tier:
    try:
        return _TIERS[name.lower()]
    except KeyError:
        raise typer.BadParameter(f"telemetry must be one of: {', '.join(_TIERS)}") from None


def _memory(value: str | None, name: str = "memory") -> int | None:
    """``--memory``, or the option of another ``name``, in bytes: plain digits, or a size as ``nautilus.run`` takes
    it."""
    if value is None or value.isdecimal():
        return None if value is None else int(value)
    try:
        return _bytes(value, name)
    except ValueError as e:
        raise typer.BadParameter(str(e), param_hint=f"--{name}") from None


def _split_host_port(value: str) -> tuple[str, int]:
    """``HOST:PORT`` as a pair. The port is what follows the last colon, and 0 is one: a daemon listens on any free
    port then."""
    host, sep, port = value.rpartition(":")
    if not sep or not host:
        raise typer.BadParameter(f"expected HOST:PORT, got {value!r}")
    # isascii: int() takes digits of other scripts as well.
    if not (port.isascii() and port.isdecimal() and len(port) <= 5 and int(port) < 65536):
        raise typer.BadParameter(f"invalid port in {value!r}")
    return host, int(port)


def _parse_daemons(value: str | None) -> list[tuple[str, int]] | None:
    """``--daemons`` as the roster that ``nautilus.run`` takes: ``host:port,host:port,…`` of the option, or else of
    ``$NAUTILUS_DAEMONS``. ``None``, a run on this process alone, if neither is set."""
    raw = value or os.environ.get("NAUTILUS_DAEMONS")
    if not raw:
        return None
    return [_split_host_port(item.strip()) for item in raw.split(",") if item.strip()]


def _load(pipeline: str) -> Pipeline:
    # What the function itself raises counts as well: a verb refuses a mistake while the function calls it.
    try:
        return load_pipeline(pipeline)
    except (KeyError, ImportError, AttributeError, TypeError, ValueError, OSError) as e:
        _complain("could not load pipeline", pipeline, e)
        raise typer.Exit(code=2) from None


#: What the engine raises when it refuses a plan or a run fails. NotImplementedError is a RuntimeError.
_ENGINE_ERRORS = (ValueError, TypeError, OSError, MemoryError, RuntimeError)


def _complain(what: str, pipeline: str, error: Exception) -> None:
    # escape: a message with brackets is not markup. soft_wrap: a path in it stays in one piece.
    err_console.print(f"[red]{what}[/red] {pipeline!r}: {escape(str(error))}", soft_wrap=True)


def _refused(error: Exception) -> typer.Exit:
    """Says that a setting of the environment is refused, and returns the exit with code 2 to raise for it."""
    err_console.print(f"[red]{escape(str(error))}[/red]", soft_wrap=True)
    return typer.Exit(code=2)


def _save_report(report: RunReport, path: Path, status: Console) -> None:
    path.write_text(report.to_json(indent=2))
    status.print(f"[green]wrote[/green] {path}")


def _run(
    pipeline: str,
    loaded: Pipeline,
    tier: Tier,
    threads: int | None,
    memory: int | None,
    save: Path | None = None,
    daemons: list[tuple[str, int]] | None = None,
    spill: str | None = None,
) -> RunResult:
    """``save`` is where the report of a run that fails goes; that of another one is in the result."""
    try:
        return run_once(
            loaded, threads=threads, memory=memory, spill=spill, tier=tier, daemons=daemons
        )
    except SecretError as e:  # It is a RuntimeError, so it must come first.
        raise _refused(e) from None
    except _ENGINE_ERRORS as e:
        _complain("could not run pipeline", pipeline, e)
        # An argument that is refused before the run begins has no report.
        if save is not None and (report := getattr(e, "telemetry", None)) is not None:
            _save_report(report, save, err_console)
        raise typer.Exit(code=1) from None


def _summary_table(report: RunReport) -> Table:
    table = Table(
        title="operators (most work first)",
        caption=(
            "rows_out = rows sent on · busy µs = time computing, of all instances together · "
            "busiest µs = of the instance that worked most · errors = exceptions"
        ),
        caption_style="dim",
        header_style="bold",
        expand=False,
    )
    table.add_column("operator")
    table.add_column("instances", justify="right")
    table.add_column("rows_out", justify="right")
    table.add_column("busy µs", justify="right")
    table.add_column("busiest µs", justify="right")
    table.add_column("errors", justify="right")
    for s in sorted(report.summary.per_stage, key=lambda s: s.busy_micros_total, reverse=True):
        table.add_row(
            s.operator_id,
            str(s.num_subtasks),
            str(s.rows_out_total),
            str(s.busy_micros_total),
            str(s.busiest_micros),
            str(s.error_count) if s.error_count == 0 else f"[red]{s.error_count}[/red]",
        )
    return table


def _engine_line(report: RunReport) -> str | None:
    """What the run read and the memory it needed, or None if nothing was counted."""
    peak = report.peak("memory.resident_bytes")
    if peak is None:
        return None
    requests = report.total("io.requests")
    # Of a run on several processes the report has the highest level of any one and the sum of their limits.
    processes = len(report.nodes)
    several = processes > 1
    return (
        f"read {decimal(report.total('io.bytes_read'))} "
        f"{f'in {requests} requests' if requests else 'from local files'}  ·  "
        f"memory at most {decimal(int(peak))}{' in one process' if several else ''}, "
        f"limit {decimal(report.meta.memory_limit_bytes)}{f' for all {processes}' if several else ''}"
    )


def _hardware_lines(report: RunReport) -> list[str]:
    """A line for the summary about each process that was sampled, with its name if the run had several."""
    rows = [o for o in report.operators if o.operator_id == "process"]
    lines = []
    for row in rows:
        if (readings := _hardware_line(row)) is not None:
            lines.append(f"hardware{f' of {row.node}' if len(rows) > 1 else ''}: {readings}")
    return lines


def _hardware_line(proc: OperatorStats) -> str | None:
    """The last readings of a 'process' row in one line, or None if it has none of them."""
    gauges = {g.name: g.last for g in proc.gauges}
    parts = []
    if "process.cpu_percent" in gauges:
        parts.append(f"CPU {gauges['process.cpu_percent']:.0f}%")
    if "process.rss_bytes" in gauges:
        parts.append(f"RSS {gauges['process.rss_bytes'] / 1_000_000:.0f} MB")
    if "process.num_fds" in gauges:
        parts.append(f"fds {gauges['process.num_fds']:.0f}")
    if "host.cpu_percent" in gauges:
        parts.append(f"host CPU {gauges['host.cpu_percent']:.0f}%")
    if "host.mem_percent" in gauges:
        parts.append(f"host mem {gauges['host.mem_percent']:.0f}%")
    if "host.net_bytes_sent" in gauges:
        sent_kb, recv_kb = (
            gauges["host.net_bytes_sent"] / 1024,
            gauges["host.net_bytes_recv"] / 1024,
        )
        parts.append(f"net out {sent_kb:.0f} / in {recv_kb:.0f} KB")
    return "  ·  ".join(parts) if parts else None


def _preview_table(name: str, rows: pa.Table, total_rows: int) -> Table:
    table = Table(
        title=f"{escape(name)} (first {rows.num_rows} of {total_rows} rows)",
        header_style="bold cyan",
    )
    for column in rows.schema.names:
        table.add_column(escape(column))
    columns = [column.to_pylist() for column in rows.columns]
    for r in range(rows.num_rows):
        table.add_row(*(escape(str(col[r])) for col in columns))
    return table


def _preview(loaded: Pipeline, result: RunResult, head: int) -> list[Table | str]:
    """The first rows of the result: of the dataset, or of each Parquet file that the run wrote."""
    if isinstance(loaded, Dataset):
        rows = result.to_table()
        if rows.num_rows == 0:
            return ["[dim]no output rows to preview — an empty result[/dim]"]
        return [_preview_table("output", rows.slice(0, head), rows.num_rows)]
    previews: list[Table | str] = []
    for output in loaded:
        # A sink is one verb with its arguments; "collect" is not one that a function can return.
        assert isinstance(output.sink, dict)
        [(verb, arguments)] = output.sink.items()
        path = arguments["path"]
        if verb == "write_parquet":
            file = dataset(path)
            previews.append(_preview_table(path, file.head(head), file.count_rows()))
        else:
            previews.append(f"[dim]no output rows to preview — {escape(path)} holds arrays[/dim]")
    return previews


@app.command()
def run(
    pipeline: str = typer.Argument(..., help="A built-in example name, or 'module:function'."),
    telemetry: str = typer.Option("counters", help="off | counters | events | full"),
    show: str = typer.Option("summary", help="summary | markdown | json | none"),
    save: Path | None = typer.Option(
        None, help="Write the full JSON report to this path, also if the run fails."
    ),
    head: int = typer.Option(5, help="Rows of pipeline output to preview."),
    threads: int | None = typer.Option(None, min=1, help=_THREADS_HELP),
    memory: str | None = typer.Option(None, help=_MEMORY_HELP),
    spill: str | None = typer.Option(None, help=_SPILL_HELP),
    daemons: str | None = typer.Option(None, help=_DAEMONS_HELP),
) -> None:
    """Run a PIPELINE and show its output and telemetry."""
    # Before the run, because a second run would find the outputs of the first and refuse to replace them.
    if show not in ("summary", "markdown", "json", "none"):
        raise typer.BadParameter("show must be one of: summary, markdown, json, none")
    if save is not None and not save.parent.is_dir():
        raise typer.BadParameter(f"there is no directory {save.parent}", param_hint="--save")
    tier, limit, roster = _tier(telemetry), _memory(memory), _parse_daemons(daemons)
    loaded = _load(pipeline)
    result = _run(pipeline, loaded, tier, threads, limit, save, roster, spill)
    report = result.telemetry
    status = err_console if show == "json" else console

    if head > 0:
        for preview in _preview(loaded, result, head):
            status.print(preview)

    if show == "summary":
        s = report.summary
        deepest = (
            f"  deepest queue: {report.summary.deepest_queue[0]} "
            f"(depth {report.summary.deepest_queue[1]})"
            if report.summary.deepest_queue
            else ""
        )
        engine = _engine_line(report)
        engine_line = f"\n{engine}" if engine else ""
        hw_line = "".join(f"\n{line}" for line in _hardware_lines(report))
        console.print(
            Panel.fit(
                f"run [bold]{report.run_id}[/bold] · {s.total_rows_in} rows in → "
                f"{s.total_rows_out} rows out · {s.total_errors} errors\n"
                f"wall {report.meta.wall_micros} µs · telemetry tier '{telemetry}'{deepest}"
                f"{engine_line}{hw_line}",
                title="nautilus run",
            )
        )
        console.print(_summary_table(report))
    elif show == "markdown":
        # Render the markdown so it's readable in a terminal (use --show summary for the default
        # tables, or `nautilus task` / --save for the raw text to hand to an agent).
        console.print(Markdown(report.to_markdown()))
    elif show == "json":
        console.print_json(report.to_json())

    if save is not None:
        _save_report(report, save, status)


@app.command()
def explain(
    pipeline: str = typer.Argument(..., help="A built-in example name, or 'module:function'."),
    threads: int | None = typer.Option(None, min=1, help=_THREADS_HELP),
    memory: str | None = typer.Option(None, help=_MEMORY_HELP),
    daemons: str | None = typer.Option(None, help=_DAEMONS_HELP),
) -> None:
    """Show what a run of PIPELINE would do, without running it. Reads headers but no data."""
    limit, roster = _memory(memory), _parse_daemons(daemons)
    loaded = _load(pipeline)
    outputs = [Output(loaded, "collect")] if isinstance(loaded, Dataset) else loaded
    try:
        # Plain print (not Rich) so that no line is wrapped.
        text = nautilus.explain(outputs, threads=threads, memory=limit, daemons=roster)
        print(text.rstrip())
    except SecretError as e:  # It is a RuntimeError, so it must come first.
        raise _refused(e) from None
    except _ENGINE_ERRORS as e:
        _complain("could not run pipeline", pipeline, e)
        raise typer.Exit(code=1) from None


@app.command()
def worker(
    listen: str = typer.Option(
        "0.0.0.0:9000", help="HOST:PORT that a run dials, the one to name in --daemons."
    ),
    advertise: str | None = typer.Option(
        None,
        help="Host at which the other daemons of a run reach this one (or $NAUTILUS_ADVERTISE_HOST): "
        "its service/DNS name. Required to serve runs.",
    ),
    bind: str = typer.Option(
        "0.0.0.0", help="Interface of the second port, which the other daemons of a run dial."
    ),
    healthcheck: str | None = typer.Option(
        None, help="Probe a daemon's control HOST:PORT and exit 0/1 (for compose healthchecks)."
    ),
    threads: int | None = typer.Option(None, min=1, help=_THREADS_HELP),
    memory: str | None = typer.Option(None, help=_MEMORY_HELP),
    cache: str | None = typer.Option(
        None,
        help="How much of --memory keeps what was read from distant stores, mostly for later runs; defaults to an "
        "eighth of it.",
    ),
    spill: str | None = typer.Option(None, help=_SPILL_HELP),
) -> None:
    """Run a long-lived worker daemon, which takes part in the runs that name it in --daemons. It listens, prints
    'listening on HOST:PORT', and serves one run at a time until it is stopped.

    A daemon reads its part of the input itself, so it must find the inputs under the paths and URLs that the plan
    names; a relative path is a file in its working folder.

    Security: a daemon reads what the plan of whoever connects names, so every process that connects must prove the
    shared secret (NAUTILUS_CLUSTER_SECRET, the same value on every node), and without one the daemon refuses to bind
    a non-loopback interface, which is the default here. Set NAUTILUS_CLUSTER_TLS_CERT, NAUTILUS_CLUSTER_TLS_KEY and
    NAUTILUS_CLUSTER_TLS_CA to also encrypt the connections (mutual TLS) on a network that is not trusted.
    """
    # Here, because no other command needs what a daemon needs.
    from nautilus.cluster.daemon import healthcheck as probe
    from nautilus.cluster.daemon import run_daemon

    if healthcheck is not None:
        host, port = _split_host_port(healthcheck)
        raise typer.Exit(0 if probe(host, port) else 1)
    advertise_host = advertise or os.environ.get("NAUTILUS_ADVERTISE_HOST")
    if not advertise_host:
        err_console.print(
            "[red]--advertise is required[/red] (or set $NAUTILUS_ADVERTISE_HOST): the host at which "
            "the other daemons of a run reach this one."
        )
        raise typer.Exit(code=2)
    host, port = _split_host_port(listen)
    limit, kept = _memory(memory), _memory(cache, "cache")

    def announce(bound: int) -> None:
        # Plain print, and flushed: whoever started the daemon with port 0 waits for this line on a pipe.
        print(f"listening on {host}:{bound}", flush=True)

    try:
        run_daemon(
            host,
            port,
            bind,
            advertise_host,
            threads=threads,
            memory=limit,
            cache=kept,
            spill=spill,
            on_bound=announce,
        )
    except (SecretError, ValueError) as e:
        # Refused before anything listens: no secret for an address that other machines reach, only some of the
        # certificate files, or a host to advertise that names no machine.
        raise _refused(e) from None
    except OSError as e:
        err_console.print(
            f"[red]could not serve on {escape(listen)}[/red]: {escape(str(e))}", soft_wrap=True
        )
        raise typer.Exit(code=1) from None


@app.command()
def examples() -> None:
    """List the built-in example pipelines."""
    table = Table(title="built-in pipelines", header_style="bold")
    table.add_column("name")
    table.add_column("description")
    for name, builder in EXAMPLES.items():
        # Fall back to the registered name if a builder has no/blank docstring (don't IndexError).
        table.add_row(name, next(iter((builder.__doc__ or "").strip().splitlines()), name))
    console.print(table)
    console.print("\nrun one with:  [bold]nautilus run <name>[/bold]")


@app.command()
def catalog(
    md: bool = typer.Option(False, "--md", help="Print the full markdown reference instead."),
) -> None:
    """Show every metric nautilus records, with its unit, tier, and meaning."""
    if md:
        # Plain print (not Rich), which would wrap the rows of the markdown tables.
        print(render_reference())
        return
    table = Table(title="telemetry metrics", header_style="bold", show_lines=False)
    table.add_column("metric")
    table.add_column("unit")
    table.add_column("tier")
    table.add_column("means")
    for name in sorted(METRIC_SPECS):
        spec = METRIC_SPECS[name]
        table.add_row(name, spec.unit, Tier(spec.min_tier).name.lower(), spec.meaning)
    console.print(table)
    console.print("\nfull detail (labels, relations):  [bold]nautilus catalog --md[/bold]")


def _present_metric_defs(report: RunReport) -> list[tuple[str, str, str]]:
    present: set[str] = set()
    for o in report.operators:
        present.update(p.name for p in o.counters)
        present.update(p.name for p in o.gauges)
        present.update(p.name for p in o.histograms)
    out = []
    for name in sorted(present):
        spec = METRIC_SPECS.get(name)
        if spec is not None:
            out.append((name, spec.unit, spec.meaning))
    return out


def _agent_prompt(description: str, report: RunReport | None) -> str:
    lines = [
        "# Task for an agent working on nautilus",
        "",
        description.strip(),
    ]
    if report is not None:
        lines += [
            "",
            "## Telemetry from the latest run (these are facts; draw your own conclusions)",
            "",
            "```",
            report.to_markdown(token_budget=3000),
            "```",
            "",
            "## What those numbers mean",
            "",
        ]
        lines += [
            f"- `{name}` ({unit}): {meaning}"
            for name, unit, meaning in _present_metric_defs(report)
        ]
    lines += [
        "",
        "## Where to look",
        "",
        "- `DESIGN.md` — architecture and the telemetry design",
        "- `IMPLEMENTATION_PLAN.md` — staged plan and current status",
        "- `src/nautilus/` — the verbs, the telemetry and this command, in Python",
        "- `native/` — the engine, in Rust",
        "- `docs/telemetry-reference.md` — every metric nautilus records, defined",
        "",
        "## How to work",
        "",
        "Read the telemetry, identify performance issues / bugs / optimizations, make the change,",
        "then re-run the same pipeline and compare the numbers.",
    ]
    return "\n".join(lines)


@app.command()
def task(
    description: str = typer.Argument(..., help="What you want the agent to do, in your words."),
    on: str | None = typer.Option(
        None, "--on", help="Run this pipeline first and include its telemetry."
    ),
    telemetry: str = typer.Option("counters", help="off | counters | events | full"),
    threads: int | None = typer.Option(None, min=1, help=_THREADS_HELP),
    memory: str | None = typer.Option(None, help=_MEMORY_HELP),
    save: Path | None = typer.Option(None, help="Write the prompt to this file instead of stdout."),
) -> None:
    """Print a ready-to-paste prompt for an AI coding agent — your TASK plus the run's telemetry."""
    tier, limit = _tier(telemetry), _memory(memory)
    report = _run(on, _load(on), tier, threads, limit).telemetry if on else None
    prompt = _agent_prompt(description, report)
    if save is not None:
        save.write_text(prompt)
        console.print(f"[green]wrote agent prompt to[/green] {save}")
    else:
        # Plain print (not Rich) so it is clean to copy/pipe into an agent.
        print(prompt)


_STATUS_STYLE = {
    "IMPROVED": "green",
    "REGRESSED": "red",
    "OUTPUT-CHANGED": "red bold",
    "unchanged": "dim",
    "machine-differs": "yellow",
    "nondeterministic": "yellow",
}


def _status_cell(status: str) -> str:
    """A status styled for a table cell. Guards the empty-style case: an unmapped status would otherwise
    render ``[]status[/]``, whose stray closing tag makes rich raise and take the whole report down.
    """
    style = _STATUS_STYLE.get(status, "")
    return f"[{style}]{status}[/{style}]" if style else status


def _fmt(n: float) -> str:
    return f"{n:,.0f}"


def _bench_panel(r: BenchResult) -> Panel:
    t, e, scale = r.throughput_rows_per_sec, r.environment, r.scale
    determinism = "deterministic" if r.deterministic else "[red]NONDETERMINISTIC[/red]"
    digests = ", ".join(str(digest)[:12] for digest in r.value_digests) or "none"
    memory = "half the machine" if scale["memory"] is None else decimal(scale["memory"])
    lines = [
        f"pipeline [bold]{r.pipeline}[/bold] · {r.trials} trials · tier {Tier(scale['tier'] or 0).name.lower()}",
        f"scale rows={_fmt(scale['rows'] or 0)} batch={scale['batch']} keys={scale['keys']} "
        f"threads={scale['threads'] or 'one per core'} memory={memory}",
        "",
        f"throughput [bold]{_fmt(t.median)}[/bold] rows/s (median)  ·  IQR {_fmt(t.iqr)}  ·  "
        f"noise {t.rel_spread:.1%}  ·  range {_fmt(t.min)}–{_fmt(t.max)}",
        f"{_fmt(r.rows_in)} rows in → {_fmt(r.rows_out)} rows out · digest {digests} ({determinism})",
        f"on {e.platform} · py {e.python_version} · nautilus {e.nautilus_version} · commit {e.commit or '—'}",
    ]
    return Panel.fit("\n".join(lines), title="nautilus bench")


def _comparison_line(c: Comparison) -> str:
    return (
        f"vs baseline: {_status_cell(c.status)} {c.delta:+.1%} "
        f"(median {_fmt(c.base_median)} → {_fmt(c.new_median)} rows/s; needs ±{c.threshold:.1%} to count)"
    )


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _load_at_scale(pipeline: str, rows: int, batch: int, keys: int) -> Pipeline:
    with scaled_env(rows, batch, keys):
        return _load(pipeline)


def _load_baseline(path: Path) -> dict[str, BenchResult]:
    try:
        return load_baseline(path)
    except (ValueError, KeyError, OSError) as e:
        err_console.print(f"[red]could not read baseline[/red]: {escape(str(e))}", soft_wrap=True)
        raise typer.Exit(code=2) from None


@app.command()
def bench(
    pipeline: str = typer.Argument(..., help="A built-in example name, or 'module:function'."),
    trials: int = typer.Option(
        DEFAULT_TRIALS, min=1, help="Measured runs reduced to a median + IQR."
    ),
    warmup: int = typer.Option(DEFAULT_WARMUP, help="Warmup runs, discarded (cold-cache)."),
    rows: int = typer.Option(
        DEFAULT_ROWS, help="Rows of bench-keyed and bench-skew (ignored by other pipelines)."
    ),
    batch: int = typer.Option(DEFAULT_BATCH, help="Rows per row group of their input."),
    keys: int = typer.Option(DEFAULT_KEYS, help="Their distinct keys."),
    threads: int | None = typer.Option(None, min=1, help=_THREADS_HELP),
    memory: str | None = typer.Option(None, help=_MEMORY_HELP),
    telemetry: str = typer.Option(
        "counters", help="Tier to measure at (>= counters; the row counts need it)."
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit the result as JSON."),
    baseline: Path = typer.Option(
        DEFAULT_BASELINE, help="Baseline file to compare against / update."
    ),
    update: bool = typer.Option(
        False, "--update", help="Write this result into the baseline file."
    ),
    label: str = typer.Option(
        "",
        help="Baseline entry name (default: the pipeline). Use to keep a --threads variant alongside the default one.",
    ),
) -> None:
    """Measure a pipeline's throughput over repeated trials (median + IQR, not best-of-a-few), compare
    to the baseline if one exists, and optionally update it."""
    key = label or pipeline
    tier, limit = _tier(telemetry), _memory(memory)
    if tier <= Tier.OFF:
        raise typer.BadParameter("bench needs telemetry >= counters (the row counts need it)")
    base = _load_baseline(baseline) if baseline.exists() else {}
    loaded = _load_at_scale(pipeline, rows, batch, keys)
    try:
        with err_console.status(f"measuring {pipeline} · {warmup}+{trials} runs…"):
            result = measure(
                pipeline,
                rows=rows,
                batch=batch,
                keys=keys,
                threads=threads,
                memory=limit,
                tier=tier,
                trials=trials,
                warmup=warmup,
                recorded_at=_now(),
                loaded=loaded,
            )
    except _ENGINE_ERRORS as e:
        _complain("could not run pipeline", pipeline, e)
        raise typer.Exit(code=1) from None

    if json_out:
        console.print_json(json.dumps(result.to_dict()))
    else:
        console.print(_bench_panel(result))
        if key in base:
            console.print(_comparison_line(compare(base[key], result)))

    if update:
        # Status goes to stderr so `--json` keeps stdout pure JSON (the result printed above).
        if not result.deterministic:
            # A wobbling output must never become a committed correctness anchor — refuse the write.
            err_console.print(
                f"[red]not updating baseline[/red]: {key!r} is nondeterministic "
                "(its output differed across trials)"
            )
            raise typer.Exit(code=1)
        base[key] = result
        save_baseline(baseline, base)
        err_console.print(f"[green]updated baseline[/green] {baseline} · [bold]{key}[/bold]")


def _record_first_baseline(baseline: Path) -> None:
    recorded: dict[str, BenchResult] = {}
    rows, batch, keys = DEFAULT_ROWS, DEFAULT_BATCH, DEFAULT_KEYS
    for name in (name for name in EXAMPLES if name.startswith("bench-")):
        loaded = _load_at_scale(name, rows, batch, keys)
        try:
            with console.status(f"running {name} · {DEFAULT_TRIALS} trials…"):
                recorded[name] = measure(
                    name, rows=rows, batch=batch, keys=keys, recorded_at=_now(), loaded=loaded
                )
        except _ENGINE_ERRORS as e:
            _complain("could not run pipeline", name, e)
            raise typer.Exit(code=1) from None
        console.print(_bench_panel(recorded[name]))
    save_baseline(baseline, recorded)
    console.print(f"[green]recorded[/green] baseline → {baseline}")


@app.command(name="bench-check")
def bench_check(
    baseline: Path = typer.Option(
        DEFAULT_BASELINE,
        help="Throughput + output baseline to gate against (and, with --update, re-record).",
    ),
    threshold: float = typer.Option(
        DEFAULT_THRESHOLD, help="Floor (fraction) a change must clear to count."
    ),
    update: bool = typer.Option(
        False,
        "--update",
        help="Re-record the baseline from this run (move the reference after an intended change).",
    ),
) -> None:
    """Re-run every pipeline and gate it against ``baseline``, failing (exit 1) on a regression or an
    output change.

    The baseline is recorded once, on the pinned benchmark runner. Throughput is only comparable on that
    hardware, so a run anywhere else (a dev laptop, a shared CI runner) reports ``machine-differs``: the
    output, which does not depend on the machine, is still checked, but throughput is not gated, so an
    off-box run never fails on a speed delta it cannot trust. ``--update`` re-records the baseline from this
    run — do it on the pinned runner, to move the reference after an intended perf change. If there is no
    baseline yet, it records one of all built-in benchmarks.
    """
    if not baseline.exists():
        if update:
            _record_first_baseline(baseline)
            return
        console.print(
            f"[red]no baseline at[/red] {baseline}  "
            "(create one with `nautilus bench-check --update` on the benchmark runner)"
        )
        raise typer.Exit(code=2)
    base = _load_baseline(baseline)
    if not base:
        console.print(f"[yellow]baseline is empty[/yellow] {baseline}")
        return

    table = Table(title=f"bench-check vs {baseline}", header_style="bold")
    table.add_column("pipeline")
    for col in ("baseline rows/s", "now rows/s", "Δ", "noise"):
        table.add_column(col, justify="right")
    table.add_column("status")

    failures: list[str] = []
    updated: dict[str, BenchResult] = {}
    for name, b in base.items():
        rows, batch, keys = (b.scale[what] or 0 for what in ("rows", "batch", "keys"))
        loaded = _load_at_scale(b.pipeline, rows, batch, keys)
        try:
            with console.status(f"re-running {name} · {b.trials} trials…"):
                cur = measure_like(b, recorded_at=_now(), loaded=loaded)
        except _ENGINE_ERRORS as e:
            _complain("could not run pipeline", name, e)
            raise typer.Exit(code=1) from None
        cmp = compare(b, cur, min_threshold=threshold_for(name, threshold))
        updated[name] = cur
        table.add_row(
            name,
            _fmt(cmp.base_median),
            _fmt(cmp.new_median),
            f"{cmp.delta:+.1%}",
            f"{cur.throughput_rows_per_sec.rel_spread:.1%}",
            _status_cell(cmp.status),
        )
        if is_failure(cmp.status):
            failures.append(name)
    console.print(table)

    if update:  # move the reference — deliberate, so record regardless of the comparison
        save_baseline(baseline, updated)
        console.print(f"[green]re-recorded[/green] baseline → {baseline}")
        return
    if failures:  # a real regression, or an output change on any machine — never record over it
        console.print(f"[red bold]{len(failures)} failure(s):[/red bold] {', '.join(failures)}")
        raise typer.Exit(code=1)
    console.print("[green]no regressions[/green]")


@app.command()
def reference(
    write: bool = typer.Option(False, "--write", help="(Re)generate docs/telemetry-reference.md."),
) -> None:
    """Print (or regenerate) the telemetry reference document."""
    if write:
        path = write_reference()
        console.print(f"[green]wrote[/green] {path}")
    else:
        print(render_reference())


def _could_not_bind(host: str, port: int, error: OSError) -> None:
    err_console.print(
        f"[red]could not bind {host}:{port}[/red]: {escape(str(error))}  (try --port 0 or another --port)"
    )


@app.command()
def dashboard(
    pipeline: str = typer.Argument(..., help="A built-in example name, or 'module:function'."),
    port: int = typer.Option(8787, help="Port to serve on (0 = OS-assigned)."),
    host: str = typer.Option("127.0.0.1", help="Bind host (use 0.0.0.0 to expose; needs auth)."),
    telemetry: str = typer.Option("counters", help="off | counters | events | full"),
    threads: int | None = typer.Option(None, min=1, help=_THREADS_HELP),
    memory: str | None = typer.Option(None, help=_MEMORY_HELP),
    daemons: str | None = typer.Option(None, help=_DAEMONS_HELP),
    linger: bool = typer.Option(
        True, "--linger/--no-linger", help="Keep serving after the run, also if it failed."
    ),
    max_seconds: float | None = typer.Option(
        None, help="Stop after the given number of seconds, also in the middle of the run."
    ),
    open_browser: bool = typer.Option(
        False,
        "--open/--no-open",
        help="Open the dashboard in a browser (best-effort; a no-op on a headless host).",
    ),
) -> None:
    """Run a PIPELINE and serve a live telemetry dashboard for the browser."""
    # Here and in `serve`, because no other command needs an HTTP server.
    from nautilus.telemetry.live import serve_graph

    config, limit = TelemetryConfig(tier=_tier(telemetry)), _memory(memory)
    roster = _parse_daemons(daemons)
    graph = _load(pipeline)
    shown = False

    def on_ready(url: str) -> None:
        where = "" if roster is None else f" (across {len(roster)} daemons)"
        console.print(
            Panel.fit(
                f"live dashboard at [bold]{url}[/bold]\n"
                f"running '{pipeline}'{where} · press Ctrl-C to stop",
                title="nautilus dashboard",
            )
        )

    def on_failed(error: Exception, url: str) -> None:
        nonlocal shown
        shown = True
        _complain("could not run pipeline", pipeline, error)
        err_console.print(
            f"the dashboard stays up at {url} to show the error; press Ctrl-C to stop",
            soft_wrap=True,
        )

    try:
        asyncio.run(
            serve_graph(
                graph,
                threads=threads,
                memory=limit,
                telemetry=config,
                daemons=roster,
                host=host,
                port=port,
                linger=linger,
                max_seconds=max_seconds,
                open_browser=open_browser,
                on_ready=on_ready,
                on_failed=on_failed,
            )
        )
    except KeyboardInterrupt:
        console.print("\n[dim]stopped[/dim]")
    except SecretError as e:
        # Fail-closed: a dashboard that other machines can reach has no token, or the cluster secret cannot be used.
        raise _refused(e) from None
    except _ENGINE_ERRORS as e:
        # An error of the run carries its report; one of the server's socket does not.
        if isinstance(e, OSError) and not hasattr(e, "telemetry"):
            _could_not_bind(host, port, e)
        elif not shown:
            _complain("could not run pipeline", pipeline, e)
        raise typer.Exit(code=1) from None


@app.command()
def serve(
    report: Path = typer.Option(..., "--report", help="A saved JSON report (from `run --save`)."),
    port: int = typer.Option(8787, help="Port to serve on (0 = OS-assigned)."),
    host: str = typer.Option("127.0.0.1", help="Bind host."),
) -> None:
    """View a saved JSON report statically in the dashboard."""
    from nautilus.telemetry.live import serve_report

    def on_ready(url: str) -> None:
        console.print(
            Panel.fit(
                f"viewing {report} at [bold]{url}[/bold]\npress Ctrl-C to stop",
                title="nautilus serve",
            )
        )

    try:
        text = report.read_text()
        json.loads(text)
    except (OSError, ValueError) as e:
        err_console.print(
            f"[red]could not read a report from[/red] {report}: {escape(str(e))}", soft_wrap=True
        )
        raise typer.Exit(code=1) from None
    try:
        asyncio.run(serve_report(text, host=host, port=port, on_ready=on_ready))
    except KeyboardInterrupt:
        console.print("\n[dim]stopped[/dim]")
    except SecretError as e:  # fail-closed: non-loopback dashboard bind without a token
        err_console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=2) from None
    except OSError as e:
        _could_not_bind(host, port, e)
        raise typer.Exit(code=1) from None


@app.command()
def version() -> None:
    """Print the nautilus version."""
    console.print(f"nautilus {nautilus.__version__}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
