"""The ``nautilus`` command-line interface.

Run pipelines and read their telemetry. ``nautilus task`` prints a prompt for an AI coding agent: the
task, a run's telemetry, what each metric means, and which files to read.
"""

from __future__ import annotations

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
from nautilus.pipelines import Pipeline, load_pipeline
from nautilus.telemetry import METRIC_SPECS, TelemetryConfig, Tier
from nautilus.telemetry.report.reference import render_reference, write_reference
from nautilus.telemetry.report.report import RunReport

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Nautilus — a streaming engine for computations over arrays and tables, with built-in telemetry.",
)
console = Console()
# status/diagnostics go here so --show json stdout stays pure JSON
err_console = Console(stderr=True)

_TIERS = {
    "off": Tier.OFF,
    "counters": Tier.COUNTERS,
    "events": Tier.COUNTERS_PLUS_EVENTS,
    "full": Tier.FULL,
}


def _tier(name: str) -> Tier:
    try:
        return _TIERS[name.lower()]
    except KeyError:
        raise typer.BadParameter(f"telemetry must be one of: {', '.join(_TIERS)}") from None


def _memory(value: str | None) -> int | None:
    """``--memory`` in bytes: plain digits, or a size as ``nautilus.run`` takes it."""
    if value is None or value.isdecimal():
        return None if value is None else int(value)
    try:
        return _bytes(value)
    except ValueError as e:
        raise typer.BadParameter(str(e), param_hint="--memory") from None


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


def _run(
    pipeline: str, loaded: Pipeline, tier: Tier, threads: int | None, memory: int | None
) -> RunResult:
    config = TelemetryConfig(tier=tier)
    try:
        if isinstance(loaded, Dataset):
            return loaded.run(threads=threads, memory=memory, telemetry=config)
        return nautilus.run(loaded, threads=threads, memory=memory, telemetry=config)
    except _ENGINE_ERRORS as e:
        _complain("could not run pipeline", pipeline, e)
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
    return (
        f"read {decimal(report.total('io.bytes_read'))} "
        f"{f'in {requests} requests' if requests else 'from local files'}  ·  "
        f"memory at most {decimal(int(peak))}, limit {decimal(report.meta.memory_limit_bytes)}"
    )


def _hardware_line(report: RunReport) -> str | None:
    """A one-line process resource summary from the 'process' row, or None if unsampled."""
    proc = report.operator("process")
    if proc is None:
        return None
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
    pipeline: str = typer.Argument(..., help="Your pipeline, as 'module:function'."),
    telemetry: str = typer.Option("counters", help="off | counters | events | full"),
    show: str = typer.Option("summary", help="summary | markdown | json | none"),
    save: Path | None = typer.Option(None, help="Write the full JSON report to this path."),
    head: int = typer.Option(5, help="Rows of pipeline output to preview."),
    threads: int | None = typer.Option(
        None, min=1, help="Threads that compute; defaults to one per core."
    ),
    memory: str | None = typer.Option(
        None,
        help="Limit on the whole process, in bytes or as '2GB'; defaults to half of the machine's memory.",
    ),
) -> None:
    """Run a PIPELINE and show its output and telemetry."""
    # Before the run, because a second run would find the outputs of the first and refuse to replace them.
    if show not in ("summary", "markdown", "json", "none"):
        raise typer.BadParameter("show must be one of: summary, markdown, json, none")
    if save is not None and not save.parent.is_dir():
        raise typer.BadParameter(f"there is no directory {save.parent}", param_hint="--save")
    tier, limit = _tier(telemetry), _memory(memory)
    loaded = _load(pipeline)
    result = _run(pipeline, loaded, tier, threads, limit)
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
        hardware = _hardware_line(report)
        hw_line = f"\nhardware: {hardware}" if hardware else ""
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
        save.write_text(report.to_json(indent=2))
        status.print(f"[green]wrote[/green] {save}")


@app.command()
def explain(
    pipeline: str = typer.Argument(..., help="Your pipeline, as 'module:function'."),
    threads: int | None = typer.Option(
        None, min=1, help="Threads that compute; defaults to one per core."
    ),
    memory: str | None = typer.Option(
        None,
        help="Limit on the whole process, in bytes or as '2GB'; defaults to half of the machine's memory.",
    ),
) -> None:
    """Show what a run of PIPELINE would do, without running it. Reads headers but no data."""
    limit = _memory(memory)
    loaded = _load(pipeline)
    outputs = [Output(loaded, "collect")] if isinstance(loaded, Dataset) else loaded
    try:
        # Plain print (not Rich) so that no line is wrapped.
        print(nautilus.explain(outputs, threads=threads, memory=limit).rstrip())
    except _ENGINE_ERRORS as e:
        _complain("could not run pipeline", pipeline, e)
        raise typer.Exit(code=1) from None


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
    threads: int | None = typer.Option(
        None, min=1, help="Threads that compute; defaults to one per core."
    ),
    memory: str | None = typer.Option(
        None,
        help="Limit on the whole process, in bytes or as '2GB'; defaults to half of the machine's memory.",
    ),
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


@app.command()
def version() -> None:
    """Print the nautilus version."""
    console.print(f"nautilus {nautilus.__version__}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
