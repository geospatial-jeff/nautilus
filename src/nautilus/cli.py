"""Command-line interface for nautilus: ``worker``, ``run``, ``explain``, and ``version``.

Uses only the Python standard library so installing nautilus pulls in no CLI framework.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from nautilus import Dataset, Output, TelemetryConfig, Tier, __version__, explain, run
from nautilus._native import init_logging
from nautilus.cluster import healthcheck, run_daemon
from nautilus.security.secret import SecretError

_TIERS: dict[str, Tier] = {
    "off": Tier.OFF,
    "counters": Tier.COUNTERS,
    "events": Tier.COUNTERS_PLUS_EVENTS,
    "full": Tier.FULL,
}


def _parse_host_port(text: str, *, flag: str) -> tuple[str, int]:
    host, sep, port_str = text.rpartition(":")
    if not sep or not port_str:
        raise ValueError(f"{flag}: expected HOST:PORT, got {text!r}")
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    try:
        port = int(port_str)
    except ValueError as exc:
        raise ValueError(f"{flag}: invalid port {port_str!r}") from exc
    if not 0 <= port <= 65535:
        raise ValueError(f"{flag}: port must be between 0 and 65535, got {port}")
    return host, port


def _parse_daemons(raw: str | None) -> list[tuple[str, int]] | None:
    text = raw if raw is not None else os.environ.get("NAUTILUS_DAEMONS")
    if text is None or not text.strip():
        return None
    entries = [part.strip() for part in text.split(",") if part.strip()]
    if not entries:
        return None
    roster: list[tuple[str, int]] = []
    for entry in entries:
        host, port = _parse_host_port(entry, flag="--daemons")
        if port == 0:
            raise ValueError("--daemons: port must be between 1 and 65535, got 0")
        roster.append((host, port))
    return roster


def _load_target(spec: str) -> list[Output]:
    """Import ``module:function`` and call it to get a Dataset or sequence of Outputs."""
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(f"target must be module:function, got {spec!r}")
    cwd = os.getcwd()
    added = cwd not in sys.path
    if added:
        sys.path.insert(0, cwd)
    try:
        module = importlib.import_module(module_name)
    finally:
        if added and sys.path and sys.path[0] == cwd:
            sys.path.pop(0)
    factory = getattr(module, attr, None)
    if not callable(factory):
        raise ValueError(f"{spec!r}: {attr!r} is not callable")
    built = factory()
    if isinstance(built, Dataset):
        return [Output(built, "collect")]
    if isinstance(built, Output):
        return [built]
    if isinstance(built, Sequence) and all(isinstance(o, Output) for o in built):
        return list(built)
    raise TypeError(
        f"{spec!r} must return a Dataset, Output, or sequence of Outputs, got {type(built).__name__}"
    )


def _configure_logging(args: argparse.Namespace, *, default_level: str) -> None:
    level = args.log_level
    if level is None and not os.environ.get("NAUTILUS_LOG") and not os.environ.get("RUST_LOG"):
        level = default_level
    init_logging(level=level, format=args.log_format)


def _cmd_worker(args: argparse.Namespace) -> int:
    if args.healthcheck:
        host, port = _parse_host_port(args.healthcheck, flag="--healthcheck")
        return 0 if healthcheck(host, port) else 1
    _configure_logging(args, default_level="info")
    listen_host, listen_port = _parse_host_port(args.listen, flag="--listen")
    bind_host = args.bind if args.bind is not None else listen_host
    advertise_host = (
        args.advertise
        if args.advertise is not None
        else os.environ.get("NAUTILUS_ADVERTISE_HOST") or listen_host
    )

    def on_bound(port: int) -> None:
        print(f"listening on {listen_host}:{port}", flush=True)

    try:
        run_daemon(
            listen_host,
            listen_port,
            bind_host,
            advertise_host,
            data_port=args.data_port,
            threads=args.threads,
            memory=args.memory,
            cache=args.cache,
            on_bound=on_bound,
        )
    except KeyboardInterrupt:
        return 0
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    _configure_logging(args, default_level="warn")
    outputs = _load_target(args.target)
    daemons = _parse_daemons(args.daemons)
    tier = _TIERS[args.tier]
    config = TelemetryConfig(tier=tier)
    try:
        result = run(
            outputs,
            threads=args.threads,
            memory=args.memory,
            telemetry=config,
            daemons=daemons,
        )
    except BaseException as exc:
        report = getattr(exc, "telemetry", None)
        if args.save and report is not None:
            Path(args.save).write_text(report.to_json(indent=2) + "\n")
        raise
    if args.save:
        Path(args.save).write_text(result.telemetry.to_json(indent=2) + "\n")
    table = result.to_table()
    if args.head > 0 and table.num_rows > 0:
        for row in table.slice(0, args.head).to_pylist():
            print(row)
    if args.show == "json":
        print(result.telemetry.to_json(indent=2))
    elif args.show == "summary":
        s = result.telemetry.summary
        wall_s = result.telemetry.meta.wall_micros / 1e6
        print(
            f"status={result.telemetry.status} wall={wall_s:.3f}s "
            f"rows_in={s.total_rows_in} rows_out={s.total_rows_out} errors={s.total_errors}"
        )
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    _configure_logging(args, default_level="warn")
    outputs = _load_target(args.target)
    daemons = _parse_daemons(args.daemons)
    print(explain(outputs, threads=args.threads, memory=args.memory, daemons=daemons))
    return 0


def _add_log_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--log-level",
        default=None,
        help="Stderr log level or filter (off/error/warn/info/debug/trace; env: NAUTILUS_LOG, RUST_LOG)",
    )
    parser.add_argument(
        "--log-format",
        choices=("text", "json"),
        default=None,
        help="Stderr log format: text or json (env: NAUTILUS_LOG_FORMAT)",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nautilus", description="Nautilus streaming engine CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser("version", help="Print nautilus version")
    p_ver.set_defaults(func=lambda _: (print(__version__), 0)[1])

    p_worker = sub.add_parser("worker", help="Start a worker daemon or check one's health")
    p_worker.add_argument("--listen", default="127.0.0.1:9000", help="HOST:PORT to listen on")
    p_worker.add_argument("--bind", default=None, help="Interface for peer-to-peer connections")
    p_worker.add_argument(
        "--data-port",
        type=int,
        default=0,
        help="Fixed port for peer-to-peer data connections (0 for ephemeral)",
    )
    p_worker.add_argument("--advertise", default=None, help="Hostname advertised to other peers")
    p_worker.add_argument("--threads", type=int, default=None, help="Compute threads")
    p_worker.add_argument("--memory", default=None, help="Memory limit (e.g. 2GB)")
    p_worker.add_argument("--cache", default=None, help="Cache budget (e.g. 256MB or 0)")
    p_worker.add_argument("--healthcheck", default=None, help="Probe HOST:PORT and exit 0/1")
    _add_log_args(p_worker)
    p_worker.set_defaults(func=_cmd_worker)

    p_run = sub.add_parser("run", help="Run a pipeline returned by module:function")
    p_run.add_argument("target", help="module:function returning a Dataset or Output(s)")
    p_run.add_argument("--threads", type=int, default=None, help="Compute threads")
    p_run.add_argument("--memory", default=None, help="Memory limit (e.g. 2GB)")
    p_run.add_argument("--daemons", default=None, help="Comma-separated HOST:PORT worker daemons")
    p_run.add_argument("--save", default=None, help="Write JSON telemetry report to PATH")
    p_run.add_argument("--head", type=int, default=10, help="Rows to print (0 to suppress)")
    p_run.add_argument(
        "--show",
        choices=("summary", "json", "none"),
        default="summary",
        help="What telemetry to print after the run",
    )
    p_run.add_argument(
        "--telemetry",
        "--tier",
        dest="tier",
        choices=tuple(_TIERS),
        default="counters",
        help="Telemetry recording tier",
    )
    _add_log_args(p_run)
    p_run.set_defaults(func=_cmd_run)

    p_exp = sub.add_parser("explain", help="Print the physical plan for module:function")
    p_exp.add_argument("target", help="module:function returning a Dataset or Output(s)")
    p_exp.add_argument("--threads", type=int, default=None, help="Compute threads")
    p_exp.add_argument("--memory", default=None, help="Memory limit (e.g. 2GB)")
    p_exp.add_argument("--daemons", default=None, help="Comma-separated HOST:PORT worker daemons")
    _add_log_args(p_exp)
    p_exp.set_defaults(func=_cmd_explain)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        code = args.func(args)
    except (ValueError, TypeError, SecretError, OSError, RuntimeError, NotImplementedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    if code:
        raise SystemExit(code)
