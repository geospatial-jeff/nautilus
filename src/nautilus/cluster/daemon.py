"""The worker daemon of ``nautilus worker``: reads the settings, refuses what is unsafe, and hands the process to the
engine.

The engine does all the work of a daemon. What must hold here: **nothing listens before the secret was checked.**
:func:`run_daemon` asks :func:`~nautilus.security.require_secret_for_bind` for both of its addresses before it calls
the engine.
"""

from __future__ import annotations

import ipaddress
import signal
import threading
from collections.abc import Callable
from typing import Any

from nautilus import _native
from nautilus._dataset import _bytes
from nautilus.security import cluster_secret, require_secret_for_bind, tls_from_env


def _is_non_routable(host: str) -> bool:
    """Whether ``host`` names no specific machine (empty, whitespace, or unspecified IP)."""
    if not host or host.strip() != host:
        return True
    try:
        return ipaddress.ip_address(host).is_unspecified
    except ValueError:
        return False


def _on_sigterm(_signum: int, _frame: Any) -> None:
    raise KeyboardInterrupt


def run_daemon(
    listen_host: str,
    listen_port: int,
    bind_host: str,
    advertise_host: str,
    *,
    data_port: int = 0,
    threads: int | None = None,
    memory: int | str | None = None,
    cache: int | str | None = None,
    on_bound: Callable[[int], object] | None = None,
) -> None:
    """Start a blocking worker daemon serving one distributed run at a time until ``SIGINT`` or ``SIGTERM``.

    Must be called on the main thread for signal handling. Reads ``NAUTILUS_CLUSTER_SECRET`` and optional
    ``NAUTILUS_CLUSTER_TLS_*`` env vars once at startup.

    Args:
        listen_host: Control interface dialed by coordinators (non-loopback requires ``NAUTILUS_CLUSTER_SECRET``).
        listen_port: Control port (``0`` assigns an ephemeral port).
        bind_host: Interface for peer-to-peer merger data connections.
        advertise_host: Routable hostname or IP advertised to peer workers.
        data_port: Fixed peer-to-peer data port (``0`` assigns an ephemeral port).
        threads: Compute threads for runs served by this worker (defaults to CPU count).
        memory: Process memory budget in bytes or size string (defaults to 50% of host/cgroup RAM).
        cache: Remote store cache budget retained across runs (defaults to 12.5% of ``memory``; ``0`` disables).
        on_bound: Optional callback invoked once with the bound control port before serving.

    Raises:
        nautilus.security.secret.SecretError: Missing, unreadable, or too-short cluster secret on non-loopback bind.
        ValueError: Invalid TLS config, non-routable ``advertise_host``, or invalid port/size arguments.
        OSError: Failed to bind a listener socket.
    """
    if not isinstance(data_port, int) or isinstance(data_port, bool) or not 0 <= data_port <= 65535:
        raise ValueError(f"data_port: must be between 0 and 65535, got {data_port!r}")
    secret = cluster_secret()
    require_secret_for_bind(listen_host, secret)
    require_secret_for_bind(bind_host, secret)
    tls = tls_from_env()
    if _is_non_routable(advertise_host):
        raise ValueError(
            f"worker advertised non-routable host {advertise_host!r}; "
            "set a routable advertise host (its service/DNS name)"
        )
    limit, kept = _bytes(memory), _bytes(cache, "cache")
    previous_sigterm = None
    installed_sigterm = False
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        previous_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
        installed_sigterm = True
    try:
        _native.serve(
            listen_host,
            listen_port,
            bind_host,
            advertise_host,
            threads,
            limit,
            kept,
            secret,
            tls,
            on_bound=on_bound,
            data_port=data_port,
        )
    finally:
        if installed_sigterm:
            signal.signal(signal.SIGTERM, previous_sigterm)


def healthcheck(host: str, port: int, timeout: float = 2.0) -> bool:
    """Return ``True`` if a TCP connection to ``host:port`` succeeds within ``timeout`` seconds (no secret sent)."""
    return _native.healthcheck(host, port, timeout)


__all__ = ["healthcheck", "run_daemon"]
