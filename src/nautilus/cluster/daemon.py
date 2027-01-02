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
    """Make this process a worker daemon, which takes part in the runs that name it in ``daemons``, one run at a time.
    It returns only by raising: ``SIGINT`` (Ctrl-C) and ``SIGTERM`` end the daemon's part of a run that is under way
    and raise ``KeyboardInterrupt``. Call it on the main thread, because no signal reaches it on another.

    The process that starts a run dials ``listen_host`` and ``listen_port``; port 0 is any free one. The other daemons
    of a run dial a second port, which is opened on the interface ``bind_host`` at ``data_port`` (0 for any free port)
    and announced to them under ``advertise_host``, so that must be a name by which the other machines reach this one.
    ``threads`` and ``memory`` are those of :func:`nautilus.run`, and they hold for every run that this daemon takes
    part in. ``cache`` is how much of ``memory`` keeps what was read from distant stores, an eighth if it is not given;
    0 keeps nothing. ``on_bound`` is called once with the port that the daemon listens on, before the first run; what
    it raises ends the daemon.

    The settings of :mod:`nautilus.security` are read once, here: the cluster secret, which every process that
    connects must prove, and the certificate files, with which every connection is encrypted.

    Raises:
        nautilus.security.secret.SecretError: An address is not on this machine alone and there is no secret, or the
            secret cannot be read or is too short.
        ValueError: Only some of the certificate files are set, or one of them cannot be read or used;
            ``advertise_host`` names no machine, as ``0.0.0.0`` does; ``data_port`` is outside 0..65535;
            ``threads`` or ``memory`` is not what :func:`nautilus.run` takes; or ``cache`` is no size.
        OSError: An address cannot be listened on.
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
    """Whether a daemon listens at ``host`` and ``port``: the probe behind ``nautilus worker --healthcheck``.

    It only connects, within ``timeout`` seconds, and needs no secret. So it says that the name resolves and that the
    daemon accepts connections, and not that a run with the secret of this process would be let in.
    """
    return _native.healthcheck(host, port, timeout)


__all__ = ["healthcheck", "run_daemon"]
