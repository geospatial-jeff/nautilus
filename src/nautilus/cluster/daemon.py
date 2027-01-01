"""The worker daemon of ``nautilus worker``: reads the settings, refuses what is unsafe, and hands the process to the
engine.

The engine does all the work of a daemon. What must hold here: **nothing listens before the secret was checked.**
:func:`run_daemon` asks :func:`~nautilus.security.require_secret_for_bind` for both of its addresses before it calls
the engine.
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Callable

from nautilus import _native
from nautilus._dataset import _bytes, _folder
from nautilus.security import cluster_secret, require_secret_for_bind, tls_from_env
from nautilus.telemetry.system import SystemSampler

#: Hosts that name no machine. A daemon that dialled one would reach itself or nothing, so a run refuses a daemon that
#: announces one; the daemon refuses it first, when it starts.
_NON_ROUTABLE = frozenset({"", "0.0.0.0", "::"})


def run_daemon(
    listen_host: str,
    listen_port: int,
    bind_host: str,
    advertise_host: str,
    *,
    threads: int | None = None,
    memory: int | str | None = None,
    cache: int | str | None = None,
    spill: str | os.PathLike[str] | None = None,
    on_bound: Callable[[int], object] | None = None,
) -> None:
    """Make this process a worker daemon, which takes part in the runs that name it in ``daemons``, one run at a time.
    It returns only by raising: Ctrl-C ends the daemon's part of a run that is under way and raises
    ``KeyboardInterrupt``. Call it on the main thread, because no signal reaches it on another.

    The process that starts a run dials ``listen_host`` and ``listen_port``; port 0 is any free one. The other daemons
    of a run dial a second port, which is opened on the interface ``bind_host`` and announced to them under
    ``advertise_host``, so that must be a name by which the other machines reach this one. ``threads``, ``memory`` and
    ``spill`` are those of :func:`nautilus.run`, and they hold for every run that this daemon takes part in. ``cache`` is how much
    of ``memory`` keeps what was read from distant stores, an eighth if it is not given; 0 keeps nothing. ``on_bound`` is
    called once with the port that the daemon listens on, before the first run; what it raises ends the daemon.

    The settings of :mod:`nautilus.security` are read once, here: the cluster secret, which every process that
    connects must prove, and the certificate files, with which every connection is encrypted.

    With ``psutil`` the daemon samples its hardware from now on, and the report of a run has that row beside the
    other rows of the daemon.

    Raises:
        nautilus.security.secret.SecretError: An address is not on this machine alone and there is no secret, or the
            secret cannot be read or is too short.
        ValueError: Only some of the certificate files are set, or one of them cannot be read or used;
            ``advertise_host`` names no machine, as ``0.0.0.0`` does; ``threads``, ``memory`` or ``spill`` is not
            what :func:`nautilus.run` takes; or ``cache`` is no size.
        OSError: An address cannot be listened on.
    """
    secret = cluster_secret()
    require_secret_for_bind(listen_host, secret)
    require_secret_for_bind(bind_host, secret)
    tls = tls_from_env()
    if advertise_host in _NON_ROUTABLE:
        raise ValueError(
            f"worker advertised non-routable host {advertise_host!r}; "
            "set a routable advertise host (its service/DNS name)"
        )
    limit, kept = _bytes(memory), _bytes(cache, "cache")
    # Without psutil there is no row, and then the engine need not call Python during a run. One sampler for all
    # runs, because the engine does not say when a run begins.
    sampler = SystemSampler() if importlib.util.find_spec("psutil") is not None else None
    if sampler is not None:
        sampler.start()
    try:
        _native.serve(
            listen_host,
            listen_port,
            bind_host,
            advertise_host,
            threads,
            limit,
            kept,
            _folder(spill),
            secret,
            tls,
            sample=None if sampler is None else sampler.row_json,
            on_bound=on_bound,
        )
    finally:
        if sampler is not None:
            sampler.stop()


def healthcheck(host: str, port: int, timeout: float = 2.0) -> bool:
    """Whether a daemon listens at ``host`` and ``port``: the probe behind ``nautilus worker --healthcheck``.

    It only connects, within ``timeout`` seconds, and needs no secret. So it says that the name resolves and that the
    daemon accepts connections, and not that a run with the secret of this process would be let in.
    """
    return _native.healthcheck(host, port, timeout)


__all__ = ["healthcheck", "run_daemon"]
