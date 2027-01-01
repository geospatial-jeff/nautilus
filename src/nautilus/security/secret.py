"""The secret of a cluster, and which addresses only the local machine can reach.

Checked before a port is opened by :func:`nautilus.cluster.run_daemon` for the two ports of a worker daemon.
When in doubt an address counts as one that others can reach, and a secret that was configured and cannot be read is
an error and not "none".
"""

from __future__ import annotations

import ipaddress
import os
import socket
from pathlib import Path

_SECRET = "NAUTILUS_CLUSTER_SECRET"
#: A shorter secret is almost certainly a mistake, such as a variable that was set to nothing.
_MIN_LEN = 16


class SecretError(RuntimeError):
    """A secret is missing where it is required, or cannot be read, or is too short."""


def cluster_secret() -> bytes | None:
    """The secret that the processes of a run prove to each other, or ``None`` if none is configured:
    ``NAUTILUS_CLUSTER_SECRET``, which holds the secret itself, or ``@/path/to/file`` to read it from a file, so that it
    never sits in the process environment. Every process of a run needs the same one.

    Raises :class:`SecretError` if that file cannot be read, or if the secret has fewer than 16 bytes. A variable that
    is set to nothing is such a secret, and not "none".
    """
    raw = os.environ.get(_SECRET)
    if raw is None:
        return None
    if raw.startswith("@"):
        path = raw[1:]
        try:
            value = Path(path).read_bytes().strip()
        except OSError as exc:
            raise SecretError(f"{_SECRET}=@{path} could not be read: {exc}") from exc
    else:
        value = raw.encode()
    if len(value) < _MIN_LEN:
        raise SecretError(
            f"cluster secret is {len(value)} bytes; use at least {_MIN_LEN} (e.g. `openssl rand -hex 32`)"
        )
    return value


def require_secret_for_bind(host: str, secret: bytes | None) -> None:
    """Raises :class:`SecretError` if a port on ``host`` could be reached from another machine and there is no
    ``secret``, which is what :func:`cluster_secret` returned. A daemon reads whatever the plan of a process that
    connects to it names, so it listens for other machines only if it can tell who they are."""
    if secret is None and not is_loopback(host):
        raise SecretError(
            f"refusing to bind {host!r} (a non-loopback interface) without a cluster secret: set "
            f"{_SECRET} (the same value on every node) — e.g. `export {_SECRET}=$(openssl rand -hex 32)` — or "
            f"bind 127.0.0.1 for a local-only run"
        )


def is_loopback(host: str) -> bool:
    """Whether ``host`` names only the local machine — a literal loopback IP, or a name that resolves to
    loopback addresses only. A wildcard bind (``0.0.0.0`` / ``::`` / ``""``) is emphatically *not*
    loopback: it exposes every interface, so it needs a secret."""
    if not host or host.strip() != host:
        return False
    try:
        addr = ipaddress.ip_address(host)
        return addr.is_loopback and not addr.is_unspecified
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return False
    return bool(infos) and all(ipaddress.ip_address(info[4][0]).is_loopback for info in infos)


__all__ = [
    "SecretError",
    "cluster_secret",
    "is_loopback",
    "require_secret_for_bind",
]
