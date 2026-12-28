"""The token of the live dashboard, and which addresses only the local machine can reach.

Both are asked before a port is opened, by :class:`nautilus.telemetry.live.LiveServer`, so when in doubt an address
counts as one that others can reach, and a token that was configured and cannot be read is an error and not "no token".
"""

from __future__ import annotations

import ipaddress
import os
import socket
from pathlib import Path

_ENV = "NAUTILUS_DASHBOARD_TOKEN"


class SecretError(RuntimeError):
    """A secret is missing where it is required, or cannot be read."""


def dashboard_token() -> str | None:
    """The token the live-dashboard HTTP API requires, or ``None`` for no auth: ``NAUTILUS_DASHBOARD_TOKEN``, which
    holds the token itself, or ``@/path/to/file`` to read it from a file, so that it never sits in the process
    environment. Raises :class:`SecretError` if that file cannot be read or is empty."""
    value = os.environ.get(_ENV)
    if not value:
        return None
    if not value.startswith("@"):
        return value
    path = value[1:]
    try:
        token = Path(path).read_text().strip()
    except (OSError, ValueError) as exc:
        raise SecretError(f"{_ENV}=@{path} could not be read: {exc}") from exc
    if not token:
        raise SecretError(f"{_ENV}=@{path}: the file is empty")
    return token


def is_loopback(host: str) -> bool:
    """Whether ``host`` names only the local machine — a literal loopback IP, or a name that resolves to
    loopback addresses only. A wildcard bind (``0.0.0.0`` / ``::`` / ``""``) is emphatically *not*
    loopback: it exposes every interface, so it needs a secret."""
    if host in ("", "0.0.0.0", "::"):
        return False
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return False
    return bool(infos) and all(ipaddress.ip_address(info[4][0]).is_loopback for info in infos)


__all__ = [
    "SecretError",
    "dashboard_token",
    "is_loopback",
]
