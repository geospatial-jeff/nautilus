"""The settings that protect the ports nautilus opens: those of a worker daemon, on which the processes of a run talk to
each other, and that of the live dashboard.

This package reads the settings from the environment and decides whether a port may be opened. It makes no connection:
the engine authenticates and encrypts those between processes, and ``nautilus.telemetry.live`` checks the token.

It imports only the standard library, and ``import nautilus`` does not import it.
"""

from __future__ import annotations

from nautilus.security.secret import (
    cluster_secret,
    dashboard_token,
    is_loopback,
    require_secret_for_bind,
)
from nautilus.security.tls import tls_from_env

__all__ = [
    "cluster_secret",
    "dashboard_token",
    "is_loopback",
    "require_secret_for_bind",
    "tls_from_env",
]
