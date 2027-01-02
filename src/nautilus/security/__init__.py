"""The settings that protect the ports a worker daemon opens.

This package reads the settings from the environment and decides whether a port may be opened. It makes no connection:
the engine authenticates and encrypts those between processes.

It imports only the standard library, and ``import nautilus`` does not import it.
"""

from __future__ import annotations

from nautilus.security.secret import (
    cluster_secret,
    is_loopback,
    require_secret_for_bind,
)
from nautilus.security.tls import tls_from_env

__all__ = [
    "cluster_secret",
    "is_loopback",
    "require_secret_for_bind",
    "tls_from_env",
]
