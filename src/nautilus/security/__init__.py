"""What protects a port that nautilus opens. The live dashboard is the only one: the engine runs in one process, and
nothing listens for another machine.

It imports only the standard library, and ``import nautilus`` does not import it.
"""

from __future__ import annotations

from nautilus.security.secret import dashboard_token, is_loopback

__all__ = ["dashboard_token", "is_loopback"]
