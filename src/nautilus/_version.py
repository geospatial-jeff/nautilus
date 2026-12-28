"""The package version, in a leaf module of its own.

This module imports nothing from ``nautilus``, so a module that ``nautilus``'s top-level ``__init__`` itself imports,
such as the telemetry, can read the version without a circular import.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("nautilus")
except PackageNotFoundError:
    # The sources are on the path without an installation, which is where the number would come from.
    __version__ = "unknown"
