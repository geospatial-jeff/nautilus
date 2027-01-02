"""GeoTIFF source protocol (``ImageSource`` and ``Band``) for ``read_geotiff``."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Protocol, runtime_checkable

import pyarrow as pa


@dataclasses.dataclass(frozen=True)
class Band:
    """GeoTIFF band definition for ``read_geotiff`` or :meth:`ImageSource.bands`.

    Args:
        image: Column name in ``items()`` holding image paths or URIs.
        sample: 1-based band index within multi-band files.
        missing: Extra sentinel value treated as null alongside the file's nodata tag.
        scale: Multiplicative scale applied as float (``stored * scale + offset``).
        offset: Additive offset applied alongside ``scale``.
        dtype: Optional NumPy-named dtype to cast pixels to on read (e.g. ``"float32"``).
    """

    image: str
    sample: int = 1
    missing: int | float | None = None
    scale: float = 1.0
    offset: float = 0.0
    dtype: str | None = None


@runtime_checkable
class ImageSource(Protocol):
    """Protocol describing a GeoTIFF archive for ``read_geotiff``."""

    def items(self) -> pa.Table:
        """Return a ``pyarrow.Table`` with one row per scene containing image URI columns and scene metadata."""
        ...

    def bands(self) -> Mapping[str, Band]:
        """Return a mapping from output band column names to :class:`Band` definitions."""
        ...
