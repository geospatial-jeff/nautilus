"""What ``read_geotiff`` is given: which images there are, and what is in them.

An archive has its own names for files, and the engine knows none of them. An :class:`ImageSource` turns those names into
a table of addresses before the plan is made, so support for another archive is a class and no change to the engine.
Nothing here opens a file or asks a server.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Protocol, runtime_checkable

import pyarrow as pa


@dataclasses.dataclass(frozen=True)
class Band:
    """A column of pixels, for :meth:`ImageSource.bands`.

    ``image`` is the column of ``items()`` with the addresses of its images; several bands may name the same one.
    ``sample`` says which sample of a pixel it is, counted from 1. ``missing`` is a stored number that means a missing
    pixel, beside the nodata value that a file declares.

    With a ``scale`` or an ``offset`` the column is ``stored * scale + offset``, computed as float32. With neither it
    has the numbers and the type that the images store.
    """

    image: str
    sample: int = 1
    missing: int | float | None = None
    scale: float = 1.0
    offset: float = 0.0


@runtime_checkable
class ImageSource(Protocol):
    """The images of an archive, for ``read_geotiff``. Any class with these two methods is one."""

    def items(self) -> pa.Table:
        """A row per item, which is what was imaged at once: a scene, a flight, a date.

        The columns that a :class:`Band` names hold the addresses of its images as strings: a path, or an ``http://``,
        ``https://`` or ``s3://`` address. A bucket is reached as for ``read_parquet``. Every other column, such as the
        month of a scene, has one value for all pixels of the item and can only be a key of ``group_by``.
        """
        ...

    def bands(self) -> Mapping[str, Band]:
        """The columns of pixels by their names. A name may be that of the column with the addresses."""
        ...
