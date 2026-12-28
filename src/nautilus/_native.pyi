# Owner: package 2 (Python API and binding).
"""The compiled module, ``native/nautilus-py``."""

from typing import Any

import pyarrow as pa

from nautilus._report import Report

class Raster:
    """Labels of the cells of a window. Holds no reference to the array it was made from."""

    @property
    def shape(self) -> tuple[int, int]: ...

def raster(array: Any, *, missing: int | None = None) -> Raster:
    """Labels for :meth:`nautilus.Dataset.select`, from an array of integers with two dimensions.

    ``array`` is a numpy array or anything else with the buffer protocol, stored row by row. ``missing`` is the label of
    the cells that belong to no group. The labels are turned into runs of equal ones at once and the array is not kept,
    so pass it without a name of your own if its memory is to be free during the run.
    """

def run(
    document: str,
    constants: list[pa.Table | Raster],
    threads: int | None,
    memory: int | None,
) -> tuple[list[Any], Report]: ...
def hand_built(
    job: str,
    arguments: str,
    constants: list[pa.Table | Raster],
    threads: int | None,
    memory: int | None,
) -> tuple[list[Any], Report]: ...
def explain(
    document: str,
    constants: list[pa.Table | Raster],
    threads: int | None,
    memory: int | None,
) -> str: ...
