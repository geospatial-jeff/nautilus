# Owner: package 2 (Python API and binding).
"""The compiled module, ``native/nautilus-py``."""

from typing import Any

import pyarrow as pa

from nautilus._report import Report

class Raster:
    """Labels of the cells of a window. Holds no reference to the array it was made from."""

    @property
    def shape(self) -> tuple[int, int]: ...

def raster(array: Any, missing: int | None) -> Raster: ...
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
