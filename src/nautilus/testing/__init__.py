"""Test helpers: inputs from a few values, and ways to compare what a pipeline returns.

Kept in the package (not just under ``tests/``) so that you can write tests of your own pipelines with them. The engine
reads only files, so an input is written into a folder first, such as ``tmp_path`` of pytest. A pipeline that takes its
input as an argument is easy to test this way::

    def test_mean_per_station(tmp_path):
        readings = from_batches(tmp_path / "in.parquet", batch(station=[1, 1, 2], celsius=[4.0, 6.0, 9.0]))
        assert_same_values(mean_per_station(readings).run(), [batch(station=[2, 1], mean=[9.0, 5.0])])

None of this needs numpy, zarr or rasterio.
"""

from __future__ import annotations

import dataclasses
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from nautilus._dataset import Dataset, Window, read_geotiff, read_parquet, read_zarr
from nautilus._result import RunResult
from nautilus._sources import Band
from nautilus.telemetry.report import RunReport
from nautilus.testing._files import (
    sizes_of,
    write_tiff,
    write_zarr_array,
    write_zarr_group,
)
from nautilus.value_digest import DEFAULT_REL_TOL, Rows, ValueDigest, value_digest

__all__ = [
    "DEFAULT_REL_TOL",
    "ValueDigest",
    "assert_same_values",
    "batch",
    "from_arrays",
    "from_batches",
    "from_images",
    "multiset",
    "op_counter",
    "value_digest",
]


def batch(**columns: Any) -> pa.RecordBatch:
    """Build a RecordBatch from ``name=values`` keyword columns.

    Each value may be a list of scalars or a numpy array with one dimension (built with ``pa.array``), or a pre-built
    ``pa.Array`` (used as is), which is how to choose a type such as ``int32``.
    """
    return pa.record_batch(
        {n: v if isinstance(v, pa.Array) else pa.array(v) for n, v in columns.items()}
    )


def from_batches(path: str | os.PathLike[str], *batches: pa.RecordBatch) -> Dataset:
    """Write ``batches`` to a Parquet file, one row group each, and return it as ``nautilus.read_parquet`` does.

    A row group is what a thread takes at a time, so several batches make several threads add up one result.
    """
    if not batches:
        raise ValueError("from_batches: expected at least one batch")
    with pq.ParquetWriter(path, batches[0].schema) as writer:
        for rows in batches:
            writer.write_table(pa.Table.from_batches([rows]))
    return read_parquet(path)


def from_arrays(
    path: str | os.PathLike[str],
    arrays: Mapping[str, Any],
    *,
    dimensions: Sequence[str],
    coordinates: Mapping[str, Any] | None = None,
    chunks: Sequence[int] | None = None,
    missing: float | None = None,
) -> Dataset:
    """Write ``arrays`` to a Zarr group and return it as ``nautilus.read_zarr`` does.

    All arrays have the same shape, with a size per name in ``dimensions``. Each is a numpy array, or anything else with the
    buffer protocol, of integers or floats. ``coordinates`` holds the values along a dimension by its name. ``chunks`` is the
    shape of a chunk, by default of the whole array. A cell that holds ``missing`` is a missing one.
    """
    folder = Path(path)
    sizes_of(arrays)
    write_zarr_group(folder)
    for name, array in arrays.items():
        write_zarr_array(
            folder / name, array, dimensions=dimensions, chunks=chunks, missing=missing
        )
    for name, values in (coordinates or {}).items():
        write_zarr_array(folder / name, values, dimensions=[name])
    return read_zarr(folder)


@dataclasses.dataclass(frozen=True)
class _Images:
    """The ``ImageSource`` of what :func:`from_images` has written, with an image per item and band."""

    table: pa.Table
    names: Sequence[str]

    def items(self) -> pa.Table:
        return self.table

    def bands(self) -> dict[str, Band]:
        return {name: Band(name) for name in self.names}


def from_images(
    folder: str | os.PathLike[str],
    items: Mapping[str, Sequence[Any]],
    *,
    bands: Sequence[str],
    missing: float | None = None,
) -> Dataset:
    """Write the images of a table of items to ``folder`` and return their pixels as ``nautilus.read_geotiff`` does.

    ``items`` has the columns of ``ImageSource.items()``. Those named in ``bands`` hold an image per item in place of its
    address: an array of integers or floats with two dimensions, all of one shape. The window is the whole image. A pixel
    that holds ``missing`` is a missing one.
    """
    images = {f"{band}-{at}": a for band in bands for at, a in enumerate(items[band])}
    height, width = sizes_of(images)
    for name, pixels in images.items():
        write_tiff(Path(folder) / f"{name}.tif", pixels, nodata=missing)
    table: dict[str, Sequence[Any]] = {
        name: (
            [os.fspath(Path(folder) / f"{name}-{at}.tif") for at in range(len(values))]
            if name in bands
            else values
        )
        for name, values in items.items()
    }
    return read_geotiff(_Images(pa.table(table), bands), window=Window(0, 0, height, width))


def op_counter(report: RunReport, operator_id: str, name: str) -> int:
    """Sum a named counter across *all* per-thread ``OperatorStats`` sharing ``operator_id`` — unlike
    :meth:`RunReport.operator`, which returns only the first match, so this is what a parallel run needs.
    """
    return sum(
        p.value
        for o in report.operators
        if o.operator_id == operator_id
        for p in o.counters
        if p.name == name
    )


def multiset(result: RunResult) -> Counter[tuple[tuple[str, Any], ...]]:
    """A schema-agnostic multiset of a result's rows (each a sorted tuple of items), so a pipeline's
    output compares by content regardless of row or batch order. A NaN never equals another NaN;
    :func:`value_digest` handles that. Use this one to see *which* rows differ."""
    return Counter(tuple(sorted(row.items())) for row in result.to_pylist())


def assert_same_values(
    actual: Rows | ValueDigest, expected: Rows | ValueDigest, *, rel_tol: float = DEFAULT_REL_TOL
) -> None:
    """Fail, naming what differs, unless two outputs hold the same rows in any order. Each side is a
    :class:`~nautilus.RunResult`, a table, a list of batches, or a digest already taken.

    ``rel_tol`` applies to columns of floats only, and every other value must be equal. The default allows for what
    several threads change when they add up floats in another order. ``0`` requires every float to be identical.
    """
    a = actual if isinstance(actual, ValueDigest) else value_digest(actual)
    b = expected if isinstance(expected, ValueDigest) else value_digest(expected)
    differences = a.differences(b, rel_tol=rel_tol)
    if differences:
        raise AssertionError("outputs differ: " + "; ".join(differences))
