# Owner: package 2 (Python API and binding).
"""The verbs, and the plan document they build.

A ``Dataset`` is a node and the nodes before it. ``_plan`` numbers the nodes of all outputs, and a node that
two outputs use gets one number, which is what makes them share one scan. ``crates/nautilus-core/tests/plans/`` has the
documents of the three target jobs.

No verb opens a file. Each checks what can be known without one and begins its message with its own name; the planner
does the same for what only the headers of the files say. So a ``Dataset`` remembers its columns as far as they
are known, and what it does not know it must not refuse.

``drop``, ``rename`` and ``with_column`` leave the columns alone that they do not name, and the document has no verb that
can say so. ``_plan`` writes them as a ``select`` of the columns that later verbs use, which are known once the whole
plan is there.
"""

from __future__ import annotations

import dataclasses
import json
import math
import operator
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import pyarrow as pa

from nautilus import _native
from nautilus._expr import (
    Aggregate,
    Expr,
    Number,
    columns_of,
    count,
    is_float,
    literal,
    type_of,
    type_of_aggregate,
)
from nautilus._result import RunResult
from nautilus._sources import Band, ImageSource
from nautilus.telemetry import DEFAULT_CONFIG, RecorderRegistry, TelemetryConfig

_VERSION = 2
_UNITS = {"KB": 10**3, "MB": 10**6, "GB": 10**9, "KiB": 2**10, "MiB": 2**20, "GiB": 2**30}


@dataclasses.dataclass(frozen=True)
class Window:
    """A rectangle of an image, in pixels: its first row and column, counted from 0 at the top left, and its size."""

    row: int
    column: int
    height: int
    width: int


@dataclasses.dataclass(frozen=True)
class _Column:
    """What is known of a column before any file is opened."""

    #: As ``nautilus._expr.type_of`` gives it.
    type: str | None = None
    #: The place of a dimension among the dimensions of the source.
    dimension: int | None = None
    #: One value per row of ``ImageSource.items()``. Such a column may be a key whatever its type.
    is_constant_in_a_split: bool = False
    raster: _native.Raster | None = None


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class Dataset:
    """A table with one row per cell, described and not computed.

    ``read_parquet``, ``read_zarr`` and ``read_geotiff`` make one; do not construct it directly. Every verb returns a new
    one and opens no file. A mistake raises ``ValueError`` or ``TypeError`` at the verb if it can be seen without a file,
    and otherwise, as ``run`` says, when the plan is run or explained, before any data is read.
    """

    #: The name and the arguments of a node of the plan document, except that a table or a raster stands where the
    #: document has its number.
    _verb: str
    _arguments: Mapping[str, Any]
    _input: Dataset | None = None
    #: ``None`` if only the files say which columns there are.
    _columns: Mapping[str, _Column] | None = None
    #: The cells of the source along its dimensions, if they are known.
    _shape: tuple[int, ...] | None = None
    #: While ``_columns`` is ``None``: those that a verb changed, or took away, which are ``None`` here.
    _changed: Mapping[str, _Column | None] = dataclasses.field(default_factory=dict)

    def __repr__(self) -> str:
        verbs, node = [self._verb], self._input
        while node is not None:
            verbs.append(node._verb)
            node = node._input
        columns = "" if self._columns is None else f": {', '.join(self._columns)}"
        return f"<Dataset {' -> '.join(reversed(verbs))}{columns}>"

    def filter(self, condition: Expr) -> Dataset:
        """Keep the rows for which ``condition`` is true, and drop those for which it is false or missing.

        ``condition`` is an expression of type bool, such as ``col("a") > 0``, and not a function. ``col`` says which
        columns it can use.
        """
        with _naming("filter"):
            if not isinstance(condition, Expr):
                raise TypeError(f"expected an expression such as col('a') > 0, not {condition!r}")
            found = type_of(condition.document, self._type_in_expression)
            if found not in (None, "bool"):
                raise ValueError(f"the condition is {found}; it must be a bool")
        return self._then("filter", {"condition": condition.document}, self._columns)

    def select(self, *names: str, **columns: Expr | _native.Raster) -> Dataset:
        """Replace the columns: keep those in ``names`` and add ``columns``, each computed from the old ones.

        A column that is not named is gone. ``new=col("old")`` renames one.

        A raster from ``raster`` gives every cell the label at its place, so it must have the shape of the window, or of
        the last two dimensions of a Zarr array. Its column can only be a key of ``group_by``.
        """
        with _naming("select"):
            for name in names:
                if not isinstance(name, str):
                    raise TypeError(
                        f"expected the name of a column, not {name!r}; write name={name!r}"
                    )
            _refuse_twice([*names, *columns])
            if not names and not columns:
                raise ValueError("expected at least one column")
            computed: list[dict[str, Any]] = []
            rasters: list[dict[str, Any]] = []
            known: dict[str, _Column] = {}
            for name, value in ({name: Expr({"column": name}) for name in names} | columns).items():
                with _naming(name if name in columns else None):
                    column = self._computed(value)
                known[name] = column
                if column.raster is not None:
                    rasters.append({"name": name, "constant": column.raster})
                else:
                    assert isinstance(value, Expr)
                    computed.append({"name": name, "value": value.document})
        arguments = {"columns": computed} | ({"rasters": rasters} if rasters else {})
        return self._then("select", arguments, known)

    def drop(self, *names: str) -> Dataset:
        """Remove these columns and keep the others.

        A name that only the files could tell to be wrong is not noticed.
        """
        with _naming("drop"):
            if not names:
                raise ValueError("expected at least one column")
            _must_be_names(names)
            for name in names:
                self._column(name)
            return self._change("drop", dict.fromkeys(names))

    def rename(self, mapping: Mapping[str, str]) -> Dataset:
        """Give columns new names, by an ``{old: new}`` mapping, and keep the others.

        Two columns can swap their names. A new name that another column has raises ``ValueError`` if that is known
        here; a column that only the files know is replaced.
        """
        with _naming("rename"):
            if not mapping:
                raise ValueError("expected at least one column, as {old: new}")
            _must_be_names([*mapping, *mapping.values()])
            for old in mapping:
                self._column(old)
            known = {} if self._columns is None else self._columns
            _refuse_twice([name for name in known if name not in mapping] + [*mapping.values()])
            renamed = {new: Expr({"column": old}) for old, new in mapping.items()}
            return self._change("rename", dict.fromkeys(mapping) | renamed)

    def with_column(self, name: str, value: Expr | _native.Raster) -> Dataset:
        """Add a column, or replace the one of this name, and keep the others.

        ``value`` is what ``select`` takes for a new column, a raster included.
        """
        with _naming("with_column"):
            _must_be_names([name])
            return self._change("with_column", {name: value})

    def count_by(self, key_col: str, count_col: str = "count") -> Dataset:
        """The number of rows per value of ``key_col``, for which ``group_by`` has the limits."""
        with _naming("count_by"):
            return self.group_by(key_col).agg(**{count_col: count()})

    def group_by(self, *keys: str, drop_nulls: bool = True) -> Grouped:
        """One row per distinct value of these columns or dimensions, once ``agg`` has said what to compute.

        Pass no keys (``group_by().agg(...)``) for a global aggregation over the whole dataset.

        When ``drop_nulls`` is ``True`` (the default), rows with a missing key are skipped; when ``False``, missing
        keys form their own group with ``null`` in the output key column.

        Keys may be integers of any range, booleans, strings (``Utf8`` / ``LargeUtf8``), dates or timestamps
        (``Date32`` / ``Date64`` / ``Timestamp``), rasters, coordinates, or ``ImageSource.items()`` columns, alone or
        combined as multi-column keys. Narrow-range single integer keys use a flat array; wide ranges, strings, dates,
        multi-column keys, and ``drop_nulls=False`` use a hash table.

        A float column raises ``ValueError`` here if its type is known (unless constant within a split). Any other
        unsupported key raises ``NotImplementedError`` when the plan is run.
        """
        with _naming("group_by"):
            if not isinstance(drop_nulls, bool):
                raise TypeError(f"drop_nulls must be a bool, not {drop_nulls!r}")
            for key in keys:
                if not isinstance(key, str):
                    raise TypeError(f"a key is the name of a column, not {key!r}")
                column = self._column(key)
                if is_float(column.type) and not column.is_constant_in_a_split:
                    raise ValueError(f"the key {key} is {column.type}; it must be an integer")
            _refuse_twice(keys)
        return Grouped(self, keys, drop_nulls=drop_nulls)

    def write_parquet(self, path: str | os.PathLike[str]) -> Output:
        """Write the rows to one Parquet file (``s3://bucket/key.parquet`` or a local path), which must not exist yet.

        Nothing happens before ``run``. The rows are those of ``collect``, with the same limits.
        """
        return Output(self, {"write_parquet": {"path": os.fspath(path)}})

    def write_zarr(
        self,
        path: str | os.PathLike[str],
        *,
        shard_shape: Sequence[int] | None = None,
    ) -> Output:
        """Write a Zarr v3 group (``s3://bucket/prefix.zarr`` or a local path), which must not exist yet, with one
        array per output column, 1-D coordinate arrays, CF/GeoZarr spatial metadata, and inline consolidated metadata.

        Nothing happens before ``run``. Pass ``shard_shape`` (one positive multiple of the output chunk size per
        dimension) to write Zarr v3 ``sharding_indexed`` shards with CRC32C indices. For unsharded, block-aligned
        ``s3://`` targets in a multi-process run, every worker writes its finished chunks directly to the bucket and
        the calling process commits metadata last.

        Arbitrary GeoTIFF windows (including windows not aligned to a tile boundary) are re-chunked automatically onto
        a uniform output chunk grid.
        """
        with _naming("write_zarr"):
            if self._verb == "group_by" and self._columns is not None and self._shape is not None:
                found = {column.dimension for column in self._columns.values()}
                if missing := set(range(len(self._shape))) - found:
                    keys = ", ".join(self._arguments["keys"])
                    raise ValueError(
                        f"the keys {keys} leave out {len(missing)} of the {len(self._shape)} dimensions of the"
                        " cells; use write_parquet for a table"
                    )
            args: dict[str, Any] = {"path": os.fspath(path)}
            if shard_shape is not None:
                if isinstance(shard_shape, str | bytes) or not isinstance(shard_shape, Sequence):
                    raise TypeError(
                        f"shard_shape must be a sequence of positive integers, not {shard_shape!r}"
                    )
                parsed_shards = [operator.index(s) for s in shard_shape]
                if not parsed_shards or any(s <= 0 for s in parsed_shards):
                    raise ValueError(
                        f"shard_shape entries must be positive integers, got {parsed_shards!r}"
                    )
                args["shard_shape"] = parsed_shards
        return Output(self, {"write_zarr": args})

    def write_geotiff(self, path: str | os.PathLike[str]) -> Output:
        """Write a 2-D single- or multi-band Cloud-Optimized GeoTIFF (``s3://bucket/key.tif`` or a local path),
        which must not exist yet.

        Tiles are Deflate-compressed in planar layout with the IFD placed at the front of the file, preserving the
        source CRS (EPSG) and window-adjusted affine geotransform when available. All bands must share one numeric
        data type (``float32``/``float64`` write NaN as ``GDAL_NODATA``).
        """
        with _naming("write_geotiff"):
            if self._verb == "group_by" and self._columns is not None and self._shape is not None:
                found = {column.dimension for column in self._columns.values()}
                if missing := set(range(len(self._shape))) - found:
                    keys = ", ".join(self._arguments["keys"])
                    raise ValueError(
                        f"the keys {keys} leave out {len(missing)} of the {len(self._shape)} dimensions of the"
                        " cells; use write_parquet for a table"
                    )
        return Output(self, {"write_geotiff": {"path": os.fspath(path)}})

    def run(
        self,
        *,
        threads: int | None = None,
        memory: int | str | None = None,
        telemetry: TelemetryConfig | None = None,
        registry: RecorderRegistry | None = None,
        daemons: list[tuple[str, int]] | None = None,
    ) -> RunResult:
        """Run the plan and return its rows and the report about the run. For the arguments see :func:`run`."""
        return run(
            [Output(self, "collect")],
            threads=threads,
            memory=memory,
            telemetry=telemetry,
            registry=registry,
            daemons=daemons,
        )

    def collect(
        self,
        *,
        threads: int | None = None,
        memory: int | str | None = None,
        telemetry: TelemetryConfig | None = None,
        registry: RecorderRegistry | None = None,
        daemons: list[tuple[str, int]] | None = None,
    ) -> pa.Table:
        """Run the plan and return its rows as a ``pyarrow.Table``, in no promised order.

        Only the result of ``group_by`` can be collected, and not one with a value per cell, which needs
        ``write_zarr``. Both raise ``NotImplementedError``. For the arguments and the other exceptions see
        ``nautilus.run``. :meth:`run` returns the telemetry report beside the rows.
        """
        result = self.run(
            threads=threads,
            memory=memory,
            telemetry=telemetry,
            registry=registry,
            daemons=daemons,
        )
        return result.to_table()

    async def run_async(
        self,
        *,
        threads: int | None = None,
        memory: int | str | None = None,
        telemetry: TelemetryConfig | None = None,
        registry: RecorderRegistry | None = None,
        daemons: list[tuple[str, int]] | None = None,
    ) -> RunResult:
        """:meth:`run` for a program with an event loop. See :func:`run_async`."""
        return await run_async(
            [Output(self, "collect")],
            threads=threads,
            memory=memory,
            telemetry=telemetry,
            registry=registry,
            daemons=daemons,
        )

    def _then(
        self, verb: str, arguments: dict[str, Any], columns: Mapping[str, _Column] | None
    ) -> Dataset:
        return Dataset(verb, arguments, self, columns, self._shape, self._changed)

    def _change(self, verb: str, changes: Mapping[str, Expr | _native.Raster | None]) -> Dataset:
        """The same columns but for ``changes``, where ``None`` takes one away."""
        found: dict[str, _Column | None] = {}
        for name, value in changes.items():
            with _naming(name if verb == "with_column" else None):
                found[name] = None if value is None else self._computed(value)
        columns, changed = None, {**self._changed, **found}
        if self._columns is not None:
            merged = {**self._columns, **found}
            columns = {name: column for name, column in merged.items() if column is not None}
        return Dataset(verb, {"changes": changes}, self, columns, self._shape, changed)

    def _column(self, name: str) -> _Column:
        if self._columns is None:
            column = self._changed.get(name, _Column())
            if column is None:
                raise ValueError(f"there is no column {name} any more; it was dropped or renamed")
            return column
        if name not in self._columns:
            known = ", ".join(self._columns)
            raise ValueError(f"there is no column {name}; the columns are {known}")
        return self._columns[name]

    def _type_in_expression(self, name: str) -> str | None:
        column = self._column(name)
        if column.raster is not None:
            raise ValueError(f"{name} is a raster, which can only be a key of group_by")
        return column.type

    def _computed(self, value: object) -> _Column:
        """What is known of a column of ``select``."""
        if isinstance(value, _native.Raster):
            if self._shape is not None and value.shape != self._shape:
                raise ValueError(
                    f"the raster has the shape {value.shape}, the window {self._shape}"
                )
            return _Column(raster=value)
        if not isinstance(value, Expr):
            raise TypeError(f"expected an expression or a raster, not {value!r}")
        if "column" in value.document:
            return self._column(value.document["column"])
        return _Column(type_of(value.document, self._type_in_expression))


@dataclasses.dataclass(frozen=True, eq=False)
class Grouped:
    """What ``group_by`` returns. Its only verb is ``agg``."""

    input: Dataset
    keys: tuple[str, ...]
    drop_nulls: bool = True

    def agg(self, **aggregates: Aggregate) -> Dataset:
        """One column per aggregate, beside the keys: ``agg(total=col("value").sum())``.

        A table has no row for a group without rows; an array has a missing value there, and 0 for a count. The result
        can be filtered, projected, collected, or written to Parquet or Zarr.
        """
        calls, columns = [], {}
        for key in self.keys:
            # In the result a key is a plain column, also one that was a raster.
            column = self.input._column(key)
            columns[key] = _Column(column.type, column.dimension)
        with _naming("agg"):
            if not aggregates:
                raise ValueError("expected at least one aggregate")
            _refuse_twice([*self.keys, *aggregates])
            for name, aggregate in aggregates.items():
                with _naming(name):
                    if not isinstance(aggregate, Aggregate):
                        raise TypeError(
                            f"expected an aggregate such as col('a').sum(), not {aggregate!r}"
                        )
                    found = type_of_aggregate(aggregate, self.input._type_in_expression)
                columns[name] = _Column(found)
                calls.append({"name": name} | aggregate.document)
        arguments: dict[str, Any] = {"keys": list(self.keys), "aggregates": calls}
        if not self.drop_nulls:
            arguments["drop_nulls"] = False
        return self.input._then("group_by", arguments, columns)


@dataclasses.dataclass(frozen=True, eq=False)
class Output:
    """What ``write_parquet`` and ``write_zarr`` return: a dataset and where its rows go, for ``run`` and ``explain``."""

    dataset: Dataset
    sink: str | dict[str, Any]


def read_parquet(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
) -> Dataset:
    """The rows of one or more Parquet files, directories (including nested Hive partitions), or glob patterns.

    ``path`` is a local path, an ``s3://bucket/key`` address, a glob pattern (``*``, ``**``, ``?``, ``[abc]``), or a
    sequence of paths/globs. A bucket is reached as the ``AWS_`` variables of the process say; "Inputs and outputs" in
    the deployment guide lists them.

    Files with differing schemas are unioned by column name, filling missing optional columns with null; conflicting
    types for the same column name raise ``NotImplementedError``. Columns of numbers, bools, strings
    (``Utf8`` / ``LargeUtf8``), dates (``Date32`` / ``Date64``), and timestamps (``Timestamp``) can be used, stored
    without compression or with Snappy or Zstandard.
    """
    if isinstance(path, str | os.PathLike):
        return Dataset("read_parquet", {"path": os.fspath(path)})
    if isinstance(path, Sequence):
        if not path:
            raise ValueError("read_parquet: expected at least one path")
        resolved: list[str] = []
        for item in path:
            if not isinstance(item, str | os.PathLike):
                raise TypeError(f"read_parquet: expected a path or sequence of paths, not {item!r}")
            resolved.append(os.fspath(item))
        if len(resolved) == 1:
            return Dataset("read_parquet", {"path": resolved[0]})
        return Dataset("read_parquet", {"path": resolved[0], "paths": resolved})
    raise TypeError(f"read_parquet: expected a path or sequence of paths, not {path!r}")


def read_zarr(path: str | os.PathLike[str], *, missing: Number | None = None) -> Dataset:
    """The cells of a Zarr group of format 3: a row per cell of its largest arrays, which must have the same dimensions
    and, if they are used together, the same chunks.

    The columns are those arrays, and the arrays along one of their dimensions, such as the coordinates. A cell is
    missing if it holds the ``_FillValue`` or ``missing_value`` of its array's attributes, or ``missing``, which does
    not apply to coordinates. The ``fill_value`` of a Zarr array is a value and does not mean missing.

    Numbers are used as they are stored. An array of cells that is packed with ``scale_factor`` or ``add_offset`` is
    refused, but times that xarray stores as "days since" some day arrive as those numbers.

    ``path`` is a local folder, or the ``http://``, ``https://`` or ``s3://`` address of a group with consolidated
    metadata. A bucket is reached as for ``read_parquet``. Chunks can be compressed with Zstandard or not at all; any
    other codec raises ``NotImplementedError`` when the plan is run.
    """
    arguments: dict[str, Any] = {"path": os.fspath(path)}
    if missing is not None:
        with _naming("read_zarr"), _naming("missing"):
            arguments["missing"] = literal(missing)
    return Dataset("read_zarr", arguments)


def read_geotiff(source: ImageSource, *, window: Window | None = None) -> Dataset:
    """The pixels of GeoTIFFs that show the same ground: a row per item of ``source`` and pixel of ``window``.

    ``source`` says which images there are and which bands to take from them. ``Sentinel2`` is one; for other images
    write a class with the two methods of ``ImageSource``. They are called once, here.

    ``window`` counts pixels of the finest band. Omit ``window`` (or pass ``None``) to read the full extent of the
    finest band. A coarser band is repeated onto that grid; its pixels must be a whole number of times as large.
    The dimensions are ``y`` and ``x``.

    All images must show the same ground, because the window is counted from the corner of each. Those that say in their
    headers that they lie elsewhere, or in another coordinate system, are refused: give the items of each place a
    ``read_geotiff`` and a run of their own. An image that does not say where it lies is taken to lie where the others do.

    A pixel is missing where the file holds its nodata value, or the ``missing`` of the band. A mask that is stored in the
    file is refused. One in a file of its own (``x.tif.msk``) is not looked for, and the pixels under it count as values.
    A scale or an offset that the file declares is not applied; ``Band`` can have them.

    An image can have tiles or strips. Its samples must all have one type: bool, an integer of 8 to 64 bits, float32 or
    float64. It can be compressed with Deflate, LZW, JPEG or Zstandard, or not at all. What is refused raises
    ``NotImplementedError`` when the plan is run. A mistake in the arguments raises ``ValueError`` or ``TypeError`` here.
    """
    if not isinstance(source, ImageSource):
        raise TypeError(
            f"read_geotiff: expected an ImageSource, which has the methods items and bands, not {source!r}"
        )
    # Not inside `_naming`: what the user's own code raises stays as it is.
    items, bands = source.items(), source.bands()
    with _naming("read_geotiff"):
        if not isinstance(items, pa.Table):
            raise TypeError(f"items() returned no pyarrow.Table but {items!r}")
        if not isinstance(bands, Mapping):
            raise TypeError(f"bands() returned no mapping of names to bands but {bands!r}")
        if items.num_rows == 0:
            raise ValueError("there are no items")
        if not bands:
            raise ValueError("there are no bands")
        _must_be_names([*bands])
        _refuse_twice(items.column_names)
        written, scaled = [], {}
        for name, band in bands.items():
            with _naming(name):
                written.append({"name": name} | _of_band(band, items))
                if (band.scale, band.offset) != (1, 0):
                    stored = Expr({"column": name}).cast("float32")
                    scaled[name] = stored * band.scale + band.offset
        images = {band.image for band in bands.values()}
        of_items = [name for name in items.column_names if name not in images]
        _refuse_twice([*of_items, *bands, "y", "x"])
        place: dict[str, int] | None = None
        shape: tuple[int, int] | None = None
        if window is not None:
            if not isinstance(window, Window):
                raise TypeError(f"window: expected a nautilus.Window, not {window!r}")
            place = {side: operator.index(n) for side, n in dataclasses.asdict(window).items()}
            if min(place["row"], place["column"]) < 0 or min(place["height"], place["width"]) < 1:
                raise ValueError(f"{window} is no part of an image")
            shape = (place["height"], place["width"])
    columns = {name: _Column(_type_name(items[name].type), None, True) for name in of_items}
    columns |= {name: _Column() for name in bands}
    columns |= {name: _Column(dimension=at) for at, name in enumerate(("y", "x"))}
    arguments: dict[str, Any] = {"items": items, "bands": written}
    if place is not None:
        arguments["window"] = place
    pixels = Dataset("read_geotiff", arguments, None, columns, shape)
    return pixels._change("with_column", scaled) if scaled else pixels


def _of_band(band: Band, items: pa.Table) -> dict[str, Any]:
    """The arguments of a band in the plan document, except its name."""
    if not isinstance(band, Band):
        raise TypeError(f"expected a nautilus.Band, not {band!r}")
    if band.image not in items.column_names:
        known = ", ".join(items.column_names)
        raise ValueError(f"the items have no column {band.image}; their columns are {known}")
    addresses = items[band.image]
    if not (pa.types.is_string(addresses.type) or pa.types.is_large_string(addresses.type)):
        raise ValueError(f"the column {band.image} is {addresses.type}; it must hold addresses")
    if addresses.null_count:
        raise ValueError(f"{addresses.null_count} items have no address in {band.image}")
    sample = operator.index(band.sample)
    # A header has 16 bits for the number of samples.
    if not 1 <= sample < 2**16:
        raise ValueError(f"there is no sample {sample}; they are counted from 1")
    missing = {} if band.missing is None else {"missing": literal(band.missing)}
    return {"image": band.image, "sample": sample} | missing


def raster(array: Any, *, missing: int | None = None) -> _native.Raster:
    """Labels for ``Dataset.select``, from an array of integers with two dimensions.

    ``array`` is a numpy array or anything else with the buffer protocol, of any integer type but uint64; another type
    raises ``TypeError``. It must be stored row by row, or ``ValueError`` is raised; ``numpy.ascontiguousarray`` makes such
    an array from a slice. ``missing`` is the label of the cells that belong to no group. Those that a numpy masked array
    masks, such as what rasterio returns for ``read(1, masked=True)``, belong to none either.

    The labels are turned into runs of equal ones at once and the array is not kept, so pass it without a name of your
    own if its memory is to be free during the run.
    """
    # numpy is no dependency, but whoever passes one of its arrays has imported it.
    numpy = sys.modules.get("numpy")
    if numpy is not None and isinstance(array, numpy.ndarray) and array.dtype.kind in "iu":
        if isinstance(array, numpy.ma.MaskedArray):
            array, missing = _without_mask(numpy, array, missing)
        if not array.dtype.isnative:
            # The engine compares the size of the integers and not the order of their bytes.
            array = array.astype(array.dtype.newbyteorder("="), order="C")
    elif _is_big_endian(array):
        raise ValueError(
            "raster: the integers are stored with the highest byte first; pass numpy.asarray(array)"
        )
    return _native.raster(array, missing=missing)


def _without_mask(numpy: Any, array: Any, missing: int | None) -> tuple[Any, int | None]:
    """The labels as a plain array, and the label that now stands in the cells that were masked."""
    if not numpy.ma.is_masked(array):
        return array.data, missing
    limits = numpy.iinfo(array.dtype)
    if missing is not None and limits.min <= missing <= limits.max:
        return array.filled(missing), missing
    # What is stored under the mask can also be a label of a cell that is not masked, so another one is needed.
    seen = array.compressed()
    low, high = (int(seen.min()), int(seen.max())) if seen.size else (0, 0)
    if high < limits.max:
        return array.filled(high + 1), high + 1
    if low > limits.min:
        return array.filled(low - 1), low - 1
    return array.astype("int64").filled(low - 1), low - 1


def _is_big_endian(array: Any) -> bool:
    """Whether these are integers whose bytes the engine would take in the wrong order."""
    try:
        order, kind = memoryview(array).format[:1], memoryview(array).format[1:]
    except (TypeError, ValueError):
        return False  # It is no array, which the engine says better.
    return order in (">", "!") and kind in tuple("hilqHILQ")


def run(
    outputs: Sequence[Output],
    *,
    threads: int | None = None,
    memory: int | str | None = None,
    telemetry: TelemetryConfig | None = None,
    registry: RecorderRegistry | None = None,
    daemons: list[tuple[str, int]] | None = None,
) -> RunResult:
    """Compute all outputs in one run and return its result when they are complete.

    The outputs share one scan, so all must come from the same input: from one ``Dataset``, or from calls of
    ``read_parquet`` or ``read_zarr`` with equal arguments. Two calls of ``read_geotiff`` are two inputs, even with one
    source, because an ``ImageSource`` makes a new table of items for each.

    ``threads`` is the number of threads that compute in this process; one per core if left out. ``memory`` is a limit
    on the whole of this process, in bytes or as text such as ``"2GB"``; half of the machine's memory if left out.

    ``daemons`` divides the run among this process and worker daemons, which ``nautilus worker`` starts: a list of the
    ``(host, port)`` that each listens on. The plan goes to them with the tables and rasters in it, and every process
    reads its part of the input itself. So each must find the inputs under the paths and URLs that the plan names, and
    a relative path is a file in the working folder of each. Only this process writes the outputs. A daemon keeps the
    threads and the memory limit that it was started with. The connections are protected by the secret in
    ``NAUTILUS_CLUSTER_SECRET`` and by the certificates in ``NAUTILUS_CLUSTER_TLS_CERT``, ``_KEY`` and ``_CA``, if they
    are set; the daemons must have the same settings.

    An error or Ctrl-C ends the run in every process, and then there is no output. The end of a run is the exception,
    when the outputs are made visible one after the other: Ctrl-C raises after all of them are there, and an error
    leaves those that are. What goes wrong in a daemon raises here as the exception that it would be in this process,
    with the name of the worker in front of its message.

    The result has the report about the run as ``.telemetry``, and so has the exception of a run that failed.
    ``telemetry`` says how much is recorded; see ``TelemetryConfig``. With ``registry`` another thread can ask for the
    report while the run is under way.

    Raises:
        TypeError: An argument is of the wrong kind.
        ValueError: The plan is wrong, such as a column that the files do not have; an output exists already; a file
            is damaged; a sum or a count does not fit its type; ``daemons`` is empty; or a daemon has another secret,
            or finds inputs of another layout than this process.
        NotImplementedError: The engine cannot do this yet, outputs from different inputs included.
        MemoryError: The plan cannot stay inside ``memory``, or the part of a daemon inside the limit of that daemon.
            Raised before any data is read, with a list of what it needs.
        OSError: A file or an address cannot be read or written, or a daemon does not answer.
        nautilus.cluster.WorkerCrashed: A daemon, or the connection to it, was lost during the run; a daemon did not
            answer in time; or a daemon is busy: it takes part in one run at a time. It is a ``RuntimeError``.
        nautilus.security.secret.SecretError: ``NAUTILUS_CLUSTER_SECRET`` cannot be read or is too short. It is a
            ``RuntimeError``.
    """
    document, constants = _plan(outputs)
    limit = _bytes(memory)
    roster, secret, tls = _cluster(daemons)
    config = telemetry or DEFAULT_CONFIG
    registry = registry or RecorderRegistry()
    recorder = registry._begin(config, document, threads=threads, memory=limit, daemons=roster)
    try:
        tables = _native.run(document, constants, threads, limit, recorder, roster, secret, tls)
    except BaseException as error:
        report = registry.report()
        try:
            error.telemetry = report  # type: ignore[attr-defined]
        except AttributeError:
            pass
        raise
    report = registry.report()
    return RunResult([pa.table(table) for table in tables if table is not None], report)


async def run_async(
    outputs: Sequence[Output],
    *,
    threads: int | None = None,
    memory: int | str | None = None,
    telemetry: TelemetryConfig | None = None,
    registry: RecorderRegistry | None = None,
    daemons: list[tuple[str, int]] | None = None,
) -> RunResult:
    """:func:`run` on a thread of its own, so that the event loop stays free. Takes and raises the same.

    Cancelling the task that waits for it ends the run, as Ctrl-C does with ``run``, and waits until it has ended. The
    ``registry`` cannot be used for another run after that.
    """
    # Here, because a program without an event loop need not load it.
    import asyncio

    registry = registry or RecorderRegistry()
    running = asyncio.create_task(
        asyncio.to_thread(
            run,
            outputs,
            threads=threads,
            memory=memory,
            telemetry=telemetry,
            registry=registry,
            daemons=daemons,
        )
    )
    try:
        # Not `await running`: a cancellation would pass on to it, and it would seem to be over while its thread
        # computes on.
        await asyncio.wait({running})
    except asyncio.CancelledError:
        registry.cancel()
        await asyncio.wait({running})
        running.exception()  # Or asyncio would log that nobody looked at it.
        raise
    return running.result()


def explain(
    outputs: Sequence[Output],
    *,
    threads: int | None = None,
    memory: int | str | None = None,
    daemons: list[tuple[str, int]] | None = None,
) -> str:
    """What the engine would do for ``run`` with the same arguments, as text for a person to read.

    It names what is read, the stages, how each key is found and its state held, and the memory that this needs. It
    reads headers but no data and writes nothing, so for a plan that you ``collect`` any path will do:
    ``explain([totals.write_parquet("any")])``. A ``memory`` that is too small is no error here. Otherwise a plan that
    cannot run raises what ``run`` raises.

    With ``daemons`` the text also names the processes and the part of the input that each would read. The daemons are
    asked for their threads and their memory limits, so they must be running; they read nothing and start nothing.
    """
    document, constants = _plan(outputs)
    return _native.explain(document, constants, threads, _bytes(memory), *_cluster(daemons))


def plan(outputs: Sequence[Output]) -> dict[str, Any]:
    """The plan that ``run`` hands to the engine, as data for a program to inspect, store or compare. Opens no file.

    ``nodes`` holds the verbs in order, each with its arguments and the place of its input in the list, and ``outputs``
    what is written or collected. ``drop``, ``rename`` and ``with_column`` appear as the ``select`` that they are for the
    engine. The items of images and a raster appear as a number, so plans that differ only in their contents are equal.
    """
    document: dict[str, Any] = json.loads(_plan(outputs)[0])
    return document


def _plan(outputs: Sequence[Output]) -> tuple[str, list[pa.Table | _native.Raster]]:
    """The document, and the constants that it names by their place in the list."""
    nodes: list[dict[str, Any]] = []
    # Every Dataset in the DAG stays alive via `outputs` for the duration of `_plan`, so `id()` is unique and preserves
    # identity-based node sharing (two separate `read_geotiff` calls remain distinct source nodes).
    numbers: dict[int, int] = {}
    constants: list[pa.Table | _native.Raster] = []
    #: The columns that the verbs after a node of `_change` use, in the order in which they were found.
    used: dict[int, dict[str, None]] = {}
    #: Nodes of `_change` whose downstream output keeps all unspecified existing columns (e.g. ungrouped Parquet/Zarr).
    keep_all: set[int] = set()

    def number(dataset: Dataset) -> int:
        key = id(dataset)
        if key not in numbers:
            before = {} if dataset._input is None else {"input": number(dataset._input)}
            verb, arguments = dataset._verb, dataset._arguments
            if "changes" in arguments:
                verb, arguments = "select", _as_select(
                    arguments["changes"], used.get(key, {}), keep_existing=key in keep_all
                )
                if not any(arguments.values()):
                    # Such as a `drop` before nothing but a raster is used. The document has no empty `select`.
                    numbers[key] = before["input"]
                    return before["input"]
            nodes.append({verb: before | dict(arguments)})
            numbers[key] = len(nodes) - 1
        return numbers[key]

    def place(constant: object) -> int:
        if not isinstance(constant, pa.Table | _native.Raster):
            raise TypeError(f"unsupported plan constant: {type(constant).__name__}")
        for at, known in enumerate(constants):
            if known is constant:
                return at
        constants.append(constant)
        return len(constants) - 1

    if not outputs:
        raise ValueError("a run needs at least one output")
    for output in outputs:
        if not isinstance(output, Output):
            raise TypeError(
                f"an output is what write_parquet and write_zarr return, not {output!r}"
            )
        _find_used(output.dataset, used, keep_all)
    written = [{"input": number(output.dataset), "sink": output.sink} for output in outputs]
    document = {"version": _VERSION, "nodes": nodes, "outputs": written}
    # `json` calls `place` for whatever it does not know, and only constants are left.
    return json.dumps(document, default=place), constants


def _find_used(dataset: Dataset, used: dict[int, dict[str, None]], keep_all: set[int]) -> None:
    """Adds to ``used`` which columns of each node of ``_change`` up to ``dataset`` the verbs after it take."""
    names: dict[str, None] = dict.fromkeys(dataset._columns or ())
    open_ended = dataset._columns is None
    node: Dataset | None = dataset
    # From the last verb to the first, as `nautilus_engine::names::used` does.
    while node is not None:
        arguments = node._arguments
        if "changes" in arguments:
            if open_ended:
                keep_all.add(id(node))
            used.setdefault(id(node), {}).update(names)
            changes = arguments["changes"]
            names = {name: None for name in names if name not in changes}
            taken = [value.document for value in changes.values() if isinstance(value, Expr)]
        elif node._verb == "group_by":
            open_ended = False
            names = dict.fromkeys(arguments["keys"])
            taken = [call["value"] for call in arguments["aggregates"] if "value" in call]
        elif node._verb == "select":
            open_ended = False
            names, taken = {}, [column["value"] for column in arguments["columns"]]
        else:
            taken = [arguments["condition"]] if node._verb == "filter" else []
        for document in taken:
            names.update(dict.fromkeys(columns_of(document)))
        node = node._input


def _as_select(
    changes: Mapping[str, Expr | _native.Raster | None],
    used: Mapping[str, None],
    *,
    keep_existing: bool = False,
) -> dict[str, Any]:
    """The arguments of the ``select`` that does what ``changes`` say, for verbs that take the columns ``used``.

    It has every computed column, also one that no verb uses, because the planner is to find what is wrong with it.
    """
    items = changes.items()
    computed = [{"name": n, "value": v.document} for n, v in items if isinstance(v, Expr)]
    rasters = [{"name": n, "constant": v} for n, v in items if isinstance(v, _native.Raster)]
    if keep_existing:
        dropped = [n for n, v in items if v is None]
        return (
            {"columns": computed, "keep_existing": True}
            | ({"rasters": rasters} if rasters else {})
            | ({"drop": dropped} if dropped else {})
        )
    kept = [{"name": name, "value": {"column": name}} for name in used if name not in changes]
    return {"columns": kept + computed} | ({"rasters": rasters} if rasters else {})


@contextmanager
def _naming(verb: str | None) -> Iterator[None]:
    """Puts the verb, or the column that it was computing, in front of the message of an error."""
    try:
        yield
    except (TypeError, ValueError) as error:
        if verb is not None:
            error.args = (f"{verb}: {error}",)
        raise


def _must_be_names(names: Sequence[object]) -> None:
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"expected the name of a column, not {name!r}")


def _refuse_twice(names: Sequence[str]) -> None:
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise ValueError(f"there are two columns {name}")
        seen.add(name)


def _type_name(type: pa.DataType) -> str:
    """An Arrow type as ``nautilus._expr.VALUE_TYPES`` names it, or by its own name if no cell can have it."""
    return {"float": "float32", "double": "float64"}.get(str(type), str(type))


def _cluster(
    daemons: Sequence[object] | None,
) -> tuple[list[tuple[str, int]] | None, bytes | None, tuple[str, str, str] | None]:
    """What the engine needs to reach ``daemons``: the roster, the cluster secret and the certificate files.

    All three are ``None`` for a run on this process alone, for which no setting is read.
    """
    if daemons is None:
        return None, None, None
    if not daemons:
        raise ValueError("daemons roster is empty")
    roster: list[tuple[str, int]] = []
    for daemon in daemons:
        # A list counts as a pair, because that is what a roster read from JSON holds. A bool is no port.
        if not (
            isinstance(daemon, tuple | list)
            and len(daemon) == 2
            and isinstance(daemon[0], str)
            and type(daemon[1]) is int
        ):
            raise TypeError(f"daemons: expected pairs such as ('worker-0', 9000), not {daemon!r}")
        host, port = daemon
        if not 0 < port < 65536:
            raise ValueError(f"daemons: {port} is no port; a port is between 1 and 65535")
        if (host, port) in roster:
            # A daemon serves one caller at a time, so it would close the second connection of this run.
            raise ValueError(f"daemons: {host}:{port} is there twice")
        roster.append((host, port))
    # Here, because a run on one process is not to load what reads the settings of a cluster.
    from nautilus.security import cluster_secret, tls_from_env

    return roster, cluster_secret(), tls_from_env()


def _bytes(memory: int | str | None, name: str = "memory") -> int | None:
    """A size in bytes. ``name`` is that of the argument, for the message."""
    if memory is None:
        return None
    if isinstance(memory, bool):
        raise TypeError(f"{name} must be bytes or text such as '2GB', not {memory!r}")
    if isinstance(memory, int):
        if memory < 0:
            raise ValueError(f"{name} must not be negative, got {memory}")
        return memory
    if not isinstance(memory, str):
        raise TypeError(f"{name} must be bytes or text such as '2GB' or '512MiB', not {memory!r}")
    for unit, size in _UNITS.items():
        if memory.endswith(unit):
            try:
                value = float(memory.removesuffix(unit))
            except ValueError:
                break
            if not math.isfinite(value) or value < 0:
                break
            return int(value * size)
    raise ValueError(f"{name} must be bytes or text such as '2GB' or '512MiB', not {memory!r}")
