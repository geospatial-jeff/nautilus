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
    _value_type,
    columns_of,
    count,
    is_float,
    literal,
    type_of,
    type_of_aggregate,
)
from nautilus._result import RunResult
from nautilus._sources import Band, ImageSource
from nautilus._virtual import (
    extract_virtual_manifest,
    is_virtual_zarr_source,
    merge_storage_configs,
    normalize_storage_options,
    normalize_virtual_containers,
)
from nautilus.telemetry import DEFAULT_CONFIG, RecorderRegistry, TelemetryConfig

_VERSION = 2
_UNITS = {"KB": 10**3, "MB": 10**6, "GB": 10**9, "KiB": 2**10, "MiB": 2**20, "GiB": 2**30}
type DaemonSpec = str | tuple[str, int]
type PathLike = str | os.PathLike[str]


@dataclasses.dataclass(frozen=True)
class Window:
    """Pixel crop rectangle ``(row, column, height, width)``, zero-indexed from the top-left of the finest band."""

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
    """Immutable lazy dataset over Parquet, Zarr v3, or GeoTIFF.

    Created by ``read_parquet``, ``read_zarr``, or ``read_geotiff`` (do not construct directly). Combinators return a
    new ``Dataset`` without opening files; terminals (``collect``, ``run``, ``nt.run``, ``nt.explain``) plan and
    execute it.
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
        """Keep rows where boolean expression ``condition`` is ``True`` (drops ``False`` and null)."""
        with _naming("filter"):
            if not isinstance(condition, Expr):
                raise TypeError(f"expected an expression such as col('a') > 0, not {condition!r}")
            found = type_of(condition.document, self._type_in_expression)
            if found not in (None, "bool"):
                raise ValueError(f"the condition is {found}; it must be a bool")
        return self._then("filter", {"condition": condition.document}, self._columns)

    def select(self, *names: str, **columns: Expr | _native.Raster) -> Dataset:
        """Project existing columns in ``names`` and/or add computed columns via ``name=expr`` or ``name=nt.raster(...)``.

        A label raster from ``nt.raster`` must match the read window shape (or the last two Zarr dimensions) and can
        only be used as a ``group_by`` key.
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
        """Drop the listed columns and retain all others."""
        with _naming("drop"):
            if not names:
                raise ValueError("expected at least one column")
            _must_be_names(names)
            for name in names:
                self._column(name)
            return self._change("drop", dict.fromkeys(names))

    def rename(self, mapping: Mapping[str, str]) -> Dataset:
        """Rename columns using an ``{old: new}`` mapping, retaining all others."""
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
        """Add or replace column ``name`` with an expression or ``nt.raster``, retaining all other columns."""
        with _naming("with_column"):
            _must_be_names([name])
            return self._change("with_column", {name: value})

    def with_columns(self, **columns: Expr | _native.Raster) -> Dataset:
        """Add or replace one or more columns via ``name=expr`` (or ``name=nt.raster(...)``), keeping all others."""
        with _naming("with_columns"):
            if not columns:
                raise ValueError("expected at least one column, as name=expr")
            _must_be_names([*columns])
            return self._change("with_columns", columns)

    def count_by(self, key_col: str, count_col: str = "count") -> Dataset:
        """Count rows per distinct value of ``key_col`` (shorthand for ``group_by(key_col).agg(...)``)."""
        with _naming("count_by"):
            return self.group_by(key_col).agg(**{count_col: count()})

    def group_by(self, *keys: str, drop_nulls: bool = True) -> Grouped:
        """Group rows by zero or more key columns or dimensions, followed by ``.agg(...)``.

        Pass no keys (``group_by().agg(...)``) for a global aggregation. When ``drop_nulls=True`` (default), rows with
        a null key are excluded; when ``False``, nulls form their own group.

        Supports integers (≤ 65,536 span uses a flat array; wider spans use a flat open-addressed hash table),
        booleans, strings (``Utf8``/``LargeUtf8``), dates/timestamps (``Date32``/``Date64``/``Timestamp``), rasters,
        Zarr coordinates, ``ImageSource.items()`` columns, and composite multi-column keys.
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
        """Create a Parquet ``Output`` (local path or ``s3://bucket/key.parquet``). Path must not already exist."""
        return Output(self, {"write_parquet": {"path": os.fspath(path)}})

    def write_zarr(
        self,
        path: str | os.PathLike[str],
        *,
        shard_shape: Sequence[int] | None = None,
    ) -> Output:
        """Create a Zarr v3 ``Output`` (local path or ``s3://bucket/prefix.zarr``). Path must not already exist.

        Preserves 1-D coordinate arrays, CF/GeoZarr CRS and affine transform attributes, and inline consolidated
        metadata. Pass ``shard_shape`` (positive multiples of chunk sizes) to enable Zarr v3 ``sharding_indexed``
        shards with CRC32C indices. For unsharded, block-aligned ``s3://`` outputs in distributed runs, every worker
        uploads finished chunks directly to S3 while the coordinator commits metadata last.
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
        """Create a Cloud-Optimized GeoTIFF ``Output`` (local path or ``s3://bucket/key.tif``). Path must not exist.

        Writes Deflate-compressed planar tiles with a front-loaded IFD, preserving CRS (EPSG) and window-adjusted
        affine geotransform tags when available. All bands must share one numeric dtype.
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
        daemons: Sequence[DaemonSpec] | None = None,
    ) -> RunResult:
        """Execute the dataset and return a ``RunResult`` containing both rows and ``.telemetry``. See :func:`run`."""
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
        daemons: Sequence[DaemonSpec] | None = None,
    ) -> pa.Table:
        """Execute the dataset and return rows as a ``pyarrow.Table`` (unordered).

        Supports both grouped and ungrouped tabular datasets; per-pixel array outputs require ``write_zarr`` or
        ``write_geotiff``. Use :meth:`run` to also retrieve the ``RunReport`` telemetry.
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
        daemons: Sequence[DaemonSpec] | None = None,
    ) -> RunResult:
        """Async variant of :meth:`run`. See :func:`run_async`."""
        return await run_async(
            [Output(self, "collect")],
            threads=threads,
            memory=memory,
            telemetry=telemetry,
            registry=registry,
            daemons=daemons,
        )

    def explain(
        self,
        *,
        threads: int | None = None,
        memory: int | str | None = None,
        daemons: Sequence[DaemonSpec] | None = None,
    ) -> str:
        """Return the physical plan and memory estimate for collecting this dataset without reading data."""
        return explain([Output(self, "collect")], threads=threads, memory=memory, daemons=daemons)

    def _then(
        self, verb: str, arguments: dict[str, Any], columns: Mapping[str, _Column] | None
    ) -> Dataset:
        return Dataset(verb, arguments, self, columns, self._shape, self._changed)

    def _change(self, verb: str, changes: Mapping[str, Expr | _native.Raster | None]) -> Dataset:
        """The same columns but for ``changes``, where ``None`` takes one away."""
        found: dict[str, _Column | None] = {}
        for name, value in changes.items():
            with _naming(name if verb in ("with_column", "with_columns") else None):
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
    """Grouped dataset returned by ``Dataset.group_by``; call ``.agg(...)`` to specify reductions."""

    input: Dataset
    keys: tuple[str, ...]
    drop_nulls: bool = True

    def agg(self, **aggregates: Aggregate) -> Dataset:
        """Compute one output column per named aggregate (e.g. ``agg(total=col("value").sum())``).

        The returned ``Dataset`` supports post-aggregation ``filter`` (``HAVING``), ``select``, ``collect``, and
        writers.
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
    """Paired ``Dataset`` and writer sink returned by ``write_parquet``, ``write_zarr``, or ``write_geotiff``."""

    dataset: Dataset
    sink: str | dict[str, Any]

    def run(
        self,
        *,
        threads: int | None = None,
        memory: int | str | None = None,
        telemetry: TelemetryConfig | None = None,
        registry: RecorderRegistry | None = None,
        daemons: Sequence[DaemonSpec] | None = None,
    ) -> RunResult:
        """Execute this output and return its :class:`RunResult`."""
        return run(
            [self],
            threads=threads,
            memory=memory,
            telemetry=telemetry,
            registry=registry,
            daemons=daemons,
        )

    async def run_async(
        self,
        *,
        threads: int | None = None,
        memory: int | str | None = None,
        telemetry: TelemetryConfig | None = None,
        registry: RecorderRegistry | None = None,
        daemons: Sequence[DaemonSpec] | None = None,
    ) -> RunResult:
        """Async variant of :meth:`run`."""
        return await run_async(
            [self],
            threads=threads,
            memory=memory,
            telemetry=telemetry,
            registry=registry,
            daemons=daemons,
        )

    def explain(
        self,
        *,
        threads: int | None = None,
        memory: int | str | None = None,
        daemons: Sequence[DaemonSpec] | None = None,
    ) -> str:
        """Return the physical plan and memory estimate for this output without reading data."""
        return explain([self], threads=threads, memory=memory, daemons=daemons)


def read_parquet(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
) -> Dataset:
    """Read one or more Parquet files, directories (incl. Hive partitions), globs, or path lists on local disk or S3.

    Differing file schemas are unioned by column name with nulls for missing optional columns; conflicting types raise
    ``NotImplementedError``. Supports numeric, boolean, string (``Utf8``/``LargeUtf8``), ``Date32``/``Date64``, and
    ``Timestamp`` columns (uncompressed, Snappy, or Zstd).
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


def read_zarr(
    source: PathLike | Any,
    *,
    missing: Number | None = None,
    storage_options: Mapping[str, Any] | None = None,
) -> Dataset:
    """Read a Zarr v3 group, Kerchunk Parquet store, or VirtualiZarr ``ManifestStore`` / virtual ``xarray.Dataset``.

    Supports full Zarr v3 codec chains via ``zarrs`` (``zstd``, ``gzip``, ``blosc``, ``sharding_indexed``,
    ``transpose``, ``crc32c``, ``numcodecs.zlib``, ``numcodecs.shuffle``, ``numcodecs.fletcher32``,
    ``numcodecs.bitround``, little- and big-endian ``bytes``) over local disk, HTTP(S), or ``s3://``.

    ``source`` can be:

    - **A Zarr v3 group path or URI** (local directory, ``s3://...``, or ``https://...``).
    - **A Kerchunk Parquet reference directory** (created by ``vds.vz.to_kerchunk(path, format="parquet")``),
      auto-detected from ``.zmetadata`` + ``refs.*.parq`` partitions.
    - **An in-memory VirtualiZarr ``ManifestStore``** or **virtual ``xarray.Dataset``** containing
      ``ManifestArray`` objects (no HDF5/NetCDF C libraries required).

    Args:
        source: Path/URI to a Zarr v3 group or Kerchunk Parquet directory, or a VirtualiZarr
            ``ManifestStore`` / virtual ``xarray.Dataset``.
        missing: Extra sentinel value treated as null alongside ``_FillValue`` and ``missing_value`` attributes
            (``fill_value`` is treated as an ordinary value).
        storage_options: Explicit per-bucket S3 configuration (never silently falls back from 403 to anonymous).
            Either a flat mapping ``{"region": "us-east-1", "anonymous": True, "endpoint": ...}`` when ``source``
            is an ``s3://`` URI, or a per-bucket mapping
            ``{"noaa-goes16": {"region": "us-east-1", "anonymous": True}}`` (bucket names or ``s3://`` prefixes).
    """
    with _naming("read_zarr"):
        missing_lit = None
        if missing is not None:
            with _naming("missing"):
                missing_lit = literal(missing)

        if isinstance(source, str | os.PathLike):
            resolved = os.fspath(source)
            storage = normalize_storage_options(storage_options, default_uri=resolved)
            arguments: dict[str, Any] = {"path": resolved}
            if missing_lit is not None:
                arguments["missing"] = missing_lit
            if storage:
                arguments["storage"] = storage
            return Dataset("read_zarr", arguments)

        if is_virtual_zarr_source(source):
            label, metadata_json, manifest_table, registry_storage = extract_virtual_manifest(
                source
            )
            explicit_storage = normalize_storage_options(storage_options, default_uri=None)
            storage = merge_storage_configs(registry_storage, explicit_storage)
            arguments = {
                "label": label,
                "metadata": metadata_json,
                "manifest": manifest_table,
            }
            if missing_lit is not None:
                arguments["missing"] = missing_lit
            if storage:
                arguments["storage"] = storage
            return Dataset("read_virtual_zarr", arguments)

        raise TypeError(
            "expected a path/URI to a Zarr v3 or Kerchunk Parquet store, or a VirtualiZarr "
            f"ManifestStore / virtual Dataset, not {source!r}"
        )


def read_icechunk(
    path: PathLike,
    *,
    branch: str | None = None,
    tag: str | None = None,
    snapshot: str | None = None,
    group: str = "/",
    virtual_chunk_containers: Sequence[str] | Mapping[str, Mapping[str, Any] | None] | None = None,
    missing: Number | None = None,
    storage_options: Mapping[str, Any] | None = None,
) -> Dataset:
    """Read an Icechunk repository (Spec V1 or V2) over local disk, HTTP(S), or ``s3://``.

    Reads Icechunk snapshots, manifests, native chunks, inline chunks, and authorized virtual chunks directly
    through Nautilus's streaming I/O engine without external HDF5/NetCDF libraries.

    Args:
        path: Repository root path or URI (local directory, ``s3://...``, or ``https://...``).
        branch: Optional branch name to open (defaults to ``"main"`` when ``branch``, ``tag``, and
            ``snapshot`` are all omitted). Mutually exclusive with ``tag`` and ``snapshot``.
        tag: Optional immutable tag name to open. Mutually exclusive with ``branch`` and ``snapshot``.
        snapshot: Optional explicit snapshot ID to open. Mutually exclusive with ``branch`` and ``tag``.
        group: Group path inside the Icechunk repository (default ``"/"``).
        virtual_chunk_containers: Authorized virtual chunk URL prefixes (safe-by-default: omitted means virtual
            chunk references are refused). Pass either a sequence of URL prefixes (e.g.
            ``["s3://noaa-goes16/"]``) or a mapping of prefix to per-container options such as
            ``{"s3://noaa-goes16/": {"region": "us-east-1", "anonymous": True}}`` (optional ``"name"`` sets the
            V2 relative container key for ``vcc://<name>/...`` references).
        missing: Extra sentinel value treated as null alongside ``_FillValue`` and ``missing_value`` attributes.
        storage_options: Explicit S3 configuration for the repository bucket (flat dict when ``path`` is
            ``s3://``) or per-bucket mapping ``{"bucket": {"region": ..., "anonymous": True, "endpoint": ...}}``.
    """
    with _naming("read_icechunk"):
        if not isinstance(path, str | os.PathLike):
            raise TypeError(f"expected a path or URI, not {path!r}")
        resolved = os.fspath(path)

        specified = [
            name
            for name, val in (("branch", branch), ("tag", tag), ("snapshot", snapshot))
            if val is not None
        ]
        if len(specified) > 1:
            raise ValueError(
                f"specify at most one of branch, tag, or snapshot (got {', '.join(specified)})"
            )
        for ref_name, ref_val in (("branch", branch), ("tag", tag), ("snapshot", snapshot)):
            if ref_val is not None and (not isinstance(ref_val, str) or not ref_val):
                raise ValueError(f"{ref_name} must be a non-empty string, not {ref_val!r}")
        if not isinstance(group, str) or not group:
            raise ValueError(f"group must be a non-empty string, not {group!r}")

        containers, container_storage = normalize_virtual_containers(virtual_chunk_containers)
        explicit_storage = normalize_storage_options(storage_options, default_uri=resolved)
        storage = merge_storage_configs(container_storage, explicit_storage)

        arguments: dict[str, Any] = {"path": resolved}
        if group != "/":
            arguments["group"] = group
        if branch is not None:
            arguments["branch"] = branch
        if tag is not None:
            arguments["tag"] = tag
        if snapshot is not None:
            arguments["snapshot"] = snapshot
        if containers:
            arguments["virtual_containers"] = containers
        if missing is not None:
            with _naming("missing"):
                arguments["missing"] = literal(missing)
        if storage:
            arguments["storage"] = storage
        return Dataset("read_icechunk", arguments)


def read_geotiff(
    source: PathLike | Sequence[PathLike] | Mapping[str, Any] | pa.Table | ImageSource,
    *,
    bands: Mapping[str, int | str | Band] | Sequence[str] | None = None,
    window: Window | None = None,
    missing: Number | None = None,
    scale: float = 1.0,
    offset: float = 0.0,
    dtype: str | None = None,
) -> Dataset:
    """Read a GeoTIFF or stack of spatially aligned GeoTIFFs over local disk, HTTP(S), or ``s3://``.

    ``source`` can be:

    - **A single file path/URI:** ``read_geotiff("scene.tif", bands=["red", "green", "blue"])`` (or omit ``bands``
      for a single-band ``"value"`` column; pass ``bands={"red": 1, "nir": 4}`` for explicit 1-based band indices).
    - **A sequence of aligned paths/URIs:** ``read_geotiff(["may.tif", "june.tif"], bands={"red": 1, "green": 2})``.
      Exposes a ``"path"`` column identifying each input file alongside the band columns.
    - **A band-to-path(s) mapping:** ``read_geotiff({"red": "B04.tif", "nir": "B08.tif"}, missing=0, dtype="float32")``
      (values may be single paths or equal-length sequences of paths for multi-scene stacks).
    - **A scene table (``pyarrow.Table`` or column dict) with ``bands=``:**
      ``read_geotiff(scenes, bands=["red", "nir"])`` or ``bands={"red": "B4", "nir": nt.Band("B5", missing=0)}``.
      Non-image columns (such as ``month`` or ``week``) become scene metadata columns.
    - **An ``ImageSource`` object** implementing ``items()`` and ``bands()``.

    Args:
        source: GeoTIFF path(s), band mapping, scene table, or ``ImageSource``.
        bands: Band mapping or list of band names (not valid with ``ImageSource``).
        window: Optional pixel crop ``Window(row, column, height, width)`` on the finest band's grid (default reads
            the full extent). Coarser bands are upsampled by pixel repetition.
        missing: Optional sentinel value treated as null across bands (in addition to file nodata tags).
        scale: Multiplicative scale applied to stored pixels as ``stored * scale + offset``.
        offset: Additive offset applied alongside ``scale``.
        dtype: Optional NumPy-named dtype (e.g. ``"float32"``) to cast band pixels to on read.
    """
    items, band_map = _resolve_geotiff_source(
        source, bands=bands, missing=missing, scale=scale, offset=offset, dtype=dtype
    )
    with _naming("read_geotiff"):
        if not isinstance(items, pa.Table):
            raise TypeError(f"items() returned no pyarrow.Table but {items!r}")
        if not isinstance(band_map, Mapping):
            raise TypeError(f"bands() returned no mapping of names to bands but {band_map!r}")
        if items.num_rows == 0:
            raise ValueError("there are no items")
        if not band_map:
            raise ValueError("there are no bands")
        _must_be_names([*band_map])
        _refuse_twice(items.column_names)
        default_dtype = _value_type(dtype) if dtype is not None else None
        written, scaled = [], {}
        for name, band in band_map.items():
            with _naming(name):
                written.append({"name": name} | _of_band(band, items))
                target_dtype = _value_type(band.dtype) if band.dtype is not None else default_dtype
                if (band.scale, band.offset) != (1, 0):
                    calc_type = (
                        target_dtype if target_dtype in ("float32", "float64") else "float32"
                    )
                    stored = Expr({"column": name}).cast(calc_type)
                    expr = stored * band.scale + band.offset
                    if target_dtype is not None and target_dtype != calc_type:
                        expr = expr.cast(target_dtype)
                    scaled[name] = expr
                elif target_dtype is not None:
                    scaled[name] = Expr({"column": name}).cast(target_dtype)
        images = {band.image for band in band_map.values()}
        of_items = [name for name in items.column_names if name not in images]
        _refuse_twice([*of_items, *band_map, "y", "x"])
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
    columns |= {name: _Column() for name in band_map}
    columns |= {name: _Column(dimension=at) for at, name in enumerate(("y", "x"))}
    arguments: dict[str, Any] = {"items": items, "bands": written}
    if place is not None:
        arguments["window"] = place
    pixels = Dataset("read_geotiff", arguments, None, columns, shape)
    return pixels._change("with_column", scaled) if scaled else pixels


def _resolve_geotiff_source(
    source: PathLike | Sequence[PathLike] | Mapping[str, Any] | pa.Table | ImageSource,
    *,
    bands: Mapping[str, int | str | Band] | Sequence[str] | None,
    missing: Number | None,
    scale: float,
    offset: float,
    dtype: str | None,
) -> tuple[Any, Any]:
    """Normalize any supported ``read_geotiff`` input into ``(items_table, bands_mapping)``."""
    if isinstance(source, ImageSource):
        with _naming("read_geotiff"):
            if bands is not None:
                raise TypeError("cannot pass bands= together with an ImageSource")
            if missing is not None or (scale, offset) != (1.0, 0.0):
                raise TypeError(
                    "missing, scale, and offset belong on Band when using an ImageSource"
                )
        # Keep user code outside `_naming` so exceptions from user methods stay unaltered.
        return source.items(), source.bands()

    with _naming("read_geotiff"):
        if isinstance(source, str | os.PathLike):
            paths = [os.fspath(source)]
            band_map = _file_bands(
                bands, image="__image__", missing=missing, scale=scale, offset=offset, dtype=dtype
            )
            return pa.table({"__image__": paths}), band_map

        if isinstance(source, Sequence) and not isinstance(source, bytes | bytearray):
            if not source:
                raise ValueError("there are no items")
            paths = []
            for entry in source:
                if not isinstance(entry, str | os.PathLike):
                    raise TypeError(f"expected a path or URI in the sequence, not {entry!r}")
                paths.append(os.fspath(entry))
            band_map = _file_bands(
                bands, image="__image__", missing=missing, scale=scale, offset=offset, dtype=dtype
            )
            columns: dict[str, Any] = {"__image__": paths}
            if "path" not in band_map:
                columns = {"path": paths, "__image__": paths}
            return pa.table(columns), band_map

        if isinstance(source, pa.Table) or (isinstance(source, Mapping) and bands is not None):
            if isinstance(source, Mapping):
                if not source:
                    raise ValueError("there are no items")
                table = pa.table(dict(source))
            else:
                table = source
            if bands is None:
                raise ValueError(
                    "pass bands= when reading from a table (for example bands=['red', 'nir'])"
                )
            band_map = _table_bands(bands, missing=missing, scale=scale, offset=offset, dtype=dtype)
            return table, band_map

        if isinstance(source, Mapping):
            if not source:
                raise ValueError("there are no bands")
            _must_be_names([*source])
            normalized: dict[str, list[str]] = {}
            length: int | None = None
            for name, raw in source.items():
                with _naming(name):
                    if isinstance(raw, str | os.PathLike):
                        entry_paths = [os.fspath(raw)]
                    elif isinstance(raw, Sequence) and not isinstance(raw, bytes | bytearray):
                        entry_paths = []
                        for item in raw:
                            if not isinstance(item, str | os.PathLike):
                                raise TypeError(f"expected a path or URI, not {item!r}")
                            entry_paths.append(os.fspath(item))
                    else:
                        raise TypeError(f"expected a path or sequence of paths, not {raw!r}")
                    if not entry_paths:
                        raise ValueError("there are no items")
                    if length is None:
                        length = len(entry_paths)
                    elif len(entry_paths) != length:
                        raise ValueError(
                            f"band has {len(entry_paths)} paths, expected {length} to match other bands"
                        )
                    normalized[name] = entry_paths
            band_map = {
                name: Band(name, missing=missing, scale=scale, offset=offset, dtype=dtype)
                for name in normalized
            }
            return pa.table(normalized), band_map

        raise TypeError(
            "expected a path, sequence of paths, band mapping, pyarrow.Table, or ImageSource, "
            f"not {source!r}"
        )


def _file_bands(
    bands: Mapping[str, int | str | Band] | Sequence[str] | None,
    *,
    image: str,
    missing: Number | None,
    scale: float,
    offset: float,
    dtype: str | None,
) -> dict[str, Band]:
    """Resolve ``bands=`` for single-file or multi-file GeoTIFF paths."""
    if bands is None:
        return {
            "value": Band(image, sample=1, missing=missing, scale=scale, offset=offset, dtype=dtype)
        }
    if isinstance(bands, str | bytes):
        raise TypeError(f"bands: expected a mapping or sequence of band names, not {bands!r}")
    if isinstance(bands, Sequence):
        if not bands:
            raise ValueError("there are no bands")
        _must_be_names(bands)
        _refuse_twice(list(bands))
        return {
            name: Band(image, sample=i, missing=missing, scale=scale, offset=offset, dtype=dtype)
            for i, name in enumerate(bands, 1)
        }
    if isinstance(bands, Mapping):
        if not bands:
            raise ValueError("there are no bands")
        _must_be_names([*bands])
        resolved: dict[str, Band] = {}
        for name, spec in bands.items():
            with _naming(name):
                if isinstance(spec, Band):
                    resolved[name] = (
                        dataclasses.replace(spec, dtype=dtype)
                        if spec.dtype is None and dtype is not None
                        else spec
                    )
                elif type(spec) is int:
                    resolved[name] = Band(
                        image, sample=spec, missing=missing, scale=scale, offset=offset, dtype=dtype
                    )
                else:
                    raise TypeError(
                        f"expected a 1-based band index (int) or nautilus.Band, not {spec!r}"
                    )
        return resolved
    raise TypeError(f"bands: expected a mapping or sequence of band names, not {bands!r}")


def _table_bands(
    bands: Mapping[str, int | str | Band] | Sequence[str],
    *,
    missing: Number | None,
    scale: float,
    offset: float,
    dtype: str | None,
) -> dict[str, Band]:
    """Resolve ``bands=`` for a scene table (``pyarrow.Table`` or column dict)."""
    if isinstance(bands, str | bytes):
        raise TypeError(f"bands: expected a mapping or sequence of column names, not {bands!r}")
    if isinstance(bands, Sequence):
        if not bands:
            raise ValueError("there are no bands")
        _must_be_names(bands)
        _refuse_twice(list(bands))
        return {
            name: Band(name, missing=missing, scale=scale, offset=offset, dtype=dtype)
            for name in bands
        }
    if isinstance(bands, Mapping):
        if not bands:
            raise ValueError("there are no bands")
        _must_be_names([*bands])
        resolved: dict[str, Band] = {}
        for name, spec in bands.items():
            with _naming(name):
                if isinstance(spec, Band):
                    resolved[name] = (
                        dataclasses.replace(spec, dtype=dtype)
                        if spec.dtype is None and dtype is not None
                        else spec
                    )
                elif isinstance(spec, str):
                    resolved[name] = Band(
                        spec, missing=missing, scale=scale, offset=offset, dtype=dtype
                    )
                else:
                    raise TypeError(
                        f"expected a table column name (str) or nautilus.Band, not {spec!r}"
                    )
        return resolved
    raise TypeError(f"bands: expected a mapping or sequence of column names, not {bands!r}")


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
    """Build a run-length-encoded 2-D integer label raster for zonal ``group_by`` via ``select`` / ``with_column``.

    Accepts any C-contiguous 2-D integer buffer except ``uint64`` (including NumPy masked arrays). Cells equal to
    ``missing`` or masked are treated as null keys.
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
    outputs: Output | Sequence[Output],
    *,
    threads: int | None = None,
    memory: int | str | None = None,
    telemetry: TelemetryConfig | None = None,
    registry: RecorderRegistry | None = None,
    daemons: Sequence[DaemonSpec] | None = None,
) -> RunResult:
    """Execute one or more outputs sharing the same input in a single pass and return a ``RunResult``.

    Args:
        outputs: Single ``Output`` or sequence of ``Output`` targets to compute in one shared scan.
        threads: Coordinator compute threads (defaults to CPU count).
        memory: Process memory budget in bytes or size string such as ``"2GB"`` (defaults to 50% of host/cgroup RAM).
        telemetry: Optional ``TelemetryConfig`` controlling metric/event verbosity.
        registry: Optional ``RecorderRegistry`` for live mid-run telemetry inspection or cancellation.
        daemons: Optional sequence of worker addresses as ``"host:port"`` strings or ``(host, port)`` tuples. Workers
            use their own configured thread/memory limits and upload ``s3://`` Zarr v3 chunks directly to S3 in
            parallel.

    Raises:
        TypeError: Invalid argument type.
        ValueError: Invalid plan, unknown column, existing output path, overflow, empty ``daemons``, or schema/layout
            mismatch across nodes.
        NotImplementedError: Unsupported feature or outputs reading different inputs.
        MemoryError: Plan exceeds the coordinator or worker memory budget (raised before reading data).
        OSError: Storage I/O failure or unreachable worker daemon.
        nautilus.cluster.WorkerCrashed: Worker lost, timed out, or busy serving another run.
        nautilus.security.secret.SecretError: Missing, unreadable, or too-short ``NAUTILUS_CLUSTER_SECRET``.
    """
    document, constants = _plan(_normalize_outputs(outputs))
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
    outputs: Output | Sequence[Output],
    *,
    threads: int | None = None,
    memory: int | str | None = None,
    telemetry: TelemetryConfig | None = None,
    registry: RecorderRegistry | None = None,
    daemons: Sequence[DaemonSpec] | None = None,
) -> RunResult:
    """Async wrapper around :func:`run` executing in a worker thread so the event loop stays responsive.

    Cancelling the awaiting task cancels the native run and waits for clean teardown.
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
    outputs: Output | Sequence[Output],
    *,
    threads: int | None = None,
    memory: int | str | None = None,
    daemons: Sequence[DaemonSpec] | None = None,
) -> str:
    """Return the compiled physical plan, split counts, and memory budget as formatted text without reading data.

    Reads file headers/footers only (does not fail if the plan exceeds ``memory``). When ``daemons`` is set, queries
    live workers for their configured thread and memory limits to show per-node split shares.
    """
    document, constants = _plan(_normalize_outputs(outputs))
    return _native.explain(document, constants, threads, _bytes(memory), *_cluster(daemons))


def plan(outputs: Output | Sequence[Output]) -> dict[str, Any]:
    """Return the logical plan document for ``outputs`` as a JSON-compatible dict without opening any files."""
    document: dict[str, Any] = json.loads(_plan(_normalize_outputs(outputs))[0])
    return document


def _normalize_outputs(outputs: Output | Sequence[Output]) -> Sequence[Output]:
    return [outputs] if isinstance(outputs, Output) else outputs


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
    if isinstance(daemons, str | bytes):
        raise TypeError(f"daemons: expected a sequence such as ['worker-0:9000'], not {daemons!r}")
    if not daemons:
        raise ValueError("daemons roster is empty")
    roster: list[tuple[str, int]] = []
    for daemon in daemons:
        if isinstance(daemon, str):
            host, sep, port_str = daemon.rpartition(":")
            if not sep or not host or not port_str:
                raise ValueError(f"daemons: expected 'host:port', not {daemon!r}")
            if host.startswith("[") and host.endswith("]"):
                host = host[1:-1]
            try:
                port = int(port_str)
            except ValueError as exc:
                raise ValueError(f"daemons: invalid port in {daemon!r}") from exc
        elif (
            isinstance(daemon, tuple | list)
            and len(daemon) == 2
            and isinstance(daemon[0], str)
            and type(daemon[1]) is int
        ):
            host, port = daemon
        else:
            raise TypeError(
                "daemons: expected 'host:port' strings or (host, port) pairs such as "
                f"'worker-0:9000', not {daemon!r}"
            )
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
