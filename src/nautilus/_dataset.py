# Owner: package 2 (Python API and binding).
"""The verbs, and the plan document they build.

A :class:`Dataset` is a node and the nodes before it. :func:`_plan` numbers the nodes of all outputs, and a node that
two outputs use gets one number, which is what makes them share one scan. ``native/nautilus-core/tests/plans/`` has the
documents of the three target jobs.

No verb opens a file. Each checks what can be known without one and begins its message with its own name; the planner
does the same for what only the headers of the files say. So a :class:`Dataset` remembers its columns as far as they
are known, and what it does not know it must not refuse.
"""

from __future__ import annotations

import dataclasses
import json
import operator
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from nautilus import _native
from nautilus._expr import (
    Aggregate,
    Expr,
    Number,
    is_float,
    literal,
    type_of,
    type_of_aggregate,
)
from nautilus._result import RunResult
from nautilus.telemetry import DEFAULT_CONFIG, RecorderRegistry, TelemetryConfig

if TYPE_CHECKING:
    from nautilus.telemetry.report import Sink

_VERSION = 1
_UNITS = {"KB": 10**3, "MB": 10**6, "GB": 10**9, "KiB": 2**10, "MiB": 2**20, "GiB": 2**30}


@dataclasses.dataclass(frozen=True)
class Window:
    """A rectangle of an image, in pixels: its first row and column, and its size."""

    row: int
    column: int
    height: int
    width: int


@dataclasses.dataclass(frozen=True)
class _Column:
    """What is known of a column before any file is opened."""

    #: As :func:`nautilus._expr.type_of` gives it.
    type: str | None = None
    #: The place of a dimension among the dimensions of the source.
    dimension: int | None = None
    #: One value per row of the table that ``read_cog`` was given. Such a column may be a key whatever its type.
    is_constant_in_a_split: bool = False
    raster: _native.Raster | None = None


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class Dataset:
    """A table with one row per cell, described and not computed.

    ``read_parquet``, ``read_zarr`` and ``read_cog`` make one, and every verb returns a new one. A mistake raises
    ``ValueError`` at the verb if it can be seen without opening a file, and otherwise when the plan is run or
    explained, before any data is read.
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

    def __repr__(self) -> str:
        verbs, node = [self._verb], self._input
        while node is not None:
            verbs.append(node._verb)
            node = node._input
        columns = "" if self._columns is None else f": {', '.join(self._columns)}"
        return f"<Dataset {' -> '.join(reversed(verbs))}{columns}>"

    def filter(self, condition: Expr) -> Dataset:
        """Keep the rows for which ``condition`` is true, and drop those for which it is false or missing."""
        with _naming("filter"):
            if not isinstance(condition, Expr):
                raise TypeError(f"expected an expression such as col('a') > 0, not {condition!r}")
            found = type_of(condition.document, self._type_in_expression)
            if found not in (None, "bool"):
                raise ValueError(f"the condition is {found}; it must be a bool")
        return self._then("filter", {"condition": condition.document}, self._columns)

    def select(self, *names: str, **columns: Expr | _native.Raster) -> Dataset:
        """Replace the columns: keep those in ``names`` and add ``columns``, each computed from the old ones.

        A raster from :func:`nautilus.raster` gives every cell the label at its place, so it must have the shape of
        the window. Its column can only be a key of :meth:`group_by`.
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

    def group_by(self, *keys: str) -> Grouped:
        """One row per distinct value of these columns or dimensions. Rows with a missing key are left out."""
        with _naming("group_by"):
            if not keys:
                raise ValueError("expected at least one key")
            for key in keys:
                if not isinstance(key, str):
                    raise TypeError(f"a key is the name of a column, not {key!r}")
                column = self._column(key)
                if is_float(column.type) and not column.is_constant_in_a_split:
                    raise ValueError(f"the key {key} is {column.type}; it must be an integer")
            _refuse_twice(keys)
        return Grouped(self, keys)

    def write_parquet(self, path: str | os.PathLike[str]) -> Output:
        """Write the rows to one Parquet file, which must not exist yet. Nothing happens before :func:`run`."""
        return Output(self, {"write_parquet": {"path": os.fspath(path)}})

    def write_zarr(self, path: str | os.PathLike[str]) -> Output:
        """Write a Zarr group, which must not exist yet, with one array per aggregate. Nothing happens before
        :func:`run`.

        The keys must hold every dimension of the source except the one along which it is read, such as the time of a
        Zarr array. Further keys, as month in ``group_by("month", "y", "x")``, make one more dimension in front, with a
        place per group in rising order. Their values are attributes of the Zarr group: ``{"month": ["2023-05"]}``.
        A missing value is written as NaN, and is an error in an array of integers.
        """
        with _naming("write_zarr"):
            if self._verb != "group_by":
                raise ValueError(
                    f"only the result of group_by can be written, not that of {self._verb}"
                )
            if self._columns is not None and self._shape is not None:
                found = {column.dimension for column in self._columns.values()}
                if missing := set(range(len(self._shape))) - found:
                    keys = ", ".join(self._arguments["keys"])
                    raise ValueError(
                        f"the keys {keys} leave out {len(missing)} of the {len(self._shape)} dimensions of the"
                        " cells; use write_parquet for a table"
                    )
        return Output(self, {"write_zarr": {"path": os.fspath(path)}})

    def run(
        self,
        *,
        threads: int | None = None,
        memory: int | str | None = None,
        telemetry: TelemetryConfig | None = None,
        sink: Sink | None = None,
        registry: RecorderRegistry | None = None,
    ) -> RunResult:
        """Run the plan and return its rows and the report about the run. For the arguments see :func:`run`."""
        return run(
            [Output(self, "collect")],
            threads=threads,
            memory=memory,
            telemetry=telemetry,
            sink=sink,
            registry=registry,
        )

    def collect(
        self,
        *,
        threads: int | None = None,
        memory: int | str | None = None,
        telemetry: TelemetryConfig | None = None,
        sink: Sink | None = None,
        registry: RecorderRegistry | None = None,
    ) -> pa.Table:
        """Run the plan and return its rows. For the arguments see :func:`run`.

        The report goes to ``sink``. :meth:`run` returns it beside the rows.
        """
        result = self.run(
            threads=threads, memory=memory, telemetry=telemetry, sink=sink, registry=registry
        )
        return result.to_table()

    def _then(
        self, verb: str, arguments: dict[str, Any], columns: Mapping[str, _Column] | None
    ) -> Dataset:
        return Dataset(verb, arguments, self, columns, self._shape)

    def _column(self, name: str) -> _Column:
        if self._columns is None:
            return _Column()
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
        """What is known of a column of :meth:`select`."""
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
    """A dataset with the keys to group it by."""

    input: Dataset
    keys: tuple[str, ...]

    def agg(self, **aggregates: Aggregate) -> Dataset:
        """One column per aggregate, beside the keys: ``agg(total=col("value").sum())``."""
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
        return self.input._then("group_by", {"keys": list(self.keys), "aggregates": calls}, columns)


@dataclasses.dataclass(frozen=True, eq=False)
class Output:
    """A dataset and where its rows go, for :func:`run`."""

    dataset: Dataset
    sink: str | dict[str, Any]


def read_parquet(path: str | os.PathLike[str]) -> Dataset:
    """The rows of a Parquet file, or of all ``*.parquet`` files of a directory."""
    return Dataset("read_parquet", {"path": os.fspath(path)})


def read_zarr(path: str | os.PathLike[str], *, missing: Number | None = None) -> Dataset:
    """The cells of a Zarr group: a row per cell of its largest arrays, which must have the same dimensions.

    The columns are those arrays, and the arrays along one of their dimensions, such as the coordinates. A cell is
    missing if it holds the ``_FillValue`` or ``missing_value`` of its array's attributes, or ``missing``, which does
    not apply to coordinates. The ``fill_value`` of a Zarr array is a value and does not mean missing.

    Numbers are used as they are stored. An array of cells that is packed with ``scale_factor`` or ``add_offset`` is
    refused, but times that xarray stores as "days since" some day arrive as those numbers.
    """
    arguments: dict[str, Any] = {"path": os.fspath(path)}
    if missing is not None:
        with _naming("read_zarr"), _naming("missing"):
            arguments["missing"] = literal(missing)
    return Dataset("read_zarr", arguments)


def read_cog(scenes: Any, *, bands: Sequence[str], window: Window, align_to: str) -> Dataset:
    """The pixels of a stack of Cloud-Optimized GeoTIFFs: a row per scene and pixel of ``window``.

    ``scenes`` is a ``pyarrow.Table``, or anything that ``pyarrow.table`` takes, with a row per scene. Its columns
    named in ``bands`` hold the addresses of one image each, a URL or a path, and become columns of pixels. The other
    columns, such as the month of a scene, have one value for all its pixels.

    ``window`` counts pixels of the band ``align_to``. A band of lower resolution is repeated onto that grid; its
    pixels must be a whole number of times as large. The dimensions are ``y`` and ``x``. A pixel is missing where the
    file holds its nodata value.
    """
    with _naming("read_cog"):
        table = scenes if isinstance(scenes, pa.Table) else pa.table(scenes)
        if isinstance(bands, str):
            raise TypeError(f"bands is a list of columns, not {bands!r}")
        if table.num_rows == 0:
            raise ValueError("there are no scenes")
        _refuse_twice([*table.column_names, "y", "x"])
        _refuse_twice(bands)
        for band in bands:
            if band not in table.column_names:
                known = ", ".join(table.column_names)
                raise ValueError(f"bands: there is no column {band}; the columns are {known}")
            addresses = table[band]
            if not (pa.types.is_string(addresses.type) or pa.types.is_large_string(addresses.type)):
                raise ValueError(f"bands: {band} is {addresses.type}; it must hold addresses")
            if addresses.null_count:
                raise ValueError(f"bands: {addresses.null_count} scenes have no address in {band}")
        if align_to not in bands:
            raise ValueError(
                f"align_to: there is no band {align_to}; the bands are {', '.join(bands)}"
            )
        if not isinstance(window, Window):
            raise TypeError(f"window: expected a nautilus.Window, not {window!r}")
        place = {side: operator.index(n) for side, n in dataclasses.asdict(window).items()}
        if min(place["row"], place["column"]) < 0 or min(place["height"], place["width"]) < 1:
            raise ValueError(f"{window} is no part of an image")
    columns = {
        name: _Column() if name in bands else _Column(_type_name(table[name].type), None, True)
        for name in table.column_names
    }
    columns |= {name: _Column(dimension=at) for at, name in enumerate(("y", "x"))}
    arguments = {"items": table, "bands": list(bands), "window": place, "align_to": align_to}
    return Dataset("read_cog", arguments, None, columns, (place["height"], place["width"]))


def run(
    outputs: Sequence[Output],
    *,
    threads: int | None = None,
    memory: int | str | None = None,
    telemetry: TelemetryConfig | None = None,
    sink: Sink | None = None,
    registry: RecorderRegistry | None = None,
) -> RunResult:
    """Compute all outputs in one run and return when they are complete.

    Outputs that begin with the same :class:`Dataset` object share its scan; two calls of ``read_cog`` make two.

    ``threads`` is the number of threads that compute; one per core if left out. ``memory`` is a limit on the whole
    process, in bytes or as text such as ``"2GB"``; half of the machine's memory if left out. A plan that cannot stay
    inside it raises ``MemoryError`` before any data is read.

    An error or Ctrl-C ends the run. Then there is no output, except that Ctrl-C while the outputs are being made
    visible raises after all of them are there.

    The result has the report about the run as ``.telemetry``, and so has the exception of a run that failed.
    ``telemetry`` says how much is recorded; see :class:`~nautilus.TelemetryConfig`. ``sink`` is handed the report of
    every run, also of one that failed. With ``registry`` another thread can ask for the report while the run is under
    way.
    """
    document, constants = _plan(outputs)
    limit = _bytes(memory)
    config = telemetry or DEFAULT_CONFIG
    registry = registry or RecorderRegistry()
    recorder, sampler = registry._begin(config, document, threads=threads, memory=limit)
    try:
        if sampler is not None:
            sampler.start()
        tables = _native.run(document, constants, threads, limit, recorder)
    except BaseException as error:
        if sampler is not None:
            sampler.stop()
        report = registry.report()
        error.telemetry = report  # type: ignore[attr-defined]
        if sink is not None:
            try:
                sink.emit_report(report)
            except Exception as second:
                error.add_note(f"The sink failed as well: {second!r}")
        raise
    if sampler is not None:
        sampler.stop()
    report = registry.report()
    if sink is not None:
        sink.emit_report(report)
    return RunResult([pa.table(table) for table in tables if table is not None], report)


def explain(
    outputs: Sequence[Output], *, threads: int | None = None, memory: int | str | None = None
) -> str:
    """What the engine would do for :func:`run` with the same arguments. Reads headers but no data."""
    return _native.explain(*_plan(outputs), threads, _bytes(memory))


def _plan(outputs: Sequence[Output]) -> tuple[str, list[pa.Table | _native.Raster]]:
    """The document, and the constants that it names by their place in the list."""
    nodes: list[dict[str, Any]] = []
    numbers: dict[int, int] = {}
    constants: list[pa.Table | _native.Raster] = []

    def number(dataset: Dataset) -> int:
        if id(dataset) not in numbers:
            before = {} if dataset._input is None else {"input": number(dataset._input)}
            nodes.append({dataset._verb: before | dict(dataset._arguments)})
            numbers[id(dataset)] = len(nodes) - 1
        return numbers[id(dataset)]

    def place(constant: pa.Table | _native.Raster) -> int:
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
    written = [{"input": number(output.dataset), "sink": output.sink} for output in outputs]
    document = {"version": _VERSION, "nodes": nodes, "outputs": written}
    # `json` calls `place` for whatever it does not know, and only constants are left.
    return json.dumps(document, default=place), constants


@contextmanager
def _naming(verb: str | None) -> Iterator[None]:
    """Puts the verb, or the column that it was computing, in front of the message of an error."""
    try:
        yield
    except (TypeError, ValueError) as error:
        if verb is not None:
            error.args = (f"{verb}: {error}",)
        raise


def _refuse_twice(names: Sequence[str]) -> None:
    for at, name in enumerate(names):
        if name in names[:at]:
            raise ValueError(f"there are two columns {name}")


def _type_name(type: pa.DataType) -> str:
    """An Arrow type as :data:`nautilus._expr.VALUE_TYPES` names it, or by its own name if no cell can have it."""
    return {"float": "float32", "double": "float64"}.get(str(type), str(type))


def _bytes(memory: int | str | None) -> int | None:
    if not isinstance(memory, str):
        return memory
    for unit, size in _UNITS.items():
        if memory.endswith(unit):
            try:
                return int(float(memory.removesuffix(unit)) * size)
            except ValueError:
                break
    raise ValueError(f"memory must be bytes or text such as '2GB' or '512MiB', not {memory!r}")
