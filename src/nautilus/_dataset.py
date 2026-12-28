# Owner: package 2 (Python API and binding).
"""The verbs, and the plan document they build.

A :class:`Dataset` is a node and the nodes before it. :func:`_plan` numbers the nodes of all outputs, and a node that
two outputs use gets one number, which is what makes them share one scan. ``native/nautilus-core/tests/plans/`` has the
documents of the three target jobs.
"""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Sequence
from typing import Any

import pyarrow as pa

from nautilus import _native
from nautilus._expr import Aggregate
from nautilus._report import Report

_VERSION = 1
_UNITS = {"KB": 10**3, "MB": 10**6, "GB": 10**9, "KiB": 2**10, "MiB": 2**20, "GiB": 2**30}


@dataclasses.dataclass(frozen=True, eq=False)
class Dataset:
    """A table with one row per cell, described and not computed."""

    verb: str
    arguments: dict[str, Any]
    input: Dataset | None = None

    def group_by(self, *keys: str) -> Grouped:
        """One row per distinct value of these columns. Rows with a missing key are left out."""
        if not keys:
            raise ValueError("group_by needs at least one key")
        return Grouped(self, keys)

    def write_parquet(self, path: str | os.PathLike[str]) -> Output:
        """Write the rows to one Parquet file, which must not exist yet. Nothing happens before :func:`run`."""
        return Output(self, {"write_parquet": {"path": os.fspath(path)}})

    def collect(self, *, threads: int | None = None, memory: int | str | None = None) -> pa.Table:
        """Run the plan and return its rows. For the arguments see :func:`run`."""
        tables, _ = _run([Output(self, "collect")], threads=threads, memory=memory)
        return tables[0]


@dataclasses.dataclass(frozen=True)
class Grouped:
    """A dataset with the keys to group it by."""

    input: Dataset
    keys: tuple[str, ...]

    def agg(self, **aggregates: Aggregate) -> Dataset:
        """One column per aggregate, beside the keys: ``agg(total=col("value").sum())``."""
        calls = []
        for name, aggregate in aggregates.items():
            if not isinstance(aggregate, Aggregate):
                raise TypeError(f"agg: {name} is not an aggregate such as col('a').sum()")
            call = {"name": name, "function": aggregate.function, "value": aggregate.value.document}
            calls.append(call | ({"cast": aggregate.type} if aggregate.type else {}))
        return Dataset("group_by", {"keys": list(self.keys), "aggregates": calls}, self.input)


@dataclasses.dataclass(frozen=True)
class Output:
    """A dataset and where its rows go."""

    dataset: Dataset
    sink: str | dict[str, Any]


def read_parquet(path: str | os.PathLike[str]) -> Dataset:
    """The rows of a Parquet file, or of all ``*.parquet`` files of a directory."""
    return Dataset("read_parquet", {"path": os.fspath(path)})


def run(
    outputs: Sequence[Output], *, threads: int | None = None, memory: int | str | None = None
) -> Report:
    """Compute all outputs in one run and return when they are complete.

    ``threads`` is the number of threads that compute; one per core if left out. ``memory`` is a limit on the whole
    process, in bytes or as text such as ``"2GB"``; half of the machine's memory if left out. A plan that cannot stay
    inside it raises ``MemoryError`` before anything is read.
    """
    return _run(outputs, threads=threads, memory=memory)[1]


def explain(
    outputs: Sequence[Output], *, threads: int | None = None, memory: int | str | None = None
) -> str:
    """What the engine would do for :func:`run` with the same arguments. Reads headers but no data."""
    return _native.explain(_plan(outputs), [], threads, _bytes(memory))


def _run(
    outputs: Sequence[Output], *, threads: int | None, memory: int | str | None
) -> tuple[list[pa.Table], Report]:
    tables, report = _native.run(_plan(outputs), [], threads, _bytes(memory))
    return [pa.table(table) for table in tables if table is not None], report


def _plan(outputs: Sequence[Output]) -> str:
    nodes: list[dict[str, Any]] = []
    numbers: dict[int, int] = {}

    def number(dataset: Dataset) -> int:
        if id(dataset) not in numbers:
            before = {} if dataset.input is None else {"input": number(dataset.input)}
            nodes.append({dataset.verb: before | dataset.arguments})
            numbers[id(dataset)] = len(nodes) - 1
        return numbers[id(dataset)]

    written = [{"input": number(output.dataset), "sink": output.sink} for output in outputs]
    return json.dumps({"version": _VERSION, "nodes": nodes, "outputs": written})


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
