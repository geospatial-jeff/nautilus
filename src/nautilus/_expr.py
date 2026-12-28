# Owner: package 2 (Python API and binding).
"""Expressions: a value per cell, or an aggregate over a group, as the plan document writes them.

An expression holds its part of the document (``nautilus_core::plan::Expr``) and nothing else.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Literal

Function = Literal["sum", "count", "min", "max", "mean"]


@dataclasses.dataclass(frozen=True)
class Expr:
    """A value per cell. Made with :func:`col`."""

    document: dict[str, Any]

    def sum(self) -> Aggregate:
        """The sum of the values that are not missing, as float64."""
        return Aggregate("sum", self)

    def count(self) -> Aggregate:
        """The number of values that are not missing, as int64."""
        return Aggregate("count", self)

    def min(self) -> Aggregate:
        """The smallest value that is not missing."""
        return Aggregate("min", self)

    def max(self) -> Aggregate:
        """The largest value that is not missing."""
        return Aggregate("max", self)

    def mean(self) -> Aggregate:
        """The mean of the values that are not missing, as float64."""
        return Aggregate("mean", self)


@dataclasses.dataclass(frozen=True)
class Aggregate:
    """A value per group, for :meth:`nautilus.Grouped.agg`."""

    function: Function
    value: Expr
    type: str | None = None

    def cast(self, type: str) -> Aggregate:
        """The aggregate in another type, named as in numpy: ``"uint16"``. A count keeps its state in this type, so a
        narrow one saves memory; a count that does not fit is an error."""
        return dataclasses.replace(self, type=type)


def col(name: str) -> Expr:
    """The column of this name."""
    return Expr({"column": name})
