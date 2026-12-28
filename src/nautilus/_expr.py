# Owner: package 2 (Python API and binding).
"""Expressions: a value per cell, or an aggregate over a group, as the plan document writes them.

An expression holds its part of the document (``nautilus_core::plan::Expr``) and nothing else, so it knows neither the
dataset it will be used on nor its own type. A verb that takes an expression calls ``type_of``, which finds what is
wrong with it as far as the types of the columns are known. The planner checks the same rules again with the types that
only the files have. A rule that is stricter here than there would refuse a computation that can run, so what is not
known here is ``None`` and passes.
"""

from __future__ import annotations

import dataclasses
import math
import numbers
from collections.abc import Callable, Iterable, Iterator
from typing import Any, Literal, NoReturn

type Number = bool | int | float
type Document = dict[str, Any]
Function = Literal["sum", "count", "min", "max", "mean"]

_INTEGERS = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")
_FLOATS = ("float32", "float64")
#: What a cell can hold, named as in numpy (``nautilus_core::ValueType``).
VALUE_TYPES = ("bool", *_INTEGERS, *_FLOATS)
_ARITHMETIC = ("add", "subtract", "multiply", "divide")


@dataclasses.dataclass(frozen=True, eq=False)
class Expr:
    """A value per cell. ``col`` makes one; operators and methods make others from it.

    ``+ - * /``, the comparisons, ``&``, ``|`` and ``~`` compute what numpy computes cell by cell, with these rules:

    - Two operands must have the same type. Nothing is converted unless ``cast`` says so. A number takes the type of
      the other operand, so ``col("a") * 0.5`` needs ``a`` to be a float. Only a comparison takes any number.
    - ``/`` of integers gives float64. The other operations on integers wrap around where the type ends.
    - A missing operand gives a missing result, except that ``&`` and ``|`` are decided by one operand where they can
      be: false ``&`` missing is false. NaN is a value like any other.

    Write ``&``, ``|`` and ``~`` and not ``and``, ``or`` and ``not``, with each comparison in parentheses. There are no
    other operators or functions, not even ``-a``, ``a ** 2`` and ``abs(a)``; write ``0 - a`` and ``a * a``.
    """

    document: Document

    # numpy would otherwise make an array of expressions from `numpy.float32(1) - expression`.
    __array_ufunc__ = None

    def __add__(self, other: Expr | Number) -> Expr:
        return _binary("add", self, other)

    def __radd__(self, other: Number) -> Expr:
        return _binary("add", other, self)

    def __sub__(self, other: Expr | Number) -> Expr:
        return _binary("subtract", self, other)

    def __rsub__(self, other: Number) -> Expr:
        return _binary("subtract", other, self)

    def __mul__(self, other: Expr | Number) -> Expr:
        return _binary("multiply", self, other)

    def __rmul__(self, other: Number) -> Expr:
        return _binary("multiply", other, self)

    def __truediv__(self, other: Expr | Number) -> Expr:
        return _binary("divide", self, other)

    def __rtruediv__(self, other: Number) -> Expr:
        return _binary("divide", other, self)

    def __eq__(self, other: Expr | Number) -> Expr:  # type: ignore[override]
        return _binary("equal", self, other)

    def __ne__(self, other: Expr | Number) -> Expr:  # type: ignore[override]
        return _binary("not_equal", self, other)

    def __lt__(self, other: Expr | Number) -> Expr:
        return _binary("less", self, other)

    def __le__(self, other: Expr | Number) -> Expr:
        return _binary("less_equal", self, other)

    def __gt__(self, other: Expr | Number) -> Expr:
        return _binary("greater", self, other)

    def __ge__(self, other: Expr | Number) -> Expr:
        return _binary("greater_equal", self, other)

    def __and__(self, other: Expr | bool) -> Expr:
        return _binary("and", self, other)

    def __rand__(self, other: bool) -> Expr:
        return _binary("and", other, self)

    def __or__(self, other: Expr | bool) -> Expr:
        return _binary("or", self, other)

    def __ror__(self, other: bool) -> Expr:
        return _binary("or", other, self)

    def __invert__(self) -> Expr:
        return Expr({"not": self.document})

    def __bool__(self) -> NoReturn:
        # Python asks for it in `a and b`, `not a` and `0 < a < 5`, and would drop one side without a word.
        raise TypeError(
            "an expression has no truth value before the run; write &, | and ~ in place of and, or and not, and"
            " (0 < a) & (a < 5) in place of 0 < a < 5"
        )

    def is_in(self, values: Iterable[Number]) -> Expr:
        """Whether the value is one of these numbers; missing if the value is."""
        return Expr(
            {"is_in": {"value": self.document, "values": [literal(value) for value in values]}}
        )

    def cast(self, type: str) -> Expr:
        """The value in another type, named as in numpy: ``"float32"``.

        It converts as ``numpy.ndarray.astype``, so a value that does not fit is no error.
        """
        return Expr({"cast": {"value": self.document, "to": _value_type(type)}})

    def sum(self) -> Aggregate:
        """The sum of the values that are not missing.

        It is int64 for integers, uint64 for unsigned ones and bools, and float64 for floats. A sum that does not fit is
        an error.
        """
        return Aggregate("sum", self)

    def count(self) -> Aggregate:
        """The number of values that are not missing, as int64. ``nautilus.count()`` counts rows."""
        return Aggregate("count", self)

    def min(self) -> Aggregate:
        """The smallest value that is not missing; NaN if there is one, as in numpy."""
        return Aggregate("min", self)

    def max(self) -> Aggregate:
        """The largest value that is not missing; NaN if there is one, as in numpy."""
        return Aggregate("max", self)

    def mean(self) -> Aggregate:
        """The mean of the values that are not missing, as float64."""
        return Aggregate("mean", self)


@dataclasses.dataclass(frozen=True, eq=False)
class Aggregate:
    """A value per group, for ``Grouped.agg``. ``count`` and the methods of ``Expr`` make one."""

    function: Function
    #: ``None`` only for a count of rows.
    value: Expr | None
    type: str | None = None

    def cast(self, type: str) -> Aggregate:
        """The aggregate in another type, named as in numpy: ``"uint16"``.

        A count keeps its state in this type, so a narrow one saves memory. Every other aggregate is converted when it
        is finished, which cuts off fractions. A result that does not fit is an error.
        """
        return dataclasses.replace(self, type=_value_type(type))

    @property
    def document(self) -> Document:
        """``nautilus_core::plan::AggregateCall`` without the name."""
        document: Document = {"function": self.function}
        if self.value is not None:
            document["value"] = self.value.document
        if self.type is not None:
            document["cast"] = self.type
        return document


def col(name: str) -> Expr:
    """The column of this name.

    An expression computes with columns that have a value per cell: those of a Parquet file, the arrays of a Zarr group
    and the bands of images. A dimension, a coordinate such as ``latitude``, a raster, and a column of the table that
    ``read_cog`` was given can only be keys of ``group_by``. In ``select``, ``new=col("old")`` renames them too; any other
    use raises ``ValueError`` for a raster, and for the others ``NotImplementedError`` when the plan is run.
    """
    if not isinstance(name, str):
        raise TypeError(f"col takes the name of a column, not {name!r}")
    return Expr({"column": name})


def count() -> Aggregate:
    """The number of rows of a group, as int64. Rows in which other columns are missing count too."""
    return Aggregate("count", None)


def type_of(document: Document, column: Callable[[str], str | None]) -> str | None:
    """The type of an expression, or ``None`` if a column's type that decides it is not known yet.

    ``column`` gives the type of a column by its name and raises if there is none. Raises ``ValueError`` for operands
    that do not go together.
    """
    [(kind, part)] = document.items()
    if kind == "column":
        found = column(part)
        if found is not None and found not in VALUE_TYPES:
            raise ValueError(f"{part} is {found}; an expression computes with numbers and bools")
        return found
    if kind == "cast":
        type_of(part["value"], column)
        return str(part["to"])
    if kind == "not":
        _must_be_bool("~", type_of(part, column))
        return "bool"
    if kind == "is_in":
        type_of(part["value"], column)
        return "bool"
    if kind == "binary":
        return _type_of_binary(part, column)
    raise AssertionError(f"no expression has the form {kind}")


def columns_of(document: Document) -> Iterator[str]:
    """The names of the columns that an expression reads, as often as it does."""
    [(kind, part)] = document.items()
    if kind == "column":
        yield part
    elif kind in ("cast", "is_in"):
        yield from columns_of(part["value"])
    elif kind == "not":
        yield from columns_of(part)
    elif kind == "binary":
        yield from columns_of(part["left"])
        yield from columns_of(part["right"])


def _type_of_binary(part: Document, column: Callable[[str], str | None]) -> str | None:
    op, sides = part["op"], (part["left"], part["right"])
    # One side is always an expression: `col` is the only beginning.
    literals = [side["literal"] for side in sides if "literal" in side]
    types = [type_of(side, column) for side in sides if "literal" not in side]
    known = [found for found in types if found is not None]
    if op in ("and", "or"):
        for found in (*known, *("bool" if isinstance(n, bool) else "a number" for n in literals)):
            _must_be_bool("&" if op == "and" else "|", found)
        return "bool"
    if len(set(known)) > 1:
        raise ValueError(f"{op} of {known[0]} and {known[1]}; cast one of them")
    if not known:
        return "bool" if op not in _ARITHMETIC else None
    [found] = set(known)
    for value in literals:
        if isinstance(value, bool) != (found == "bool"):
            raise ValueError(f"{op} of {found} and {value}")
        if op in ("add", "subtract", "multiply") and not _holds(found, value):
            raise ValueError(f"{op} of {found} and {value}, which {found} cannot hold; cast first")
    if op not in _ARITHMETIC:
        return "bool"
    if found == "bool":
        raise ValueError(f"{op} of bool; cast it to a type of numbers")
    return "float64" if op == "divide" and found in _INTEGERS else found


def type_of_aggregate(aggregate: Aggregate, column: Callable[[str], str | None]) -> str | None:
    """The type of an aggregate's result, as ``type_of``."""
    value = None if aggregate.value is None else type_of(aggregate.value.document, column)
    if aggregate.type is not None:
        return aggregate.type
    if aggregate.function == "count":
        return "int64"
    if aggregate.function == "mean":
        return "float64"
    if aggregate.function == "sum" and value is not None:
        if value in _FLOATS:
            return "float64"
        return "uint64" if value == "bool" or value.startswith("uint") else "int64"
    return value


def is_float(type: str | None) -> bool:
    """Whether it is known to be a float."""
    return type in _FLOATS


def literal(value: object) -> Number | str:
    """A number as the document holds it: integers of 64 bits, and floats that JSON does not have as text."""
    if isinstance(value, bool):
        return value
    if isinstance(value, numbers.Integral):
        if not -(2**63) <= int(value) < 2**63:
            raise ValueError(f"{value} does not fit into int64")
        return int(value)
    if isinstance(value, numbers.Real):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if float(value) > 0 else "-Infinity"
        return float(value)
    raise TypeError(f"expected a number or a bool, not {value!r}")


def _binary(op: str, left: Expr | Number, right: Expr | Number) -> Expr:
    sides = [
        side.document if isinstance(side, Expr) else {"literal": literal(side)}
        for side in (left, right)
    ]
    return Expr({"binary": {"op": op, "left": sides[0], "right": sides[1]}})


def _value_type(name: str) -> str:
    if name not in VALUE_TYPES:
        raise ValueError(f"cast: there is no type {name!r}; the types are {', '.join(VALUE_TYPES)}")
    return name


def _must_be_bool(operator: str, found: str | None) -> None:
    if found not in (None, "bool"):
        raise ValueError(f"{operator} of {found}; it takes bools")


def _holds(type: str, value: Number | str) -> bool:
    if type not in _INTEGERS:
        return True
    bits = int(type.removeprefix("u").removeprefix("int"))
    low, high = (0, 2**bits) if type.startswith("u") else (-(2 ** (bits - 1)), 2 ** (bits - 1))
    return isinstance(value, int) and low <= value < high
