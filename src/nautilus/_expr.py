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
Function = Literal[
    "sum", "count", "min", "max", "mean", "var", "var_pop", "std", "std_pop", "any", "all"
]

_INTEGERS = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")
_UNSIGNED = ("uint8", "uint16", "uint32", "uint64")
_FLOATS = ("float32", "float64")
#: What a cell can hold, named as in numpy (``nautilus_core::ValueType``).
VALUE_TYPES = ("bool", *_INTEGERS, *_FLOATS)
_ARITHMETIC = ("add", "subtract", "multiply", "divide", "remainder", "power")


@dataclasses.dataclass(frozen=True, eq=False)
class Expr:
    """A value per cell. ``col`` or ``lit`` makes one; operators and methods make others from it.

    ``+ - * / % **``, unary ``-``, ``abs``, ``sqrt``, ``log``, comparisons, ``&``, ``|``, ``~``,
    ``is_null``, ``is_not_null``, ``fill_null``, ``between``, ``is_in``, and ``when(...).then(...).otherwise(...)``
    compute cell by cell with safe numeric promotion (compatible integer and float types promote automatically;
    ``bool`` never auto-promotes to numbers).

    Write ``&``, ``|`` and ``~`` and not ``and``, ``or`` and ``not``, with each comparison in parentheses.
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

    def __mod__(self, other: Expr | Number) -> Expr:
        return _binary("remainder", self, other)

    def __rmod__(self, other: Number) -> Expr:
        return _binary("remainder", other, self)

    def __pow__(self, other: Expr | Number) -> Expr:
        return _binary("power", self, other)

    def __rpow__(self, other: Number) -> Expr:
        return _binary("power", other, self)

    def __neg__(self) -> Expr:
        return _unary("neg", self)

    def __abs__(self) -> Expr:
        return _unary("abs", self)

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

    def abs(self) -> Expr:
        """Absolute value."""
        return _unary("abs", self)

    def sqrt(self) -> Expr:
        """Square root (integers promote to float64)."""
        return _unary("sqrt", self)

    def log(self) -> Expr:
        """Natural logarithm (integers promote to float64)."""
        return _unary("ln", self)

    def is_null(self) -> Expr:
        """Whether each cell is missing (always non-null bool)."""
        return _unary("is_null", self)

    def is_not_null(self) -> Expr:
        """Whether each cell is present (always non-null bool)."""
        return _unary("is_not_null", self)

    def fill_null(self, value: Expr | Number) -> Expr:
        """Replace missing cells with ``value``."""
        return when(self.is_not_null()).then(self).otherwise(value)

    def between(self, low: Expr | Number, high: Expr | Number) -> Expr:
        """Whether ``low <= self <= high`` (inclusive on both ends)."""
        return (self >= low) & (self <= high)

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

    def var(self, *, ddof: int = 1) -> Aggregate:
        """Variance as float64 (``ddof=1`` sample variance by default; ``ddof=0`` for population variance)."""
        if ddof not in (0, 1):
            raise ValueError(f"var: ddof must be 0 or 1, not {ddof}")
        return Aggregate("var" if ddof == 1 else "var_pop", self)

    def std(self, *, ddof: int = 1) -> Aggregate:
        """Standard deviation as float64 (``ddof=1`` sample std by default; ``ddof=0`` for population std)."""
        if ddof not in (0, 1):
            raise ValueError(f"std: ddof must be 0 or 1, not {ddof}")
        return Aggregate("std" if ddof == 1 else "std_pop", self)

    def any(self) -> Aggregate:
        """Logical OR over non-missing booleans."""
        return Aggregate("any", self)

    def all(self) -> Aggregate:
        """Logical AND over non-missing booleans."""
        return Aggregate("all", self)


@dataclasses.dataclass(frozen=True)
class When:
    """Intermediate conditional builder from ``when(condition)``."""

    condition: Expr

    def then(self, value: Expr | Number) -> Then:
        """Value to select where ``condition`` is true (and not missing)."""
        return Then(self.condition, _as_expr(value))


@dataclasses.dataclass(frozen=True)
class Then:
    """Intermediate conditional builder from ``when(condition).then(value)``."""

    condition: Expr
    then_value: Expr

    def otherwise(self, value: Expr | Number) -> Expr:
        """Value to select where ``condition`` is false or missing."""
        return Expr(
            {
                "when": {
                    "condition": self.condition.document,
                    "then": self.then_value.document,
                    "otherwise": _as_expr(value).document,
                }
            }
        )


def when(condition: Expr) -> When:
    """Build a conditional expression: ``when(cond).then(a).otherwise(b)``."""
    if not isinstance(condition, Expr):
        raise TypeError(f"when expects a boolean Expr, not {condition!r}")
    return When(condition)


def lit(value: Number) -> Expr:
    """A constant scalar expression (bool, int, or float)."""
    return Expr({"literal": literal(value)})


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
    """The column of this name."""
    if not isinstance(name, str):
        raise TypeError(f"col takes the name of a column, not {name!r}")
    return Expr({"column": name})


def count() -> Aggregate:
    """The number of rows of a group, as int64. Rows in which other columns are missing count too."""
    return Aggregate("count", None)


def promote(a: str, b: str) -> str | None:
    """Safe common numeric type matching ``nautilus_expr::compile::promote``."""
    if a == b:
        return a
    if a == "bool" or b == "bool":
        return None
    if a in _FLOATS and b not in _FLOATS:
        a, b = b, a
    if b == "float64":
        return "float64"
    if b == "float32":
        if a in ("int8", "int16", "uint8", "uint16"):
            return "float32"
        return "float64"
    signed = ("int8", "int16", "int32", "int64")
    if a in signed and b in signed:
        return signed[max(signed.index(a), signed.index(b))]
    if a in _UNSIGNED and b in _UNSIGNED:
        return _UNSIGNED[max(_UNSIGNED.index(a), _UNSIGNED.index(b))]
    if a in signed and b in _UNSIGNED:
        a, b = b, a
    # a is unsigned, b is signed
    if a == "uint8":
        return "int16" if b in ("int8", "int16") else b
    if a == "uint16":
        return "int32" if b in ("int8", "int16", "int32") else "int64"
    if a == "uint32":
        return "int64"
    return None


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
    if kind == "literal":
        if isinstance(part, bool):
            return "bool"
        return "int64" if isinstance(part, int) else "float64"
    if kind == "cast":
        type_of(part["value"], column)
        return str(part["to"])
    if kind == "unary":
        return _type_of_unary(part, column)
    if kind == "not":
        _must_be_bool("~", type_of(part, column))
        return "bool"
    if kind == "is_in":
        type_of(part["value"], column)
        return "bool"
    if kind == "when":
        return _type_of_when(part, column)
    if kind == "binary":
        return _type_of_binary(part, column)
    raise AssertionError(f"no expression has the form {kind}")


def columns_of(document: Document) -> Iterator[str]:
    """The names of the columns that an expression reads, as often as it does."""
    [(kind, part)] = document.items()
    if kind == "column":
        yield part
    elif kind == "literal":
        return
    elif kind in ("cast", "is_in", "unary"):
        yield from columns_of(part["value"])
    elif kind == "not":
        yield from columns_of(part)
    elif kind == "when":
        yield from columns_of(part["condition"])
        yield from columns_of(part["then"])
        yield from columns_of(part["otherwise"])
    elif kind == "binary":
        yield from columns_of(part["left"])
        yield from columns_of(part["right"])


def _type_of_unary(part: Document, column: Callable[[str], str | None]) -> str | None:
    op = part["op"]
    found = type_of(part["value"], column)
    if op in ("is_null", "is_not_null"):
        return "bool"
    if found is None:
        return None
    if op == "neg":
        if found == "bool" or found in _UNSIGNED:
            raise ValueError(f"neg of {found}; cast to a signed type")
        return found
    if op == "abs":
        if found == "bool":
            raise ValueError("abs of bool; it needs numbers")
        return found
    if op in ("sqrt", "ln"):
        if found == "bool":
            raise ValueError(f"{'sqrt' if op == 'sqrt' else 'log'} of bool; it needs numbers")
        return "float64" if found in _INTEGERS else found
    raise AssertionError(f"unknown unary op {op}")


def _type_of_when(part: Document, column: Callable[[str], str | None]) -> str | None:
    _must_be_bool("when", type_of(part["condition"], column))
    sides = (part["then"], part["otherwise"])
    return _common_branch_type("when", sides, column)


def _common_branch_type(
    op: str, sides: tuple[Document, Document], column: Callable[[str], str | None]
) -> str | None:
    literals = [side["literal"] for side in sides if "literal" in side]
    types = [type_of(side, column) for side in sides if "literal" not in side]
    known = [found for found in types if found is not None]
    if len(known) == 2:
        merged = promote(known[0], known[1])
        if merged is None:
            raise ValueError(f"{op} of {known[0]} and {known[1]}; cast one of them")
        return merged
    if len(known) == 1:
        found = known[0]
        for value in literals:
            if isinstance(value, bool) != (found == "bool"):
                raise ValueError(f"{op} of {found} and {value}")
            if isinstance(value, float) or isinstance(value, str):
                if found in _INTEGERS:
                    return "float64"
            elif found in _INTEGERS and not _holds(found, value):
                raise ValueError(
                    f"{op} of {found} and {value}, which {found} cannot hold; cast first"
                )
        return found
    if len(literals) == 2:
        t0 = (
            "bool"
            if isinstance(literals[0], bool)
            else ("int64" if isinstance(literals[0], int) else "float64")
        )
        t1 = (
            "bool"
            if isinstance(literals[1], bool)
            else ("int64" if isinstance(literals[1], int) else "float64")
        )
        merged = promote(t0, t1)
        if merged is None:
            raise ValueError(f"{op} of {t0} and {t1}; cast one of them")
        return merged
    return None


def _type_of_binary(part: Document, column: Callable[[str], str | None]) -> str | None:
    op, sides = part["op"], (part["left"], part["right"])
    literals = [side["literal"] for side in sides if "literal" in side]
    types = [type_of(side, column) for side in sides if "literal" not in side]
    known = [found for found in types if found is not None]
    if op in ("and", "or"):
        for found in (*known, *("bool" if isinstance(n, bool) else "a number" for n in literals)):
            _must_be_bool("&" if op == "and" else "|", found)
        return "bool"
    if len(known) == 2:
        merged = promote(known[0], known[1])
        if merged is None:
            raise ValueError(f"{op} of {known[0]} and {known[1]}; cast one of them")
        found = merged
    elif len(known) == 1:
        found = known[0]
        for value in literals:
            if isinstance(value, bool) != (found == "bool"):
                raise ValueError(f"{op} of {found} and {value}")
            if op in ("add", "subtract", "multiply", "remainder"):
                if isinstance(value, float) or isinstance(value, str):
                    if found in _INTEGERS:
                        found = "float64"
                elif not _holds(found, value):
                    raise ValueError(
                        f"{op} of {found} and {value}, which {found} cannot hold; cast first"
                    )
    else:
        return "bool" if op not in _ARITHMETIC else None
    if op not in _ARITHMETIC:
        return "bool"
    if found == "bool":
        raise ValueError(f"{op} of bool; cast it to a type of numbers")
    return "float64" if op in ("divide", "power") and found in _INTEGERS else found


def type_of_aggregate(aggregate: Aggregate, column: Callable[[str], str | None]) -> str | None:
    """The type of an aggregate's result, as ``type_of``."""
    value = None if aggregate.value is None else type_of(aggregate.value.document, column)
    if aggregate.function in ("any", "all"):
        if value not in (None, "bool"):
            raise ValueError(f"{aggregate.function} of {value}; it needs a bool")
        return aggregate.type or "bool"
    if aggregate.type is not None:
        return aggregate.type
    if aggregate.function == "count":
        return "int64"
    if aggregate.function in ("mean", "var", "var_pop", "std", "std_pop"):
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


def _as_expr(value: Expr | Number) -> Expr:
    return value if isinstance(value, Expr) else Expr({"literal": literal(value)})


def _unary(op: str, value: Expr) -> Expr:
    return Expr({"unary": {"op": op, "value": value.document}})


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
