"""A digest of the rows a run returned, for checking that two runs computed the same answer.

A run that returns the right number of wrong values passes a check of its row counts. :func:`value_digest` hashes the
values. The rows are sorted first, because a run promises no order of its rows, so the digest does not depend on it.

What makes two cells equal, which must not change without recording every stored digest again:

* Null, NaN and every number are distinct. All NaNs are equal, and ``-0.0`` equals ``0.0``.
* The column names, their order and their types count, except that encodings of one type are equal: a dictionary, and
  the ``large_`` and ``_view`` forms of strings and binary. ``int32`` and ``int64`` are different types.

**Floats need a second comparison.** The last bits of a float sum depend on the order of addition, which can differ
between two runs of one job as soon as two threads compute, and no hash can be tolerant. So a digest also carries what
:meth:`ValueDigest.close_to` needs: a hash of everything except finite float values, and for each column a sum of its
floats, each multiplied by a weight that depends on the place of its row. The weights make a value that moved to
another row change the sum. The rows are sorted by their other columns before their floats, so that rounding does not
move a row whose other columns tell it apart.

numpy is no dependency of nautilus, so this computes with ``pyarrow.compute``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from nautilus._result import RunResult

#: Part of the hashed content, so a change to the rules above cannot match a digest made under old ones.
_VERSION = 1

#: Relative tolerance of :meth:`ValueDigest.close_to`: far above the rounding that reordering a float64
#: sum causes, and small enough that one wrong value in a million rows of similar size is still seen.
DEFAULT_REL_TOL = 1e-12

#: The fraction of its multiples never repeats, and those of neighbouring rows lie far apart.
_GOLDEN = 0.6180339887498949

type Rows = pa.Table | RunResult | Iterable[pa.RecordBatch]


@dataclass(frozen=True)
class ValueDigest:
    """The digest of one run's rows. ``==`` means the same rows, bit for bit; :meth:`close_to` allows
    float rounding. ``str()`` is the exact digest."""

    exact: str
    rows: int = field(compare=False)
    #: The names and types of the columns, such as ``key: int64; total: double``.
    schema: str = field(compare=False)
    #: The digest with every finite float left out.
    float_free: str = field(compare=False)
    #: ``column -> (weighted sum, the same sum of absolute values)`` for the columns of floats.
    float_sums: dict[str, tuple[float, float]] = field(compare=False)

    def __str__(self) -> str:
        return self.exact

    def differences(self, other: ValueDigest, *, rel_tol: float = 0.0) -> list[str]:
        """What separates these rows from ``other``, in words; empty when they match. ``rel_tol`` is
        the allowed difference in a column's float sum as a fraction of that column's magnitude, and
        ``0`` requires every float to be identical."""
        if self.exact == other.exact:
            return []
        found = []
        if self.rows != other.rows:
            found.append(f"row count: {self.rows} != {other.rows}")
        if self.schema != other.schema:
            found.append(f"schema: {self.schema!r} != {other.schema!r}")
        if not found and self.float_free != other.float_free:
            found.append("a value that is not a finite float differs (or a null, NaN or infinity)")
        for name in sorted(self.float_sums.keys() | other.float_sums.keys()):
            a, a_abs = self.float_sums.get(name, (0.0, 0.0))
            b, b_abs = other.float_sums.get(name, (0.0, 0.0))
            # An overflowed sum compares equal to itself while proving nothing, so it never matches.
            if not math.isfinite(a_abs + b_abs) or abs(a - b) > rel_tol * max(a_abs, b_abs):
                found.append(f"float column {name!r}: weighted sum {a!r} != {b!r}")
        if not found and rel_tol == 0:
            found.append("float values differ by less than their weighted sums can show")
        return found

    def close_to(self, other: ValueDigest, *, rel_tol: float = DEFAULT_REL_TOL) -> bool:
        """Whether the rows are equal except for float rounding. It is weaker than ``==``: it misses
        an error smaller than ``rel_tol`` of its whole column, and floats exchanged between rows whose
        other cells are all equal. ``float32`` results need a larger ``rel_tol``."""
        return not self.differences(other, rel_tol=rel_tol)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-ready form that :meth:`from_dict` reads back without loss."""
        return {
            "exact": self.exact,
            "rows": self.rows,
            "schema": self.schema,
            "float_free": self.float_free,
            "float_sums": {k: list(v) for k, v in self.float_sums.items()},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ValueDigest:
        return cls(
            exact=str(d["exact"]),
            rows=int(d["rows"]),
            schema=str(d["schema"]),
            float_free=str(d["float_free"]),
            float_sums={str(k): (float(v[0]), float(v[1])) for k, v in d["float_sums"].items()},
        )


def value_digest(rows: Rows) -> ValueDigest:
    """Digest the rows of a table, of a :class:`~nautilus.RunResult`, or of a list of batches with one schema.

    What a run wrote to a file it does not return, so read the file and digest that. Raises
    ``pyarrow.ArrowNotImplementedError`` for a column of lists or structs, which no run returns.
    """
    table = _table(rows)
    count = table.num_rows
    names = table.schema.names
    plain: list[pa.Array] = []  # what the exact and the float-free digest both hash
    floats: list[tuple[str, pa.Array]] = []
    for name, column in zip(names, table.columns, strict=True):
        if pa.types.is_floating(column.type):
            kind, values = _floating(column)
            plain.append(kind)
            floats.append((name, values))
        else:
            plain += _present_and_value(column)

    arrays = plain + [values for _, values in floats]
    if arrays and count:
        keys = {str(at): array for at, array in enumerate(arrays)}
        order = pc.sort_indices(pa.table(keys), sort_keys=[(key, "ascending") for key in keys])
        arrays = [array.take(order) for array in arrays]
    schema = "; ".join(f"{f.name}: {_logical_type(f.type)}" for f in table.schema)
    float_free = hashlib.sha256(json.dumps([_VERSION, schema, count]).encode())
    for array in arrays[: len(plain)]:
        _update(float_free, array)
    exact = float_free.copy()
    sums = {}
    ordered = arrays[len(plain) :]
    for (name, _), values in zip(floats, ordered, strict=True):
        _update(exact, values)
        sums[name] = _weighted_sums(values)
    return ValueDigest(exact.hexdigest(), count, schema, float_free.hexdigest(), sums)


def _table(rows: Rows) -> pa.Table:
    if isinstance(rows, RunResult):
        return rows.to_table()
    if isinstance(rows, pa.Table):
        return rows
    batches = list(rows)
    return pa.Table.from_batches(batches) if batches else pa.table({})


def _logical_type(t: pa.DataType) -> str:
    """The type's name with every encoding of one type mapped to a single spelling."""
    if pa.types.is_dictionary(t):
        return _logical_type(t.value_type)
    if pa.types.is_large_string(t) or pa.types.is_string_view(t):
        return "string"
    if pa.types.is_large_binary(t) or pa.types.is_binary_view(t):
        return "binary"
    return str(t)


def _one_array(column: pa.ChunkedArray) -> pa.Array:
    return pa.concat_arrays(column.chunks) if column.num_chunks else pa.array([], column.type)


def _floating(column: pa.ChunkedArray) -> tuple[pa.Array, pa.Array]:
    """What kind of value each cell holds, and the finite values, with 0 for the others."""
    values = _one_array(column.cast(pa.float64()))
    kinds = pc.case_when(
        pc.make_struct(
            pc.is_null(values),
            pc.fill_null(pc.is_nan(values), False),
            pc.fill_null(pc.equal(values, math.inf), False),
            pc.fill_null(pc.equal(values, -math.inf), False),
        ),
        *(pa.scalar(kind, pa.uint8()) for kind in (1, 2, 3, 4, 0)),
    )
    finite = pc.if_else(pc.equal(kinds, 0), values, 0.0)
    return kinds, pc.add(finite, 0.0)  # the addition turns -0.0 into 0.0


def _present_and_value(column: pa.ChunkedArray) -> list[pa.Array]:
    """Whether each cell is there, and its value in the widest type of its kind, with 0 or no text for a null."""
    t = column.type.value_type if pa.types.is_dictionary(column.type) else column.type
    wide: pa.DataType
    nothing: int | bytes | str
    if pa.types.is_boolean(t) or pa.types.is_unsigned_integer(t):
        wide, nothing = pa.uint64(), 0
    elif pa.types.is_integer(t):
        wide, nothing = pa.int64(), 0
    elif _logical_type(t) == "binary" or pa.types.is_fixed_size_binary(t):
        wide, nothing = pa.large_binary(), b""
    else:
        # Times and decimals as text, which tells all of their values apart.
        wide, nothing = pa.large_string(), ""
    present = pc.is_valid(column).cast(pa.uint8())
    values = pc.fill_null(column.cast(t).cast(wide), pa.scalar(nothing, wide))
    return [_one_array(present), _one_array(values)]


def _update(digest: hashlib._Hash, array: pa.Array) -> None:
    """Hash the values of an array without nulls."""
    if len(array) == 0:
        return
    if pa.types.is_large_string(array.type) or pa.types.is_large_binary(array.type):
        lengths = pc.binary_length(array)
        _update(digest, lengths)
        # The bytes of all values stand one after the other; without the lengths, "a" "b" would be "ab" "".
        _, offsets, data = array.buffers()
        first = int.from_bytes(
            offsets[array.offset * 8 : array.offset * 8 + 8].to_pybytes(), "little"
        )
        if data is not None:
            digest.update(data.slice(first, pc.sum(lengths).as_py()))
        return
    width = array.type.bit_width // 8
    digest.update(array.buffers()[1].slice(array.offset * width, len(array) * width))


def _weighted_sums(values: pa.Array) -> tuple[float, float]:
    if len(values) == 0:
        return 0.0, 0.0
    turns = pc.multiply(pa.arange(0, len(values)).cast(pa.float64()), _GOLDEN)
    weighted = pc.multiply(values, pc.add(pc.subtract(turns, pc.floor(turns)), 1.0))  # in [1, 2)
    return pc.sum(weighted).as_py(), pc.sum(pc.abs(weighted)).as_py()
