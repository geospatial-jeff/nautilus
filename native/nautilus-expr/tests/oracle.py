"""Evaluates expressions with numpy and pyarrow, for the test beside this file.

A request is a line of JSON, followed by the bytes of the columns: the values and, if the column has one, the mask. The
answer is a line with the type of each expression, followed by its values as numpy computes them and its mask as pyarrow
does. Where nothing is missing, the values of both must be the same.
"""

import json
import math
import platform
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

ARITHMETIC = {
    "add": (np.add, pc.add),
    "subtract": (np.subtract, pc.subtract),
    "multiply": (np.multiply, pc.multiply),
    "divide": (np.true_divide, pc.divide),
}
COMPARISONS = {
    "equal": (np.equal, pc.equal),
    "not_equal": (np.not_equal, pc.not_equal),
    "less": (np.less, pc.less),
    "less_equal": (np.less_equal, pc.less_equal),
    "greater": (np.greater, pc.greater),
    "greater_equal": (np.greater_equal, pc.greater_equal),
}
LOGIC = {"and": (np.logical_and, pc.and_kleene), "or": (np.logical_or, pc.or_kleene)}
ARM = platform.machine() in ("arm64", "aarch64")


def number(literal):
    return float(literal) if isinstance(literal, str) else literal


def arrow(values, mask):
    return pa.array(values, mask=~mask)


def valid(array):
    return pc.is_valid(array).to_numpy(zero_copy_only=False)


def cast(values, to):
    """What nautilus documents for a cast from a float to an integer; numpy's result wherever numpy defines one."""
    to = np.dtype(to)
    if values.dtype.kind != "f" or to.kind not in "iu":
        return values.astype(to)
    by_way_of = np.dtype("int32") if to.itemsize < 4 else to
    limits = np.iinfo(by_way_of)
    result = [
        (
            0
            if math.isnan(v)
            else limits.min if v <= limits.min else limits.max if v >= limits.max else int(v)
        )
        for v in values.tolist()
    ]
    result = np.array(result, by_way_of).astype(to)
    # In a loop over few values numpy could take another path than in one over many, so both are compared.
    defined = (values > np.iinfo(to).min - 1.0) & (values < np.iinfo(to).max + 1.0)
    everywhere = ARM or defined
    np.testing.assert_array_equal(np.where(everywhere, values.astype(to), result), result)
    return result


def compare(op, left, right):
    """`left op right`; one of them may be a number."""
    by_numpy, by_arrow = COMPARISONS[op]
    values = by_numpy(
        left[0] if isinstance(left, tuple) else left,
        right[0] if isinstance(right, tuple) else right,
    )
    cells = left if isinstance(left, tuple) else right
    kind = cells[0].dtype

    def operand(side):
        if isinstance(side, tuple):
            return pc.cast(side[1], pa.float64(), safe=False) if as_float else side[1]
        return pa.scalar(
            kind.type(side) if kind.kind == "f" else side,
            pa.float64() if as_float else cells[1].type,
        )

    numbers = [side for side in (left, right) if not isinstance(side, tuple)]
    as_float = kind.kind in "iu" and any(isinstance(n, float) for n in numbers)
    if kind.kind in "iu" and any(
        type(n) is int and not np.iinfo(kind).min <= n <= np.iinfo(kind).max for n in numbers
    ):
        return values, arrow(values, valid(cells[1]))  # pyarrow has no such scalar
    return values, by_arrow(operand(left), operand(right))


def binary(op, left, right):
    if not isinstance(left, tuple) and not isinstance(right, tuple):
        left = both(np.array(left))
        right = both(np.array(right))
        if left[0].dtype != right[0].dtype:
            left, right = (both(side[0].astype("float64")) for side in (left, right))
    if op in COMPARISONS:
        return compare(op, left, right)
    by_numpy, by_arrow = (ARITHMETIC | LOGIC)[op]
    kind = (left if isinstance(left, tuple) else right)[0].dtype
    if op == "divide" and kind.kind in "iu":
        kind = np.dtype("float64")
        left, right = (
            (
                (side[0], pc.cast(side[1], pa.float64(), safe=False))
                if isinstance(side, tuple)
                else float(side)
            )
            for side in (left, right)
        )
    operands = [side[0] if isinstance(side, tuple) else side for side in (left, right)]
    arrays = [
        side[1] if isinstance(side, tuple) else pa.scalar(kind.type(side)) for side in (left, right)
    ]
    return by_numpy(*operands), by_arrow(*arrays)


def both(values):
    values = np.broadcast_to(values, CELLS).copy()
    return values, pa.array(values)


def evaluate(expr, columns):
    """The values and the Arrow array of an expression; a bare number stays one, so that numpy applies its own rule."""
    ((verb, of),) = expr.items()
    if verb == "literal":
        return number(of)
    if verb == "column":
        return columns[of]
    if verb == "binary":
        return binary(of["op"], evaluate(of["left"], columns), evaluate(of["right"], columns))
    value = evaluate(of["value"] if verb != "not" else of, columns)
    if not isinstance(value, tuple):
        value = both(np.array(value))
    values, array = value
    if verb == "not":
        return ~values, pc.invert(array)
    if verb == "is_in":
        # A missing cell stays missing, unlike in pyarrow's is_in.
        found = np.zeros(CELLS, bool)
        for n in of["values"]:
            found |= values == number(n)
        return found, arrow(found, valid(array))
    result = cast(values, of["to"])
    if values.dtype.kind == "f" and result.dtype.kind in "iu":
        return result, arrow(result, valid(array))
    by_arrow = pc.cast(array, pa.from_numpy_dtype(result.dtype), safe=False)
    if values.dtype.kind in "iu" and values.dtype.itemsize == 8 and result.dtype == np.float32:
        by_arrow = rounded_once(values, result, by_arrow)
    return result, by_arrow


def rounded_once(integers, by_numpy, by_arrow):
    """What pyarrow casts from 64-bit integers to float32, with numpy's value where pyarrow is one step of float32 off.

    That happens only from 2**53 on, where pyarrow's result is that of rounding to float64 first. nautilus rounds once,
    as numpy does. It is put right here, because what is computed from the cast would differ too.
    """
    present = valid(by_arrow)
    theirs, ours = by_arrow.drop_null().to_numpy(zero_copy_only=False), by_numpy[present]
    is_large = np.abs(integers[present].astype("float64")) >= 2**53
    is_next = (theirs == np.nextafter(ours, -np.inf)) | (theirs == np.nextafter(ours, np.inf))
    np.testing.assert_array_equal(np.where(is_large & is_next, ours, theirs), ours)
    return arrow(by_numpy, present)


def read_cells(stream, dtype, shape, repeat):
    """One value per cell, of a column that is sent with one per `repeat` cells."""
    stored = [-(-cells // each) for cells, each in zip(shape, repeat, strict=True)]
    values = np.frombuffer(stream.read(math.prod(stored) * np.dtype(dtype).itemsize), dtype)
    values = values.reshape(stored)
    for axis, each in enumerate(repeat):
        values = values.repeat(each, axis).take(range(shape[axis]), axis)
    return values.ravel()


def read_columns(request, stream):
    shape, columns = request["shape"], {}
    for column in request["columns"]:
        values = read_cells(stream, column["type"], shape, column["repeat"])
        mask = np.ones(CELLS, bool)
        if column["mask"]:
            mask = read_cells(stream, "bool", shape, column["repeat"])
        columns[column["name"]] = (values, arrow(values, mask))
    return columns


np.seterr(all="ignore")
for line in sys.stdin.buffer:
    request = json.loads(line)
    CELLS = math.prod(request["shape"])
    columns = read_columns(request, sys.stdin.buffer)
    types, parts = [], []
    for expr in request["expressions"]:
        result = evaluate(expr, columns)
        values, array = result if isinstance(result, tuple) else both(np.array(result))
        present = valid(array)
        assert pa.from_numpy_dtype(values.dtype) == array.type, expr
        by_arrow = array.drop_null().to_numpy(zero_copy_only=False)
        np.testing.assert_array_equal(values[present], by_arrow, str(expr))
        types.append(values.dtype.name)
        parts += [values.tobytes(), present.tobytes()]
    sys.stdout.buffer.write(json.dumps(types).encode() + b"\n" + b"".join(parts))
    sys.stdout.buffer.flush()
