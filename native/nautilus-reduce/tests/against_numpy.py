"""Compares the reductions that ``against_numpy.rs`` ran with numpy and pyarrow, group by group."""

import json
import sys
from collections import Counter

import numpy as np
import pyarrow as pa

ARROW = {"sum": "sum", "min": "min", "max": "max", "mean": "mean", "count": "count"}


def with_numpy(function, values):
    """One aggregate of the values of a group; ``None`` if it has none."""
    if function == "count":
        return np.int64(len(values))
    if len(values) == 0:
        return None
    if function == "sum":
        kind = {"f": np.float64, "i": np.int64, "u": np.uint64, "b": np.uint64}[values.dtype.kind]
        return np.sum(values, dtype=kind)
    if function == "mean":
        return np.mean(values, dtype=np.float64)
    return np.min(values) if function == "min" else np.max(values)


def cast(value, to):
    """The value as the type of the result, and whether it fits."""
    to = np.dtype(to)
    if value is None or value.dtype == to or to.kind == "f":
        return value if value is None else value.astype(to), True
    if value.dtype.kind == "f" and not np.isfinite(value):
        return None, False
    whole, limits = int(value), np.iinfo(to)
    fits = limits.min <= whole <= limits.max
    return (to.type(whole) if fits else None), fits


def same(a, b):
    return (a is None and b is None) or (
        a is not None and b is not None and (a == b or (a != a and b != b))
    )


def expected(case):
    """Per group the results of numpy, which are compared with those of pyarrow here."""
    keys = case["keys"]
    cells = len(keys)
    kept = np.ones(cells, bool) if case["selected"] is None else np.array(case["selected"], bool)
    kept &= np.array([None not in key for key in keys], bool)
    columns, masks = [], []
    for kind, column in case["columns"]:
        columns.append(np.array(column["values"], dtype=kind))
        masks.append(
            np.ones(cells, bool) if column["valid"] is None else np.array(column["valid"], bool)
        )

    rows = {}
    for at in np.flatnonzero(kept):
        rows.setdefault(tuple(keys[at]), []).append(at)
    groups = {}
    for key, places in rows.items():
        found = []
        for function, column, _ in case["aggregates"]:
            if column is None:
                found.append(np.int64(len(places)))
            else:
                of_group = np.array(places)
                found.append(
                    with_numpy(function, columns[column][of_group[masks[column][of_group]]])
                )
        groups[key] = found

    names = {key: at for at, key in enumerate(groups)}
    table = {"group": pa.array([names[tuple(keys[at])] for at in np.flatnonzero(kept)], pa.int64())}
    for at, (values, valid) in enumerate(zip(columns, masks, strict=True)):
        table[f"c{at}"] = pa.array(values[kept], mask=~valid[kept])
    calls = [
        ([], "count_all") if column is None else (f"c{column}", ARROW[function])
        for function, column, _ in case["aggregates"]
    ]
    calls = list(dict.fromkeys((tuple(c) if isinstance(c, list) else c, f) for c, f in calls))
    arrow = (
        pa.table(table)
        .group_by("group")
        .aggregate([(list(c) if c == () else c, f) for c, f in calls])
    )
    order = list(groups)
    for at, (function, column, _) in enumerate(case["aggregates"]):
        name = "count_all" if column is None else f"c{column}_{ARROW[function]}"
        by_arrow = zip(arrow["group"].to_pylist(), arrow[name].to_pylist(), strict=True)
        for group, value in by_arrow:
            ours = groups[order[group]][at]
            if function in ("min", "max") and ours is not None and ours != ours:
                continue  # pyarrow skips NaN here; for nautilus it is a value, as for numpy.
            assert same(ours, value), f"numpy {ours!r} and pyarrow {value!r}: {function}"
    return groups


def check(case, seen):
    """Raises if the parts of a case are not what numpy and pyarrow compute."""
    groups, fit = {}, True
    for key, values in expected(case).items():
        groups[key] = []
        for value, (_, _, to) in zip(values, case["aggregates"], strict=True):
            value, fits = cast(value, to)
            fit &= fits
            groups[key].append(value)
    assert (case["error"] is None) == fit, f"error {case['error']!r}, but values fit: {fit}"
    seen["refused, because a value does not fit" if case["error"] else "equal"] += 1
    if case["error"]:
        return

    absent = [np.int64(0) if function == "count" else None for function, _, _ in case["aggregates"]]
    found = set()
    for part in case["parts"]:
        columns = []
        for (_, _, to), column in zip(case["aggregates"], part["columns"], strict=True):
            valid = column["valid"] or [1] * len(column["values"])
            values = np.array(column["values"], dtype=to)
            columns.append([v if ok else None for v, ok in zip(values, valid, strict=True)])
        for row, key in enumerate(map(tuple, part["keys"])):
            assert key not in found, f"{key} is there twice"
            found.add(key)
            assert key in groups or case["by_cell"], f"{key} has no rows"
            for (function, _, to), column, value in zip(
                case["aggregates"], columns, groups.get(key, absent), strict=True
            ):
                assert same(
                    column[row], value
                ), f"{key}: {function} as {to}: {column[row]!r}, not {value!r}"
    assert groups.keys() <= found, f"no row for {groups.keys() - found}"


def main(path, first):
    seen = Counter()
    with open(path) as cases:
        for at, line in enumerate(cases):
            case = json.loads(line)
            try:
                check(case, seen)
            except AssertionError as error:
                sys.exit(f"seed {first + at}, {case['layout']}: {error}")
    print(dict(seen))
    assert seen["equal"] > seen.total() / 2, "too few cases say anything"


main(sys.argv[1], int(sys.argv[2]))
