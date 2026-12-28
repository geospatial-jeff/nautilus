"""The value digest: what it ignores (row order, batching, encoding), what it must notice, and how float
rounding is told apart from a wrong answer."""

import json
import math
import pathlib
from datetime import date
from decimal import Decimal
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

from nautilus import count
from nautilus.testing import (
    ValueDigest,
    assert_same_values,
    batch,
    from_batches,
    multiset,
    value_digest,
)


def _one(values: Any, type: pa.DataType | None = None) -> ValueDigest:
    return value_digest(pa.table({"c": pa.array(values, type)}))


_MIXED = pa.record_batch(
    {
        "i": pa.array([1, 2, 2, None, 5, 6], pa.int32()),
        "u": pa.array([2**64 - 1, 0, 1, None, 7, 8], pa.uint64()),
        "f": pa.array([1.5, math.nan, None, math.inf, -math.inf, 0.1]),
        "g": pa.array([1.5, 2.5, None, -0.5, 0.25, 0.1], pa.float32()),
        "s": pa.array(["a", "b", "b", None, "", "é"]),
        "b": pa.array([b"\x00", b"", None, b"x", b"y", b"\xff"]),
        "t": pa.array([True, False, None, True, True, True]),
        "d": pa.array([date(2026, 1, 1), None, None] * 2),
        "dec": pa.array([Decimal("1.10"), None, None] * 2, pa.decimal128(6, 2)),
    }
)


def test_row_order_and_batching_do_not_matter_for_any_column_type() -> None:
    whole = value_digest([_MIXED])
    split = value_digest(
        [_MIXED.slice(4), _MIXED.slice(0, 1), _MIXED.slice(3, 1), _MIXED.slice(1, 2)]
    )
    assert split == whole and split.close_to(whole) and whole.rows == 6


@pytest.mark.parametrize("name", _MIXED.schema.names)
def test_each_column_type_contributes_its_values(name: str) -> None:
    # Reversing one column against a row id moves its values to other rows without changing the column.
    ids, column = pa.array(range(6)), _MIXED.column(name)
    straight = value_digest([pa.record_batch({"id": ids, "c": column})])
    backwards = column.take(pa.array(range(5, -1, -1)))
    moved = value_digest([pa.record_batch({"id": ids, "c": backwards})])
    assert moved != straight and not moved.close_to(straight)


def test_a_repeated_row_is_counted() -> None:
    assert _one([1, 1, 2]) != _one([1, 2, 2])
    assert _one([1, 1]) != _one([], pa.int64())


def test_null_nan_zero_and_empty_are_told_apart() -> None:
    distinct = [_one([v], pa.float64()) for v in (None, math.nan, 0.0, math.inf, -math.inf)]
    assert len({d.exact for d in distinct}) == 5
    assert _one([-0.0]) == _one([0.0])
    assert _one([None], pa.string()) != _one([""], pa.string())
    assert _one([None], pa.int64()) != _one([0])


def test_text_ends_where_it_ends() -> None:
    assert _one(["ab", "c"]) != _one(["a", "bc"])


def test_schema_counts_but_encoding_does_not() -> None:
    assert _one([1], pa.int32()) != _one([1], pa.int64())
    assert value_digest([batch(a=[1], b=[2])]) != value_digest([batch(b=[2], a=[1])])
    assert value_digest([batch(a=[1])]) != value_digest([batch(b=[1])])
    plain = _one(["x", "y", "x", None])
    for t in (pa.large_string(), pa.string_view()):
        assert _one(["x", "y", "x", None], t) == plain
    encoded = pa.array(["x", "y", "x", None]).dictionary_encode()
    assert value_digest(pa.table({"c": encoded})) == plain


def test_no_rows_and_no_columns() -> None:
    assert value_digest([]).rows == 0
    assert _one([], pa.int64()) != _one([], pa.float64())


def test_close_to_allows_reordered_float_sums_but_not_a_wrong_value() -> None:
    rng = np.random.default_rng(1)
    keys, v = np.arange(100_000), rng.normal(280.0, 5.0, 100_000)

    def digest(values: np.ndarray, k: np.ndarray = keys) -> ValueDigest:
        return value_digest([batch(k=k, v=values)])

    ref = digest(v)
    rounded = digest(np.nextafter(v, np.where(rng.random(len(v)) < 0.5, np.inf, -np.inf)))
    assert rounded != ref and rounded.close_to(ref)

    wrong = v.copy()
    wrong[17] += 0.01
    assert not digest(wrong).close_to(ref)
    swapped = v.copy()
    swapped[[3, 4]] = swapped[[4, 3]]
    assert not digest(swapped).close_to(ref)  # a plain column sum would not notice
    shifted_key = keys.copy()
    shifted_key[5] += 1
    assert not digest(v, shifted_key).close_to(ref)
    assert not digest(np.where(keys == 9, np.nan, v)).close_to(ref)


def test_close_to_never_passes_on_an_overflowed_sum() -> None:
    a, b = _one([1.7e308, 1.7e308, 1.0]), _one([1.7e308, 1.7e308, 2.0])
    assert a != b and not a.close_to(b)
    assert a.close_to(a)  # identical outputs still match


def test_assert_same_values_names_what_differs() -> None:
    ref = value_digest([batch(k=[1, 2], v=[1.0, 2.0])])
    assert_same_values([batch(k=[2, 1], v=[2.0, 1.0])], ref, rel_tol=0)
    assert_same_values([batch(k=[1, 2], v=[1.0, 2.0 + 4e-16])], ref)
    for changed, words in (
        (batch(k=[1], v=[1.0]), "row count: 1 != 2"),
        (batch(k=[1, 2], w=[1.0, 2.0]), "schema"),
        (batch(k=[1, 3], v=[1.0, 2.0]), "not a finite float"),
        (batch(k=[1, 2], v=[1.0, 2.5]), "float column 'v'"),
        (batch(k=[1, 2], v=[1.0, 2.0 + 4e-16]), "float"),
    ):
        with pytest.raises(AssertionError, match=words):
            assert_same_values([changed], ref, rel_tol=0)


def test_digest_survives_json() -> None:
    d = value_digest([_MIXED])
    back = ValueDigest.from_dict(json.loads(json.dumps(d.to_dict())))
    assert back == d and back.close_to(d) and back.to_dict() == d.to_dict()


def test_a_result_can_be_digested(tmp_path: pathlib.Path) -> None:
    rows = from_batches(tmp_path / "in.parquet", batch(k=[3, 1]), batch(k=[3, 2]))
    result = rows.group_by("k").agg(n=count()).run(threads=2)
    assert_same_values(result, [batch(k=[1, 2, 3], n=[1, 1, 2])])
    assert multiset(result)[(("k", 3), ("n", 2))] == 1
