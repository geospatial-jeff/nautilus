# Owner: package 2 (Python API and binding).
"""The plan documents that the verbs build, and what is refused while they build them."""

import json
import pathlib

import pytest

import nautilus as nt
from nautilus import _dataset, col

# The planner's tests in the engine start from the same files.
PLANS = pathlib.Path(__file__).parents[1] / "native/nautilus-core/tests/plans"


def test_the_parquet_job() -> None:
    value = col("value")
    totals = nt.read_parquet("input").group_by("key").agg(total=value.sum(), n=value.count())
    built = _dataset._plan([_dataset.Output(totals, "collect")])
    assert json.loads(built) == json.loads((PLANS / "parquet.json").read_text())


def test_two_outputs_share_what_they_have_in_common() -> None:
    rows = nt.read_parquet("input")
    outputs = [rows.group_by(key).agg(n=col("v").count()).write_parquet(key) for key in ("a", "b")]
    plan = json.loads(_dataset._plan(outputs))
    assert [list(node) for node in plan["nodes"]] == [["read_parquet"], ["group_by"], ["group_by"]]
    assert [output["input"] for output in plan["outputs"]] == [1, 2]


def test_mistakes_that_need_no_file() -> None:
    rows = nt.read_parquet("input")
    with pytest.raises(ValueError, match="group_by needs at least one key"):
        rows.group_by()
    with pytest.raises(TypeError, match="agg: n is not an aggregate"):
        rows.group_by("key").agg(n=col("v"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="memory must be bytes or text"):
        rows.group_by("key").agg(n=col("v").count()).collect(memory="2 gigs")
