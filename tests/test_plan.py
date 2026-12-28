# Owner: package 2 (Python API and binding).
"""The plan documents that the verbs build, and what is refused while they build them. No test here opens a file."""

import json
import math
import pathlib
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

import nautilus as nt
from nautilus import _dataset, col

# The planner's tests in the engine start from the same files.
PLANS = pathlib.Path(__file__).parents[1] / "native/nautilus-core/tests/plans"

SCENES = pa.table(
    {
        "month": ["2023-05", "2023-06"],
        "iso_year": [2023, 2023],
        "iso_week": [20, 23],
        "cloud": [0.5, 0.25],
        "red": ["a/red.tif", "b/red.tif"],
        "nir": ["a/nir.tif", "b/nir.tif"],
        "scl": ["a/scl.tif", "b/scl.tif"],
    }
)


def stored(name: str) -> Any:
    return json.loads((PLANS / f"{name}.json").read_text())


def images(size: int = 6144) -> nt.Dataset:
    window = nt.Window(4096, 4096, size, size)
    return nt.read_cog(SCENES, bands=["red", "nir", "scl"], window=window, align_to="red")


def document(expression: nt.Expr) -> Any:
    """The expression as a plan holds it."""
    plan = json.loads(_dataset._plan([images().select(a=expression).write_parquet("out")])[0])
    return plan["nodes"][1]["select"]["columns"][0]["value"]


def test_the_parquet_job() -> None:
    value = col("value")
    totals = nt.read_parquet("input").group_by("key").agg(total=value.sum(), n=value.count())
    built, constants = _dataset._plan([_dataset.Output(totals, "collect")])
    assert json.loads(built) == stored("parquet") and constants == []


def test_the_zarr_job() -> None:
    mean = nt.read_zarr("input.zarr").group_by("latitude").agg(mean=col("temperature").mean())
    built, constants = _dataset._plan([_dataset.Output(mean, "collect")])
    assert json.loads(built) == stored("zarr") and constants == []


def test_the_season() -> None:
    fields = nt.raster(np.zeros((6144, 6144), np.int32), missing=0)
    red, nir = col("red"), col("nir")
    r, n = red.cast("float32"), nir.cast("float32")
    clear = col("scl").is_in([4, 5, 6, 7, 11]) & (red != 0) & (nir != 0)
    keys = ("month", "iso_year", "iso_week", "y", "x")
    ndvi = images().filter(clear).select(*keys, ndvi=(n - r) / (n + r), field_id=fields)
    value = col("ndvi")
    monthly = ndvi.group_by("month", "y", "x").agg(
        ndvi_max=value.max(), clear_count=value.count().cast("uint16")
    )
    weekly = ndvi.group_by("iso_year", "iso_week", "field_id").agg(
        mean_ndvi=value.mean(), n_clear=value.count()
    )
    outputs = [monthly.write_zarr("monthly.zarr"), weekly.write_parquet("field_week.parquet")]
    built, constants = _dataset._plan(outputs)
    assert json.loads(built) == stored("season")
    assert constants[0] is SCENES and constants[1] is fields and len(constants) == 2


def test_outputs_share_nodes_and_constants() -> None:
    fields = nt.raster(np.zeros((8, 8), np.uint8))
    rows = images(8).select("month", f=fields).select("month", "f", g=col("f"))
    outputs = [rows.group_by(k).agg(n=nt.count()).write_parquet(k) for k in ("f", "g", "month")]
    built, constants = _dataset._plan(outputs)
    plan = json.loads(built)
    verbs = [verb for node in plan["nodes"] for verb in node]
    assert verbs == ["read_cog", "select", "select", "group_by", "group_by", "group_by"]
    assert [output["input"] for output in plan["outputs"]] == [3, 4, 5]
    # A raster keeps its number through a second `select`.
    rasters = [{"name": "f", "constant": 1}, {"name": "g", "constant": 1}]
    assert plan["nodes"][2]["select"]["rasters"] == rasters
    assert len(constants) == 2


def nodes(dataset: nt.Dataset) -> Any:
    return nt.plan([dataset.write_parquet("out")])["nodes"]


def test_short_verbs_become_a_select_of_what_is_used_later() -> None:
    n = {"n": nt.count(), "most": col("d").max()}
    built = nodes(
        nt.read_parquet("input")
        .drop("a")
        .rename({"b": "c"})
        .with_column("d", col("x") + 1)
        .filter(col("y") > 0)
        .group_by("c")
        .agg(**n)
    )
    assert [verb for node in built for verb in node] == [
        "read_parquet",
        *["select"] * 3,
        "filter",
        "group_by",
    ]
    taken = [{c["name"]: c["value"] for c in node["select"]["columns"]} for node in built[1:4]]
    plain = {name: {"column": name} for name in "bcxy"}
    assert taken[0] == {name: plain[name] for name in "bxy"}
    assert taken[1] == {"c": {"column": "b"}, "x": plain["x"], "y": plain["y"]}
    more = {"binary": {"op": "add", "left": {"column": "x"}, "right": {"literal": 1}}}
    assert taken[2] == {"c": plain["c"], "y": plain["y"], "d": more}


def test_a_shared_short_verb_has_what_all_outputs_use() -> None:
    tagged = images(8).with_column("f", nt.raster(np.zeros((8, 8), np.uint8)))
    outputs = [tagged.group_by(k).agg(n=nt.count()).write_parquet(k) for k in ("f", "month")]
    built = nt.plan(outputs)["nodes"]
    assert [verb for node in built for verb in node] == [
        "read_cog",
        "select",
        "group_by",
        "group_by",
    ]
    assert built[1]["select"] == {
        "input": 0,
        "columns": [{"name": "month", "value": {"column": "month"}}],
        "rasters": [{"name": "f", "constant": 1}],
    }


def test_a_short_verb_that_leaves_nothing_to_select_is_left_out() -> None:
    field = nt.raster(np.zeros((8, 8), np.uint8))
    built = nodes(nt.read_zarr("z").drop("a").with_column("f", field).count_by("f"))
    assert [verb for node in built for verb in node] == ["read_zarr", "select", "group_by"]


def test_what_short_verbs_do_to_known_columns() -> None:
    known = images(8).select("month", "y", "x", r=col("red").cast("float32"))
    renamed = known.rename({"y": "x", "x": "y"}).drop("month")
    assert repr(renamed) == "<Dataset read_cog -> select -> rename -> drop: y, x, r>"
    assert renamed._columns is not None and renamed._columns["r"].type == "float32"
    # A dimension stays one under its new name.
    assert [renamed._columns[name].dimension for name in "xy"] == [0, 1]
    replaced = known.with_column("r", col("r") > 1)
    assert replaced._columns is not None and replaced._columns["r"].type == "bool"


def test_count_by_counts_rows() -> None:
    rows = nt.read_parquet("input")
    assert nodes(rows.count_by("k")) == nodes(rows.group_by("k").agg(count=nt.count()))
    assert nodes(rows.count_by("k", "n")) == nodes(rows.group_by("k").agg(n=nt.count()))


def test_the_plan_as_data_is_the_document() -> None:
    value = col("value")
    totals = nt.read_parquet("input").group_by("key").agg(total=value.sum(), n=value.count())
    assert nt.plan([_dataset.Output(totals, "collect")]) == stored("parquet")


def test_operators_build_their_document() -> None:
    red = {"column": "red"}

    def binary(op: str, left: Any, right: Any) -> Any:
        return {"binary": {"op": op, "left": left, "right": right}}

    one: Any = {"literal": 1}
    a = col("red")
    assert document(a + 1) == document(a + np.int16(1)) == binary("add", red, one)
    assert document(1 + a) == document(np.int64(1) + a) == binary("add", one, red)
    assert document(1 - a) == binary("subtract", one, red)
    assert document(1 * a) == binary("multiply", one, red)
    assert document(1 / a) == binary("divide", one, red)
    comparisons = {
        "equal": a == 1,
        "not_equal": a != 1,
        "less": a < 1,
        "less_equal": a <= 1,
        "greater": a > 1,
        "greater_equal": a >= 1,
    }
    for op, built in comparisons.items():
        assert document(built) == binary(op, red, one)
    assert document(1 < a) == binary("greater", red, one)
    more, less = a > 1, a < 1
    assert document(~more | less) == binary(
        "or", {"not": binary("greater", red, one)}, binary("less", red, one)
    )
    assert document(a.is_in(np.array([1, 2]))) == {"is_in": {"value": red, "values": [1, 2]}}
    as_float = {"cast": {"value": red, "to": "float32"}}
    literals = [(0.5, 0.5), (np.float32(0.5), 0.5), (math.nan, "NaN"), (-math.inf, "-Infinity")]
    for number, written in literals:
        assert document(a.cast("float32") > number) == binary(
            "greater", as_float, {"literal": written}
        )


def test_a_count_of_rows_and_a_mark_for_missing() -> None:
    rows = nt.read_zarr("input", missing=math.nan).group_by("latitude").agg(n=nt.count())
    nodes = json.loads(_dataset._plan([rows.write_zarr("out")])[0])["nodes"]
    assert nodes[0] == {"read_zarr": {"path": "input", "missing": "NaN"}}
    assert nodes[1]["group_by"]["aggregates"] == [{"name": "n", "function": "count"}]


def test_the_plan_is_what_was_written_and_not_what_is_known() -> None:
    assert repr(images().select("month", a=col("red"))) == "<Dataset read_cog -> select: month, a>"
    assert repr(nt.read_parquet("input").filter(col("a") > 0)) == "<Dataset read_parquet -> filter>"


def cog(**changed: Any) -> nt.Dataset:
    arguments = {"bands": ["red"], "window": nt.Window(0, 0, 8, 8), "align_to": "red"} | changed
    return nt.read_cog(arguments.pop("scenes", SCENES), **arguments)


fields = nt.raster(np.zeros((8, 8), np.int32))
rows = nt.read_parquet("input")
pixels = images(8)
labelled = pixels.select("month", "y", "x", "red", r=col("red").cast("float32"), f=fields)
value = col("red")

# What is wrong, the exception, and what its message says. Each begins with the verb.
MISTAKES: list[tuple[Callable[[], object], type[Exception], str]] = [
    # Names.
    (lambda: pixels.filter(col("sck") == 4), ValueError, "filter: there is no column sck; the columns are month,"),
    (lambda: pixels.select("mont"), ValueError, "select: there is no column mont"),
    (lambda: pixels.select(a=col("rde") + 1), ValueError, "select: a: there is no column rde"),
    (lambda: pixels.group_by("latitude"), ValueError, "group_by: there is no column latitude; the columns are .*, y, x"),
    (lambda: labelled.group_by("iso_week"), ValueError, "group_by: there is no column iso_week"),
    (lambda: labelled.group_by("f").agg(n=col("scl").count()), ValueError, "agg: n: there is no column scl"),
    (lambda: labelled.group_by("f").agg(n=nt.count()).filter(value > 1), ValueError, "filter: there is no column red; the columns are f, n"),
    (lambda: cog(bands=["rde"]), ValueError, "read_cog: bands: there is no column rde"),
    (lambda: cog(align_to="nir"), ValueError, "read_cog: align_to: there is no band nir"),
    (lambda: rows.select("a", a=value), ValueError, "select: there are two columns a"),
    (lambda: rows.group_by("a", "a"), ValueError, "group_by: there are two columns a"),
    (lambda: rows.group_by("a").agg(a=nt.count()), ValueError, "agg: there are two columns a"),
    (lambda: cog(bands=["red", "red"]), ValueError, "read_cog: there are two columns red"),
    (lambda: cog(scenes=SCENES.append_column("y", [[1, 2]])), ValueError, "read_cog: there are two columns y"),
    (lambda: pixels.drop("sck"), ValueError, "drop: there is no column sck"),
    (lambda: pixels.drop("red").filter(value > 1), ValueError, "filter: there is no column red; the columns are"),
    (lambda: rows.drop("a").group_by("a"), ValueError, "group_by: there is no column a any more"),
    (lambda: rows.rename({"a": "b"}).filter(col("a") > 1), ValueError, "filter: there is no column a any more"),
    (lambda: pixels.rename({"sck": "scl"}), ValueError, "rename: there is no column sck"),
    (lambda: pixels.rename({"red": "nir"}), ValueError, "rename: there are two columns nir"),
    (lambda: rows.rename({"a": "c", "b": "c"}), ValueError, "rename: there are two columns c"),
    (lambda: pixels.with_column("a", col("rde") + 1), ValueError, "with_column: a: there is no column rde"),
    (lambda: rows.count_by("a", "a"), ValueError, "count_by: agg: there are two columns a"),
    # Types.
    (lambda: rows.with_column("a", value.cast("int8")).filter(col("a") + 1), ValueError, "filter: the condition is int8"),
    (lambda: labelled.filter(col("r") + 1), ValueError, "filter: the condition is float32"),
    (lambda: labelled.select(a=col("r") + value.cast("float64")), ValueError, "select: a: add of float32 and float64; cast one"),
    (lambda: labelled.select(a=value.cast("uint8") * 0.5), ValueError, "select: a: multiply of uint8 and 0.5"),
    (lambda: labelled.select(a=value.cast("int8") - 200), ValueError, "select: a: subtract of int8 and 200"),
    (lambda: labelled.select(a=(value > 0) + 1), ValueError, "select: a: add of bool and 1"),
    (lambda: labelled.filter(col("r") & (value > 1)), ValueError, "filter: & of float32; it takes bools"),
    (lambda: labelled.filter(~col("r")), ValueError, "filter: ~ of float32"),
    (lambda: rows.filter((value > 1) | 1), ValueError, r"filter: \| of a number"),
    (lambda: pixels.filter(col("month") == 5), ValueError, "filter: month is string"),
    (lambda: pixels.group_by("y").agg(n=col("month").max()), ValueError, "agg: n: month is string"),
    (lambda: labelled.group_by("r"), ValueError, "group_by: the key r is float32"),
    (lambda: labelled.filter(col("f") == 1), ValueError, "filter: f is a raster, which can only be a key"),
    (lambda: labelled.group_by("month").agg(n=col("f").count()), ValueError, "agg: n: f is a raster"),
    (lambda: value.cast("float16"), ValueError, "cast: there is no type 'float16'"),
    (lambda: value.count().cast("int"), ValueError, "cast: there is no type 'int'"),
    (lambda: cog(bands=["month", "iso_week"], align_to="month"), ValueError, "read_cog: bands: iso_week is int64"),
    # Dimensions.
    (lambda: images(16).select(f=fields), ValueError, r"select: f: the raster has the shape \(8, 8\), the window \(16, 16\)"),
    (lambda: labelled.group_by("month", "y").agg(n=nt.count()).write_zarr("o"), ValueError, "write_zarr: the keys month, y leave out 1 of the 2 dimensions"),
    (lambda: labelled.group_by("f").agg(n=nt.count()).write_zarr("o"), ValueError, "write_zarr: the keys f leave out 2 of"),
    (lambda: pixels.write_zarr("o"), ValueError, "write_zarr: only the result of group_by"),
    (lambda: cog(window=nt.Window(0, 0, 0, 8)), ValueError, "read_cog: Window"),
    (lambda: cog(window=nt.Window(-1, 0, 8, 8)), ValueError, "read_cog: Window"),
    # Arguments that are something else.
    (lambda: rows.drop(), ValueError, "drop: expected at least one column"),
    (lambda: rows.drop(value), TypeError, "drop: expected the name of a column"),
    (lambda: rows.rename({}), ValueError, "rename: expected at least one column"),
    (lambda: rows.with_column("a", 1), TypeError, "with_column: a: expected an expression"),
    (lambda: nt.plan([]), ValueError, "a run needs at least one output"),
    (lambda: rows.group_by(), ValueError, "group_by: expected at least one key"),
    (lambda: rows.group_by(value), TypeError, "group_by: a key is the name"),
    (lambda: rows.group_by("a").agg(), ValueError, "agg: expected at least one aggregate"),
    (lambda: rows.group_by("a").agg(n=value), TypeError, "agg: n: expected an aggregate"),
    (lambda: rows.select(), ValueError, "select: expected at least one column"),
    (lambda: rows.select(value), TypeError, "select: expected the name of a column"),
    (lambda: rows.select(a=1), TypeError, "select: a: expected an expression"),
    (lambda: rows.filter(True), TypeError, "filter: expected an expression"),
    (lambda: cog(bands="red"), TypeError, "read_cog: bands is a list"),
    (lambda: cog(window=(0, 0, 8, 8)), TypeError, "read_cog: window: expected a nautilus.Window"),
    (lambda: cog(window=nt.Window(0, 0, 8.5, 8)), TypeError, "read_cog: "),
    (lambda: cog(scenes=SCENES.slice(0, 0)), ValueError, "read_cog: there are no scenes"),
    (lambda: cog(scenes={"red": pa.array(["a", None])}), ValueError, "read_cog: bands: 1 scenes have no address in red"),
    (lambda: nt.read_zarr("a", missing="0"), TypeError, "read_zarr: missing: expected a number"),
    (lambda: value == "2023-05", TypeError, "expected a number or a bool, not '2023-05'"),
    (lambda: value + 2**63, ValueError, "does not fit into int64"),
    (lambda: value > 0 and value < 5, TypeError, "write &"),
    (lambda: 0 < value < 5, TypeError, "write &"),
    (lambda: nt.raster(np.zeros((2, 2))), TypeError, "raster: expected an array of integers"),
    (lambda: nt.raster(np.zeros(4, int)), ValueError, "raster: the array must have two dimensions"),
    (lambda: nt.raster(np.zeros((2, 4), int)[:, ::2]), ValueError, "raster: .* stored row by row"),
    (lambda: nt.run([]), ValueError, "a run needs at least one output"),
    (lambda: nt.run([rows]), TypeError, "an output is what write_parquet"),
    (lambda: rows.collect(memory="2 gigs"), ValueError, "memory must be bytes or text"),
]  # fmt: skip


@pytest.mark.parametrize(("mistake", "exception", "message"), MISTAKES)
def test_a_mistake_is_refused_where_it_is_written(
    mistake: Callable[[], object], exception: type[Exception], message: str
) -> None:
    # `match` searches; the message must begin with the verb.
    with pytest.raises(exception, match=message) as raised:
        mistake()
    assert ":" not in message or str(raised.value).startswith(message.split(":")[0])


def test_what_is_not_known_yet_is_not_refused() -> None:
    a, b = col("a"), col("b")
    unknown = nt.read_zarr("input").filter((a > b) & (a + b != 0.5)).select("a", c=a * 0.5 - b)
    unknown.group_by("a").agg(m=col("c").mean(), n=(col("c") + col("a")).count()).write_zarr("out")
    # A band's type is in its file; the cloud cover of a scene is a float and constant in a split, so it may be a key.
    pixels.filter(value / 2 > 0.5).group_by("cloud").agg(n=nt.count())
    # numpy says that no uint8 is 300, and so does the engine.
    labelled.filter(value.cast("uint8") == 300)


def test_types_follow_from_what_is_known() -> None:
    small, wide = value.cast("uint16"), value.cast("float32")
    known = pixels.select("cloud", a=small, b=wide, c=small / 2, d=wide * 2, e=small > 1, f=value)
    assert known._columns is not None
    types = {name: column.type for name, column in known._columns.items()}
    floats = {"cloud": "float64", "b": "float32", "c": "float64", "d": "float32"}
    assert types == floats | {"a": "uint16", "e": "bool", "f": None}
    a, b = col("a"), col("b")
    totals = known.group_by("a").agg(
        s=a.sum(), t=b.sum(), m=a.mean(), n=nt.count(), least=b.min(), u=b.sum().cast("float32")
    )
    assert totals._columns is not None
    types = {name: column.type for name, column in totals._columns.items()}
    integers = {"a": "uint16", "s": "uint64", "n": "int64"}
    assert types == integers | {"t": "float64", "m": "float64", "least": "float32", "u": "float32"}
