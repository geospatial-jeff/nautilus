# Owner: package 2 (Python API and binding).
"""The plan documents that the verbs build, and what is refused while they build them. No test here opens a file."""

import dataclasses
import datetime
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
    }
)


@dataclasses.dataclass
class Images:
    """An ``ImageSource`` of the test."""

    table: Any
    named: Any

    def items(self) -> Any:
        return self.table

    def bands(self) -> Any:
        return self.named


def stored(name: str) -> Any:
    return json.loads((PLANS / f"{name}.json").read_text())


def images(size: int = 6144) -> nt.Dataset:
    bands = {name: nt.Band(name, missing=0) for name in ("red", "nir")}
    return nt.read_geotiff(Images(SCENES, bands), window=nt.Window(4096, 4096, size, size))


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
    red, nir = col("red").cast("float32"), col("nir").cast("float32")
    keys = ("month", "iso_year", "iso_week", "y", "x")
    ndvi = images().select(*keys, ndvi=(nir - red) / (nir + red), field_id=fields)
    value = col("ndvi")
    monthly = ndvi.group_by("month", "y", "x").agg(
        ndvi_max=value.max(), observations=value.count().cast("uint16")
    )
    weekly = ndvi.group_by("iso_year", "iso_week", "field_id").agg(
        mean_ndvi=value.mean(), pixels=value.count()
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
    assert verbs == ["read_geotiff", "select", "select", "group_by", "group_by", "group_by"]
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
        "read_geotiff",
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
    assert repr(renamed) == "<Dataset read_geotiff -> select -> rename -> drop: y, x, r>"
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
    renamed = images().select("month", a=col("red"))
    assert repr(renamed) == "<Dataset read_geotiff -> select: month, a>"
    assert repr(nt.read_parquet("input").filter(col("a") > 0)) == "<Dataset read_parquet -> filter>"


WINDOW = nt.Window(0, 0, 8, 8)


def read(bands: Any = None, items: Any = SCENES, window: Any = WINDOW, **red: Any) -> nt.Dataset:
    """What ``read_geotiff`` makes of one mistake; ``red`` has further arguments of the band red."""
    bands = {"red": nt.Band("red", **red)} if bands is None else bands
    return nt.read_geotiff(Images(items, bands), window=window)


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
    (lambda: labelled.group_by("f").agg(n=col("nir").count()), ValueError, "agg: n: there is no column nir"),
    (lambda: labelled.group_by("f").agg(n=nt.count()).filter(value > 1), ValueError, "filter: there is no column red; the columns are f, n"),
    (lambda: read({"red": nt.Band("rde")}), ValueError, "read_geotiff: red: the items have no column rde; their columns are month,"),
    (lambda: nt.Sentinel2(["S2B_14TPL_20230517_0_L2A"], ["scl"]), ValueError, "Sentinel2: there is no band scl; the bands are coastal,"),
    (lambda: nt.Sentinel2(["S2B_14TPL_20230517_0_L2A"], ["red", "red"]), ValueError, "Sentinel2: the band red is there twice"),
    (lambda: rows.select("a", a=value), ValueError, "select: there are two columns a"),
    (lambda: rows.group_by("a", "a"), ValueError, "group_by: there are two columns a"),
    (lambda: rows.group_by("a").agg(a=nt.count()), ValueError, "agg: there are two columns a"),
    (lambda: read({"month": nt.Band("red")}), ValueError, "read_geotiff: there are two columns month"),
    (lambda: read({"x": nt.Band("red")}), ValueError, "read_geotiff: there are two columns x"),
    (lambda: read(items=SCENES.append_column("y", [[1, 2]])), ValueError, "read_geotiff: there are two columns y"),
    (lambda: read(items=SCENES.append_column("red", [["c", "d"]])), ValueError, "read_geotiff: there are two columns red"),
    (lambda: pixels.drop("sck"), ValueError, "drop: there is no column sck"),
    (lambda: pixels.drop("red").filter(value > 1), ValueError, "filter: there is no column red; the columns are"),
    (lambda: rows.drop("a").group_by("a"), ValueError, "group_by: there is no column a any more"),
    (lambda: rows.rename({"a": "b"}).filter(col("a") > 1), ValueError, "filter: there is no column a any more"),
    (lambda: pixels.rename({"sck": "nir"}), ValueError, "rename: there is no column sck"),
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
    (lambda: read({"red": nt.Band("iso_week")}), ValueError, "read_geotiff: red: the column iso_week is int64; it must hold addresses"),
    # Dimensions.
    (lambda: images(16).select(f=fields), ValueError, r"select: f: the raster has the shape \(8, 8\), the window \(16, 16\)"),
    (lambda: labelled.group_by("month", "y").agg(n=nt.count()).write_zarr("o"), ValueError, "write_zarr: the keys month, y leave out 1 of the 2 dimensions"),
    (lambda: labelled.group_by("f").agg(n=nt.count()).write_zarr("o"), ValueError, "write_zarr: the keys f leave out 2 of"),
    (lambda: pixels.write_zarr("o"), ValueError, "write_zarr: only the result of group_by"),
    (lambda: read(window=nt.Window(0, 0, 0, 8)), ValueError, "read_geotiff: Window"),
    (lambda: read(window=nt.Window(-1, 0, 8, 8)), ValueError, "read_geotiff: Window"),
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
    (lambda: nt.read_geotiff(SCENES, window=WINDOW), TypeError, "read_geotiff: expected an ImageSource"),
    (lambda: read(items={"red": ["a"]}), TypeError, "read_geotiff: items.* returned no pyarrow.Table"),
    (lambda: read(["red"]), TypeError, "read_geotiff: bands.* returned no mapping"),
    (lambda: read({}), ValueError, "read_geotiff: there are no bands"),
    (lambda: read({"red": "red"}), TypeError, "read_geotiff: red: expected a nautilus.Band"),
    (lambda: read({1: nt.Band("red")}), TypeError, "read_geotiff: expected the name of a column"),
    (lambda: read(sample=0), ValueError, "read_geotiff: red: there is no sample 0"),
    (lambda: read(sample=2**16), ValueError, "read_geotiff: red: there is no sample 65536"),
    (lambda: read(sample=1.5), TypeError, "read_geotiff: red: "),
    (lambda: read(missing="0"), TypeError, "read_geotiff: red: expected a number"),
    (lambda: read(scale="0.1"), TypeError, "read_geotiff: red: expected a number"),
    (lambda: read(window=(0, 0, 8, 8)), TypeError, "read_geotiff: window: expected a nautilus.Window"),
    (lambda: read(window=nt.Window(0, 0, 8.5, 8)), TypeError, "read_geotiff: "),
    (lambda: read(items=SCENES.slice(0, 0)), ValueError, "read_geotiff: there are no items"),
    (lambda: read(items=pa.table({"red": ["a", None]})), ValueError, "read_geotiff: red: 1 items have no address in red"),
    (lambda: nt.Sentinel2("S2B_14TPL_20230517_0_L2A", ["red"]), TypeError, "Sentinel2: scenes is a list"),
    (lambda: nt.Sentinel2(["S2B_14TPL_20230517_0_L2A"], "red"), TypeError, "Sentinel2: bands is a list"),
    (lambda: nt.Sentinel2(["S2B_14TPL_20230517_0_L2A", "S2A_13TGF_20230519_0_L2A"], ["red"]), ValueError, "Sentinel2: the scenes are of the tiles 13TGF, 14TPL"),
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


@pytest.mark.parametrize(
    "name",
    [
        "S2B_14TPL_20230517_0_L1C",
        "S2B_14TPL_20230230_0_L2A",  # No such day.
        "S2B_014TPL_20230517_0_L2A",
        "S2B_MSIL2A_20230517T172909_N0509_R055_T14TPL_20230517T213455",
        "",
    ],
)
def test_what_is_no_name_of_a_scene_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="^Sentinel2: '.*' is no name of a scene such as"):
        nt.Sentinel2(["S2B_14TPL_20230517_0_L2A", name], ["red"])


def test_sentinel2_knows_the_bucket() -> None:
    scenes = ["S2B_14TPL_20230517_0_L2A", "S2A_14TPL_20221231_1_L2A"]
    found = nt.Sentinel2(scenes, ["nir08", "red"]).items()
    bucket = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs"
    folders = [f"{bucket}/14/T/PL/2023/5/{scenes[0]}", f"{bucket}/14/T/PL/2022/12/{scenes[1]}"]
    assert found.to_pydict() == {
        "scene": scenes,
        "date": [datetime.date(2023, 5, 17), datetime.date(2022, 12, 31)],
        "month": ["2023-05", "2022-12"],
        "iso_year": [2023, 2022],
        "iso_week": [20, 52],
        "nir08": [f"{folder}/B8A.tif" for folder in folders],
        "red": [f"{folder}/B04.tif" for folder in folders],
    }
    types = {field.name: str(field.type) for field in found.schema}
    assert types["date"] == "date32[day]" and types["iso_year"] == types["iso_week"] == "int32"


def test_sentinel2_reads_a_copy_of_the_bucket() -> None:
    # A zone of one digit has no leading zero, neither in the name nor in the folder.
    source = nt.Sentinel2(["S2B_2VMJ_20260629_0_L2A"], ["swir22"], root="/copy/")
    [address] = source.items()["swir22"].to_pylist()
    assert address == ("/copy/sentinel-s2-l2a-cogs/2/V/MJ/2026/6/S2B_2VMJ_20260629_0_L2A/B12.tif")
    dataset = nt.read_geotiff(source, window=WINDOW)
    [node] = nodes(dataset)
    band = {"name": "swir22", "image": "swir22", "sample": 1, "missing": 0}
    assert node["read_geotiff"]["bands"] == [band]
    assert repr(dataset).endswith(": scene, date, month, iso_year, iso_week, swir22, y, x>")


def test_bands_of_one_image_and_their_scales() -> None:
    items = pa.table({"flight": ["may"], "image": ["may.tif"]})
    bands = {
        "red": nt.Band("image"),
        "nir": nt.Band("image", sample=4, missing=-9999, scale=0.5, offset=-1),
        "heat": nt.Band("image", sample=5, missing=math.nan, offset=273.15),
    }
    dataset = nt.read_geotiff(Images(items, bands), window=WINDOW)
    # The addresses are no column.
    assert dataset._columns is not None and list(dataset._columns) == [
        *("flight", "red", "nir", "heat", "y", "x")
    ]
    assert [dataset._columns[name].type for name in bands] == [None, "float32", "float32"]

    nir = col("nir").cast("float32") * 0.5 + -1
    heat = col("heat").cast("float32") * 1.0 + 273.15
    used = dataset.select("flight", total=col("nir") + col("heat"), stored=col("red"))
    read, scaled, _ = nodes(used)
    assert read["read_geotiff"] == {
        "items": 0,
        "bands": [
            {"name": "red", "image": "image", "sample": 1},
            {"name": "nir", "image": "image", "sample": 4, "missing": -9999},
            {"name": "heat", "image": "image", "sample": 5, "missing": "NaN"},
        ],
        "window": {"row": 0, "column": 0, "height": 8, "width": 8},
    }
    assert {c["name"]: c["value"] for c in scaled["select"]["columns"]} == {
        "flight": {"column": "flight"},
        "red": {"column": "red"},
        "nir": nir.document,
        "heat": heat.document,
    }


def test_outputs_of_one_dataset_of_images_share_its_table() -> None:
    source = nt.Sentinel2(["S2B_14TPL_20230517_0_L2A"], ["red"])

    def outputs(one: nt.Dataset, two: nt.Dataset) -> list[nt.Output]:
        largest = {"largest": value.max()}
        return [
            one.group_by("month").agg(**largest).write_parquet("a"),
            two.group_by("scene").agg(**largest).write_parquet("b"),
        ]

    dataset = nt.read_geotiff(source, window=WINDOW)
    assert len(_dataset._plan(outputs(dataset, dataset))[1]) == 1
    again = nt.read_geotiff(source, window=WINDOW)
    assert len(_dataset._plan(outputs(dataset, again))[1]) == 2


def test_what_is_not_known_yet_is_not_refused() -> None:
    a, b = col("a"), col("b")
    unknown = nt.read_zarr("input").filter((a > b) & (a + b != 0.5)).select("a", c=a * 0.5 - b)
    unknown.group_by("a").agg(m=col("c").mean(), n=(col("c") + col("a")).count()).write_zarr("out")
    # A band's type is in its file; the cloud cover of a scene is a float and constant in an item, so it may be a key.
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
