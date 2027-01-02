"""The Python that the pages of ``docs/`` show runs, and prints what they say it prints.

The Python blocks of a page run from top to bottom as one program, in a folder that holds the files of
:func:`inputs`. What a page claims beside its code is compared:

- a comment ``# [{...}, ...]`` in the lines below a statement: the rows of its value, in any order;
- a ``text`` block that directly follows a Python block: what the Python block printed. With
  ``<!-- the numbers differ from run to run -->`` between the two, every number stands for any number, however wide.

A block that includes a file of ``examples/`` is left out here, because that file has a test of its own.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import pathlib
import re
import textwrap
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
import zarr

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGES = sorted((ROOT / "docs").rglob("*.md"))
BLOCK = re.compile(
    r"^(?P<indent> *)```(?P<language>\w+)[^\n]*\n(?P<body>.*?)^(?P=indent)```", re.M | re.S
)
INCLUDE = re.compile(r'^ *--8<-- "(?P<path>[^":]+)', re.M)
# With the spaces before it, because a column of numbers is padded to one width.
NUMBER = re.compile(r" *\d+(\.\d+)?(e-?\d+)?")
ANY_NUMBER = "<!-- the numbers differ from run to run -->"


@pytest.fixture
def inputs(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The working folder, with one small input of each format. A page may write others itself.

    - ``readings.parquet``: ``station`` (int64), ``temperature`` (float64, one value null).
    - ``weather.zarr``: ``temperature`` (float32) over ``time``, ``latitude`` and ``longitude``.
    - ``scenes.parquet``: three scenes in two months with ``month``, ``week`` and the paths of their images ``red`` and
      ``nir``; and ``fields.npy``, the number of the field of each of their 1024 x 1024 pixels, 0 for none.
    - ``landsat/``: two scenes of 256 x 256 pixels, a quarter of the second without data.
    - ``may.tif`` and ``june.tif``: 64 x 64 pixels with red, green and blue in one file.
    """
    monkeypatch.chdir(tmp_path)
    temperature = [10.0, 20.0, 30.0, None, 14.0, 24.0]
    pq.write_table(
        pa.table({"station": [1, 1, 2, 2, 3, 3], "temperature": temperature}), "readings.parquet"
    )

    random = np.random.default_rng(1)
    names = ("time", "latitude", "longitude")
    cells = random.normal(280, 10, (6, 8, 12)).astype("float32")
    group = zarr.open_group("weather.zarr", mode="w")
    for name, size in zip(names, cells.shape, strict=True):
        group.create_array(name, data=np.arange(size) / 2, dimension_names=(name,))
    group.create_array("temperature", data=cells, chunks=(1, 4, 6), dimension_names=names)

    scenes = []
    for number, (month, week) in enumerate([("2023-05", 20), ("2023-05", 21), ("2023-06", 23)]):
        scene = {"month": month, "week": week}
        for band in ("red", "nir"):
            scene[band] = f"{number}-{band}.tif"
            pixels = random.integers(0, 9000, (1, 1024, 1024), dtype="uint16")
            write_image(scene[band], pixels, nodata=0)
        scenes.append(scene)
    pq.write_table(pa.Table.from_pylist(scenes), "scenes.parquet")
    np.save("fields.npy", np.arange(4, dtype="int32").reshape(2, 2).repeat(512, 0).repeat(512, 1))

    for scene, nir in (
        ("LC08_CU_016008_20230517_20230524_02", 10_000),
        ("LC09_CU_016008_20230610_20230618_02", 20_000),
    ):
        folder = pathlib.Path("landsat", scene)
        folder.mkdir(parents=True)
        for band, stored in (("B4", 9_000), ("B5", nir)):
            pixels = np.full((1, 256, 256), stored, "uint16")
            if nir == 20_000:
                pixels[:, :128, :128] = 0
            write_image(folder / f"{scene}_SR_{band}.TIF", pixels)

    for name, colours in (("may.tif", (90, 80, 70)), ("june.tif", (60, 120, 50))):
        write_image(name, np.full((64, 64, 3), colours, "uint8").transpose(2, 0, 1))


def write_image(path: str | pathlib.Path, pixels: np.ndarray, **options: Any) -> None:
    """A cloud-optimized GeoTIFF of the samples, rows and columns of ``pixels``."""
    count, height, width = pixels.shape
    with rasterio.open(
        path,
        "w",
        driver="COG",
        count=count,
        height=height,
        width=width,
        dtype=pixels.dtype,
        transform=rasterio.transform.from_origin(0, 0, 10, 10),
        BLOCKSIZE=256,
        COMPRESS="DEFLATE",
        PREDICTOR="YES",
        OVERVIEWS="NONE",
        **options,
    ) as file:
        file.write(pixels)


@pytest.mark.usefixtures("inputs")
@pytest.mark.parametrize("page", PAGES, ids=lambda page: str(page.relative_to(ROOT / "docs")))
def test_what_a_page_shows_is_true(page: pathlib.Path) -> None:
    text = page.read_text()
    names: dict[str, Any] = {"__name__": "__main__"}
    printed, end = None, 0
    for block in BLOCK.finditer(text):
        # A line of the page, so that an error points into it.
        line = text.count("\n", 0, block.start("body"))
        body = textwrap.dedent(block["body"])
        between, end = text[end : block.start()], block.end()
        if included := INCLUDE.findall(body):
            for path in included:
                assert path.startswith("examples/") and (ROOT / path).is_file(), path
            printed = None
        elif block["language"] == "python":
            with contextlib.redirect_stdout(io.StringIO()) as out:
                execute(body, names, page, line)
            printed = out.getvalue()
        else:
            if (
                block["language"] == "text"
                and printed
                and not between.replace(ANY_NUMBER, "").strip()
            ):
                said, found = body.strip(), printed.strip()
                if ANY_NUMBER in between:
                    said, found = NUMBER.sub("0", said), NUMBER.sub("0", found)
                assert found == said, f"{page.name}:{line}"
            printed = None


def execute(source: str, names: dict[str, Any], page: pathlib.Path, line: int) -> None:
    """Run one block, statement by statement, and compare the rows that comments give."""
    lines = source.splitlines()
    statements = ast.parse(source).body
    starts = [statement.lineno for statement in statements[1:]] + [len(lines) + 1]
    for statement, following in zip(statements, starts, strict=True):
        ast.increment_lineno(statement, line)
        value: Any = None
        if isinstance(statement, ast.Expr):
            value = eval(compile(ast.Expression(statement.value), str(page), "eval"), names)
        else:
            exec(compile(ast.Module([statement], []), str(page), "exec"), names)
            if isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Name):
                value = names[statement.targets[0].id]
        assert statement.end_lineno is not None
        below = [text.strip() for text in lines[statement.end_lineno - line : following - 1]]
        comment = " ".join(text.removeprefix("#").strip() for text in below)
        if comment.startswith("[{"):
            found = value.to_pylist() if isinstance(value, pa.Table) else value
            assert ordered(found) == ordered(ast.literal_eval(comment)), f"{page.name}:{line}"


def ordered(rows: list[dict[str, Any]]) -> list[str]:
    return sorted(json.dumps(row) for row in rows)
