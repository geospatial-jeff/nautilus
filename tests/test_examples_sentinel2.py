"""The Sentinel-2 NDVI example on small made-up images, so no test needs the network.

The example is loaded by file path, because ``examples/`` is not an installed package.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio

import nautilus as nt

_PATH = Path(__file__).resolve().parent.parent / "examples" / "sentinel2_ndvi.py"
_spec = importlib.util.spec_from_file_location("sentinel2_example", _PATH)
assert _spec and _spec.loader
s2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s2)

SIZE = 512
WINDOW = nt.Window(0, 0, SIZE, SIZE)

Scene = tuple[np.ndarray, np.ndarray]


def _uniform_scene(nir: int, red: int) -> Scene:
    """A scene whose every pixel has the same NDVI."""
    return np.full((SIZE, SIZE), red, np.uint16), np.full((SIZE, SIZE), nir, np.uint16)


def _write(folder: Path, scenes: dict[str, Scene], *, nodata: int | None = 0) -> str:
    """The images of the scenes, and the Parquet file that names them."""
    rows = []
    for item, bands in scenes.items():
        row = {"item_id": item}
        for band, pixels in zip(("red", "nir"), bands, strict=True):
            row[band] = str(folder / f"{item}-{band}.tif")
            with rasterio.open(
                row[band],
                "w",
                driver="COG",
                count=1,
                height=SIZE,
                width=SIZE,
                dtype="uint16",
                nodata=nodata,
                transform=rasterio.transform.from_origin(0, 0, 10, 10),
                BLOCKSIZE=256,
                COMPRESS="DEFLATE",
                PREDICTOR="YES",
                OVERVIEWS="NONE",
            ) as file:
                file.write(pixels, 1)
        rows.append(row)
    path = folder / "scenes.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    return str(path)


def _run(scenes: str, **arguments: Any) -> dict[str, Any]:
    means = s2.sentinel2_ndvi(scenes, window=WINDOW).collect(**arguments)
    return {row["item_id"]: row for row in means.to_pylist()}


@pytest.mark.parametrize("nodata", [0, None])
def test_mean_ndvi_is_pixel_weighted_and_masks_fill(tmp_path: Path, nodata: int | None) -> None:
    # The fill covers most of one tile, so a mean of the means of tiles would differ from numpy's.
    red, nir = np.random.default_rng(1).integers(1, 9000, (2, SIZE, SIZE), dtype=np.uint16)
    red[:200, :250] = nir[:200, :250] = 0
    red[300, 300] = 0
    row = _run(_write(tmp_path, {"ITEM_A": (red, nir)}, nodata=nodata))["ITEM_A"]
    valid = (red != 0) & (nir != 0)
    r, n = red[valid].astype("float32"), nir[valid].astype("float32")
    assert row["mean_ndvi"] == pytest.approx(((n - r) / (n + r)).mean(dtype="float64"), abs=1e-9)
    assert row["valid_count"] == valid.sum() == SIZE * SIZE - 200 * 250 - 1


def test_threads_do_not_change_the_result(tmp_path: Path) -> None:
    scenes = _write(tmp_path, {"ITEM_A": _uniform_scene(4000, 2000)})  # NDVI = 2000/6000 = 1/3
    one, three = _run(scenes, threads=1)["ITEM_A"], _run(scenes, threads=3)["ITEM_A"]
    assert one["mean_ndvi"] == pytest.approx(1 / 3)
    assert three["mean_ndvi"] == pytest.approx(one["mean_ndvi"])
    assert three["valid_count"] == one["valid_count"] == SIZE * SIZE


def test_multiple_items_each_get_their_own_mean(tmp_path: Path) -> None:
    rows = _run(
        _write(
            tmp_path,
            {
                "GREEN": _uniform_scene(8000, 2000),  # NDVI 6000/10000 = 0.6 (vegetated)
                "WATER": _uniform_scene(1000, 1200),  # NDVI -200/2200 < 0 (water/built)
                "FILL": _uniform_scene(0, 0),
            },
        )
    )
    assert set(rows) == {"GREEN", "WATER"}  # a scene of fill has no pixel to average
    assert rows["GREEN"]["mean_ndvi"] == pytest.approx(0.6)
    assert rows["WATER"]["mean_ndvi"] == pytest.approx(-200 / 2200)


def test_the_program_prints_or_writes_the_means(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    scenes = _write(tmp_path, {"GREEN": _uniform_scene(8000, 2000)})
    arguments = ["sentinel2_ndvi.py", scenes, "--window", "0", "0", str(SIZE), str(SIZE)]
    monkeypatch.setattr(sys, "argv", arguments)
    s2.main()
    assert capsys.readouterr().out == "GREEN: mean NDVI 0.6000 over 262144 pixels\n"

    means = tmp_path / "means.parquet"
    monkeypatch.setattr(sys, "argv", [*arguments, "--write", str(means)])
    s2.main()
    [row] = pq.read_table(means).to_pylist()
    assert row["mean_ndvi"] == pytest.approx(0.6)
    assert "GREEN" not in capsys.readouterr().out
