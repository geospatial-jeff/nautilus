"""The Sentinel-2 NDVI example. The lookup of the image addresses is injected (a resolver that returns the paths of small
made-up images), so these run hermetically; one opt-in test (``-m network``) reads a real scene from the public bucket.

The example is loaded by file path, because ``examples/`` is not an installed package.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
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


def _write(folder: Path, scenes: dict[str, Scene], *, nodata: int | None = 0) -> None:
    """The images of the scenes, under the names that :func:`_resolver` gives."""
    for item, bands in scenes.items():
        for path, pixels in zip(_resolver(folder)(item), bands, strict=True):
            with rasterio.open(
                path,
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


def _resolver(folder: Path) -> Callable[[str], tuple[str, str]]:
    return lambda item: (str(folder / f"{item}-red.tif"), str(folder / f"{item}-nir.tif"))


def _run(folder: Path, scenes: dict[str, Scene], **arguments: Any) -> dict[str, Any]:
    means = s2.sentinel2_ndvi(list(scenes), resolver=_resolver(folder), window=WINDOW)
    return {row["item_id"]: row for row in means.collect(**arguments).to_pylist()}


@pytest.mark.parametrize("nodata", [0, None])
def test_mean_ndvi_is_pixel_weighted_and_masks_fill(tmp_path: Path, nodata: int | None) -> None:
    # The fill covers most of one tile, so a mean of the means of tiles would differ from numpy's.
    red, nir = np.random.default_rng(1).integers(1, 9000, (2, SIZE, SIZE), dtype=np.uint16)
    red[:200, :250] = nir[:200, :250] = 0
    red[300, 300] = 0
    scenes = {"ITEM_A": (red, nir)}
    _write(tmp_path, scenes, nodata=nodata)
    row = _run(tmp_path, scenes)["ITEM_A"]
    valid = (red != 0) & (nir != 0)
    r, n = red[valid].astype("float32"), nir[valid].astype("float32")
    assert row["mean_ndvi"] == pytest.approx(((n - r) / (n + r)).mean(dtype="float64"), abs=1e-9)
    assert row["valid_count"] == valid.sum() == SIZE * SIZE - 200 * 250 - 1


def test_threads_do_not_change_the_result(tmp_path: Path) -> None:
    scenes = {"ITEM_A": _uniform_scene(4000, 2000)}  # NDVI = 2000/6000 = 1/3
    _write(tmp_path, scenes)
    one = _run(tmp_path, scenes, threads=1)["ITEM_A"]
    three = _run(tmp_path, scenes, threads=3)["ITEM_A"]
    assert one["mean_ndvi"] == pytest.approx(1 / 3)
    assert three["mean_ndvi"] == pytest.approx(one["mean_ndvi"])
    assert three["valid_count"] == one["valid_count"] == SIZE * SIZE


def test_multiple_items_each_get_their_own_mean(tmp_path: Path) -> None:
    scenes = {
        "GREEN": _uniform_scene(8000, 2000),  # NDVI 6000/10000 = 0.6 (vegetated)
        "WATER": _uniform_scene(1000, 1200),  # NDVI -200/2200 < 0 (water/built)
        "FILL": _uniform_scene(0, 0),
    }
    _write(tmp_path, scenes)
    rows = _run(tmp_path, scenes)
    assert set(rows) == {"GREEN", "WATER"}  # a scene of fill has no pixel to average
    assert rows["GREEN"]["mean_ndvi"] == pytest.approx(0.6)
    assert rows["WATER"]["mean_ndvi"] == pytest.approx(-200 / 2200)


def test_the_program_prints_or_writes_the_means(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path, {"GREEN": _uniform_scene(8000, 2000)})
    monkeypatch.setattr(s2, "resolve_sentinel2_assets", _resolver(tmp_path))
    arguments = ["sentinel2_ndvi.py", "GREEN", "--window", "0", "0", str(SIZE), str(SIZE)]
    monkeypatch.setattr(sys, "argv", arguments)
    s2.main()
    assert capsys.readouterr().out == "GREEN: mean NDVI 0.6000 over 262144 pixels\n"

    means = tmp_path / "means.parquet"
    monkeypatch.setattr(sys, "argv", [*arguments, "--write", str(means)])
    s2.main()
    [row] = pq.read_table(means).to_pylist()
    assert row["mean_ndvi"] == pytest.approx(0.6)
    assert "GREEN" not in capsys.readouterr().out


@pytest.mark.network
def test_real_sentinel2_scene_mean_is_in_range() -> None:
    # End-to-end against the STAC API and the public bucket, at full native resolution (a heavy scene).
    [row] = s2.sentinel2_ndvi().collect().to_pylist()
    assert row["valid_count"] > 0
    assert -1.0 <= row["mean_ndvi"] <= 1.0
