"""The inputs that ``nautilus.testing`` writes: other programs read the same values from them, and so does the engine."""

import array
import pathlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
import zarr

from nautilus import col, count
from nautilus.testing import (
    assert_same_values,
    batch,
    from_arrays,
    from_batches,
    from_images,
    op_counter,
)
from nautilus.testing._files import write_tiff


def test_batch_takes_lists_and_arrays() -> None:
    rows = batch(a=[1, None], b=pa.array([1, 2], pa.int8()), c=np.array([0.5, 1.5], np.float32))
    assert [str(field.type) for field in rows.schema] == ["int64", "int8", "float"]


def test_a_batch_is_a_row_group(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "in.parquet"
    rows = from_batches(path, batch(k=[1, 2]), batch(k=[2]))
    assert pq.ParquetFile(path).num_row_groups == 2
    result = rows.count_by("k").run()
    assert_same_values(result, [batch(k=[1, 2], count=[1, 2])])
    assert op_counter(result.telemetry, "scan", "operator.rows_in") == 3
    with pytest.raises(ValueError, match="at least one batch"):
        from_batches(path)


@pytest.mark.parametrize("chunks", [None, (1, 3, 4), (1, 2, 4), (2, 2, 3), (3, 3, 4)])
def test_arrays_have_their_values_in_any_chunks(
    tmp_path: pathlib.Path, chunks: tuple[int, ...] | None
) -> None:
    cells = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    rows = from_arrays(
        tmp_path / "z",
        {"value": cells},
        dimensions=("time", "lat", "lon"),
        coordinates={"lat": array.array("d", [10.0, 0.0, -10.0])},
        chunks=chunks,
        missing=5.0,
    )
    assert np.array_equal(zarr.open_group(tmp_path / "z", mode="r")["value"][:], cells)
    found = rows.group_by("lat").agg(total=col("value").sum(), n=col("value").count())
    cells[0, 1, 1] = 0  # the 5 is missing
    totals = cells.sum(axis=(0, 2), dtype=np.float64)
    assert_same_values(found.run(), [batch(lat=[10.0, 0.0, -10.0], total=totals, n=[8, 7, 8])])


def test_arrays_must_fit_together(tmp_path: pathlib.Path) -> None:
    two = {"a": np.zeros((2, 2)), "b": np.zeros((2, 3))}
    with pytest.raises(ValueError, match="arrays of one shape"):
        from_arrays(tmp_path / "a", two, dimensions=("y", "x"))
    with pytest.raises(ValueError, match="differ in length"):
        from_arrays(tmp_path / "b", {"a": np.zeros((2, 2))}, dimensions=("y",))
    with pytest.raises(TypeError, match="integers or floats"):
        from_arrays(tmp_path / "c", {"a": np.zeros((2, 2), complex)}, dimensions=("y", "x"))


@pytest.mark.parametrize("kind", ["uint8", "uint16", "int16", "int64", "float32", "float64"])
@pytest.mark.parametrize("shape", [(16, 16), (5, 7), (40, 33)])
def test_an_image_has_its_pixels(tmp_path: pathlib.Path, kind: str, shape: tuple[int, int]) -> None:
    pixels = np.random.default_rng(1).integers(0, 200, shape).astype(kind)
    write_tiff(tmp_path / "a.tif", pixels, nodata=7)
    with rasterio.open(tmp_path / "a.tif") as image:
        assert np.array_equal(image.read(1), pixels)
        assert (image.nodata, image.dtypes) == (7, (kind,))
    with pytest.raises(ValueError, match="b.tif: expected an image with two dimensions"):
        write_tiff(tmp_path / "b.tif", pixels[0])


def test_images_become_rows(tmp_path: pathlib.Path) -> None:
    red = [np.full((20, 20), 3, np.uint16), np.full((20, 20), 5, np.uint16)]
    red[1][0, :4] = 0
    items = {"month": ["2023-05", "2023-06"], "red": red}
    rows = from_images(tmp_path, items, bands=["red"], missing=0)
    found = rows.group_by("month").agg(n=col("red").count(), rows=count(), top=col("red").max())
    top = pa.array([3, 5], pa.uint16())
    expected = batch(month=items["month"], n=[400, 396], rows=[400, 400], top=top)
    assert_same_values(found.run(), [expected])
