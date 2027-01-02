"""Tests for ergonomic Python API helpers: with_columns, flexible read_geotiff, Output.run/explain,
Dataset.explain, and string daemons."""

from __future__ import annotations

import pathlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
import rasterio.transform
import zarr

import nautilus as nt
from nautilus import col


def _write_cog(path: pathlib.Path, pixels: np.ndarray, *, nodata: int | None = None) -> None:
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
        BLOCKSIZE=64,
        COMPRESS="DEFLATE",
        OVERVIEWS="NONE",
        nodata=nodata,
    ) as ds:
        ds.write(pixels)


def test_with_columns_expressions_and_raster(tmp_path: pathlib.Path) -> None:
    pq.write_table(
        pa.table({"k": [1, 1, 2], "a": [2.0, 4.0, 6.0], "b": [1.0, 3.0, 2.0]}),
        tmp_path / "data.parquet",
    )
    res = (
        nt.read_parquet(tmp_path / "data.parquet")
        .with_columns(total=col("a") + col("b"), diff=col("a") - col("b"))
        .group_by("k")
        .agg(sum_total=col("total").sum(), sum_diff=col("diff").sum())
        .collect()
        .sort_by("k")
    )
    assert res.to_pylist() == [
        {"k": 1, "sum_total": 10.0, "sum_diff": 2.0},
        {"k": 2, "sum_total": 8.0, "sum_diff": 4.0},
    ]

    with pytest.raises(ValueError, match="^with_columns: expected at least one column"):
        nt.read_parquet(tmp_path / "data.parquet").with_columns()


def test_output_and_dataset_run_explain_shortcuts(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "in.parquet"
    out1 = tmp_path / "out1.parquet"
    out2 = tmp_path / "out2.parquet"
    pq.write_table(pa.table({"k": [1, 1, 2], "v": [10.0, 20.0, 30.0]}), src)

    means = nt.read_parquet(src).group_by("k").agg(m=col("v").mean())
    assert "read Files(" in means.explain(threads=2, memory="1GB")

    output1 = means.write_parquet(out1)
    assert "output " in output1.explain(threads=2, memory="1GB")
    report1 = output1.run(threads=2, memory="1GB").telemetry
    assert report1.status == "completed"
    assert pq.read_table(out1).sort_by("k").to_pylist() == [
        {"k": 1, "m": 15.0},
        {"k": 2, "m": 30.0},
    ]

    # Single Output passed directly to nt.run / nt.plan / nt.explain.
    output2 = means.write_parquet(out2)
    assert "outputs" in nt.plan(output2)
    assert "output " in nt.explain(output2, threads=2, memory="1GB")
    report2 = nt.run(output2, threads=2, memory="1GB").telemetry
    assert report2.status == "completed"
    assert pq.read_table(out2).sort_by("k").to_pylist() == [
        {"k": 1, "m": 15.0},
        {"k": 2, "m": 30.0},
    ]


@pytest.mark.asyncio
async def test_output_run_async(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "in.parquet"
    out = tmp_path / "out.parquet"
    pq.write_table(pa.table({"k": [1, 2], "v": [3.0, 7.0]}), src)

    result = await (
        nt.read_parquet(src)
        .group_by("k")
        .agg(total=col("v").sum())
        .write_parquet(out)
        .run_async(threads=2)
    )
    assert result.telemetry.status == "completed"
    assert pq.read_table(out).sort_by("k").to_pylist() == [
        {"k": 1, "total": 3.0},
        {"k": 2, "total": 7.0},
    ]


def test_read_geotiff_single_and_multi_file_paths(tmp_path: pathlib.Path) -> None:
    may = tmp_path / "may.tif"
    june = tmp_path / "june.tif"
    _write_cog(may, np.full((3, 64, 64), [[[90]], [[80]], [[70]]], dtype="uint8"))
    _write_cog(june, np.full((3, 64, 64), [[[60]], [[120]], [[50]]], dtype="uint8"))

    # Default single band ("value") on single file.
    single = nt.read_geotiff(may).group_by().agg(mean=col("value").mean()).collect()
    assert single.to_pylist() == [{"mean": 90.0}]

    # Named band sequence (1-based samples) on single file.
    rgb = (
        nt.read_geotiff(may, bands=["red", "green", "blue"])
        .group_by()
        .agg(r=col("red").mean(), g=col("green").mean(), b=col("blue").mean())
        .collect()
    )
    assert rgb.to_pylist() == [{"r": 90.0, "g": 80.0, "b": 70.0}]

    # Multi-file sequence exposes "path" column for grouping.
    multi = (
        nt.read_geotiff([may, june], bands={"red": 1, "green": 2})
        .group_by("path")
        .agg(red=col("red").mean(), green=col("green").mean())
        .collect()
        .sort_by("path")
    )
    assert multi.to_pylist() == [
        {"path": str(june), "red": 60.0, "green": 120.0},
        {"path": str(may), "red": 90.0, "green": 80.0},
    ]


def test_read_geotiff_band_mapping_with_dtype_and_write_cog(tmp_path: pathlib.Path) -> None:
    red_path = tmp_path / "B04.tif"
    nir_path = tmp_path / "B08.tif"
    red_px = np.full((1, 64, 64), 1000, dtype="uint16")
    nir_px = np.full((1, 64, 64), 3000, dtype="uint16")
    red_px[:, :32, :32] = 0  # missing
    nir_px[:, :32, :32] = 0
    _write_cog(red_path, red_px)
    _write_cog(nir_path, nir_px)

    # Unsigned uint16 subtraction would wrap without dtype="float32"; with dtype="float32", NDVI works directly.
    ndvi_out = tmp_path / "ndvi.tif"
    (
        nt.read_geotiff({"red": red_path, "nir": nir_path}, missing=0, dtype="float32")
        .select(ndvi=(col("nir") - col("red")) / (col("nir") + col("red")))
        .write_geotiff(ndvi_out)
        .run(threads=2)
    )
    with rasterio.open(ndvi_out) as ds:
        data = ds.read(1)
        assert ds.dtypes[0] == "float32"
        assert np.isnan(data[:32, :32]).all()
        np.testing.assert_allclose(data[32:, 32:], 0.5, rtol=1e-6)


def test_read_geotiff_table_and_dict_with_zonal_and_multi_output(tmp_path: pathlib.Path) -> None:
    rows = []
    for idx, (month, r_val, n_val) in enumerate([("2023-05", 1000, 3000), ("2023-06", 2000, 6000)]):
        r_path = tmp_path / f"{idx}-red.tif"
        n_path = tmp_path / f"{idx}-nir.tif"
        _write_cog(r_path, np.full((1, 64, 64), r_val, dtype="uint16"))
        _write_cog(n_path, np.full((1, 64, 64), n_val, dtype="uint16"))
        rows.append({"month": month, "red": str(r_path), "nir": str(n_path)})
    scenes = pa.Table.from_pylist(rows)
    fields = np.arange(4, dtype="int32").reshape(2, 2).repeat(32, 0).repeat(32, 1)

    ndvi = nt.read_geotiff(scenes, bands=["red", "nir"], dtype="float32").with_columns(
        ndvi=(col("nir") - col("red")) / (col("nir") + col("red")),
        field=nt.raster(fields, missing=0),
    )
    monthly = ndvi.group_by("month", "y", "x").agg(greenest=col("ndvi").max())
    by_field = ndvi.group_by("month", "field").agg(mean=col("ndvi").mean(), n=col("ndvi").count())

    zarr_out = tmp_path / "monthly.zarr"
    pq_out = tmp_path / "fields.parquet"
    nt.run([monthly.write_zarr(zarr_out), by_field.write_parquet(pq_out)], threads=2)

    assert zarr.open_group(zarr_out)["greenest"].shape == (2, 64, 64)
    table = pq.read_table(pq_out).sort_by([("month", "ascending"), ("field", "ascending")])
    assert len(table) == 6
    assert all(pytest.approx(0.5) == r["mean"] for r in table.to_pylist())

    # Dict-of-columns + bands mapping + scale/offset.
    col_dict = {
        "month": ["2023-05", "2023-06"],
        "B4": [rows[0]["red"], rows[1]["red"]],
        "B5": [rows[0]["nir"], rows[1]["nir"]],
    }
    scaled = (
        nt.read_geotiff(
            col_dict,
            bands={"red": "B4", "nir": "B5"},
            scale=0.001,
            offset=0.0,
        )
        .group_by("month")
        .agg(red=col("red").mean())
        .collect()
        .sort_by("month")
    )
    assert scaled.to_pylist() == [
        {"month": "2023-05", "red": pytest.approx(1.0)},
        {"month": "2023-06", "red": pytest.approx(2.0)},
    ]


def test_daemons_string_parsing() -> None:
    from nautilus._dataset import _cluster

    roster, _, _ = _cluster(["worker-0:9000", "[::1]:9001", ("worker-2", 9002)])
    assert roster == [("worker-0", 9000), ("::1", 9001), ("worker-2", 9002)]
