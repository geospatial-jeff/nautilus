"""The test ``ndvi-cog`` (Phase 3): non-block-aligned Sentinel-2 window written in one scan as both
a Cloud-Optimized GeoTIFF (``write_geotiff``) and a sharded Zarr v3 group (``write_zarr(..., shard_shape=...)``)
with preserved CRS, window-adjusted affine geotransform, and 1-D pixel-center coordinates."""

from __future__ import annotations

import pathlib
import struct
from collections.abc import Mapping
from typing import Any

import numpy as np
import pyarrow as pa
import zarr

import nautilus as nt
from jobs import satellite
from jobs.common import Test, expected_path, store
from jobs.sentinel import ADDRESS, SCENES, Sentinel2, copy_images
from nautilus import col

#: Non-block-aligned window strictly inside ``satellite.WINDOW`` (4096, 4096, 6144, 6144).
WINDOW = nt.Window(4100, 4150, 2200, 2400)
#: Sentinel-2 COGs use 1024x1024 tiles, so 2048x2048 packs 2x2 chunks per Zarr v3 shard.
SHARD_SHAPE = [2048, 2048]


class _SingleCog(nt.ImageSource):
    def __init__(self, path: pathlib.Path) -> None:
        self._path = str(path)

    def items(self) -> pa.Table:
        return pa.table({"id": [0], "ndvi": [self._path]})

    def bands(self) -> Mapping[str, nt.Band]:
        return {"ndvi": nt.Band("ndvi")}


def run(folder: pathlib.Path, **options: Any) -> None:
    pixels = nt.read_geotiff(Sentinel2(SCENES, ["red", "nir"], root=ADDRESS), window=WINDOW)
    red, nir = col("red").cast("float32"), col("nir").cast("float32")
    largest = (
        pixels.select("y", "x", ndvi=(nir - red) / (nir + red))
        .group_by("y", "x")
        .agg(ndvi=col("ndvi").max())
    )
    nt.run(
        [
            largest.write_geotiff(folder / "ndvi.tif"),
            largest.write_zarr(folder / "ndvi.zarr", shard_shape=SHARD_SHAPE),
        ],
        **options,
    )


def expected_file() -> str:
    return f"{expected_path('ndvi-cog')}/ndvi_max.npy"


def difference(folder: pathlib.Path, _: None) -> str | None:
    with store().open_input_file(expected_file()) as file:
        want = np.load(file)

    # 1) Verify sharded Zarr v3 output: values, sharding, CRS, affine transform, 1-D y/x coords.
    group = zarr.open_group(folder / "ndvi.zarr", mode="r")
    arr = group["ndvi"]
    if arr.shards != tuple(SHARD_SHAPE):
        return f"expected shards {tuple(SHARD_SHAPE)}, got {arr.shards}"
    if not np.allclose(arr[:], want, rtol=0, atol=1e-6, equal_nan=True):
        return "sharded Zarr pixel values differ from expected"
    if group.attrs.get("proj:code") != "EPSG:32614":
        return f"expected proj:code EPSG:32614, got {group.attrs.get('proj:code')!r}"
    transform = group.attrs.get("geo:transform")
    if (
        not isinstance(transform, list)
        or len(transform) != 6
        or transform[0] != 10.0
        or transform[4] != -10.0
    ):
        return f"unexpected geo:transform: {transform!r}"
    if "y" not in group or "x" not in group:
        return "missing 1-D y/x coordinate arrays in Zarr output"
    if group["y"].shape != (WINDOW.height,) or group["x"].shape != (WINDOW.width,):
        return f"unexpected coordinate shapes: y={group['y'].shape}, x={group['x'].shape}"

    # 2) Verify COG output: front-loaded IFD header + round-trip read via read_geotiff(window=None).
    cog_path = folder / "ndvi.tif"
    byte_order, magic, ifd_offset = struct.unpack("<2sHI", cog_path.read_bytes()[:8])
    if (byte_order, magic, ifd_offset) != (b"II", 42, 8):
        return f"unexpected COG header: {(byte_order, magic, ifd_offset)!r}"
    rt = (
        nt.read_geotiff(_SingleCog(cog_path))
        .group_by()
        .agg(
            mean=col("ndvi").mean(),
            highest=col("ndvi").max(),
            valid=col("ndvi").count(),
        )
        .collect(threads=2)
    )
    want_valid = int(np.count_nonzero(~np.isnan(want)))
    if rt["valid"].to_pylist()[0] != want_valid:
        return f"COG valid pixel count {rt['valid'].to_pylist()[0]} != {want_valid}"
    want_mean = float(np.nanmean(want, dtype="f8"))
    if not np.isclose(rt["mean"].to_pylist()[0], want_mean, rtol=1e-5, atol=1e-6):
        return f"COG mean {rt['mean'].to_pylist()[0]} != {want_mean}"
    want_max = float(np.nanmax(want))
    if not np.isclose(rt["highest"].to_pylist()[0], want_max, rtol=0, atol=1e-6):
        return f"COG max {rt['highest'].to_pylist()[0]} != {want_max}"
    return None


TESTS = {"ndvi-cog": Test(run, difference)}


def prepare() -> None:
    copy_images(
        Sentinel2(SCENES, ["red", "nir"], root=satellite.SOURCE),
        Sentinel2(SCENES, ["red", "nir"], root=ADDRESS),
        4,
    )


def expected() -> None:
    """Derives the exact reference by slicing ``satellite-images`` monthly expected grids."""
    months = sorted(
        set(Sentinel2(SCENES, ["red", "nir"], root=ADDRESS).items()["month"].to_pylist())
    )
    r0 = WINDOW.row - satellite.WINDOW.row
    c0 = WINDOW.column - satellite.WINDOW.column
    rows = slice(r0, r0 + WINDOW.height)
    cols = slice(c0, c0 + WINDOW.width)
    slices = []
    for month in months:
        with store().open_input_file(satellite.expected_file(month)) as file:
            slices.append(np.load(file)[rows, cols])
    largest = np.fmax.reduce(slices)
    with store().open_output_stream(expected_file()) as file:
        np.save(file, largest)
