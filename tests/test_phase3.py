"""End-to-end tests for Phase 3:

- 3A: Zarr v3 1-D coordinate array preservation, sharding_indexed read & write (CRC32C, end/start index,
  partial/missing shards), and explicit Zarr v2 rejection.
- 3B: Optional window=None on read_geotiff, arbitrary non-block-aligned GeoTIFF windows in write_zarr &
  write_geotiff, CRS + window-adjusted affine geotransform preservation into Zarr v3 (geo:transform,
  proj:code, pixel-center y/x coords) and Cloud-Optimized GeoTIFF (front-loaded IFD, Deflate tiles,
  GeoTIFF tags, multi-band, single-process & multi-process cluster).
"""

from __future__ import annotations

import os
import pathlib
import socket
import struct
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager

os.environ.pop("PROJ_LIB", None)
os.environ.pop("PROJ_DATA", None)

import numpy as np
import pyarrow as pa
import pytest
import rasterio
import zarr
from rasterio.crs import CRS
from rasterio.enums import Compression
from rasterio.transform import Affine

import nautilus as nt
from nautilus import col

pytestmark = pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")


@pytest.fixture(autouse=True)
def _clean_proj_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PROJ_LIB", raising=False)
    monkeypatch.delenv("PROJ_DATA", raising=False)


class _LocalGeoTiffSource(nt.ImageSource):
    """Minimal ImageSource backed by local paths in a PyArrow table."""

    def __init__(self, table: pa.Table, bands: dict[str, nt.Band | str]) -> None:
        self._table = table
        self._bands = {k: (v if isinstance(v, nt.Band) else nt.Band(v)) for k, v in bands.items()}

    def items(self) -> pa.Table:
        return self._table

    def bands(self) -> dict[str, nt.Band]:
        return self._bands


@contextmanager
def _workers(n: int) -> Iterator[list[tuple[str, int]]]:
    """Starts `n` local `nautilus worker` daemons on loopback ports and terminates them on exit."""
    ports: list[int] = []
    for _ in range(n):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            ports.append(s.getsockname()[1])

    secret = "phase3-test-cluster-secret-0123456789"
    env = os.environ.copy()
    env["NAUTILUS_CLUSTER_SECRET"] = secret
    old_secret = os.environ.get("NAUTILUS_CLUSTER_SECRET")
    os.environ["NAUTILUS_CLUSTER_SECRET"] = secret

    procs: list[subprocess.Popen[bytes]] = []
    try:
        for port in ports:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "nautilus",
                    "worker",
                    "--listen",
                    f"127.0.0.1:{port}",
                    "--threads",
                    "2",
                    "--memory",
                    "512MB",
                ],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            procs.append(proc)
        deadline = time.monotonic() + 10.0
        for port in ports:
            while True:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        break
                except OSError:
                    if time.monotonic() > deadline:
                        raise RuntimeError(f"worker on port {port} did not start") from None
                    time.sleep(0.05)
        yield [("127.0.0.1", p) for p in ports]
    finally:
        for proc in procs:
            proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        if old_secret is None:
            os.environ.pop("NAUTILUS_CLUSTER_SECRET", None)
        else:
            os.environ["NAUTILUS_CLUSTER_SECRET"] = old_secret


def _write_geotiff(
    path: pathlib.Path,
    data: np.ndarray,
    *,
    transform: Affine,
    crs: CRS | None,
    nodata: float | int | None = None,
    blocksize: int = 64,
) -> pathlib.Path:
    """Writes a tiled GeoTIFF with rasterio. `data` may be (H, W) or (B, H, W)."""
    if data.ndim == 2:
        data = data[np.newaxis, :, :]
    count, height, width = data.shape
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": data.dtype,
        "crs": crs,
        "transform": transform,
        "tiled": True,
        "blockxsize": blocksize,
        "blockysize": blocksize,
        "compress": "deflate",
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
    return path


# ---------------------------------------------------------------------------
# 3A: Zarr v3 coordinates, sharding_indexed read & write, Zarr v2 refusal
# ---------------------------------------------------------------------------


def test_zarr_v3_writes_and_preserves_coordinates(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "src.zarr"
    group = zarr.open_group(src, mode="w", zarr_format=3)
    times = np.array([100, 101, 102, 103], dtype="i8")
    lats = np.linspace(90.0, -90.0, 12, dtype="f8")
    lons = np.linspace(0.0, 350.0, 16, dtype="f8")
    group.create_array("time", data=times, dimension_names=("time",))
    group.create_array("latitude", data=lats, dimension_names=("latitude",))
    group.create_array("longitude", data=lons, dimension_names=("longitude",))
    rng = np.random.default_rng(42)
    temp = rng.normal(285.0, 10.0, size=(4, 12, 16)).astype("f4")
    group.create_array(
        "temperature",
        data=temp,
        chunks=(1, 6, 8),
        dimension_names=("time", "latitude", "longitude"),
    )

    # 1) Grouped reduction over time -> preserves latitude & longitude coordinates
    grouped_out = tmp_path / "grouped.zarr"
    ds = (
        nt.read_zarr(src)
        .group_by("latitude", "longitude")
        .agg(mean_t=col("temperature").mean(), max_t=col("temperature").max())
    )
    nt.run([ds.write_zarr(grouped_out)], threads=2)

    out_g = zarr.open_group(grouped_out, mode="r")
    assert set(out_g.array_keys()) == {"mean_t", "max_t", "latitude", "longitude"}
    np.testing.assert_array_equal(out_g["latitude"][:], lats)
    np.testing.assert_array_equal(out_g["longitude"][:], lons)
    np.testing.assert_allclose(out_g["mean_t"][:], temp.mean(axis=0, dtype="f8"), rtol=1e-6)
    np.testing.assert_allclose(out_g["max_t"][:], temp.max(axis=0), rtol=1e-6)

    # Read back with nautilus using the preserved coordinate arrays!
    by_lat = (
        nt.read_zarr(grouped_out)
        .group_by("latitude")
        .agg(avg=col("mean_t").mean())
        .collect(threads=2)
    )
    lat_map = dict(zip(by_lat["latitude"].to_pylist(), by_lat["avg"].to_pylist(), strict=True))
    for i, lat in enumerate(lats):
        assert lat_map[float(lat)] == pytest.approx(float(temp[:, i, :].mean(dtype="f8")), rel=1e-5)

    # 2) Ungrouped passthrough -> preserves all 3 coordinates (time, latitude, longitude)
    ungrouped_out = tmp_path / "ungrouped.zarr"
    nt.run(
        [nt.read_zarr(src).select(celsius=col("temperature") - 273.15).write_zarr(ungrouped_out)],
        threads=2,
    )
    ug = zarr.open_group(ungrouped_out, mode="r")
    assert set(ug.array_keys()) == {"celsius", "time", "latitude", "longitude"}
    np.testing.assert_array_equal(ug["time"][:], times)
    np.testing.assert_array_equal(ug["latitude"][:], lats)
    np.testing.assert_array_equal(ug["longitude"][:], lons)
    np.testing.assert_allclose(ug["celsius"][:], temp - 273.15, rtol=1e-5, atol=1e-5)


def test_zarr_v3_sharding_read_and_write_roundtrip(tmp_path: pathlib.Path) -> None:
    rng = np.random.default_rng(123)
    shape = (4, 12, 16)
    data = rng.normal(20.0, 5.0, size=shape).astype("f4")
    # Make some cells NaN and leave one shard unwritten
    data[0, 0, 0] = np.nan

    # Write sharded Zarr v3 inputs with zarr-python: index_location="end" (+crc32c) and "start"
    for loc, use_crc in [("end", True), ("start", False)]:
        src = tmp_path / f"sharded_{loc}.zarr"
        g = zarr.open_group(src, mode="w", zarr_format=3)
        g.create_array("time", data=np.arange(4, dtype="i8"), dimension_names=("time",))
        g.create_array("y", data=np.arange(12, dtype="f8") * 10.0, dimension_names=("y",))
        g.create_array("x", data=np.arange(16, dtype="f8") * 10.0, dimension_names=("x",))
        idx_codecs: list[object] = [zarr.codecs.BytesCodec()]
        if use_crc:
            idx_codecs.append(zarr.codecs.Crc32cCodec())
        sharding = zarr.codecs.ShardingCodec(
            chunk_shape=(1, 4, 4),
            codecs=[zarr.codecs.BytesCodec(), zarr.codecs.ZstdCodec(level=1)],
            index_codecs=idx_codecs,
            index_location=loc,
        )
        arr = g.create_array(
            "v",
            shape=shape,
            chunks=(2, 8, 8),
            dtype="f4",
            serializer=sharding,
            compressors=None,
            dimension_names=("time", "y", "x"),
            fill_value=np.nan,
        )
        arr.attrs["_FillValue"] = "NaN"
        # Leave shard (1, 1, 1) unwritten to verify sparse shard handling
        arr[:2, :, :] = data[:2, :, :]
        arr[2:, :8, :] = data[2:, :8, :]
        arr[2:, 8:, :8] = data[2:, 8:, :8]

        expected_arr = arr[:]

        # Read sharded Zarr v3 and write a new sharded Zarr v3 with shard_shape=(8, 8)
        out = tmp_path / f"out_sharded_{loc}.zarr"
        ds = nt.read_zarr(src).group_by("y", "x").agg(v_mean=col("v").mean(), v_max=col("v").max())
        nt.run([ds.write_zarr(out, shard_shape=[8, 8])], threads=2)

        # Verify zarr-python reads our sharded output cleanly
        og = zarr.open_group(out, mode="r")
        assert og["v_mean"].shards == (8, 8)
        assert og["v_mean"].chunks == (4, 4)
        np.testing.assert_allclose(
            og["v_mean"][:], np.nanmean(expected_arr, axis=0, dtype="f8"), rtol=1e-6, equal_nan=True
        )
        np.testing.assert_allclose(
            og["v_max"][:], np.nanmax(expected_arr, axis=0), rtol=1e-6, equal_nan=True
        )
        np.testing.assert_array_equal(og["y"][:], np.arange(12, dtype="f8") * 10.0)
        np.testing.assert_array_equal(og["x"][:], np.arange(16, dtype="f8") * 10.0)

        # Read our sharded output back with nautilus!
        back = nt.read_zarr(out).group_by().agg(overall=col("v_mean").mean()).collect(threads=2)
        expected_overall = float(np.nanmean(np.nanmean(expected_arr, axis=0, dtype="f8")))
        assert back["overall"].to_pylist()[0] == pytest.approx(expected_overall, rel=1e-5)


def test_zarr_v2_is_rejected(tmp_path: pathlib.Path) -> None:
    v2 = tmp_path / "v2.zarr"
    g = zarr.open_group(v2, mode="w", zarr_format=2)
    g.create_array("a", data=np.zeros((4, 4), dtype="f4"))
    with pytest.raises(NotImplementedError, match="Zarr format 2"):
        nt.read_zarr(v2).group_by().agg(m=col("a").mean()).collect(threads=1)


def test_zarr_invalid_shard_shape_is_refused(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "src.zarr"
    g = zarr.open_group(src, mode="w", zarr_format=3)
    g.create_array("a", data=np.ones((8, 8), dtype="f4"), chunks=(4, 4), dimension_names=("y", "x"))
    ds = nt.read_zarr(src).select(b=col("a") + 1.0)
    with pytest.raises(ValueError, match="multiple"):
        nt.run([ds.write_zarr(tmp_path / "bad.zarr", shard_shape=[6, 8])], threads=1)
    with pytest.raises(ValueError, match="dimensions"):
        nt.run([ds.write_zarr(tmp_path / "bad_rank.zarr", shard_shape=[8])], threads=1)


# ---------------------------------------------------------------------------
# 3B: Optional window=None, arbitrary windows, CRS/transform, COG outputs
# ---------------------------------------------------------------------------


def test_geotiff_optional_window_reads_full_extent(tmp_path: pathlib.Path) -> None:
    rng = np.random.default_rng(9)
    fine = rng.integers(10, 500, size=(128, 160), dtype="u2")
    coarse = rng.integers(10, 500, size=(64, 80), dtype="u2")
    t_fine = Affine(10.0, 0.0, 500_000.0, 0.0, -10.0, 4_500_000.0)
    t_coarse = Affine(20.0, 0.0, 500_000.0, 0.0, -20.0, 4_500_000.0)
    crs = CRS.from_epsg(32632)
    f_path = _write_geotiff(tmp_path / "fine.tif", fine, transform=t_fine, crs=crs, nodata=0)
    c_path = _write_geotiff(tmp_path / "coarse.tif", coarse, transform=t_coarse, crs=crs, nodata=0)

    items = pa.table({"scene": ["s1"], "fine": [str(f_path)], "coarse": [str(c_path)]})
    source = _LocalGeoTiffSource(items, {"fine": "fine", "coarse": "coarse"})

    # No `window=` argument: defaults to full 128 x 160 extent of the finest band!
    out_tif = tmp_path / "full_out.tif"
    ds = nt.read_geotiff(source).select(
        sum_band=col("fine").cast("float32") + col("coarse").cast("float32")
    )
    nt.run([ds.write_geotiff(out_tif)], threads=2)

    coarse_up = np.repeat(np.repeat(coarse, 2, axis=0), 2, axis=1)
    expected = fine.astype("f4") + coarse_up.astype("f4")
    with rasterio.open(out_tif) as src:
        assert (src.height, src.width, src.count) == (128, 160, 1)
        assert src.crs == crs
        assert src.transform == t_fine
        np.testing.assert_allclose(src.read(1), expected)


def test_unaligned_window_cog_and_zarr_matching_bands(tmp_path: pathlib.Path) -> None:
    """Tests both single-band & multi-band COG + sharded Zarr v3 from an arbitrary GeoTIFF window,
    checking exact CRS, window-adjusted affine transform, pixel-center coordinates, front-loaded
    COG IFD layout, rasterio verification, and Nautilus round-trip readback."""
    rng = np.random.default_rng(77)
    height, width = 128, 160
    t0 = Affine(10.0, 0.0, 500_000.0, 0.0, -10.0, 4_500_000.0)
    crs = CRS.from_epsg(32632)

    red0 = rng.integers(0, 1000, size=(height, width), dtype="u2")
    nir0 = rng.integers(0, 1000, size=(height, width), dtype="u2")
    red1 = rng.integers(0, 1000, size=(height, width), dtype="u2")
    nir1 = rng.integers(0, 1000, size=(height, width), dtype="u2")
    red0[20, 40] = 0
    red1[20, 40] = 0

    r0 = _write_geotiff(tmp_path / "r0.tif", red0, transform=t0, crs=crs, nodata=0, blocksize=64)
    n0 = _write_geotiff(tmp_path / "n0.tif", nir0, transform=t0, crs=crs, nodata=0, blocksize=64)
    r1 = _write_geotiff(tmp_path / "r1.tif", red1, transform=t0, crs=crs, nodata=0, blocksize=64)
    n1 = _write_geotiff(tmp_path / "n1.tif", nir1, transform=t0, crs=crs, nodata=0, blocksize=64)

    items = pa.table({"id": [0, 1], "red": [str(r0), str(r1)], "nir": [str(n0), str(n1)]})
    source = _LocalGeoTiffSource(items, {"red": "red", "nir": "nir"})

    win = nt.Window(row=13, column=29, height=77, width=83)
    red_f = col("red").cast("float32")
    nir_f = col("nir").cast("float32")
    ndvi_ds = (
        nt.read_geotiff(source, window=win)
        .select("y", "x", ndvi=(nir_f - red_f) / (nir_f + red_f), red_f=red_f)
        .group_by("y", "x")
        .agg(ndvi_max=col("ndvi").max(), red_max=col("red_f").max())
    )

    out_zarr = tmp_path / "ndvi.zarr"
    out_cog = tmp_path / "ndvi_2band.tif"
    nt.run(
        [
            ndvi_ds.write_zarr(out_zarr, shard_shape=[64, 64]),
            ndvi_ds.write_geotiff(out_cog),
        ],
        threads=2,
    )

    ys = slice(win.row, win.row + win.height)
    xs = slice(win.column, win.column + win.width)
    ndvis, reds = [], []
    for r_arr, n_arr in [(red0[ys, xs], nir0[ys, xs]), (red1[ys, xs], nir1[ys, xs])]:
        rf = np.where(r_arr == 0, np.nan, r_arr.astype("f4"))
        nf = np.where(n_arr == 0, np.nan, n_arr.astype("f4"))
        ndvis.append((nf - rf) / (nf + rf))
        reds.append(rf)
    exp_ndvi = np.fmax(ndvis[0], ndvis[1])
    exp_red = np.fmax(reds[0], reds[1])
    expected_transform = t0 @ Affine.translation(win.column, win.row)

    # 1) Zarr v3 verification
    zg = zarr.open_group(out_zarr, mode="r")
    assert zg.attrs["proj:code"] == "EPSG:32632"
    assert zg.attrs["geo:transform"] == pytest.approx(list(expected_transform)[:6])
    exp_y = expected_transform.f + (np.arange(win.height, dtype="f8") + 0.5) * expected_transform.e
    exp_x = expected_transform.c + (np.arange(win.width, dtype="f8") + 0.5) * expected_transform.a
    np.testing.assert_allclose(zg["y"][:], exp_y)
    np.testing.assert_allclose(zg["x"][:], exp_x)
    np.testing.assert_allclose(zg["ndvi_max"][:], exp_ndvi, rtol=1e-6, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(zg["red_max"][:], exp_red, rtol=1e-6, atol=1e-6, equal_nan=True)
    assert zg["ndvi_max"].shards == (64, 64)

    # 2) COG verification with rasterio
    with rasterio.open(out_cog) as src:
        assert (src.height, src.width, src.count) == (win.height, win.width, 2)
        assert src.crs == crs
        assert src.transform == expected_transform
        assert src.profile["tiled"] is True
        assert src.compression == Compression.deflate
        assert np.isnan(src.nodata)
        np.testing.assert_allclose(src.read(1), exp_ndvi, rtol=1e-6, atol=1e-6, equal_nan=True)
        np.testing.assert_allclose(src.read(2), exp_red, rtol=1e-6, atol=1e-6, equal_nan=True)

    # 3) Front-loaded COG IFD verification (Classic TIFF LE: magic 42, IFD offset == 8)
    raw_head = out_cog.read_bytes()[:8]
    byte_order, magic, ifd_offset = struct.unpack("<2sHI", raw_head)
    assert byte_order == b"II"
    assert magic == 42
    assert ifd_offset == 8

    # 4) Round-trip read back our COG via nautilus.read_geotiff(window=None)!
    rt_items = pa.table({"id": [0], "cog": [str(out_cog)]})
    rt_source = _LocalGeoTiffSource(
        rt_items, {"b1": nt.Band("cog", sample=1), "b2": nt.Band("cog", sample=2)}
    )
    rt_stats = (
        nt.read_geotiff(rt_source)
        .group_by()
        .agg(m1=col("b1").mean(), m2=col("b2").mean())
        .collect(threads=2)
    )
    assert rt_stats["m1"].to_pylist()[0] == pytest.approx(float(np.nanmean(exp_ndvi)), rel=1e-5)
    assert rt_stats["m2"].to_pylist()[0] == pytest.approx(float(np.nanmean(exp_red)), rel=1e-5)


def test_geographic_and_rotated_geotiff_metadata_preserved(tmp_path: pathlib.Path) -> None:
    # Geographic CRS (EPSG:4326)
    geo_data = np.arange(32 * 48, dtype="f4").reshape(32, 48)
    geo_t = Affine(0.25, 0.0, -10.0, 0.0, -0.25, 50.0)
    geo_crs = CRS.from_epsg(4326)
    geo_in = _write_geotiff(
        tmp_path / "geo.tif", geo_data, transform=geo_t, crs=geo_crs, blocksize=16
    )

    items = pa.table({"id": [0], "v": [str(geo_in)]})
    src = _LocalGeoTiffSource(items, {"v": "v"})
    win = nt.Window(row=5, column=7, height=20, width=30)
    geo_out = tmp_path / "geo_out.tif"
    nt.run([nt.read_geotiff(src, window=win).select("v").write_geotiff(geo_out)], threads=1)

    with rasterio.open(geo_out) as ds:
        assert ds.crs == geo_crs
        assert ds.transform == geo_t @ Affine.translation(7, 5)
        np.testing.assert_array_equal(ds.read(1), geo_data[5:25, 7:37])

    # Rotated/sheared affine transform (uses ModelTransformationTag 34264)
    rot_t = Affine(8.0, 2.0, 400_000.0, 2.0, -8.0, 5_000_000.0)
    rot_crs = CRS.from_epsg(32631)
    rot_in = _write_geotiff(
        tmp_path / "rot.tif", geo_data, transform=rot_t, crs=rot_crs, blocksize=16
    )
    rot_items = pa.table({"id": [0], "v": [str(rot_in)]})
    rot_src = _LocalGeoTiffSource(rot_items, {"v": "v"})
    rot_out = tmp_path / "rot_out.tif"
    nt.run([nt.read_geotiff(rot_src, window=win).select("v").write_geotiff(rot_out)], threads=1)

    with rasterio.open(rot_out) as ds:
        assert ds.crs == rot_crs
        assert ds.transform == pytest.approx(rot_t @ Affine.translation(7, 5))
        np.testing.assert_array_equal(ds.read(1), geo_data[5:25, 7:37])


def test_cluster_sharded_zarr_and_unaligned_cog(tmp_path: pathlib.Path) -> None:
    """Multi-process `daemons=` verification of sharded Zarr v3 + arbitrary-window multi-band COG."""
    rng = np.random.default_rng(314)
    height, width = 128, 128
    t0 = Affine(10.0, 0.0, 600_000.0, 0.0, -10.0, 4_800_000.0)
    crs = CRS.from_epsg(32631)

    r_paths, n_paths, reds, nirs = [], [], [], []
    for i in range(4):
        r = rng.integers(50, 2000, size=(height, width), dtype="u2")
        n = rng.integers(50, 2000, size=(height, width), dtype="u2")
        reds.append(r)
        nirs.append(n)
        r_paths.append(
            str(_write_geotiff(tmp_path / f"r{i}.tif", r, transform=t0, crs=crs, blocksize=64))
        )
        n_paths.append(
            str(_write_geotiff(tmp_path / f"n{i}.tif", n, transform=t0, crs=crs, blocksize=64))
        )

    items = pa.table({"id": [0, 1, 2, 3], "red": r_paths, "nir": n_paths})
    source = _LocalGeoTiffSource(items, {"red": "red", "nir": "nir"})
    win = nt.Window(row=17, column=23, height=90, width=85)

    red_f = col("red").cast("float32")
    nir_f = col("nir").cast("float32")
    ds = (
        nt.read_geotiff(source, window=win)
        .select("y", "x", ndvi=(nir_f - red_f) / (nir_f + red_f), nir_f=nir_f)
        .group_by("y", "x")
        .agg(ndvi_max=col("ndvi").max(), nir_min=col("nir_f").min())
    )

    out_zarr = tmp_path / "cluster_sharded.zarr"
    out_cog = tmp_path / "cluster_out.tif"
    with _workers(2) as daemons:
        nt.run(
            [
                ds.write_zarr(out_zarr, shard_shape=[64, 64]),
                ds.write_geotiff(out_cog),
            ],
            daemons=daemons,
            threads=2,
        )

    ys, xs = slice(17, 107), slice(23, 108)
    exp_ndvi = np.fmax.reduce(
        [
            (n[ys, xs].astype("f4") - r[ys, xs].astype("f4"))
            / (n[ys, xs].astype("f4") + r[ys, xs].astype("f4"))
            for r, n in zip(reds, nirs, strict=True)
        ]
    )
    exp_nir_min = np.fmin.reduce([n[ys, xs].astype("f4") for n in nirs])
    exp_t = t0 @ Affine.translation(23, 17)

    zg = zarr.open_group(out_zarr, mode="r")
    assert zg["ndvi_max"].shards == (64, 64)
    assert zg.attrs["proj:code"] == "EPSG:32631"
    np.testing.assert_allclose(zg["ndvi_max"][:], exp_ndvi, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(zg["nir_min"][:], exp_nir_min, rtol=1e-6, atol=1e-6)

    with rasterio.open(out_cog) as cog:
        assert (cog.height, cog.width, cog.count) == (90, 85, 2)
        assert cog.crs == crs
        assert cog.transform == exp_t
        np.testing.assert_allclose(cog.read(1), exp_ndvi, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(cog.read(2), exp_nir_min, rtol=1e-6, atol=1e-6)


def test_write_geotiff_refusals(tmp_path: pathlib.Path) -> None:
    arr = np.arange(32 * 32, dtype="u2").reshape(32, 32)
    t = Affine(10.0, 0.0, 0.0, 0.0, -10.0, 320.0)
    p0 = _write_geotiff(tmp_path / "a.tif", arr, transform=t, crs=None, blocksize=16)
    p1 = _write_geotiff(tmp_path / "b.tif", arr, transform=t, crs=None, blocksize=16)
    items = pa.table({"month": [1, 2], "v": [str(p0), str(p1)]})
    source = _LocalGeoTiffSource(items, {"v": "v"})

    # 1) Mismatched band dtypes (float32 + float64)
    ds_mixed = (
        nt.read_geotiff(source)
        .group_by("y", "x")
        .agg(m=col("v").mean(), mx=col("v").cast("float32").max())
    )
    with pytest.raises((ValueError, NotImplementedError), match="one data type"):
        nt.run([ds_mixed.write_geotiff(tmp_path / "mixed.tif")], threads=1)

    # 2) >1 group (3-D output: month x y x x)
    ds_3d = nt.read_geotiff(source).group_by("month", "y", "x").agg(m=col("v").mean())
    with pytest.raises((ValueError, NotImplementedError), match="3-D"):
        nt.run([ds_3d.write_geotiff(tmp_path / "3d.tif")], threads=1)

    # 3) Bool band unsupported in GeoTIFF
    ds_bool = nt.read_geotiff(source).group_by("y", "x").agg(flag=(col("v") > 10).any())
    with pytest.raises((ValueError, NotImplementedError), match="bool"):
        nt.run([ds_bool.write_geotiff(tmp_path / "bool.tif")], threads=1)

    # 4) Existing file is refused without clobbering
    existing = tmp_path / "exists.tif"
    existing.write_bytes(b"keep-me")
    ds_ok = nt.read_geotiff(source).group_by("y", "x").agg(m=col("v").mean())
    with pytest.raises((ValueError, OSError), match="exists"):
        nt.run([ds_ok.write_geotiff(existing)], threads=1)
    assert existing.read_bytes() == b"keep-me"
