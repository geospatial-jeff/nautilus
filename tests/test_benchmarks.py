"""The synthetic inputs and the built-in pipelines: deterministic, scaled by the environment, and right."""

import pathlib
import subprocess
import sys
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
import pytest
import zarr

from nautilus import benchmarks
from nautilus.pipelines import EXAMPLES, load_pipeline
from nautilus.testing import value_digest

DAYS, NLAT, NLON = 2, 19, 36


@pytest.fixture(autouse=True)
def folder(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    scale = {"BENCH_ROWS": 8000, "BENCH_BATCH": 1000, "BENCH_KEYS": 50, "BENCH_DIR": tmp_path}
    scale |= {"GEO_DAYS": DAYS, "GEO_NLAT": NLAT, "GEO_NLON": NLON, "GEO_BATCH": 500}
    for name, value in scale.items():
        monkeypatch.setenv(f"NAUTILUS_{name}", str(value))
    monkeypatch.delenv("NAUTILUS_BENCH_SKEW", raising=False)
    return tmp_path


def rows_of(name: str) -> dict[object, dict[str, object]]:
    """The result of a built-in pipeline by its first column, which is the key."""
    found = load_pipeline(name).collect()  # type: ignore[union-attr]
    return {next(iter(row.values())): row for row in found.to_pylist()}


def grid(name: str) -> np.ndarray:
    path = benchmarks.grid_zarr(n_days=DAYS, nlat=NLAT, nlon=NLON)
    return np.asarray(zarr.open_group(path, mode="r")[name][:])


def test_params_read_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    assert benchmarks.bench_params() == {"rows": 8000, "batch_rows": 1000, "key_cardinality": 50}
    monkeypatch.setenv("NAUTILUS_BENCH_ROWS", "many")
    with pytest.raises(ValueError, match="NAUTILUS_BENCH_ROWS must be a whole number, not 'many'"):
        benchmarks.bench_params()


def test_an_input_is_written_once_per_scale(folder: pathlib.Path) -> None:
    path = benchmarks.keyed_rows(rows=2500, batch_rows=1000, key_cardinality=4)
    written = path.stat().st_mtime_ns
    file = pq.ParquetFile(path)
    assert [file.metadata.row_group(at).num_rows for at in range(3)] == [1000, 1000, 500]
    assert file.read()["key"].to_pylist() == [at % 4 for at in range(2500)]
    assert benchmarks.keyed_rows(rows=2500, batch_rows=1000, key_cardinality=4) == path
    assert path.stat().st_mtime_ns == written
    benchmarks.keyed_rows(rows=2500, batch_rows=1000, key_cardinality=5)
    assert len(list(folder.iterdir())) == 2


@pytest.mark.parametrize("skew", [0.5, 1.0, 1.2])
def test_skew_concentrates_rows_on_a_few_hot_keys(skew: float) -> None:
    path = benchmarks.keyed_rows(rows=32_000, batch_rows=4000, key_cardinality=200, skew=skew)
    counts = Counter(pq.read_table(path)["key"].to_pylist())
    assert min(counts) >= 0 and max(counts) < 200 and len(counts) > 100
    assert counts[0] > counts[10] > counts[150]


def test_both_grids_hold_the_same_temperatures() -> None:
    rows = pq.read_table(
        benchmarks.grid_parquet(n_days=DAYS, nlat=NLAT, nlon=NLON, rows_per_batch=500)
    )
    cells = grid("temperature")
    assert cells.shape == (24 * DAYS, NLAT, NLON)
    assert np.array_equal(rows["value"].to_numpy(), cells.ravel())
    assert np.array_equal(cells * 64, np.round(cells * 64)), "their sums would not be exact"
    assert rows["gid"][:3].to_pylist() == [0, 24, 48]


def test_keyed_pipelines_count_every_row() -> None:
    assert {row["count"] for row in rows_of("bench-keyed").values()} == {8000 // 50}
    skewed = rows_of("bench-skew")
    assert sum(int(str(row["count"])) for row in skewed.values()) == 8000


def test_geo_pipelines_equal_numpy() -> None:
    cells, latitude = grid("temperature").astype(np.float64), np.linspace(90, -90, NLAT)
    zonal = rows_of("bench-geo-zonal")
    assert [zonal[at]["mean_k"] for at in latitude] == list(cells.mean(axis=(0, 2)))

    hours = cells.reshape(DAYS, 24, -1).mean(axis=0).T.ravel()  # by cell, then by hour
    climatology = rows_of("bench-geo-climatology")
    assert [climatology[gid]["mean_k"] for gid in range(hours.size)] == list(hours)

    red, nir = grid("red"), grid("nir")
    ndvi = ((nir - red) / (nir + red)).mean(axis=(0, 2), dtype=np.float64)
    found = rows_of("bench-geo-ndvi")
    assert [found[at]["mean_ndvi"] for at in latitude] == pytest.approx(ndvi)

    longitude = np.arange(NLON) * 360 / NLON
    regions = rows_of("bench-geo-zonal-vector")
    for number, (_, south, north, west, east) in enumerate(benchmarks.GEO_REGIONS):
        inside = (latitude >= south) & (latitude <= north)
        along = (longitude >= west) & (longitude <= east)
        assert regions[number]["mean_k"] == pytest.approx(cells[:, inside][:, :, along].mean())
    assert len(regions) == len(benchmarks.GEO_REGIONS)


def test_readings_leaves_out_the_missing_value() -> None:
    assert rows_of("readings") == {
        1: {"station": 1, "mean": 5.0, "measured": 4, "rows": 4},
        2: {"station": 2, "mean": 35.5 / 3, "measured": 3, "rows": 4},
        3: {"station": 3, "mean": 21.0, "measured": 4, "rows": 4},
    }


@pytest.mark.parametrize("name", [name for name in EXAMPLES if name.startswith("bench-")])
def test_benchmark_pipelines_are_deterministic(
    name: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = value_digest(load_pipeline(name).collect(threads=1))  # type: ignore[union-attr]
    monkeypatch.setenv("NAUTILUS_BENCH_DIR", str(tmp_path / "again"))  # so the input is new too
    again = value_digest(load_pipeline(name).collect(threads=4))  # type: ignore[union-attr]
    # Of the mean NDVI the last bits can depend on the order in which threads add.
    assert again.close_to(first) if name == "bench-geo-ndvi" else again == first


def test_built_in_pipelines_need_no_numpy() -> None:
    # The Docker image and an installed wheel do not have it.
    code = """
import sys
sys.modules.update(numpy=None, zarr=None, rasterio=None)
from nautilus.pipelines import EXAMPLES, load_pipeline
from nautilus.value_digest import value_digest
for name in EXAMPLES:
    if name != "sentinel2-ndvi":
        value_digest(load_pipeline(name).run())
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
