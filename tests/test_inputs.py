"""Inputs that look ordinary and that the engine could take for something else: masks beside the pixels, bytes in another
order, images of other places, samples of other types, files without rows. Each gives the right result or is refused by
name.
"""

import dataclasses
import pathlib
from collections.abc import Mapping
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import from_origin

import nautilus as nt
from nautilus import col

pytestmark = pytest.mark.filterwarnings(
    f"ignore::{NotGeoreferencedWarning.__module__}.{NotGeoreferencedWarning.__name__}"
)

SIDE = 32
HERE = from_origin(600_000, 4_600_020, 10, 10)


@pytest.fixture(autouse=True)
def coordinate_systems(monkeypatch: pytest.MonkeyPatch) -> None:
    """Makes rasterio look them up in its own list. Where conda is active, these name conda's, of another version."""
    monkeypatch.delenv("PROJ_LIB", raising=False)
    monkeypatch.delenv("PROJ_DATA", raising=False)


def write_image(path: pathlib.Path, pixels: np.ndarray, **profile: Any) -> str:
    height, width = pixels.shape
    settings = {"tiled": True, "blockxsize": 16, "blockysize": 16, "compress": "deflate"} | profile
    size = {"height": height, "width": width, "count": 1, "dtype": pixels.dtype}
    with rasterio.open(path, "w", driver="GTiff", **size, **settings) as file:
        file.write(pixels, 1)
    return str(path)


@dataclasses.dataclass
class Images:
    """An ``ImageSource`` as a user would write it, for images with an item each."""

    files: Mapping[str, list[str]]
    named: Mapping[str, nt.Band]

    def items(self) -> pa.Table:
        first = next(iter(self.files.values()))
        return pa.table({**self.files, "item": range(len(first))})

    def bands(self) -> Mapping[str, nt.Band]:
        return self.named


def read(files: Mapping[str, list[str]], **bands: nt.Band) -> nt.Dataset:
    """A window of ``SIDE`` x ``SIDE`` pixels. Without ``bands`` each column of files is one."""
    source = Images(files, bands or {name: nt.Band(name) for name in files})
    return nt.read_geotiff(source, window=nt.Window(0, 0, SIDE, SIDE))


def pixels_per_field(image: str, labels: Any, missing: int | None = None) -> dict[int, int]:
    """How many pixels of the window lie in each field."""
    pixels = read({"red": [image]})
    fields = pixels.select("red", field=nt.raster(labels, missing=missing)).group_by("field")
    counted = fields.agg(n=col("red").count()).collect().to_pylist()
    return {row["field"]: row["n"] for row in counted}


def expected(labels: np.ma.MaskedArray, missing: int | None = None) -> dict[int, int]:
    seen, counts = np.unique(labels.compressed(), return_counts=True)
    counted = dict(zip(seen.tolist(), counts.tolist(), strict=True))
    counted.pop(missing, None)
    return counted


@pytest.fixture
def red(tmp_path: pathlib.Path) -> str:
    return write_image(tmp_path / "red.tif", np.ones((SIDE, SIDE), "uint16"))


@pytest.mark.parametrize("kind", ["int8", "uint8", "int16", ">i2", "uint16", "int32", ">u4", "int64", ">i8"])  # fmt: skip
@pytest.mark.parametrize("missing", [None, 3, 100_000])
@pytest.mark.parametrize("ends", [(), ("min",), ("max",), ("min", "max")])
def test_a_raster_leaves_out_what_a_masked_array_masks(
    red: str, kind: str, missing: int | None, ends: tuple[str, ...]
) -> None:
    random = np.random.default_rng(2)
    labels = random.integers(0, 6, (SIDE, SIDE)).astype(kind)
    # Labels at the ends of the type leave less room for one that stands for the masked cells.
    limits = np.iinfo(kind)
    for end in ends:
        labels[random.random(labels.shape) < 0.1] = getattr(limits, end)
    if kind in ("int64", ">i8") and len(ends) == 2:
        pytest.skip("no integer is left beside these labels, which is an error of numpy")
    # The same number is stored under the mask and beside it.
    masked = np.ma.masked_array(labels, random.random(labels.shape) < 0.3)
    assert pixels_per_field(red, masked, missing) == expected(masked, missing)


def test_a_raster_that_masks_nothing_or_everything(red: str) -> None:
    labels = np.arange(SIDE * SIDE, dtype="int32").reshape(SIDE, SIDE) // 512
    assert pixels_per_field(red, np.ma.masked_array(labels)) == {0: 512, 1: 512}
    assert pixels_per_field(red, np.ma.masked_array(labels, True)) == {}


def test_a_raster_that_rasterio_reads_with_its_mask(red: str, tmp_path: pathlib.Path) -> None:
    fields = np.ones((SIDE, SIDE), "int32")
    fields[:, 16:] = 0
    with rasterio.open(write_image(tmp_path / "fields.tif", fields, nodata=0)) as file:
        assert pixels_per_field(red, file.read(1, masked=True)) == {1: 512}


@pytest.mark.parametrize("kind", [">i2", ">u2", ">i4", ">u4", ">i8"])
def test_a_raster_of_big_endian_integers(red: str, kind: str) -> None:
    labels = np.repeat([[1, 2, 300, 0]], SIDE, 0).repeat(8, 1).astype(kind)
    assert pixels_per_field(red, labels, missing=300) == {0: 256, 1: 256, 2: 256}
    assert pixels_per_field(red, labels.T.copy(order="F").T) == {0: 256, 1: 256, 2: 256, 300: 256}
    # An array of another library, about which only the buffer says how it is stored.
    with pytest.raises(ValueError, match=r"^raster: .*highest byte first; pass numpy.asarray"):
        nt.raster(memoryview(labels))


def test_a_mask_in_the_file_of_an_image_is_refused(tmp_path: pathlib.Path) -> None:
    image = write_image(tmp_path / "red.tif", np.ones((SIDE, SIDE), "uint16"))
    labels = np.ones((SIDE, SIDE), "int32")
    assert pixels_per_field(image, labels) == {1: SIDE * SIDE}
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(image, "r+") as file:
        file.write_mask(np.eye(SIDE) > 0)
    assert [path.name for path in tmp_path.iterdir()] == ["red.tif"]
    with pytest.raises(NotImplementedError, match=r"^read_geotiff: .*red\.tif: a mask .*nodata"):
        pixels_per_field(image, labels)


def pixels_per_item(files: dict[str, list[str]]) -> list[int]:
    bands = list(files)
    pixels = read(files).filter(col(bands[0]) + col(bands[-1]) > 0)
    counted = pixels.group_by("item").agg(n=nt.count()).collect().sort_by("item")
    return counted["n"].to_pylist()


KINDS = ["int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "float32", "float64"]  # fmt: skip


@pytest.mark.parametrize("interleave", ["pixel", "band"])
@pytest.mark.parametrize("kind", KINDS)
def test_samples_of_every_type(tmp_path: pathlib.Path, kind: str, interleave: str) -> None:
    """Two flights with three samples a pixel, of which two are read, in tiles and in strips."""
    flights = np.random.default_rng(5).integers(0, 100, (2, 3, 40, 48)).astype(kind)
    layouts = ({"tiled": True, "blockxsize": 16, "blockysize": 16}, {"blockysize": 7})
    files = []
    for number, (pixels, layout) in enumerate(zip(flights, layouts, strict=True)):
        size = {"count": 3, "height": 40, "width": 48, "dtype": kind}
        path = tmp_path / f"{number}.tif"
        with rasterio.open(
            path, "w", driver="GTiff", interleave=interleave, compress="deflate", **size, **layout
        ) as file:
            file.write(pixels)
        files.append(str(path))
    bands = {"first": nt.Band("image"), "last": nt.Band("image", sample=3, missing=7)}
    first, last = col("first"), col("last")
    found = read({"image": files}, **bands).group_by("item")
    result = found.agg(first=first.sum(), last=last.sum(), n=last.count(), most=first.max())
    seen = flights[:, :, :SIDE, :SIDE].astype("int64")
    assert result.collect().sort_by("item").to_pylist() == [
        {
            "item": number,
            "first": red.sum(),
            "last": blue[blue != 7].sum(),
            "n": (blue != 7).sum(),
            "most": red.max(),
        }
        for number, (red, _, blue) in enumerate(seen)
    ]


def test_scale_and_offset_apply_to_stored_numbers_that_are_not_missing(
    tmp_path: pathlib.Path,
) -> None:
    stored = np.random.default_rng(6).integers(0, 5, (SIDE, SIDE), dtype="uint16") * 1000
    stored[:4] = 65535
    image = write_image(tmp_path / "red.tif", stored, nodata=65535)
    red = nt.Band("image", missing=0, scale=0.0001, offset=-0.1)
    counted = read({"image": [image]}, red=red).group_by("item")
    [row] = counted.agg(least=col("red").min(), n=col("red").count()).collect().to_pylist()
    valid = (stored != 0) & (stored != 65535)
    assert row["n"] == valid.sum()
    assert row["least"] == pytest.approx(0, abs=1e-7), "1000 is the least that is stored"


def test_a_sample_that_an_image_does_not_have_is_refused(red: str) -> None:
    pixels = read({"image": [red]}, blue=nt.Band("image", sample=3))
    with pytest.raises(ValueError, match=r"^read_geotiff: .*red\.tif: blue is sample 3"):
        pixels.group_by("item").agg(n=nt.count()).collect()


#: Another place: the transform and the coordinate system, and what the message says of it.
ELSEWHERE = {
    "a tile to the east": (from_origin(700_000, 4_600_020, 10, 10), 32613, "x 700000, y 4600020"),
    "the same numbers in the next zone": (HERE, 32614, "in EPSG:32614"),
    "half a pixel away": (from_origin(600_005, 4_600_020, 10, 10), 32613, "x 600005"),
    "the same corner with larger pixels": (from_origin(600_000, 4_600_020, 11, 11), 32613, "same ground"),
}  # fmt: skip


@pytest.mark.parametrize("place", ELSEWHERE)
def test_images_of_different_places_are_refused(tmp_path: pathlib.Path, place: str) -> None:
    ones = np.ones((SIDE, SIDE), "uint16")
    transform, system, message = ELSEWHERE[place]
    here = write_image(tmp_path / "here.tif", ones, transform=HERE, crs="EPSG:32613")
    there = write_image(tmp_path / "there.tif", ones, transform=transform, crs=f"EPSG:{system}")
    again = write_image(tmp_path / "again.tif", ones, transform=HERE, crs="EPSG:32613")
    nowhere = write_image(tmp_path / "nowhere.tif", ones)
    # Beside another item, and beside a band of the same item.
    for files in ({"red": [here, there]}, {"red": [nowhere, here], "nir": [again, there]}):
        with pytest.raises(NotImplementedError, match=r"^read_geotiff: .*there\.tif") as raised:
            pixels_per_item(files)
        assert message in str(raised.value) and "here.tif" in str(raised.value)
    assert pixels_per_item({"red": [here, nowhere, again]}) == [SIDE * SIDE] * 3


@pytest.mark.parametrize("point", [False, True])
def test_bands_of_other_resolutions_lie_on_the_same_ground(
    tmp_path: pathlib.Path, point: bool
) -> None:
    """Also if a file gives the middle of its first pixel, which differs with the size of the pixels."""
    tags = {"AREA_OR_POINT": "Point"} if point else {}
    files = {}
    for name, step in (("red", 1), ("swir", 2)):
        side = SIDE // step
        path = tmp_path / f"{name}.tif"
        place = {
            "transform": from_origin(600_000, 4_600_020, 10 * step, 10 * step),
            "crs": "EPSG:32613",
        }
        blocks = {"blockxsize": 32 // step, "blockysize": 32 // step}
        write_image(path, np.ones((side, side), "uint16"), **place, **blocks)
        with rasterio.open(path, "r+") as file:
            file.update_tags(**tags)
        files[name] = [str(path)]
    assert pixels_per_item(files) == [SIDE * SIDE]


def test_a_rotated_image_lies_where_its_matrix_says(tmp_path: pathlib.Path) -> None:
    ones = np.ones((SIDE, SIDE), "uint16")
    turned = HERE @ rasterio.Affine.rotation(30)
    paths = [
        write_image(tmp_path / f"{number}.tif", ones, transform=transform, crs="EPSG:32613")
        for number, transform in enumerate([turned, turned, HERE])
    ]
    assert pixels_per_item({"red": paths[:2]}) == [SIDE * SIDE] * 2
    with pytest.raises(NotImplementedError, match="same ground"):
        pixels_per_item({"red": paths})


@pytest.mark.parametrize("kind", ["int16", "int32", "int64", "uint32", "uint64"])
@pytest.mark.parametrize("groups", [0, 1])
def test_a_parquet_file_without_rows_changes_nothing(
    tmp_path: pathlib.Path, kind: str, groups: int
) -> None:
    table = pa.table({"key": pa.array([7, 9, 7], kind), "value": [1.0, 2.0, 3.0]})

    def write_empty(name: str) -> None:
        with pq.ParquetWriter(tmp_path / name, table.schema) as file:
            for _ in range(groups):
                file.write_table(table.slice(0, 0))

    def total() -> list[dict[str, Any]]:
        rows = nt.read_parquet(tmp_path).group_by("key").agg(total=col("value").sum())
        return rows.collect().sort_by("key").to_pylist()

    write_empty("a.parquet")
    assert total() == [], "nothing but files without rows"
    pq.write_table(table, tmp_path / "b.parquet")
    write_empty("c.parquet")
    assert total() == [{"key": 7, "total": 4.0}, {"key": 9, "total": 2.0}]


def test_a_key_that_is_null_in_every_row_makes_no_group(tmp_path: pathlib.Path) -> None:
    pq.write_table(pa.table({"key": pa.array([None, None], "int64")}), tmp_path / "a.parquet")
    assert nt.read_parquet(tmp_path).group_by("key").agg(n=nt.count()).collect().num_rows == 0
