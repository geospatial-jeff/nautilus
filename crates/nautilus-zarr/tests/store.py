"""Zarr stores for the tests of nautilus-zarr, and what numpy and zarr-python say is in them.

`store.py write FOLDER` writes groups with zarr-python and the expected cells beside them, `store.py write FOLDER NAME`
only those of one function; `store.py check GROUP` reads a group that the engine wrote.
"""

import base64
import json
import pathlib
import struct
import sys

import numpy as np
import zarr

INTEGERS = ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"]
TYPES = ["bool", *INTEGERS, "float32", "float64"]


def as_xarray_writes(value: float) -> str:
    """The `_FillValue` of floats: a float64 in base64, whatever the type of the array."""
    return base64.standard_b64encode(struct.pack("<d", value)).decode()


class Cases:
    def __init__(self, folder: pathlib.Path) -> None:
        self.folder = folder
        self.cases: list[dict] = []

    def add(
        self, group: str, arrays: dict, axes: list[str] = (), missing=None, hidden=None
    ) -> None:
        """Expects the cells that zarr-python reads. `hidden` has per array the values that mean missing."""
        name = f"case{len(self.cases)}"
        opened = zarr.open_group(self.folder / group, mode="r")
        means = {}
        for array in arrays:
            cells = opened[array][...]
            valid = np.ones(cells.shape, bool)
            for value in (hidden or {}).get(array, []):
                valid &= ~np.isnan(cells) if value != value else cells != cells.dtype.type(value)
            cells.tofile(self.folder / f"{name}-{array}.values")
            valid.astype("u1").tofile(self.folder / f"{name}-{array}.valid")
            means[array] = float(cells[valid].mean(dtype="f8")) if valid.any() else None
        self.cases.append(
            {
                "group": group,
                "arrays": list(arrays),
                "axes": {axis: opened[axis][...].tolist() for axis in axes},
                "missing": missing,
                "has_missing": [array for array in arrays if (hidden or {}).get(array)],
                "means": means,
                "name": name,
            }
        )


def defaults(folder: pathlib.Path, cases: Cases) -> None:
    """Real zeros with zarr-python's default settings, which leave out a chunk of zeros."""
    group = zarr.open_group(folder / "defaults", mode="w")
    cells = np.random.default_rng(1).integers(0, 4, (30, 40)).astype("f4")
    cells[:15] = 0
    array = group.create_array("t", shape=cells.shape, dtype="f4", chunks=(10, 16))
    array[:] = cells
    stored = {p.name for p in (folder / "defaults/t/c").iterdir()}
    assert stored == {"1", "2"}, "the chunks of zeros were written"
    assert array.attrs.asdict() == {} and array.fill_value == 0
    assert np.array_equal(array[...], cells)
    cases.add("defaults", ["t"])
    # Without a word on the chunks either.
    group.create_array("auto", data=cells[:, :7])
    group = zarr.open_group(folder / "auto", mode="w")
    group.create_array("auto", data=cells[:, :7])
    cases.add("auto", ["auto"])


def declared(folder: pathlib.Path, cases: Cases) -> None:
    """Missing by an attribute or the argument, with NaN and zeros as ordinary values beside it."""
    group = zarr.open_group(folder / "declared", mode="w")
    rng = np.random.default_rng(2)
    shape, names = (5, 9, 8), ("time", "latitude", "longitude")
    for name, size in zip(names, shape, strict=True):
        group.create_array(name, data=np.arange(size) * 1.5, dimension_names=(name,), chunks=(4,))
    group["latitude"].attrs["_FillValue"] = as_xarray_writes(float("nan"))
    values = rng.choice([0.0, 1.5, -9999.0, 1e20, np.nan], shape)
    attributes = {
        "nan_text": ({"_FillValue": "NaN"}, [np.nan]),
        "nan_base64": ({"_FillValue": as_xarray_writes(float("nan"))}, [np.nan]),
        "large": ({"_FillValue": as_xarray_writes(1e20)}, [1e20]),
        "number": ({"_FillValue": -9999.0}, [-9999.0]),
        "old_name": ({"missing_value": -9999}, [-9999.0]),
        "both": ({"_FillValue": "NaN", "missing_value": [-9999, 0]}, [np.nan, -9999.0, 0.0]),
        "neither": ({"units": "K"}, []),
    }
    for name, (attrs, _) in attributes.items():
        # The first time is never written, and its cells are the fill value.
        array = group.create_array(
            name, shape=shape, dtype="f4", chunks=(2, 4, 3), dimension_names=names, attributes=attrs
        )
        array[2:] = values[2:]
    # A chunk that was never written is missing if its fill value is.
    array = group.create_array(
        "absent",
        shape=shape,
        dtype="f4",
        chunks=(2, 4, 3),
        dimension_names=names,
        fill_value=np.nan,
    )
    array.attrs["_FillValue"] = "NaN"
    array[4:] = values[4:]
    hidden = {name: found for name, (_, found) in attributes.items()} | {"absent": [np.nan]}
    axes = ["latitude", "time"]
    cases.add("declared", list(hidden), axes, hidden=hidden)
    given = {name: [*found, 1.5] for name, found in hidden.items()}
    cases.add("declared", list(hidden), axes, missing=1.5, hidden=given)
    given = {name: [*found, np.nan] for name, found in hidden.items()}
    cases.add("declared", list(hidden), missing="NaN", hidden=given)
    # Another plan of the same group, which can do without the others.
    cases.add("declared", ["large"], hidden=hidden)


def random(folder: pathlib.Path, cases: Cases) -> None:
    rng = np.random.default_rng(3)
    for number in range(60):
        name = f"random{number}"
        group = zarr.open_group(folder / name, mode="w")
        shape = tuple(int(n) for n in rng.integers(1, 12, rng.integers(1, 5)))
        chunks = tuple(int(rng.integers(1, n + 3)) for n in shape)
        hidden = {}
        for at in range(2):
            dtype = TYPES[(number * 2 + at) % len(TYPES)]
            fill = bool(rng.integers(2)) if dtype == "bool" else int(rng.integers(0, 3))
            cells = rng.integers(0, 2 if dtype == "bool" else 4, shape).astype(dtype)
            array = group.create_array(
                f"a{at}",
                shape=shape,
                dtype=dtype,
                chunks=chunks,
                fill_value=fill,
                compressors=[None, "auto", zarr.codecs.ZstdCodec(level=3, checksum=True)][
                    number % 3
                ],
            )
            # A part of the array, so that some chunks are absent and others partly written.
            part = tuple(slice(int(rng.integers(0, n + 1))) for n in shape)
            array[part] = cells[part]
            if dtype != "bool" and rng.integers(2):
                array.attrs["_FillValue"] = 2
                hidden[f"a{at}"] = [2]
        cases.add(name, ["a0", "a1"], hidden=hidden)


def consolidated(folder: pathlib.Path, cases: Cases) -> None:
    """A group whose document has a copy of those of its arrays, for a store that cannot list."""
    group = zarr.open_group(folder / "consolidated", mode="w")
    group.create_array("t", data=np.arange(12.0).reshape(3, 4), dimension_names=("y", "x"))
    group.create_array("y", data=np.arange(3), dimension_names=("y",))
    group.create_group("below").create_array("larger", data=np.zeros((50, 50)))
    cases.add("consolidated", ["t"], ["y"])
    zarr.consolidate_metadata(folder / "consolidated", zarr_format=3)


def sharded(folder: pathlib.Path, cases: Cases) -> None:
    """Sharded Zarr v3 arrays: index at end & start, with & without CRC32C, partial & missing shards."""
    rng = np.random.default_rng(7)
    shape = (10, 14)
    cells = rng.normal(size=shape).astype("f4")
    # Default sharding (index at end + crc32c), partially written so one shard is absent.
    group = zarr.open_group(folder / "sharded_end", mode="w")
    group.create_array("y", data=np.arange(shape[0], dtype="f8") * 0.5, dimension_names=("y",))
    group.create_array("x", data=np.arange(shape[1], dtype="f8") * 2.0, dimension_names=("x",))
    arr = group.create_array(
        "t",
        shape=shape,
        dtype="f4",
        chunks=(3, 4),
        shards=(6, 8),
        dimension_names=("y", "x"),
        compressors=zarr.codecs.ZstdCodec(level=1),
        fill_value=np.nan,
    )
    arr.attrs["_FillValue"] = "NaN"
    arr[:7, :10] = cells[:7, :10]
    cases.add("sharded_end", ["t"], ["y", "x"], hidden={"t": [np.nan]})

    # Index at start without crc32c, plus consolidated metadata for remote mode.
    group = zarr.open_group(folder / "sharded_start", mode="w")
    group.create_array("y", data=np.arange(shape[0], dtype="f8"), dimension_names=("y",))
    group.create_array("x", data=np.arange(shape[1], dtype="f8"), dimension_names=("x",))
    codec = zarr.codecs.ShardingCodec(
        chunk_shape=(3, 4),
        codecs=[zarr.codecs.BytesCodec(), zarr.codecs.ZstdCodec(level=1)],
        index_codecs=[zarr.codecs.BytesCodec()],
        index_location="start",
    )
    arr = group.create_array(
        "t",
        shape=shape,
        dtype="f4",
        chunks=(6, 8),
        serializer=codec,
        compressors=None,
        dimension_names=("y", "x"),
        fill_value=-999.0,
    )
    arr.attrs["_FillValue"] = -999.0
    arr[2:9, 3:14] = cells[2:9, 3:14]
    cases.add("sharded_start", ["t"], ["y", "x"], hidden={"t": [-999.0]})
    zarr.consolidate_metadata(folder / "sharded_start", zarr_format=3)


def refused(folder: pathlib.Path, _: Cases) -> None:
    """What cannot be read, beside an array that can."""
    group = zarr.open_group(folder / "refused", mode="w")
    cells = np.zeros((4, 6), "f4")
    dims = {"dimension_names": ("y", "x")}
    group.create_array("good", data=cells, chunks=(2, 3), **dims)
    group.create_array("other_chunks", data=cells, chunks=(4, 3), **dims)
    group.create_array("other_shape", data=cells[0], dimension_names=("z",))
    group.create_array(
        "gzip", data=cells, chunks=(2, 3), compressors=zarr.codecs.GzipCodec(), **dims
    )
    group.create_array(
        "blosc", data=cells, chunks=(2, 3), compressors=zarr.codecs.BloscCodec(), **dims
    )
    group.create_array("sharded", data=cells, chunks=(1, 3), shards=(2, 3), **dims)
    big = zarr.codecs.BytesCodec(endian="big")
    group.create_array("big", data=cells, chunks=(2, 3), serializer=big, **dims)
    group.create_array("time", data=cells.astype("M8[s]"), chunks=(2, 3), **dims)
    group.create_array(
        "packed", data=cells.astype("i2"), chunks=(2, 3), attributes={"scale_factor": 0.1}, **dims
    )
    zarr.open_group(folder / "format2", mode="w", zarr_format=2).create_array("t", data=cells)
    zarr.create_array(folder / "single", data=cells)
    zarr.open_group(folder / "empty", mode="w")


def check(group: pathlib.Path) -> None:
    """The group that `written.rs` makes: a formula of the place in every cell, and missing cells of floats."""
    opened = zarr.open_group(group, mode="r")
    expected = json.loads((group.parent / f"{group.name}.json").read_text())
    assert dict(opened.attrs) == expected["attributes"], dict(opened.attrs)
    assert sorted(opened.array_keys()) == sorted(expected["arrays"])
    shape = tuple(expected["shape"])
    for name, dtype in expected["arrays"].items():
        array = opened[name]
        assert (array.shape, array.dtype.name) == (shape, dtype), array
        assert array.metadata.dimension_names == tuple(expected["dimensions"]), array.metadata
        assert array.chunks == tuple(expected["chunks"]), array.chunks
        assert [c.to_dict() for c in array.compressors] == [
            {"name": "zstd", "configuration": {"level": 1, "checksum": False}}
        ]
        number = np.arange(np.prod(shape)).reshape(shape)
        cells = array[...]
        if array.dtype.kind == "f":
            assert np.isnan(array.fill_value)
            fill = struct.unpack("<d", base64.b64decode(array.attrs["_FillValue"]))[0]
            assert np.isnan(fill)
            number = np.where(number % 7 == 3, np.nan, number)
        else:
            assert "_FillValue" not in array.attrs
            number = number % 251
        assert np.array_equal(cells, number.astype(dtype), equal_nan=array.dtype.kind == "f"), name


def main() -> None:
    command, folder = sys.argv[1], pathlib.Path(sys.argv[2])
    if command == "check":
        return check(folder)
    cases = Cases(folder)
    for write in (defaults, declared, random, consolidated, sharded, refused):
        if write.__name__ in (sys.argv[3:] or [write.__name__]):
            write(folder, cases)
    (folder / "cases.json").write_text(json.dumps(cases.cases))


if __name__ == "__main__":
    main()
