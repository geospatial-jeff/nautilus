"""Writes small Zarr groups and tiled TIFF images with the standard library.

A test of a pipeline needs such a file, and nautilus depends on neither ``zarr`` nor ``rasterio``. What is written here is
the least that both formats allow and the engine reads: Zarr chunks without compression, and one directory of deflated
tiles.
"""

from __future__ import annotations

import itertools
import json
import math
import struct
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

#: The kinds of the types that the engine reads, by their letters in the buffer protocol. The size gives the rest.
_KINDS = (
    dict.fromkeys("bhilq", "int") | dict.fromkeys("BHILQ", "uint") | dict.fromkeys("fd", "float")
)


def buffer_of(array: Any) -> tuple[bytes, tuple[int, ...], str]:
    """The cells of an array row by row, its shape and its type, named as in numpy."""
    view = memoryview(array)
    letter = view.format.removeprefix("@").removeprefix("=").removeprefix("<")
    if letter not in _KINDS:
        raise TypeError(f"expected an array of integers or floats, not of the format {view.format}")
    return view.tobytes(), tuple(view.shape or ()), f"{_KINDS[letter]}{8 * view.itemsize}"


def write_zarr_group(folder: Path) -> None:
    folder.mkdir(parents=True)
    (folder / "zarr.json").write_text(json.dumps({"zarr_format": 3, "node_type": "group"}))


def write_zarr_metadata(
    folder: Path,
    *,
    shape: Sequence[int],
    chunks: Sequence[int],
    data_type: str,
    dimensions: Sequence[str],
    missing: float | None = None,
) -> None:
    """The folder of an array without its chunks, whose files are ``c/<place>/<place>/...``."""
    fill = 0.0 if data_type.startswith("float") else 0
    document = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": list(shape),
        "data_type": data_type,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(chunks)}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": fill,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "attributes": {} if missing is None else {"missing_value": _in_json(missing)},
        "dimension_names": list(dimensions),
    }
    folder.mkdir()
    (folder / "zarr.json").write_text(json.dumps(document))


def write_zarr_array(
    folder: Path,
    array: Any,
    *,
    dimensions: Sequence[str],
    chunks: Sequence[int] | None = None,
    missing: float | None = None,
) -> None:
    cells, shape, data_type = buffer_of(array)
    chunks = tuple(chunks or shape)
    if not len(shape) == len(dimensions) == len(chunks):
        raise ValueError(
            f"{folder.name}: the shape {shape}, the dimensions {tuple(dimensions)} and the chunks {chunks} differ in length"
        )
    write_zarr_metadata(
        folder,
        shape=shape,
        chunks=chunks,
        data_type=data_type,
        dimensions=dimensions,
        missing=missing,
    )
    size = len(cells) // max(1, math.prod(shape))
    counts = [range(-(-cells_ // chunk)) for cells_, chunk in zip(shape, chunks, strict=True)]
    for place in itertools.product(*counts):
        file = folder.joinpath("c", *map(str, place))
        file.parent.mkdir(parents=True, exist_ok=True)
        first = [at * chunk for at, chunk in zip(place, chunks, strict=True)]
        file.write_bytes(_part(cells, shape, size, first, chunks))


def write_tiff(path: Path, pixels: Any, *, nodata: int | None = None, tile: int = 16) -> None:
    """An image of one band in square tiles. A side of a tile is a multiple of 16 in the standard."""
    cells, shape, data_type = buffer_of(pixels)
    if data_type not in ("uint8", "uint16") or len(shape) != 2:
        raise TypeError(
            f"{path}: expected uint8 or uint16 in two dimensions, not {data_type} in {shape}"
        )
    (height, width), size = shape, int(data_type.removeprefix("uint")) // 8
    corners = itertools.product(range(0, height, tile), range(0, width, tile))
    tiles = [zlib.compress(_part(cells, shape, size, corner, (tile, tile))) for corner in corners]

    def header(offsets: list[int]) -> bytes:
        short, long, text = (3, "H"), (4, "I"), (2, "s")
        tags: dict[int, tuple[tuple[int, str], list[int] | bytes]] = {
            256: (long, [width]),
            257: (long, [height]),
            258: (short, [8 * size]),
            259: (short, [8]),  # Deflate.
            262: (short, [1]),  # 0 is black.
            277: (short, [1]),  # One band.
            322: (long, [tile]),
            323: (long, [tile]),
            324: (long, offsets),
            325: (long, [len(part) for part in tiles]),
            339: (short, [1]),  # Unsigned integers.
        }
        if nodata is not None:
            tags[42113] = (text, f"{nodata}\0".encode())
        directory, after = [struct.pack("<H", len(tags))], b""
        beyond = 8 + 2 + 12 * len(tags) + 4
        for tag, ((number, letter), values) in tags.items():
            packed = (
                values
                if isinstance(values, bytes)
                else struct.pack(f"<{len(values)}{letter}", *values)
            )
            # Values that do not fit into the entry lie behind the directory, each at an even place.
            if len(packed) > 4:
                place = struct.pack("<I", beyond + len(after))
                after += packed + b"\0" * (len(packed) % 2)
            else:
                place = packed.ljust(4, b"\0")
            directory.append(struct.pack("<HHI", tag, number, len(values)) + place)
        return b"II*\0" + struct.pack("<I", 8) + b"".join(directory) + b"\0" * 4 + after

    # The header is as long with any offsets, and they begin behind it.
    lengths = [len(part) for part in tiles]
    begin = len(header([0] * len(tiles)))
    path.write_bytes(
        header(list(itertools.accumulate(lengths[:-1], initial=begin))) + b"".join(tiles)
    )


def _part(
    cells: bytes, shape: Sequence[int], size: int, first: Sequence[int], part: Sequence[int]
) -> bytes:
    """The cells of ``part`` from ``first`` on, with zeros where it goes on beyond the array."""
    # The dimensions behind `run` are whole in the part, so along `run` its cells lie one after the other.
    run = len(shape) - 1
    while run > 0 and shape[run] == part[run]:
        run -= 1
    there = [min(at + n, end) - at for at, n, end in zip(first, part, shape, strict=True)]
    each = size * math.prod(shape[run + 1 :])
    out = bytearray(size * math.prod(part))
    for outer in itertools.product(*(range(n) for n in there[:run])):
        begin = each * _place(
            [a + b for a, b in zip(first, outer, strict=False)] + [first[run]], shape
        )
        to = each * _place([*outer, 0], part)
        length = each * there[run]
        out[to : to + length] = cells[begin : begin + length]
    return bytes(out)


def _place(at: Sequence[int], shape: Sequence[int]) -> int:
    """The number of a place among the leading dimensions of ``shape``."""
    number = 0
    for index, cells in zip(at, shape, strict=False):
        number = number * cells + index
    return number


def _in_json(number: float) -> float | str:
    return "NaN" if math.isnan(number) else number


def sizes_of(arrays: Mapping[str, Any]) -> tuple[int, ...]:
    """The shape that all of these arrays have."""
    shapes = {name: tuple(memoryview(array).shape or ()) for name, array in arrays.items()}
    if len(set(shapes.values())) != 1:
        raise ValueError(f"expected arrays of one shape, not {shapes}")
    return next(iter(shapes.values()))
