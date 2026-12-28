"""Write the images of tests/windows.rs with GDAL, and what rasterio reads from them.

    python make.py        needs numpy and rasterio 1.5

`<item>-<band>.tif` is an image, `<item>-<band>.bin` its pixels as rasterio returns them, row by row, and then one byte
per pixel that is 0 where the dataset's mask says that it is missing. The `.bin` files are compressed with zlib.
"""

import pathlib
import zlib

import numpy as np
import rasterio

#: Three and a bit tiles of red in one direction, more than four in the other, so the last ones reach beyond the image.
HEIGHT, WIDTH, TILE = 200, 264, 64
FOLDER = pathlib.Path(__file__).resolve().parent


def write(name: str, pixels: np.ndarray, tile: int, nodata: int | None, predictor: str) -> None:
    path = FOLDER / f"{name}.tif"
    path.unlink(missing_ok=True)
    height, width = pixels.shape
    with rasterio.open(
        path,
        "w",
        driver="COG",
        height=height,
        width=width,
        count=1,
        dtype=pixels.dtype,
        nodata=nodata,
        blocksize=tile,
        compress="deflate",
        predictor=predictor,
    ) as image:
        image.write(pixels, 1)
    with rasterio.open(path) as image:
        assert image.block_shapes == [(tile, tile)] and image.overviews(1)
        read, mask = image.read(1), image.dataset_mask()
    (FOLDER / f"{name}.bin").write_bytes(
        zlib.compress(read.tobytes() + (mask != 0).astype(np.uint8).tobytes(), 9)
    )


def main() -> None:
    random = np.random.default_rng(1)
    # What marks a missing pixel differs between the items, and so does whether anything does.
    for item, nodata in enumerate([0, 65535, None]):
        y, x = np.mgrid[:HEIGHT, :WIDTH]
        red = (3000 + 9 * x + 5 * y + random.integers(0, 4, y.shape)).astype(np.uint16)
        # The first tile has no missing pixel, others have a few or have nothing else.
        red[(x + y) % 97 == 96] = nodata or 0
        red[70:140, 60:140] = nodata or 0
        write(f"{item}-red", red, TILE, nodata, "YES")
        classes = random.integers(0, 3, (HEIGHT // 2, WIDTH // 2)).astype(np.uint8)
        write(f"{item}-scl", classes, TILE // 2, 0 if item == 0 else None, "NO")


if __name__ == "__main__":
    main()
