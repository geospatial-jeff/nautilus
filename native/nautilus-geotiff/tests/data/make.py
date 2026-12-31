"""Write the images of tests/*.rs with GDAL, and what rasterio reads from them.

    python make.py        needs numpy and rasterio 1.5

`<name>.tif` is an image, `<name>.bin` its pixels as rasterio returns them: band after band and row after row, and then
in the same order one byte per pixel that is 0 where the mask of the band says that it is missing. The numbers are
little-endian, and the `.bin` files are compressed with zlib.
"""

import pathlib
import zlib

import numpy as np
import rasterio

#: Three and a bit tiles of red in one direction, more than four in the other, so the last ones reach beyond the image.
HEIGHT, WIDTH, TILE = 200, 264, 64
#: The size of the images of which there is one for each way to store pixels. No tile or strip ends with them.
SMALL = 26, 40
FOLDER = pathlib.Path(__file__).resolve().parent


def write(name: str, pixels: np.ndarray, **options: object) -> None:
    """Write an image of (band, y, x), and what is read from it."""
    path = FOLDER / f"{name}.tif"
    path.unlink(missing_ok=True)
    count, height, width = pixels.shape
    options = {"driver": "GTiff", "dtype": pixels.dtype, "compress": "deflate", **options}
    with rasterio.open(path, "w", height=height, width=width, count=count, **options) as image:
        image.write(pixels)
    with rasterio.open(path) as image:
        assert options["driver"] == "GTiff" or image.overviews(1)
        read, mask = image.read(), image.read_masks()
    (FOLDER / f"{name}.bin").write_bytes(
        zlib.compress(read.tobytes() + (mask != 0).astype(np.uint8).tobytes(), 9)
    )


def scenes(random: np.random.Generator) -> None:
    """Write three items of a fine and a coarse band, as the archives of satellite images store them."""
    # What marks a missing pixel differs between the items, and so does whether anything does.
    for item, nodata in enumerate([0, 65535, None]):
        y, x = np.mgrid[:HEIGHT, :WIDTH]
        red = (3000 + 9 * x + 5 * y + random.integers(0, 4, y.shape)).astype(np.uint16)
        # The first tile has no missing pixel, others have a few or have nothing else.
        red[(x + y) % 97 == 96] = nodata or 0
        red[70:140, 60:140] = nodata or 0
        cog = {"driver": "COG", "blocksize": TILE, "nodata": nodata, "predictor": "YES"}
        write(f"{item}-red", red[None], **cog)
        coarse = random.integers(0, 3, (HEIGHT // 2, WIDTH // 2)).astype(np.uint8)
        cog = {"driver": "COG", "blocksize": TILE // 2, "nodata": 0 if item == 0 else None}
        write(f"{item}-coarse", coarse[None], predictor="NO", **cog)


def kinds() -> None:
    """Write a small image for each way to store pixels."""

    def pixels(dtype: str, scale: float, first: float, count: int = 1) -> np.ndarray:
        band, y, x = np.mgrid[:count, : SMALL[0], : SMALL[1]]
        numbers: np.ndarray = (900 * band + 37 * x + 11 * y + x * y % 5) * scale + first
        return numbers.astype(dtype)

    def holes(image: np.ndarray, nodata: float) -> np.ndarray:
        y, x = np.mgrid[: SMALL[0], : SMALL[1]]
        image[:, (x + y) % 13 == 12] = nodata
        # One tile has nothing else.
        image[:, :16, 16:32] = nodata
        return image

    tiles = {"tiled": True, "blockxsize": 16, "blockysize": 16}
    write("uncompressed", pixels("int8", 0.1, -128), compress="none", **tiles)
    write("lzw", pixels("uint16", 20, 5), compress="lzw", predictor=2, **tiles)
    write("zstd", pixels("int32", 500_000, -1e9), compress="zstd", predictor=2, **tiles)
    # Tiles that end elsewhere than those of the others.
    tall = {"tiled": True, "blockxsize": 32, "blockysize": 48}
    write("int16", holes(pixels("int16", 20, -25_000), -9999), predictor=2, nodata=-9999, **tall)
    write(
        "float32",
        holes(pixels("float32", 0.125, -100), np.nan),
        predictor=3,
        nodata=np.nan,
        **tiles,
    )
    write("bigtiff", pixels("uint64", 2.0**53, 7), bigtiff="YES", compress="zstd", **tiles)
    big = {"endianness": "BIG", **tiles}
    write("big-endian", pixels("uint32", 1e6, 7), predictor=2, **big)
    write("big-endian-plain", pixels("int64", 2.0**50, -(2.0**60)), **big)
    lowest = -1.5e300
    write(
        "big-endian-float64",
        holes(pixels("float64", 1 / 3, 0), lowest),
        predictor=3,
        nodata=lowest,
        **big,
    )
    for name, interleave in [("chunky", "pixel"), ("planar", "band")]:
        several = {"interleave": interleave, **tiles}
        write(name, pixels("uint16", 5, 0, 3), **several)
        write(
            f"{name}-predictor",
            holes(pixels("uint16", 5, 1, 3), 0),
            predictor=2,
            nodata=0,
            **several,
        )
    # The last strip has 5 rows.
    write("strips", holes(pixels("uint8", 0.1, 1), 0), nodata=0, blockysize=7)
    strips = {"blockysize": 7, "interleave": "band", "compress": "lzw", "predictor": 2}
    write("strips-planar", pixels("uint16", 5, 0, 3), **strips)
    write("jpeg", pixels("uint8", 0.1, 0), compress="jpeg", quality=95, **tiles)
    write("bits", (pixels("uint8", 1, 0) // 64) % 2, nbits=1, **tiles)
    # GDAL leaves out the tiles that have nothing but the nodata value, or 0.
    write("sparse", holes(pixels("uint16", 5, 100), 7), nodata=7, sparse_ok=True, **tiles)
    write("sparse-zero", holes(pixels("uint16", 5, 100), 0), sparse_ok=True, **tiles)
    # A pixel is three of the others long, and the last ones reach beyond them.
    height, width = (-(-side // 3) for side in SMALL)
    write("thirds", pixels("uint8", 0.1, 0)[:, :height, :width], **tiles)

    # An image that nobody reads, with a mask as a second image in the file.
    path = FOLDER / "mask.tif"
    path.unlink(missing_ok=True)
    with (
        rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True),
        rasterio.open(
            path, "w", driver="GTiff", height=16, width=16, count=1, dtype="uint8"
        ) as image,
    ):
        image.write_mask(np.eye(16, dtype=bool))


def main() -> None:
    scenes(np.random.default_rng(1))
    kinds()


if __name__ == "__main__":
    main()
