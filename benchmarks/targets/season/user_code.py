"""The code a user brings to the job. Every engine calls these functions unchanged.

Only numpy may be imported here, so that no engine gets a version of the job written for it.
"""

import numpy as np

# Scene classification values kept as clear ground: 4 vegetation, 5 bare soil, 6 water, 7 unclassified,
# 11 snow. Dropped: 0 no data, 1 saturated, 2 dark area, 3 cloud shadow, 8 and 9 cloud, 10 thin cirrus.
CLEAR_CLASSES = (4, 5, 6, 7, 11)
_IS_CLEAR = np.isin(np.arange(256), CLEAR_CLASSES)

FIELD_ROWS, FIELD_COLS = 128, 125
FIELD_COUNT = FIELD_ROWS * FIELD_COLS


def clear_ndvi(red: np.ndarray, nir: np.ndarray, scl: np.ndarray) -> np.ndarray:
    """Return NDVI as float32, with NaN wherever the pixel is not a clear observation.

    `red` and `nir` are uint16 arrays of one shape (rows, cols), both even. `scl` is the uint8 scene
    classification of the same ground at half that resolution, (rows / 2, cols / 2). The three arrays
    must start at the same ground corner, so any chunk whose 10 m offsets are even is valid input and
    gives the same values as the whole scene.

    The band values are used as stored. The files already have the -1000 reflectance offset of
    processing baseline 04.00 applied, so applying the `offset` found in the STAC metadata again would
    give a wrong NDVI. A stored 0 means no data in either band.
    """
    clear = _IS_CLEAR[scl].repeat(2, axis=0).repeat(2, axis=1)
    clear &= (red != 0) & (nir != 0)
    r = red.astype(np.float32)
    n = nir.astype(np.float32)
    ndvi = np.full(red.shape, np.nan, dtype=np.float32)
    np.divide(n - r, n + r, out=ndvi, where=clear)
    return ndvi


def field_raster(height: int, width: int, seed: int = 20230517) -> np.ndarray:
    """Return an int32 raster of field ids: 1 to FIELD_COUNT inside a field, 0 on the borders between.

    The window is cut into FIELD_ROWS strips, and each strip into FIELD_COLS fields, at jittered
    positions. The first row and column of each field are border pixels. The result depends only on the
    arguments, so a worker process may call this instead of being sent the array.
    """
    rng = np.random.default_rng(seed)

    def cuts(length: int, parts: int) -> np.ndarray:
        step = length / parts
        inner = np.arange(1, parts) * step + rng.uniform(-0.3, 0.3, parts - 1) * step
        return np.concatenate(([0], np.round(inner).astype(np.int64), [length]))

    fields = np.zeros((height, width), dtype=np.int32)
    rows = cuts(height, FIELD_ROWS)
    for i in range(FIELD_ROWS):
        cols = cuts(width, FIELD_COLS)
        line = np.repeat(
            np.arange(1, FIELD_COLS + 1, dtype=np.int32) + i * FIELD_COLS, np.diff(cols)
        )
        line[cols[:-1]] = 0
        fields[rows[i] + 1 : rows[i + 1]] = line
    return fields
