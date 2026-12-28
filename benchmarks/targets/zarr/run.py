"""Measure the Zarr line: the mean per latitude of a float32 array of 240 x 721 x 1,440 cells."""

from __future__ import annotations

import pathlib
import sys

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))
import table_line

if __name__ == "__main__":
    folder = pathlib.Path(__file__).resolve().parent
    cells = 240 * 721 * 1440
    sys.exit(table_line.main(folder, {"numpy": "numpy_job.py"}, "input.zarr", ("cells", cells)))
