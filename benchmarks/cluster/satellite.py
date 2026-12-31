"""The input and the expected result of the test ``satellite-images``.

- ``satellite.py prepare FOLDER`` runs in the calling pod before the first run.
- ``satellite.py expected`` computes the expected result and puts it in the bucket. It needs rasterio, which no pod
  has, so it runs on the machine of a developer: once for a bucket, and again after a change to ``scenes.json`` or to
  the job.

``scenes.json`` names the scenes of the job and the window that it reads of each. A run reads their images from the
bucket of the tests and not from the public one that they are copied from: that is in us-west-2, and pods in another
region would measure the way there. The files are copied whole and under their own names, so that a run asks our bucket
for what it would ask the public one for.

The expected result is what ``season/reference.py`` computes from the public files with rasterio and numpy, so
neither nautilus nor the copy has a part in it.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

import pyarrow as pa
import pyarrow.fs
from trips import EXPECTED, HOME, copy, path_of, store

import nautilus as nt

HERE = pathlib.Path(__file__).resolve().parent
SCENES = HERE / "scenes.json"
#: The programs of the job.
PROGRAMS = HERE.parent / "targets" / "season"
#: The public bucket of Sentinel-2 images, as anybody can read it.
SOURCE = "https://sentinel-cogs.s3.us-west-2.amazonaws.com"
#: Where nautilus reads them.
ADDRESS = f"{HOME}/sentinel-cogs"
#: Where the expected result is kept.
KEPT = f"{EXPECTED}/satellite-images"


def folders(folder: str) -> tuple[pathlib.Path, pathlib.Path]:
    """In a folder of the calling pod: where the expected result is, and where a run writes its own."""
    home = pathlib.Path(folder) / "satellite"
    return home / "expected", home / "out"


def variables(base: str, out: pathlib.Path) -> dict[str, str]:
    """What tells a program of the season its job: the scenes, the address they are under, and where to write."""
    return {"SEASON_MANIFEST": str(SCENES), "SEASON_BASE_URL": base, "SEASON_OUT": str(out)}


def items(root: str) -> pa.Table:
    """A row per scene, with the addresses of its two images below ``root``, as the job gives them to nautilus."""
    scenes = [scene["id"] for scene in json.loads(SCENES.read_text())["scenes"]]
    return nt.Sentinel2(scenes, bands=["red", "nir"], root=root).items()


def months() -> list[str]:
    """The months of the scenes, in order."""
    return sorted(set(items(ADDRESS)["month"].to_pylist()))


def prepare(folder: str) -> None:
    """Copies to the bucket the images that it lacks, and the expected result from the bucket to ``folder``, because
    the comparison maps its files into memory."""
    files = store()
    public, ours = (
        [address for band in ("red", "nir") for address in items(root)[band].to_pylist()]
        for root in (SOURCE, ADDRESS)
    )
    with concurrent.futures.ThreadPoolExecutor(4) as threads:
        copied = sum(threads.map(lambda url, address: copy(files, url, address), public, ours))
    print(f"copied {copied / 1e9:.1f} GB to {ADDRESS}", file=sys.stderr, flush=True)

    here, _ = folders(folder)
    shutil.rmtree(here, ignore_errors=True)
    here.mkdir(parents=True)
    if files.get_file_info(path_of(KEPT)).type == pa.fs.FileType.NotFound:
        sys.exit(f"{KEPT} is missing: `satellite.py expected` makes it")
    pa.fs.copy_files(path_of(KEPT), str(here), source_filesystem=files)


def expected() -> None:
    """Computes the expected result and puts it in the bucket, in place of the one that is there."""
    with tempfile.TemporaryDirectory() as made:
        reference = [sys.executable, str(PROGRAMS / "reference.py")]
        out = pathlib.Path(made)
        subprocess.run(reference, env=os.environ | variables(SOURCE, out), check=True)
        files = store()
        # Whatever is there would otherwise be copied to every calling pod with the new files.
        files.delete_dir_contents(path_of(KEPT), missing_dir_ok=True)
        pa.fs.copy_files(made, path_of(KEPT), destination_filesystem=files)
    print(f"wrote the expected result to {KEPT}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["expected"]:
        expected()
    elif len(sys.argv) == 3 and sys.argv[1] == "prepare":
        prepare(sys.argv[2])
    else:
        sys.exit("usage: satellite.py prepare FOLDER | expected")
