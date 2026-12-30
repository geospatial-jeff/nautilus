"""The runner that the ``parquet`` and ``zarr`` lines share: jobs that return a small table."""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from typing import Any

import measure

_TIMEOUT_S = 600

#: For each line, the name of its input in the line's folder of ``TARGETS_DATA``, and what a run goes
#: through.
LINES = {
    "parquet": ("input", ("rows", 1 << 28)),
    "zarr": ("input.zarr", ("cells", 240 * 721 * 1440)),
}


def main(folder: pathlib.Path, programs: dict[str, str], source: str, size: tuple[str, int]) -> int:
    parser = argparse.ArgumentParser(description=f"Measure the {folder.name} line.")
    parsed = measure.options(parser, folder, programs)
    path = measure.data_dir() / folder.name / source
    if not path.exists():
        sys.exit(f"{path} is missing; write it with {folder / 'generate.py'}")
    inputs = list(path.rglob("*"))

    def run(name: str, file: pathlib.Path) -> dict[str, Any]:
        measure.warm_files(inputs)
        command = [sys.executable, str(measure.HERE / "time_job.py"), str(file), str(path)]
        environment = measure.child_environment()
        done = subprocess.run(
            command, env=environment, stdout=subprocess.PIPE, text=True, timeout=_TIMEOUT_S
        )
        if done.returncode:
            sys.exit(f"{folder.name}: {name} failed with exit status {done.returncode}")
        record: dict[str, Any] = json.loads(done.stdout.splitlines()[-1])
        return record

    return measure.rounds(parsed, folder.name, size, run)
