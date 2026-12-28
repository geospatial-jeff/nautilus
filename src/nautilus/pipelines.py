"""A loader, so the CLI can run your pipeline by name.

A *pipeline* is what a run takes: the outputs for ``nautilus.run``, or a ``Dataset`` whose rows are wanted. The CLI
gets it as ``module:function``, a zero-arg function that returns one of the two.
"""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Callable

from nautilus._dataset import Dataset, Output

Pipeline = Dataset | list[Output]
Builder = Callable[[], object]


def load_pipeline(spec: str) -> Pipeline:
    """Import ``module:function``, call it, and return the ``Dataset`` or the outputs that it describes."""
    if ":" not in spec:
        raise KeyError(f"unknown pipeline {spec!r}; use 'module:function'")
    # `python -m nautilus` looks for modules in the working directory, and the installed `nautilus` would not.
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    module_name, fn_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    builder: Builder = getattr(module, fn_name)
    pipeline = builder()
    if isinstance(pipeline, Dataset):
        return pipeline
    outputs = [pipeline] if isinstance(pipeline, Output) else pipeline
    if isinstance(outputs, list | tuple) and outputs:
        written = [output for output in outputs if isinstance(output, Output)]
        if len(written) == len(outputs):
            return written
    raise TypeError(
        f"{fn_name} must return a Dataset, or a list of what write_parquet and write_zarr return, "
        f"not {pipeline!r}"
    )
