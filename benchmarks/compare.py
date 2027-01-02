"""Compare the times of two calls of ``run.py``: ``compare.py BEFORE AFTER``, each the file that a call printed.

A difference is marked only if it is more than 7% and more than twice the larger spread of the two, where the spread is
the slowest run less the fastest. A smaller one also shows between two calls on the same image.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

#: The least difference that counts, as a part of the first median.
FLOOR = 0.07


def lines(path: str) -> dict[tuple[str, int], dict[str, Any]]:
    """The lines of a file, by test and number of pods."""
    found = map(json.loads, pathlib.Path(path).read_text().splitlines())
    return {(line["test"], line["pods"]): line for line in found}


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: compare.py BEFORE AFTER")
    before, after = map(lines, sys.argv[1:])
    print(f"{'test':<22}{'pods':>5}{'before':>9}{'after':>9}{'change':>9}")
    for (test, pods), first in before.items():
        if (second := after.get((test, pods))) is None:
            continue
        spread = max(
            slowest - fastest
            for fastest, slowest in (first["seconds_range"], second["seconds_range"])
        )
        change = second["seconds"] - first["seconds"]
        mark = ""
        if abs(change) > max(FLOOR * first["seconds"], 2 * spread):
            mark = "faster" if change < 0 else "slower"
        times = (
            f"{first['seconds']:>9.2f}{second['seconds']:>9.2f}{change / first['seconds']:>+9.1%}"
        )
        print(f"{test:<22}{pods:>5}{times}  {mark}".rstrip())


if __name__ == "__main__":
    main()
