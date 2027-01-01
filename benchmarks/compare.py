"""Compare the times of two calls of ``run.py``: ``compare.py BEFORE AFTER``, each the file that a call printed.

Prints, for every test and number of pods that both files have, the two medians and by how much the second
differs from the first. A difference is marked as ``faster`` or ``slower`` only if it is more than 7% and more than
twice the larger spread of the two, where the spread of a line is its slowest run less its fastest. A smaller
difference is one that a second call on the same image also shows.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

#: The least difference that counts, as a part of the first median.
FLOOR = 0.07


def lines(path: str) -> dict[tuple[str, int], dict[str, Any]]:
    """The lines of a results file that have a time, by test and number of pods."""
    found = map(json.loads, pathlib.Path(path).read_text().splitlines())
    return {(line["test"], line["pods"]): line for line in found if "seconds" in line}


def images(of: dict[tuple[str, int], dict[str, Any]]) -> str:
    """The images that the lines of a file ran on, each as the start of its digest."""
    return ", ".join(sorted({line["image"].rsplit(":", 1)[-1][:12] for line in of.values()}))


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit((__doc__ or "").splitlines()[0])
    before, after = lines(sys.argv[1]), lines(sys.argv[2])
    print(f"before: {sys.argv[1]} (image {images(before)})")
    print(f"after:  {sys.argv[2]} (image {images(after)})\n")
    both = [key for key in before if key in after]
    width = max((len(test) for test, _ in both), default=4) + 2
    print(f"{'test':<{width}}{'pods':>5}{'before':>9}{'after':>9}{'change':>9}")
    for test, pods in both:
        first, second = before[test, pods], after[test, pods]
        spread = max(
            line["seconds_range"][1] - line["seconds_range"][0] for line in (first, second)
        )
        change = second["seconds"] - first["seconds"]
        counts = abs(change) > FLOOR * first["seconds"] and abs(change) > 2 * spread
        mark = ("  faster" if change < 0 else "  slower") if counts else ""
        part = change / first["seconds"]
        print(
            f"{test:<{width}}{pods:>5}{first['seconds']:>9.2f}{second['seconds']:>9.2f}{part:>+9.1%}{mark}"
        )


if __name__ == "__main__":
    main()
