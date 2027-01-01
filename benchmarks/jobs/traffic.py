"""The test ``network-traffic``: a key with millions of possible values, from Parquet to Parquet.

The input is the 100 million page views of the ClickBench benchmark. The key is the network that a visitor came from.
Its numbers span nearly the 4,194,304 values that nautilus allows and lie in no order, so every pod has a state for
all of them.
"""

from __future__ import annotations

import pathlib
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import nautilus as nt
from jobs.common import HOME, Test, by_pyarrow, copy_all, difference, write_expected
from nautilus import col, count

SOURCE = "https://datasets.clickhouse.com/hits_compatible/athena_partitioned"
FILES = [f"hits_{number}.parquet" for number in range(100)]
ADDRESS = f"{HOME}/clickbench-hits"


def run(folder: pathlib.Path, **options: Any) -> None:
    """Per network: the views, how many of them were reloads, and the mean width of the screens."""
    networks = nt.read_parquet(ADDRESS).group_by("IPNetworkID")
    traffic = networks.agg(
        views=count(), reloads=col("IsRefresh").sum(), width=col("ResolutionWidth").mean()
    )
    nt.run([traffic.write_parquet(folder / "traffic.parquet")], **options)


def difference_of_file(folder: pathlib.Path, _: pa.Table | None) -> str | None:
    return difference("network-traffic", pq.read_table(folder / "traffic.parquet"), ["IPNetworkID"])


TESTS = {"network-traffic": Test(run, difference_of_file)}


def prepare() -> None:
    copy_all(((f"{SOURCE}/{name}", f"{ADDRESS}/{name}") for name in FILES), 8)


def expected() -> None:
    traffic = by_pyarrow(
        ADDRESS,
        {"IPNetworkID": pc.field("IPNetworkID")},
        sums={"views": pc.scalar(1), "reloads": pc.field("IsRefresh")},
        means={"width": pc.field("ResolutionWidth")},
    )
    write_expected("network-traffic", traffic)
