"""The test ``network-traffic``: a key with millions of possible values, from Parquet to Parquet.

The input is the 100 million page views of the ClickBench benchmark, in the 100 files in which its authors publish them.
The key is the network that a visitor came from. Its numbers span nearly the 4,194,304 values that nautilus allows and lie
in no order, so every pod has a state for all of them. The expected result is what pyarrow computes from the same files.
"""

from __future__ import annotations

import pathlib
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

import nautilus as nt
from jobs.common import (
    HOME,
    Test,
    copy_all,
    difference,
    mean,
    path_of,
    store,
    totals,
    write_expected,
)
from nautilus import col, count

SOURCE = "https://datasets.clickhouse.com/hits_compatible/athena_partitioned"
FILES = [f"hits_{number}.parquet" for number in range(100)]
ADDRESS = f"{HOME}/clickbench-hits"
TEST, KEY = "network-traffic", "IPNetworkID"


def run(folder: pathlib.Path, **options: Any) -> None:
    """Per network: the views, how many of them were reloads, and the mean width of the screens."""
    networks = nt.read_parquet(ADDRESS).group_by(KEY)
    traffic = networks.agg(
        views=count(), reloads=col("IsRefresh").sum(), width=col("ResolutionWidth").mean()
    )
    nt.run([traffic.write_parquet(folder / "traffic.parquet")], **options)


TESTS = {
    TEST: Test(
        run, lambda folder, _: difference(TEST, pq.read_table(folder / "traffic.parquet"), [KEY])
    )
}


def prepare() -> None:
    copy_all(((f"{SOURCE}/{name}", f"{ADDRESS}/{name}") for name in FILES), 8)


def expected() -> None:
    files, values = store(), ["IsRefresh", "ResolutionWidth"]
    views = (
        pq.read_table(f"{path_of(ADDRESS)}/{name}", columns=[KEY, *values], filesystem=files)
        for name in FILES
    )
    found = totals(views, KEY, values)
    columns = {
        KEY: found[KEY],
        "views": found["count_all"],
        "reloads": found["IsRefresh_sum"],
        "width": mean(found, "ResolutionWidth"),
    }
    write_expected(TEST, pa.table(columns))
