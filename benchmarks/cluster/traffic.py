"""The tests ``network-traffic`` and ``address-traffic``: keys whose values lie anywhere among millions, from Parquet to
Parquet. ``traffic.py prepare`` runs in the calling pod before the first run.

The input is the 100 million page views of the ClickBench benchmark, which are real traffic of a web analytics service,
in the 100 Parquet files in which its authors publish them. The key is the network that a visitor came from, or the address. There
are 89,907 networks and about ten million addresses, in no order. So every pod meets most of the networks, and the
state of the addresses is what the pods have to send each other and to hold. The trip records have a few hundred keys.

The expected results are what pyarrow computes from the same files.
"""

from __future__ import annotations

from functools import partial

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from common import HOME, Test, command, copy_all, keep_expected, listing, path_of, store

import nautilus as nt
from nautilus import col, count

SOURCE = "https://datasets.clickhouse.com/hits_compatible/athena_partitioned"
FILES = [f"hits_{number}.parquet" for number in range(100)]
ADDRESS = f"{HOME}/clickbench-hits"


#: The expected results are computed for a part of the keys at a time, so that they fit into the calling pod. A power of
#: two.
SHARES = 4
#: Of each test.
KEYS = {"network-traffic": "IPNetworkID", "address-traffic": "ClientIP"}


def traffic(key: str) -> nt.Dataset:
    """Per key: the views, how many of them were reloads, and the mean width of the screens."""
    return (
        nt.read_parquet(ADDRESS)
        .group_by(key)
        .agg(views=count(), reloads=col("IsRefresh").sum(), width=col("ResolutionWidth").mean())
    )


TESTS = {name: Test(partial(traffic, key), [key], "parquet") for name, key in KEYS.items()}


def prepare() -> None:
    files = store()
    copy_all(files, ((f"{SOURCE}/{name}", f"{ADDRESS}/{name}") for name in FILES), 8)

    def part(key: str, share: int) -> pa.Table:
        """The result for the keys whose lowest bits are ``share``."""
        parts = []
        for name in FILES:
            file = pq.ParquetFile(
                files.open_input_file(f"{path_of(ADDRESS)}/{name}"), pre_buffer=True
            )
            rows = file.read(columns=[key, "IsRefresh", "ResolutionWidth"])
            rows = rows.filter(pc.equal(pc.bit_wise_and(rows[key], SHARES - 1), share))
            each = [([], "count_all"), ("IsRefresh", "sum"), ("ResolutionWidth", "sum")]
            parts.append(rows.group_by(key).aggregate(each))
        added = [(name, "sum") for name in parts[0].column_names if name != key]
        total = pa.concat_tables(parts).group_by(key).aggregate(added)
        views = total["count_all_sum"]
        width = pc.divide(
            pc.cast(total["ResolutionWidth_sum_sum"], pa.float64()), pc.cast(views, pa.float64())
        )
        columns = {
            key: total[key],
            "views": views,
            "reloads": total["IsRefresh_sum_sum"],
            "width": width,
        }
        return pa.table(columns)

    def expected() -> dict[str, pa.Table]:
        return {
            name: pa.concat_tables(part(key, share) for share in range(SHARES))
            for name, key in KEYS.items()
        }

    keep_expected(files, __file__, repr(listing(files, ADDRESS)), expected)


if __name__ == "__main__":
    command(prepare)
