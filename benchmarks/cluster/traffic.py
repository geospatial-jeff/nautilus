"""The test ``network-traffic``: a key with millions of possible values, from Parquet to Parquet. ``traffic.py prepare``
runs in the calling pod before the first run.

The input is the 100 million page views of the ClickBench benchmark, which are real traffic of a web analytics service,
in the 100 Parquet files in which its authors publish them. The key is the network that a visitor came from. Its numbers
span nearly the 4,194,304 values that nautilus allows, of which 89,907 occur, in no order. So every pod meets most of them
and sends a state for each to be merged. The trip records have a few hundred keys.

The expected result is what pyarrow computes from the same files.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from common import HOME, Test, command, copy_all, keep_expected, listing, path_of, store

import nautilus as nt
from nautilus import col, count

SOURCE = "https://datasets.clickhouse.com/hits_compatible/athena_partitioned"
FILES = [f"hits_{number}.parquet" for number in range(100)]
ADDRESS = f"{HOME}/clickbench-hits"


def by_network() -> nt.Dataset:
    """Per network: the views, how many of them were reloads, and the mean width of the screens."""
    views = nt.read_parquet(ADDRESS)
    return views.group_by("IPNetworkID").agg(
        views=count(), reloads=col("IsRefresh").sum(), width=col("ResolutionWidth").mean()
    )


TESTS = {"network-traffic": Test(by_network, ["IPNetworkID"], "parquet")}


def prepare() -> None:
    files = store()
    copy_all(files, ((f"{SOURCE}/{name}", f"{ADDRESS}/{name}") for name in FILES), 8)

    def expected() -> dict[str, pa.Table]:
        parts = []
        for name in FILES:
            file = pq.ParquetFile(
                files.open_input_file(f"{path_of(ADDRESS)}/{name}"), pre_buffer=True
            )
            rows = file.read(columns=["IPNetworkID", "IsRefresh", "ResolutionWidth"])
            each = [([], "count_all"), ("IsRefresh", "sum"), ("ResolutionWidth", "sum")]
            parts.append(rows.group_by("IPNetworkID").aggregate(each))
        added = [(name, "sum") for name in parts[0].column_names if name != "IPNetworkID"]
        total = pa.concat_tables(parts).group_by("IPNetworkID").aggregate(added)
        views = total["count_all_sum"]
        width = pc.divide(
            pc.cast(total["ResolutionWidth_sum_sum"], pa.float64()), pc.cast(views, pa.float64())
        )
        columns = {
            "IPNetworkID": total["IPNetworkID"],
            "views": views,
            "reloads": total["IsRefresh_sum_sum"],
            "width": width,
        }
        return {"network-traffic": pa.table(columns)}

    keep_expected(files, __file__, repr(listing(files, ADDRESS)), expected)


if __name__ == "__main__":
    command(prepare)
