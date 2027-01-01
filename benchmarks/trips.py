"""The four tests on trip records: where the records come from, the job of each test, and the same job in pyarrow, which
gives its expected result. ``trips.py prepare`` runs in the calling pod before the first run. ``README.md`` says what the
records are.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs
import pyarrow.parquet as pq
from common import HOME, Test, command, copy_all, keep_expected, listing, path_of, store

import nautilus as nt
from nautilus import col, count

#: Where the commission serves its files, and the ones of the tests: "High Volume For-Hire Vehicle" trips of 2024.
SOURCE = "https://d37ci6vzurychx.cloudfront.net/trip-data"
FILES = [f"fhvhv_tripdata_2024-{month:02d}.parquet" for month in range(1, 13)]
#: The address under which nautilus reads the records: a folder of their own, because it takes every file of one.
ADDRESS = f"{HOME}/fhvhv-2024"
#: The taxi zones of Newark, Kennedy and LaGuardia airports.
AIRPORTS = [1, 132, 138]
#: The columns that the jobs read, of the 24 that a file has.
_COLUMNS = [
    "PULocationID",
    "DOLocationID",
    "trip_miles",
    "trip_time",
    "base_passenger_fare",
    "congestion_surcharge",
    "tips",
    "driver_pay",
]


def zone_revenue(trips: nt.Dataset) -> nt.Dataset:
    """Per taxi zone: the trips that began there, what their riders paid and tipped, what their drivers were paid,
    and how far they went."""
    return _by_zone(trips, "PULocationID").agg(
        trips=count(),
        fares=col("base_passenger_fare").sum(),
        tips=col("tips").sum(),
        driver_pay=col("driver_pay").sum(),
        miles=col("trip_miles").sum(),
    )


def trip_minutes(trips: nt.Dataset) -> nt.Dataset:
    """Per length of a trip in whole minutes: how many trips took that long, how far they went and what they cost."""
    minutes = (col("trip_time") / 60).cast("int16")
    return (
        trips.with_column("minutes", minutes)
        .group_by("minutes")
        .agg(trips=count(), miles=col("trip_miles").sum(), fares=col("base_passenger_fare").sum())
    )


def airport_pickups(trips: nt.Dataset) -> nt.Dataset:
    """Where the trips from the three airports went. Per zone of arrival: how many, and their mean fare, length
    and time."""
    from_an_airport = trips.filter(col("PULocationID").is_in(AIRPORTS))
    return _by_zone(from_an_airport, "DOLocationID").agg(
        trips=count(),
        fare=col("base_passenger_fare").mean(),
        miles=col("trip_miles").mean(),
        minutes=(col("trip_time") / 60).mean(),
    )


def congestion_surcharge(trips: nt.Dataset) -> nt.Dataset:
    """Per zone of departure: the trips that paid the congestion surcharge, what it brought in, and their fares."""
    charged = trips.filter(col("congestion_surcharge") > 0)
    return _by_zone(charged, "PULocationID").agg(
        trips=count(),
        surcharge=col("congestion_surcharge").sum(),
        fares=col("base_passenger_fare").sum(),
    )


def _by_zone(trips: nt.Dataset, column: str) -> nt.Grouped:
    # Not `group_by(column)`: these files state no range for their columns, and nautilus groups only by a key
    # whose range it knows before the run. The cast gives the key the range of its type.
    return trips.with_column("zone", col(column).cast("int16")).group_by("zone")


def _began(rows: pa.Table) -> pa.Table:
    return rows.append_column("zone", rows["PULocationID"])


def _lasted(rows: pa.Table) -> pa.Table:
    # Of integers, so it cuts the seconds off as the cast of the job does.
    return rows.append_column("minutes", pc.divide(rows["trip_time"], 60))


def _left_an_airport(rows: pa.Table) -> pa.Table:
    airports = pa.array(AIRPORTS, rows["PULocationID"].type)
    kept = rows.filter(pc.is_in(rows["PULocationID"], value_set=airports))
    minutes = pc.divide(pc.cast(kept["trip_time"], pa.float64()), 60.0)
    return kept.append_column("zone", kept["DOLocationID"]).append_column("minutes", minutes)


def _was_charged(rows: pa.Table) -> pa.Table:
    kept = rows.filter(pc.greater(rows["congestion_surcharge"], 0))
    return kept.append_column("zone", kept["PULocationID"])


@dataclasses.dataclass(frozen=True)
class Job:
    """One test: its job as a nautilus program, and the same job in pyarrow, which gives the expected result."""

    #: From the trips to one row per ``key``, with the column ``trips`` and those of ``sums`` and ``means``.
    program: Callable[[nt.Dataset], nt.Dataset]
    key: str
    #: In pyarrow: the rows of a part of a file that the job keeps, with the column ``key`` and whatever else
    #: ``sums`` and ``means`` name.
    kept: Callable[[pa.Table], pa.Table]
    #: Per column of the result, the column of ``kept`` that it is the sum or the mean of.
    sums: dict[str, str] = dataclasses.field(default_factory=dict)
    means: dict[str, str] = dataclasses.field(default_factory=dict)

    def part(self, rows: pa.Table) -> pa.Table:
        """Per key of some rows: how many the job keeps, and of each column it reads the sum and the number of
        cells that are not null. Parts can be added up, which the results themselves cannot: a mean cannot.
        """
        columns = sorted({*self.sums.values(), *self.means.values()})
        each = [(column, how) for column in columns for how in ("sum", "count")]
        return self.kept(rows).group_by(self.key).aggregate([([], "count_all"), *each])

    def whole(self, parts: list[pa.Table]) -> pa.Table:
        """The expected result, sorted by key, from the parts of all rows."""
        table = pa.concat_tables(parts)
        added = [(name, "sum") for name in table.column_names if name != self.key]
        total = table.group_by(self.key).aggregate(added)
        result = {self.key: total[self.key], "trips": total["count_all_sum"]}
        for name, column in self.sums.items():
            result[name] = total[f"{column}_sum_sum"]
        for name, column in self.means.items():
            cells = pc.cast(total[f"{column}_count_sum"], pa.float64())
            result[name] = pc.divide(pc.cast(total[f"{column}_sum_sum"], pa.float64()), cells)
        return pa.table(result).sort_by(self.key)


JOBS = {
    "zone-revenue": Job(
        zone_revenue,
        "zone",
        _began,
        sums={
            "fares": "base_passenger_fare",
            "tips": "tips",
            "driver_pay": "driver_pay",
            "miles": "trip_miles",
        },
    ),
    "trip-minutes": Job(
        trip_minutes,
        "minutes",
        _lasted,
        sums={"miles": "trip_miles", "fares": "base_passenger_fare"},
    ),
    "airport-pickups": Job(
        airport_pickups,
        "zone",
        _left_an_airport,
        means={"fare": "base_passenger_fare", "miles": "trip_miles", "minutes": "minutes"},
    ),
    "congestion-surcharge": Job(
        congestion_surcharge,
        "zone",
        _was_charged,
        sums={"surcharge": "congestion_surcharge", "fares": "base_passenger_fare"},
    ),
}


def _test(job: Job) -> Test:
    return Test(lambda: job.program(nt.read_parquet(ADDRESS)), [job.key])


TESTS = {name: _test(job) for name, job in JOBS.items()}


def expected(files: pa.fs.FileSystem, folder: str) -> dict[str, pa.Table]:
    """The expected result of every job over the ``*.parquet`` files of a folder, computed one row group at a
    time, because a pod has no room for a year of trips."""
    found = files.get_file_info(pa.fs.FileSelector(folder))
    parts: dict[str, list[pa.Table]] = {test: [] for test in JOBS}
    for path in sorted(info.path for info in found if info.path.endswith(".parquet")):
        file = pq.ParquetFile(files.open_input_file(path), pre_buffer=True)
        for group in range(file.num_row_groups):
            rows = file.read_row_group(group, columns=_COLUMNS)
            for test, job in JOBS.items():
                parts[test].append(job.part(rows))
    return {test: job.whole(parts[test]) for test, job in JOBS.items()}


def prepare() -> None:
    """Copies to the bucket the files that it lacks, and writes the expected results beside them."""
    files = store()
    copy_all(files, ((f"{SOURCE}/{name}", f"{ADDRESS}/{name}") for name in FILES), 4)
    keep_expected(
        files, __file__, repr(listing(files, ADDRESS)), lambda: expected(files, path_of(ADDRESS))
    )


if __name__ == "__main__":
    command(prepare)
