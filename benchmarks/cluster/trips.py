"""The four cluster tests on trip records: where the records come from, the job of each test, and what tells whether
its result is right. ``trips.py prepare`` runs in the calling pod before the first run.

The records are in a bucket of an object store and nowhere else; ``README.md`` says what they are. Nothing here may
put a copy of them on the disk of a pod: the tests are of pods that read over the network what they share.

The expected result of a job is what pyarrow computes from the same bucket, so nothing of nautilus has a part in
it. Sums and means of fares are sums of floats, whose last digits depend on the order of the rows, so
:func:`difference` allows them :data:`TOLERANCE`. Counts and keys must be equal. The expected results are in the
bucket too, so that a calling pod that is made anew finds them and does not compute them again.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import hashlib
import os
import pathlib
import sys
import urllib.request
from collections.abc import Callable

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs
import pyarrow.parquet as pq

import nautilus as nt
from nautilus import col, count

#: Where the commission serves its files, and the ones of the tests: "High Volume For-Hire Vehicle" trips of 2024.
SOURCE = "https://d37ci6vzurychx.cloudfront.net/trip-data"
FILES = [f"fhvhv_tripdata_2024-{month:02d}.parquet" for month in range(1, 13)]
#: The bucket of the tests, or a folder in one: that of ``run.py --store``, which tells it through this variable.
HOME = os.environ["TESTS_STORE"].rstrip("/")
#: The address under which nautilus reads the records, and where the expected results are: in a folder of their
#: own, because nautilus takes every file of a folder for input.
ADDRESS = f"{HOME}/fhvhv-2024"
EXPECTED = f"{HOME}/expected"
#: The taxi zones of Newark, Kennedy and LaGuardia airports.
AIRPORTS = [1, 132, 138]
#: By how much of its size a sum or a mean may differ from the expected one.
TOLERANCE = 1e-9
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


def difference(result: pa.Table, expected: pa.Table) -> str | None:
    """The first difference between a result and the expected one, or ``None``. The rows of a result may be in any
    order. The first column of the expected one is the key, by which it is sorted."""
    if set(result.column_names) != set(expected.column_names):
        return f"columns {result.column_names}, expected {expected.column_names}"
    if result.num_rows != expected.num_rows:
        return f"{result.num_rows} rows, expected {expected.num_rows}"
    key = expected.column_names[0]
    result = result.sort_by(key)
    keys = expected[key].to_pylist()
    for name in expected.column_names:
        pairs = zip(result[name].to_pylist(), expected[name].to_pylist(), strict=True)
        for at, (got, want) in enumerate(pairs):
            # No expected value is null, so a null is a difference.
            if got is None or want is None:
                same = False
            elif isinstance(want, float):
                same = abs(got - want) <= TOLERANCE * max(1.0, abs(got), abs(want))
            else:
                same = got == want
            if not same:
                return f"{name} of {key} {keys[at]}: {got}, expected {want}"
    return None


def store() -> pa.fs.S3FileSystem:
    """The bucket as pyarrow reaches it, with the credentials that the cluster gives the pod."""
    # pyarrow gives up on a request that moves no byte for 3 seconds, and copying takes longer than that at times.
    return pa.fs.S3FileSystem(region=os.environ.get("AWS_REGION"), request_timeout=60)


def path_of(address: str) -> str:
    """An ``s3://`` address as pyarrow names it: the bucket and the name in it."""
    return address.removeprefix("s3://")


def copy(files: pa.fs.FileSystem, url: str, address: str) -> int:
    """Copies the file at a URL to an address in the bucket, unless all of it is there. Returns the bytes it
    copied."""
    path = path_of(address)
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as head:
        size = int(head.headers["Content-Length"])
    if files.get_file_info(path).size == size:
        return 0
    copied = 0
    with urllib.request.urlopen(url) as source, files.open_output_stream(path) as target:
        while block := source.read(1 << 23):
            target.write(block)
            copied += len(block)
    if copied != size:
        # The next call finds the size wrong and copies again.
        raise OSError(f"{url}: the answer ended after {copied} of {size} bytes")
    return copied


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


def read_expected(test: str) -> pa.Table:
    """The expected result of a test, as :func:`prepare` wrote it."""
    return pq.read_table(f"{path_of(EXPECTED)}/{test}.parquet", filesystem=store())


def prepare() -> None:
    """Copies to the bucket the files that it lacks, and writes the expected results beside them unless those
    there are of these files and this program."""
    files = store()
    with concurrent.futures.ThreadPoolExecutor(4) as threads:
        copied = sum(
            threads.map(lambda name: copy(files, f"{SOURCE}/{name}", f"{ADDRESS}/{name}"), FILES)
        )
    print(f"copied {copied / 1e9:.1f} GB to {ADDRESS}", file=sys.stderr, flush=True)

    has = files.get_file_info(pa.fs.FileSelector(path_of(ADDRESS)))
    listing = sorted((info.base_name, info.size) for info in has)
    stamp = hashlib.sha256(repr(listing).encode() + pathlib.Path(__file__).read_bytes()).hexdigest()
    home = path_of(EXPECTED)
    if files.get_file_info(f"{home}/stamp").type == pa.fs.FileType.File:
        with files.open_input_stream(f"{home}/stamp") as written:
            if written.read().decode() == stamp:
                return
        # Removed first and written last, so that results of other files are never taken for these.
        files.delete_file(f"{home}/stamp")
    for test, table in expected(files, path_of(ADDRESS)).items():
        pq.write_table(table, f"{home}/{test}.parquet", filesystem=files)
    with files.open_output_stream(f"{home}/stamp") as written:
        written.write(stamp.encode())
    print(f"wrote the expected results to {EXPECTED}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["prepare"]:
        sys.exit("usage: trips.py prepare")
    prepare()
