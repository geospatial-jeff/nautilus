"""The four tests on trip records: every trip of Uber and Lyft in New York City in 2024. The expected results are what
pyarrow computes from the same files."""

from __future__ import annotations

import pyarrow.compute as pc

import nautilus as nt
from jobs.common import HOME, by_pyarrow, collected, copy_all, write_expected
from nautilus import col, count

#: Where the city's Taxi and Limousine Commission serves its files.
SOURCE = "https://d37ci6vzurychx.cloudfront.net/trip-data"
FILES = [f"fhvhv_tripdata_2024-{month:02d}.parquet" for month in range(1, 13)]
#: A folder of their own, because nautilus takes every file of one.
ADDRESS = f"{HOME}/fhvhv-2024"
#: The taxi zones of Newark, Kennedy and LaGuardia airports.
AIRPORTS = [1, 132, 138]


def trips_by_zone(column: str, where: nt.Expr | None = None) -> nt.Grouped:
    trips = nt.read_parquet(ADDRESS)
    if where is not None:
        trips = trips.filter(where)
    # These files state no range for their columns, and nautilus groups only by a key whose range it knows before the
    # run. The cast gives the key the range of its type.
    return trips.with_column("zone", col(column).cast("int16")).group_by("zone")


def zone_revenue() -> nt.Dataset:
    """Per zone of departure: the trips, what riders paid and tipped, what drivers were paid, and the miles."""
    return trips_by_zone("PULocationID").agg(
        trips=count(),
        fares=col("base_passenger_fare").sum(),
        tips=col("tips").sum(),
        driver_pay=col("driver_pay").sum(),
        miles=col("trip_miles").sum(),
    )


def trip_minutes() -> nt.Dataset:
    """Per length of a trip in whole minutes: the trips, their miles and what they cost."""
    minutes = (col("trip_time") / 60).cast("int16")
    trips = nt.read_parquet(ADDRESS).with_column("minutes", minutes)
    return trips.group_by("minutes").agg(
        trips=count(), miles=col("trip_miles").sum(), fares=col("base_passenger_fare").sum()
    )


def airport_pickups() -> nt.Dataset:
    """Of the trips from the three airports, per zone of arrival: how many, and their mean fare, miles and minutes."""
    return trips_by_zone("DOLocationID", col("PULocationID").is_in(AIRPORTS)).agg(
        trips=count(),
        fare=col("base_passenger_fare").mean(),
        miles=col("trip_miles").mean(),
        minutes=(col("trip_time") / 60).mean(),
    )


def congestion_surcharge() -> nt.Dataset:
    """Of the trips that paid the congestion surcharge, per zone of departure: how many, what it brought, and the
    fares."""
    return trips_by_zone("PULocationID", col("congestion_surcharge") > 0).agg(
        trips=count(),
        surcharge=col("congestion_surcharge").sum(),
        fares=col("base_passenger_fare").sum(),
    )


TESTS = {
    "zone-revenue": collected("zone-revenue", zone_revenue, ["zone"]),
    "trip-minutes": collected("trip-minutes", trip_minutes, ["minutes"]),
    "airport-pickups": collected("airport-pickups", airport_pickups, ["zone"]),
    "congestion-surcharge": collected("congestion-surcharge", congestion_surcharge, ["zone"]),
}


def prepare() -> None:
    copy_all(((f"{SOURCE}/{name}", f"{ADDRESS}/{name}") for name in FILES), 4)


def expected() -> None:
    began, arrived = pc.field("PULocationID"), pc.field("DOLocationID")
    fares, miles, seconds = (
        pc.field(n) for n in ("base_passenger_fare", "trip_miles", "trip_time")
    )
    surcharge, trips = pc.field("congestion_surcharge"), pc.scalar(1)
    tables = {
        "zone-revenue": by_pyarrow(
            ADDRESS,
            {"zone": began},
            sums={
                "trips": trips,
                "fares": fares,
                "tips": pc.field("tips"),
                "driver_pay": pc.field("driver_pay"),
                "miles": miles,
            },
        ),
        # A division of integers, so it cuts the seconds off as the cast of the job does.
        "trip-minutes": by_pyarrow(
            ADDRESS,
            {"minutes": pc.divide(seconds, 60)},
            sums={"trips": trips, "miles": miles, "fares": fares},
        ),
        "airport-pickups": by_pyarrow(
            ADDRESS,
            {"zone": arrived},
            sums={"trips": trips},
            means={"fare": fares, "miles": miles, "minutes": seconds.cast("float64") / 60},
            where=began.isin(AIRPORTS),
        ),
        "congestion-surcharge": by_pyarrow(
            ADDRESS,
            {"zone": began},
            sums={"trips": trips, "surcharge": surcharge, "fares": fares},
            where=surcharge > 0,
        ),
    }
    for test, table in tables.items():
        write_expected(test, table)
