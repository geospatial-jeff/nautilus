"""The jobs of the benchmarks, which run in the pods: ``python -m jobs``. ``run.py`` reads :data:`TESTS` on a machine
that has only Python, so this file imports nothing."""

#: The module of each test.
TESTS = {
    "zone-revenue": "trips",
    "trip-minutes": "trips",
    "airport-pickups": "trips",
    "congestion-surcharge": "trips",
    "network-traffic": "traffic",
    "zonal-temperature": "climate",
    "temperature-extremes": "climate",
    "satellite-images": "satellite",
    "crop-moisture": "moisture",
    "monthly-means": "monthly",
    "provider-zones": "queries",
    "high-fare-trips": "queries",
    "ndvi-cog": "rasters",
    "trips-od-matrix": "scale",
    "clickbench-regions": "scale",
    "temperature-extremes-s3": "scale",
    "satellite-s3": "scale",
    "icechunk-roms-s3": "icechunk_bench",
    "icechunk-noaa-ohc": "icechunk_bench",
}
