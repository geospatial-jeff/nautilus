---
hide:
  - navigation
  - toc
---

<div class="hero" markdown>

# Nautilus

<p class="hero-tagline">Computes over large arrays and tables on all cores of one machine or of several, inside a memory limit that you set — describe the computation in Python, and a compiled engine runs it.</p>

[Get started](getting-started.md){ .md-button .md-button--primary }
[Design](design.md){ .md-button }

</div>

<div class="hero-code" markdown>

```python
import nautilus as nt
from nautilus import col

stations = nt.read_parquet("readings.parquet").group_by("station")
# same computation; threads=4 is the only change:
stations.agg(mean=col("temperature").mean()).collect()
stations.agg(mean=col("temperature").mean()).collect(threads=4)
```

</div>

---

<div class="grid cards" markdown>

-   :material-vector-triangle:{ .lg .middle } __All cores__

    ---

    Any free thread runs whichever stage has work — no Python code runs between the start and the result. Worker
    daemons add the cores of other machines to the same run.

    [:octicons-arrow-right-24: Concepts](design.md)

-   :material-transit-connection-variant:{ .lg .middle } __Inside a memory limit__

    ---

    Files are read in pieces that flow through the stages, and the reader waits when the limit is reached.

    [:octicons-arrow-right-24: Getting started](getting-started.md)

-   :material-table:{ .lg .middle } __Arrow-first__

    ---

    Tables enter and leave as Arrow — `collect` returns a `pyarrow.Table`. Arrays are read from Zarr v3 and GeoTIFFs and written as Zarr v3 or Cloud-Optimized GeoTIFFs.

    [:octicons-arrow-right-24: Glossary](glossary.md)

-   :material-chart-line:{ .lg .middle } __Built-in telemetry__

    ---

    Every run records rows, the time of each stage, the bytes read, and the peak memory — read them to see where time goes.

    [:octicons-arrow-right-24: Telemetry](api.md#runreport)

</div>
