# API reference

The public Python API, generated from source docstrings. In the examples `nt` is `import nautilus as nt`, and
`col` is `from nautilus import col`.

::: nautilus.read_parquet
    options:
      heading_level: 2
      show_root_heading: true

::: nautilus.read_zarr
    options:
      heading_level: 2
      show_root_heading: true

::: nautilus.read_cog
    options:
      heading_level: 2
      show_root_heading: true

::: nautilus.Window
    options:
      heading_level: 2
      show_root_heading: true

::: nautilus.raster
    options:
      heading_level: 2
      show_root_heading: true

## `Dataset`

Every combinator returns a new `Dataset`, so a value is reusable and side-effect-free.

::: nautilus.Dataset
    options:
      members_order: source
      show_root_heading: false

## `Grouped`

::: nautilus.Grouped
    options:
      members_order: source
      show_root_heading: false

::: nautilus.col
    options:
      heading_level: 2
      show_root_heading: true

::: nautilus.count
    options:
      heading_level: 2
      show_root_heading: true

## `Expr`

::: nautilus.Expr
    options:
      members_order: source
      show_root_heading: false
      filters: ["!^_", "!^document$"]

## `Aggregate`

::: nautilus.Aggregate
    options:
      members_order: source
      show_root_heading: false
      filters: ["!^_", "!^document$"]

::: nautilus.run
    options:
      heading_level: 2
      show_root_heading: true

::: nautilus.run_async
    options:
      heading_level: 2
      show_root_heading: true

::: nautilus.explain
    options:
      heading_level: 2
      show_root_heading: true

::: nautilus.plan
    options:
      heading_level: 2
      show_root_heading: true

## `Output`

::: nautilus.Output
    options:
      members_order: source
      show_root_heading: false

## `RunResult`

::: nautilus.RunResult
    options:
      members_order: source
      show_root_heading: false

## `RunReport`

What `result.telemetry` is. The [telemetry reference](telemetry-reference.md) has the meaning of every metric in it.

::: nautilus.telemetry.report.RunReport
    options:
      members_order: source
      show_root_heading: false

::: nautilus.TelemetryConfig
    options:
      heading_level: 2
      show_root_heading: true

::: nautilus.Tier
    options:
      heading_level: 2
      show_root_heading: true

::: nautilus.RecorderRegistry
    options:
      heading_level: 2
      show_root_heading: true

::: nautilus.telemetry.report.Sink
    options:
      heading_level: 2
      show_root_heading: true

## `nautilus.testing`

::: nautilus.testing
    options:
      members_order: source
      show_root_heading: false
