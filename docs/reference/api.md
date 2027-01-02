# Python API reference

Public Python API generated from source docstrings. Examples assume `import nautilus as nt` and `from nautilus import col`.

## Readers

::: nautilus.read_parquet
    options:
      heading_level: 3
      show_root_heading: true

::: nautilus.read_zarr
    options:
      heading_level: 3
      show_root_heading: true

::: nautilus.read_icechunk
    options:
      heading_level: 3
      show_root_heading: true

::: nautilus.read_geotiff
    options:
      heading_level: 3
      show_root_heading: true

::: nautilus.Window
    options:
      heading_level: 3
      show_root_heading: true

### `ImageSource`

::: nautilus.ImageSource
    options:
      heading_level: 4
      members_order: source
      show_root_heading: false

::: nautilus.Band
    options:
      heading_level: 3
      show_root_heading: true

::: nautilus.raster
    options:
      heading_level: 3
      show_root_heading: true

### `Raster`

`nautilus.Raster` is the native run-length-encoded label handle returned by `nautilus.raster(...)`. Attach it via
`Dataset.select` or `Dataset.with_column` and use the resulting column as a `group_by` key.

## Writers and outputs

Writers are methods on [`Dataset`](#dataset) that return an [`Output`](#output) for execution via [`nt.run`](#nautilus.run)
or [`nt.run_async`](#nautilus.run_async):

- [`Dataset.write_parquet`](#nautilus.Dataset.write_parquet) — write a single Parquet file locally or to `s3://`
- [`Dataset.write_zarr`](#nautilus.Dataset.write_zarr) — write a Zarr v3 group (with optional `shard_shape` and direct
  parallel worker-to-S3 chunk uploads)
- [`Dataset.write_geotiff`](#nautilus.Dataset.write_geotiff) — write a Cloud-Optimized GeoTIFF locally or to `s3://`

See [Formats & I/O](../formats/index.md) for format-specific guides and runnable examples.

### `Output`

::: nautilus.Output
    options:
      heading_level: 4
      members_order: source
      show_root_heading: false

## Dataset and grouping

### `Dataset`

::: nautilus.Dataset
    options:
      heading_level: 4
      members_order: source
      show_root_heading: false

### `Grouped`

::: nautilus.Grouped
    options:
      heading_level: 4
      members_order: source
      show_root_heading: false

## Expressions and aggregates

::: nautilus.col
    options:
      heading_level: 3
      show_root_heading: true

::: nautilus.lit
    options:
      heading_level: 3
      show_root_heading: true

::: nautilus.when
    options:
      heading_level: 3
      show_root_heading: true

::: nautilus.count
    options:
      heading_level: 3
      show_root_heading: true

### `Expr`

::: nautilus.Expr
    options:
      heading_level: 4
      members_order: source
      show_root_heading: false
      filters: ["!^_", "!^document$"]

### `Aggregate`

::: nautilus.Aggregate
    options:
      heading_level: 4
      members_order: source
      show_root_heading: false
      filters: ["!^_", "!^document$"]

## Execution and planning

::: nautilus.run
    options:
      heading_level: 3
      show_root_heading: true

::: nautilus.run_async
    options:
      heading_level: 3
      show_root_heading: true

::: nautilus.explain
    options:
      heading_level: 3
      show_root_heading: true

::: nautilus.plan
    options:
      heading_level: 3
      show_root_heading: true

### `RunResult`

::: nautilus.RunResult
    options:
      heading_level: 4
      members_order: source
      show_root_heading: false

## Telemetry

### `RunReport`

::: nautilus.telemetry.report.RunReport
    options:
      heading_level: 4
      members_order: source
      show_root_heading: false

::: nautilus.TelemetryConfig
    options:
      heading_level: 3
      show_root_heading: true

::: nautilus.Tier
    options:
      heading_level: 3
      show_root_heading: true

::: nautilus.RecorderRegistry
    options:
      heading_level: 3
      show_root_heading: true

## Cluster (`nautilus.cluster`)

Programmatic worker daemon helpers (see [Distributed clusters](../deploy/cluster.md)).

::: nautilus.cluster.run_daemon
    options:
      heading_level: 3
      show_root_heading: true

::: nautilus.cluster.healthcheck
    options:
      heading_level: 3
      show_root_heading: true

### `WorkerCrashed`

`nautilus.cluster.WorkerCrashed` is a native `RuntimeError` subclass raised when a distributed run loses a worker
daemon, a worker times out, or a worker is already busy serving another run.
