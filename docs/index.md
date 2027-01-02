---
hide:
  - navigation
  - toc
---

<div class="hero" markdown>

# Nautilus

<p class="hero-tagline">
  Streaming Rust compute engine for chunked data, with a Python API.
</p>

[Quickstart](guide/quickstart.md){ .md-button .md-button--primary }
[Formats & I/O](formats/index.md){ .md-button }
[Benchmarks](benchmarks.md){ .md-button }

</div>

<div class="hero-code" markdown>

=== "GeoTIFF"

    ```py
    import nautilus as nt
    from nautilus import col

    (
        nt.read_geotiff(
            {"red": "s3://sentinel-cogs/.../B04.tif", "nir": "s3://sentinel-cogs/.../B08.tif"},
            missing=0,
            dtype="float32",
        )
        .select(ndvi=(col("nir") - col("red")) / (col("nir") + col("red")))
        .write_geotiff("s3://my-bucket/ndvi.tif")
        .run(memory="2GB")
    )
    ```

=== "Parquet"

    ```py
    import nautilus as nt
    from nautilus import col

    (
        nt.read_parquet("s3://my-bucket/trips/")
        .filter(col("fare_amount") > 0)
        .group_by("pickup_zone")
        .agg(revenue=col("fare_amount").sum(), trips=nt.count())
        .write_parquet("s3://my-bucket/revenue.parquet")
        .run(memory="2GB", daemons=["worker-0:9000", "worker-1:9000"])
    )
    ```

=== "Zarr v3"

    ```py
    import nautilus as nt
    from nautilus import col

    (
        nt.read_zarr("s3://my-bucket/era5.zarr")
        .group_by("latitude", "longitude")
        .agg(max_temp=col("temperature").max(), min_temp=col("temperature").min())
        .write_zarr("s3://my-bucket/extremes.zarr", shard_shape=(256, 256))
        .run(memory="2GB", daemons=["worker-0:9000", "worker-1:9000"])
    )
    ```

</div>

<div class="home-body" markdown>

<div class="grid cards" markdown>

-   **Chunked formats out of the box**

    ---

    Built-in native readers and writers for Parquet, Zarr v3, and GeoTIFF over S3, HTTP, and local storage. Multiple outputs sharing an input run in a single scan.

    [Explore Formats & I/O →](formats/index.md)

-   **Hard memory ceiling**

    ---

    A single process-wide byte budget caps decoders, buffers, and aggregation state. Plans that cannot fit are rejected from headers before reading data.

    [How execution works →](architecture.md)

-   **Single machine to multi-node**

    ---

    Runs across local cores with zero setup, or scales out across `nautilus worker` daemons — in containers, on Kubernetes, or on bare metal — with direct parallel worker-to-S3 Zarr writes.

    [Deploy a cluster →](deploy/cluster.md)

</div>

## 16-pod AWS EKS snapshot

Median runtime across 1–16 single-CPU `c7i-flex.large` pods reading directly from S3 in `us-east-2` (`--memory 1500MB`):

| Workload | Format & operation | 1 pod | 16 pods | Speedup |
|---|---|---:|---:|---:|
| `zone-revenue` | 239M rows Parquet (5.8 GB), `int16` key | 7.97s | 0.66s | **12.1×** |
| `monthly-means` | 1,214 Sentinel-2 GeoTIFFs (6.4 GB) | 18.04s | 1.52s | **11.9×** |
| `airport-pickups` | 239M rows Parquet (5.8 GB), filtered `int16` key | 5.32s | 0.47s | **11.4×** |
| `trips-od-matrix` | 239M rows Parquet (5.8 GB), 3-key hash + `std` | 18.23s | 1.61s | **11.3×** |
| `zonal-temperature` | 1.5B-value ERA5 Zarr v3 array | 16.65s | 1.51s | **11.0×** |
| `satellite-s3` | 1.57B-pixel Sentinel-2 GeoTIFFs → direct S3 Zarr v3 | 38.50s | 3.97s | **9.7×** |

See [Benchmarks](benchmarks.md) for all 13 distributed workloads and scaling efficiency.

</div>
