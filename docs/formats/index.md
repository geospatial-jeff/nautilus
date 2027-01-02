# Formats & I/O

Nautilus reads and writes **Parquet**, **Zarr v3**, and **GeoTIFF (COG)** through native Rust codecs — directly against
local disks, HTTP(S), and Amazon S3 (`s3://`) without mounting a FUSE filesystem.

## Format matrix

| Format | Reader | Writer | Local | HTTP(S) | `s3://` | Notes |
|---|---|---|---|---|---|---|
| **[Parquet](parquet.md)** | `read_parquet` | `write_parquet` | Read / Write | — | Read / Write | Directories, Hive partitions, globs, lists, schema union, Snappy/Zstd |
| **[Zarr v3 & VirtualiZarr](zarr.md)** | `read_zarr` | `write_zarr` | Read / Write | Read | Read / Write | Full Zarr v3 codecs (`zarrs`), `sharding_indexed`, VirtualiZarr `ManifestStore`, Kerchunk Parquet, GeoZarr attrs, direct worker-to-S3 writes |
| **[Icechunk](zarr.md#icechunk-read_icechunk)** | `read_icechunk` | — | Read | Read | Read | Spec V1/V2, branches/tags/snapshots, native + inline + authorized virtual chunks |
| **[GeoTIFF & COG](geotiff.md)** | `read_geotiff` | `write_geotiff` | Read / Write | Read | Read / Write | Aligned stacks, `Window`, non-block-aligned reads, `nt.raster` zonal labels, COG output |

## Atomic commit and no-overwrite guarantee

- **No overwrites:** Every writer checks before running that the destination path or prefix does not already exist. If
  it exists, `nt.run` fails before reading input data.
- **Atomic visibility:** Local outputs write to temporary files and rename on commit; S3 outputs use multipart uploads
  and write final Zarr metadata last. Failed or cancelled runs never leave partial outputs behind.
- **Shared scans:** Passing multiple outputs from the same reader to `nt.run([out1, out2])` reads and decodes the input
  once.

## Object storage, credentials, and proxies {#storage-and-credentials}

`s3://bucket/key` URIs work across all readers and writers. HTTP(S) URLs are supported for unsigned GeoTIFF and Zarr v3
reads.

### Credentials and environment variables

| Variable | Purpose |
|---|---|
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN` | Static or temporary credentials |
| `AWS_ENDPOINT_URL` | Custom S3-compatible endpoint (e.g. `http://minio:9000`) |
| `AWS_REGION` | Bucket region (default `us-east-1`) |
| `AWS_SKIP_SIGNATURE=true` | Unsigned requests for public S3 buckets |
| `HTTPS_PROXY`, `HTTP_PROXY`, `ALL_PROXY`, `NO_PROXY` | Outbound proxy config (add AWS metadata IPs `169.254.170.2`, `169.254.170.23`, `169.254.169.254` to `NO_PROXY`) |
| `SSL_CERT_FILE`, `SSL_CERT_DIR` | Custom CA bundle for TLS verification |

Credential resolution order:

1. Static environment variables (`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`)
2. EKS IRSA (`AWS_ROLE_ARN` + `AWS_WEB_IDENTITY_TOKEN_FILE`)
3. ECS container task role
4. EKS Pod Identity
5. EC2 IMDS (10 s timeout, capped retries)

Temporary role credentials refresh automatically 5 minutes before expiration.

### Per-bucket S3 configuration (`storage_options`)

When a virtual dataset (VirtualiZarr, Kerchunk Parquet, or Icechunk) references chunks across multiple S3 buckets — for
example, a private manifest bucket in `us-west-2` pointing at public archive chunks in `s3://noaa-goes16/` in
`us-east-1` — pass explicit per-bucket settings via `storage_options` or `virtual_chunk_containers`:

```python
import nautilus as nt

ds = nt.read_icechunk(
    "s3://my-bucket/repo.icechunk",
    virtual_chunk_containers={"s3://noaa-goes16/": {"region": "us-east-1", "anonymous": True}},
    storage_options={"region": "us-west-2"},
)
```

Nautilus never silently falls back from `403` to unsigned requests; public buckets must be declared explicitly with
`anonymous=True`. Cross-region S3 redirects (`301 PermanentRedirect` / `400 AuthorizationHeaderMalformed`) are resolved
automatically and cached per bucket.

### Required IAM permissions

- **Read-only (`s3://`):** `s3:ListBucket` (for directories/globs/Zarr groups), `s3:GetObject`.
- **Write (`s3://`):** `s3:ListBucket`, `s3:GetObject`, `s3:PutObject`, `s3:AbortMultipartUpload`, and optionally
  `s3:DeleteObject` (to remove `.nautilus-writing` lock markers and clean up aborted Zarr writes).

## Remote read optimizations

- **Coalesced range reads:** Adjacent Parquet column pages, Zarr chunks, and GeoTIFF tiles are coalesced into fewer
  HTTP/S3 range requests and decoded incrementally as responses stream in.
- **Cluster header cache:** In multi-node runs, each remote file footer or header is fetched from S3/HTTP once by a
  deterministic owner node and served to peers over the internal cache relay.
- **Mid-run consistency:** Input files are checked against `ETag` / `Last-Modified` (or local size and mtime); if a file
  changes mid-run, the run fails rather than producing mixed results.
