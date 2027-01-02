# Nautilus: implementation plan

What is built and what is next. `DESIGN.md` explains why the engine is structured the way it is.

## Where this stands

The native engine runs bounded array and table pipelines over Parquet, Zarr v3, and GeoTIFF from Python, on one
machine or across worker daemons, inside a hard memory limit with no Python on the data path.

**Built and verified:**

- **Core engine (`crates/`):** planner and `explain`, byte-budgeted streaming runtime, expression compiler, dense and
  keyed reductions, local/HTTP/S3 store with range coalescing and hedged DNS, native blob-store-first S3 writers
  (Parquet streaming multipart upload + single-PUT fast path, Zarr v3 direct parallel worker-to-S3 chunk writes with
  inline `consolidated_metadata` and `.nautilus-writing` killed-run recovery), peer header cache, mutual-TLS /
  shared-secret cluster transport, and multi-process execution (`nautilus worker` + `daemons=`).
- **Python package (`src/nautilus/`):** lazy `Dataset` DSL (`read_parquet`, `read_zarr`, `read_geotiff`, `filter`,
  `select`, `drop`, `rename`, `with_column`, `group_by`, `count_by`, `write_parquet`, `write_zarr`, `write_geotiff`,
  `collect`, `run`, `run_async`, `explain`, `plan`), structured `RunReport` telemetry, and stdlib `argparse` CLI
  (`worker`, `run`, `explain`, `version`) with `pyarrow` as the only runtime dependency.
- **Verification (2027-01-02):** 314 Rust workspace tests, 402 Python tests (including runnable docs and structured
  CLI logging), all 4 GitHub Actions workflows green (`CI`, `wheels` on macOS/Linux x86-64/ARM64, `Docs`, `compose`),
  and 1→2→4→8→16 pod EKS scaling sweeps across 16 dedicated `c7i-flex.large` nodes (zero diffs, zero S3 retries,
  verified cgroup `memory.max` detection, sparse peer mesh, sparse `State::slots` wire compaction, and typed flat
  `u64`/`u128`/arena `HashFold` achieving 18.31s → 1.52s on 239M-row `trips-od-matrix` and 2.06s → 0.41s on
  `network-traffic`).

**Ready to merge `moonshot-native` to `main`.**

---

## Phase 1: Cloud-native outputs and direct worker writes *(S3 complete)*

1. **Write Zarr and Parquet directly to S3** *(done)*: native `BlobWriter` + `BlobUpload` contract in `nautilus-core`
   with S3 implementation in `nautilus-store` (streaming 8 MiB multipart upload + single-PUT fast path for Parquet,
   concurrent `put_batch` + inline Zarr v3 `consolidated_metadata` + `.nautilus-writing` marker for Zarr), with local
   paths as a secondary backend.
2. **Parallel worker-to-S3 writes** *(done)*: for `s3://` Zarr outputs, every worker's `RemoteEncode` writes finished
   chunks directly to the bucket, releases its memory lease immediately, and sends only a zero-body `Encoded::Written`
   receipt back to process 0; process 0 commits array metadata and root `zarr.json` last.
3. **Additional object stores (`gs://`)** *(optional follow-up)*: add GCS over the same `BlobWriter` / `Store`
   interface when needed.

---

## Phase 2: Core query completeness *(complete)*

Lift the expression and grouping restrictions that block common real-world pipelines on Parquet, Zarr, and GeoTIFF.

1. **Ungrouped outputs & global aggregations** *(done)*: `filter`/`select`/`with_column`/`drop`/`rename` pipelines
   stream directly from `scan` to `encode` for `collect()`, `write_parquet()`, and `write_zarr()`, and 0-key
   `group_by().agg(...)` computes global summaries.
2. **Hash-table `group_by` for general keys** *(done)*: `HashFold` supports arbitrary-range and computed integers,
   `Utf8`/`LargeUtf8` strings, `Date32`/`Date64`/`Timestamp`, multi-column composite keys, and explicit
   `drop_nulls=False` alongside the existing flat-array fast path (`KeyLayout::Range`), with distributed wire merging
   over Arrow IPC key batches (`State::keys`).
3. **Post-aggregation transforms** *(done)*: `CompiledPost` runs post-aggregation `filter` (`HAVING`) and `select`
   inside `LocalEncode`/`RemoteEncode` on both table and Zarr block outputs.
4. **Broader Parquet inputs** *(done)*: `read_parquet` accepts lists of paths, globs (`*`, `**`, `?`, `[abc]`), and
   nested Hive-partitioned directories on local disk and S3, unioning differing file schemas by column name with nulls
   for missing optional columns and refusing type conflicts clearly.
5. **Expressions & statistical aggregates** *(done)*: added `when`/`then`/`otherwise`, `lit`, unary `-a`, `abs`,
   `sqrt`, `log`, `is_null`, `is_not_null`, `fill_null`, `between`, `%`, `**`, safe numeric promotion, Welford/Chan
   parallel `var(ddof=0|1)` and `std(ddof=0|1)`, and boolean `any()`/`all()`.

---

## Phase 3: Array and geospatial completeness *(complete)*

Make Zarr v3 and GeoTIFF outputs self-describing and remove manual geometry workarounds. (Zarr v2 is explicitly out of
scope; Nautilus supports Zarr v3 only.)

1. **Zarr v3 coordinates and sharding** *(done)*:
   - `GroupWriter` preserves 1-D coordinate arrays (`latitude`, `longitude`, `time`, or pixel-center `y`/`x` derived
     from GeoTIFF spatial transforms) alongside data arrays and includes them in inline `consolidated_metadata`.
   - Full Zarr v3 `sharding_indexed` codec support on both read (parallel shard index loading from start or end with
     CRC32C verification, sparse shard/chunk skipping, and exact byte-range inner-chunk reads) and write
     (`write_zarr(path, shard_shape=...)` with CRC32C index footers).
   - Opening a Zarr v3 group fetches all 1-D coordinate array chunks in a single parallel batch.
2. **GeoTIFF ergonomics, spatial metadata, and COG outputs** *(done)*:
   - `window` is optional on `read_geotiff(source, window=None)`, defaulting to the full extent of the finest band.
   - Arbitrary non-block-aligned GeoTIFF windows work in both `write_zarr` (re-chunked cleanly onto the source's natural
     tile size) and `write_geotiff`.
   - CRS (EPSG) and window-adjusted 6-parameter affine geotransforms are preserved from GeoTIFF inputs into Zarr v3
     root attributes (`geo:transform`, `proj:code`, plus 1-D pixel-center `y`/`x` coordinates) and GeoTIFF output tags.
   - Native Cloud-Optimized GeoTIFF sink (`write_geotiff(path)`) streaming directly to S3 or local paths with
     front-loaded IFD (Classic TIFF LE or BigTIFF LE), planar Deflate-compressed tiles, GeoTIFF CRS/transform tags, and
     `GDAL_NODATA`, supporting single- and multi-band 2-D outputs.

---

## Phase 4: Cluster reliability at larger scale *(complete)*

Fix operational and I/O limits that show up past 4 pods or in shared Kubernetes clusters.

1. **Container memory-limit detection** *(done)*: `nautilus-runtime::memory::machine_bytes()` detects Linux cgroup v2
   (`memory.max`, walking `/proc/self/cgroup` hierarchy) and cgroup v1 (`memory.limit_in_bytes`, ignoring unlimited
   kernel sentinels) and caps against host RAM so containers without `--memory` budget against their pod limit.
2. **Adaptive store concurrency and backoff (`nautilus-store`)** *(done)*:
   - Per-store AIMD concurrency limiter (`AdaptiveSlots`) halves effective concurrency on HTTP `429`/`503` (debounced
     with a shared cooldown) and recovers additively after clean windows, updating telemetry `capacity`.
   - Bounded AWS IAM/IMDS/Pod-Identity/STS credential fetches with a 10 s per-read timeout (`with_read_timeout`), 10 s
     retry timeout, and capped credential retries (`CREDENTIAL_ATTEMPTS = 2`) instead of ~170 s hangs.
   - Local file `(size, mtime)` version fingerprinting (`Listed::version` + `Store::read_local_checked` wired through
     `nautilus-cache`) and unversioned HTTP `Last-Modified` / `Content-Length` fallback fingerprints detect files
     modified between planning and reading.
3. **Worker daemon operational hardening** *(done)*:
   - `nautilus worker` handles `SIGTERM` identically to `SIGINT` (notifying active runs and exiting `0` cleanly instead
     of hard-crashing with `143`).
   - Added `--data-port` to `nautilus worker` (`run_daemon` / `_native.serve` / `Daemon`) for fixed peer ports behind
     firewalls and Kubernetes `NetworkPolicy`.
   - Skipped reserving 64 MiB (`ROOM_BYTES`) of peer receive room on processes that receive no peer payloads
     (`deal::largest_payload(plan) == 0`).
   - Eliminated the duplicate `Use::Cache` TCP clique and `N * (N - 1)` cache reader threads by multiplexing cache
     controls over existing connections (`Connection::set_control_tap` + 2-hop star relay through process 0), and
     switched worker↔worker peering to a sparse merger-neighbor topology (`Deal::peer_neighbors`: `N - 1` star
     connections on ungrouped/single-group jobs instead of `N * (N - 1)`).

---

## Deferred (build only when a concrete workload requires it)

These items remain out of scope until real workloads justify their complexity:

- **Checkpointing and resume across failures.** Saves operator/reduction state periodically to a manifest so killed
  multi-hour jobs can resume without recomputing closed groups. Defer until S3 writes and hash-table state layouts
  stabilize.
- **Unbounded streams, event-time watermarks, and mid-run results.** Growing input lists, late-data handling, and
  updating open group outputs while a run is still in progress.
- **Coordinator-less clusters ("no special calling process").** Direct worker-to-S3 writes (Phase 1) remove the
  calling process as a data bottleneck without requiring distributed consensus.
- **Joins and sorts.** Per `DESIGN.md`, do not hand-roll a general SQL join engine; integrate DataFusion behind a
  single operator boundary only when workloads require joins or sorts that do not fit after `collect()`.
- **Deterministic float summation.** Fixing fold order across threads/processes trades away parallel throughput for
  ULP-level reproducibility.
- **Python UDFs on the data path.** Permanently out of scope: no Python runs per row or per batch.

---

## Known performance costs

Investigate one at a time when profiles or EKS benchmarks show them as the dominant cost:

- **Split memory accounting:** the reader pays for all decoded blocks of a split at once even though a scan instance
  only holds one or two blocks in memory at a time, which leaves threads idle at tight memory limits.
- **Pass-through columns:** expressions that reference a plain column still copy through strip evaluation.
- **Shared cache memory:** `--cache` is carved out of the same memory limit as reader splits, and images referenced by
  multiple items can be fetched by more than one pod.

---

## Working in several checkouts

`README.md` has the build and test commands, and `.github/workflows/ci.yml` lists the checks required before merge.

**One checkout, one environment, and one build directory.** `maturin develop` writes the compiled module into
`src/nautilus/`. Never share a `target/` directory between checkouts: Cargo compares timestamps across matching crate
names and can skip rebuilding changed files. On APFS (macOS), clone a build directory with `cp -cRp OTHER/target target`.
