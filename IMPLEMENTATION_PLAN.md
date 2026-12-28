# Nautilus: implementation plan

What is built and what is next. `DESIGN.md` says why; read it first, because the packages below rely on its rules
for tickets, state and memory.

## Goal of this prototype

Three jobs, timed and checked by `benchmarks/targets/`. "Needed" is what a short program reaches in the same round,
so always compare inside one round. "Probe" is a program on the same kind of runtime, written for these jobs only.
Probe and engine took turns in one round on 2026-12-28, at 2 GB; the figures are medians. The control of line 1 ran in
an earlier round of that day.

| Line | Needed | Probe | Engine |
|---|---|---|---|
| 1. Season, scale M, 25 and 100 ms a request | control / 1.5: 8.3 and 10.2 s; peak RSS at most 2.2 GB at `memory="2GB"` | 4.1 and 4.2 s at 1.1 GB | 3.7 and 4.0 s at up to 1.3 GB, from a plan written by hand |
| 2. Parquet, sum and count by key, 8 threads | DuckDB: 1,000M rows/s | 1,760M | 2,440M |
| 3. Zarr, mean per latitude, 8 threads | numpy loop: 1,150M cells/s | 1,350M | 1,390M, from a plan written by hand |
| 4. No Python on the data path | no Python frame between start and result | | none in all three jobs |

Work that moves none of these lines is not done before they hold.

## Step 1: the skeleton · done

All three jobs run through the contracts in `nautilus-core` and are EQUAL in their runners, the season at scales S and
M and inside its limit.

- **Parquet** goes through every layer: the definition API, the plan document, a planner that knows only this job, the
  four stages.
- **Season and Zarr** start from physical plans written by hand in `native/nautilus-engine/src/hand_built.rs`, which
  `nautilus._native.hand_built(job, ...)` runs. Their `engine_job.py` calls it until the planner makes these plans.

Each package of step 2 replaces one working part and can run its real job from its first hour. The top of each crate
says what is not built in it yet. What is missing is refused by name, with one exception: `nautilus-cog` does not look
at the nodata value of a file, so its cells arrive as values.

### Crates, in `native/`

| Crate | Its job | May use |
|---|---|---|
| `nautilus-core` | the plan format, the physical plan and the contracts; no behaviour | arrow, serde |
| `nautilus-runtime` | threads, tickets, advances, fetching, the memory limit, the allocator | core, store |
| `nautilus-store` | byte ranges from HTTP, object stores and local files | core |
| `nautilus-expr` | compiles expressions to kernels and runs them over strips | core |
| `nautilus-reduce` | the state layouts of `group_by` | core |
| `nautilus-operators` | turns a physical plan into the instances of the four stages: scan, state, encode, sink | core, expr, reduce |
| `nautilus-cog`, `nautilus-zarr`, `nautilus-parquet` | one format each, reading and writing | core |
| `nautilus-engine` | the planner, `explain`, and the call that runs a plan | all above |
| `nautilus-py` | the binding; sets the global allocator | engine, pyo3 |

`native/Cargo.toml` pins every dependency; zstd is the version that parquet uses. The doc comments in `nautilus-core`
carry the full contract: what a caller may assume and what an implementer must guarantee. `save` and `load` return
"cannot save" until step 4.

### The definition API to build

The plan crosses to the engine as a JSON document, whose format `nautilus-core` defines and versions, and a list of
constants (tables as Arrow streams, rasters). So the Python side can be tested without an engine and a plan can be kept
in a file. `native/nautilus-core/tests/plans/` has the documents of the three jobs. `nt.raster` turns its array into
runs of equal labels when it is called and lets the array go, so that 151 MB of numpy do not count against the limit.

This program is what has to work. With imports and `job = jobs.load()` before it, it is `engine_job.py` of
line 1:

```python
scenes = pa.Table.from_pylist(
    [{"month": s.month, "iso_year": s.iso_year, "iso_week": s.iso_week, **s.urls} for s in job.scenes]
)
images = nt.read_cog(
    scenes,
    bands=["red", "nir", "scl"],                                     # columns of `scenes` that hold addresses
    window=nt.Window(job.row_off, job.col_off, job.height, job.width),
    align_to="red",                                                  # scl is repeated onto the grid of red
)
red, nir = col("red"), col("nir")
r, n = red.cast("float32"), nir.cast("float32")
ndvi = images.filter(col("scl").is_in([4, 5, 6, 7, 11]) & (red != 0) & (nir != 0)).select(
    "month", "iso_year", "iso_week", "y", "x",
    ndvi=(n - r) / (n + r),
    field_id=nt.raster(field_raster(job.height, job.width), missing=0),
)
value = col("ndvi")
monthly = ndvi.group_by("month", "y", "x").agg(ndvi_max=value.max(), clear_count=value.count().cast("uint16"))
weekly = ndvi.group_by("iso_year", "iso_week", "field_id").agg(mean_ndvi=value.mean(), n_clear=value.count())
report = nt.run(
    [monthly.write_zarr(job.out / "monthly.zarr"), weekly.write_parquet(job.out / "field_week.parquet")],
    memory=int(os.environ.get("SEASON_MEMORY_LIMIT", 2_000_000_000)),    # bytes, or text such as "2GB"
)
```

Lines 2 and 3 are `nt.read_parquet(path).group_by("key").agg(...)` and
`nt.read_zarr(path).group_by("latitude").agg(...)`, each ended by `.collect(threads=8)`, which returns a
`pyarrow.Table`. `nt.explain(outputs)` returns text.

### Commands

`README.md` has the commands to build and test, and `.github/workflows/ci.yml` those that must pass before a merge.

**One checkout, one environment and one build directory per builder.** `maturin develop` writes the compiled module
into `src/nautilus/`. Never share a build directory between checkouts: cargo takes the same crate in two checkouts
for one and compares only times, so a build can finish at once with the other builder's code in it. To save time and
disk, copy the skeleton's: `cp -cRp SKELETON/native/target native/target` costs almost nothing on this file system,
and only our own crates are built again.

## Step 2: the first wave · eight packages and one integrator

All eight start together from the skeleton, and none waits for another. Paths have one owner. A change to
`nautilus-core` or `native/Cargo.toml` is asked of package 4 on the board. Rust tests live in the crate they test.
The doc comments that state a crate's job and what must not be broken in it are part of its package.

A package is accepted by results that do not depend on what else the machine is doing: values, counts, bytes, and
ratios between two programs that take turns in one process. The loop to compare with is kept in the crate's
`benches/`. Seconds are measured only by the integrator.

| # | Owns | Accepted when |
|--:|---|---|
| 1 Runtime and memory | `native/nautilus-runtime` | Random graphs with and without keys, state in the scan, groups that close midway, random delays and orders: every payload is handled exactly once, no advance overtakes one, each stage is told only when the one before has delivered. No hang at the smallest limit that is accepted. After every run, a failed one too, all bytes are given back. An error, a panic or Ctrl-C ends the run within 1 s, leaves no thread and commits nothing. Season M at 1, 2 and 4 GB: peak RSS at most 1.1 times the limit in 5 of 5 runs. The report gives time per operator, time spent waiting for memory, requests, and peaks of paid, live and resident bytes |
| 2 Python API | `src/nautilus`, `native/nautilus-py`, `tests/`, `benchmarks/targets/*/engine_job.py`, `README.md`, `pyproject.toml`, `uv.lock`, `ci.yml` | The program above and those of lines 2 and 3 build the expected plans, compared with stored documents. A wrong name, type or dimension raises before a byte of data is read, and names the verb that caused it. Line 4: with `sys.monitoring` counting Python frames on every thread, all three jobs run none between start and result |
| 3 Planner and `explain` | `native/nautilus-engine` | Its plans for the three jobs equal the hand-built ones, which are then deleted, with `_native.hand_built`. Blocks equal those of a brute-force search on random grids. A window that touches 4 of 1,024 tiles fetches 4; the season needs at most 1,600 requests. The largest open state it computes equals the one a replay of the order finds. The two outputs of the season share one scan. Everything in `DESIGN.md` that is refused is refused before the first read, with names and sizes. `explain` shows stages, who holds each state, order, requests and memory |
| 4 Operators and contracts | `native/nautilus-operators`, `native/nautilus-core`, `native/Cargo.toml` | Against an `Out` that only records: the same reduction held by the scan and by owners gives the same result, for 1 to 12 scan instances and random orders of splits and advances. A filter and missing values stay apart on the way to an owner: counts of rows and of a column differ as in pyarrow. The four stages take at most 1.05 times the thread time of the same kernels called in a loop |
| 5 COG and fetching | `native/nautilus-cog`, `native/nautilus-store` | 20 random windows that cut tiles, and tiles at the edge of an image, equal what rasterio reads; the nodata value arrives as missing. A 503, a cut answer and a stall are retried. A compression or layout that is not supported is refused by name. Decoding takes at most 1.05 times the thread time of the probe's |
| 6 Zarr and Parquet | `native/nautilus-zarr`, `native/nautilus-parquet` | **Zarr:** an array with real zeros and zarr-python's default settings gives numpy's mean. Cells are missing by `_FillValue` (for floats xarray writes it as base64 text), `missing_value` or the argument `missing`, and only then has a column a mask; absent chunks read as `fill_value`. zarr-python reads what the sink writes, zstd level 1, NaN and `_FillValue` for missing floats. Format 2 and unknown codecs are refused by name. **Parquet:** only the columns used are read, the range of an integer key comes from the footers, nulls arrive as missing. **Both:** a run killed at a random moment leaves nothing that opens, and a second run over its remains is right. Decoding takes at most 1.1 times the thread time of the probe's |
| 7 Expressions | `native/nautilus-expr` | Equal to numpy on random expressions of `+ - * /`, comparisons, `& \| ~`, `is_in` and `cast`, with NaN, overflow and repeated bands, and to pyarrow with missing cells. A subexpression that two outputs use runs once. NDVI takes at most 3 times the loop written by hand (2.5 in the probe) |
| 8 Reductions | `native/nautilus-reduce` | Sum, count, min, max and mean, in every layout of `KeyLayout`, equal to numpy and pyarrow on random input, also when folded in parts and merged. Keys that are constant in a split may be text. A `cast` on a count sets the width of the state, and an overflow is an error: the season's monthly state is 6 bytes a pixel. Labels and narrow integer keys take at most 1.25 times the probe's loops |

**9 Integration** owns `DESIGN.md`, this file, `native/Cargo.lock` and `benchmarks/targets/` except `engine_job.py`.
It merges a package as soon as it is accepted, runs all tests, and then asks for a quiet machine and runs one round,
5 runs of each program. Seconds count here and nowhere else:

| Measured in one round | Must be | Examined above |
|---|---|---|
| Season M at 2 GB, 25 and 100 ms | control / 1.5 | 5.1 and 5.3 s |
| Season M at 1 GB | | 1.2 times the time at 4 GB |
| Parquet, median | faster than DuckDB | 1.2 times the probe's time |
| Zarr, median | faster than the numpy loop | 1.1 times the probe's time |

**The wave is done** when all four lines hold in one round, run from Python on the merged branch, and the table at
the top has the figures.

**Look at this first,** because it would change the design and not just a package: whether the random tests of
package 1 find a lost payload, and whether the memory limit holds with Python in the process, which no probe had.

## Step 3: tune to the lines

Only what the report shows to be the largest cost, one change at a time. Known candidates: the reader pays only for the
decoded blocks that are in memory (see the known limits in `DESIGN.md`); buffers the scan hands to owners are reused
instead of mapped anew; expressions that are a plain column skip the strips.

## Step 4: what a script cannot do

In this order, because each uses the one before:

1. **Resume.** `save` and `load` for every operator, reduction and sink, tested at random points of random runs. The
   runtime saves every few seconds and writes a manifest; `run(..., checkpoint=path)` continues from it. Accepted
   when the season, killed at 100 random moments, always ends EQUAL and never reads a finished month again.
2. **Scenes that arrive.** A source whose list grows. Accepted when the season, fed scene by scene, ends EQUAL.
3. **Event time.** Months and weeks close by the scenes' time and an allowed delay. Accepted when scenes in shuffled
   order give the same result, and one that is too late is reported.
4. **Results kept up to date.** The monthly output has the current maximum while the month is open.

After that, by what the next real job asks for: a hash table for integer keys without a narrow range (the probe's
took 2.5 thread-ns a row, and `table/ints.rs` on `moonshot` is one to start from), array outputs for any window, a
second machine, or DataFusion behind one crate for joins, sorts, text keys and SQL.
