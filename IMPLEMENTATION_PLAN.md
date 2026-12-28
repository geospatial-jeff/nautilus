# Nautilus: implementation plan

What is built and what is next. `DESIGN.md` says why; read it first, because the packages below rely on its rules
for tickets, state and memory.

## Goal of this prototype

Three jobs, timed and checked by `benchmarks/targets/`. "Needed" is what a short program reaches in the same round,
so always compare inside one round. "Probe" is a program written for that one job before the engine existed.

| Line | Needed | Probes | Engine |
|---|---|---|---|
| 1. Season, scale M, 25 and 100 ms a request | control / 1.5: 8.3 and 10.2 s; peak RSS at most 2.2 GB at `memory="2GB"` | 3.9 and 4.2 s at 1.2 GB | not built |
| 2. Parquet, sum and count by key, 8 threads | DuckDB: 993M rows/s | 1,279 to 1,690M | not built |
| 3. Zarr, mean per latitude, 8 threads | numpy loop: 1,130M cells/s | 1,370 to 1,475M | not built |
| 4. No Python on the data path | no Python frame between start and result | | not built |

Work that moves none of these lines is not done before they hold.

## Step 1: the skeleton · next, one agent

### Remove the Python engine

`main` keeps it. One commit that only deletes comes first.

| Fate | Paths |
|---|---|
| Deleted | everything in `src/nautilus/`, `tests/`, `examples/`, `conformance/`, `deploy/`, `overrides/`; `docs/` except the two `nautilus-lockup*.svg`; `benchmarks/geospatial/`, `benchmarks/baseline.json`; `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `mkdocs.yml`, `PERFORMANCE_CHANGELOG.md`; the workflows `bench-pinned`, `bench-rebaseline`, `compose`, `docs` |
| Rewritten | `README.md` (what runs today, and nothing else), `pyproject.toml`, `.github/workflows/ci.yml`, `.gitignore` |
| Unchanged | `benchmarks/targets/`; `infra/`, which describes a machine and not the engine; `CLAUDE.md` and `.claude/`, which are the owner's. Their examples name deleted files, and `perf-loop` describes deleted commands: the owner decides |

`src/nautilus/` becomes the definition API: typed Python that builds a plan, and the compiled module
`nautilus._native`. It has no runtime, no command line and no operator classes.

### Crates, in `native/`

| Crate | Its job | May use |
|---|---|---|
| `nautilus-core` | the plan format and the contracts below; no behaviour | arrow, serde |
| `nautilus-runtime` | threads, tickets, advances, saves, fetching, the memory limit, the allocator | core, store |
| `nautilus-store` | byte ranges from HTTP, object stores and local files | core |
| `nautilus-expr` | compiles expressions to kernels and runs them over strips | core |
| `nautilus-reduce` | the state layouts of `group_by` | core |
| `nautilus-cog`, `nautilus-zarr`, `nautilus-parquet` | one format each, reading and writing | core |
| `nautilus-engine` | the planner; builds the operators and calls the runtime | all above |
| `nautilus-py` | the binding; sets the global allocator | engine, pyo3 |

A test reads `cargo metadata` and fails if any crate but `nautilus-py` depends on pyo3. The skeleton declares every
dependency, pinned: arrow and parquet 60.3.0, object_store 0.14.3, tokio 1.55, libdeflater 1.27, zstd 0.14 (the
version parquet uses), crossbeam-channel 0.5, mimalloc 0.1, pyo3 0.30.1, pyo3-arrow 0.21.0, proptest 1.

### Contracts, in `nautilus-core`

The skeleton may correct these while it makes them compile; the committed crate then counts, not this list. The doc
comments in the crate carry the full contract, `DESIGN.md`'s three rules for tickets included.

```rust
pub type Rank = u64;                       // place of a split in the order of a run

pub struct Split {
    pub item: u32,                         // row of the item table (a scene, a time step, a row group)
    pub blocks: Vec<BlockId>,              // neighbours, fetched together
    pub reads: Vec<ReadRange>,             // object and byte range; the store joins those that touch
    pub decoded_bytes: u64,                // what the plan keeps of all blocks
}
pub trait Source: Send + Sync {
    fn schema(&self) -> &DatasetSchema;    // per column: name, type, the dimensions it varies along
    fn grid(&self) -> &BlockGrid;
    fn splits(&self, wanted: &Wanted) -> Result<Vec<Split>>;       // one block each; the planner orders and joins
    fn decoder(&self, wanted: &Wanted) -> Result<Box<dyn Decoder>>; // one per thread, reuses its buffers
}
pub trait Decoder: Send {
    /// `bytes[i]` is what `split.reads[i]` names. `each` gets one block, or part of one, at a time.
    fn decode(&mut self, split: &Split, bytes: &[Bytes], each: &mut dyn FnMut(&Chunk<'_>) -> Result<()>) -> Result<()>;
}
pub struct Chunk<'a> { pub item: u32, pub block: BlockId, pub shape: Shape, pub columns: Vec<Column<'a>> }
pub struct Column<'a> {
    pub values: Values<'a>,                // a typed slice, borrowed or owned
    pub valid: Option<Cow<'a, [u8]>>,      // one byte per value, 0 is missing
    pub repeat: Shape,                     // cells of the chunk per value: 2 x 2 for a half-resolution band
}
pub struct Strip<'a> {                     // what a compiled expression hands to a reduction
    pub chunk: &'a Chunk<'a>,
    pub cells: Range<usize>,
    pub selected: Option<&'a [u8]>,        // the filter; one byte per cell
    pub columns: &'a [Column<'a>],
}

pub trait Reduction: Send {
    fn update(&mut self, strip: &Strip<'_>) -> Result<()>;
    fn merge(&mut self, partial: Partial) -> Result<()>;
    fn close(&mut self, mark: Rank) -> Result<Vec<Partial>>;        // takes out the groups that `mark` closes
    fn state_bytes(&self) -> u64;
    fn save(&self, out: &mut dyn Write) -> Result<()>;
    fn load(&mut self, saved: &mut dyn Read) -> Result<()>;
}
pub trait Sink: Send {
    fn write(&mut self, part: Partial) -> Result<()>;
    fn save(&self, out: &mut dyn Write) -> Result<()>;
    fn load(&mut self, saved: &mut dyn Read) -> Result<()>;
    fn commit(&mut self) -> Result<Option<RecordBatch>>;            // makes the output visible; a batch for `collect`
}
pub trait Operator: Send {                                          // what the runtime runs
    fn on_data(&mut self, payload: Payload, out: &Out<'_>) -> Result<()>;
    fn on_advance(&mut self, mark: Rank, out: &Out<'_>) -> Result<()>;
    fn save(&self, out: &mut dyn Write) -> Result<()>;              // no default: a stateless operator says so
    fn load(&mut self, saved: &mut dyn Read) -> Result<()>;
}
pub enum Payload { Split(FetchedSplit), Chunk(Chunk<'static>), Partial(Partial) }
```

`Partial` is the state or result of one group as Arrow arrays, with the values that are constant in the group and, for
pixels, its block. `Out::send(stage, instance, payload)` adds the current ticket. The runtime's entry is
`run(graph: Graph, limits: Limits, cancel: &Cancel) -> Result<Report>`, where `Graph` holds the splits in rank order,
the stages, the ranks at which groups close, and the bytes to set aside.

### The binding

The plan crosses as a JSON document, whose format `nautilus-core` defines and versions, and a list of constants
(tables as Arrow streams, rasters). So the Python side can be tested without an engine and a plan can be kept in a file.
`nt.raster` turns its array into runs of equal labels when it is called and lets the array go, so that 151 MB of
numpy do not count against the limit. The calling thread wakes a few times a second only to look for Ctrl-C.

This program is the definition API to build. It is the whole of line 1:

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
    memory="2GB",
)
```

Lines 2 and 3 are `nt.read_parquet(path).group_by("key").agg(...)` and
`nt.read_zarr(path).group_by("latitude").agg(...)`, each ended by `.collect(threads=8)`, which returns a
`pyarrow.Table`. `nt.explain(outputs)` returns text.

### The trivial job

`read_parquet` of integer keys, sum and count, `collect`: line 2 in its narrowest form. It goes through every
layer: Python, plan, planner, fetching, scan, partial results, owner, sink, Arrow back to Python.

**Done when** the job returns the right table from Python on two or more threads; a failing operator raises in Python and
leaves no thread; everything above compiles with its doc comments; and these commands pass from a clean checkout:

```sh
uv venv --python 3.14 && uv pip install maturin==1.17.1 pytest ruff black mypy pyarrow numpy
export PYO3_PYTHON=$PWD/.venv/bin/python; unset CONDA_PREFIX     # maturin refuses to run beside an active conda
cargo fmt --manifest-path native/Cargo.toml --all --check
cargo clippy --manifest-path native/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path native/Cargo.toml          # nautilus-py links Python, so it is not a default member
uv run --no-sync maturin develop --release            # python-source = "src", module-name = "nautilus._native"
uv run --no-sync pytest -q && uv run --no-sync mypy && uv run --no-sync ruff check . && uv run --no-sync black --check .
```

Use one checkout and one environment per builder: `maturin develop` writes the compiled module into `src/nautilus/`.

## Step 2: the first wave · eight packages

Each package first commits the narrowest version that its job needs, taken from the probes, so that lines 1 and 3
run early. Then it does the rest of its acceptance. Paths have one owner. `native/nautilus-core`, `native/Cargo.toml`
and the lock file belong to package 3: whoever needs a change there asks for it on the board. All packages depend on
the skeleton; "needs" lists what else must exist for the *last* check. Until then a package tests against the
contracts. Rust tests live in the crate they test. The doc comments that state a crate's job and what must not be
broken in it are part of its package.

| # | Owns | Needs | Accepted when |
|--:|---|---|---|
| 1 Runtime and memory | `native/nautilus-runtime` | 3, 4 for the season | Random graphs, delays, orders and saves: every payload is handled exactly once, no advance or save overtakes one, no hang at the smallest limit that is accepted. An error, a panic or Ctrl-C ends the run within 1 s, leaves no thread and commits nothing. Season at 1, 2 and 4 GB: peak RSS at most 1.1 times the limit in 5 of 5 runs, and at 1 GB at most 1.2 times the time at 4 GB. The report gives time per operator, time spent waiting for memory, requests, and peaks of declared, live and resident bytes |
| 2 Python API | `src/nautilus`, `native/nautilus-py`, `tests/`, `README.md`, `pyproject.toml`, `ci.yml` | 3 | The program above builds the expected plan, compared with a stored document. A wrong name, type or dimension raises before a byte of data is read, and names the verb that caused it. Line 4: with `sys.monitoring` counting Python frames on every thread, all three jobs run none between start and result |
| 3 Planner | `native/nautilus-engine`, `native/nautilus-core` | 4 to 8 | All three jobs run from Python. Blocks equal those of a brute-force search on random grids. A window that touches 4 of 1,024 tiles fetches 4. The largest open state it computes equals the one a replay of the order finds. Grids that do not divide and a limit that is too small are refused, with names and sizes. `explain` shows stages, state layouts, order, requests and memory. The two outputs of the season share one scan |
| 4 COG and fetching | `native/nautilus-cog`, `native/nautilus-store`, `benchmarks/targets/season/engine_job.py` | 1, 3, 5 to 8 | Line 1 is EQUAL, at most 4.7 s at 25 ms and 5.1 s at 100 ms. At most 1,600 requests. 20 random windows that cut tiles equal what rasterio reads. A 503, a cut answer and a stall are retried; a file that is not supported is refused by name |
| 5 Zarr | `native/nautilus-zarr`, `benchmarks/targets/zarr/engine_job.py` | 3, 7, 8 | Line 3 is EQUAL and faster than the numpy loop in 5 of 5 runs on 8 threads. zarr-python reads what the sink writes, also for a window that cuts tiles. A run killed at a random moment leaves nothing that opens as an array |
| 6 Parquet | `native/nautilus-parquet`, `benchmarks/targets/parquet/engine_job.py` | 3, 8 | Line 2 is EQUAL and faster than DuckDB in 5 of 5 runs on 8 threads. Only the columns used are read. The range of an integer key is taken from the footers. Nulls arrive as missing. A killed run leaves no file that looks finished |
| 7 Expressions | `native/nautilus-expr` | | Equal to numpy on random expressions of `+ - * /`, comparisons, `& \| ~`, `is_in` and `cast`, with NaN, overflow, missing cells and repeated bands. NDVI at most 2 thread-ns a pixel (1.7 in the probe). A subexpression that two outputs use runs once |
| 8 Reductions | `native/nautilus-reduce` | | Sum, count, min, max and mean, in every layout of `DESIGN.md`'s table, equal to numpy and pyarrow on random input. Saved at a random point, loaded and continued gives the same result, and so does folding in parts and merging. Labels at most 1 thread-ns a pixel (0.8 in the probe). A hash table of 1,000 integer keys costs at most 2.5 thread-ns a row |

Where to start from (the probes are outside the repository; the board says where):

- **1:** the ticket runtime of the architect's probe, and the budget and allocator of the runtime probe.
- **4, 5, 7, 8:** the array probe: reading the TIFF index, 11 kernels in place of one loop, labels as runs, the Zarr
  fold.
- **6, 8:** the array probe's Parquet scan, and `table/ints.rs` and `table/packed.rs` of the `nautilus-kernels` crate
  on `moonshot`.

**The wave is done** when all four lines hold in one round of `benchmarks/targets`, run from Python on the merged branch,
and the table at the top has the figures.

**Look at this first,** because it would change the design and not just a package: whether the random tests of
package 1 find a lost payload; whether the memory limit holds with Python in the process, which no probe had; and
what the general engine loses against the probes. More than 20% on any line is examined before anything is polished.

## Step 3: tune to the lines

Only what the report shows to be the largest cost, one change at a time. Known candidates: buffers the scan hands to
owners can be reused instead of mapped anew; expressions that are a plain column can skip the strips; the first run
in a fresh process can be slower (Zarr: 1,159M against 1,430M in one of three rounds), and it is the one that is timed.

## Step 4: what a script cannot do

In this order, because each uses the one before:

1. **Resume.** The runtime saves every few seconds and writes a manifest; `run(..., checkpoint=path)` continues from it.
   Accepted when the season, killed at 100 random moments, always ends EQUAL and never reads a finished month again.
2. **Scenes that arrive.** A source whose list grows. Accepted when the season, fed scene by scene, ends EQUAL.
3. **Event time.** Months and weeks close by the scenes' time and an allowed delay. Accepted when scenes in shuffled
   order give the same result, and one that is too late is reported.
4. **Results kept up to date.** The monthly output has the current maximum while the month is open.

After that, by what the next real job asks for: a second machine, or DataFusion behind one crate for joins, sorts,
text keys and SQL.
