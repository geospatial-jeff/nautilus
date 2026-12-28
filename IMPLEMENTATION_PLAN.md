# Nautilus: implementation plan

What is built and what is next. `DESIGN.md` says why; read it first, because the packages below rely on its rules
for tickets, state and memory.

## Goal of this prototype

Three jobs, timed and checked by `benchmarks/targets/`. "Needed" is what a short program reaches in the same round,
so always compare inside one round. "Probe" is a program on the planned runtime, written for these jobs only.

| Line | Needed | Probe | Engine |
|---|---|---|---|
| 1. Season, scale M, 25 and 100 ms a request | control / 1.5: 8.3 and 10.2 s; peak RSS at most 2.2 GB at `memory="2GB"` | 4.3 and 4.4 s at 1.1 GB | not built |
| 2. Parquet, sum and count by key, 8 threads | DuckDB: 993M rows/s | 1,620M | not built |
| 3. Zarr, mean per latitude, 8 threads | numpy loop: 1,130M cells/s | 1,360M | not built |
| 4. No Python on the data path | no Python frame between start and result | | not built |

Work that moves none of these lines is not done before they hold.

## Step 1: the skeleton · next, one agent

At its end all three jobs run through the contracts below, with the probe's code behind them. Each package of step 2
then replaces one working part and can run its real job from its first hour.

### Remove the Python engine

`main` keeps it. One commit that only deletes comes first.

| Fate | Paths |
|---|---|
| Deleted | everything in `src/nautilus/`, `tests/`, `examples/`, `conformance/`, `deploy/`, `overrides/`; `docs/` except the two `nautilus-lockup*.svg`; `benchmarks/geospatial/`, `benchmarks/baseline.json`; `infra/`, whose only purpose is the benchmark gate of the old engine; `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `mkdocs.yml`, `PERFORMANCE_CHANGELOG.md`; the workflows `bench-pinned`, `bench-rebaseline`, `compose`, `docs` |
| Rewritten | `README.md` (what runs today, and nothing else), `pyproject.toml`, `uv.lock`, `.github/workflows/ci.yml`, `.gitignore` |
| Unchanged | `benchmarks/targets/`, `.python-version` |
| The owner decides | `CLAUDE.md` and `.claude/`: their examples name deleted files, and `perf-loop` describes deleted commands |

`src/nautilus/` becomes the definition API: typed Python that builds a plan, and the compiled module
`nautilus._native`. It has no runtime, no command line and no operator classes.

### Crates, in `native/`

| Crate | Its job | May use |
|---|---|---|
| `nautilus-core` | the plan format, the physical plan and the contracts below; no behaviour | arrow, serde |
| `nautilus-runtime` | threads, tickets, advances, fetching, the memory limit, the allocator | core, store |
| `nautilus-store` | byte ranges from HTTP, object stores and local files | core |
| `nautilus-expr` | compiles expressions to kernels and runs them over strips | core |
| `nautilus-reduce` | the state layouts of `group_by` | core |
| `nautilus-operators` | turns a physical plan into the instances of the four stages: scan, state, encode, sink | core, expr, reduce |
| `nautilus-cog`, `nautilus-zarr`, `nautilus-parquet` | one format each, reading and writing | core |
| `nautilus-engine` | the planner, `explain`, and the call that runs a plan | all above |
| `nautilus-py` | the binding; sets the global allocator | engine, pyo3 |

A test reads `cargo metadata` and fails if any crate but `nautilus-py` depends on pyo3. The skeleton declares every
dependency, pinned: arrow and parquet 60.3.0, object_store 0.14.3, tokio 1.55, libdeflater 1.27, zstd 0.14 (the
version parquet uses), crossbeam-channel 0.5, mimalloc 0.1, pyo3 0.30.1, pyo3-arrow 0.21.0, proptest 1.

### Contracts, in `nautilus-core`

The skeleton may correct these while it makes the three jobs run through them; the committed crate then counts, not
this list. The doc comments in the crate carry the full contract, `DESIGN.md`'s three rules for tickets included.

What moves:

```rust
pub type Rank = u64;                       // place of a split in the order of a run
pub struct Split {
    pub item: u32,                         // row of the item table (a scene, a time step, a row group)
    pub blocks: Vec<BlockId>,              // neighbours, fetched together
    pub reads: Vec<ReadRange>,             // object and byte range; the store joins those that touch
    pub decoded_bytes: u64,                // what the plan keeps of all blocks, the filter mask included
}
pub struct Chunk<'a> {                     // cells of one block, or of a part of it
    pub item: u32, pub block: BlockId,
    pub offset: Shape,                     // the first cell, counted from the first cell of the block
    pub shape: Shape,
    pub selected: Option<Cow<'a, [u8]>>,   // the filter, one byte per cell; None keeps all. Never folded into `valid`
    pub columns: Vec<Column<'a>>,
}
pub struct Column<'a> {
    pub values: Values<'a>,                // a typed slice, borrowed or owned
    pub valid: Option<Cow<'a, [u8]>>,      // one byte per value, 0 is missing; None if nothing can be missing
    pub repeat: Shape,                     // cells of the chunk per value: 2 x 2 for a half-resolution band
}
pub struct Strip<'a> {                     // about 1,024 cells in one row of the last dimension
    pub chunk: &'a Chunk<'a>,              // where they are
    pub cells: Range<usize>,
    pub selected: Option<&'a [u8]>,
    pub columns: &'a [Column<'a>],         // one value per cell
}
pub struct State {                         // what has been folded of one group: a mean is still a sum and a count
    pub group: u32, pub block: Option<BlockId>, pub columns: Vec<Values<'static>>, pub lease: Lease,
}
pub struct ResultPart { pub data: ResultData, pub lease: Lease }   // finished: a mean is a mean
pub enum ResultData {
    Table(RecordBatch),                    // keys as columns; groups without rows are absent
    Block { group: u32, block: BlockId, shape: Shape, columns: Vec<Column<'static>> },
}
pub enum Encoded { Written { name: String, bytes: u64 }, Table(RecordBatch) }
pub struct Lease;                          // bytes that closed state had paid; given back when it is dropped
```

Who does the work:

```rust
pub trait Source: Send + Sync {
    fn schema(&self) -> &DatasetSchema;    // per column: name, type, the dimensions it varies along
    fn grid(&self) -> &BlockGrid;          // blocks are clipped to the window
    fn splits(&self, wanted: &Wanted) -> Result<Vec<Split>>;        // one block each; the planner orders and joins
    fn decoder(&self, wanted: &Wanted) -> Result<Box<dyn Decoder>>; // one per scan instance, reuses its buffers
}
pub trait Decoder: Send {
    /// `bytes[i]` is what `split.reads[i]` names. `each` gets one block, or part of one, at a time.
    fn decode(&mut self, split: &Split, bytes: &[Bytes], each: &mut dyn FnMut(&Chunk<'_>) -> Result<()>) -> Result<()>;
}
pub trait Program: Send {                  // the compiled expressions of all outputs; one per scan instance
    /// Calls `each` with the number of an output and a strip of its columns, after its filter.
    fn run(&mut self, chunk: &Chunk<'_>, each: &mut dyn FnMut(usize, &Strip<'_>) -> Result<()>) -> Result<()>;
}
pub trait Reduction: Send {                // built by `nautilus-reduce` from a `ReductionSpec`
    fn update(&mut self, strip: &Strip<'_>) -> Result<()>;
    fn merge(&mut self, state: State) -> Result<()>;
    fn close(&mut self, mark: Rank) -> Result<Vec<State>>;          // takes out the groups that `mark` closes
    fn finish(&self, state: State) -> Result<ResultPart>;           // only owners and mergers call this
    fn state_bytes(&self) -> u64;
    fn save(&self, out: &mut dyn Write) -> Result<()> { Err(Error::cannot_save()) }     // until step 4
    fn load(&mut self, saved: &mut dyn Read) -> Result<()> { Err(Error::cannot_save()) }
}
pub trait Sink: Send {                     // one instance per output; its encoders compress the blocks, not it
    fn encoder(&self) -> Result<Box<dyn Encoder>>;
    fn add(&mut self, part: Encoded) -> Result<()>;
    fn commit(&mut self) -> Result<Option<RecordBatch>>;            // makes the output visible; a table for `collect`
    // save and load as above
}
pub trait Encoder: Send {                  // one per encode instance, reuses its buffer
    /// Compresses a part and writes it if it is an object of its own, such as a Zarr chunk.
    fn encode(&mut self, part: ResultPart) -> Result<Encoded>;
}
pub trait Operator: Send {                 // what the runtime runs
    fn on_data(&mut self, output: usize, payload: Payload, out: &dyn Out) -> Result<()>;
    fn on_advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()>;
    // save and load as above
}
pub trait Out {                            // the runtime's side; adds the ticket of the frame being handled
    fn send(&self, to: To, output: usize, payload: Payload) -> Result<()>;  // `To`: an instance, or any of a stage
    fn lease(&self, bytes: u64) -> Lease;  // for state that leaves: what the reader paid for it
    fn publish(&self, output: usize, table: RecordBatch);           // the result of `collect`
}
pub enum Payload { Split(FetchedSplit), Chunk(Chunk<'static>), State(State), Result(ResultPart), Encoded(Encoded) }
```

What the planner decides, `PhysicalPlan`: the source; the splits in rank order; the bytes to set aside, and those to
pay for state at each rank; and for each output its program, its sink, whether the scan or owners hold its state,
and

```rust
pub struct ReductionSpec {
    pub group_of_item: Arc<[u32]>,         // the keys that are constant in a split, together one number per item
    pub group_keys: Vec<(String, ArrayRef)>,                        // their values per group, of any type
    pub closes: Vec<Rank>,                 // per group; an owner gets those of its block
    pub keys: Vec<(String, KeyLayout)>,    // the keys that vary within a split
    pub aggregates: Vec<Aggregate>,        // function, column, type of the result
}
pub enum KeyLayout {
    Cell { dimension: usize },
    Axis { dimension: usize, group: Arc<[u32]>, values: ArrayRef }, // the group of each place along the axis
    Raster(Arc<Labels>),
    Range { column: usize, low: i64, len: u32 },
}
```

`value.count().cast("uint16")` sets the type of the aggregate, and so the width of its state; a count that does not
fit is an error. The runtime's entry is `run(graph: Graph, limits: Limits, cancel: &Cancel) -> Result<Report>`,
where `Graph` holds the splits, the stages with their instances, and the ranks at which groups close.

### The binding

The plan crosses as a JSON document, whose format `nautilus-core` defines and versions, and a list of constants
(tables as Arrow streams, rasters). So the Python side can be tested without an engine and a plan can be kept in a
file. `nt.raster` turns its array into runs of equal labels when it is called and lets the array go, so that 151 MB
of numpy do not count against the limit. The calling thread wakes a few times a second only to look for Ctrl-C.

This program is the definition API to build. With imports and `job = jobs.load()` before it, it is `engine_job.py` of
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

### The three jobs

- **Parquet** goes through every layer: the definition API, the plan, a planner that knows only this job, the four
  stages.
- **Season and Zarr** start from physical plans written by hand in `native/nautilus-engine/src/hand_built.rs`, which
  `nautilus._native.hand_built(job, ...)` runs. Their `engine_job.py` calls it until the planner makes these plans.

The code to start from is outside the repository, in the folders that the board names: the four stages, the tickets
and the Zarr output in the architect's second probe, the budget in the runtime probe, eleven kernels in place of one
loop and the labels as runs in the array probe.

**First test, before the jobs:** a graph whose scan holds state of groups that close in the middle of the input, under
random delays. Every value must be in exactly one result.

**Done when**

- all three jobs are EQUAL in their runners, the season at scales S and M, inside its limit;
- one round at scale M shows what the contracts cost against the probe. More than 20% on a line is explained on the
  board before the wave starts, because a contract may have to change;
- a failing operator raises in Python and leaves no thread;
- these commands pass from a clean checkout:

```sh
uv venv --python 3.14 && uv pip install maturin==1.17.1 pytest ruff black mypy pyarrow numpy
export PYO3_PYTHON=$PWD/.venv/bin/python; unset CONDA_PREFIX     # maturin refuses to run beside an active conda
cargo fmt --manifest-path native/Cargo.toml --all --check
cargo clippy --manifest-path native/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path native/Cargo.toml          # nautilus-py links Python, so it is not a default member
uv run --no-sync maturin develop --release            # python-source = "src", module-name = "nautilus._native"
uv run --no-sync pytest -q && uv run --no-sync mypy && uv run --no-sync ruff check . && uv run --no-sync black --check .
```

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
| 3 Planner and `explain` | `native/nautilus-engine` | Its plans for the three jobs equal the hand-built ones, which are then deleted. Blocks equal those of a brute-force search on random grids. A window that touches 4 of 1,024 tiles fetches 4; the season needs at most 1,600 requests. The largest open state it computes equals the one a replay of the order finds. The two outputs of the season share one scan. Everything in `DESIGN.md` that is refused is refused before the first read, with names and sizes. `explain` shows stages, who holds each state, order, requests and memory |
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
