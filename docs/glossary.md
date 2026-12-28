# Nautilus glossary

The vocabulary and data model of nautilus. Many are standard
stream-processing terms (as used by systems like Apache Flink); where nautilus has a specific type
for a term, it is named in parentheses, e.g. (`Chunk`).

A nautilus job is a directed graph: data enters at a **source**, passes through the **stages** of the
engine, and leaves at a **sink**. Cells and results travel as **frames** from one stage to the next.
All data is bounded: the files of the input are listed before the run.

Items marked **(not built)** are prepared for in the design but do not exist; they are included
so the names you will meet in `DESIGN.md` and the source are explained. Terms that only the Python
engine has, such as the keyed shuffle, are in the glossary on the branch `main`.

---

## The job graph

*Source: `plan.rs`, `source.rs`, `data.rs` and `operator.rs` in `native/nautilus-core/src`.*

- **Dataflow graph (topology)** — The directed graph of verbs that specifies
  the computation (`Plan`). It is fixed before the run starts and does not change while running.
- **Cell** — One row of the table that a computation works on: a row of a Parquet file, a cell of a
  Zarr array, or a pixel of one scene. The **dimensions** of an array or image, such as `y` and `x`,
  can be keys as its columns can.
- **Operator** — A unit of computation in the engine. It handles one frame at a time, may keep
  state, and sends frames to a later stage. It never waits (`Operator`).
- **Source (source operator)** — An opened input: it has read the headers of the files, and describes
  their columns, blocks and splits. It does not read cells itself; the runtime fetches the bytes that a
  split names, and a `Decoder` turns them into cells (`Source`; e.g. `Files` for Parquet).
- **Item** — What an input is a list of: a scene, one chunk's worth of steps along the first
  dimension of a Zarr array, a row group of a Parquet file. A column that is constant within an item, such
  as the month of a scene, can be a key even if it holds text.
- **Block** — The smallest region of an item in which the stored chunks of all columns line up, such as
  one tile of a red band and the tile of a coarser band on the same ground (`BlockGrid`). A row group is
  one block.
- **Split** — One or more neighbouring blocks of one item, read, counted and paid for as one
  (`Split`). `explain` calls the splits the parts of the input.
- **Transform** — A `filter` or a `select`: it computes from the columns of a cell and needs no other
  cell. The transforms of all outputs are compiled into one `Program`, which the scan runs.
- **Sink** — The end of the graph: it consumes the result of one output (`Sink`; for `write_parquet`,
  `write_zarr` and `collect`). It writes under another name and makes the output visible in one step at
  the end, so an incomplete output cannot be opened.
- **Stage** — One of the four steps that the engine divides every run into (`Stage`). **scan** decodes,
  filters and computes, and folds state that is small; **state** folds what the scan sends or merges what
  it folded; **encode** compresses; **sink** writes.
- **Edge** — The way from one stage to a later one (`To`). A frame goes either to a certain instance,
  because that one holds the state it belongs to, or to whichever instance is free first.
- **Instance (subtask)** — One parallel copy of an operator. A stage runs
  as that many independent instances, each handling a subset of the data on one thread at a time, numbered
  from zero. The scan and encode have one per thread, state has one per owner or merger, and the sink stage
  one per output.
- **Parallelism (`threads`)** — The number of threads that compute.

## From graph to run (compile)

*Source: `src/nautilus/_dataset.py`, `native/nautilus-engine`.* How a described job becomes a runnable artifact.

- **Dataset** — The fluent builder (`nautilus.Dataset`): an immutable handle on a dataflow under
  construction. Each *verb* returns a new Dataset that adds one node; a *terminal* executes it. It
  produces a **plan document** and nothing more. Start one with `read_parquet`, `read_zarr` or
  `read_cog`.
- **Verb / terminal** — A verb is a method that adds a node and returns a new Dataset: `filter`, `select`,
  and `group_by(...).agg(...)`, which count as one. `drop`, `rename` and `with_column` add a `select`, and
  `count_by` a `group_by`. A terminal is what plans and runs the Dataset:
  `collect`, or `nt.run` for one or more outputs.
- **Output** — A Dataset and where its rows go, as `write_parquet` and `write_zarr` return it
  (`nautilus.Output`). The outputs of one run read the same input and share its scan.
- **Expression** — A value per cell, computed from the columns of the same cell, such as
  `col("a") * col("b")` (`nautilus.Expr`). It is a description that the engine compiles, not a Python
  function that it calls.
- **Plan document** — The job as you describe it: verbs wired into a dataflow, and nothing physical — no
  instances, no splits, no sizes (`Plan`). It is JSON. Tables and rasters are not in it but in a
  list beside it (`Constant`).
- **Node** — One verb in a plan document: its arguments, and the number of the node it works on (`Node`).
- **Compile (lowering)** — The one-time step that turns a plan document into a physical plan, done by the
  **planner** (`planner::plan`). It opens the headers of the files, checks names and types, chooses a
  layout for every key, puts the splits in order and computes how much memory the state needs. It runs
  once, before the first split is read.
- **Physical plan** — The runnable result of compiling: the splits in rank order, and for each output its
  expressions, the layout of its state, who holds it and when each group closes (`PhysicalPlan`).
  `nt.explain` prints it. It holds opened sources and sinks, so unlike the plan document it cannot be
  serialized.

## Frames — what moves between stages

*Source: `data.rs`, `values.rs` and `operator.rs` in `native/nautilus-core/src`; `threads.rs` and `track.rs` in
`native/nautilus-runtime/src`.* Every frame carries either a **payload** or an **advance**, and a **ticket**.

- **Frame** — What an instance handles in one call (`Frame`).
- **Payload (data frame)** — The data of a frame (`Payload`): a split whose bytes have arrived, a chunk of
  cells, state that the scan has folded, a finished result, or a compressed one.
- **Chunk** — Cells of one block, or of a part of it, as a set of equal-length, typed columns (`Chunk`).
- **RecordBatch** — Apache Arrow's columnar container: a set of equal-length, typed columns. Tables
  enter and leave nautilus in this form: the scenes given to `read_cog`, and the groups that `collect`
  returns or `write_parquet` writes.
- **Strip (micro-batch)** — Up to 1,024 neighbouring cells of a chunk, on which expressions and state
  work at a time (`Strip`). That is few enough for intermediate results to stay in the processor's first cache.
- **Missing** — Said of a cell whose value the file declares to be none: a Parquet null, the nodata value of
  a GeoTIFF, the `_FillValue` or `missing_value` of a Zarr array (`Column::valid`). Aggregates skip it,
  but the row still counts as a row. NaN is a value and not missing.
- **Dropped** — Said of a cell that a `filter` did not keep (`Chunk::selected`). It is no row at all, so
  nothing counts it.
- **Rank** — The place of a split in the order in which the planner has them read, counted from 0 (`Rank`).
- **Ticket** — What ties a frame to its cause, a split or an advance (`Ticket`). Whatever is sent while a
  frame is handled carries the same ticket. When the last copy of a split's ticket is gone, the split is
  finished: all of it has been folded.
- **Mark** — The lowest rank that is not finished. Everything before it is in the state.
- **Advance (control frame)** — Tells every instance of a stage that the mark has passed the end of one or
  more groups, so that they close and send on what they hold. The next stage is told only when
  everything that the one before sent because of it has been handled.
- **EOS (end of stream)** — The advance to the last mark. There is no other signal for the end of the
  input. The job is done once all sinks have handled it, and made their outputs visible.

## Time

*Source: `native/nautilus-runtime/src`.*

- **Processing time** — Wall-clock time on the machine running the job.
  Used for the figures of the report; no verb can read it.
- **Event time** — The time at which something happened, such as when a scene was taken. Today it is a
  column like any other: `month` in the table of scenes is a key because you put it there. Groups that
  close by the time of data that is still arriving do not exist. **(not built.)**

## State

*Source: `state.rs` and `physical.rs` in `native/nautilus-core/src`; `native/nautilus-reduce`.*

- **Keyed state** — What `group_by` keeps per key while cells arrive (for example, a running sum and
  count per station, from which the mean is made at the end) (`State`).
- **Key** — The value, or combination of values, by which `group_by` puts cells together (for example, the
  station of a reading). Rows with the same key share state. A row whose key is missing is left out.
- **Group** — The cells with the same key. Where `explain` and `DESIGN.md` say that a group *closes*, they
  mean the part of the key that is constant within an item, such as the month. The state of
  a month is finished after the last split of that month, and that of an **owner** already after the last one
  with its block. If no key is of that kind, there is one group, which closes at the end of the input.
- **Open state** — The state of groups whose first split has been paid for and whose result is not written
  yet. The largest amount open at once decides how much memory a run needs at least.
- **Key layout** — How a key that varies within an item becomes a place in the state (`KeyLayout`): the
  cell's place in its block (`Cell`), the place along one dimension (`Axis`), the label in a raster
  (`Raster`), or the value of an integer column whose range is narrow (`Range`).
- **Raster** — An array of integer labels in the shape of the window, such as the number of the field that
  each pixel belongs to (`nautilus.Raster`, made by `nt.raster`). It can only be a key.
- **Owner** — The one instance of the state stage that holds the state of a block, when the result
  has a value per pixel (`HeldBy::Owners`). The scan sends it the cells.
- **Merger** — The one instance of the state stage that adds up what the instances of the scan have folded,
  when the state is small enough for each of them to have a copy (`HeldBy::Scan`).
- **Reduction** — The state of one `group_by` in one place, an instance of the scan, a merger or an owner,
  with the code that folds, merges and finishes it (`Reduction`).
- **Lease** — The bytes that were paid for a piece of state. It travels with the state and gives the bytes
  back when the result has been written (`Lease`).

## Execution and flow control

*Source: `native/nautilus-runtime` (the data path), `native/nautilus-engine` (the call that runs it).*

- **Compute thread** — One of the `threads` of a run. It takes an instance that has a frame waiting, lets
  it handle the frame, and looks for the next. No thread belongs to an operator.
- **Mailbox** — The queue of frames in front of an instance. The instances of a stage in which any of them
  may take a frame share one. It has no limit of its own, because the reader limits what is under way.
- **Reader** — The thread that admits the splits in rank order, each when its bytes and the state it opens
  fit into the memory limit.
- **Memory limit (`memory`)** — The bytes that the whole process may use, the Python interpreter
  included. What the process holds already and the buffers of all threads are set aside before the first
  read; splits and state are paid for out of the rest.
- **Backpressure** — Flow control in which a slow consumer slows its producers. A split gives its bytes back
  only when it is finished, so while the compute threads are behind, the next split does not fit and the
  reader waits.
- **Out** — What an operator sends through during a call (`Out`). It puts the ticket of the frame being
  handled on everything that is sent, and never waits.
- **Runner (driver)** — The function that executes a job: it plans, opens the sinks, builds the four
  stages and hands them to the runtime (`nautilus_engine::run`). Python calls it once per run and releases
  the interpreter lock (GIL) until it returns.

## Cross-worker connections

The native engine runs in one process on one machine, so no edge crosses workers. It uses all cores with
threads that share memory (see **Parallelism**). Workers on several machines and the connections between
them are part of the Python engine on the branch `main`.

## Processing guarantees

- **Fail-fast** — On an unhandled error the whole job stops and the error is raised, rather than
  being silently swallowed. Only a request to a server is tried again before it counts as an error. A
  run that fails before its sinks finish leaves no output.
- **Exactly-once** — Each record affects state exactly once even across failures. Within a run every split
  is folded once. Across failures it takes checkpoints, so today a run that failed starts again from the
  beginning. **(not built.)**
- **Checkpoint** — A consistent snapshot of all operator state, taken so a job can recover after a
  failure. It belongs to a rank: every split before it is in the snapshot, and none after it. **(not built.)**

## Telemetry

Every run emits telemetry — metrics and events about what it did. The terms below are summarized here;
the full catalog of metrics is in [`telemetry-reference.md`](telemetry-reference.md).

- **Recorder registry** — What the engine writes the metrics and events of one run to
  (`nautilus.RecorderRegistry`). Pass one to `nt.run` as `registry` and another thread can ask it for the
  report while the run is under way, or end the run.
- **Metric** — A measured number: a counter (running total), gauge (latest value), or histogram
  (bucketed distribution). Each metric is described in the catalog with its unit, labels, and
  meaning.
- **Tier** — How much telemetry is collected: `OFF`, `COUNTERS`, `COUNTERS_PLUS_EVENTS`, or `FULL`
  (the byte-accounting metrics and an event per split are `FULL`-only). `nautilus.TelemetryConfig` sets it.
- **RunResult** — What a run returns: the rows of a collected dataset plus the run's telemetry report
  (`nautilus.RunResult`; `result.telemetry`).
- **RunReport** — The structured telemetry a run produces, with a JSON form and a markdown digest
  meant to be read by a coding agent (`result.telemetry`). The exception of a run that failed has one too.
