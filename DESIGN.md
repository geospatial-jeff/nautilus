# Nautilus: design

nautilus runs computations over large arrays and tables on all cores of a machine, inside one memory limit.
A Python program describes the computation. A compiled engine plans it, runs it on threads that share memory,
and returns when the results are written. No Python code runs in between.

`IMPLEMENTATION_PLAN.md` says what is built and what is next. This document says why the engine is built this
way, so that a change to one part does not break what another part relies on. Figures are measurements of
2026-12-28 on an Apple M2 Pro (8 fast and 4 slow cores), made with probes that did the three jobs of
`benchmarks/targets/` before the engine existed.

## Why the engine is native, and Python only describes

Python on the data path was the limit of the earlier engine. A Python callable that does nothing held an
eight-thread native pipeline to about 70,000 batches a second, and processes that exchange data by copying it were
slower than one process on the season job. So the boundary lies before the first byte is read: Python builds a
plan, `run` hands it over once, and the interpreter lock stays released until the result exists.

The price is that a Python function cannot be part of a computation. Everything must be an expression that the
engine knows. A model or a scipy filter on pixels cannot run here, and a function the user already has, such as
the season's `clear_ndvi`, must be written again as an expression.

## One data model: a table of cells, stored in chunks

A dataset is a table with one row per cell. For a stack of images a row is a pixel of one scene; for a Zarr array
a cell; for Parquet a row. Nobody stores such a table as rows: its columns are arrays, and **each column is
recorded with the dimensions along which it varies**. `month` varies by scene, `latitude` along one axis,
`field_id` over `y` and `x`, `ndvi` over all of them.

This is why one verb, `group_by`, covers the three target jobs. What the user writes is the same; what the
engine does follows from where the key varies:

| Key | Example | State of the reduction |
|---|---|---|
| constant within a split | `month`, `iso_week` | a separate state per value, which can close and leave memory |
| the cell's place in a block | `y`, `x` | a dense array per block |
| the place along one axis | `latitude` | an array along that axis |
| a raster given by the user | `field_id` | an array indexed by label |
| a table column of integers in a narrow range | `key` | an array indexed by value |
| any other integer column | | none yet: the planner refuses it |

The planner makes this choice, and it is the largest one it makes: an array indexed by key counted 1,776M rows/s
where a hash table reached 1,279M. A key that is constant within a split may have any type, because the planner turns
it into an index before the run.

**Missing is one concept.** A column carries a mask of missing cells. Sources set it only from what the file
declares to be missing: the nodata value of a GeoTIFF, an Arrow null, the `_FillValue` or `missing_value` attribute
of a Zarr array. The `fill_value` of a Zarr v3 array is not such a mark. It is what a chunk that was never written
reads as, it is 0.0 unless the writer chose otherwise, and taking it for missing would drop real zeros from a mean
without an error.

An operation with a missing operand gives a missing cell, except that `&` and `|` follow Arrow's three-valued logic.
A filter drops the cells for which its condition is missing. Aggregates skip missing values, and `group_by` skips
rows whose key is missing, as xarray and pandas do. NaN that an expression computes is a value and spreads. In a
table, a group without rows is absent; in an array, its cell is missing and its count is 0.

**A filter is kept apart from missing values** until the last aggregate has seen it. A cell that the filter dropped
is no row at all, while a cell with a missing value is still a row that a count of rows includes.

## How a run executes

```
Python     expressions and verbs build a plan; nothing is read
   |  run([outputs], memory="2GB")     the plan as data; tables and rasters by pointer; interpreter lock released
planner    opens headers and footers, checks names and types, orders the splits, computes the memory
   v
io threads (2)          compute threads (one per core)
reads, in rank order -> scan ------------------> state -----------------> encode ------> sink
   ^                    decode, filter,          one owner per block,     compress,      make the output
   |                    expressions; folds       or one merger of what    write chunks   visible at the end
   |                    small state              the scan folded
   +------ bytes given back when the last frame of a split is gone
```

A **block** is the smallest region in which the chunks of all columns line up: for the season, one 1,024-pixel
tile of red and nir and the 512-pixel tile of scl on the same ground. Nothing is cut or glued while computing;
a block at the edge of the window or of the image is only smaller.
A **split** is one or more neighbouring blocks of one item (a scene, a time step, a row group), fetched together.
It is the unit that is read, counted and saved.

**Decoding belongs to no one; state has one owner.** Each stage consists of **instances**. The scan has no key, so
any free instance decodes any split. State too large to keep per thread, which means one value per pixel, is divided
by block, and each block has one instance that owns it. Small state, such as sums per field, is folded inside the
scan, where each instance has its own copy, and merged when its group closes. So state needs no locks, and a window
of one tile still uses every core. The obvious alternative, the owner of a block also decoding it, saves passing
decoded pixels between threads, but allows no more threads than the window has blocks. Measured on the season: a
one-tile window took 0.38 s with free decoding and 0.78 s with owners decoding. On the whole window both took 3.8 to
4.2 s and 33 CPU seconds, so passing pixels on costs nothing that can be seen.

**Compression belongs to no one either.** A sink has one instance, because one place must make an output visible. If
it also compressed, one core would do this for the whole run: with one compressing instance per month the season took
4.8 to 5.0 s, and 4.2 to 4.5 s when any thread did it. So any free instance of the encode stage compresses a finished
block and writes it as a chunk, and the sink only learns that it exists. Arrays are written with zstd at level 1:
level 3 took 6.1 thread-seconds on the season in place of 2.0, for 2% fewer bytes.

**An instance runs one frame at a time on whichever thread is free.** Threads belong to no operator, and an operator
never waits, neither for memory nor for another operator. Frames arrive in no promised order, because several scan
instances work at once: what depends on order must use ranks and advances.

**Expressions run as a list of kernels over strips of about a thousand cells,** which keeps temporaries in the
first cache. NDVI run this way costs 4 thread-seconds of 34 on the season, against 1.6 for a loop written by
hand, and no wall time. That is why there is no code generation.

## Progress is counted, not sent

The engine must know when a month has all its scenes, when the input has ended, and what a checkpoint contains.
These are one question: *is everything before this point in the state?*

The planner puts the splits in one order; a split's place in it is its **rank**. Every frame carries a **ticket**
of the split it came from, and what an operator sends on carries the same ticket. When the last copy of a ticket
is dropped, the split has been folded everywhere. The lowest unfinished rank is the **mark**.

- **Closing a group.** The planner knows the rank after which a group gets no more splits. When the mark passes it,
  the runtime tells **every stage in order, the scan first**, to *advance*. An instance closes the group and sends
  on what it holds of it: the scan its partial sums, an owner or merger the result. The advance has a ticket too,
  and the next stage is told only when that ticket is gone, that is, when everything sent because of it has been
  folded. Sums that the scan holds would be lost without an error if the advance began at the owners.
- **The end of the input** is an advance to the last rank. There is no other end signal.
- **A checkpoint** at rank `r`: splits from `r` on may be fetched but are held before the scan. When the mark is `r`
  and all advances are finished, nothing is under way, and every instance of every stage saves its state. The
  position of the input is the one number `r`. What the scan saved are partial results, which can be added anywhere,
  so a resumed run may have another number of threads.

The usual design sends watermarks and barriers through the operators, among the data, and each operator with
several inputs has to line them up. The first version of a probe built that way lost 92,761 of 335,102 rows
without an error, when the input ended while a barrier was under way. Here no operator sees a barrier or counts
its inputs. The price is a short pause at each checkpoint, while the threads finish what they have begun, and a
single tracker that every split passes; a split is milliseconds of work, so the tracker is not a limit.

A probe ran the season like this, with the weekly sums held in the scan, and was killed 16 times, after different
checkpoints and in both orders of reading. Every resumed run gave the reference result. The Parquet and Zarr jobs,
whose state is all in the scan, ran on the same runtime.

Three rules keep the count honest, and breaking one loses data silently:

1. What an operator keeps after it has handled a frame **is state**, and `save` must write it.
2. A run is marked as failed **before** the ticket of the failing frame is dropped, and a failed run finishes no
   split, closes no group and commits nothing.
3. Whoever sends a frame passes on the ticket of the frame being handled. The runtime does this; an operator has
   no way to send without one.

## Memory: one limit in bytes

`memory="2GB"` is a promise about the process as the operating system sees it, not about what the engine
believes it uses.

1. **Fixed bytes are taken before the first read:** what the process already holds, measured at that moment (the
   Python interpreter included); buffers per thread and per connection; rasters.
2. **Only the reader waits.** A split pays for its compressed bytes and its decoded output before the request is
   sent, in rank order, and gets both back when its ticket is gone. Queues between operators therefore need no limit
   of their own.
3. **State is paid for when a group's first split is admitted;** if the scan holds it, once per instance. The
   bytes travel with a closed group as a **lease** and are given back when its chunk has been written, not when it
   leaves its owner. The planner knows the order and the size of the states, so it computes the largest amount open
   at once. If the fixed bytes, that amount and one split do not fit, `run` refuses before it reads, and names the
   sizes. This is also why the reader cannot wait for ever: once the splits admitted before have finished, no more
   is open than the planner computed.
4. **Blocks of 1 MiB and more come straight from the operating system and go back to it.** The allocator otherwise
   keeps freed blocks: with 1.8 GB alive, 3 of 8 season runs passed 2.2 GB of resident memory. With this rule none
   did. The threshold must not be lower: from 64 KiB on, the rule also catches every batch and page of a Parquet
   file, and the rate fell from 1,753M to 1,413M rows/s; from 1 MiB on it was 1,729M. For the same reason a decoder
   hands over at most 65,536 rows of a table at a time.

**The order of the splits is what makes memory small.** The planner reads group by group, and within a group block
row by block row. The season then has a few rows of tiles open and not whole months: a checkpoint is 5 to
53 MB, where reading scene by scene makes it up to 232 MB, in the same time.

## Reading from a distant store

Requests, not bytes, are what a distant store is slow at. Neighbouring blocks of a file lie next to each other, so
the planner joins their byte ranges: 1,344 requests for the season in place of 7,104, and 3.9 s in place of 9.2 s at
100 ms per request. This needs the chunk index of every file before the first split is ordered, so opening a
dataset reads all headers first. Sources only describe byte ranges. The runtime fetches them, which keeps
retries, memory and cancellation in one place. A local file is read by the thread that decodes it, because there
is no wait to hide.

## What the planner refuses

The planner works out names, types, dimensions, block grid, state layout, order and memory before anything is
computed, and a plan it cannot run is an error at that point. It refuses bands whose grids do not divide each other,
and names both grids: resampling silently would change values. It refuses to write an array for a window that does
not begin at the corner of a block, and names the nearest one that does. The chunks of an array begin at its first
cell, so each would be glued from up to four blocks; reading such a window into a table is no problem. `explain`
prints what was decided, because a slow run is more often a wrong decision of the planner than a slow kernel.

## Outputs appear complete or not at all

A sink writes under a staged name, or leaves out the metadata without which a reader finds nothing, and makes the
output visible in one step at the end. Without this a killed run leaves a file that looks finished.

## What is ours and what is borrowed

Formats, codecs and transport are borrowed, because they are the same work for everybody and their cost dominates:
inflating COG tiles is 25 of the season's 34 thread-seconds, zstd is 4.8 of the 5.6 ns per cell of the Zarr job.
Arrow is the form in which tables enter and leave. The planner, the runtime, the state layouts and the memory
accounting are ours, because the target jobs are decided there.

## Alternatives not taken

**DataFusion as the engine.** It met every speed target (Parquet 1,215M rows/s; season 3.8 and 4.3 s), and it would
bring joins, sorts, spill and SQL. But its operators know no unit smaller than their whole input: they
finish at its end, cannot wait for memory, and count only the bytes they declare. Arrays, shared scans, the memory limit,
arriving data and checkpoints would all be built around it, and then it runs one aggregate. It adds 21 MB and 105 s
to a clean build. *Reconsider* when a job needs a join, a sort, SQL, text keys or a grouping larger than memory: a
table step can call DataFusion from one operator, behind one crate, whose input ends at each checkpoint. Do not
write those operators here.

**An array engine whose unit of work is a finished output chunk** (one tile of one month with all its scenes). It holds
the least memory and needs no runtime, but it can only run when all scenes are known beforehand. Its planner
is here: common blocks, order by output, joined reads, sizes known before a byte is fetched. Its loop is not.

**Watermarks and barriers among the data,** as in Flink. Their checkpoints need no pause. With tickets, 7 checkpoints in
one season added nothing that could be measured, and 23 added 1.3 s to 3.7 s. *Reconsider* if jobs need several a
second, or if the pause shows in the latency of results.

**A task per tile on a general thread pool.** That is the short program that nautilus must beat. It has no place for
state that outlives a task, and its memory is whatever the pool happens to hold.

**Keeping the Python engine beside this one.** Two engines would need two sets of semantics, tests and documents, and
one of them would be wrong. It remains on `main`.

## What attaches later, and where

None of this needs a second execution path. That is the reason for tickets, ranks and owners now.

| Later | Where it attaches |
|---|---|
| **Integer keys without a narrow range** | A hash table held in the scan, with one merger per range of hashes. Its size is not known beforehand, so it takes the bytes it needs and the reader pauses until they are given back. If it alone exceeds the limit the run fails and names it; there is no spill to disk |
| **Array outputs for any window** | A step between state and encode that glues chunks from neighbouring blocks. What it holds is paid for like state |
| **Resume a killed run** | A manifest names the last saved rank, the state files and the finished outputs. A restarted run loads them and starts its list of splits at that rank. The plan must be the same, so a plan can be written to a file and compared |
| **Scenes that arrive over time** | The list of splits grows, and ranks are given in order of arrival. The operators do not change. More blocks stay open, so the state and the checkpoint are larger |
| **Event time** | For a list, the planner computes the rank at which a group closes. For arriving data the source declares it: once it has seen a time later than the group's end plus the allowed delay, the group closes at the current rank. A scene that comes later is counted and reported, not dropped silently |
| **Results kept up to date** | On an advance an owner may also send the current value of a group that is still open, to a sink that replaces what it wrote before |
| **More instances after a restart** | State is saved per block or per range of key hashes, not per instance, so it can be dealt out again. The hash must then be the same in every version |
| **A second machine** | Splits are dealt out by block, so pixels stay on the machine that read them and only partial results travel. A frame that crosses keeps its ticket open until the receiver confirms it, and the same message gives its bytes back. The tracker stays on one machine and sees one message per split |

## Known limits

- A slow request holds the mark back, and with it every group that waits to close.
- The planner knows sizes only for listed inputs.
- The reader pays for all decoded blocks of a split at once, though a scan instance has only one or two of them in
  memory. A small limit therefore leaves threads idle: at 1 GB the season took 4.8 s with 0.5 GB resident, against
  4.3 s at 2 GB.
- Splits are folded in no fixed order, so sums of floats can differ in the last digits from run to run.
- One rank order serves all inputs of a run. Two inputs of very different speed would hold each other up.
- One thread writes a Parquet output, its compression included. That is enough for tables of groups, not for large ones.
- A raster can be a key and not a column of an expression. Only `cast` can be applied to an aggregate.
- Text keys that vary by row, joins, sorts, windows that overlap, and inputs whose chunks must be cut are not
  supported, and the planner says so.
