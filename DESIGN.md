# Nautilus: design

nautilus runs computations over large arrays and tables on all cores of a machine, inside one memory limit.
A Python program describes the computation. A compiled engine plans it, runs it on threads that share memory,
and returns when the results are written. No Python code touches the data in between.

The engine on `main` was built to be decentralized and entirely streaming. **This one is neither today.** A run is one
process on one machine. It streams in that no stage waits for the whole input, but the input is listed before the run
begins, and the results can be opened only when it ends. Both are to be built again on this engine, and
"What attaches later" says where they fit. `IMPLEMENTATION_PLAN.md` says what is built and what is next.

This document says why the engine is built this way, so that a change to one part does not break what another part
relies on. Figures are measurements of 2026-12-28 on an Apple M2 Pro (8 fast and 4 slow cores). Where nothing else is
said they come from probes, which did the three jobs of `benchmarks/targets/` before the engine existed.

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
| the cell's place in a block | `y`, `x`, or the coordinates of all these dimensions together | a dense array per block |
| the place along one axis | `latitude` alone | an array along that axis |
| a raster given by the user | `field_id` | an array indexed by label |
| a table column of integers in a narrow range | `key` | an array indexed by value |
| any other integer column | | none yet: the planner refuses it |

The planner makes this choice, and it is the largest one it makes: an array indexed by key counted 1,776M rows/s where
a hash table reached 1,279M. A key that is constant within a split may have any type, because the planner turns it
into an index before the run. There can be any number of those. Of the other rows of this table a `group_by` can use
one; two keys that vary within a split, such as `latitude` and `field_id`, are not built.

**Missing is one concept.** A column carries a mask of missing cells. Sources set it only from what the file
declares to be missing: the nodata value of a GeoTIFF, an Arrow null, the `_FillValue` or `missing_value` attribute
of a Zarr array. The `fill_value` of a Zarr v3 array is not such a mark. It is what a chunk that was never written
reads as, it is 0.0 unless the writer chose otherwise, and taking it for missing would drop real zeros from a mean
without an error. The user can name one more value of a Zarr array with `read_zarr(missing=...)`, because many files
do not declare theirs.

An operation with a missing operand gives a missing cell, except that `&` and `|` follow Arrow's three-valued logic.
A filter drops the cells for which its condition is missing. Aggregates skip missing values, and `group_by` skips
rows whose key is missing, as xarray and pandas do. NaN that an expression computes is a value and spreads. In a
table, a group without rows is absent; in an array, its cell is missing and its count is 0.

**A mask is carried only where it can matter.** What stands in a cell that the filter drops is not defined, so a column
needs no mask if the filter can be true only where its inputs are present, as `red != 0` is for `red`. That is why a
nodata value costs the season's monthly state no byte per pixel.

**A result that does not fit is an error, never a wrapped number.** That holds for sums, which have 64 bits for
integers, for counts and for the `cast` of an aggregate. Inside an expression integers wrap around, and a cast of NaN
to an integer gives 0, because expressions are to give what numpy gives.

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
4.2 s and 33 CPU seconds, so passing pixels on costs nothing that can be seen. A block goes to its owner in pieces of at
most 65,536 cells, whose memory the allocator can use again (see rule 4 of the memory limit).

**Compression belongs to no one either.** A sink has one instance, because one place must make an output visible. If
it also compressed, one core would do this for the whole run: with one compressing instance per month the season took
4.8 to 5.0 s, and 4.2 to 4.5 s when any thread did it. So any free instance of the encode stage compresses a finished
block and writes it as a chunk, and the sink only learns that it exists.

**An instance runs one frame at a time on whichever thread is free.** Threads belong to no operator, and an operator
never waits, neither for memory nor for another operator. Frames arrive in no promised order, because several scan
instances work at once: what depends on order must use ranks and advances.

**Expressions run as a list of kernels over strips of about a thousand cells,** which keeps temporaries in the
first cache. In the engine's benchmark, NDVI with the season's filter takes 1.65 times the thread time of a loop written
by hand. In the probe, where it took 2.5 times, it was 4 thread-seconds of 34 and cost the season no wall time. That is
why there is no code generation.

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
- **A checkpoint,** which is not built yet, at rank `r`: splits from `r` on may be fetched but are held before the
  scan. When the mark is `r` and all advances are finished, nothing is under way, and every instance of every stage
  saves its state. The position of the input is the one number `r`. What the scan saved are partial results, which can
  be added anywhere, so a resumed run may have another number of threads.

The usual design sends watermarks and barriers through the operators, among the data, and each operator with
several inputs has to line them up. The first version of a probe built that way lost 92,761 of 335,102 rows
without an error, when the input ended while a barrier was under way. Here no operator sees a barrier or counts
its inputs. The price is a short pause at each checkpoint, while the threads finish what they have begun, and one count
in the process that every split passes; a split is milliseconds of work, so the count is not a limit.

A probe ran the season with checkpoints like this, with the weekly sums held in the scan, and was killed 16 times,
after different checkpoints and in both orders of reading. Every resumed run gave the reference result. The Parquet
and Zarr jobs, whose state is all in the scan, ran on the same runtime.

Three rules keep the count honest, and breaking one loses data silently:

1. What an operator keeps after it has handled a frame **is state**: an advance must send it on, and `save` must write
   it once there are checkpoints.
2. A run is marked as failed **before** the ticket of the failing frame is dropped, and from then on it finishes no
   split, closes no group and commits no further output.
3. Whoever sends a frame passes on the ticket of the frame being handled. The runtime does this; an operator has
   no way to send without one.

## Memory: one limit in bytes

`memory="2GB"` is a promise about the process as the operating system sees it, not about what the engine
believes it uses.

1. **Fixed bytes are taken before the first read:** what the process already holds, measured at that moment, with the
   Python interpreter, the rasters and the headers in it; the buffers of each thread; and those of the open requests.
2. **Only the reader waits.** A split pays for its compressed bytes and its decoded output before the request is
   sent, in rank order, and gets both back when its ticket is gone. Queues between operators therefore need no limit
   of their own. If nothing is under way that could give bytes back and the next split still does not fit, the run
   ends with an error; it does not wait for ever.
3. **State is paid for when a group's first split is admitted;** if the scan holds it, once per instance and once for
   the merger. The bytes travel with a closed group as a **lease** and are given back when its chunk has been written,
   not when it leaves its owner. The planner knows the order and the size of the states, so it computes the largest
   amount open at once. If the fixed bytes, that amount and one split do not fit, `run` refuses before it reads, and
   names the sizes. This is also why a plan that was accepted does not meet the error of rule 2: once the splits
   admitted before have finished, no more is open than the planner computed.
4. **Blocks of 64 KiB and more come straight from the operating system,** because the allocator keeps blocks that
   another thread frees: with blocks up to 1 MiB left to it, a test graph of the runtime with a limit of 400 MB had
   520 to 560 MB resident. A freed block of 1 MiB or more goes back at once. Smaller ones must not: the columns of a
   table need them again at once, and giving them back took the Parquet probe from 1,753M to 1,413M rows/s, where
   1,729M remained with the line at 1 MiB. So a few MB of them wait for the next use, and a decoder hands over at most
   65,536 rows of a table at a time, to stay below that line. The price is about 4% more CPU time on the season, and
   no wall time that could be seen.

**The order of the splits is what makes memory small.** The planner tries the order of the source, item after item, and
for each output the one that reads group by group and within a group block row by block row. It takes the one that needs
the fewest bytes at once. The season then has a few rows of tiles open and not whole months: what a checkpoint would
save is 5 to 53 MB, where reading scene by scene makes it up to 232 MB, in the same time.

## Reading from a distant store

Requests, not bytes, are what a distant store is slow at. Neighbouring blocks of a file often lie next to each other,
and the planner then joins their byte ranges: 1,344 requests for the season in place of 7,104, and 3.9 s in place of
9.2 s at 100 ms per request. This needs the chunk index of every file before the first split is ordered, so opening a
dataset reads all headers first. Sources only describe byte ranges. The runtime fetches them, which keeps retries,
memory and cancellation in one place. A local file is read by the thread that decodes it, because there is no wait to
hide.

## What the planner refuses

A mistake that can be seen without a file, such as a name that a `select` before it has dropped, is an error at the verb
that makes it. Everything else the planner works out from headers: names, types, dimensions, block grid, state layout,
order and memory. A plan it cannot run is an error before a cell is read or an output is created, and the message begins
with the verb. `explain` prints what was decided, because a slow run is more often a wrong decision of the planner than
a slow kernel.

**What would give a wrong value without an error is refused,** even if it is rare. Three refusals of images follow from
that:

- Bands whose grids do not divide each other: resampling would change values.
- Scenes that lie in different places: a window counts pixels from the corner of each image, so one group would mix
  different ground.
- A mask that is stored beside the values, in the image or in a file next to it: its pixels would count as values.

Three cases are not refused, and the documentation of `read_cog` names them. Over HTTP the engine does not look for the
file of a mask, because that would be one more request per image. An image that does not say where it lies is taken to
lie where the others do. A scale or an offset that an image declares is not applied; for a Zarr array it is refused.

An array cannot be written for a window that does not begin at the corner of a block, and the message names the nearest
one that does. The chunks of an array begin at its first cell, so each would be glued from up to four blocks; reading
such a window into a table is no problem.

## Outputs appear complete or not at all

A sink writes under a staged name beside the target and renames it at the end. Without this a killed run leaves a file
that looks finished. An output that exists already is refused and not replaced.

Each output has a rename of its own, so the outputs of one run do not appear together. A request to stop that comes when
the sinks are already committing has no effect, because it would leave a part of the outputs: the run goes to its end,
all outputs are there, and Python still raises `KeyboardInterrupt`. If a sink fails while it commits, or the process is
killed, what another sink has committed stays. Avoiding that would take a commit in two steps.

## Telemetry: the engine counts, whoever asks makes the report

The report is a list of measurements and never a verdict such as "slow" or "skewed". What a figure means depends on the
job and the machine, which the reader knows and the engine does not.

**The threads only add up numbers.** Each instance has counters of its own and adds to them once per frame or advance,
which is little beside the work on a frame. They stay apart per instance up to the report, because a sum over a stage
would hide the one instance that has most of the work. What belongs to no instance is counted where it happens: the
bytes paid for by the reader, the requests by the store, and splits, groups and frames that wait by the run. One figure
is taken more often, the cells that a filter keeps: the scan counts them in every strip, because once a cell is folded
nobody can count it any more. Nothing is timed below a frame. So the report says that the scan is busy, and a profiler
says with which expression.

**Recording changes nothing in a run.** No thread of the engine reads a recorder to decide something: the memory limit
and the progress of the splits have their own numbers. So a run does the same at every level, and recording can be off.
At the default level it costs less than runs differ among themselves: the season took 28 to 31 CPU seconds when the
engine kept a few totals, and 30 to 31 with all of this.

**A report is made from a snapshot of the counters, by whoever asks for one.** A snapshot can be taken from another
thread before, during and after a run, also after one that failed. So the report at the end, progress during the run and
the account of an error are one mechanism. The compute threads do not wait for a reader, so in the middle of a run two
numbers of a snapshot can be a frame apart. Halting the threads to make them fit would slow the run for figures that
are out of date a moment later. The hardware figures come from a Python thread that reads them twice a second beside the
run and sees no data.

**The live dashboard is one more reader,** in the process of the run. It serves the report of the moment as JSON, and the
page draws only that, so a script can have every number that the page shows, and a saved report opens in the same page.

**What listens beyond the local machine refuses to start without a secret,** so that nobody gets an open port by leaving
something out. The address it listens on cannot be the protection: in a container a server has to listen on all
interfaces, because it does not know the address at which others reach it. The dashboard is the only thing that listens
today.

**What happens at one moment is an event,** such as a group that closes or a request that is sent again. The log of
events has a fixed size and counts what it drops, because a run can have more groups than anybody reads, and its record
must not grow with them. An event for every frame, from which a trace could be drawn, was left out for the same reason.

**Every metric is declared once,** in Python, with its unit and meaning. The report and the reference page take both
from there, and a test fails on a metric that the engine records and nobody has declared.

## What is ours and what is borrowed

Codecs, Parquet and HTTP are borrowed, because they are the same work for everybody and their cost dominates:
inflating COG tiles is 25 of the season's 34 thread-seconds, zstd is 4.8 of the 5.6 ns per cell of the Zarr job.
Arrow is the form in which tables enter and leave. The planner, the runtime, the state layouts and the memory
accounting are ours, because the target jobs are decided there. So is the code that reads the headers of GeoTIFF and
Zarr, because the planner needs the byte range of every block before anything is fetched.

## Alternatives not taken

**DataFusion as the engine.** It met every speed target (Parquet 1,215M rows/s; season 3.8 and 4.3 s), and it would
bring joins, sorts, spill and SQL. But its operators know no unit smaller than their whole input: they finish at its
end, cannot wait for memory, and count only the bytes they declare. Arrays, shared scans, the memory limit, arriving
data and checkpoints would all be built around it, and then it runs one aggregate. It adds 21 MB, and 105 s to a clean
build. *Reconsider* when a job needs a join, a sort, SQL, text keys or a grouping larger than memory: a table step can
call DataFusion from one operator, behind one crate, whose input ends at each checkpoint. Do not write those operators
here.

**An array engine whose unit of work is a finished output chunk** (one tile of one month with all its scenes). It holds
the least memory and needs no runtime, but it can only run when all scenes are known beforehand. Its planner
is here: common blocks, order by output, joined reads, sizes known before a byte is fetched. Its loop is not.

**Watermarks and barriers among the data,** as in Flink. Their checkpoints need no pause. In the probe with tickets, 7
checkpoints in one season added nothing that could be measured, and 23 added 1.3 s to 3.7 s. *Reconsider* if jobs need
several a second, or if the pause shows in the latency of results.

**A task per tile on a general thread pool.** That is the short program that nautilus must beat. It has no place for
state that outlives a task, and its memory is whatever the pool happens to hold.

**Keeping the Python engine beside this one.** Two engines would need two sets of semantics, tests and documents, and
one of them would be wrong. It remains on `main`.

## What attaches later, and where

None of this is built, and none of it needs a second execution path. That is the reason for tickets, ranks and owners
now.

| Later | Where it attaches |
|---|---|
| **Integer keys without a narrow range** | A hash table held in the scan, with one merger per range of hashes. Its size is not known beforehand, so it takes the bytes it needs and the reader pauses until they are given back. If it alone exceeds the limit the run fails and names it; there is no spill to disk |
| **Array outputs for any window** | A step between state and encode that glues chunks from neighbouring blocks. What it holds is paid for like state |
| **Resume a killed run** | A manifest names the last saved rank, the state files and the finished outputs. A restarted run loads them and starts its list of splits at that rank. The plan must be the same, so a plan can be written to a file and compared |
| **Scenes that arrive over time** | The list of splits grows, and ranks are given in order of arrival. The operators do not change. More blocks stay open, so the state and the checkpoint are larger |
| **Event time** | For a list, the planner computes the rank at which a group closes. For arriving data the source declares it: once it has seen a time later than the group's end plus the allowed delay, the group closes at the current rank. A scene that comes later is counted and reported, not dropped silently |
| **Results kept up to date** | On an advance an owner may also send the current value of a group that is still open, to a sink that replaces what it wrote before |
| **More instances after a restart** | State is saved per block or per range of key hashes, not per instance, so it can be dealt out again. The hash must then be the same in every version |
| **Several machines** | Among equals, without a coordinator; the next section |

### Several machines, none of them special

The engine is to scale out as a decentralized system, so no machine may be one that all others depend on during a run:

- Every machine computes the same plan from the same inputs. None hands out work.
- A split belongs to a machine by a rule that each can evaluate for itself. Dividing by block keeps pixels on the
  machine that read them, and only partial results travel.
- Each machine counts progress and sends the others what has changed, as Timely Dataflow does, so each works out the
  mark for itself. A machine that has not heard of a finished split takes it as unfinished, so its mark may be late but
  is never wrong.
- A frame that crosses to another machine keeps its ticket at the sender until the receiver is done with it and with all
  it sent because of it.
- A machine that is lost costs a resume from the last checkpoint, whichever machine it was.

The operators fit this already: an instance is told a mark and not who worked it out, and partial results merge in any
order. **The rest is unproven.** Nothing has been tried with two processes, and these questions are open, the first of
them before all others:

- **Can the graph block?** Today it cannot, because one reader pays for everything in rank order and nobody else
  waits. A machine that receives state for splits read elsewhere has to pay for it on arrival, and may have to wait.
- **What does each machine pay for, and in which order does it read?** The planner lists the state of all owners and
  mergers for one reader. It has to know which of them live where, and the runtime has to be given ranks beside the
  splits, since a machine reads only some of them.
- **When is a stage done with a mark?** When it is done on all machines, because its last frames may cross.
- **How does a run end?** One machine could cancel in the moment in which another commits. All must write to one store,
  one commit must decide, and the others must learn of a failure and of a machine that is gone.
- **When is a checkpoint?** At a moment at which nothing is under way on any machine, on which all have to agree.
- **What does a slow machine cost the others?** Its mark decides how long they hold their groups open. Not measured.

## Known limits

- A slow request holds the mark back, and with it every group that waits to close.
- The planner knows sizes only for listed inputs.
- The reader pays for all decoded blocks of a split at once, though a scan instance has only one or two of them in
  memory. A small limit therefore leaves threads idle: at 1 GB the engine took 4.9 s for the season with 0.62 GB
  resident, against 3.6 s at 2 GB.
- Splits are folded in no fixed order, so sums of floats can differ in the last digits from run to run.
- One thread writes a Parquet output, its compression included. That is enough for tables of groups, not for large ones.
- All outputs of a run read the same input. One rank order would serve two inputs as well, but if their speeds differed
  much they would hold each other up.
- Only the result of a `group_by` can be written or collected, and nothing but a `cast` can be applied to an aggregate.
- What has one value per scene, per place along an axis or per label can be a key and cannot stand in an expression.
- An array is written with the values of its groups, such as the months, as attributes, and without coordinates for its
  other dimensions.
- Text keys that vary by row, joins, sorts, windows that overlap, and inputs whose chunks must be cut are not
  supported, and the planner says so.
