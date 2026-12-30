# Nautilus: design

nautilus runs computations over large arrays and tables on all cores of one machine or of several, inside a memory
limit for each process. A Python program describes the computation. A compiled engine plans it, runs it on threads
that share memory, and returns when the results are written. No Python code touches the data in between.

The engine on `main` was built to be decentralized and entirely streaming. **This one is not there yet.** A run can be
divided among processes on several machines, which compute as equals, but the process that called `run` plans it,
writes every output and ends it. A run streams in that no stage waits for the whole input, but the input is listed
before the run begins, and the results can be opened only when it ends. "A run on several processes" says what is
built, "What attaches later" where the rest fits, and `IMPLEMENTATION_PLAN.md` what is next.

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
- **The end of the input** is an advance to the last rank. Within a process there is no other end signal.
- **A checkpoint,** which is not built yet, at rank `r`: splits from `r` on may be fetched but are held before the
  scan. When the mark is `r` and all advances are finished, nothing is under way, and every instance of every stage
  saves its state. The position of the input is the one number `r`. What the scan saved are partial results, which can
  be added anywhere, so a resumed run may have another number of threads.

The usual design sends watermarks and barriers through the operators, among the data, and each operator with
several inputs has to line them up. The first version of a probe built that way lost 92,761 of 335,102 rows
without an error, when the input ended while a barrier was under way. Here no operator sees a barrier, and within a
process none counts its inputs. The price is a short pause at each checkpoint, while the threads finish what they have
begun, and one count in the process that every split passes; a split is milliseconds of work, so the count is not a
limit.

A probe ran the season with checkpoints like this, with the weekly sums held in the scan, and was killed 16 times,
after different checkpoints and in both orders of reading. Every resumed run gave the reference result. The Parquet
and Zarr jobs, whose state is all in the scan, ran on the same runtime.

Three rules keep the count honest, and breaking one loses data silently:

1. What an operator keeps after it has handled a frame **is state**: an advance must send it on, and `save` must write
   it once there are checkpoints.
2. A run is marked as failed **before** the ticket of the failing frame is dropped, and from then on it finishes no
   split, closes no group and commits no further output.
3. Whoever sends a frame passes on the ticket of the frame being handled. The runtime does this; an operator has
   no way to send within its process without one.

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

## A run on several processes

`run(outputs, daemons=[...])` divides one run among the process that called it and worker daemons, which wait on other
machines for such calls. What is divided is the reading. Decoding is most of the work of a run, 25 of the season's 34
thread-seconds, and it is the same work wherever it is done. So every process reads, decodes and folds a share of the
splits, and only what a group has been folded to crosses between them: no pixel leaves the machine that read it.

```
calling process                                       each worker daemon
  asks every daemon for its threads and memory
  plans, orders the splits, deals them  --- job --->  opens the inputs itself, plans in the same order,
                                                      compares its splits with the caller's, checks its memory
                                        <-- ready --  (or refuses, and says why)
  --- go ---> to all

every process, on its range of the splits:

  reader -> scan -> state --+--> encode            a group whose splits are all in this process
                            |
                            +--> merge --> encode  a group that the deal cut: every process that has a part of
                                                   it sends the part to the one process that merges the group

  encode --> sink                  in the calling process
  encode --> the calling process   in a daemon: finished parts cross compressed and are written there
```

**The calling process plans once and deals the splits.** It orders them as for one process and gives each process one
contiguous range of that order, in proportion to its threads. A plan cannot be sent as it is, because it holds open
files, and a daemon needs the headers anyway to read its share. So each daemon opens the inputs itself and compares what
it would read with the caller's plan: the names, the byte ranges and the sizes that the headers give, and the groups and
keys that follow from them. A daemon that finds another layout refuses before a cell is read. The cells themselves are
not compared, because that would take reading them all: two copies with one layout and other values pass, and their
values end in one result. Each planning for itself with no caller was the design before this was built. It leaves two
things undecided that one process can simply decide: which order to take, when the one that needs the least memory
depends on how many threads a process has, and what holds when two machines list a folder differently.

**A process gets a range of the order, not a set of blocks.** Inside its range a process counts ranks from zero, has
its own mark and closes its groups by it, and computes its own memory: the runtime of one process runs a share
unchanged. The order already brings the splits of a group together, so a group whose splits lie in one range never
leaves its process, and only a group that a boundary cuts concerns two. Dealing by block would keep the pixels of a
block on one machine, but then every group would be in every process.

**A group that the deal cuts is merged in one of the processes that have a part of it.** Which one follows from the
deal by a rule, so every process knows it without a message, and the merging is spread over the processes. Each
process closes its part at its own mark and sends it there. The merger does not wait for a mark: it knows from the
deal how many processes have splits of the group, each of them sends exactly one part, also if it found no cell, and
the group is finished when the last part is in. This is the one place where an operator counts its inputs. It is safe
where barriers were not, because the number is fixed before the first read, and because a process sends its part only
when its own tickets say that the part is complete. A part that never comes leaves the group unfinished, and the run
then fails instead of writing less.

**Only the end of a run waits for other processes.** Before it, a process that is slow, or whose reader waits for
memory, delays the groups it has a part of and nothing else. At the end each process tells the others when all its
parts are sent, and a merger is told that the input has ended only when every other process has said so. A process
without sinks then says when it has sent everything, and the calling process lets its sinks commit when all have said
that. A payload that leaves a process leaves its ticket behind, and gets a new one where it arrives. So "done with a
mark" is a statement about one process, and these two messages are what joins the processes.

**No two processes can wait for each other.** Only readers wait, each for bytes of its own limit. What a process
holds for others is set aside before the first read: the state of every group it merges, and room for payloads that
have arrived and are not folded in yet. A process whose limit is too small for that refuses the job, with the sizes,
as a run on one process refuses a limit that its state does not fit into. The bytes of a payload that is sent away
stay paid for in the sender until the receiver has taken it in, and a receiver takes a payload from a connection only
while it has room. So a receiver that is behind slows the reader of the sender and no thread that computes. Taking a
payload in needs threads and room of the receiver and nothing of another process, so the wait of that reader always
ends.

**All sinks are in the calling process.** One place must make an output visible, a local path exists only where the
call was made, and `collect` returns its table there. The other processes compress the parts they finish and send
them; the calling process writes them. The price is that every byte of the results passes through one process. For
the tables and arrays of groups that the target jobs write this is little beside the input. For an array as large as
its input it is the limit of scaling out, and "What attaches later" says how it goes away.

**A run fails as a whole.** The first error of any process, a connection that is lost and a request to stop in the
calling process end the run everywhere, and nothing of its outputs appears, because the sinks commit only after every
process has sent everything. An error that a daemon reports keeps its kind, so a file that cannot be read raises the
same exception whichever process read it. `WorkerCrashed` is for a daemon that the run cannot have: one that is gone,
that does not answer in time, or that is busy with another run. A daemon then waits for the next call. One that cannot
end its job within ten seconds ends its own process instead, so that whatever started it starts a new one: a daemon that
hangs would keep its port and its memory. Nothing is resumed, because nothing is saved yet.

**A daemon does what a caller sends,** which includes reading any file that the plan names. So both ends of every
connection prove that they know a shared secret before anything else is said, and a daemon does not start without one
unless it listens on the local machine only. The proof does not hide what is sent afterwards; on a network that others
can read, certificates on both ends encrypt it.

Not measured yet: what a run gains from a second machine, and what a slow machine costs the others at the end of a
run.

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
run and sees no data. In a run on several processes each daemon sends its snapshot to the calling process twice a
second and once more at the end, so the report there has the rows of every process, each with the name of its process,
and whoever asks for it still waits for nobody.

**The live dashboard is one more reader,** in the process of the run. It serves the report of the moment as JSON, and the
page draws only that, so a script can have every number that the page shows, and a saved report opens in the same page.

**What listens beyond the local machine refuses to start without a secret,** so that nobody gets an open port by leaving
something out. The address it listens on cannot be the protection: in a container a server has to listen on all
interfaces, because it does not know the address at which others reach it. Two things listen: the dashboard and a
worker daemon.

**What happens at one moment is an event,** such as a group that closes or a request that is sent again. The log of
events has a fixed size and counts what it drops, because a run can have more groups than anybody reads, and its record
must not grow with them. An event for every frame, from which a trace could be drawn, was left out for the same reason.

**Every metric is declared once,** in Python, with its unit and meaning. The report and the reference page take both
from there, and a test fails on a metric that the engine records and nobody has declared.

## What is ours and what is borrowed

Codecs, Parquet, HTTP and TLS are borrowed, because they are the same work for everybody and their cost dominates:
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
| **More instances or processes after a restart** | State is saved per group and per block or range of key hashes, not per instance or process, so it can be dealt out again. The hash must then be the same in every version |
| **Outputs that every process writes** | To a store that all processes reach, each writes the chunks it finishes, and the sink in the calling process writes only the metadata, last. Nothing of the results then passes through one process. It needs writing to object storage, which one process cannot do yet either |
| **A run that outlives a lost process** | A resume from the last checkpoint, with the splits dealt anew among the processes that are left. Among several processes a checkpoint needs a moment at which nothing is under way in any of them and nothing is in line between them, on which all have to agree; that is not designed |
| **No process that the others need** | With outputs that every process writes and a run that outlives a lost process, the calling process is left with the plan and the word that ends the run. Whether another process may take those over is open |

## Known limits

- A slow request holds the mark back, and with it every group that waits to close.
- The planner knows sizes only for listed inputs.
- The reader pays for all decoded blocks of a split at once, though a scan instance has only one or two of them in
  memory. A small limit therefore leaves threads idle: at 1 GB the engine took 4.9 s for the season with 0.62 GB
  resident, against 3.6 s at 2 GB.
- Splits are folded in no fixed order, so sums of floats can differ in the last digits from run to run, and between a
  run on one process and on several.
- In a run on several processes every process must reach the inputs under the same address, every result passes
  through the calling process, and a daemon serves one run at a time.
- One thread writes a Parquet output, its compression included. That is enough for tables of groups, not for large ones.
- All outputs of a run read the same input. One rank order would serve two inputs as well, but if their speeds differed
  much they would hold each other up.
- Only the result of a `group_by` can be written or collected, and nothing but a `cast` can be applied to an aggregate.
- What has one value per scene, per place along an axis or per label can be a key and cannot stand in an expression.
- An array is written with the values of its groups, such as the months, as attributes, and without coordinates for its
  other dimensions.
- Text keys that vary by row, joins, sorts, windows that overlap, and inputs whose chunks must be cut are not
  supported, and the planner says so.
