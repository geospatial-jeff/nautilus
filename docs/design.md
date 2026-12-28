# Concepts

A Nautilus program is a **graph of verbs** over a table of cells. A compiled engine streams the data through
it. This page explains the model; for the full rationale and invariants, see the [design document](https://github.com/geospatial-jeff/nautilus/blob/main/DESIGN.md)
(`DESIGN.md` at the root of the repository).

## A pipeline is a dataflow graph

Each verb you chain — `filter`, `select`, `group_by(...).agg(...)` — adds one **node** to a graph. A node says
what to do with the rows of the node before it. The graph is fixed before the run starts and doesn't change
while it runs.

```mermaid
flowchart LR
    S([read_parquet]) -->|cells| T[select] -->|cells| C[group_by] -->|groups| R([result])
```

The data is one table with a row per **cell**: a row of a Parquet file, a cell of a Zarr array, or a pixel of
one satellite scene. That is why the same verbs work on all three. The engine works on **chunks** — columnar
pieces of that table, which its threads share in memory, so nothing is serialized between them. Building the
graph does nothing on its own; a terminal (`nt.run([...])` or `collect()`) plans it and pushes data through.
Two outputs of one `nt.run` that read the same input share a single pass over it.

## Data streams through a run

No stage gathers the whole dataset before the next begins. The input is cut into **splits** — a few
neighbouring tiles of a scene, a chunk of a Zarr array, a row group of a Parquet file. Each is read, decoded,
folded into the state of its group and let go. So the memory a run needs is set by the state of the groups open
at once, not by input size — a mean per station over 1 TB of files runs inside the same limit as one over 1 MB.
The planner works that state out beforehand and refuses a run that would not fit.

A run has an end. Its inputs are files that are listed before the first read, it computes once, and its outputs
can be opened only when it is over. It does not follow an input that keeps growing.

## Backpressure, end to end

Streaming has a risk: a stage faster than the one after it produces data quicker than it's consumed, and
unbounded it piles up until memory is exhausted. Nautilus has **one limit in bytes** for the whole process —
before a split is read, the reader pays for its bytes, and when they don't fit it waits until there's room.

```mermaid
flowchart LR
    P[reader] --> B[["memory limit in bytes"]] --> C[compute threads]
    C -. "split folded → bytes given back" .-> P
```

State is paid for in the same way, with the first split of its group, and given back when the group's result
has been written. Only the reader ever waits: the threads that compute can always finish what they have begun,
and that is what frees memory. You need to configure nothing; the limit is half of the machine's memory unless
you set another, such as `memory="2GB"`.

## Scaling out

One dial controls how wide a pipeline runs. **`threads`** is how many threads compute; the default is one per
core. They all run in the current process and share its memory. That is enough to use every core, because no
Python code runs between the start of a run and its result, so the GIL doesn't hold the threads up.

The other argument, **`memory`**, is the limit described above. It costs speed only when it is small: fewer
splits then fit at a time, and threads run out of work.

| Call | Compute threads | Memory limit |
|---|---|---|
| `nt.run(outputs)` | one per core | half of the machine's memory |
| `nt.run(outputs, threads=4)` | 4 | half of the machine's memory |
| `nt.run(outputs, threads=4, memory="2GB")` | 4 | 2 GB |

`collect()` takes the same two arguments. There is no second process and no second machine; see
[Deployment](deployment.md).

Whatever the width, the graph you wrote is unchanged. A stateless step like `filter` processes different
splits on different threads. A **keyed** step, `group_by`, needs every cell with the same key in one place, and
how it gets there depends on the size of the state. Small state, such as a sum per field, is folded by each
instance of the scan for itself, and a **merger** adds the parts up. One value per pixel is too much to hold
several times, so every **block** of the image has one **owner**, and the scan sends it the cells.

```mermaid
flowchart LR
    T0["scan · 0"] --> M & C0 & C1
    T1["scan · 1"] --> M & C0 & C1
    M["merger<br/>mean per field"]
    C0["owner · 0<br/>maximum per pixel, block 0"]
    C1["owner · 1<br/>maximum per pixel, block 1"]
```

Every value of a pixel lands on the same owner and every part of a sum on the same merger, so the result is
identical at any width, except that sums of floats can differ in the last digits.

## Progress is counted

No thread belongs to a stage. Each stage consists of **instances**, and a free thread runs whichever instance
has data waiting, so reading, computing and writing go on at the same time. What the engine must still know is
when a group is complete. The planner puts all splits in one order, and whatever is computed from a split
carries its **ticket**. When the last copy of the ticket is gone, the split has been folded. Once that holds for
all splits of a group, the stages are told to **advance**: the group closes, its result is written and its
memory is free. A month of scenes can close like this while the next is still being read. The
[glossary](glossary.md) has the exact terms.

## Telemetry

Every run records measurements about itself — rows in and out, time spent per stage, bytes read, how long
reading waited for memory, and how much memory was used at most — and returns them alongside your results
(`result.telemetry`). Reading them shows where a pipeline spends its time and where it stalls: the stage with the highest busy time is where the
work is, and if one of its instances was busy for nearly the whole run, more threads can't make it faster. The
[telemetry reference](telemetry-reference.md) lists every metric. `nt.explain` shows the other half, what the
planner decided, before the run.

## Advanced

Under the model above, a `Dataset` lowers **once** into a frozen plan — and that plan, not your Python, is
what runs. The planner reads only headers to make it. A wrong name, a type that doesn't fit or a limit that is
too small is therefore an error before any data is read.

```mermaid
flowchart TB
    DSL["Dataset — the pipeline you write"] --> IR["plan document — JSON, with tables and rasters beside it"]
    IR -->|"planner · reads headers"| PLAN["PhysicalPlan — splits in order, layout of the state, memory"]
    PLAN --> DRV["runtime"]
    DRV -->|"admits splits as memory allows"| RUN
    subgraph RUN ["threads of one process · the data path"]
        direction LR
        W0["scan<br/>decode, filter, compute"] --> W1["state<br/>fold or merge groups"]
        W1 --> W2["encode<br/>compress"] --> W3["sink<br/>write"]
    end
    RUN -->|"raw measurements"| DRV
    DRV --> REP["RunResult — telemetry report"]
```

These four stages are the same for every computation; what differs is what the plan has them do. The plan
document is plain data and has no place for a Python function, which is why everything you compute has to be an
expression.

!!! info "Full design"
    The [design document](https://github.com/geospatial-jeff/nautilus/blob/main/DESIGN.md) gives
    the reasons: why progress is counted with tickets, how one limit covers the whole process, who holds the
    state, and what the planner refuses.
