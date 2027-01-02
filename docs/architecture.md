# Engine internals

Nautilus compiles lazy Python pipelines into bounded streaming dataflows in Rust. Full crate-level invariants live in
[`DESIGN.md`](https://github.com/geospatial-jeff/nautilus/blob/main/DESIGN.md).

## Pipeline compilation and stages

```mermaid
flowchart TB
    DSL["Dataset (Python)"] --> IR["Plan JSON + constants"]
    IR -->|"planner (headers only)"| PLAN["PhysicalPlan (splits, layouts, budget)"]
    PLAN --> DRV["Runtime"]
    DRV -->|"admits splits under byte budget"| RUN
    subgraph RUN ["Native thread pool (no GIL)"]
        direction LR
        W0["scan<br/>decode, filter, expr, local fold"] --> W1["state<br/>merge or block owners"]
        W1 --> W2["encode<br/>post-agg, compress"] --> W3["sink<br/>atomic commit"]
    end
    RUN -->|"metrics"| DRV --> REP["RunResult (table + RunReport)"]
```

- **Unified columnar strips:** Parquet rows, Zarr cells, and GeoTIFF pixels all enter `scan` as columnar strips (≤ 1,024
  cells), allowing one expression evaluator and reduction engine to serve every format.
- **Header-only planning:** Before reading any data blocks, the planner inspects file footers/headers, checks schemas,
  computes split ordering, selects state layouts, and verifies that peak memory fits inside the configured budget.
- **Single-pass sharing:** Multiple outputs in `nt.run([...])` sharing a `Dataset` root attach to the same `scan` stage.

## Single byte budget and backpressure

Instead of per-queue item caps, Nautilus enforces **one process-wide byte budget** (default: 50% of host RAM or Linux
container cgroup limit):

```mermaid
flowchart LR
    P[reader] --> B[["process byte budget"]] --> C[compute threads]
    C -. "split folded → lease released" .-> P
```

- The reader reserves bytes for each incoming split and any newly opened group state before admitting work.
- Only the reader blocks when the budget is full; compute threads never wait on memory, so in-flight work always drains
  without deadlock.

## State layouts and ownership

| Query pattern | Placement | Data structure |
|---|---|---|
| Ungrouped (`filter`/`select`) | `scan → encode` | Zero aggregation state |
| Single narrow integer key (≤ 65,536 span), axis, or raster | Folded per thread in `scan`, merged in `state` | Flat array; sparse states (< 50% occupancy) compact to active slot indices (`State::slots`) on close and wire transfer |
| Wide integers (> 65,536 span), strings, dates/timestamps, composite keys, or `drop_nulls=False` | Folded per thread in `scan`, merged in `state` | Open-addressed `FlatU64Table` (with range bit-packing and per-column `StringDict` interning), `FlatU128Table`, or contiguous-arena `FlatBytesTable` |
| Per-pixel spatial array (`month, y, x`) | Routed directly to per-block `owner` in `state` | Single state copy per spatial block; never duplicated across threads |

```mermaid
flowchart LR
    T0["scan · 0"] --> M & C0 & C1
    T1["scan · 1"] --> M & C0 & C1
    M["merger<br/>per-field mean"]
    C0["owner · 0<br/>per-pixel max, block 0"]
    C1["owner · 1<br/>per-pixel max, block 1"]
```

## Ticket-based group closing

Worker threads are not pinned to specific stages; idle threads pick up whichever operator instance has queued frames.

Each split is assigned a sequential rank and a reference-counted **ticket** propagated to every frame derived from it.
When the last ticket for a split drops and the contiguous completed rank (**mark**) passes a group's closing rank (for
example, the last scene of a month), an **advance** closes that group immediately — encoding and writing its output and
releasing its memory lease while later splits continue streaming.

## Multi-node execution

When `daemons=` is provided, the coordinator broadcasts the JSON plan and partitions splits proportionally to thread
count:

- **No raw-row shuffle:** Only partial aggregate states (for groups spanning multiple nodes) and encoded output chunks
  cross the network.
- **Sparse multiplexed mesh:** The coordinator maintains one multiplexed TCP connection per worker (control, data, and
  2-hop metadata cache relay); worker↔worker sockets open only between peers that exchange merged state.
- **Direct worker-to-S3 Zarr writes:** For unsharded, block-aligned `s3://` Zarr v3 outputs, workers upload finished
  chunks directly to S3 in parallel while the coordinator commits metadata last.
