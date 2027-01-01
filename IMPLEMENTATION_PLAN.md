# Nautilus: implementation plan

What is built and what is next. `DESIGN.md` says why; read it first, because everything below relies on its rules for
tickets, state and memory.

## Where this stands

The native engine runs the three jobs of `benchmarks/targets/` from Python, inside its memory limit and faster than the
short programs that a user could write instead. The features around the engine that `main` has, such as monitoring, the
dashboard, security and benchmark tools, come back in step 3. The owner's rule decides what does: query patterns that
the new engine makes impossible may go, and nothing else.

| Line | Needed | Engine |
|---|---|---|
| 1. Season, scale M, 25 and 100 ms a request | control / 1.5: 8.3 and 10.2 s; peak RSS at most 2.2 GB at `memory="2GB"` | 3.6 and 3.9 s at up to 1.26 GB |
| 2. Parquet, sum and count by key, 8 threads | DuckDB: 1,002M rows/s | 2,516M |
| 3. Zarr, mean per latitude, 8 threads | numpy loop: 1,147M cells/s | 1,394M |
| 4. No Python on the data path | no Python frame between start and result | none in all three jobs |

These are medians of the round that closed step 1, on 2026-12-28 on an Apple M2 Pro; the control ran in an earlier
round of that day. "Needed" is what the short program reaches, so always compare inside one round. In that round the
season and the Zarr job still ran from plans written by hand. Of the merged engine, which plans all three itself, there
is one run of each, beside programs that used 3 of the 12 cores: 6.4 s for the season at 25 ms, 1,933M rows/s for
Parquet and 1,325M cells/s for Zarr. Its peak RSS on the season was at most 0.64 of the limit in five runs each at 1, 2
and 4 GB.

A run can also go across several processes, each of which may be on another machine (step 4, item 6). On 2026-12-30
each of the three jobs gave the same result on two and on three processes of one machine as on one, in one run each
with `benchmarks/targets/scale_out.py`; a run with a cluster secret and certificates did too. Not run since: the test
of the image on three containers (`tests/integration/test_compose.py`), because that machine had no Docker, and the
Kubernetes manifests, which were only rendered. What more machines gain is in
`benchmarks/cluster/README.md`, "Times on EKS".

## Step 1: the skeleton · done

All three jobs ran through the contracts in `nautilus-core` and gave the reference results.

## Step 2: the engine · done

Every part that the skeleton had only for the three jobs became general: the runtime and its memory limit, the Python
API, the planner and `explain`, the operators, the readers and writers, expressions and reductions. Each was accepted by
results that do not depend on what else the machine does: values equal to numpy, pyarrow, rasterio or DuckDB on random
input, counts of requests, bytes, and thread time against a loop that takes turns in the same process. After the parts
were merged, 14,601 more answers of random jobs through the Python API all equalled the reference. The same check found
four inputs that gave a wrong value without an error; they are right or refused now.

What is known about the limits of this step:

- **No closing round of timings was run on the merged engine,** so the lines hold for it only as far as the single runs
  above show.
- **It has only run on macOS on ARM.** `ci.yml` uses Linux and has never run, because the branch was never pushed.
- **Passing pixels to owners is close to its bound.** The four stages may take 1.05 times the thread time of the same
  kernels in a loop. They took 1.03 to 1.05.
- One season run of many stood still for 17.7 s and then gave the right result. It was not seen in 850 runs since, and
  the cause is not known.

## Step 3: what has nothing to do with how the engine computes

A feature that comes back starts from its file on `main`: names, options, messages and the form of its page stay, unless
the engine forces a change. Its page returns with it.

**Back,** built and tested on 2026-12-28:

| Package | What comes back |
|---|---|
| What the engine records | Rows, batches, time and state per instance; frames that wait, waits for memory and for requests; distributions of these times; events and errors with their place. All readable while a run is under way |
| The report | `RunResult` and `RunReport` with the questions to ask of it, as JSON and as text for an agent; the metric catalog and the reference page made from it; levels, hardware figures, facts about the run; a receiver of your own; the report of a failed run |
| The `nautilus` command | `run` on a function of yours, with a summary and the first rows; `explain`, `catalog`, `task`, `reference`, `version` |
| What step 2 still owed | The four inputs with wrong values; an empty Parquet file among others; the performance changelog; the pages for the API and the DSL; this file and `DESIGN.md` |

**Also back,** each with what it still lacks:

1. **Dashboard:** the commands `dashboard` and `serve`, `live.py`, which serves a run or a
   saved report, its page with progress and the plan, and `RecorderRegistry.cancel`, which ends a run from another
   thread. Left: a new picture of the page for `docs/dashboard.md`; the one in `docs/img` shows the page of `main`.
2. **Security of the dashboard:** its token, and the refusal to listen beyond the local machine
   without one. The token has a setting of its own. On `main` it was the cluster secret if none was set, and showed it.
3. **Deployment:** the Docker image with a compose file and its test, a Kubernetes Job, the
   deployment guide, and `wheels.yml`, which builds and tests the wheels and attaches them to a release when a tag is
   pushed. Left: without `memory=` the engine takes half of the machine's memory also in a container that has less; and
   CI has to cover the versions of Python and of the dependencies that are allowed.
4. **Examples and guides:** the pipelines built into the command are `readings`,
   `sentinel2-ndvi` and six synthetic benchmarks. Those of `main` that are missing need text, joins, a Python function
   or results without grouping. Left: a table of what is raised when a run fails, and the comparison with xarray and SQL
   on climate data. Of `main`'s example programs `sentinel2_ndvi.py` and `two_worker.py` are back. The others need text
   keys, images as cells or a Python function.
5. **Benchmark tools:** `nautilus bench` and `bench-check`, a digest of the result that ignores
   row order and rounding, the synthetic benchmarks, the workflows of the gate on a fixed machine and the Terraform of
   that machine. Left: `.claude/skills/perf-loop` still describes the engine of `main`; the machine has to be recreated,
   because a job now needs a compiler, and `bench-rebaseline.yml` has to record a baseline before the gate can pass.
6. **The Python API:** `drop`, `rename`, `with_column` and `count_by`; `plan`, the plan as
   data; `run_async`; `nautilus.testing`, the helpers for testing a pipeline. Left: a `pyarrow` table as input.
**Left in this step:** an error when a file on a local path, or in a store that sends no `ETag`, changes between planning
and reading. Today values of two versions can be mixed.

## Step 4: what has to be built anew on this engine

`main` was decentralized and entirely streaming, and this engine is not yet. Items 3, 4 and 6 bring that back.
In this order; `DESIGN.md`, "What attaches later", says where each attaches. The owner decided on 2026-12-28 to leave
this step for a later session, and on 2026-12-30 took up item 6 and, for the tests of `benchmarks/cluster/`, the
reading half of item 2. Nobody builds the others now.

1. **State that survives a failure.** `save` and `load` for every operator, reduction and sink, which return "cannot
   save" today. The runtime saves every few seconds and writes a manifest; `run(..., checkpoint=path)` continues from
   it. Accepted when the season, killed at 100 random moments, always ends EQUAL and never reads a finished month
   again.
2. **Private and cloud storage.** Built: reading Parquet, images and Zarr arrays from an S3 bucket, with the
   credentials of the process's environment. Left: writing to a bucket; `gs://`; Parquet from lists of paths, globs and
   nested folders, also with columns that differ.
3. **Streams that do not end.** First a source whose list grows, accepted when the season, fed scene by scene, ends
   EQUAL. Then months and weeks that close by the scenes' time and an allowed delay, accepted when scenes in shuffled
   order give the same result and one that is too late is reported.
4. **Results that arrive during the run.** The monthly output has the current maximum while the month is open.
5. **Your own source and your own sink.** Built: an archive of GeoTIFFs of your own, as an `ImageSource`. Left: formats
   of your own. The engine cannot call a Python class per batch as `main` did, so this starts with the question of what
   crosses the boundary, and how often.
6. **Several machines, none of them special.** A run on several processes is built; `DESIGN.md`, "A run on several
   processes", says how, and why a process that waits for memory cannot block the others.

   Back with it, under the names of `main`: `nautilus worker` and the roster of daemons (`--daemons`,
   `NAUTILUS_DAEMONS`, `run(daemons=...)`); `WorkerCrashed` for a worker that is lost; the stop in two steps; the
   cluster secret and mutual TLS, with the test vectors of the handshake; one dashboard and one report for all
   processes; the figures of the traffic between processes.

   Not back, because the engine decides these itself or has nothing of the kind: the options `--workers`,
   `--parallelism`, `--key-groups` and `--capacity`; `WorkerError`, since an error of a worker raises what it raises
   in one process; the metrics of placement, of partitions and of waits for credit.

   Left:
   - **"None of them special."** The calling process brings the plan, writes every output and ends the run. `DESIGN.md`, "What
     attaches later", has a row for what removes each of the three.
   - **A run that outlives a lost process, and state that can be divided anew among more instances.** Both need saved
     state, which is item 1.
   - **Left of the requests to a store,** which a run on many pods at one store meets first:
     - The limit of 96 open requests is each process's, so a run keeps up to 96 open for each of its pods, and
       nothing lowers that when the store answers that it is sent too much.
     - A request that is told to slow down waits by itself. The other requests of its process and of the other pods
       go on as before.
     - An answer that brings a few bytes every 20 seconds is never given up.
     - The request for the credentials of a role has no limit of its own. One that gets no answer fails the run only
       after about 170 seconds.
     - Opening a Zarr group waits for the answer for one coordinate after the other.
   - **Left of the cache that the processes share.**
     - Its memory is taken from the readers, which wait for memory in `satellite-images`.
     - An image that many items name is read by every process that has one of the items.
     - The calling process keeps the footers of Parquet files in its cache. Where they are more than fits, it reads them
       again for the processes that ask.
     - If the connection between two caches is lost while they plan, and an image is replaced at that moment, the two can
       read different versions of it, and the run does not notice.
   - **Found in review and left as it is,** because each fails with a message or costs memory or time, and none
     gives a wrong output:
     - A daemon that no process sends anything still sets aside 64 MiB for what the others send.
     - Compressing an array in a daemon holds the cells and their compressed copy together for a moment, and the
       copy is not counted. The constants of a plan are copied once for every daemon when the jobs are sent.
     - A sum of 64-bit integers whose parts do not fit while the whole does is refused, and how the splits are
       dealt decides which parts there are.
     - A daemon that is sent SIGTERM, as by `kill`, ends at once without telling the run, which then fails with
       `WorkerCrashed`. A container of the image is stopped with SIGINT, which a daemon handles as Ctrl-C.
     - The path of a certificate file that cannot be read is in the message, and so in the report of that run.
     - The error of a daemon arrives as `WorkerCrashed` if the daemon fails while a part for the calling process
       has been waiting for room there for more than five seconds.
     - A job larger than the buffers of a connection that carries less than 1 MiB in 30 seconds is given up as if
       the connection stood still.
     - The connections between the processes of a run are made anew for every run, two for every two processes,
       so their number grows with the square of the processes. `DESIGN.md`, "A run on several processes", says why.
     - A daemon takes any number of peers that have not proved the secret, each for up to 12 seconds, so whoever
       reaches its port can use up its file descriptors. A limit on them would fail the dial of a real caller after
       10 seconds while such peers hold the places, unless a peer gets less time for its proof or a dial tries TLS
       and the handshake again.
     - The port at which the daemons dial each other is always picked by the system, so a firewall or a
       NetworkPolicy cannot name it.
     - A daemon counts the peers that it turns away, as one with another secret, and nothing reads the count: a
       daemon prints nothing about a connection.
     - A calling process whose threads of the net run while the rest of it does nothing holds its daemons without
       a limit of time: only one that writes nothing for 30 seconds loses them. A caller that is refused meanwhile
       is not told which run has the daemon.
7. **The same digits in every run,** which needs splits folded in a fixed order.
8. **Metrics of your own,** as counts of what an expression selects, since no code of yours runs in the engine.
9. **Figures that show what holds a run up.** `main` showed how long each operator waited, and when Python held up its
   event loop. Here the report has the waits for memory and the frames that wait per stage; it lacks the threads that
   are idle for lack of work, and the wall time of calls beside their CPU time, which shows other programs taking the
   cores.
10. **A fingerprint of the work done.** `main` hashed the graph and the row counts, so that a change of speed could be
    shown not to have changed the work. The digest of the result's values of step 3 answers most of that; a hash of the
    plan and the row counts is not built.

## Step 5: investigate nine query patterns

`main` has these, and nothing in the design of this engine rules them out. The owner decided on 2026-12-28 to leave them
for after the steps above; nobody builds them now. For each the investigation says what it would take in the planner and
the operators, and whether it is worth that.

1. **Results without grouping:** filter and compute, and write or collect the rows. The most basic pattern of the nine.
2. **Further steps after a `group_by`:** a filter, a computation or a second `group_by` on its result.
3. **Wider keys and aggregates:** two integer columns together, text, dates; sums of decimals.
4. **Joins** of two inputs on equal keys.
5. **Rows without a key as a group of their own.** `group_by` leaves them out, as xarray and pandas do and `main` does
   not.
6. **Union** of two inputs with the same columns. Today only the files of one folder are read as one table.
7. **Text columns,** and splitting text into words.
8. **Numbers of different types in one calculation,** which has to be written with a `cast` today.
9. **One row per element of a list column.**

`DESIGN.md` proposes DataFusion for joins and text keys.

The first prototype, on `moonshot`, had more that is undecided: skipping what a filter rules out; Zarr format 2,
Icechunk, shards, packed cells and times; a window of a Zarr array by coordinates; GeoTIFFs without a window and with
masks; the expressions `when`, `abs`, `between` and `lit`; a weighted mean.

Five patterns of `main` are gone for good, because no Python runs on the data and a row is one cell: a Python function
per batch and per row, operators and state of your own, calls to outside services, and images or embeddings as cells.

## Overly defensive code to remove

The owner has asked for this as soon as possible. Much of the code checks for what cannot happen, because its types allow
it: about 100 places return `Error::internal`, 17 of them in `nautilus-reduce/src/lib.rs` alone. Change the type, and the
checks go. In this order:

1. **`State` keeps its keys as the last of its columns.** A field of their own removes "a state without its keys" and the
   like from `nautilus-reduce`.
2. **An encoder is handed a `ResultData`, which can be `Tables`.** No encoder can take one, so each refuses it. Give
   encoders a type without it.
3. **`Encoded` is one type for what is sent and for what is written,** so `store` and `add` of each sink refuse the
   forms that are not theirs.
4. **A hashed key has an `Option` of a table** in each group, and `Layout` has one of its buckets. One enum for the two
   kinds of layout replaces both.
5. **`run_with_daemons` takes eight arguments** and silences the lint. They are one struct.
6. **`nautilus-store/src/lib.rs` has 1,860 lines.** Divide it by what it does.

Checks of what comes from a file, a user or another process stay.

## Open after the work on `group_by`

- **Was `address-traffic` slowed down by the spill?** On 4 pods it took 2.0 s at `6b55de5` and 2.3 s at `91162f2`, and
  `network-traffic` 0.81 and 0.89 s. The first `address-traffic` time comes from another program, so this may be no difference. Measure both
  commits with `benchmarks/cluster/run.py`.
- **The times in `benchmarks/cluster/README.md` are from before these changes,** and `address-traffic` has no row there.
- **Gathering was not measured on the cluster with several threads in a pod,** which is where it should gain.

## Known costs

Only what a report shows to be the largest cost is worth a change, one at a time:

- The reader pays for all decoded blocks of a split, though few of them are in memory at once. At a small limit this
  leaves threads idle.
- Expressions that are a plain column still go through the strips.

## Working in several checkouts

`README.md` has the commands to build and test, and `.github/workflows/ci.yml` those that must pass before a merge.

**One checkout, one environment and one build directory.** `maturin develop` writes the compiled module into
`src/nautilus/`. Never share a build directory between checkouts: cargo takes the same crate in two checkouts for one
and compares only times, so a build can finish at once with the other checkout's code in it. Copying one saves time
and, on the Mac's file system, almost no disk: after `cp -cRp OTHER/native/target native/target` only our own crates
are built again.
