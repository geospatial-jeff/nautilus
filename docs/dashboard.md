# The live dashboard

`nautilus dashboard <pipeline>` runs a pipeline and serves a live telemetry dashboard over HTTP: one page
that refreshes as the run proceeds. Point it at a job to answer one question while it is still running —
**where is the time going?** For the command's options (`--port`, `--host`, `--daemons`, telemetry tier), see the
[CLI reference](cli-reference.md#dashboard).

The dashboard reports measured numbers and stops there — it never labels a stage "slow" or a run
"healthy." Reading the panels is the analysis, and that part is yours. Here is what each one is telling you.
Each underlying metric is defined in the [telemetry reference](telemetry-reference.md).

With `--daemons` the run is divided among the process of the command and worker daemons, and the page shows all of
them. The process of the command is called `local`, and a daemon `worker-<i>@<host>`, by its place in `--daemons`
and the host that it advertises. A daemon sends its figures twice a second, so they can be half a second older than
those of `local`, and it is on the page once the first have arrived.

## Progress

How far the run is, and what it has used. The bar shows the **splits**, the pieces in which the input is read:
those that every stage has finished, and those under way.

- **groups closed** counts the groups whose state has become a result, of all groups that close at a split known
  beforehand.
- **read** and **requests** are what was fetched. Requests are zero for local files. Beside the requests sent are
  those that were sent again and those that failed.
- **requests open, of at most** compares the requests under way with the most that the engine sends at once. At that
  most while threads have nothing to do, the store or the network sets the pace.
- **memory reserved** is what the engine has set aside under the limit: a split is read only if it fits. **memory in
  use** is what the operating system counts for the whole process.
- **splits held back for memory** is how long the next split had to wait for that. If it grows while threads
  have nothing to do, the memory limit sets the pace.

In a run on several processes each figure is the sum over them, and so is the memory limit. A group whose splits lie
in several processes closes once in each of them and once more in the process that merges it, so **groups closed**
counts it that often. Two cards more show the traffic between the processes:

- **sent to other processes** is what they have written to their connections: the state of the groups that another
  process merges, and the compressed results on their way to `local`, which writes the outputs. What a cache gives to
  another process is not in it; the metric `cache.peer_bytes` has that.
- **sent and not yet taken in** is the part of it that the receivers have not taken in. It stays reserved under
  the memory limit of the sender. If it stays high while splits are held back for memory, a receiver sets the pace.

## Hardware

What the process uses — CPU%, resident memory, open files and threads — and the CPU, memory and network of its host,
each with a rolling sparkline. The process counts 100% per core, the host 100% for all cores together. This panel needs
`psutil`, which the extra `nautilus[system]` installs.

A run on several processes shows one line per process: its CPU%, resident memory, threads and open files, and the CPU
and memory of its host. **Click a line** to open the cards of that process; the link above them leads back to the
lines. A process without `psutil` has no line.

## Operators

One row per stage of the engine, over all its instances. In a run on several processes a stage has one row for each
process, and the **process** column names it. Such a run has one stage more, **merge**, which puts together the groups
whose splits lie in several processes; a process that merges no group has no row for it. Read a row across:

- **rows in → rows out** shows where the data shrinks: at the scan by a filter, or by sums that it holds itself.
  The encode stage of a worker daemon sends its results to the encode stage of `local`, where they count as rows in
  once more.
- **busy µs vs busiest µs** compares the time of all instances together with that of the one that worked
  most. A busiest instance near the wall time of the run gates its stage: more threads cannot make that
  stage faster.
- **file read µs** is the time the scan read local files, which is not in its busy time.
- **queue** is the most that ever waited before the stage in that process. The queues have no limit; follow a long
  one to the stage behind it.
- **p50 / p99 µs** are processing times per payload; a wide gap is a few slow payloads, not a uniformly slow
  stage.

## Activity

Each operator's share of the run's wall, split into where that time went: **compute**, **off core** (inside a call,
but without a core, because other threads had them or the operating system was at work), a source's **I/O** on local
files, and **other**, when the instance had nothing to do. The last bar takes all stages together against the time
that the threads had, and also shows how much of it they **waited for the store** and **waited for other processes**.
Its *other* is the plan, and waits that another thread or the end of the run ended. A split that is held back for
memory is asked for later, so a wait for the store can begin with the memory limit: the progress panel says how long
splits were held back.

## Flow

The way of the data, live, from the reader through the stages: dots trace rows on their way to each stage, a line
thickens with the rows it has carried, and its stroke turns amber as payloads wait before the next stage. A
**toggle** changes the view:

- **collapsed** — one node per stage.
- **instances** — every stage expanded into its instances. Each box carries that instance's live rate, so uneven
  work reads at a glance as one box outpacing its siblings. In a run on several processes a box names its process,
  and the lines join the instances of one process: what goes from one process to another has no line.

## Plan

What the planner decided: the text of `nt.explain` for this run.

## Errors

Hidden until a run fails, then it stands at the top of the page and names the stage, the phase, the split and the
exception. The command prints the error at once and keeps serving the final report, so that the other panels show how
far the run came; Ctrl-C ends it. With `--no-linger` it ends with the run. The exit code is not zero in either case.

With `--telemetry off` nothing is recorded that the page could show, so the command prints the error and ends.

In a run on several processes an error ends the part of every process, and each reports it. So the panel has one line
per process, with the name of the process in front. A process that was told the error of another one says
`run · runtime`, and its message begins with the name of the process that the error comes from.

## A saved report

`nautilus serve --report PATH` shows the report of a finished run in the same page, without running
anything. `nautilus run --save PATH` writes one, also of a run that fails. In Python a run that failed has its report on the
exception:

```
except Exception as error:
    pathlib.Path("report.json").write_text(error.telemetry.to_json())
```

## For scripts and probes

`/api/telemetry.json` is the report of this moment, as the page reads it. Its `status` is `waiting`, `planning`,
`running`, `completed`, `failed` or `cancelled`. `/healthz` answers `ok` as long as the process serves.

## Beyond the local machine

The report shows the plan with its paths and addresses, so the dashboard listens only to the local machine unless you
say otherwise. With `--host 0.0.0.0`, or any other address that a network can reach, it refuses to start without a token:

```
export NAUTILUS_DASHBOARD_TOKEN=$(openssl rand -hex 32)
nautilus dashboard jobs:totals --host 0.0.0.0
```

`NAUTILUS_DASHBOARD_TOKEN=@/path/to/file` reads the token from a file. Once a token is set, every request but
`/healthz` needs it, also on the local machine:

- A browser asks for a user name and a password. The password is the token, and the name can be anything.
- A script sends the header `Authorization: Bearer <token>`.

The connection is not encrypted, so whoever can read the traffic can read the token. On a network you do not trust,
leave the dashboard on the local machine and reach it through an SSH tunnel.
