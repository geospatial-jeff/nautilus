<!-- Generated from nautilus.telemetry.catalog — do not edit by hand; regenerate with `python -m nautilus.telemetry.report.reference`. -->
# Nautilus telemetry reference

Every metric Nautilus records, generated from the metric catalog (report schema v4, catalog v2).

Each entry gives what the metric measures, its unit and tier, and the metrics it relates to.

## Metrics

| name | kind | unit | tier | reduction | labels | meaning | relates_to | derivation |
|---|---|---|---|---|---|---|---|---|
| `edge.queue_depth` | gauge | count | COUNTERS | max | edge_src, edge_dst | Payloads and advances waiting before the stage edge_dst. The queues have no limit of their own: the reader is what waits. In front of the scan edge_src is reader, and the payloads are splits read or, for local files, ready to be read. | memory.wait_micros, runtime.step_micros |  |
| `host.cpu_percent` | gauge | percent | COUNTERS | last |  | Host-wide CPU utilization since the previous sample, from psutil.cpu_times(), of all processes. Omitted while the operating system has not updated its figures. |  |  |
| `host.mem_percent` | gauge | percent | COUNTERS | last |  | psutil.virtual_memory().percent: fraction of host physical memory in use at the sample. |  |  |
| `host.net_bytes_recv` | gauge | bytes | COUNTERS | last |  | Bytes received across all host network interfaces since the previous sample (psutil.net_io_counters delta), by all processes; the OS-level counterpart to io.bytes_read. | io.bytes_read |  |
| `host.net_bytes_sent` | gauge | bytes | COUNTERS | last |  | Bytes sent across all host network interfaces since the previous sample (psutil.net_io_counters delta), by all processes. |  |  |
| `io.bytes_read` | counter | bytes | COUNTERS | sum |  | Bytes read from servers and local files, headers included. | io.requests |  |
| `io.capacity` | gauge | count | COUNTERS | last |  | The most requests the engine keeps open at once. | io.in_flight |  |
| `io.in_flight` | gauge | count | COUNTERS | max |  | Requests open at once. | io.capacity, io.requests |  |
| `io.request_micros` | histogram | microseconds | COUNTERS | sum |  | Wall time of one request, from sending it until its last byte or its failure. Many are open at once, so the sum can exceed the wall time of the run. | io.requests, io.in_flight |  |
| `io.requests` | counter | count | COUNTERS | sum |  | Requests sent to servers, those for headers and the repeated ones included. | io.requests_repeated, io.request_micros |  |
| `io.requests_failed` | counter | count | COUNTERS | sum |  | Requests that ended without their bytes, whether they were repeated or not. | io.requests, io.requests_repeated |  |
| `io.requests_repeated` | counter | count | COUNTERS | sum |  | Requests sent again after an attempt that failed. | io.requests, io.requests_failed |  |
| `io.wait_micros` | counter | microseconds | COUNTERS | sum |  | Wall time the scan spent reading local files. What comes from a server is read by other threads, and io.request_micros times it. | runtime.step_micros, io.bytes_read |  |
| `memory.live_bytes` | gauge | bytes | COUNTERS | max |  | What the engine has allocated, in blocks of 64 KiB and more. The least is not measured: min is the level at the snapshot. | memory.paid_bytes |  |
| `memory.paid_bytes` | gauge | bytes | COUNTERS | max |  | What is reserved under the memory limit: fixed buffers, what the process held before the run, the splits under way and open state. The reader admits a split only if it fits. | memory.wait_micros, memory.resident_bytes |  |
| `memory.resident_bytes` | gauge | bytes | COUNTERS | max |  | Memory of the whole process as the operating system counts it, the Python interpreter included. Its max is the most the process ever had, which can be from before the run. The least is not measured: min is the level at the snapshot. | memory.paid_bytes, process.rss_bytes |  |
| `memory.unreturned_bytes` | gauge | bytes | COUNTERS | last |  | Bytes reserved during the run and not given back at its end. 0 in every completed run; the engine checks itself with it. | memory.paid_bytes |  |
| `memory.wait_micros` | counter | microseconds | COUNTERS | sum |  | Time the reader held back the next split because it did not fit into the memory limit. The reader is the only part of the engine that waits for memory; the threads go on with what was admitted. | memory.waits, memory.paid_bytes, edge.queue_depth |  |
| `memory.waits` | counter | count | COUNTERS | sum |  | How often the reader held back a split for memory. | memory.wait_micros |  |
| `operator.batch_rows` | histogram | rows | COUNTERS | sum |  | Rows of each payload received. | operator.process_micros |  |
| `operator.batches_in` | counter | batches | COUNTERS | sum |  | Number of data payloads received. For the scan a payload is a split. |  |  |
| `operator.batches_out` | counter | batches | COUNTERS | sum |  | Number of data payloads sent to the next stage. |  |  |
| `operator.bytes_in` | counter | bytes | FULL | sum |  | Bytes in memory of the payloads received. | operator.rows_in |  |
| `operator.bytes_out` | counter | bytes | FULL | sum |  | Bytes in memory of the payloads sent to the next stage. | operator.rows_out |  |
| `operator.errors` | counter | count | COUNTERS | sum | exc_type | Number of errors, by the Python exception that the run raises. A run ends at its first one. |  |  |
| `operator.on_advance_calls` | counter | calls | COUNTERS | sum |  | Number of advances the instance was told. Every instance of a stage is told each advance. | run.advances |  |
| `operator.on_advance_micros` | histogram | microseconds | COUNTERS | sum |  | Wall time of one advance: closing the groups whose last split is done, and for a sink making its output visible at the end. | operator.on_advance_calls |  |
| `operator.process_micros` | histogram | microseconds | COUNTERS | sum |  | Wall time of handling one data payload. Reading a local file is not in it. | operator.batch_rows, io.wait_micros |  |
| `operator.rows_in` | counter | rows | COUNTERS | sum |  | Rows of the payloads received. For the scan a row is a cell of the input. For the state stage it is a cell that a filter kept, or an entry of the partial results that the scan folded itself. After that it is a row of a result table or a cell of a result array. | operator.rows_out, output.rows_kept |  |
| `operator.rows_out` | counter | rows | COUNTERS | sum |  | Rows of the payloads sent to the next stage. The sink sends none; output.rows_written counts its rows. | operator.rows_in, output.rows_written |  |
| `output.bytes_written` | counter | bytes | COUNTERS | sum | output | Bytes an output has in its file or files. 0 for a table that is returned to Python. | output.rows_written |  |
| `output.groups_closed` | counter | count | COUNTERS | sum | output | Groups of an output whose state has been turned into a result, counted as output.groups_total counts them. | output.groups_total, state.groups_open |  |
| `output.groups_total` | gauge | count | COUNTERS | last | output | Groups of an output that close at a split known beforehand. State kept per block counts a group once per block. | output.groups_closed |  |
| `output.rows_kept` | counter | rows | COUNTERS | sum | output | Cells of the input that the filter of an output kept. All of them if it has none. | operator.rows_in | rows_kept / rows_in of the scan = selectivity |
| `output.rows_written` | counter | rows | COUNTERS | sum | output | Rows of the table, or cells of the arrays, that the sink of an output took in. | output.bytes_written |  |
| `process.cpu_percent` | gauge | percent | COUNTERS | last |  | psutil.Process.cpu_percent() over the interval since the previous sample, where 100 equals one fully used CPU core. | runtime.cpu_micros |  |
| `process.num_fds` | gauge | count | COUNTERS | last |  | psutil.Process.num_fds(): open file descriptors at the sample (POSIX; omitted elsewhere). |  |  |
| `process.num_threads` | gauge | count | COUNTERS | last |  | psutil.Process.num_threads(): OS threads in this process at the sample. |  |  |
| `process.rss_bytes` | gauge | bytes | COUNTERS | last |  | psutil.Process.memory_info().rss: resident set size of this process at the sample. | memory.resident_bytes |  |
| `run.advances` | counter | count | COUNTERS | sum |  | How often a stage was told that groups are complete. One advance can close several groups. | operator.on_advance_calls, output.groups_closed |  |
| `run.splits_admitted` | counter | count | COUNTERS | sum |  | Splits the reader has paid memory for and started to read. | run.splits_done, memory.wait_micros | splits_admitted - splits_done = splits under way |
| `run.splits_done` | counter | count | COUNTERS | sum |  | Splits that every stage has finished with. | run.splits_total, run.splits_admitted |  |
| `run.splits_total` | gauge | count | COUNTERS | last |  | Splits of the plan: the pieces in which the input is read, known before the first is read. | run.splits_done | splits_done / splits_total = progress |
| `runtime.cpu_micros` | counter | microseconds | COUNTERS | sum |  | CPU time of the same calls that runtime.step_micros times by the wall clock. | runtime.step_micros | step_micros - cpu_micros = time the thread was in a call and had no core, or waited for the operating system |
| `runtime.step_micros` | counter | microseconds | COUNTERS | sum |  | Summed wall time a thread spent in the instance: its payloads and its advances. An instance has at most one thread at a time, so this is at most the wall time of the run. Reading a local file is not in it. | runtime.cpu_micros, io.wait_micros | threads * wall - sum of step_micros - sum of io.wait_micros = time threads had nothing to do |
| `state.bytes` | gauge | bytes | COUNTERS | sum |  | State the instance holds for groups that are open. Only the scan and the state stage hold any. | state.stage_bytes, memory.paid_bytes |  |
| `state.groups_open` | gauge | count | COUNTERS | max |  | Groups with a split admitted whose state has not been turned into a result yet, over all outputs. | state.stage_bytes, output.groups_total |  |
| `state.stage_bytes` | gauge | bytes | COUNTERS | max | operator_id | State that all instances of a stage hold together. Its max is the most at one time, which the maxima of state.bytes do not add up to. | state.bytes, state.groups_open |  |

## Events

| name | tier | fields | meaning |
|---|---|---|---|
| `group.closed` | COUNTERS_PLUS_EVENTS | output, group, key, block, rows, split | The state of a group was turned into a result, because every split up to the one given is done. key has the values of the group; block is there if the state is kept per block. rows is the size of the result, 0 for a group that got no row. |
| `memory.waited` | COUNTERS_PLUS_EVENTS | split, micros | The reader held back a split until it fitted into the memory limit. |
| `operator.error` | COUNTERS | operator_id, op_class, subtask_index, phase, exc_type, message, batch_rows, split | The error that ended the run. phase is plan, open, process, on_advance, read or runtime. batch_rows is the size of the payload at hand and split its rank, if there was one. |
| `output.committed` | COUNTERS | output, name, rows, bytes | An output became visible. output is its place among the outputs of the run. |
| `request.repeated` | COUNTERS_PLUS_EVENTS | object, attempt, reason | A request to a server failed and was sent again. |
| `run.cancelled` | COUNTERS |  | The run ended because of Ctrl-C or another signal whose handler raised. |
| `run.planned` | COUNTERS | splits, groups, bytes, plan_micros | The headers are read and the plan is made: how many splits and groups it has, and at most how many bytes it reads. |
| `split.finished` | FULL | split | Every stage has finished with a split. |
