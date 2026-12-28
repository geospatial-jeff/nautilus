# The live dashboard

The native engine has no dashboard: it serves nothing over HTTP.
The live dashboard is part of the Python engine, on the branch `main`.

What answers its question — **where is the time going?** — is the report of a run, `result.telemetry`. A
`nautilus.RecorderRegistry` gives it from another thread while the run is still under way:

- **Hardware** — `report.operator("process")`, with the CPU, memory, threads and network of the process and
  the host.
- **Operators and activity** — `report.summary.per_stage`, with the rows and the busy time of each stage and
  the busy time of its busiest instance.
- **Flow** — `report.edges`, with what went into each stage and the most that waited before it, and
  `report.plan`, the text of `nt.explain`.
- **Errors** — `report.errors`. The exception that `nt.run` raises has its report as `.telemetry`.

Like the dashboard, the report gives measured numbers and stops there. Each field is defined in the
[telemetry reference](telemetry-reference.md).
