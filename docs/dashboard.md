# The live dashboard

The native engine has no dashboard: it serves nothing over HTTP and shows no figures while a run proceeds.
The live dashboard is part of the Python engine, on the branch `main`.

What answers its question — **where is the time going?** — is the report that `nt.run` returns when the
run is complete:

- **Hardware** — `peak_resident_bytes`, the most memory the process had, and `threads`.
- **Operators and activity** — `stages`, with the `busy_seconds` of each stage and the `busiest_seconds`
  of its busiest instance.
- **Flow** — `nt.explain`, which shows before a run its stages, which of them holds the state of the groups,
  and what the memory will be used for.
- **Errors** — the exception that `nt.run` raises.

Like the dashboard, the report gives measured numbers and stops there. Each field is defined in the
[telemetry reference](telemetry-reference.md).
