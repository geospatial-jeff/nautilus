# Distributed clusters

Nautilus scales from one machine to a pool of `nautilus worker` daemons with zero pipeline code changes.

## How a cluster works

A distributed run consists of:

- **Coordinator:** Your Python process (`nt.run(..., daemons=...)`) or `nautilus run --daemons ...`. It builds the JSON
  plan, distributes splits proportionally to thread count across itself and all workers, merges cross-node state, and
  commits metadata/outputs.
- **Workers:** Long-lived `nautilus worker` processes. Workers do **not** run user Python — they receive the compiled
  JSON plan, read their assigned input splits directly from S3/HTTP/shared storage, fold partial states, and exchange
  only compact partial states or encoded blocks.

```bash
# Start workers (requires shared NAUTILUS_CLUSTER_SECRET on non-loopback interfaces)
export NAUTILUS_CLUSTER_SECRET=$(openssl rand -hex 32)
nautilus worker --listen 0.0.0.0:9000 --advertise worker-0 --data-port 9001 --memory 3GB
nautilus worker --listen 0.0.0.0:9000 --advertise worker-1 --data-port 9001 --memory 3GB

# Run a pipeline from the coordinator
nautilus run jobs:write --daemons worker-0:9000,worker-1:9000 --memory 3GB
```

From Python:

```py
nt.run(
    outputs,
    memory="3GB",
    daemons=["worker-0:9000", "worker-1:9000"],
)
```

For a self-contained local multi-worker example, run `python examples/two_worker.py`.

## Networking and ports

- **Coordinator → workers:** One multiplexed TCP connection per worker on `--listen` carrying control frames, state
  transfers, and 2-hop cache relays. Workers never dial back to the coordinator.
- **Worker ↔ worker:** Workers dial peers only when merging state across nodes, using `--advertise` + `--data-port`.
  Set `--data-port 9001` (instead of `0` ephemeral) whenever firewalls or Kubernetes `NetworkPolicy` rules restrict
  ports.
- **Direct S3 Zarr writes:** For unsharded, block-aligned `s3://` Zarr v3 outputs, every worker uploads its finished
  chunks straight to S3 in parallel while the coordinator commits metadata last. Local, Parquet, and GeoTIFF outputs
  commit on the coordinator.
- **Storage & version parity:** Every node reads its assigned splits directly using the same URI/path and its own
  environment credentials. Coordinator and workers must run the same Nautilus version.

## Authentication and mutual TLS {#security}

Whenever `nautilus worker` binds a non-loopback address, `NAUTILUS_CLUSTER_SECRET` is mandatory on every worker and
coordinator (minimum 16 bytes, or `@/path/to/secret-file`):

```bash
export NAUTILUS_CLUSTER_SECRET=$(openssl rand -hex 32)
```

On shared or untrusted networks, also enable mutual TLS by setting all three PEM paths on every node:

```bash
export NAUTILUS_CLUSTER_TLS_CERT=/etc/nautilus/tls/node.crt
export NAUTILUS_CLUSTER_TLS_KEY=/etc/nautilus/tls/node.key
export NAUTILUS_CLUSTER_TLS_CA=/etc/nautilus/tls/ca.crt
```

Certificate SANs are not checked, so a single cluster CA and leaf certificate can be mounted across all worker pods.
Restart workers after rotating secrets or certificates, and never expose worker ports to the public internet.

## Failure semantics and lifecycle

- **Fail-fast, atomic runs:** Any unrecoverable error, lost worker, or coordinator `SIGINT` cancels the run across all
  nodes and commits no outputs. Failed runs restart from scratch (no mid-run checkpointing).
- **Exceptions & timeouts:** Lost, unreachable, timed-out, or busy workers raise `nautilus.cluster.WorkerCrashed`.
  Initial dial/handshake retries up to 30 s; planning times out at 120 s; vanished hosts are detected within ~30 s.
  Each worker serves one run at a time (a second concurrent run fails immediately).
- **Graceful shutdown:** `nautilus worker` handles `SIGTERM` and `SIGINT` by aborting any active run, flushing
  telemetry, and exiting `0`. If post-failure cleanup stalls past 10 s, the worker exits `1` so Docker/Kubernetes restarts
  it.
- **Health checks:** Use `nautilus worker --healthcheck HOST:PORT` (2 s timeout, exits `0` or `1`) for container
  readiness/liveness probes.
- **Structured logs:** Pass `--log-format json` or set `NAUTILUS_LOG_FORMAT=json` for NDJSON stderr logs (`--log-level`
  or `NAUTILUS_LOG` controls verbosity; workers default to `info`, `run`/`explain` default to `warn`).
