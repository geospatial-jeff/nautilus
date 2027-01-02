# Docker & Kubernetes

## Docker

The repository [`Dockerfile`](https://github.com/geospatial-jeff/nautilus/blob/main/Dockerfile) builds a self-contained
image with the compiled engine and `nautilus` CLI (working directory `/app`; x86-64 builds target AVX2):

```bash
docker build -t nautilus .
docker run --rm --cpus 4 --memory 4g \
  -v "$PWD":/app -v /path/to/data:/data \
  nautilus run jobs:write --memory 3GB --save /data/report.json
```

### Local Docker Compose cluster

Run a 3-container local cluster (2 workers + 1 coordinator running a synthetic benchmark, telemetry saved to
`.compose-out/`):

```bash
docker compose up --build
```

## Container resource sizing

- **CPUs:** Threads default to allocated container CPUs (`--threads` overrides).
- **Memory:** Defaults to 50% of `min(host RAM, Linux cgroup limit)` (`memory.max` on cgroup v2,
  `memory.limit_in_bytes` on cgroup v1). Setting `--memory` ~25% below the container `limits.memory` gives reliable
  headroom against `OOMKilled`. Validate beforehand with `nautilus explain jobs:write --memory 3GB`.
- **Worker remote cache (`--cache`):** Reserves a slice of a worker's `--memory` (default 12.5%) for S3/HTTP range
  reads retained across runs (`--cache 0` disables).

## Kubernetes

[`deploy/kubernetes/`](https://github.com/geospatial-jeff/nautilus/blob/main/deploy/kubernetes/README.md) provides
Kustomize manifests:

- A headless `Service` + `StatefulSet` (`nautilus-worker`) with stable pod DNS names (`nautilus-worker-0`, ...)
- A coordinator `Job` (`nautilus`) that waits for workers, executes the pipeline, prints telemetry, and exits

### Quick deploy

1. Build and push the image to your registry (add `--platform linux/amd64` when building on Apple Silicon for x86 nodes)
   and update `images:` in `deploy/kubernetes/base/kustomization.yaml`.
2. Create the namespace and cluster secret:

   ```bash
   kubectl apply -f deploy/kubernetes/base/namespace.yaml
   kubectl -n nautilus-bench create secret generic nautilus-cluster-secret \
     --from-literal=secret=$(openssl rand -hex 32)
   ```

3. Apply an overlay:
   - `overlays/cross-node` — anti-affinity placing one worker per node
   - `overlays/intra-node` — schedules all workers onto one labeled node

   ```bash
   kubectl apply -k deploy/kubernetes/overlays/cross-node
   kubectl -n nautilus-bench rollout status statefulset/nautilus-worker
   kubectl -n nautilus-bench logs -f job/nautilus
   ```

### Storage, Python packages, and security on Kubernetes

- **S3 inputs and outputs (recommended):** No PVC required. Attach an IAM role via EKS IRSA or Pod Identity to both the
  Job and worker ServiceAccounts (see [Storage & credentials](../formats/index.md#storage-and-credentials)).
- **Shared filesystem inputs:** Mount a `ReadWriteMany` PVC at the identical path on both the Job and the `StatefulSet`.
- **Custom Python dependencies:** Only the coordinator Job imports your Python pipeline module — workers only need the
  matching Nautilus image.
- **NetworkPolicy:** Restrict worker pod ingress to `--listen` (default `9000`) and a fixed `--data-port` (e.g. `9001`).
  Enable mutual TLS via `NAUTILUS_CLUSTER_TLS_*` on shared clusters (see [Security](cluster.md#security)).

See [`deploy/kubernetes/README.md`](https://github.com/geospatial-jeff/nautilus/blob/main/deploy/kubernetes/README.md)
for Kustomize patch templates and tuning options, and [Benchmarks](../benchmarks.md) for 1–16 pod AWS EKS measurements.
