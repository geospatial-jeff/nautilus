# Nautilus on Kubernetes

Kustomize manifests for running distributed Nautilus jobs on Kubernetes: a headless `Service` + `StatefulSet` of
long-lived worker daemons, and a coordinator `Job` that partitions work across itself and the workers, commits outputs,
and exits. `base/` ships with a self-contained synthetic benchmark so you can verify the cluster before plugging in
your own pipeline and data.

## Prerequisites

1. **Build and push the image** from the repository root `Dockerfile` matching your cluster node architecture
   (add `--platform linux/amd64` when building on Apple Silicon for x86 nodes):

   ```bash
   docker build -t <acct>.dkr.ecr.<region>.amazonaws.com/nautilus:<tag> .
   docker push  <acct>.dkr.ecr.<region>.amazonaws.com/nautilus:<tag>
   ```

2. **`kubectl`** configured for your cluster.

3. **Create the cluster secret** shared by workers and the coordinator:

   ```bash
   kubectl apply -f deploy/kubernetes/base/namespace.yaml
   kubectl -n nautilus-bench create secret generic nautilus-cluster-secret \
     --from-literal=secret=$(openssl rand -hex 32)
   ```

4. **Node placement:**
   - `overlays/cross-node` places each worker on its own node (requires at least 4 schedulable nodes for the default
     4 replicas).
   - `overlays/intra-node` schedules all workers onto one labeled node:

     ```bash
     kubectl label node <node-name> nautilus.dev/bench-node=intra-node
     ```

   - `base/` applies no placement constraints.

## Smoke test

Point `images:` in `deploy/kubernetes/base/kustomization.yaml` at your pushed image, then apply:

```bash
kubectl apply -k deploy/kubernetes/overlays/cross-node
kubectl -n nautilus-bench rollout status statefulset/nautilus-worker
kubectl -n nautilus-bench logs -f job/nautilus
```

The Job waits until every worker's control port accepts connections, runs the synthetic benchmark, and prints the
telemetry summary.

## Running your own pipeline

Write a `module:function` pipeline target (see the
[CLI reference](https://geospatial-jeff.github.io/nautilus/reference/cli/#target-syntax)) and reference one of
the overlays from your own `kustomization.yaml`, mounting the Python module into `/app` on the Job and any shared
storage into both the Job and workers at the same path:

```yaml
# my-job/kustomization.yaml
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization
namespace: nautilus-bench
resources:
  - ../deploy/kubernetes/overlays/cross-node
configMapGenerator:
  - name: pipeline
    files: [jobs.py]
patches:
  - patch: |
      apiVersion: batch/v1
      kind: Job
      metadata:
        name: nautilus
      spec:
        template:
          spec:
            containers:
              - name: nautilus
                args: ["run", "jobs:write", "--memory", "3GB", "--save", "/data/report.json"]
                volumeMounts:
                  - { name: pipeline, mountPath: /app }
                  - { name: data, mountPath: /data }
            volumes:
              - name: pipeline
                configMap: { name: pipeline }
              - name: data
                persistentVolumeClaim: { claimName: my-data }
  - patch: |
      apiVersion: apps/v1
      kind: StatefulSet
      metadata:
        name: nautilus-worker
      spec:
        template:
          spec:
            containers:
              - name: worker
                volumeMounts:
                  - { name: data, mountPath: /data }
            volumes:
              - name: data
                persistentVolumeClaim: { claimName: my-data }
```

Storage notes:

- **S3 / HTTP inputs and outputs:** No PVC is needed. Attach an IAM role (IRSA or EKS Pod Identity) to the Job and
  worker service accounts, or inject `AWS_*` env vars from a Kubernetes `Secret` (see
  [Storage & credentials](https://geospatial-jeff.github.io/nautilus/formats/#storage-and-credentials)). For `s3://`
  Zarr v3 outputs, workers upload finished chunks directly to S3 in parallel while the Job commits metadata last.
- **Filesystem inputs:** Mount a `ReadWriteMany` PVC at the identical path on both the Job and workers. Local outputs
  are written on the Job pod.
- **Custom Python packages:** Only the Job executes user Python; workers receive compiled JSON plans and need only the
  same Nautilus version. If your pipeline imports extra Python packages, build a thin Job image `FROM` the base
  Nautilus image.
- **Re-running:** Delete the completed Job (`kubectl -n nautilus-bench delete job nautilus`) and remove prior outputs
  before re-applying (Nautilus never overwrites existing outputs). Workers stay running across jobs.

## Tuning

| Setting | Where | Notes |
|---|---|---|
| Worker count | `replicas` on the `StatefulSet` + `NAUTILUS_DAEMONS` in `base/kustomization.yaml` | Splits are partitioned across all pods proportionally to thread count |
| Placement | Overlay (`cross-node` vs `intra-node`) | Separate nodes for real network scaling; single node to isolate network cost |
| Threads | `limits.cpu` per pod | Defaults to 1 thread per whole allocated CPU |
| Memory | `--memory` and `limits.memory` | Defaults to 50% of cgroup limit when unset; set `--memory` ~25% below `limits.memory` for headroom against `OOMKilled` |
| Peer data port | `--data-port` on workers | `0` = ephemeral port; set a fixed port (e.g. `9001`) for `NetworkPolicy` rules |
| Remote cache | `--cache` on workers | Portion of `--memory` retained across runs for S3/HTTP reads (default 12.5%) |
| Smoke test size | `NAUTILUS_BENCH_ROWS` / `NAUTILUS_BENCH_KEYS` in `base/kustomization.yaml` | Increase for longer steady-state runs |

## Security

Workers require `NAUTILUS_CLUSTER_SECRET` whenever listening on non-loopback interfaces. On shared or untrusted
networks, also mount mutual-TLS certificates and set `NAUTILUS_CLUSTER_TLS_CERT`, `NAUTILUS_CLUSTER_TLS_KEY`, and
`NAUTILUS_CLUSTER_TLS_CA` on both the Job and workers (see
[Distributed clusters — Security](https://geospatial-jeff.github.io/nautilus/deploy/cluster/#security)). Keep the worker Service
cluster-internal and restrict pod-to-pod traffic with a `NetworkPolicy` targeting `--listen` and `--data-port`.
