---
name: eks-bench
description: >-
  Build, push, and run Nautilus distributed benchmarks on the EKS cluster (`nautilus-eks`),
  compare results against prior baselines, and manage cluster node lifecycle. Use when the
  user asks to benchmark changes on EKS/Kubernetes, run `infra/eks`, ship a benchmark image,
  or iterate on engine performance across pods.
---

# EKS Benchmark Cycle

Repeatable workflow for validating Nautilus changes locally and benchmarking them across 1–4 pods on `nautilus-eks` (`infra/eks/`).

## Prerequisites & Environment

- **Local Rust toolchain**: `source .moonshot/toolchain/env.sh`
- **Python virtualenv**: `.venv/bin/{python,pytest,maturin,ruff,black,mypy}`
- **AWS / Kubernetes / Docker**: uses AWS profile `nautilus` (`us-east-2`), kubeconfig context `nautilus-eks`, and local Docker Desktop. Commands touching `~/.aws`, `~/.kube`, or `~/.docker` require running outside the sandbox.

## Step 1: Local Gate (Before Building Docker Images)

Always verify locally before spending 2–4 minutes on a `linux/amd64` Docker cross-build:

1. Format, lint, and type-check (sandboxed):
   ```sh
   source .moonshot/toolchain/env.sh && cargo fmt --all --check && cargo clippy --workspace --all-targets --locked -- -D warnings
   .venv/bin/black --check . && .venv/bin/ruff check . && .venv/bin/mypy
   ```
2. Rebuild the local extension and verify benchmark job imports:
   ```sh
   unset CONDA_PREFIX; export PYO3_PYTHON=$PWD/.venv/bin/python UV_OFFLINE=1
   source .moonshot/toolchain/env.sh && .venv/bin/maturin develop --release --locked
   TESTS_STORE=s3://dummy PYTHONPATH=benchmarks .venv/bin/python -c \
     "import importlib, jobs; [importlib.import_module(f'jobs.{m}') for m in set(jobs.TESTS.values())]"
   ```
3. Run tests (loopback socket tests require network access):
   ```sh
   source .moonshot/toolchain/env.sh && cargo test --locked --workspace --exclude nautilus-py
   .venv/bin/pytest -q tests/ --ignore=tests/integration
   ```

## Step 2: Check Cluster & Build Image

Check whether the 4 EKS worker nodes are running:

```sh
kubectl --context nautilus-eks get nodes
```

- **If nodes are scaled to 0 (`No resources found`)**, scale them up in parallel with the Docker build (do not run `make ship` concurrently with `make up` because both read/lock OpenTofu state):
  - Command 1: `make -C infra/eks up`
  - Command 2:
    ```sh
    docker build --platform linux/amd64 --tag nautilus:eks . && \
    docker build --platform linux/amd64 --tag nautilus:eks-tests \
      --build-arg NAUTILUS=nautilus:eks --file benchmarks/Dockerfile benchmarks
    ```
  - Once both finish, verify all 4 nodes are `Ready` and push to ECR:
    ```sh
    kubectl --context nautilus-eks get nodes && make -C infra/eks ship
    ```
- **If 4 nodes are already `Ready`**, run directly:
  ```sh
  make -C infra/eks ship
  ```

`make ship` writes the pushed ECR image URI (tagged by digest) to `infra/eks/.image`.

## Step 3: Run Benchmarks

Choose run scope based on where you are in the loop:

- **Fast iteration** (1–2 target jobs, 1 & 4 pods, 1 run — ~1–2 min):
  ```sh
  make -C infra/eks test ARGS="--tests zone-revenue satellite-images --pods 1 4 --runs 1" RESULTS=results/<label>.jsonl
  ```
- **Full benchmark sweep** (all 13 jobs, 1–4 pods, 3 rounds — ~12–15 min):
  ```sh
  make -C infra/eks test RESULTS=results/<label>.jsonl
  ```

Available jobs: `zone-revenue`, `trip-minutes`, `airport-pickups`, `congestion-surcharge`, `network-traffic`, `zonal-temperature`, `temperature-extremes`, `satellite-images`, `crop-moisture`, `monthly-means`, `provider-zones`, `high-fare-trips`, `ndvi-cog`.

## Step 4: Validate & Compare Results

1. Verify every job passed with zero correctness diffs (`"difference": null` on every line) and inspect the summary:
   ```sh
   python3 benchmarks/compare.py infra/eks/results/<baseline>.jsonl infra/eks/results/<label>.jsonl
   ```
   Or compare the two newest timestamped files with `make -C infra/eks compare`.
2. If any job fails or reports a non-null `difference`, inspect pod logs before retrying:
   ```sh
   kubectl --context nautilus-eks -n nautilus-tests logs deployment/caller --tail=100
   kubectl --context nautilus-eks -n nautilus-tests logs statefulset/daemon --tail=100
   ```

## Step 5: Scale Down When Done

The 4 worker nodes cost ~$0.47/hr while up (S3 inputs and expected results persist when scaled down). After finishing a benchmark batch — unless the user plans immediate follow-up runs — scale nodes back to 0:

```sh
make -C infra/eks down
```
