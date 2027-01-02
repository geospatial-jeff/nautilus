# EKS Benchmark Infrastructure

OpenTofu IaC and a `Makefile` for provisioning a dedicated AWS EKS cluster (`nautilus-eks`) and running both the
Nautilus benchmark suite (`benchmarks/jobs/`) and the open-source baseline comparisons (`benchmarks/baselines/`: Dask +
Xarray + Rasterio, Polars, DuckDB, Zarr v3 + NumPy, and Rasterio + NumPy) on identical hardware.

## What it provisions

- A VPC with two public subnets (no NAT gateway; worker nodes use public IPs with locked-down EKS security groups).
- The EKS cluster `nautilus-eks` (`us-east-2`) with a scalable `c7i-flex.large` node group (default `4` nodes; pass
  `NODES=16` for 16-pod sweeps, or `make down` to scale to `0`). Pod anti-affinity places one worker pod per node
  (`1 CPU`, `2 GiB` limit, `1500 MB` engine memory cap).
- Two ECR repositories (`nautilus-eks` and `nautilus-eks-baselines`), each retaining the 20 most recent images.
- An S3 bucket holding staged benchmark inputs and reference outputs, accessible via EKS Pod Identity from both the
  `nautilus-tests` and `dask-tests` namespaces (no static AWS keys in manifests or secrets).

Every resource carries the tag `Project = nautilus-eks`.

## Prerequisites & first-time setup

Requires [OpenTofu](https://opentofu.org/), the AWS CLI, `kubectl`, Docker, and the repo `.venv` (for `make expected`).

```bash
cd infra/eks
cp terraform.tfvars.example terraform.tfvars   # set your aws_profile
make up NODES=16                               # provision cluster + 16 worker nodes
make expected                                  # generate GeoTIFF reference outputs once
```

`make up` writes the kubeconfig context `nautilus-eks`. Benchmark inputs (NYC FHVHV 2024, ClickBench, ERA5 Zarr v3,
Sentinel-2 GeoTIFFs) are staged into the S3 bucket automatically on the first `make test` run and persist when nodes are
scaled down.

## Running Nautilus benchmarks

```bash
make ship                                                                   # build & push Nautilus image
make test ARGS="--pods 1 4 8 16 --runs 3" RESULTS=results/nautilus.jsonl    # run full suite
make test ARGS="--tests airport-pickups high-fare-trips --pods 1 16"        # run a subset
make compare                                                                # diff two newest runs
```

`make test` automatically scales down `dask-tests` workloads if present so all nodes are free for Nautilus pods. Every
JSONL record includes median runtime, range, correctness diff (`null` on exact match), image digest, and full telemetry.

## Running open-source baselines (Dask, Polars, DuckDB, Zarr+NumPy, Rasterio)

```bash
make ship-baselines                                                         # build & push baselines image

# Single-node standard tools in a 1-CPU / 2-GiB pod (Polars, DuckDB, Zarr+NumPy, Rasterio)
make test-single RESULTS=results/single-node.jsonl
make test-single ARGS="--engines polars duckdb --tests airport-pickups"     # run a subset

# Distributed Dask + Xarray + Rasterio sweep across 1, 4, 8, and 16 worker pods
make test-dask ARGS="--pods 1 4 8 16 --runs 3" RESULTS=results/dask.jsonl
make test-dask ARGS="--tests zone-revenue satellite-s3 --pods 4 16"         # run a subset
```

`make test-dask` and `make test-single` automatically scale down `nautilus-tests` workloads first to avoid node
contention. Every baseline validates its output against the same S3 reference outputs as Nautilus.

## Scaling down & teardown

Scale the node group back to `0` as soon as a benchmark session finishes — the control plane (~$0.10/hr), S3 inputs,
and ECR images remain ready for instant spin-up later:

```bash
make down      # scale worker nodes to 0
make destroy   # delete everything (cluster, S3 bucket, ECR repos, VPC)
```

Local OpenTofu state (`terraform.tfstate`), pushed image tags (`.image`, `.image-baselines`), and raw run logs
(`results/`) are gitignored.
