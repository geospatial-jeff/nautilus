# The EKS environment

Terraform for a Kubernetes cluster on AWS that the cluster tests of `benchmarks/cluster/` run on, and a Makefile
for the cycle of a change to the engine: build the image, push it, run the tests on it. Each pod of the tests has a
machine of its own, and their input is in S3.

## What it makes

- A network of its own with two public subnets. There is no NAT gateway, which would cost more than a node: a
  node has a public address, and the security group that EKS gives the nodes admits nothing from outside.
- The cluster `nautilus-eks`, whose API server is reached from the internet with AWS credentials.
- Six nodes with 2 vCPUs and 4 GiB each, in one zone, so that every pod of the tests has a node to itself.
- A seventh node with Prometheus, which records what no process of a run can count itself: see "What the cluster
  records".
- An image repository for the nautilus image, which keeps the 20 newest images.
- A bucket for the inputs of the tests, and a role that may read and write that bucket and nothing else. Every
  pod of the namespace `nautilus-tests` gets the role from EKS, so no key is in a manifest or a secret.

Every resource has the tag `Project = nautilus-eks`. `variables.tf` has the reasons for the sizes and what to
change.

## Bring it up

You need OpenTofu or Terraform 1.5 or newer (`make TF=terraform` for the latter), the AWS CLI, kubectl and
Docker. Terraform installs the Helm chart of Prometheus itself, so no `helm` is needed. `make expected` needs the
development environment of the repository in `.venv`.

```sh
cd infra/eks
cp terraform.tfvars.example terraform.tfvars   # and name the profile of your account in it
make up
make expected
```

`make up` adds the cluster to your kubeconfig under the name `nautilus-eks`. The first `make ship` compiles the
whole engine, which took four minutes here, and the first `make test` copies the input of the tests to the bucket,
which took three.

## The cycle of a change

```sh
make                                              # ship, then test
make ship                                         # build the image and push it
make test                                         # the tests of benchmarks/cluster/
make test ARGS="--tests zone-revenue --runs 1"    # any argument of run.py
make compare                                      # the times of the last test beside those of the one before
```

`make ship` builds the nautilus image and on it the image of the tests, `benchmarks/cluster/Dockerfile`, for the
architecture of the nodes, and pushes the latter under a tag that is the start of
its digest. `make test` calls `benchmarks/cluster/run.py` with that image and with the bucket as `--store`: the
pods take the image, the tests run, the table of times is printed, and a new file in `results/`, named by the
time, has what `run.py` printed (`benchmarks/cluster/README.md` says how to read it). Every line of such a file
names its image, so the files are the record of which image took how long. `make compare` puts two of them side
by side and marks the differences that are larger than those between two calls on one image;
`BEFORE=` and `AFTER=` name other files than the two newest.

After a change of one line of the engine, `make ship` took 1 minute 20 seconds here, and `make test` of one test
on four pods took 16 seconds, in which the pods also took the new image. The four tests on trip records and
`satellite-images` on 1 to 4 pods, three times each, took 9 minutes. What makes such a cycle shorter than the first:

- The image build keeps what cargo compiled, so a change compiles the crates it touches.
- The input and the expected results stay in the bucket, also when the nodes go.

A change to a program that runs in the pods, such as `benchmarks/cluster/job.py`, needs `make ship` too, which then
builds only the last layer of the image. One to `run.py` or `pods.yaml` does not.

## What the cluster records

What a pod did in a run is in the line that `run.py` prints for it: what nautilus recorded in that pod, when the
steps of the run ended, and what the pod's sockets counted (`benchmarks/cluster/README.md`). Prometheus has what
no process of a run can count, because it happens in another pod or on the node:

```sh
make query Q='sum by (type) (coredns_dns_requests_total)'      # names that the name server of the cluster was asked
make query Q='sum by (rcode) (coredns_dns_responses_total)'    # and what it answered
make query Q='node_ethtool_linklocal_allowance_exceeded'       # packets that AWS dropped on a node, by allowance:
make query Q='{__name__=~"node_ethtool_.*allowance_exceeded"}' #   bytes, packets, connections, link-local services
make query Q='node_nf_conntrack_stat_insert_failed'            # connections that a node failed to track
```

Each is a count since its pod or node started, so ask before and after a run and take the difference: a run on
four pods asked the name server for 2,400 names before the connections of a process shared their lookups. A
sample is taken every 30 seconds, so wait that long after the run. Prometheus also has, for every container, its
CPU time, its memory and the seconds it was held back at its CPU limit; a test takes seconds, so these say
little about one run and more about a series.

Prometheus runs on a node of its own, which no pod of the tests may use. What runs beside a pod of the tests is
its node-exporter, which reads the counters of the machine. It keeps ten days on the disk of its node, so what
it recorded goes with `make down`. `monitoring.tf` names the chart and its version, and
`monitoring/prometheus.yaml` has its settings with the reason for each.

## What it costs, and stopping

About $0.76 an hour while the nodes run, in us-east-2 at the prices of December 2026: $0.10 for the control
plane, $0.085 for each of the six nodes, $0.096 for the node of Prometheus, and cents for their disks
and addresses. The bucket holds 11 GB and the repository at most 20 images of 0.14 GB, which together cost under
a dollar a month.

```sh
make down      # the nodes go: $0.10 an hour remains. `make up` brings them back in a few minutes.
make destroy   # everything goes, the bucket and the images with it
```

## Other machines

The nodes are `c7i-flex.large`, which is x86. An ARM Mac builds the image for them by cross-compiling the engine
(`Dockerfile`), which is as fast as a build for itself; only the last step, which installs the wheel, is
emulated. An AWS account on the free plan may launch no ARM type with more than 2 GiB. With another account, set
`instance_type` and `architecture` in `terraform.tfvars`, for example `c7g.large` and `arm64`: the nodes of the
new type start before the old ones go.

## State

Terraform's state is the file `terraform.tfstate` in this folder, which git ignores, because one person runs
this from one machine. If it is lost, the resources are found in the account by their tag.
