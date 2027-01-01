# The EKS environment

Terraform for a Kubernetes cluster on AWS that `benchmarks/` runs on, and a Makefile for the cycle of a change to
the engine: build the image, push it, run the tests on it. Each pod of the tests has a machine of its own, and
their input is in S3.

## What it makes

- A network of its own with two public subnets. There is no NAT gateway, which would cost more than a node: a
  node has a public address, and the security group that EKS gives the nodes admits nothing from outside.
- The cluster `nautilus-eks`, whose API server is reached from the internet with AWS credentials.
- Four nodes with 2 vCPUs and 4 GiB each, in one zone, so that every pod of the tests has a node to itself.
- An image repository for the nautilus image, which keeps the 20 newest images.
- A bucket for the inputs and the expected results of the tests, and a role that may read and write that bucket
  and nothing else. Every pod of the namespace `nautilus-tests` gets the role from EKS, so no key is in a
  manifest or a secret.

Every resource has the tag `Project = nautilus-eks`.

## Bring it up

You need OpenTofu, the AWS CLI, kubectl and Docker. `make expected` needs the development
environment of the repository in `.venv`.

```sh
cd infra/eks
cp terraform.tfvars.example terraform.tfvars   # and name the profile of your account in it
make up
make expected
```

`make up` adds the cluster to your kubeconfig under the name `nautilus-eks`. The first `make ship` compiles the
whole engine, which took four minutes here, and the first `make test` copies the input of the tests to the bucket.

## The cycle of a change

```sh
make                                              # ship, then test
make ship                                         # build the image and push it
make test                                         # the tests of benchmarks/
make test ARGS="--tests zone-revenue --runs 1"    # any argument of run.py
make compare                                      # the times of the last test beside those of the one before
```

`make ship` builds the nautilus image and on it the image of the tests, `benchmarks/Dockerfile`, and pushes the
latter under a tag that is the start of its digest. `make test` calls `benchmarks/run.py` with that image and
with the bucket as `--store`: the pods take the image, the tests run, their times are printed, and a new file in
`results/`, named by the time, has what `run.py` printed (`benchmarks/README.md` says how to read it). Every
line of such a file names its image, so the files are the record of which image took how long. `make compare`
puts the two newest side by side and marks the differences that are larger than those between two calls on one
image.

After a change of one line of the engine, `make ship` took 1 minute 20 seconds here, and `make test` of one test
on four pods took 16 seconds, in which the pods also took the new image. What makes such a cycle shorter than
the first:

- The image build keeps what cargo compiled, so a change compiles the crates it touches.
- The input and the expected results stay in the bucket, also when the nodes go.

A change to `benchmarks/jobs/`, which runs in the pods, needs `make ship` too, which then builds only the last
layer of the image. One to `run.py` or `pods.yaml` does not.

## What it costs, and stopping

About $0.47 an hour while the nodes run, in us-east-2 at the prices of December 2026: $0.10 for the control
plane, $0.085 for each of the four nodes, and cents for their disks and addresses. The bucket holds 39 GB and the
repository at most 20 images of 0.14 GB, which together cost about a dollar a month.

```sh
make down      # the nodes go: $0.10 an hour remains. `make up` brings them back in a few minutes.
make destroy   # everything goes, the bucket and the images with it
```

## State

Terraform's state is the file `terraform.tfstate` in this folder, which git ignores, because one person runs
this from one machine. If it is lost, the resources are found in the account by their tag.
