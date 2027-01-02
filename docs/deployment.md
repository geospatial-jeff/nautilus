# Deployment

A run is **one process** unless you say otherwise. To deploy a pipeline you start the `nautilus` command where the cores
and the data are — on a server, in a container, or as a Kubernetes Job — and it exits when the outputs are complete. The
pipeline you ran locally runs there unchanged. To use the cores of **several machines**, start a worker daemon on each
and name the daemons to the run, which then divides the reading among itself and them;
[Several machines](#several-machines) says how.

## The image

The repo `Dockerfile` builds an image with the compiled engine and the `nautilus` command. It looks for your module in
its working directory, `/app`, so mount the folder with your module there:

```bash
docker build -t nautilus .
docker run --rm --cpus 4 --memory 4g \
  -v "$PWD":/app -v /path/to/data:/data \
  nautilus run jobs:write --memory 3GB --save /data/report.json
```

On Intel and AMD the image needs a processor with AVX2, which servers have had since about 2013. On an older one the
engine ends with an illegal instruction.

`docker compose up --build` runs a job without any input of yours, a benchmark that makes its own, on three containers:
two worker daemons and the one that calls them. It leaves its report in `.compose-out/`.

## Threads and memory

- **Threads follow the container.** The engine starts one per core that the container may use; `--threads` sets another
  number.
- **Memory follows the container too.** On Linux, without `--memory` the default limit is half of the smaller of host
  RAM and the container's cgroup v2 (`memory.max`) or cgroup v1 (`memory.limit_in_bytes`) limit. Setting `--memory`
  explicitly (about a quarter below the container limit) is still recommended for predictable headroom. A pipeline that
  cannot stay inside it is refused before any data is read, with a list of what it needs;
  `nautilus explain jobs:write --memory 3GB` shows that list without a run.

Both hold for a worker daemon as well, which takes the same two options. It has a third, `--cache`: how much of its
`--memory` keeps what was read from distant stores, an eighth if you do not set it. Each daemon
keeps what it has read itself, so together they hold as many times that as there are daemons. The more it is, the less
is left to compute with.

## Inputs and outputs

Every input and output can be in an S3 bucket, under addresses such as `s3://bucket/folder`, or on the local
filesystem. Images and Zarr arrays can also be read from any other store that serves them over HTTP without signed
addresses. For `s3://` Zarr outputs in a multi-process run, every worker writes its finished chunks directly to the
bucket and the calling process commits the Zarr metadata last; local outputs are written on the calling machine.

Writing to S3 requires `s3:ListBucket`, `s3:GetObject`, `s3:PutObject`, and `s3:AbortMultipartUpload` (and optionally
`s3:DeleteObject` to remove the `.nautilus-writing` marker after Zarr commit and to clean up partial prefixes from
aborted or killed Zarr runs).

How a bucket is reached is not in its address. Each process takes it from its own environment, in the variables that
the AWS tools use:

| Variable | What it says |
|---|---|
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | The credentials. Temporary ones also need `AWS_SESSION_TOKEN`. |
| `AWS_ENDPOINT_URL` | The address of a store that is not Amazon S3, such as `http://minio:9000` for MinIO. |
| `AWS_REGION` | The region of the bucket. Without it, `us-east-1`. |
| `AWS_SKIP_SIGNATURE=true` | That the bucket is public: requests are sent without credentials. |

Without `AWS_SKIP_SIGNATURE`, a process takes the first credentials it finds, in this order:

1. The keys in `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`.
2. The role in `AWS_ROLE_ARN`, with the token in the file that `AWS_WEB_IDENTITY_TOKEN_FILE` names. A pod on EKS has
   both if its service account is given a role through the cluster's OIDC provider.
3. The role of a task on ECS, at the address in `AWS_CONTAINER_CREDENTIALS_RELATIVE_URI`.
4. The role of a pod with EKS Pod Identity, at the address in `AWS_CONTAINER_CREDENTIALS_FULL_URI`, with the token
   in the file that `AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE` names.
5. The role of the machine (EC2 IMDS), which only a machine at AWS has. Elsewhere that lookup is bounded by a 10 s
   read timeout and capped retries so a missing role fails promptly rather than stalling.

A pod at AWS therefore needs no key: give it a role, which sets the variables of 2 or 4 for you. If keys are set as
well, the keys are used. A process asks for the credentials of a role when it first reads from a bucket, keeps them
for its later runs, and asks again when they have less than five minutes left.

Every request also follows the variables that most HTTP programs read:

| Variable | What it says |
|---|---|
| `HTTPS_PROXY`, `HTTP_PROXY`, `ALL_PROXY` | A proxy for the addresses that start with `https://`, with `http://`, or for both. |
| `NO_PROXY` | The hosts that are reached without the proxy. The credentials of 3, 4 and 5 are asked for at `http://` addresses, so with a proxy for those name them here: `169.254.170.2`, `169.254.170.23` and `169.254.169.254`. Otherwise the proxy is sent the request, and with 4 the token of the pod in it. |
| `SSL_CERT_FILE`, `SSL_CERT_DIR` | The certificates that a server's certificate is checked against, in place of those of the system. |

A process reads all of these when it first reaches a server or a bucket. A run that starts after one of them has
changed is given a new connection that follows the new value.

An output appears under its name only when it is complete, and nautilus never replaces one that exists. A scheduler can
therefore take the exit code at its word, but has to give each run a new path or remove the old output first.

| Exit code | What a scheduler should do |
|---|---|
| `0` | nothing; the outputs are complete |
| `1` | pipeline loading error, invalid option or cluster secret, refused plan, or failed run. Try again only if the message names a transient cause, such as a server that did not answer or a worker daemon that was lost |
| `2` | CLI argument syntax error; fix the command before retrying |

A failed run starts again from the beginning. `docker stop` ends a run as Ctrl-C does, without outputs.

## Several machines

A run on several machines has two roles. Both are the same image and the same command:

- **`nautilus worker`** — a daemon, one per machine or container. It listens, and when a run calls it, it reads and
  computes a share of the input on its own threads, inside its own memory limit. Then it waits for the next run; it
  serves one at a time.
- **`nautilus run --daemons <roster>`** — the process that calls them. It divides the input into parts,
  deals them among itself and the daemons in proportion to their threads, computes its own share, commits outputs, and
  writes local, Parquet, and GeoTIFF outputs (while `s3://` Zarr chunks are written directly by every worker). Its
  report has the rows of all processes: its own as `local`, and those of the first daemon of
  the roster as `worker-0@` and the host that the daemon advertises. In Python the roster is an argument:
  `nt.run(outputs, daemons=[("worker-0", 9000), ("worker-1", 9000)])`.

```bash
# on each machine: a daemon, under the name at which the other daemons reach it
nautilus worker --listen 0.0.0.0:9000 --advertise worker-0 --memory 3GB

# where the outputs are to be written
nautilus run jobs:write --daemons worker-0:9000,worker-1:9000 --memory 3GB
```

`nautilus explain` with the same `--daemons` asks the daemons for their threads and memory and prints the share of each
process, without a run. The
[CLI reference](cli-reference.md#worker) has the options of `nautilus worker`.

What has to be in place:

- **Every process opens its inputs itself, under the same address.** A path must lead to the same files on every
  machine, on a file system that they share or as copies, and an HTTP address or a bucket must answer all of them. A
  daemon needs the variables of a bucket in its own environment, because the plan it is sent holds only the address.
  A relative path is a file in the working directory of each process. A daemon that finds files of another layout
  than the calling process, such as other names, sizes or row groups, refuses the run before any data is read, and
  mid-run modifications are detected via store `ETag` (falling back to `Last-Modified`/`Content-Length` on unversioned
  HTTP servers) and per-process local `(size, mtime)` fingerprints. Values
  are not compared: a copy with the same layout and other values is not noticed, and its values end in the result. So
  keep copies the same.
- **Direct S3 Zarr writes vs. calling-process outputs.** For `s3://` Zarr outputs, every worker writes its finished
  chunks directly to the bucket and sends only a receipt to the calling process, which commits the Zarr metadata last.
  Local outputs, Parquet files, and GeoTIFFs are written by the calling process, so their encoded parts cross to that
  machine.
- **The calling process dials each daemon** once at the address of `--listen` (multiplexing cache and run traffic on
  one connection), **and daemons dial only the peer daemons they exchange merger state with** at the host of
  `--advertise` and the port of `--data-port` (or an ephemeral port if `--data-port` is omitted or `0`). Setting
  `--data-port` allows firewalls and Kubernetes `NetworkPolicy` rules to open a single fixed peer port. A name in the
  roster or in `--advertise` is looked up every time a process tries to connect, in every run. An address is not looked
  up. Nothing dials the calling process.
- **Graceful shutdown and structured logs.** `nautilus worker` handles `SIGTERM` the same as `SIGINT`: it notifies any
  active run, flushes final telemetry figures, and exits with status `0`. Lifecycle logs (startup, run start/finish,
  refusals, object-store throttling/retries, and shutdown) are written to `stderr` (`info` by default on `worker`,
  `warn` on `run`); set `NAUTILUS_LOG_FORMAT=json` (or `--log-format json`) for structured JSON logs in Kubernetes log
  collectors.
- **Threads and memory belong to a process.** `--threads` and `--memory` of `run` are those of the calling process, and
  each daemon has the ones that `nautilus worker` was given. A daemon whose limit is too small for its share refuses
  the run, with the list of what it needs.
- **All processes have the same version of nautilus.** A daemon of another version refuses the call.

### Secret and encryption

A daemon reads whatever file the plan of a caller names. So it listens to other machines only if it has a secret,
`NAUTILUS_CLUSTER_SECRET`, and answers only a caller that proves to know the same one; without a secret it refuses to
start, unless it listens on the local machine alone. Set the same value on every machine, also where `run` is called:

```bash
export NAUTILUS_CLUSTER_SECRET=$(openssl rand -hex 32)
```

The secret is never sent, but it does not hide the data that is. On a network that others can read, give every process
a certificate as well, with `NAUTILUS_CLUSTER_TLS_CERT`, `NAUTILUS_CLUSTER_TLS_KEY` and `NAUTILUS_CLUSTER_TLS_CA`: both
ends of a connection then show a certificate that the CA has signed, and the connection is encrypted. The name in a
certificate is not checked, so one certificate can serve all machines, and the CA should sign nothing else. The
[CLI reference](cli-reference.md#worker-daemons) has the form of each variable. Whatever is set, do not make the port of
a daemon reachable from the internet.

A caller whose secret or certificates do not fit those of a daemon is refused before any data is read. Neither side can
tell what the other one lacks, so the message names the daemon and not the cause:

| The caller is told | What differs |
|---|---|
| `HOST:PORT: the other side expects the handshake of the cluster secret, and this side has none` | the daemon has a secret and the caller has none |
| `HOST:PORT: peer closed during the handshake` | the two secrets are not the same |
| `HOST:PORT: handshake did not complete: timed out`, after ten seconds | the caller has a secret and the daemon has none; or the daemon has certificates and the caller has none |
| `TLS with HOST:PORT:` and what TLS found | the caller has certificates and the daemon has none; or the certificates are not signed by the same CA |
| `worker 0 at HOST:PORT:` and how the connection ended, as [below](#when-something-fails) | the daemon has certificates, and the caller has neither certificates nor a secret |

### When something fails

The first error in any process, a daemon that is lost and Ctrl-C in the calling process each end the run in all of
them, and no output appears. An error keeps its kind wherever it happened: a file that a daemon could not read fails the
run with the same message as on one process, with the daemon named in front. Only a daemon that the run cannot have
has an error of its own, `nautilus.cluster.WorkerCrashed` in Python: one that is lost during the run, that does not
answer in time, or that is busy with another run. Nothing is resumed.

What the calling process is told about a daemon depends on when the daemon failed, and so does how long that takes.
`worker N` is the place of the daemon in the roster, counted from 0:

| What happened | The calling process is told | After |
|---|---|---|
| Nothing accepts at the address of a daemon | `daemon at HOST:PORT never accepted within 30s:` and why the last attempt failed, as an `OSError` | 30 seconds, in which the daemon is dialed again and again |
| A daemon accepts and does not answer | `worker N at HOST:PORT did not answer within 30s` | 30 seconds |
| A daemon is busy with another run | `worker N at HOST:PORT: this daemon takes part in another run, and in one at a time` | at once: nothing waits for the daemon or tries again |
| The connection to a daemon ends before the daemon is ready | `worker-N@HOST:` and how it ended: `HOST:PORT closed the connection`, or `the connection to HOST:PORT broke:` and why | at once if the daemon was stopped or its process died; about 30 seconds if its machine vanished |
| A daemon is not ready for its part | `worker-N@HOST did not answer within 120s` | 120 seconds after the calling process has planned, or after another daemon was ready |
| A file in a store is replaced during the run | the address, and `the object was replaced while it was read` | at once |
| A daemon is stopped during the run | `worker-N@HOST: the daemon was stopped` | at once |
| A daemon is lost during the run | `worker-N@HOST is gone: worker N control connection closed before reporting Done`, and in brackets why the connection broke, if it did. Another daemon that noticed first says so with its own name in front | at once if its process died; about 30 seconds if its machine vanished, or if the process is stopped as a whole, as by `docker pause` |
| A daemon is lost after the outputs are complete | nothing: the run has its result, and its report lacks the last figures of that daemon | the call returns when that connection has ended, at most 15 seconds after the outputs were complete |

After a failure the calling process waits up to two seconds for the other daemons to end their parts and up to five
for its connections to close, and then returns.

The daemons outlive a failed run and serve the next one. A daemon that cannot end its part of a failed run within ten
seconds ends its own process with exit code 1. So start daemons under something that starts them again, as
`restart: unless-stopped` of `docker-compose.yml` and a StatefulSet do. `nautilus worker --healthcheck HOST:PORT` tells
whether a daemon accepts connections, for a container's health check. A daemon that comes back under another address
is found by the next run, which looks a name up again every time it tries to connect.

When a calling process dies, the system closes its connections, and its daemons end their parts at once. Nothing
closes them when its machine vanishes, or when the process is stopped as a whole for more than 30 seconds: each daemon
then ends its part when it has heard nothing for 30 seconds, and refuses other callers as busy until then.

A daemon cannot finish its run before it stops ([`nautilus worker`](cli-reference.md#worker)), so replace daemons, as
for a new image, while no run is under way.

A daemon reads the secret and the certificate files once, when it starts, and the calling process reads them for every
run. So start the daemons again after the certificates are renewed: a daemon that still shows an expired one fails
every run with `TLS with HOST:PORT:`. After a change of the secret, start every daemon again.

## On Kubernetes

`deploy/kubernetes/` is a kustomize setup for exactly this shape: a headless **Service** and a **StatefulSet** of
daemons, so that each pod has a fixed name that the roster can list before the pods exist, and a **Job** whose pod calls
them. A Deployment in place of the Job would start the run again as soon as it ends. Only the port at which the Job
dials needs the Service; the daemons reach each other from pod to pod.

On which nodes the daemons run is the scheduler's decision, not a change of the pipeline. The overlays make it:
`cross-node` puts each daemon on a node of its own, and `intra-node` all on one.

You supply the image (point the kustomization's `images:` at your registry) and the cluster secret, then apply an
overlay:

```bash
kubectl apply -k deploy/kubernetes/overlays/cross-node
```

The step-by-step — building the image, creating the secret, running your own pipeline, watching it, tuning, and
security — is in
[`deploy/kubernetes/README.md`](https://github.com/geospatial-jeff/nautilus/blob/main/deploy/kubernetes/README.md).
[Performance](performance.md#distributed-performance) says where the times of such runs are and how to measure them.
