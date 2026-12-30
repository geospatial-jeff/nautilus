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

`docker compose up --build` runs a job without any input of yours, a benchmark that makes its own, on three containers:
two worker daemons and the one that calls them. It leaves its report in `.compose-out/`.

## Threads and memory

- **Threads follow the container.** The engine starts one per core that the container may use; `--threads` sets another
  number.
- **Memory does not.** Without `--memory` the limit is half of the memory of the *machine*, whatever the container is
  given, and the system kills a container that exceeds its own. So always set `--memory`, about a quarter below what the
  container has. A pipeline that cannot stay inside it is refused before any data is read, with a list of what it
  needs; `nautilus explain jobs:write --memory 3GB` shows that list without a run.

Both hold for a worker daemon as well, which takes the same two options.

## Inputs and outputs

Images and Zarr arrays can stay in a distant store, as long as it serves them over HTTP without signed addresses;
Parquet files must be local. Outputs are local files, so in a container write them to a mounted volume.

An output appears under its name only when it is complete, and nautilus never replaces one that exists. A scheduler can
therefore take the exit code at its word, but has to give each run a new path or remove the old output first.

| Exit code | What a scheduler should do |
|---|---|
| `0` | nothing; the outputs are complete |
| `1` | the engine refused the pipeline or the run failed. Try again only if the message names a cause that passes, such as a server that did not answer or a worker daemon that was lost |
| `2` | nothing helps but a change: the pipeline could not be loaded, an option is wrong, or the cluster secret cannot be used |

A failed run starts again from the beginning. `docker stop` ends a run as Ctrl-C does, without outputs.

## Several machines

A run on several machines has two roles. Both are the same image and the same command:

- **`nautilus worker`** — a daemon, one per machine or container. It listens, and when a run calls it, it reads and
  computes a share of the input on its own threads, inside its own memory limit. Then it waits for the next run; it
  serves one at a time.
- **`nautilus run --daemons <roster>`** — the process that calls them. It plans the run, deals the splits, the pieces in
  which the input is read, among itself and the daemons in proportion to their threads, computes its own share, and
  writes every output. Its report has the rows of all processes: its own as `local`, and those of the first daemon of
  the roster as `worker-0@` and the host that the daemon advertises. In Python the roster is an argument:
  `nt.run(outputs, daemons=[("worker-0", 9000), ("worker-1", 9000)])`.

```bash
# on each machine: a daemon, under the name at which the other daemons reach it
nautilus worker --listen 0.0.0.0:9000 --advertise worker-0 --memory 3GB

# where the outputs are to be written
nautilus run jobs:write --daemons worker-0:9000,worker-1:9000 --memory 3GB
```

`nautilus explain` with the same `--daemons` asks the daemons for their threads and memory and prints the share of each
process, without a run. `nautilus dashboard` with it shows all processes in one page. The
[CLI reference](cli-reference.md#worker) has the options of `nautilus worker`.

What has to be in place:

- **Every process opens the inputs itself, under the same address.** A path must lead to the same files on every
  machine, on a file system that they share or as copies, and an HTTP address must answer all of them. A relative path
  is a file in the working directory of each process. A daemon that finds files of another layout than the calling
  process, such as other names, sizes or row groups, refuses the run before any data is read. Values are not compared:
  a copy with the same layout and other values is not noticed, and its values end in the result. So keep copies the
  same.
- **Only the calling process writes.** The outputs are files on its machine. The daemons send it what they have
  computed, so a result as large as its input passes through that one machine.
- **The calling process dials each daemon** at the address of `--listen`, **and the daemons dial each other** at the
  host of `--advertise`, on a port that the system picks when a daemon starts. So a firewall between the daemons
  cannot open one port for them. Nothing dials the calling process.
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
| `worker 0 closed before accepting Launch` | the daemon has certificates, and the caller has neither certificates nor a secret |

### When something fails

The first error in any process, a daemon that is lost and Ctrl-C in the calling process each end the run in all of
them, and no output appears. An error keeps its kind wherever it happened: a file that a daemon could not read fails the
run with the same message as on one process, with the daemon named in front. Only a daemon that the run cannot have
has an error of its own, `nautilus.cluster.WorkerCrashed` in Python: one that is lost during the run, that does not
answer in time, or that is busy with another run. Nothing is resumed.

The daemons outlive a failed run and serve the next one. A daemon that cannot end its part of a failed run within ten
seconds ends its own process with exit code 1. So start daemons under something that starts them again, as
`restart: unless-stopped` of `docker-compose.yml` and a StatefulSet do. `nautilus worker --healthcheck HOST:PORT` tells
whether a daemon accepts connections, for a container's health check.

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
What a second machine gains has not been measured; [Performance](performance.md#distributed-performance) says how to
measure it.
