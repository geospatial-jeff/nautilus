# nautilus on Kubernetes

Run a pipeline on several pods: a **StatefulSet** of worker daemons, which stay, and a **Job**, whose pod calls them,
divides the run among itself and them, writes the outputs and exits. Every pod computes on the cores and in the memory
that you give it. `base/` has both, set to a benchmark that makes its own input, so you can see that the image works on
your cluster before you bring a pipeline and data.

## Prerequisites

1. **Build and push the image** (repo-root `Dockerfile`; one image runs the daemons and the Job), for the kind of
   processor that the nodes have (`--platform linux/amd64` on a Mac with an Apple chip):

   ```
   docker build -t <acct>.dkr.ecr.<region>.amazonaws.com/nautilus:<tag> .
   docker push  <acct>.dkr.ecr.<region>.amazonaws.com/nautilus:<tag>
   ```

2. **`kubectl`** pointed at the cluster.

3. **The cluster secret**, which the daemons and the Job prove to each other on every connection:

   ```
   kubectl apply -f deploy/kubernetes/base/namespace.yaml
   kubectl -n nautilus-bench create secret generic nautilus-cluster-secret \
     --from-literal=secret=$(openssl rand -hex 32)
   ```

4. **Nodes.** The overlays say where the daemons run. `overlays/cross-node` puts each on a node of its own, and needs
   as many schedulable nodes as there are daemons (4). `overlays/intra-node` puts all on one node, which must fit them
   and which you label first:

   ```
   kubectl label node <node-name> nautilus.dev/bench-node=intra-node
   ```

   `base/` without an overlay leaves the placement to the scheduler.

## Smoke test

```
# point `images:` in deploy/kubernetes/base/kustomization.yaml at your registry first
kubectl apply -k deploy/kubernetes/overlays/cross-node
kubectl -n nautilus-bench rollout status statefulset/nautilus-worker
kubectl -n nautilus-bench logs -f job/nautilus
```

The pod of the Job waits until every daemon accepts connections, and then starts the run; until then `logs` says that
the container is waiting. The log ends with the summary of the run: rows in and out, the time, the memory it needed
and the time per stage.

Every process of a run opens the input itself, so all pods must find it under the same address. The smoke test needs no
shared volume for that: its input is the same wherever it is made, and each pod writes a copy of its own before it
starts.

## Run your own pipeline

A pipeline is a function in a Python file, which the
[CLI reference](https://geospatial-jeff.github.io/nautilus/cli-reference/#the-pipeline-argument) describes. Put it beside
a kustomization that takes an overlay, mounts the file into the working directory of the Job's image, and mounts a
volume for the data in the Job and in the daemons, at the same path:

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

`my-data` is a PersistentVolumeClaim of yours in the same namespace, of a kind that pods on several nodes can mount
together (`ReadWriteMany`). The daemons only read from it, and need it only for inputs that are files: images and Zarr
arrays that every pod reaches over HTTP need no volume there, and neither do Parquet files in an S3 bucket. For a
bucket at AWS, give the service account of the Job and of the daemons a role that may read it, and no key is stored
anywhere. For another store, give both its `AWS_` variables from a Secret, as both get `NAUTILUS_CLUSTER_SECRET`. The
[deployment guide](https://geospatial-jeff.github.io/nautilus/deployment/#inputs-and-outputs) has the variables and
the order in which a process looks for credentials.
Outputs are files that the pod of the Job writes, so they must go to a volume: what a pipeline writes elsewhere is gone
with the pod.

Only the Job runs your Python. The daemons are sent the plan and need neither your file nor the packages it imports,
but they must have the same version of nautilus as the Job. A pipeline that needs more Python packages needs an image
of its own for the Job, which starts `FROM` this one. The daemons still write the input of the smoke test when they
start, which takes a few seconds and nothing reads.

To run it again, delete the Job (`kubectl -n nautilus-bench delete job nautilus`) and the outputs, and apply again.
Kubernetes does not change a Job that exists, and nautilus does not replace an output. The daemons stay, and serve one
run at a time.

A run fails as a whole when a daemon is lost, and the Job is not tried again: a new run starts from the beginning.
A daemon that cannot end its part of a failed run ends its own process, and Kubernetes starts its container again.

## Watch a run

With `dashboard` in place of `run`, and `--no-linger` so that the Job ends with the run, the pod of the Job serves the
[live dashboard](https://geospatial-jeff.github.io/nautilus/dashboard/) for all pods of the run:

```yaml
args: ["dashboard", "jobs:write", "--memory", "3GB", "--no-linger"]
```

```
kubectl -n nautilus-bench port-forward job/nautilus 8787
```

The page is then at <http://127.0.0.1:8787/>. The server listens only inside the pod, and `port-forward` reaches it there,
so it needs no Service and no token.

## Tuning

| knob | where | note |
|---|---|---|
| daemons | `replicas` of the StatefulSet, and `NAUTILUS_DAEMONS` in `base/kustomization.yaml`, which names them | the Job deals each pod a share of the input in proportion to its threads |
| placement | the overlay | `cross-node` uses the cores of several nodes; `intra-node` shows what a run costs without the network between them |
| threads | `limits.cpu` of each pod | one per whole CPU of the limit; without a limit one per core of the node |
| memory | `--memory` and `limits.memory` of each pod | keep `--memory` about a quarter below the limit |
| cache | `--cache` of the daemons | the part of `--memory` in which a daemon keeps what it has read from a bucket or over HTTP, mostly for later runs. The pods find each other by the names in `NAUTILUS_DAEMONS`; nothing else has to be set |
| spill | `--spill` and the volume `spill` of each pod | disk for a `group_by` with more different integers than fit into `--memory`. A pod that exceeds the `sizeLimit` is evicted, so set it to a few times the size of the largest result |
| workload size of the smoke test | `NAUTILUS_BENCH_ROWS` / `_KEYS` in `base/kustomization.yaml` | bigger `_ROWS` = longer, steadier run |

Kubernetes kills a pod that exceeds `limits.memory`, and that limit also counts things outside the engine, such as files
that were just written. A pod that ends as `OOMKilled` needs a larger distance between the two. If the engine instead
refuses the pipeline with a list of what it needs, both have to grow; if a daemon refused, the message names it.

## Security

A daemon reads whatever files the plan of a caller names, so it answers only a caller that knows the cluster secret,
and since it listens on all interfaces of its pod, it refuses to start without one. The secret does not hide what is
sent. On a network that others can read, give the daemons and the Job a certificate as well: mount the files and name
them in `NAUTILUS_CLUSTER_TLS_CERT`, `_KEY` and `_CA`, which the
[CLI reference](https://geospatial-jeff.github.io/nautilus/cli-reference/#worker-daemons) describes. Give the daemons no
Service that is reachable from outside the cluster.

To serve the dashboard to other machines (`--host 0.0.0.0`), put a token into `NAUTILUS_DASHBOARD_TOKEN` from a Secret;
without one the command refuses to start. The token and the report cross the network unencrypted, so put TLS in front.
