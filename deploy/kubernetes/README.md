# nautilus on Kubernetes

Run a pipeline as a Kubernetes **Job**: one pod, which computes on the cores and in the memory that you give it and
exits when the outputs are complete. `base/` has the Job, set to a benchmark that makes its own input, so you can see
that the image works on your cluster before you bring a pipeline and data.

## Prerequisites

1. **Build and push the image** (repo-root `Dockerfile`), for the kind of processor that the nodes have
   (`--platform linux/amd64` on a Mac with an Apple chip):

   ```
   docker build -t <acct>.dkr.ecr.<region>.amazonaws.com/nautilus:<tag> .
   docker push  <acct>.dkr.ecr.<region>.amazonaws.com/nautilus:<tag>
   ```

2. **`kubectl`** pointed at the cluster.

## Smoke test

```
# point `images:` in deploy/kubernetes/base/kustomization.yaml at your registry first
kubectl apply -k deploy/kubernetes/base
kubectl -n nautilus-bench logs -f job/nautilus
```

The log ends with the summary of the run: rows in and out, the time, the memory it needed and the time per stage.

## Run your own pipeline

A pipeline is a function in a Python file, which the
[CLI reference](https://geospatial-jeff.github.io/nautilus/cli-reference/#the-pipeline-argument) describes. Put it beside
a kustomization that takes the base, mounts the file into the working directory of the image, and mounts a volume for the
data:

```yaml
# my-job/kustomization.yaml
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization
namespace: nautilus-bench
resources:
  - ../deploy/kubernetes/base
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
```

`my-data` is a PersistentVolumeClaim of yours in the same namespace. Outputs are local files, so they must go to a
volume: what a pipeline writes elsewhere is gone with the pod. A pipeline that needs more Python packages needs an image
of its own, which starts `FROM` this one.

To run it again, delete the Job (`kubectl -n nautilus-bench delete job nautilus`) and the outputs. Kubernetes does not
change a Job that exists, and nautilus does not replace an output.

## Watch a run

With `dashboard` in place of `run`, and `--no-linger` so that the Job ends with the run, the pod serves the
[live dashboard](https://geospatial-jeff.github.io/nautilus/dashboard/):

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
| threads | `limits.cpu` | one per whole CPU of the limit; without a limit one per core of the node |
| memory | `--memory` and `limits.memory` | keep `--memory` about a quarter below the limit |
| workload size of the smoke test | `NAUTILUS_BENCH_ROWS` / `_KEYS` | bigger `_ROWS` = longer, steadier run |

Kubernetes kills a pod that exceeds `limits.memory`, and that limit also counts things outside the engine, such as files
that were just written. A pod that ends as `OOMKilled` needs a larger distance between the two. If the engine instead
refuses the pipeline with a list of what it needs, both have to grow.

## Security

A run opens no port and needs no secret. To serve the dashboard to other machines (`--host 0.0.0.0`), put a token into
`NAUTILUS_DASHBOARD_TOKEN` from a Secret; without one the command refuses to start. The token and the report cross the
network unencrypted, so put TLS in front.
