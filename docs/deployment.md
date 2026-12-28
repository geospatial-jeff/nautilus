# Deployment

A run is **one process on one machine**. To deploy a pipeline you start the `nautilus` command where the cores and the
data are — on a server, in a container, or as a Kubernetes Job — and it exits when the outputs are complete. The
pipeline you ran locally runs there unchanged. There is no way to spread one run over several machines; to use more
hardware, use a larger machine, or give each part of the work, such as a satellite tile or a year, a run of its own.

## The image

The repo `Dockerfile` builds an image with the compiled engine and the `nautilus` command. It looks for your module in
its working directory, `/app`, so mount the folder with your module there:

```bash
docker build -t nautilus .
docker run --rm --cpus 4 --memory 4g \
  -v "$PWD":/app -v /path/to/data:/data \
  nautilus run jobs:write --memory 3GB --save /data/report.json
```

`docker compose up --build` runs a job without any input of yours, a benchmark that makes its own, and leaves its report
in `.compose-out/`.

## Threads and memory

- **Threads follow the container.** The engine starts one per core that the container may use; `--threads` sets another
  number.
- **Memory does not.** Without `--memory` the limit is half of the memory of the *machine*, whatever the container is
  given, and the system kills a container that exceeds its own. So always set `--memory`, about a quarter below what the
  container has. A pipeline that cannot stay inside it is refused before any data is read, with a list of what it
  needs; `nautilus explain jobs:write --memory 3GB` shows that list without a run.

## Inputs and outputs

Images and Zarr arrays can stay in a distant store, as long as it serves them over HTTP without signed addresses;
Parquet files must be local. Outputs are local files, so in a container write them to a mounted volume.

An output appears under its name only when it is complete, and nautilus never replaces one that exists. A scheduler can
therefore take the exit code at its word, but has to give each run a new path or remove the old output first.

| Exit code | What a scheduler should do |
|---|---|
| `0` | nothing; the outputs are complete |
| `1` | the engine refused the pipeline or the run failed. Try again only if the message names a cause that passes, such as a server that did not answer |
| `2` | nothing helps but a change: the pipeline could not be loaded, or an option is wrong |

A failed run starts again from the beginning. `docker stop` ends a run as Ctrl-C does, without outputs.

## On Kubernetes

`deploy/kubernetes/` is a kustomize setup for exactly this shape: a **Job** with one pod. A Deployment would start the
run again as soon as it ends, and more pods would each do the whole of it.

You supply the image (point the kustomization's `images:` at your registry), then apply the base:

```bash
kubectl apply -k deploy/kubernetes/base
```

The step-by-step — building the image, running your own pipeline, watching it, tuning, and security — is in
[`deploy/kubernetes/README.md`](https://github.com/geospatial-jeff/nautilus/blob/main/deploy/kubernetes/README.md).
