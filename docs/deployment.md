# Deployment

The native engine runs in one process on one machine. It has no worker daemons and no coordinator, and
there is no image or Kubernetes setup for it, so there is nothing to deploy: a computation is a Python
script that you start on the machine that should do the work.

It uses all cores of that machine (`threads=` sets another number) and stays inside a memory limit
(`memory=`). Images and arrays can stay in a distant store, as long as it serves them over HTTP; the
results of a run go to local files. The design document, linked from [Concepts](design.md), says
where a second machine would attach; that is not built.

The Python engine, on the branch `main`, runs one graph across many machines. Its guide is in
[`deploy/kubernetes/README.md`](https://github.com/geospatial-jeff/nautilus/blob/main/deploy/kubernetes/README.md).
