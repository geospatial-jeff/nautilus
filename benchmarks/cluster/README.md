# The cluster tests

Four tests of a run that is divided among the pods of a Kubernetes cluster. Each runs one job, the sum and the
count of `value` by `key` over a folder of Parquet files, on one pod and then divided among two, three and four
pods with one CPU each. A run on N pods has N times the CPUs of a run on one, so the time on one pod divided by N
is what a divided run would take if dividing it cost nothing. Every result is compared with the one that pyarrow
computes from the same files, and a run with another result fails.

The tests differ only in their input:

| Test | Input | What it shows |
|---|---|---|
| `few-keys` | 4.8 billion rows with 1,000 keys in no order | What dividing a run costs by itself. The sums and counts of 1,000 keys are 16 KB, so the pods have almost nothing to send each other, and what a divided run takes beyond its share is the planning that every pod repeats and the start of the run. |
| `many-keys` | 2.9 billion rows with 32,768 keys in no order, every key in every file | Sending and adding up. Every pod has a sum and a count for every key and sends them to one pod, which adds them to its own. |
| `sorted-keys` | 2.8 billion rows with 524,288 keys, which rise along the files | Pods whose keys do not overlap. A pod is dealt row groups that follow each other, so nearly every key is in the rows of one pod only, and the result is right only if the other pods add nothing to it. |
| `uneven-splits` | 5.1 billion rows with 1,000 keys: 4,608 row groups of 1,048,576 rows, then 4,608 of 65,536 | Whether the run is dealt by what there is to read. Nautilus deals row groups, which it calls splits, and each pod should get as many rows as the next. Dealt by the number of splits, two of four pods would get only large ones, 47% of the rows each, and four pods would be about twice as fast as one. |

A fifth test, `satellite-images`, is another job: that of `benchmarks/targets/season/` at its scale S, the largest
NDVI of every pixel in each month and the mean NDVI of every field in each week, from 13 Sentinel-2 scenes of
6,144 x 6,144 pixels. The pods read the images over HTTP from a pod of their own, which waits 25 ms before each
answer as a distant object store would. The calling pod writes both outputs, so what the other pods computed
crosses to it: 232 MB on four pods. The outputs are compared with the reference of that job.

## Run them

You need `kubectl`, Python (`run.py` uses only the standard library), and a cluster that has the nautilus image
on its nodes and room for four pods with one CPU and 2 GiB each. On a kind cluster:

```sh
docker build -t nautilus:tests .
kind load docker-image nautilus:tests --name NAME
python benchmarks/cluster/run.py --context kind-NAME > results.jsonl
```

For another cluster, push the image to a registry that its nodes pull from, and name it with `--image`.

`run.py` makes the namespace `nautilus-tests` with the four pods and the secret that they share. The first time
it also writes the inputs in every pod, 0.7 GB each, which takes under a minute. Then it runs every test on 1, 2,
3 and 4 pods, three times each, which takes about seven minutes; `--tests`, `--pods` and `--runs` choose fewer.

`satellite-images` runs only if `--images` names the folder `s2` with the files of its job, which are not in the
repository; `benchmarks/targets/README.md` says what the folder holds.

```sh
python benchmarks/cluster/run.py --context kind-NAME --images $TARGETS_DATA/s2
```

For it `run.py` also makes the pod `images` and copies 1.2 GB of images to it. In the calling pod it installs
numpy and zarr with pip, which the program of the job and the comparison import, so that pod must reach a package
index. `--tests satellite-images` runs this test alone, in about two minutes.

The pods stay for the next call, and they keep the image they started from. `kubectl delete namespace
nautilus-tests` removes them and their inputs: do that before you run an image that you built again under the
same name.

## Read the results

`run.py` prints a table of the median times to standard error, and to standard output one JSON line for each test
and number of pods. In a line, `seconds` is the median of the runs and `seconds_range` the fastest and the
slowest, `difference` is `null` if every result was the expected one, `image` is the digest of the image that
the pods ran, and `runs` has what `job.py` printed for each run. If a run failed, the line has `failed` with what
that run said, and `seconds` is of the runs that finished. The exit status is 1 if a run failed or a result
differed.

A run has, under `telemetry`, what nautilus recorded of every pod; `facts` in `job.py` says what each number is.
Compare the splits and rows of the pods of one run to see whether the deal was even, and take a pod's
`busy_seconds` and `read_seconds` from `seconds` to see what the run took outside its stages. In `uneven-splits`
on four pods, for example, the pods were dealt 1,227, 1,228, 1,227 and 5,534 splits, and each had between 1,273
and 1,288 million rows.

## Times on a kind cluster

Seconds, the median of three runs, with the time on one pod divided by it in brackets. Measured on 2026-12-30 on a
kind cluster whose nodes are containers in one Docker VM with 6 CPUs, on an Apple M2 Pro that other programs were
using. The pods shared the caches of one machine, and what they sent each other never left it, so these times show
what dividing a run costs the engine and not what a network adds. Every result was the expected one.

| Test | 1 pod | 2 pods | 3 pods | 4 pods |
|---|---|---|---|---|
| `few-keys` | 14.02 | 7.81 (1.80) | 5.09 (2.75) | 3.91 (3.59) |
| `many-keys` | 15.11 | 7.64 (1.98) | 5.16 (2.93) | 3.96 (3.82) |
| `sorted-keys` | 15.86 | 7.74 (2.05) | 5.22 (3.04) | 3.96 (4.01) |
| `uneven-splits` | 14.93 | 8.00 (1.87) | 5.40 (2.76) | 4.17 (3.58) |
| `satellite-images` | 7.06 | 4.34 (1.63) | 3.18 (2.22) | 2.68 (2.63) |

The three runs of a test on one number of pods differed by up to 15%, which is more than any ratio here is above
its number of pods. The first run of `satellite-images` after its images were copied was slower than that: 9.7 s
on one pod, against 7.0 and 7.1 s for the two after it.
