# Performance

No Python code runs between the start of a run and its result, so the compiled engine sets the throughput. There is no way
to run a Python function per row or per batch: one that does nothing held eight threads to about 70,000 batches a
second.

## Reading from a distant store

A process cannot begin before it has the headers of the images that it was dealt, and no run before the calling process
has the footers of all its Parquet files. In a run on several processes each header is read from the store once, by one
process, and the others get it from there; with a `--cache` that is too small for the headers, it is read again for each
that asks. Chunks are read by the process that decodes them. The worker daemons keep what they have read, up to
`--cache`, so a second run of the same job on the same daemons asks the store for less. The calling process reads its
part again, because its cache ends with the run. The metrics `cache.*` of the [telemetry reference](telemetry-reference.md) say how
much came from where.

During the run one request brings the bytes of several neighbouring [blocks](glossary.md). Each block is decoded as
soon as its own bytes are there, while the rest of the request still arrives, so the threads need not wait for its end.

## Distributed performance

[`benchmarks/README.md`](https://github.com/geospatial-jeff/nautilus/blob/main/benchmarks/README.md) has the times of ten
jobs on one to four pods of a Kubernetes cluster on AWS. Each pod has one CPU, and the input is in S3. It also says how to
run them.

## Run the benchmarks

For a benchmark that makes its own input, use the command: `nautilus bench bench-keyed`. It reports the median of
repeated runs with their spread, and [`nautilus bench-check`](cli-reference.md#bench-check) compares all built-in
benchmarks with a recorded baseline.

The [performance changelog](https://github.com/geospatial-jeff/nautilus/blob/main/PERFORMANCE_CHANGELOG.md)
records each optimization and its measured effect.
