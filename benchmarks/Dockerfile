# The image that the pods of the benchmarks run: the nautilus image, the jobs, and what they import. It is separate so
# that the image people deploy has no package that only a benchmark needs. The daemons run it too, so that every pod of a
# run has one engine.
ARG NAUTILUS
FROM ${NAUTILUS}
RUN pip install --no-cache-dir numpy==2.5.0 zarr==3.5.0
WORKDIR /benchmarks
COPY jobs ./jobs
