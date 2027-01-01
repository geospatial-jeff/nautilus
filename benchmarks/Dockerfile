# The image that the pods of the cluster tests run: the nautilus image, the programs of the tests and what they import.
# Built from the folder `benchmarks`. It is separate so that the image people deploy has no package that only a test
# needs. The daemons run it too, so that every pod of a run has one engine.
ARG NAUTILUS
FROM ${NAUTILUS}

# For the inputs and the comparisons of the tests, and the job of `satellite-images`.
RUN pip install --no-cache-dir numpy==2.5.0 zarr==3.5.0

WORKDIR /tests
COPY *.py archive.json scenes.json ./
