# The image that the pods of the cluster tests run: the nautilus image, the programs of the tests and what they import.
# Built from the folder `benchmarks`. It is separate so that the image people deploy has no package that only a test
# needs. The daemons run it too, so that every pod of a run has one engine.
ARG NAUTILUS
FROM ${NAUTILUS}

# For the job of `satellite-images` and the comparison of its result.
RUN pip install --no-cache-dir numpy==2.5.0 zarr==3.5.0

# The folders lie as in the repository, because the programs find each other by it.
WORKDIR /tests
COPY cluster/job.py cluster/trips.py cluster/satellite.py cluster/scenes.json \
  cluster/monthly.py cluster/archive.json cluster/
COPY targets/season/engine_job.py targets/season/job.py targets/season/user_code.py targets/season/compare.py targets/season/
