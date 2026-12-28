# The nautilus image. A run is one process on one machine, so there is one role: the container is the `nautilus`
# command, it computes on the cores and in the memory that the container is given, and it exits with the run.

# The engine is compiled here, on the base that the image below uses, so that both have the same libc and Python.
FROM python:3.14-slim AS build

# zstd, libdeflate, mimalloc and the TLS library are C and are built with the engine.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential
# The version that CI uses.
COPY --from=rust:1.101.0-slim-trixie /usr/local/rustup /usr/local/rustup
COPY --from=rust:1.101.0-slim-trixie /usr/local/cargo /usr/local/cargo
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH

WORKDIR /src
# Only what the wheel build (maturin) reads: the metadata, the README it references, the engine, and the package.
COPY pyproject.toml README.md ./
COPY native ./native
COPY src ./src
# --locked: build what native/Cargo.lock names, or fail.
RUN MATURIN_PEP517_ARGS="--locked" pip wheel --no-deps --wheel-dir /wheels .


FROM python:3.14-slim

# The `system` extra pulls in psutil so a report has the CPU / memory / fd usage of the process — which tells whether a
# container is running out of room. pyarrow and psutil ship manylinux wheels, so nothing is compiled here.
RUN --mount=type=bind,from=build,source=/wheels,target=/wheels \
    pip install --no-cache-dir "$(ls /wheels/*.whl)[system]"

# `nautilus run module:function` looks for the module in the working directory: mount yours here, or copy it here in an
# image that starts FROM this one.
WORKDIR /app

# What `docker stop` and Kubernetes send. nautilus ends a run on Ctrl-C and removes the unfinished outputs; as the first
# process of a container it would ignore the usual SIGTERM and be killed after the grace period.
STOPSIGNAL SIGINT

ENTRYPOINT ["nautilus"]
