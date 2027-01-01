# The nautilus image. The container is the `nautilus` command, and it computes on the cores and in the memory that the
# container is given. One image serves both roles of a run on several machines, because a daemon must have the engine
# of the version that calls it: `nautilus run ...` exits with the run, `nautilus worker ...` is a daemon that stays.

# The compiler and cargo, of the version that CI uses, for the machine that builds.
FROM --platform=$BUILDPLATFORM rust:1.101.0-slim-trixie AS rust

# The engine is compiled here, on the base that the image below uses, so that both have the same libc and Python.
# Always by a compiler of the machine that builds: an image for the other architecture is cross-compiled, because its
# own compiler would be emulated, and an emulated build of the engine had not ended after half an hour where this one
# takes a few minutes.
FROM --platform=$BUILDPLATFORM python:3.14-slim AS build
ARG TARGETARCH
ARG BUILDARCH

# The architecture that the image is for, as the compilers name it.
RUN echo "$TARGETARCH" | sed 's/amd64/x86_64/; s/arm64/aarch64/' > /cpu
# zstd, libdeflate, mimalloc and the TLS library are C and are built with the engine, for another architecture by the
# C compiler for it.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && if [ "$TARGETARCH" != "$BUILDARCH" ]; then \
         gnu=$(tr _ - < /cpu)-linux-gnu; \
         apt-get install -y --no-install-recommends "gcc-$gnu" "g++-$gnu"; \
       fi
COPY --from=rust /usr/local/rustup /usr/local/rustup
COPY --from=rust /usr/local/cargo /usr/local/cargo
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH
RUN if [ "$TARGETARCH" != "$BUILDARCH" ]; then rustup target add "$(cat /cpu)-unknown-linux-gnu"; fi

WORKDIR /src
# Only what the wheel build (maturin) reads: the metadata, the README it references, the engine, and the package.
COPY pyproject.toml README.md ./
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY src ./src
# --locked: build what Cargo.lock names, or fail. The two caches keep the crates that were downloaded and what
# cargo compiled from one build to the next on the same machine, so that a change to the engine compiles the crates it
# touches and not all of them. What cargo compiled is kept for each architecture, because one would overwrite the
# other's. The variables tell cargo, and the crates that compile C, what to compile for and with which compiler.
# x86-64-v3 is the processors with AVX2, which servers have had since about 2013. Without it the loops over pixels get
# the vectors of 2003, half as wide. The image does not run on older processors.
RUN --mount=type=cache,id=cargo-registry,target=/usr/local/cargo/registry \
    --mount=type=cache,id=cargo-target-$TARGETARCH,target=/src/target \
    if [ "$TARGETARCH" != "$BUILDARCH" ]; then \
      cpu=$(cat /cpu); target=$cpu-unknown-linux-gnu; name=$(echo "$target" | tr - _); \
      export CARGO_BUILD_TARGET="$target"; \
      export "CARGO_TARGET_$(echo "$name" | tr a-z A-Z)_LINKER=$cpu-linux-gnu-gcc"; \
      export "CC_$name=$cpu-linux-gnu-gcc" "CXX_$name=$cpu-linux-gnu-g++" "AR_$name=$cpu-linux-gnu-ar"; \
    fi; \
    if [ "$TARGETARCH" = amd64 ]; then export RUSTFLAGS="-C target-cpu=x86-64-v3"; fi; \
    MATURIN_PEP517_ARGS="--locked" pip wheel --no-deps --wheel-dir /wheels .


FROM python:3.14-slim

# The `system` extra pulls in psutil so a report has the CPU / memory / fd usage of the process — which tells whether a
# container is running out of room. pyarrow and psutil ship manylinux wheels, so nothing is compiled here.
RUN --mount=type=bind,from=build,source=/wheels,target=/wheels \
    pip install --no-cache-dir "$(ls /wheels/*.whl)[system]"

# `nautilus run module:function` looks for the module in the working directory: mount yours here, or copy it here in an
# image that starts FROM this one.
WORKDIR /app

# What `docker stop` and Kubernetes send. nautilus ends a run on Ctrl-C and removes the unfinished outputs, and a
# daemon stops on it; as the first process of a container it would ignore the usual SIGTERM and be killed after the
# grace period.
STOPSIGNAL SIGINT

ENTRYPOINT ["nautilus"]
