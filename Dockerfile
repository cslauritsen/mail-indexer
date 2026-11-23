# syntax=docker/dockerfile:1

# Builds an x86_64 (amd64) Linux binary that runs on Ubuntu 22.04 (glibc 2.35).
#
# The build stages run on the *host's* native architecture ($BUILDPLATFORM), so
# on Apple Silicon nothing runs under emulation: Rust cross-compiles to
# x86_64-unknown-linux-gnu with a gcc cross toolchain linked against Ubuntu
# 22.04's glibc. On an amd64 host the same Dockerfile compiles natively.

FROM --platform=$BUILDPLATFORM rust:1-bullseye AS rust-toolchain

FROM --platform=$BUILDPLATFORM ubuntu:22.04 AS build-base

ENV DEBIAN_FRONTEND=noninteractive
ENV CARGO_HOME=/usr/local/cargo
ENV RUSTUP_HOME=/usr/local/rustup
ENV PATH="/usr/local/cargo/bin:${PATH}"

ENV RUST_TARGET=x86_64-unknown-linux-gnu
# The cc crate (sqlite, sqlite-vec, ring) and cargo pick the C compiler and
# linker for the target from these.
ENV CC_x86_64_unknown_linux_gnu=x86_64-linux-gnu-gcc
ENV CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=x86_64-linux-gnu-gcc

COPY --from=rust-toolchain /usr/local/cargo /usr/local/cargo
COPY --from=rust-toolchain /usr/local/rustup /usr/local/rustup

# apt's unprivileged _apt sandbox fails signature checks on some Docker Desktop
# VMs ("At least one invalid signature", exit 100). Harmless to skip in a build stage.
RUN echo 'APT::Sandbox::User "root";' > /etc/apt/apt.conf.d/99-no-sandbox \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
    && if [ "$(uname -m)" != "x86_64" ]; then \
        apt-get install -y --no-install-recommends \
            gcc-x86-64-linux-gnu \
            libc6-dev-amd64-cross; \
    else \
        ln -s "$(command -v gcc)" /usr/local/bin/x86_64-linux-gnu-gcc; \
    fi \
    && rm -rf /var/lib/apt/lists/* \
    && rustup target add "$RUST_TARGET"

# cargo-chef: build dependencies in their own cached layer, so source-only
# changes don't recompile every crate. It is a build tool, so it is built for
# the host, not the target.
RUN cargo install cargo-chef --locked

WORKDIR /src

FROM build-base AS planner
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY schema.sql ./
RUN cargo chef prepare --recipe-path recipe.json

FROM build-base AS build
COPY --from=planner /src/recipe.json recipe.json
# Only re-runs when dependencies (Cargo.toml / Cargo.lock) change.
RUN cargo chef cook --release --locked --target "$RUST_TARGET" --recipe-path recipe.json
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY schema.sql ./
RUN cargo build --release --locked --target "$RUST_TARGET" \
    && install -D "target/$RUST_TARGET/release/mail-indexer" /out/mail-indexer

FROM scratch AS artifact
COPY --from=build /out/mail-indexer /mail-indexer
