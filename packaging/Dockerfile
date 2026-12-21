FROM rust:1.83-bookworm AS builder
WORKDIR /src
COPY . .
RUN cargo build --release -p vortex-cli

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=builder /src/target/release/vortex /usr/local/bin/vortex
ENTRYPOINT ["vortex"]
