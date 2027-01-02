# Two images: "machine", which Virtax machines start from, and "guest", which holds the guest service.
#   git archive HEAD | docker build --target machine -t regraft-machine -f deploy/machine/Dockerfile -
# The hashes fix the exact base images. To update one, take the new hash that docker pull prints.
# No certificate or secret belongs in an image. deploy/README.md says how a machine gets them.
ARG REGISTRY=docker.io/library

FROM ${REGISTRY}/rust:1.101.0-bookworm@sha256:2c873f08f668851095c2df73442a1a3097ba696d5a3ad46b05b52b69cf6b2e19 AS build
WORKDIR /src
COPY . .
RUN cargo build --release --locked -p regraft-shim
# Virtax runs the guest service on the machine's own files, so it may not need any library from them.
RUN RUSTFLAGS="-C target-feature=+crt-static" \
    cargo build --release --locked -p regraft-guest --target x86_64-unknown-linux-gnu
RUN deploy/virtax/cuda-header.sh /cuda && make -C demo/transformer CUDA_INCLUDE=/cuda
RUN cc -O2 -Wall -Werror -o /probe deploy/machine/probe.c -ldl

FROM scratch AS guest
COPY --from=build /src/target/x86_64-unknown-linux-gnu/release/regraft-guest /regraft-guest

FROM ${REGISTRY}/debian:bookworm-slim@sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c AS machine
COPY --from=build /src/target/release/libcuda.so /usr/lib/x86_64-linux-gnu/libcuda.so.1
COPY --from=build /src/demo/transformer/build/transformer /usr/local/bin/
# For `regraft-guest move HOST:PORT`. The guest service itself comes from the other image.
COPY --from=build /src/target/x86_64-unknown-linux-gnu/release/regraft-guest /usr/local/bin/
COPY --from=build /probe /usr/local/bin/regraft-probe
ENV REGRAFT_CA_FILE=/run/secrets/regraft-ca.pem REGRAFT_SECRET_FILE=/run/secrets/regraft-secret
CMD ["sleep", "infinity"]
