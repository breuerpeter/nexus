FROM debian:bookworm-slim AS builder
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
ARG TARGETARCH
ARG ORT_VERSION=1.32.0
ARG ORT_SHA256_X64=bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503
ARG ORT_SHA256_AARCH64=81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl cmake g++ make \
    && rm -rf /var/lib/apt/lists/*
RUN ARCH="${TARGETARCH:-$(dpkg --print-architecture)}"; \
    case "${ARCH}" in \
      amd64) ORT_ARCH="x64"; ORT_SHA="${ORT_SHA256_X64}" ;; \
      arm64) ORT_ARCH="aarch64"; ORT_SHA="${ORT_SHA256_AARCH64}" ;; \
      *) echo "unsupported arch: ${ARCH}" >&2; exit 1 ;; \
    esac; \
    TB="onnxruntime-linux-${ORT_ARCH}-${ORT_VERSION}.tgz"; \
    curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${TB}" -o "/tmp/${TB}"; \
    echo "${ORT_SHA}  /tmp/${TB}" | sha256sum -c -; \
    mkdir -p /opt/onnxruntime && tar -xzf "/tmp/${TB}" -C /opt/onnxruntime --strip-components=1 && rm -f "/tmp/${TB}"

WORKDIR /src
COPY CMakeLists.txt ./
COPY include ./include
COPY src ./src
COPY tests ./tests
RUN cmake -S /src -B /build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT=/opt/onnxruntime \
    && cmake --build /build -j"$(nproc)" && ctest --test-dir /build --output-on-failure
FROM debian:bookworm-slim AS runtime
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin nexus
COPY --from=builder /opt/onnxruntime/lib/libonnxruntime.so.1.* /usr/local/lib/
COPY --from=builder /build/nexus_policy_runner /usr/local/bin/nexus_policy_runner
RUN ldconfig && ln -sf /usr/local/lib/libonnxruntime.so.1 /usr/local/lib/libonnxruntime.so
USER nexus
ENTRYPOINT ["/usr/local/bin/nexus_policy_runner"]
