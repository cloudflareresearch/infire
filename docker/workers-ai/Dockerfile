ARG UBUNTU_IMAGE=ubuntu:22.04@sha256:5ec03bb3441e8b0bf3b4f9cd4629a1ae763010dc3035bb8da3ae6cf026486401
FROM ${UBUNTU_IMAGE} AS cuda-repo
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && curl --proto '=https' --tlsv1.2 -fsSL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb -o /tmp/cuda-keyring.deb \
    && dpkg -i /tmp/cuda-keyring.deb \
    && rm /tmp/cuda-keyring.deb

FROM cuda-repo AS mooncake
RUN apt-get update && apt-get install -y --no-install-recommends \
    cuda-nvcc-13-0=13.0.88-1 cuda-cudart-dev-13-0=13.0.96-1 \
    cuda-cccl-13-0=13.0.85-1 \
    libcublas-dev-13-0=13.1.0.3-1 \
    build-essential ca-certificates cmake git pkg-config \
    libibverbs-dev librdmacm-dev libgoogle-glog-dev libgflags-dev libjsoncpp-dev \
    libnuma-dev libyaml-cpp-dev libcurl4-openssl-dev libasio-dev python3-dev \
    && rm -rf /var/lib/apt/lists/*
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs
ARG MOONCAKE_RS_REV=0ed79f1a7de8424b94419fefe691e7174d9c13b9
RUN git clone --recursive https://github.com/xtuc/mooncake-rs.git /tmp/mooncake-rs \
    && git -C /tmp/mooncake-rs checkout --detach "$MOONCAKE_RS_REV" \
    && git -C /tmp/mooncake-rs submodule update --init --recursive \
    && make -C /tmp/mooncake-rs mooncake INSTALL_PREFIX=/usr/local USE_CUDA=ON

FROM cuda-repo
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64
RUN apt-get update && apt-get install -y --no-install-recommends \
    cuda-cudart-13-0=13.0.96-1 cuda-nvrtc-13-0=13.0.88-1 \
    cuda-nvtx-13-0=13.0.85-1 cuda-compat-13-0=580.95.05-0ubuntu1 \
    libcublas-13-0=13.1.0.3-1 libnccl2=2.28.3-1+cuda13.0 \
    libnvjitlink-13-0=13.0.88-1 \
    libibverbs1 ibverbs-providers librdmacm1 libgoogle-glog0v5 libgflags2.2 \
    libjsoncpp25 libnuma1 libyaml-cpp0.7 libcurl4 libssl3 \
    && rm -rf /var/lib/apt/lists/*
# NVRTC compiles embedded kernels at runtime; cuda-jit searches these CUDA/CCCL
# headers for cuda_fp8.h, cooperative_groups.h, and cuda/ptx.
COPY --from=mooncake /usr/local/cuda/targets/x86_64-linux/include/ /usr/local/cuda/targets/x86_64-linux/include/
COPY --from=mooncake /usr/local/lib/libtransfer_engine.so /usr/local/lib/
COPY --from=mooncake /usr/local/lib/libmooncake_common.so /usr/local/lib/
COPY --from=mooncake /usr/local/lib/libasio.so /usr/local/lib/
RUN ldconfig
COPY --chmod=755 output/infire-server output/infire-server-router /usr/local/bin/
ENTRYPOINT ["/usr/local/bin/infire-server"]
