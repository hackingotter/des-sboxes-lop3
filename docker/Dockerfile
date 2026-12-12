# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

# Minimal CUDA toolchain for compiling and disassembling S-box kernels.
# No GPU needed: nvcc/ptxas/cuobjdump/nvdisasm only.
#   docker build -t desboxes-cuda docker/
FROM ubuntu:24.04

ARG CUDA_VER=12-8
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl g++ \
 && ARCH=$(dpkg --print-architecture | sed 's/arm64/sbsa/;s/amd64/x86_64/') \
 && curl -fsSL -o /tmp/keyring.deb \
      https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/${ARCH}/cuda-keyring_1.1-1_all.deb \
 && dpkg -i /tmp/keyring.deb && rm /tmp/keyring.deb \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      cuda-nvcc-${CUDA_VER} cuda-cudart-dev-${CUDA_VER} \
      cuda-cuobjdump-${CUDA_VER} cuda-nvdisasm-${CUDA_VER} \
 && rm -rf /var/lib/apt/lists/*

ENV PATH=/usr/local/cuda/bin:${PATH}
WORKDIR /work
