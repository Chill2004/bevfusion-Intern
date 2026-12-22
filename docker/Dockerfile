# BEVFusion on Python 3.10 / PyTorch 2.1 / CUDA 12.1.
# Python 3.10 matches Triton Inference Server 24.03-24.10 containers, so the
# Triton Python backend can load this environment without a custom stub.
# The previous Python 3.8 / CUDA 11.3 environment is kept in Dockerfile.py38.
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -yq --no-install-recommends \
        python3.10 python3.10-dev python3-pip \
        build-essential g++ gcc git wget ninja-build \
        libgl1 libglib2.0-0 libgtk2.0-dev \
        openmpi-bin openmpi-common libopenmpi-dev \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

# No GPU is visible during `docker build`: name the target architectures
# explicitly so mmcv-full and the BEVFusion ops are compiled for them.
# 7.0 V100, 7.5 T4, 8.0 A100, 8.6 RTX 30xx/A10, 8.7 Jetson Orin, 8.9 RTX 40xx/L4, 9.0 H100.
ENV TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.7;8.9;9.0" \
    FORCE_CUDA=1 \
    MMCV_WITH_OPS=1

RUN python -m pip install --no-cache-dir --upgrade "pip==24.0" "setuptools==69.5.1" wheel

RUN python -m pip install --no-cache-dir \
        torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121

# mmcv-full 1.x has no prebuilt wheel for torch 2.1 + cu121: build it from source.
RUN python -m pip install --no-cache-dir --no-build-isolation mmcv-full==1.7.2

RUN python -m pip install --no-cache-dir \
        mmdet==2.28.2 \
        numpy==1.24.4 \
        numba==0.58.1 \
        "Pillow<10" \
        tqdm==4.66.4 \
        torchpack==0.3.1 \
        nuscenes-devkit==1.1.11 \
        mpi4py==3.1.6 \
        onnx==1.16.1 \
        onnxsim==0.4.36

WORKDIR /workspace/bevfusion
