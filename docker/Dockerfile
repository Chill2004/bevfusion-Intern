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
# For a faster local build, narrow it to your GPU:
#   docker build --build-arg TORCH_CUDA_ARCH_LIST=7.5 -t bevfusion:py310-sm75 docker/
# setup.py reads the same variable, so `python setup.py develop` in the container
# builds the BEVFusion ops for the same architectures.
ARG TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.7;8.9;9.0"
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    FORCE_CUDA=1 \
    MMCV_WITH_OPS=1
# Parallel nvcc jobs when building mmcv-full. Each takes ~1 GB of RAM: keep it low
# on a laptop (Docker on WSL2 gets half the host RAM), raise it on a build server.
ARG MAX_JOBS=4

# Large downloads (torch is 2.2 GB, plus the nvidia-* CUDA wheels) often break on
# unstable networks: pip >= 25.1 resumes an interrupted download instead of
# starting over.
ENV PIP_RESUME_RETRIES=20 \
    PIP_RETRIES=10 \
    PIP_DEFAULT_TIMEOUT=120

RUN python -m pip install --no-cache-dir --upgrade "pip==25.2" "setuptools==69.5.1" wheel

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
        onnx==1.16.1 \
        onnxsim==0.4.36

# mpi4py 3.1.x is built from source. In an isolated build pip pulls the newest
# setuptools, whose distutils no longer accepts `dry_run` and breaks the build:
# build it against the setuptools 69.5.1 installed above instead.
RUN python -m pip install --no-cache-dir --no-build-isolation mpi4py==3.1.6

# mmcv 1.7.2 predates PyTorch 2.x; two spots break tools/test.py and train.py:
# - MMDistributedDataParallel reads `_use_replicated_tensor_module`, removed from
#   DDP in PyTorch 2.0: treat it as False (run self.module).
# - Scatter passes GPU ids as int to torch's _get_stream, which now wants a
#   torch.device.
RUN MMCV_DIR="$(python -c 'import mmcv, os; print(os.path.dirname(mmcv.__file__))')" \
    && sed -i 's/self\._use_replicated_tensor_module else self\.module/getattr(self, "_use_replicated_tensor_module", False) else self.module/' \
        "$MMCV_DIR/parallel/distributed.py" \
    && grep -q 'getattr(self, "_use_replicated_tensor_module", False)' "$MMCV_DIR/parallel/distributed.py" \
    && sed -i 's/_get_stream(device) for device in target_gpus/_get_stream(torch.device("cuda", device)) for device in target_gpus/' \
        "$MMCV_DIR/parallel/_functions.py" \
    && grep -q '_get_stream(torch.device("cuda", device))' "$MMCV_DIR/parallel/_functions.py"

# Open MPI on Ubuntu 22.04 loads the libfabric EFA provider, which aborts the
# process when a DataLoader worker calls fork(). There is no RDMA here, so
# declaring fork safety costs nothing.
ENV RDMAV_FORK_SAFE=1

WORKDIR /workspace/bevfusion
