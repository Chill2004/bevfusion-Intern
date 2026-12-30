# Triton Inference Server with the BEVFusion Python environment.
#
# Triton 24.05 runs the Python backend with Ubuntu 22.04's python3.10, the same
# interpreter as the BEVFusion image (docker/Dockerfile). Its Python packages
# (torch cu121, the patched mmcv-full 1.7.2, mmdet, mmdet3d deps) are copied over
# as they are, so mmcv is not compiled a second time.
# The repo itself, with its built ops (python setup.py develop), the
# checkpoints and the data are mounted at /workspace/bevfusion at run time.
#
#   docker build -f deploy/triton/Dockerfile -t bevfusion-triton:24.05-sm75 \
#       --build-arg BEVFUSION_IMAGE=bevfusion:py310-sm75 deploy/triton
ARG BEVFUSION_IMAGE=bevfusion:py310
ARG TRITON_IMAGE=nvcr.io/nvidia/tritonserver:24.05-py3

FROM ${BEVFUSION_IMAGE} AS bevfusion

FROM ${TRITON_IMAGE}
ENV DEBIAN_FRONTEND=noninteractive
# Runtime libraries the BEVFusion image installed: OpenCV (libGL, glib) and
# Open MPI for mpi4py, which torchpack imports.
RUN apt-get update && apt-get install -yq --no-install-recommends \
        libgl1 libglib2.0-0 openmpi-bin libopenmpi3 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=bevfusion /usr/local/lib/python3.10/dist-packages /usr/local/lib/python3.10/dist-packages

# Python bindings for the TensorRT 10.0.1 that this Triton release ships.
RUN pip3 install --no-cache-dir --no-deps tensorrt-cu12-bindings==10.0.1

# See docker/Dockerfile: libfabric aborts on fork() without it.
ENV RDMAV_FORK_SAFE=1 \
    PYTHONPATH=/workspace/bevfusion

WORKDIR /workspace/bevfusion
# summary_latencies: export p95 and p99 of the last minute (deploy/monitoring).
CMD ["tritonserver", "--model-repository=/workspace/bevfusion/deploy/triton/model_repository", \
     "--metrics-config", "summary_latencies=true"]
