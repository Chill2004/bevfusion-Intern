# BEVFusion on Triton Inference Server

This serves BEVFusion 3D detection with the Triton **Python backend**. The model is in `model_repository/bevfusion`.

- **Server side:** the model reuses the repo's test pipeline: image resize/crop/normalise, then voxelisation inside the model. Its results match `tools/test.py`.
- **Client side:** `client.py` needs only `numpy`, `pyquaternion` and `tritonclient`.

## Interface

| Tensor | Type | Shape | Description |
| --- | --- | --- | --- |
| `IMAGES` | BYTES | `[6]` | Encoded JPEG/PNG images, in the camera order of the info file. |
| `CAMERA_INTRINSICS`, `CAMERA2EGO`, `LIDAR2CAMERA`, `LIDAR2IMAGE`, `CAMERA2LIDAR` | FP32 | `[6, 4, 4]` | Per-camera matrices, built as in `NuScenesDataset.get_data_info`. |
| `LIDAR2EGO` | FP32 | `[4, 4]` | LiDAR-to-ego transform. |
| `POINTS` (optional) | FP32 | `[N, 5]` | Columns: x, y, z, intensity, time lag. The keyframe and 9 sweeps are already merged in the LiDAR frame. Required for fusion; not needed for camera-only. |
| `BOXES` (out) | FP32 | `[M, 9]` | Columns: x, y, z (box bottom), dx, dy, dz, yaw, vx, vy, in the LiDAR frame. |
| `SCORES` (out) | FP32 | `[M]` | Detection scores. |
| `LABELS` (out) | INT32 | `[M]` | Index into `car, truck, construction_vehicle, bus, trailer, barrier, motorcycle, bicycle, pedestrian, traffic_cone`. |

## Prerequisites

1. **BEVFusion image.** Build `bevfusion:py310-sm75` from `docker/Dockerfile`.
2. **Repo with built ops.** In that image, run `python setup.py develop` inside the repo.
3. **Data.** Put the nuScenes(-mini) data under `data/nuscenes`, with info files from `tools/create_data.py`.
4. **Checkpoints.** Put them in `pretrained/`.

## Run

Build the Triton image. It needs about 11 GB more Docker disk, on top of `nvcr.io/nvidia/tritonserver:24.05-py3` (about 24 GB):

```bash
docker build -f deploy/triton/Dockerfile -t bevfusion-triton:24.05-sm75 \
    --build-arg BEVFUSION_IMAGE=bevfusion:py310-sm75 deploy/triton
```

Start the server. In Git Bash, set `MSYS_NO_PATHCONV=1`. The default model is camera+LiDAR fusion:

```bash
docker run -d --name bevfusion-triton --gpus all --shm-size 4g \
    -p 8000:8000 -p 8001:8001 -p 8002:8002 \
    -v D:/vinfast/bevfusion-Intern:/workspace/bevfusion \
    bevfusion-triton:24.05-sm75
curl localhost:8000/v2/health/ready      # 200 when the model is loaded (~30 s)
```

To serve the camera-only model instead, add these flags to `docker run`:

```bash
-e BEVFUSION_CONFIG=configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml
-e BEVFUSION_CHECKPOINT=pretrained/camera-only-det.pth
```

Send requests. This works from the Windows dev venv:

```bash
python deploy/triton/client.py --index 0                      # one sample, prints boxes vs ground truth
python deploy/triton/client.py --all --out result/fusion/triton_val.pkl
python deploy/triton/client.py --index 0 --camera-only        # camera-only server
```

Check the served results against the offline metrics. Run this in the BEVFusion image:

```bash
python deploy/triton/eval_triton_results.py \
    configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml \
    result/fusion/triton_val.pkl
```

Draw the saved detections on the 6 camera images and a bird's-eye view. This works from the Windows dev venv:

```bash
python deploy/triton/visualize.py result/fusion/triton_val.pkl --index 0 30 60   # writes result/fusion/vis/sample_XXX.jpg
```

## Results

Measured on nuScenes-mini val (81 samples), FP32, GTX 1650 Ti 4 GB.

| Model | Offline `tools/test.py` | Through Triton | Latency per request | GPU memory |
| --- | --- | --- | --- | --- |
| Camera+LiDAR fusion | mAP 0.5838 / NDS 0.5848 | mAP 0.5844 / NDS 0.5833 | ~1.4 s | ~3.9 GB |
| Camera-only | mAP 0.3349 / NDS 0.3828 | mAP 0.3349 / NDS 0.3828 | ~0.6 s | ~3.2 GB (incl. Triton) |

Camera-only uses no sweeps, so its Triton results match the offline run exactly. **Why the fusion numbers differ slightly.** `LoadPointsFromMultiSweeps` picks 9 of the 10 available sweeps at random in `tools/test.py`. `client.py` takes the first 9.

**FP16 is off** (`fp16 = None` in `model.py`). On the GTX 1650 Ti, FP16 gives NaN after the LSS view transform.

**Latency** is measured end to end from the client. It includes HTTP transfer of the images and points.

Per-class AP, ground-truth counts and the full logs are in [`result/`](../../result/README.md).
