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

The first start with a new checkpoint takes about 100 s longer, because it builds a TensorRT engine (see [TensorRT camera encoder](#tensorrt-camera-encoder)). After an update of the repo, rebuild the image as well: an image without the TensorRT bindings cannot load the model, unless you add `-e BEVFUSION_CAMERA_BACKEND=torch`.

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

### Web demo

`web_demo.py` serves a page for running and looking at single samples. Run it from the Windows dev venv while the Triton server is up:

```bash
python deploy/triton/web_demo.py          # open http://127.0.0.1:8080
```

On the page:

- Pick a nuScenes-mini sample from val or train. Val samples were not used to train the checkpoint.
- The page sends the sample to Triton and draws the boxes on the 6 cameras and a bird's-eye view, with ground truth in white.
- It lists the predictions, and counts per class how many match a ground-truth box within 2 m.
- The score slider redraws from cached results, so it sends no new request. **Chạy lại** sends the sample to Triton again.
- **Tự chạy** steps through the samples one after another. The arrow keys move between samples.

The page needs no packages beyond the dev venv's. It only listens on 127.0.0.1; use `--host 0.0.0.0` to open it to the local network. `--url` points it at another Triton server.

### Static web page

`export_static_demo.py` turns saved Triton results into a page that needs no server, so people can look at it from anywhere. It writes `index.html`, `samples.json` and one JPEG per sample: the 6 cameras downscaled, with the LiDAR bird's-eye view beside them. The page draws the boxes in the browser, so you can switch models and move the score threshold.

```bash
python deploy/triton/export_static_demo.py --out work_dirs/web-demo \
    --model fusion=result/fusion/profiling/gpu-images.pkl \
    --model camera-only=result/camera-only/profiling/gpu-images.pkl \
    --model fusion-tta=result/fusion/tta/flip4.pkl
```

For 81 val samples the output is about 17.5 MB. The mAP, NDS and latency shown for each model are written in `static_demo/index.html` (`MODELS`). Update them when the results change.

Draw the saved detections on the 6 camera images and a bird's-eye view. This works from the Windows dev venv:

```bash
python deploy/triton/visualize.py result/fusion/triton_val.pkl --index 0 30 60   # writes result/fusion/vis/sample_XXX.jpg
```

## Results

Measured on nuScenes-mini val (81 samples), FP32, GTX 1650 Ti 4 GB.

| Model | Offline `tools/test.py` | Through Triton | Latency per request | GPU memory |
| --- | --- | --- | --- | --- |
| Camera+LiDAR fusion | mAP 0.5838 / NDS 0.5848 | mAP 0.5848 / NDS 0.5834 | ~0.68 s (first version ~1.2 s) | ~3.5 GB |
| Camera-only | mAP 0.3349 / NDS 0.3828 | mAP 0.3352 / NDS 0.3838 | ~0.36 s | ~3.2 GB (incl. Triton) |

**Why Triton and offline differ slightly.** The server resizes images on the GPU (see *GPU image preprocessing* below), which moves mAP by less than 0.001. With `IMAGE_PREPROCESS=cpu`, camera-only matches the offline run exactly. Fusion also differs because `LoadPointsFromMultiSweeps` picks 9 of the 10 available sweeps at random in `tools/test.py`, while `client.py` takes the first 9.

**FP16 is off** (`fp16 = None` in `model.py`). On the GTX 1650 Ti, FP16 gives NaN after the LSS view transform.

The accuracy was measured with the camera encoder in PyTorch. With TensorRT, the scores on 1491 samples are the same (see below). The latency is the median with TensorRT and the memory cap.

**Latency** is measured end to end from the client. It includes HTTP transfer of the images and points.

## Profiling

Set `-e BEVFUSION_PROFILE=1` on `docker run` to log the wall time of every pipeline step and model block for each request. The log lines start with `PROFILE {...}` and can be read with `docker logs bevfusion-triton`. Each stage boundary synchronises CUDA, so leave profiling off when you measure latency.

The table shows fusion, averaged over 78 warm requests with profiling on:

| Stage | First version | + voxelize rewrite | + GPU image preprocessing |
| --- | --- | --- | --- |
| LiDAR voxelize | 276 ms | 5 ms | 5 ms |
| LiDAR backbone (sparse conv) | 277 ms | 273 ms | 272 ms |
| Camera backbone (Swin-T, 6 images) | 189 ms | 189 ms | 189 ms |
| Camera to BEV (DepthLSS) | 145 ms | 146 ms | 145 ms |
| Images: decode, resize, crop, normalise | 122 ms | 118 ms | 33 ms |
| Everything else | 125 ms | 125 ms | 114 ms |
| **Client request** | **1178 ms** | **899 ms** | **802 ms** |

With profiling off, a fusion request then took 791 ms and a camera-only request 463 ms (warm mean over 78 requests).

HTTP transfer takes about 45 ms. The raw numbers are in [`result/fusion/profiling/`](../../result/fusion/profiling).

**Voxelize rewrite.** The hard-voxelize CUDA op compares every point with all earlier points (O(N²)). It then numbers the voxels in a single GPU thread. That is slow for the ~270k points of 9 merged sweeps. `hard_voxelize_sorted` in `mmdet3d/ops/voxel/voxelize.py` groups the points by sorting instead and keeps the op's exact ordering. `tools/check_voxelize.py` checks that its output is bit-identical to the op. It passed 60 cases: 10 samples, in file order and shuffled, with both caps exercised. Through Triton, fusion still scores mAP 0.5844 (NDS 0.5832 vs 0.5833). That difference is the same size as the run-to-run noise of the old code, which comes from atomic adds in spconv and bev_pool.

**GPU image preprocessing.** This is `IMAGE_PREPROCESS=gpu`, the default. It is set in `config.pbtxt` or with `-e BEVFUSION_IMAGE_PREPROCESS`. The six JPEGs are still decoded with PIL, so the pixels are identical, but in parallel threads. `gpu_images.py` then resizes them with one batched torch bicubic antialiased resize on the GPU, crops and normalises. This replaces the `ImageAug3D` and `ImageNormalize` steps, which handle one image at a time with PIL on the CPU. `img_aug_matrix` is computed exactly as `ImageAug3D` does it. `tools/check_gpu_images.py` measures the difference from the PIL path:
- The model input differs by 0.14 of 255 levels on average, max 2. PIL rounds to uint8 between its horizontal and vertical passes.
- Over 81 samples, fusion moves from mAP 0.5844 / NDS 0.5832 to 0.5848 / 0.5834.
- Camera-only moves from 0.3349 / 0.3828 to 0.3352 / 0.3838.

nvJPEG (`torchvision.io.decode_jpeg` on CUDA) was tried for decoding. On this GPU it was no faster than PIL, because its Huffman stage runs on the CPU, and it differed from libjpeg by up to ~25 levels at edges. `IMAGE_PREPROCESS=cpu` restores the original PIL steps. Its results match the previous version within run-to-run noise.

Per-class AP, ground-truth counts and the full logs are in [`result/`](../../result/README.md).

## TensorRT camera encoder

By default (`CAMERA_BACKEND=tensorrt` in `config.pbtxt`), Swin-T and its FPN neck run as a TensorRT FP32 engine. The other parts stay in PyTorch. `MEMORY_FRACTION=0.7` caps the GPU memory that PyTorch may keep. The two settings work together:

| Setup (fusion) | Median latency, round 1 / 2 | Slowest request |
| --- | --- | --- |
| PyTorch | 805 / 804 ms | 1364 ms |
| PyTorch + memory cap | 731 / 731 ms | 1007 ms |
| **TensorRT + memory cap** | **683 / 679 ms** | **763 ms** |

This is the median over 78 warm mini val requests, with the setups run in turn, twice. On the 1491 samples of the pipeline's `valext` set, TensorRT scores mAP 0.6580 / NDS 0.7024, the same as PyTorch. No class AP moves by more than 0.001.

**Why the cap.** On WSL, the driver does not report an error when the 4 GB are full. It moves memory to system RAM, and everything that touches it slows down. With TensorRT and no cap, the camera encoder got faster but DepthLSS went from about 165 to 280 ms, so requests were slower than before. At 0.6 the fusion model runs out of memory. On a GPU with more memory, the cap is probably not needed; set it to 1.0.

**Engines.** `trt_camera.py` exports the encoder to ONNX and builds the engine on the first start with a checkpoint, in about 100 s. Engines are kept in `work_dirs/trt_cache` (about 130 MB each). The file name is a hash of the weights, input size, GPU model and TensorRT version, so a new checkpoint or another GPU gets its own engine. Old ones are not removed automatically; you can delete the folder at any time.

**FP16** was not worth it here: 130 ms against 133 ms for the encoder alone, and the build took 8 times as long.

`-e BEVFUSION_CAMERA_BACKEND=torch` goes back to PyTorch. To compare the engine with PyTorch on real images, stop the server and run this in the Triton image:

```bash
python3 tools/check_trt_camera.py configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml \
    pretrained/bevfusion-det.pth
```

The mean relative error of the features was 1e-6. The logs are in [`result/fusion/tensorrt/`](../../result/fusion/tensorrt).

## Camera to BEV without the big product

DepthLSS turns camera features into a bird's-eye-view grid. For ~2 million points (6 cameras x 118 depths x 32 x 88 pixels) it multiplied an 80-channel feature by a depth weight, stored the result (640 MB), copied it several times, and summed it per grid cell. The convolutions around this take only 15 ms, so TensorRT would not have helped.

| Part of DepthLSS | Before | After |
| --- | --- | --- |
| Position of every point | 38 ms | 8 ms |
| Product and sum per cell | 64 ms | 16 ms |
| **Whole step** | **133 ms** | **54 ms** |

- **Sum.** The sum per cell is a sparse matrix (cells x pixels, holding the depth weights) times the pixel features. `bev_pool_sparse` in `mmdet3d/models/vtransforms/base.py` computes it that way and never stores the product.
- **Positions.** `rotate` applies each camera's matrix to all its points at once, not to one point at a time.

Training still uses the original CUDA op, because the sparse version is only used when gradients are off.

Through Triton, on every second mini val sample, old and new run in turn, twice:

| Fusion | Before | After |
| --- | --- | --- |
| Median request latency, round 1 / 2 | 654 / 662 ms | 539 / 544 ms |
| GPU memory in use | 3.5 GB | 2.6 GB |

On the 1491 samples of `valext`, mAP stays at 0.6579 and NDS moves from 0.7024 to 0.7023; no class AP moves by more than 0.0005. Camera-only drops from 358 to 282 ms, with the same mAP and NDS on mini.

The two versions differ by 0.01-0.4% per sample. The original op differs by as much from itself, because it adds in a random order. To compare them, stop the server and run this in the Triton image:

```bash
python3 tools/check_bev_pool.py configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml \
    pretrained/bevfusion-det.pth
```

The log is in [`result/fusion/depthlss/`](../../result/fusion/depthlss).

## Test-time augmentation (flip TTA)

Set `TTA` in `config.pbtxt` or with `-e BEVFUSION_TTA=...` on `docker run`. The default is `none`.

- `flip` runs four passes: `none,h,v,hv`.
- You can also give a comma list of passes. `h` negates y and `v` negates x, as `RandomFlip3D` does at training time.

Each pass works like this (`tta.py`):

1. It mirrors the LiDAR points.
2. It left-multiplies `lidar_aug_matrix` by the same flip, as `RandomFlip3D` does. The camera images stay as they are. The view transform uses that matrix to place camera features, and to project points for the depth input, in the flipped BEV frame.
3. It runs the model and flips the predicted boxes back with `LiDARInstance3DBoxes.flip`, which also handles yaw and velocity.

**Feature cache.** The images are the same in every pass, so Swin-T and the FPN run only in the first pass. Later passes reuse their output.

**Merging the passes.** Boxes of a class whose centres are closer than a per-class radius form one cluster. The radius is 0.4 m for pedestrians and cones, 1 m for cars and 2 m for buses and trailers.
- The cluster's box is the score-weighted mean of its members. Yaw is a weighted circular mean after aligning each member to the best box's heading.
- Its score is the mean over passes of each pass's best score in the cluster. A pass without a box there counts as 0.

Fusion results on nuScenes-mini val (81 samples) through Triton, with profiling off:

| TTA | mAP | NDS | Request latency |
| --- | --- | --- | --- |
| `none` (default) | 0.5848 | 0.5834 | 791 ms |
| `none,none` (control: merging, no flip) | 0.5843 | 0.5832 | 1257 ms |
| `none,v` | 0.5911 | 0.5897 | 1268 ms |
| `none,h` | 0.5936 | 0.5918 | 1286 ms |
| `flip` (4 passes) | **0.5961** | **0.5955** | 2237 ms |

These latencies were measured before the TensorRT engine; with it, `flip` takes about 2.0 s. The control matches the baseline. So the gain comes from the flips, not from the merging, and the feature cache does not change the result.

With four passes:
- mAOE drops from 0.477 to 0.441.
- Truck AP rises from 0.814 to 0.862 and motorcycle from 0.730 to 0.813.
- Traffic cone falls from 0.905 to 0.870. There are only 37 cones in mini val.

**Caveat.** Mini val is only 2 scenes. Treat these numbers as a sign that flip TTA helps, not as a measured gain. Each extra pass adds about 0.5 s on a GTX 1650, mostly LiDAR sparse conv and DepthLSS.

Logs and result pickles are in [`result/fusion/tta/`](../../result/fusion/tta).
