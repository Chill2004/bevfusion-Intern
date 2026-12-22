# Ghi chú thực tập: BEVFusion + Triton cho CI/CD ADS

Cập nhật: 2026-12-22. File này tóm tắt quá trình tìm hiểu và các quyết định đã có, để tiếp tục công việc trong repo cá nhân.

- Tài liệu học chi tiết (có sơ đồ, Q&A, kế hoạch): https://claude.ai/artifact/6Cr7aihdpjuwE3pxN3ybQa
- Repo cá nhân: https://github.com/Chill2004/bevfusion-Cuong (nhánh làm việc: `py310-upgrade`)
- Repo gốc: https://github.com/mit-han-lab/bevfusion (commit gốc `326653d`)

## 1. Bối cảnh

- Thực tập VinFast, project **CI/CD Automation for ADS Software and Models**: tự động hóa build, test, benchmark, versioning và deploy cho phần mềm và mô hình AI của hệ thống lái tự động.
- Mentor yêu cầu tìm hiểu mô hình **BEVFusion** và framework **NVIDIA Triton Inference Server**.
- Ràng buộc từ mentor:
  - Chưa train (quá nặng). Dùng bộ dữ liệu nhỏ để thử.
  - Tìm cách **cải thiện kết quả inference** và soạn kế hoạch các bước.
  - Mentor muốn **nâng phiên bản** môi trường BEVFusion để khớp với Triton.

## 2. BEVFusion

BEVFusion đưa đặc trưng camera và LiDAR về chung một lưới Bird's-Eye View (BEV) rồi mới hợp nhất. Cách chiếu LiDAR lên ảnh chỉ dùng được khoảng 5% đặc trưng camera, còn BEV giữ được cả hình học lẫn ngữ nghĩa.

| Khối | Thành phần | Ghi chú |
| --- | --- | --- |
| Camera | Swin-T → GeneralizedLSSFPN → DepthLSSTransform + `bev_pool` | 6 ảnh 256×704 → BEV 80 kênh |
| LiDAR | Voxelization → SparseEncoder (spconv) | voxel 0.075 m → BEV 256 kênh |
| Hợp nhất | ConvFuser → SECOND + FPN → TransFusionHead / BEVSegmentationHead | 10 lớp vật thể / 6 lớp bản đồ |

- `bev_pool`, `Voxelization`, `spconv` là **custom CUDA op**. Chúng không có sẵn trong ONNX/TensorRT, nên là điểm khó nhất khi triển khai.
- Kết quả trên nuScenes val (README):
  - Camera-only: **35.56 mAP** / 41.21 NDS
  - LiDAR-only: 64.68 mAP / 69.28 NDS
  - Fusion: 68.52 mAP / 71.38 NDS
- Cấu trúc repo:
  - `mmdet3d/models`: code mô hình.
  - `mmdet3d/ops`: 12 custom op.
  - `configs/nuscenes`: config YAML kế thừa theo cây thư mục (torchpack).
  - `tools/`: `train.py`, `test.py` (eval), `benchmark.py` (FPS), `export.py` (ONNX), `create_data.py`.

## 3. Triton Inference Server: các ý chính

- **Model repository:** mỗi model là một thư mục gồm `config.pbtxt` và các thư mục version `1/`, `2/`… Model versioning chỉ là thêm thư mục `N+1`.
- **Backends:**
  - TensorRT (`model.plan`, nhanh nhất).
  - ONNX Runtime.
  - PyTorch (TorchScript).
  - Python (`model.py`, logic tùy ý).
- **`max_batch_size`:**
  - `0`: không có chiều batch tự động.
  - `> 0`: Triton tự thêm chiều batch và bật được dynamic batching.
- **Ensemble và BLS:**
  - Ensemble: đồ thị tĩnh, không cần code.
  - BLS: gọi model khác từ Python backend, dùng khi có rẽ nhánh hoặc xử lý Python ở giữa.
- **Quản lý model:** chạy `--model-control-mode=explicit` rồi gọi API `load` / `unload`. Đây là cơ chế deploy và rollback không cần restart server.
- **Port và metrics:**
  - HTTP 8000, gRPC 8001, metrics Prometheus 8002.
  - Metric hàng đợi: `nv_inference_queue_duration_us`, `nv_inference_pending_request_count`.
- **Đo hiệu năng:** `perf_analyzer` (p50/p99, throughput) và `model-analyzer`.
- **TensorRT engine** gắn với đúng phiên bản TensorRT và đúng GPU lúc build. Vì vậy phải build engine trong đúng container Triton sẽ dùng.
- **Dynamic batching** ít tác dụng trên xe (mỗi frame một request). Nó có ích cho eval offline và cụm mô phỏng.

## 4. Triển khai BEVFusion lên Triton: 3 mức

1. **Python backend:** bọc nguyên model PyTorch. Có endpoint nhanh, nhưng chậm.
2. **Tách model + BLS:** phần dense (backbone, fuser, head) chạy ONNX → TensorRT FP16; custom op tạm giữ trong Python.
3. **Native hoàn toàn:** custom op viết thành TensorRT plugin, giống [CUDA-BEVFusion](https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution/tree/master/CUDA-BEVFusion) (25 FPS trên Orin với INT8).

Đề xuất: dựng pipeline CI/CD với mức 1 trước, rồi chuyển dần sang mức 2.

## 5. Pipeline CI/CD và baseline

Các stage:
1. Lint + unit test
2. Build Docker + compile op
3. Train (**tạm hoãn**)
4. Regression độ chính xác
5. Export + TensorRT
6. Benchmark trên Triton
7. Validation mô phỏng
8. Publish version N+1 kèm metadata
9. Deploy (explicit load + smoke test, lỗi thì rollback về N)
10. Monitor

**Baseline:** checkpoint camera-only, 35.56 mAP / 41.21 NDS.

**Cổng (gate):**
- mAP ≥ baseline − 0.5, tức ≥ 35.06 trên val đầy đủ.
- p99 latency ≤ 1.1 × lần đo baseline đầu tiên.
- Trên nuScenes-mini, **phải đo lại baseline trên `mini_val`** rồi so tương đối, vì tập chỉ có khoảng 81 mẫu.

**Metadata cần lưu theo mỗi version:**
- git commit, config, sha256 của checkpoint
- phiên bản và split dữ liệu
- digest Docker image; phiên bản CUDA, PyTorch, TensorRT, Triton
- độ chính xác khi export (FP32/FP16/INT8)
- `config.pbtxt`
- mAP, NDS, latency kèm loại GPU đã đo

## 6. Kế hoạch cải thiện inference (không train)

Dữ liệu: **nuScenes v1.0-mini** (10 cảnh, khoảng 4 GB). Repo hỗ trợ sẵn:

```bash
python tools/create_data.py nuscenes --root-path ./data/nuscenes --out-dir ./data/nuscenes --extra-tag nuscenes --version v1.0-mini
torchpack dist-run -np 1 python tools/test.py configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml pretrained/camera-only-det.pth --eval bbox
```

Các bước:
0. Dựng môi trường, compile op (`FORCE_CUDA=1`).
1. Chuẩn bị dữ liệu mini.
2. Đo baseline (mAP, NDS, FPS) cho 3 checkpoint.
3. Profiling từng khối.
4. So camera-only với fusion (35.56 → 68.52 mAP mà không cần train).
5. Thử FP16.
6. Tinh chỉnh hậu xử lý (`score_threshold` đang để 0.0, top-k, NMS).
7. Chuyển phần dense sang TensorRT FP16.
8. INT8 PTQ, calibration bằng `mini_train`.
9. Tối ưu trên Triton (`instance_group`, CUDA graphs).
10. Đưa bước 2 và bước 9 vào CI.

Bước 4 và 5 rẻ nhất mà hiệu quả lớn nhất. Test-time augmentation (TTA) chỉ nên dùng cho đánh giá offline.

## 7. Lệch phiên bản Python (painpoint đã xác nhận)

| Môi trường | Ubuntu | Python | CUDA |
| --- | --- | --- | --- |
| BEVFusion gốc | 20.04 | 3.8 | 11.3 (PyTorch 1.10.1, mmcv 1.4.0) |
| Triton 24.03 – 24.10 | 22.04 | 3.10 | 12.x |
| Triton 24.12 | 24.04 | 3.12 | 12.6.3 (driver ≥ 560) |

- Lệch phiên bản chỉ gây lỗi ở **Python backend**: `model.py` chạy trong stub của Triton, mà stub được build với Python của container.
- Host chỉ dùng chung **NVIDIA driver** với các container. Driver phải đáp ứng yêu cầu cao nhất trong số các container đang chạy.
- Các hướng đã cân nhắc:
  - Build stub Python 3.8 riêng + `EXECUTION_ENV_PATH`.
  - Dùng Triton bản cũ.
  - Chuyển model sang ONNX/TensorRT (hết phụ thuộc Python).
  - **Nâng BEVFusion lên Python 3.10** để khớp Triton 24.03–24.10. Đây là hướng mentor chọn.
- Không chọn Python 3.12 vì mmcv 1.x không hỗ trợ chính thức.

## 8. Đã làm trên nhánh `py310-upgrade` (commit `02f2453`)

- Custom op C++: thay API cũ của PyTorch.
  - `.type().is_cuda()` → `.is_cuda()`
  - `.data<T>()` → `.data_ptr<T>()`
  - `.type().scalarType()` → `.scalar_type()`
- Thay 9 chỗ dùng alias NumPy đã bị xóa (`np.int`, `np.long`, `np.bool`).
- `setup.py`: thêm `sm_87` (Jetson Orin), `sm_89`, `sm_90`.
- `docker/Dockerfile` mới:
  - Ubuntu 22.04, Python 3.10, CUDA 12.1
  - PyTorch 2.1.2, mmcv-full 1.7.2 (build từ source), mmdet 2.28.2
  - numpy 1.24.4, numba 0.58.1
- Dockerfile cũ giữ lại dưới tên `docker/Dockerfile.py38` để so kết quả giữa hai môi trường.
- README: thêm mô tả môi trường mới.

**Chưa build, chưa chạy.** Rủi ro chính:
- mmcv-full 1.7.2 có build được với PyTorch 2.1 không.
- spconv có compile được bằng CUDA 12 không.
- numba bản mới có chạy được code cũ không.

## 9. Lỗi trong repo gốc chưa sửa

- `tools/export.py` gọi `model.forward_test`, hàm này không tồn tại. Script còn đọc config bằng `Config.fromfile` thay vì torchpack, và chỉ export nhánh camera.
- `setup.py` dòng 29: `os.getenv("FORCE_ROCM", "0") == 1` so sánh chuỗi với số, nên luôn là `False`.
- `tools/benchmark.py`: `--samples` và `--log-interval` thiếu `type=int`.
- Khi không có GPU lúc build và không đặt `FORCE_CUDA=1`, op được build bản CPU mà không báo gì.

## 10. Việc tiếp theo

1. Mở Docker Desktop, chạy `docker build -t bevfusion:py310 docker/`, trong container chạy `python setup.py develop`.
2. Tải nuScenes-mini, chạy `create_data.py`.
3. Chạy `tools/test.py` với checkpoint camera-only ở **cả hai** môi trường (py38 và py310). Hai kết quả phải chênh nhau ≤ 0.5 mAP.
4. Phục vụ model trên Triton 24.xx (Python 3.10) bằng Python backend. Viết pipeline CI tối thiểu: build, smoke test, `perf_analyzer`.
5. Viết lại `tools/export.py` để export từng module con sang ONNX.

Câu hỏi mở cho mentor:
- Công ty đang dùng bản Triton nào?
- Driver trên host là bao nhiêu (`nvidia-smi`), GPU gì?
- Đích triển khai là server x86 hay Jetson?
