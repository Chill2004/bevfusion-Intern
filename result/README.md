# Results on nuScenes-mini val

Pretrained BEVFusion checkpoints, evaluated on the 81 val samples of nuScenes-mini.
Precision is FP32 and the GPU is a GTX 1650 Ti 4 GB. How to reproduce: [deploy/triton/README.md](../deploy/triton/README.md).

| Folder | Model | Config |
| --- | --- | --- |
| `fusion/` | Camera + LiDAR (`pretrained/bevfusion-det.pth`) | `configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml` |
| `camera-only/` | Camera only (`pretrained/camera-only-det.pth`) | `configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml` |

Each model folder holds the following files:

| File | Contents |
| --- | --- |
| `offline-test.log` | Output of `tools/test.py --eval bbox`. It gives mAP, NDS, the TP errors and per-class AP. |
| `triton-eval.log` | The same metrics, computed on the boxes the Triton server returned (`eval_triton_results.py`). |
| `vis/sample_XXX.jpg` | Detections drawn by `deploy/triton/visualize.py`. Predictions use class colours (score ≥ 0.3) and ground truth is white. |
| `vram.log` (fusion) | GPU memory sampled during the offline run. |

The raw detections (`triton_val.pkl`, `offline.pkl`) are not committed. To regenerate them, run `client.py --all --out ...`.

## Summary

| | Camera-only | Fusion offline | Fusion via Triton | Fusion via Triton, flip TTA |
| --- | --- | --- | --- | --- |
| mAP (10 classes) | 0.335 | 0.584 | 0.584 | 0.596 |
| mAP (7 classes present in mini val) | 0.479 | 0.834 | 0.835 | 0.852 |
| NDS | 0.383 | 0.585 | 0.583 | 0.596 |
| mATE (m) | 0.70 | 0.40 | 0.40 | 0.40 |

Flip TTA runs 4 passes per request (2.2 s instead of 0.79 s). Its runs are in `fusion/tta/`; see the TTA section of [deploy/triton/README.md](../deploy/triton/README.md).

## Per-class AP

| Class | GT objects in mini val | Camera-only | Fusion offline | Fusion via Triton | Flip TTA |
| --- | --- | --- | --- | --- | --- |
| car | 2056 | 0.565 | 0.926 | 0.926 | 0.932 |
| truck | 122 | 0.527 | 0.824 | 0.814 | 0.862 |
| bus | 41 | 0.634 | 0.994 | 0.994 | 0.993 |
| pedestrian | 1260 | 0.463 | 0.927 | 0.926 | 0.932 |
| motorcycle | 233 | 0.449 | 0.731 | 0.729 | 0.813 |
| bicycle | 44 | 0.119 | 0.539 | 0.552 | 0.559 |
| traffic_cone | 37 | 0.593 | 0.897 | 0.904 | 0.870 |
| trailer | 0 | 0 | 0 | 0 | 0 |
| construction_vehicle | 0 | 0 | 0 | 0 | 0 |
| barrier | 0 | 0 | 0 | 0 | 0 |

How to read these numbers:

- **Three classes have AP 0 because mini val contains no objects of those classes.** The evaluation still divides by all 10 classes, which pulls the headline mAP down. These numbers are not comparable with the full-val figures in the main README (6019 samples).
- **Some classes have very few objects.** Bus (41 objects) and traffic_cone (37) are too small to read much into. Car and pedestrian, with more than 1000 objects each, are the reliable rows.
- **Camera-only and fusion via Triton.** Camera-only through Triton matches the offline run exactly. Fusion through Triton differs by up to 0.01 per class: `tools/test.py` samples 9 of 10 LiDAR sweeps at random, and `client.py` takes the first 9.
