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

| | Camera-only | Fusion offline | Fusion via Triton |
| --- | --- | --- | --- |
| mAP (10 classes) | 0.335 | 0.584 | 0.584 |
| mAP (7 classes present in mini val) | 0.479 | 0.834 | 0.835 |
| NDS | 0.383 | 0.585 | 0.583 |
| mATE (m) | 0.70 | 0.40 | 0.40 |

## Per-class AP

| Class | GT objects in mini val | Camera-only | Fusion offline | Fusion via Triton |
| --- | --- | --- | --- | --- |
| car | 2056 | 0.565 | 0.926 | 0.926 |
| truck | 122 | 0.527 | 0.824 | 0.814 |
| bus | 41 | 0.634 | 0.994 | 0.994 |
| pedestrian | 1260 | 0.463 | 0.927 | 0.926 |
| motorcycle | 233 | 0.449 | 0.731 | 0.729 |
| bicycle | 44 | 0.119 | 0.539 | 0.552 |
| traffic_cone | 37 | 0.593 | 0.897 | 0.904 |
| trailer | 0 | 0 | 0 | 0 |
| construction_vehicle | 0 | 0 | 0 | 0 |
| barrier | 0 | 0 | 0 | 0 |

How to read these numbers:

- **Three classes have AP 0 because mini val contains no objects of those classes.** The evaluation still divides by all 10 classes, which pulls the headline mAP down. These numbers are not comparable with the full-val figures in the main README (6019 samples).
- **Some classes have very few objects.** Bus (41 objects) and traffic_cone (37) are too small to read much into. Car and pedestrian, with more than 1000 objects each, are the reliable rows.
- **Camera-only and fusion via Triton.** Camera-only through Triton matches the offline run exactly. Fusion through Triton differs by up to 0.01 per class: `tools/test.py` samples 9 of 10 LiDAR sweeps at random, and `client.py` takes the first 9.

## Score threshold

mAP and NDS do not depend on a score threshold, but anything that uses the boxes does. `tools/tune_score_threshold.py` sweeps the threshold and reports precision, recall and F1:

- A prediction is a true positive when it has the same class as a ground-truth box and their centres are at most 2 m apart. Matching is greedy by score.
- Only objects within nuScenes' detection range for their class are counted.
- Thresholds tuned on all 81 samples look better than they are. So the script also tunes on one of the 2 scenes and scores on the other.

| Model | F1 at 0.3 | Best global threshold (all samples) | F1 there | Cross-validated F1: fixed 0.3 → tuned global |
| --- | --- | --- | --- | --- |
| Fusion | 0.879 | 0.20 | 0.888 | scene 0: 0.866 → 0.864, scene 1: 0.889 → 0.898 |
| Camera-only | 0.673 | 0.35 | 0.692 | scene 0: 0.614 → 0.643, scene 1: 0.720 → 0.730 |
| Fusion + flip TTA | 0.882 | 0.20 | 0.895 | scene 0: 0.876 → 0.863, scene 1: 0.887 → 0.891 |

**Fusion.** F1 stays between 0.879 and 0.888 for any threshold from 0.15 to 0.30. Across scenes, tuning does not beat 0.3 reliably: it is slightly worse on one scene and slightly better on the other. Per-class thresholds overfit, for example 0.11 for bus and motorcycle, which have only 33 and 212 objects. Any value from 0.2 to 0.3 is fine; 0.25 sits in the middle. Fusion with flip TTA behaves the same way.

**Camera-only.** The best threshold is higher, 0.35. It improves F1 on both held-out scenes, by 0.029 and 0.010. Below 0.3 there are many false boxes: at 0.3 the motorcycle precision is 0.49 and the bicycle precision is 0.25.

The static results page (`deploy/triton/static_demo/`) opens each model at its suggested threshold: 0.25 for fusion and fusion + TTA, 0.35 for camera-only. The Triton server keeps `SCORE_THRESHOLD` at 0 so it returns all 200 boxes, which mAP needs; whatever uses the boxes applies the threshold.

The full logs and sweeps are in `fusion/threshold/`, `fusion/tta/threshold/` and `camera-only/threshold/`.
