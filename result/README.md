# Results on nuScenes val scenes

The first sections use nuScenes-mini val (81 samples). [Extended val](#extended-val) repeats the evaluation on 1169 samples with objects of all 10 classes; prefer those numbers.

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

**Fusion.** F1 stays between 0.879 and 0.888 for any threshold from 0.15 to 0.30. Across scenes, tuning does not beat 0.3 reliably: it is slightly worse on one scene and slightly better on the other. Per-class thresholds overfit, for example 0.11 for bus and motorcycle, which have only 33 and 212 objects. On these two scenes any value from 0.15 to 0.3 works. The extended val set, with 29 scenes, settles it at about 0.15 ([below](#extended-val)). Fusion with flip TTA behaves the same way here and has not been run on the extended set.

**Camera-only.** The best threshold is higher, 0.35. It improves F1 on both held-out scenes, by 0.029 and 0.010. Below 0.3 there are many false boxes: at 0.3 the motorcycle precision is 0.49 and the bicycle precision is 0.25.

The static results page (`deploy/triton/static_demo/`) opens each model at its suggested threshold: 0.15 for fusion, 0.25 for fusion + TTA, 0.35 for camera-only. The Triton server keeps `SCORE_THRESHOLD` at 0 so it returns all 200 boxes, which mAP needs; whatever uses the boxes applies the threshold.

The full logs and sweeps are in `fusion/threshold/`, `fusion/tta/threshold/` and `camera-only/threshold/`.

## Extended val

Mini val has no trailer, construction_vehicle or barrier and only 37 to 44 objects of three other classes. The extended set adds nuScenes val scenes that contain them: 26 scenes from trainval blob part 6, the 2 mini val scenes, and scene-0796, which ships with mini but belongs to the full val split. That makes 29 scenes and 1169 samples. The checkpoints were trained on the train split, so they have not seen any of these scenes.

Both models ran through Triton, and the official nuScenes evaluation scored the boxes.

| | Fusion | Camera-only |
| --- | --- | --- |
| mAP | 0.664 | 0.349 |
| NDS | 0.704 | 0.399 |
| Published on full val (6019 samples), mAP / NDS | 0.685 / 0.714 | 0.356 / 0.412 |

| Class | GT objects: mini → extended | Fusion AP: mini → extended | Camera-only AP: mini → extended |
| --- | --- | --- | --- |
| car | 2056 → 15451 | 0.926 → 0.884 | 0.565 → 0.535 |
| truck | 122 → 4322 | 0.814 → 0.622 | 0.527 → 0.321 |
| bus | 41 → 759 | 0.994 → 0.696 | 0.634 → 0.309 |
| trailer | 0 → 1685 | – → 0.409 | – → 0.158 |
| construction_vehicle | 0 → 637 | – → 0.317 | – → 0.071 |
| pedestrian | 1260 → 5097 | 0.926 → 0.897 | 0.463 → 0.376 |
| motorcycle | 233 → 253 | 0.729 → 0.715 | 0.449 → 0.459 |
| bicycle | 44 → 225 | 0.552 → 0.582 | 0.119 → 0.161 |
| traffic_cone | 37 → 1755 | 0.904 → 0.727 | 0.593 → 0.465 |
| barrier | 0 → 5392 | – → 0.793 | – → 0.633 |

- **Mini val overstated bus, truck and traffic_cone.** Bus AP drops from 0.994 to 0.696 for fusion.
- **Construction_vehicle and trailer are the weakest classes for fusion.** Mini val could not show this.
- **Motorcycle gained only 20 objects**, so it still rests mostly on mini val.
- **This is not a random sample of val.** The scenes come almost entirely from one blob part, chosen because it holds many objects of the missing classes. Compare models on it, but do not report it as a full-val score.

**Score threshold on the extended set:**

| Model | F1 at 0.3 | Best global threshold | F1 there | Held-out scenes where the tuned threshold beats 0.3 |
| --- | --- | --- | --- | --- |
| Fusion | 0.808 | 0.14 | 0.840 | 28 of 29 |
| Camera-only | 0.650 | 0.35 | 0.663 | 24 of 29 |

For fusion, the lower threshold raises recall from 0.716 to 0.829 and lowers precision from 0.926 to 0.852. Keep 0.3 where false boxes cost more than missed objects. Per-class thresholds add at most 0.005 F1, so one global value is enough.

To rebuild the set (27.5 GB download, about 8 GB kept on disk), first extract `v1.0-trainval_meta.tgz` into `<full>`:

```bash
python tools/select_val_scenes.py --root <full> --parts 6
python tools/stream_nuscenes_blob.py --root <full> --url-file link.txt --part 6   # link.txt: URL of v1.0-trainval06_blobs.tgz
python tools/make_val_subset.py --meta <full> --sources <full> data/nuscenes --out <ext>
```

Then build the info file in the `bevfusion:py310-sm75` image, with `<ext>` mounted over the dataset folder:

```bash
docker run --rm -v <repo>:/workspace/bevfusion -v <ext>:/workspace/bevfusion/data/nuscenes \
    -e PYTHONPATH=/workspace/bevfusion -w /workspace/bevfusion bevfusion:py310-sm75 \
    python tools/make_val_infos.py
```

Run `client.py --all` with `--data-root <ext> --info <ext>/nuscenes_infos_val.pkl`, and score with `eval_triton_results.py` in the same container setup. Logs are in `fusion/val-ext/` and `camera-only/val-ext/`.
