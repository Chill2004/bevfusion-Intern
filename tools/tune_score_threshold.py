"""Pick score thresholds for served detections: precision / recall / F1 per class.

mAP and NDS integrate over every score, so they do not say which threshold to
use downstream. This script matches predictions to ground truth the way
nuScenes does at one distance (greedy by score, same class, BEV centre
distance <= --dist), within nuScenes' per-class detection ranges, and sweeps
the score threshold.

It reports a single global threshold and per-class thresholds that maximise F1.
Thresholds chosen and scored on the same samples look better than they are,
so it also cross-validates over scenes: thresholds tuned on all scenes but one
are scored on the held-out scene.

    python tools/tune_score_threshold.py result/fusion/profiling/gpu-images.pkl

Runs from the Windows dev venv (numpy only).
"""
import argparse
import json
import pickle

import numpy as np

CLASSES = [
    "car", "truck", "construction_vehicle", "bus", "trailer",
    "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone",
]
# nuScenes detection config (detection_cvpr_2019): objects beyond these are not evaluated.
CLASS_RANGE = {"car": 50, "truck": 50, "bus": 50, "trailer": 50, "construction_vehicle": 50,
               "pedestrian": 40, "motorcycle": 40, "bicycle": 40, "traffic_cone": 30, "barrier": 30}
THRESHOLDS = np.round(np.arange(0.05, 0.91, 0.01), 2)


def scenes_of(infos):
    """Scene index per sample: a sample without a previous one starts a scene."""
    scene, out = -1, []
    for info in infos:
        if not info.get("prev_token"):
            scene += 1
        out.append(scene)
    return np.array(out)


def match_counts(infos, results, dist):
    """For every sample and class: GT count, and (score, is_tp) of each prediction in range.

    Matching is greedy by score over all predictions, so a prediction's TP flag does not
    depend on the threshold: raising it only drops the lowest-scoring ones.
    """
    per_sample = []
    for info in infos:
        r = results[info["token"]]
        mask = np.isin(info["gt_names"], CLASSES) & info["valid_flag"]
        gt_xy, gt_cls = info["gt_boxes"][mask][:, :2], np.array([CLASSES.index(n) for n in info["gt_names"][mask]])
        boxes, scores, labels = r["boxes"], r["scores"], r["labels"]
        rng = np.array([CLASS_RANGE[CLASSES[l]] for l in labels])
        keep = np.hypot(boxes[:, 0], boxes[:, 1]) <= rng
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        gt_rng = np.array([CLASS_RANGE[CLASSES[c]] for c in gt_cls])
        in_range = np.hypot(gt_xy[:, 0], gt_xy[:, 1]) <= gt_rng if len(gt_cls) else np.zeros(0, bool)
        gt_xy, gt_cls = gt_xy[in_range], gt_cls[in_range]

        sample = {}
        for c in range(len(CLASSES)):
            g = gt_xy[gt_cls == c]
            idx = np.flatnonzero(labels == c)
            idx = idx[np.argsort(-scores[idx], kind="stable")]
            used = np.zeros(len(g), bool)
            tp = np.zeros(len(idx), bool)
            for k, i in enumerate(idx):
                if not len(g):
                    break
                d = np.hypot(*(g - boxes[i, :2]).T)
                d[used] = np.inf
                j = int(np.argmin(d))
                if d[j] <= dist:
                    used[j], tp[k] = True, True
            sample[c] = (len(g), scores[idx], tp)
        per_sample.append(sample)
    return per_sample


def prf(samples, c, thr):
    """Precision, recall, F1 and counts of class c over the given samples at threshold thr."""
    n_gt = tp = fp = 0
    for s in samples:
        g, sc, t = s[c]
        keep = sc >= thr
        n_gt += g
        tp += int(t[keep].sum())
        fp += int((~t[keep]).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / n_gt if n_gt else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f, tp, fp, n_gt


def overall(samples, thr_of):
    """Micro-averaged precision / recall / F1 over classes, each class at thr_of[c]."""
    tp = fp = n_gt = 0
    for c in range(len(CLASSES)):
        _, _, _, t, f, g = prf(samples, c, thr_of[c])
        tp, fp, n_gt = tp + t, fp + f, n_gt + g
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / n_gt if n_gt else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def best_global(samples):
    f1 = [overall(samples, [t] * len(CLASSES))[2] for t in THRESHOLDS]
    return float(THRESHOLDS[int(np.argmax(f1))]), f1


def best_per_class(samples, fallback):
    """Per-class F1-maximising thresholds; classes with no GT keep the fallback."""
    out = []
    for c in range(len(CLASSES)):
        if not sum(s[c][0] for s in samples):
            out.append(fallback)
            continue
        f1 = [prf(samples, c, t)[2] for t in THRESHOLDS]
        out.append(float(THRESHOLDS[int(np.argmax(f1))]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", help="pickle from deploy/triton/client.py --out")
    parser.add_argument("--infos", default="data/nuscenes/nuscenes_infos_val.pkl")
    parser.add_argument("--dist", type=float, default=2.0, help="match distance in metres")
    parser.add_argument("--baseline", type=float, default=0.3, help="threshold to compare against")
    parser.add_argument("--json", help="write the chosen thresholds and the sweep here")
    args = parser.parse_args()

    with open(args.infos, "rb") as f:
        infos = pickle.load(f)["infos"]
    with open(args.results, "rb") as f:
        results = pickle.load(f)
    samples = match_counts(infos, results, args.dist)
    scene = scenes_of(infos)
    n_cls = len(CLASSES)

    g_thr, g_curve = best_global(samples)
    c_thr = best_per_class(samples, g_thr)

    print(f"{len(samples)} samples, {scene.max() + 1} scenes, match distance {args.dist} m\n")
    print("Chosen on all samples (optimistic):")
    for name, thr in ((f"fixed {args.baseline}", [args.baseline] * n_cls), (f"global {g_thr}", [g_thr] * n_cls),
                      ("per class", c_thr)):
        p, r, f = overall(samples, thr)
        print(f"  {name:<14} precision {p:.3f}  recall {r:.3f}  F1 {f:.3f}")

    print(f"\n{'class':<22}{'GT':>5}{'thr':>7}{'prec':>7}{'recall':>8}{'F1':>7}   at {args.baseline}: prec / recall / F1")
    for c, name in enumerate(CLASSES):
        p, r, f, _, _, g = prf(samples, c, c_thr[c])
        if not g:
            continue
        p0, r0, f0, *_ = prf(samples, c, args.baseline)
        print(f"{name:<22}{g:>5}{c_thr[c]:>7.2f}{p:>7.3f}{r:>8.3f}{f:>7.3f}   {p0:.3f} / {r0:.3f} / {f0:.3f}")

    print("\nCross-validated by scene (tune on the other scenes, score on the held-out one):")
    folds = []
    for s in range(scene.max() + 1):
        train = [x for x, k in zip(samples, scene) if k != s]
        test = [x for x, k in zip(samples, scene) if k == s]
        gt_, _ = best_global(train)
        ct_ = best_per_class(train, gt_)
        row = {"scene": s, "samples": len(test), "global_thr": gt_,
               "fixed": overall(test, [args.baseline] * n_cls),
               "global": overall(test, [gt_] * n_cls),
               "per_class": overall(test, ct_)}
        folds.append(row)
        print(f"  held-out scene {s} ({len(test)} samples): F1 fixed {row['fixed'][2]:.3f} | "
              f"global {gt_} {row['global'][2]:.3f} | per class {row['per_class'][2]:.3f}")

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"match_dist": args.dist, "global_threshold": g_thr,
                       "per_class_threshold": dict(zip(CLASSES, c_thr)),
                       "global_sweep": {"threshold": THRESHOLDS.tolist(), "f1": [round(v, 4) for v in g_curve]},
                       "cross_validation": folds}, f, indent=1)
        print("\nwrote", args.json)


if __name__ == "__main__":
    main()
