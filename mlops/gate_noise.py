"""How much do the scores move between two equally good models?

Compares one model with others of the same quality (for example the same model
fed mirrored input) on the same samples, and bootstraps the score differences
over scenes. Scenes are resampled whole because the frames of a scene are
nearly the same picture. The spread is noise: a gate limit below it rejects
good models.

Boxes, filters and error functions are those of the nuScenes devkit, so AP and
NDS equal the official ones. Run inside the BEVFusion image with the dataset
mounted at data/nuscenes:

    python mlops/gate_noise.py <config> normal.pkl mirrored.pkl [more.pkl ...]
"""
import argparse
import os
import pickle
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate import CLASSES  # noqa: E402

DISTS = (0.5, 1.0, 2.0, 4.0)
TP_DIST = 2  # index of 2 m, the distance at which nuScenes measures the errors
ERRORS = ("trans", "scale", "orient", "vel", "attr")
UNDEFINED = {"traffic_cone": ("orient", "vel", "attr"), "barrier": ("vel", "attr")}
GRID = np.linspace(0, 1, 101)


def match(gt, pred, name):
    """One sample and class: scores (descending), TP flag per distance, errors at 2 m."""
    from nuscenes.eval.common.utils import attr_acc, scale_iou, velocity_l2, yaw_diff

    pred = sorted(pred, key=lambda b: -b.detection_score)
    tp = np.zeros((len(DISTS), len(pred)), bool)
    err = np.full((len(ERRORS), len(pred)), np.nan)
    if gt and pred:
        xy = np.array([b.translation[:2] for b in gt])
        dist = np.linalg.norm(np.array([b.translation[:2] for b in pred])[:, None] - xy[None], axis=2)
        for d, limit in enumerate(DISTS):
            free = np.ones(len(gt), bool)
            for i, p in enumerate(pred):
                row = np.where(free, dist[i], np.inf)
                j = row.argmin()
                if row[j] < limit:
                    tp[d, i], free[j] = True, False
                    if d == TP_DIST:
                        g = gt[j]
                        err[:, i] = (row[j], 1 - scale_iou(g, p),
                                     yaw_diff(g, p, period=np.pi if name == "barrier" else 2 * np.pi),
                                     velocity_l2(g, p), 1 - attr_acc(g, p))
    return len(gt), np.array([b.detection_score for b in pred]), tp, err


def cummean(x):
    """Running mean that skips NaN, as in the devkit."""
    if np.isnan(x).all():
        return np.ones(len(x))
    n = np.cumsum(~np.isnan(x))
    return np.divide(np.nancumsum(x), n, out=np.zeros(len(x)), where=n != 0)


def class_scores(parts):
    """AP and the five errors of one class, as in the devkit (accumulate, calc_ap, calc_tp)."""
    n_gt = sum(p[0] for p in parts)
    if n_gt == 0:
        return np.nan, np.full(len(ERRORS), np.nan)
    scores = np.concatenate([p[1] for p in parts])
    order = np.argsort(-scores, kind="stable")
    scores = scores[order]
    tp = np.concatenate([p[2] for p in parts], axis=1)[:, order]
    aps = []
    for flags in tp:
        if not flags.any():
            aps.append(0.0)
            continue
        hits = np.cumsum(flags)
        curve = np.interp(GRID, hits / n_gt, hits / np.arange(1, len(hits) + 1), right=0)
        aps.append(np.clip(curve[11:] - 0.1, 0, None).mean() / 0.9)
    errors = np.ones(len(ERRORS))
    flags = tp[TP_DIST]
    if flags.any():
        conf = np.interp(GRID, np.cumsum(flags) / n_gt, scores, right=0)
        last = np.flatnonzero(conf)[-1] if conf.any() else 0
        if last >= 11:
            err = np.concatenate([p[3] for p in parts], axis=1)[:, order][:, flags]
            for k, e in enumerate(err):
                curve = np.interp(conf[::-1], scores[flags][::-1], cummean(e)[::-1])[::-1]
                errors[k] = curve[11:last + 1].mean()
    return float(np.mean(aps)), errors


def score(scenes, picked):
    """[AP per class..., mAP, NDS] over the picked scenes (a scene may be picked twice)."""
    aps, errors = [], []
    for c, name in enumerate(CLASSES):
        ap, err = class_scores([scenes[s][c] for s in picked])
        for e in UNDEFINED.get(name, ()):
            err[ERRORS.index(e)] = np.nan
        aps.append(ap)
        errors.append(err)
    mean_ap = np.nanmean(aps)
    tp_scores = np.clip(1 - np.nanmean(errors, axis=0), 0, None)
    return np.array(aps + [mean_ap, (5 * mean_ap + tp_scores.sum()) / 10])


def load(config, paths):
    """Matches per model and scene, from the devkit's own filtered boxes."""
    import torch
    from mmcv import Config
    from nuscenes import NuScenes
    from nuscenes.eval.detection.evaluate import DetectionEval
    from torchpack.utils.config import configs

    from mmdet3d.core.bbox import LiDARInstance3DBoxes
    from mmdet3d.datasets import build_dataset
    from mmdet3d.utils import recursive_eval

    configs.load(config, recursive=True)
    cfg = Config(recursive_eval(configs), filename=config)
    cfg.data.test.test_mode = True
    dataset = build_dataset(cfg.data.test)
    nusc = NuScenes(version=dataset.version, dataroot=dataset.dataset_root, verbose=False)
    scene_of = {s["token"]: s["scene_token"] for s in nusc.sample}
    models = []
    for path in paths:
        with open(path, "rb") as f:
            saved = pickle.load(f)
        outputs = [dict(boxes_3d=LiDARInstance3DBoxes(torch.from_numpy(r["boxes"]), box_dim=9),
                        scores_3d=torch.from_numpy(r["scores"]),
                        labels_3d=torch.from_numpy(r["labels"]).long())
                   for r in (saved[i["token"]] for i in dataset.data_infos)]
        with tempfile.TemporaryDirectory() as tmp:
            results = dataset._format_bbox(outputs, tmp)
            ev = DetectionEval(nusc, dataset.eval_detection_configs, results, "val", tmp, verbose=False)
        scenes = {}
        for token in ev.sample_tokens:
            gt, pred = ev.gt_boxes[token], ev.pred_boxes[token]
            scenes.setdefault(scene_of[token], []).append(
                [match([b for b in gt if b.detection_name == n],
                       [b for b in pred if b.detection_name == n], n) for n in CLASSES])
        models.append([[(sum(s[c][0] for s in g), np.concatenate([s[c][1] for s in g]),
                         np.concatenate([s[c][2] for s in g], axis=1),
                         np.concatenate([s[c][3] for s in g], axis=1)) for c in range(len(CLASSES))]
                       for g in scenes.values()])
    return models, len(dataset.data_infos)


def differences(job):
    a, b, rounds, seed = job
    rng = np.random.default_rng(seed)
    picks = [rng.integers(0, len(a), len(a)) for _ in range(rounds)]
    return np.array([score(b, p) - score(a, p) for p in picks])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("normal")
    ap.add_argument("others", nargs="+", help="models of the same quality")
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    models, samples = load(args.config, [args.normal, *args.others])
    base, names = models[0], CLASSES + ["mAP", "NDS"]
    everything = range(len(base))
    first = score(base, everything)
    print(f"{samples} samples, {len(base)} scenes, {args.rounds} bootstrap rounds")
    print(f"{args.normal}: mAP {first[-2]:.4f}  NDS {first[-1]:.4f}")
    spreads, shifts = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for path, other in zip(args.others, models[1:]):
            n = args.rounds // args.workers
            d = np.concatenate(list(pool.map(differences, [(base, other, n, s) for s in range(args.workers)])))
            whole = score(other, everything)
            print(f"\n{path}: mAP {whole[-2]:.4f}  NDS {whole[-1]:.4f}")
            print(f"{'':<22}{'normal':>8}{'other':>8}{'diff':>8}{'std':>7}   middle 95%")
            for k, name in enumerate(names):
                lo, hi = np.nanpercentile(d[:, k], [2.5, 97.5])
                print(f"{name:<22}{first[k]:8.3f}{whole[k]:8.3f}{whole[k] - first[k]:+8.3f}"
                      f"{np.nanstd(d[:, k]):7.3f}   {lo:+.3f} .. {hi:+.3f}")
            spreads.append(np.nanstd(d, axis=0))
            shifts.append(whole - first)
    print(f"\n{'all pairs':<22}{'max std':>8}{'max |diff|':>12}")
    for k, name in enumerate(names):
        print(f"{name:<22}{max(s[k] for s in spreads):8.3f}{max(abs(s[k]) for s in shifts):12.3f}")


if __name__ == "__main__":
    main()
