"""Per-class AP with numpy only, to screen a candidate before the full evaluation.

Follows the nuScenes definition (greedy matching at 0.5, 1, 2 and 4 m) except
that objects in bicycle racks are not filtered out, so bicycle and motorcycle
differ slightly from the official AP. Use it to compare two models on the same
samples, not to report scores.
"""
import numpy as np
from gate import CLASSES
from pyquaternion import Quaternion

RANGE = {"car": 50, "truck": 50, "bus": 50, "trailer": 50, "construction_vehicle": 50,
         "pedestrian": 40, "motorcycle": 40, "bicycle": 40, "traffic_cone": 30, "barrier": 30}
DISTS = (0.5, 1.0, 2.0, 4.0)


def match_sample(info, pred, near=0, far=np.inf):
    """Per class: number of objects, scores (descending), and a TP flag per distance.

    Only objects and boxes between near and far metres from the car count.
    """
    rot = Quaternion(info["lidar2ego_rotation"]).rotation_matrix
    shift = np.array(info["lidar2ego_translation"])

    def ego_range(xyz):
        return np.linalg.norm((xyz @ rot.T + shift)[:, :2], axis=1)

    gt_ok = info["valid_flag"]
    gt_xyz, gt_names = info["gt_boxes"][gt_ok][:, :3], info["gt_names"][gt_ok]
    gt_far, pred_far = ego_range(gt_xyz), ego_range(pred["boxes"][:, :3])
    out = []
    for c, name in enumerate(CLASSES):
        gt = gt_xyz[(gt_names == name) & (gt_far >= near) & (gt_far < min(far, RANGE[name]))][:, :2]
        keep = (pred["labels"] == c) & (pred_far >= near) & (pred_far < min(far, RANGE[name]))
        order = np.argsort(-pred["scores"][keep], kind="stable")
        scores, xy = pred["scores"][keep][order], pred["boxes"][keep][order][:, :2]
        tp = np.zeros((len(DISTS), len(scores)), bool)
        if len(gt) and len(scores):
            dist = np.linalg.norm(xy[:, None] - gt[None], axis=2)
            for d, limit in enumerate(DISTS):
                free = np.ones(len(gt), bool)
                for i in range(len(scores)):
                    row = np.where(free, dist[i], np.inf)
                    j = row.argmin()
                    if row[j] < limit:
                        tp[d, i], free[j] = True, False
        out.append((len(gt), scores, tp))
    return out


def average_precision(n_gt, scores, tp):
    """Mean AP over the four distances, as in nuScenes calc_ap."""
    if n_gt == 0:
        return np.nan
    if len(scores) == 0:
        return 0.0
    tp = tp[:, np.argsort(-scores, kind="stable")]
    hits = np.cumsum(tp, axis=1)
    precision = hits / np.arange(1, len(scores) + 1)
    grid = np.linspace(0, 1, 101)
    aps = []
    for h, p in zip(hits, precision):
        curve = np.interp(grid, h / n_gt, p, right=0)[11:] - 0.1
        aps.append(np.clip(curve, 0, None).mean() / 0.9)
    return float(np.mean(aps))


def class_aps(scenes, picked):
    """AP per class over the picked scenes (a scene may be picked twice)."""
    aps = []
    for c in range(len(CLASSES)):
        parts = [scenes[s][c] for s in picked]
        aps.append(average_precision(sum(p[0] for p in parts),
                                     np.concatenate([p[1] for p in parts]),
                                     np.concatenate([p[2] for p in parts], axis=1)))
    return np.array(aps)


def by_scene(infos, preds):
    groups = []
    for info in infos:
        if not info["prev_token"]:
            groups.append([])
        groups[-1].append(match_sample(info, preds[info["token"]]))
    return [[(sum(s[c][0] for s in g), np.concatenate([s[c][1] for s in g]),
              np.concatenate([s[c][2] for s in g], axis=1)) for c in range(len(CLASSES))]
            for g in groups]
