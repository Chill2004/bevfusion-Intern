"""Flip test-time augmentation (TTA) for BEVFusion serving.

Each pass mirrors the LiDAR scene in bird's-eye view, the way RandomFlip3D
does at training time, runs the model, and mirrors the predicted boxes back.
The camera images are not flipped: like RandomFlip3D, a pass only changes
``lidar_aug_matrix``, which the view transform uses to place camera features
(and to project points for the depth input) in the flipped BEV frame.

The passes' boxes are then merged per class: boxes whose centres are close
form one cluster, whose box is the score-weighted mean of its members and
whose score is the mean over passes of each pass's best score in it (a pass
with no box in the cluster counts as 0, so boxes that only one pass sees
lose rank).
"""
import numpy as np
import torch

# pass name -> the BEV flips it applies, in RandomFlip3D's terms:
# "horizontal" negates y, "vertical" negates x.
PASSES = {
    "none": (),
    "h": ("horizontal",),
    "v": ("vertical",),
    "hv": ("horizontal", "vertical"),
}
_AXIS = {"horizontal": 1, "vertical": 0}

# Centre distance (m) under which two boxes of a class are the same object.
# About half the closest spacing two real objects of the class have.
MERGE_RADIUS = {
    "car": 1.0,
    "truck": 1.5,
    "construction_vehicle": 1.5,
    "bus": 2.0,
    "trailer": 2.0,
    "barrier": 0.5,
    "motorcycle": 0.6,
    "bicycle": 0.6,
    "pedestrian": 0.4,
    "traffic_cone": 0.4,
}


def parse_passes(spec):
    """'none' -> []; 'flip' -> all four passes; else a comma list of names."""
    spec = (spec or "none").strip()
    if spec in ("", "none"):
        return []
    if spec == "flip":
        return list(PASSES)
    names = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [n for n in names if n not in PASSES]
    if unknown:
        raise ValueError(f"unknown TTA passes {unknown}; choose from {list(PASSES)} or 'flip'")
    return names


def flip_inputs(data, name):
    """A copy of the scattered model inputs with the pass's flips applied."""
    flips = PASSES[name]
    if not flips:
        return data
    out = dict(data)
    points = [p.clone() for p in data["points"]]
    aug = data["lidar_aug_matrix"].clone()
    for direction in flips:
        axis = _AXIS[direction]
        rot = torch.eye(3, dtype=aug.dtype, device=aug.device)
        rot[axis, axis] = -1
        for p in points:
            p[:, axis] = -p[:, axis]
        aug[:, :3, :] = rot @ aug[:, :3, :]
    out["points"] = points
    out["lidar_aug_matrix"] = aug
    return out


def unflip_boxes(boxes, name):
    """Map a pass's predicted boxes back to the unflipped frame, in place."""
    # Each flip is its own inverse; undo them in reverse order.
    for direction in reversed(PASSES[name]):
        boxes.flip(direction)
    return boxes


def merge(passes, class_names, max_boxes=500):
    """Merge per-pass (boxes [N, 9], scores [N], labels [N]) into one set.

    Boxes are [x, y, z, w, l, h, yaw, vx, vy] in the LiDAR frame.
    """
    n_pass = len(passes)
    boxes = np.concatenate([p[0] for p in passes]).reshape(-1, 9)
    scores = np.concatenate([p[1] for p in passes])
    labels = np.concatenate([p[2] for p in passes])
    pass_ids = np.concatenate([np.full(len(p[1]), i) for i, p in enumerate(passes)])

    out_boxes, out_scores, out_labels = [], [], []
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        radius = MERGE_RADIUS.get(class_names[label], 1.0)
        centres = []  # fused (x, y) of each cluster, kept from its best box
        members = []
        for i in idx:
            if centres:
                d = np.hypot(*(np.asarray(centres) - boxes[i, :2]).T)
                j = int(np.argmin(d))
                if d[j] < radius:
                    members[j].append(i)
                    continue
            centres.append(boxes[i, :2].copy())
            members.append([i])

        for group in members:
            group = np.asarray(group)
            w = scores[group]
            best = boxes[group[0]]
            fused = (boxes[group] * w[:, None]).sum(0) / w.sum()
            # Heading: average the members after turning any that point the
            # other way (yaw off by more than 90 degrees) to agree with the best box.
            yaw = boxes[group, 6]
            turn = np.cos(yaw - best[6]) < 0
            yaw = np.where(turn, yaw + np.pi, yaw)
            fused[6] = np.arctan2((w * np.sin(yaw)).sum(), (w * np.cos(yaw)).sum())
            per_pass = np.zeros(n_pass, dtype=np.float32)
            np.maximum.at(per_pass, pass_ids[group], w)
            out_boxes.append(fused)
            out_scores.append(per_pass.mean())
            out_labels.append(label)

    if not out_scores:
        return (np.zeros((0, 9), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int32))
    order = np.argsort(-np.asarray(out_scores), kind="stable")[:max_boxes]
    return (
        np.asarray(out_boxes, np.float32)[order],
        np.asarray(out_scores, np.float32)[order],
        np.asarray(out_labels, np.int32)[order],
    )


class CameraFeatureCache:
    """Reuse the camera backbone + neck output across a request's TTA passes.

    The images are the same in every pass, so only the first pass needs to run
    Swin-T and the FPN; later passes start at the view transform.
    """

    def __init__(self, modules):
        self.modules = [m for m in modules if m is not None]
        self.reuse = False
        self.values = {}
        for m in self.modules:
            m.forward = self._wrap(m, m.forward)

    def _wrap(self, module, forward):
        def cached(*args, **kwargs):
            if self.reuse and id(module) in self.values:
                return self.values[id(module)]
            value = forward(*args, **kwargs)
            self.values[id(module)] = value
            return value

        return cached

    def start_request(self):
        self.reuse = False
        self.values.clear()

    def reuse_from_now(self):
        self.reuse = True
