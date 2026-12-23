"""Draw saved Triton detections on the 6 camera images and a bird's-eye view.

Reads a results pickle written by client.py --out ({sample_token: {boxes,
scores, labels}}) and the val info file; writes one PNG per sample. Runs from
the Windows dev venv (numpy, opencv, nuscenes-devkit, pyquaternion).

    python deploy/triton/visualize.py result/fusion/triton_val.pkl --index 0 5 20
    python deploy/triton/visualize.py result/camera-only/triton_val.pkl --index 0 --score 0.25

Predictions are coloured by class; ground truth is drawn in white (camera
views) and as thin white outlines (BEV).
"""

import argparse
import os
import pickle

import cv2
import numpy as np
from nuscenes.utils.data_classes import Box
from nuscenes.utils.geometry_utils import BoxVisibility, box_in_image
from pyquaternion import Quaternion

CLASSES = [
    "car", "truck", "construction_vehicle", "bus", "trailer",
    "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone",
]
# BGR, one per class
COLORS = [
    (0, 165, 255), (0, 0, 255), (0, 128, 128), (255, 0, 255), (128, 0, 128),
    (128, 128, 128), (255, 255, 0), (0, 255, 0), (255, 128, 0), (0, 255, 255),
]
CAM_ORDER = [
    "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT",
]
BEV_RANGE = 54.0  # metres, the model's point cloud range


def resolve(path, data_root):
    path = path.replace("\\", "/")
    marker = "data/nuscenes/"
    if marker in path:
        path = os.path.join(data_root, path.split(marker, 1)[1])
    return path


def to_nusc_box(box):
    """mmdet3d LiDAR box (x, y, z, w, l, h, yaw, ...) -> nuScenes Box in the LiDAR frame.

    z is used as the box centre for both predictions and ground truth: the info
    file stores the nuScenes centre, NuScenesDataset.get_ann_info reads it as
    the bottom (origin (0.5, 0.5, 0)), so the model learned to output the true
    centre in the "bottom" slot. Evaluation is unaffected (nuScenes matches on
    2D centre distance); adding h/2 here would draw boxes half a height too high.
    """
    center = np.array(box[:3], dtype=np.float64)
    quat = Quaternion(axis=[0, 0, 1], radians=-box[6] - np.pi / 2)
    return Box(center, box[3:6], quat)


def draw_cameras(info, data_root, dets, gts, scale):
    tiles = []
    for name in CAM_ORDER:
        cam = info["cams"][name]
        img = cv2.imread(resolve(cam["data_path"], data_root))
        h, w = img.shape[:2]
        K = np.array(cam["cam_intrinsic"])
        R, t = np.array(cam["sensor2lidar_rotation"]), np.array(cam["sensor2lidar_translation"])
        for boxes, color_of, thickness in ((gts, lambda _: (255, 255, 255), 1), (dets, lambda c: COLORS[c], 2)):
            for box, cls in boxes:
                b = box.copy()
                b.translate(-t)  # LiDAR frame -> camera frame
                b.rotate(Quaternion(matrix=R.T))
                if not box_in_image(b, K, (w, h), vis_level=BoxVisibility.ANY):
                    continue
                c = color_of(cls)[::-1]  # render_cv2 takes RGB and flips it to BGR itself
                b.render_cv2(img, view=K, normalize=True, colors=(c, c, c), linewidth=thickness)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
        cv2.putText(img, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(img)
    rows = [np.hstack(tiles[:3]), np.hstack(tiles[3:])]
    return np.vstack(rows)


def draw_bev(info, data_root, dets, gts, size):
    bev = np.zeros((size, size, 3), np.uint8)
    s = size / (2 * BEV_RANGE)

    def px(xy):  # nuScenes LIDAR_TOP: x to the right, y forward -> forward is image up
        return np.stack([(xy[:, 0] + BEV_RANGE) * s, (BEV_RANGE - xy[:, 1]) * s], axis=1).astype(np.int32)

    pts = np.fromfile(resolve(info["lidar_path"], data_root), dtype=np.float32).reshape(-1, 5)
    pts = pts[(np.abs(pts[:, 0]) < BEV_RANGE) & (np.abs(pts[:, 1]) < BEV_RANGE)]
    p = px(pts[:, :2])
    bev[p[:, 1].clip(0, size - 1), p[:, 0].clip(0, size - 1)] = (90, 90, 90)

    for boxes, color_of, thickness in ((gts, lambda _: (255, 255, 255), 1), (dets, lambda c: COLORS[c], 2)):
        for box, cls in boxes:
            corners = box.bottom_corners()[:2].T  # 4 x 2
            poly = px(corners)
            cv2.polylines(bev, [poly], True, color_of(cls), thickness)
            front = px(corners[:2].mean(0, keepdims=True))[0]  # heading tick
            centre = px(box.center[None, :2])[0]
            cv2.line(bev, tuple(centre), tuple(front), color_of(cls), thickness)
    cv2.circle(bev, (size // 2, size // 2), 4, (0, 0, 255), -1)  # ego vehicle
    return bev


def legend(width, n_det, n_gt, score):
    bar = np.zeros((40, width, 3), np.uint8)
    x = 10
    text = f"pred (score>={score}): {n_det}   GT: {n_gt} (white)   "
    cv2.putText(bar, text, (x, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    x += cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0][0]
    for name, c in zip(CLASSES, COLORS):
        cv2.rectangle(bar, (x, 12), (x + 18, 30), c, -1)
        cv2.putText(bar, name, (x + 24, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        x += 24 + cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] + 16
    return bar


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", help="pickle from client.py --out")
    parser.add_argument("--index", type=int, nargs="+", default=[0], help="sample indices in the val info file")
    parser.add_argument("--score", type=float, default=0.3)
    parser.add_argument("--data-root", default="data/nuscenes")
    parser.add_argument("--infos", default="data/nuscenes/nuscenes_infos_val.pkl")
    parser.add_argument("--out", default=None, help="output folder (default: <results dir>/vis)")
    parser.add_argument("--scale", type=float, default=0.4, help="camera image scale")
    args = parser.parse_args()

    with open(args.results, "rb") as f:
        results = pickle.load(f)
    with open(args.infos, "rb") as f:
        infos = pickle.load(f)["infos"]
    out_dir = args.out or os.path.join(os.path.dirname(args.results), "vis")
    os.makedirs(out_dir, exist_ok=True)

    for idx in args.index:
        info = infos[idx]
        res = results[info["token"]]
        keep = res["scores"] >= args.score
        dets = [(to_nusc_box(b), int(l)) for b, l in zip(res["boxes"][keep], res["labels"][keep])]
        mask = info["valid_flag"] & np.isin(info["gt_names"], CLASSES)
        gts = [(to_nusc_box(b), CLASSES.index(n)) for b, n in zip(info["gt_boxes"][mask], info["gt_names"][mask])]

        cams = draw_cameras(info, args.data_root, dets, gts, args.scale)
        bev = draw_bev(info, args.data_root, dets, gts, cams.shape[0])
        panel = np.hstack([cams, bev])
        panel = np.vstack([panel, legend(panel.shape[1], len(dets), len(gts), args.score)])
        path = os.path.join(out_dir, f"sample_{idx:03d}.jpg")
        cv2.imwrite(path, panel, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"{path}: {len(dets)} predictions, {len(gts)} GT")


if __name__ == "__main__":
    main()
