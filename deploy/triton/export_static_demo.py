"""Export saved Triton results as a static web page that needs no server.

For every sample in the info file it writes one JPEG holding the 6 camera
images (downscaled) and a bird's-eye view of the LiDAR keyframe, plus one JSON
file with the camera calibration, the ground truth and each model's boxes.
static_demo/index.html draws the boxes on a canvas from that JSON, so the
score threshold and the model can be switched in the browser.

    python deploy/triton/export_static_demo.py --out work_dirs/web-demo \\
        --model fusion=result/fusion/profiling/gpu-images.pkl \\
        --model camera-only=result/camera-only/profiling/gpu-images.pkl \\
        --model fusion-tta=result/fusion/tta/flip4.pkl

Runs from the Windows dev venv. Only boxes with score >= --min-score are kept.
"""
import argparse
import json
import os
import pickle
import shutil

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import sys  # noqa: E402

sys.path.insert(0, HERE)
from visualize import BEV_RANGE, CAM_ORDER, CLASSES, resolve  # noqa: E402

CAM_W, CAM_H = 512, 288  # each camera tile; nuScenes images are 1600 x 900
BEV = 2 * CAM_H  # BEV tile is square, as tall as the two camera rows


def bev_background(info, data_root):
    bev = np.full((BEV, BEV, 3), (23, 18, 15), np.uint8)  # BGR of #0f1217
    s = BEV / (2 * BEV_RANGE)
    pts = np.fromfile(resolve(info["lidar_path"], data_root), dtype=np.float32).reshape(-1, 5)
    pts = pts[(np.abs(pts[:, 0]) < BEV_RANGE) & (np.abs(pts[:, 1]) < BEV_RANGE)]
    u = ((pts[:, 0] + BEV_RANGE) * s).astype(np.int32).clip(0, BEV - 1)
    v = ((BEV_RANGE - pts[:, 1]) * s).astype(np.int32).clip(0, BEV - 1)
    bev[v, u] = (150, 140, 130)
    for r in (10, 20, 30, 40, 50):  # range rings every 10 m
        cv2.circle(bev, (BEV // 2, BEV // 2), int(r * s), (60, 52, 46), 1, cv2.LINE_AA)
    return bev


def round_boxes(boxes):
    # x y z w l h yaw vx vy, centimetre / milliradian precision is plenty for drawing
    return [[round(float(v), 2) for v in b] for b in boxes]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", action="append", required=True, metavar="NAME=PICKLE",
                        help="results pickle from client.py --out; repeat for several models")
    parser.add_argument("--data-root", default="data/nuscenes")
    parser.add_argument("--infos", default="data/nuscenes/nuscenes_infos_val.pkl")
    parser.add_argument("--min-score", type=float, default=0.1)
    parser.add_argument("--quality", type=int, default=82)
    args = parser.parse_args()

    with open(args.infos, "rb") as f:
        infos = pickle.load(f)["infos"]
    models = {}
    for spec in args.model:
        name, path = spec.split("=", 1)
        with open(path, "rb") as f:
            models[name] = pickle.load(f)

    os.makedirs(os.path.join(args.out, "img"), exist_ok=True)
    samples = []
    for i, info in enumerate(infos):
        tiles, cams = [], []
        for name in CAM_ORDER:
            cam = info["cams"][name]
            img = cv2.imread(resolve(cam["data_path"], args.data_root))
            h, w = img.shape[:2]
            sx, sy = CAM_W / w, CAM_H / h
            tiles.append(cv2.resize(img, (CAM_W, CAM_H), interpolation=cv2.INTER_AREA))
            K = np.array(cam["cam_intrinsic"], dtype=np.float64)
            K[0] *= sx
            K[1] *= sy
            cams.append({"name": name, "K": np.round(K, 3).tolist(),
                         "R": np.round(np.asarray(cam["sensor2lidar_rotation"]), 6).tolist(),
                         "t": np.round(np.asarray(cam["sensor2lidar_translation"]), 4).tolist()})
        grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
        sprite = np.hstack([grid, bev_background(info, args.data_root)])
        cv2.imwrite(os.path.join(args.out, "img", f"{i:03d}.jpg"), sprite,
                    [cv2.IMWRITE_JPEG_QUALITY, args.quality])

        mask = np.isin(info["gt_names"], CLASSES)
        if "valid_flag" in info:
            mask &= info["valid_flag"]
        gt = [[CLASSES.index(n)] + b for n, b in zip(info["gt_names"][mask], round_boxes(info["gt_boxes"][mask][:, :7]))]
        preds = {}
        for name, results in models.items():
            r = results[info["token"]]
            keep = r["scores"] >= args.min_score
            preds[name] = [[int(l), round(float(s), 3)] + b for l, s, b in
                           zip(r["labels"][keep], r["scores"][keep], round_boxes(r["boxes"][keep]))]
        samples.append({"token": info["token"], "cams": cams, "gt": gt, "pred": preds})
        print(f"\r{i + 1}/{len(infos)}", end="", flush=True)
    print()

    meta = {"classes": CLASSES, "cam_size": [CAM_W, CAM_H], "bev_size": BEV, "bev_range": BEV_RANGE,
            "min_score": args.min_score, "models": list(models)}
    with open(os.path.join(args.out, "samples.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "samples": samples}, f, separators=(",", ":"))
    shutil.copy(os.path.join(HERE, "static_demo", "index.html"), os.path.join(args.out, "index.html"))
    size = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(args.out) for fn in fns)
    print(f"wrote {len(samples)} samples to {args.out} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
