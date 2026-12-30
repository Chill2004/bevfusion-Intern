"""Send one nuScenes sample to the BEVFusion model on Triton and print the boxes.

Needs only numpy, pyquaternion and tritonclient (requirements-dev-win.txt), so
it runs from the Windows dev venv without mmdet3d.

    python deploy/triton/client.py --index 0
    python deploy/triton/client.py --index 0 --camera-only   # camera-only model
    python deploy/triton/client.py --all --out result/fusion/triton_val.pkl

Inputs are built exactly like NuScenesDataset.get_data_info and the test
pipeline's LoadPointsFromFile / LoadPointsFromMultiSweeps (9 sweeps), from the
info file written by tools/create_data.py.
"""

import argparse
import json
import os
import pickle
import time

import numpy as np
import tritonclient.http as httpclient
from pyquaternion import Quaternion

CLASSES = [
    "car", "truck", "construction_vehicle", "bus", "trailer",
    "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone",
]
SWEEPS = 9


def resolve(path, data_root):
    # Info files store paths like ./data/nuscenes/samples/...
    path = path.replace("\\", "/")
    marker = "data/nuscenes/"
    if marker in path:
        path = os.path.join(data_root, path.split(marker, 1)[1])
    return path


def load_points(info, data_root):
    """Keyframe + up to 9 sweeps, column 4 = time lag (s), as in the test pipeline."""
    points = np.fromfile(resolve(info["lidar_path"], data_root), dtype=np.float32).reshape(-1, 5)
    points[:, 4] = 0
    merged = [points]
    ts = info["timestamp"] / 1e6
    sweeps = info["sweeps"][:SWEEPS]
    for sweep in sweeps:
        sp = np.fromfile(resolve(sweep["data_path"], data_root), dtype=np.float32).reshape(-1, 5)
        close = (np.abs(sp[:, 0]) < 1.0) & (np.abs(sp[:, 1]) < 1.0)
        sp = sp[~close].copy()
        sp[:, :3] = sp[:, :3] @ sweep["sensor2lidar_rotation"].T + sweep["sensor2lidar_translation"]
        sp[:, 4] = ts - sweep["timestamp"] / 1e6
        merged.append(sp)
    if not sweeps:  # pad_empty_sweeps=True: repeat the keyframe without close points
        close = (np.abs(points[:, 0]) < 1.0) & (np.abs(points[:, 1]) < 1.0)
        merged += [points[~close]] * SWEEPS
    return np.concatenate(merged).astype(np.float32)


def build_inputs(info, data_root, with_points, fault=None):
    """fault: optional sensor fault to simulate (mlops/scenarios.py)."""
    if fault:
        info = fault.info(info)
    lidar2ego = np.eye(4, dtype=np.float32)
    lidar2ego[:3, :3] = Quaternion(info["lidar2ego_rotation"]).rotation_matrix
    lidar2ego[:3, 3] = info["lidar2ego_translation"]

    images, mats = [], {k: [] for k in ("CAMERA_INTRINSICS", "CAMERA2EGO", "LIDAR2CAMERA", "LIDAR2IMAGE", "CAMERA2LIDAR")}
    for cam in info["cams"].values():
        with open(resolve(cam["data_path"], data_root), "rb") as f:
            images.append(f.read())

        r = np.linalg.inv(cam["sensor2lidar_rotation"])
        t = cam["sensor2lidar_translation"] @ r.T
        lidar2camera = np.eye(4, dtype=np.float32)
        lidar2camera[:3, :3] = r.T
        lidar2camera[3, :3] = -t
        lidar2camera = lidar2camera.T

        intrinsics = np.eye(4, dtype=np.float32)
        intrinsics[:3, :3] = cam["cam_intrinsic"]

        camera2ego = np.eye(4, dtype=np.float32)
        camera2ego[:3, :3] = Quaternion(cam["sensor2ego_rotation"]).rotation_matrix
        camera2ego[:3, 3] = cam["sensor2ego_translation"]

        camera2lidar = np.eye(4, dtype=np.float32)
        camera2lidar[:3, :3] = cam["sensor2lidar_rotation"]
        camera2lidar[:3, 3] = cam["sensor2lidar_translation"]

        mats["CAMERA_INTRINSICS"].append(intrinsics)
        mats["CAMERA2EGO"].append(camera2ego)
        mats["LIDAR2CAMERA"].append(lidar2camera)
        mats["LIDAR2IMAGE"].append(intrinsics @ lidar2camera)
        mats["CAMERA2LIDAR"].append(camera2lidar)

    if fault:
        images = fault.images(images)
    inputs = []
    img = httpclient.InferInput("IMAGES", [len(images)], "BYTES")
    img.set_data_from_numpy(np.array(images, dtype=np.object_))
    inputs.append(img)
    for name, value in mats.items():
        arr = np.stack(value).astype(np.float32)
        t = httpclient.InferInput(name, list(arr.shape), "FP32")
        t.set_data_from_numpy(arr)
        inputs.append(t)
    t = httpclient.InferInput("LIDAR2EGO", [4, 4], "FP32")
    t.set_data_from_numpy(lidar2ego)
    inputs.append(t)
    if with_points:
        pts = load_points(info, data_root)
        if fault:
            pts = fault.points(pts)
        t = httpclient.InferInput("POINTS", list(pts.shape), "FP32")
        t.set_data_from_numpy(pts)
        inputs.append(t)
    return inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="localhost:8000")
    parser.add_argument("--model", default="bevfusion")
    parser.add_argument("--data-root", default="data/nuscenes")
    parser.add_argument("--info", default="data/nuscenes/nuscenes_infos_val.pkl")
    parser.add_argument("--index", type=int, default=0, help="sample index in the info file")
    parser.add_argument("--all", action="store_true", help="run every sample in the info file")
    parser.add_argument("--camera-only", action="store_true", help="do not send POINTS")
    parser.add_argument("--score", type=float, default=0.3, help="print boxes above this score")
    parser.add_argument("--out", help="save raw results (token -> boxes/scores/labels) to a pickle")
    parser.add_argument("--stats", help="save the request latencies (ms) to this JSON file")
    args = parser.parse_args()

    with open(args.info, "rb") as f:
        infos = pickle.load(f)["infos"]
    indices = range(len(infos)) if args.all else [args.index]

    client = httpclient.InferenceServerClient(args.url, network_timeout=300, connection_timeout=60)
    if not client.is_model_ready(args.model):
        raise SystemExit(f"model '{args.model}' is not ready on {args.url}")
    outputs = [httpclient.InferRequestedOutput(n) for n in ("BOXES", "SCORES", "LABELS")]

    saved, latencies, prep = {}, [], []
    for i in indices:
        info = infos[i]
        t0 = time.perf_counter()
        inputs = build_inputs(info, args.data_root, with_points=not args.camera_only)
        prep.append(time.perf_counter() - t0)
        start = time.perf_counter()
        res = client.infer(args.model, inputs, outputs=outputs)
        latencies.append(time.perf_counter() - start)
        boxes, scores, labels = res.as_numpy("BOXES"), res.as_numpy("SCORES"), res.as_numpy("LABELS")
        saved[info["token"]] = dict(boxes=boxes, scores=scores, labels=labels)

        keep = scores >= args.score
        print(f"[{i}] token={info['token']} boxes={len(scores)} above {args.score}: {keep.sum()} "
              f"(request {latencies[-1] * 1000:.0f} ms, reading inputs {prep[-1] * 1000:.0f} ms)")
        if not args.all:
            print(f"{'class':<22}{'score':>6}  {'x':>7}{'y':>7}{'z':>6}  {'dx':>5}{'dy':>5}{'dz':>5}  {'yaw':>6}")
            for b, s, l in sorted(zip(boxes[keep], scores[keep], labels[keep]), key=lambda r: -r[1]):
                print(f"{CLASSES[l]:<22}{s:6.2f}  {b[0]:7.1f}{b[1]:7.1f}{b[2]:6.1f}  "
                      f"{b[3]:5.1f}{b[4]:5.1f}{b[5]:5.1f}  {b[6]:6.2f}")
            gt = info["gt_names"][info["valid_flag"]] if "valid_flag" in info else info["gt_names"]
            names, counts = np.unique(gt, return_counts=True)
            print("ground truth:", ", ".join(f"{n} {c}" for n, c in zip(names, counts)))

    if len(latencies) > 1:
        print(f"{len(latencies)} samples, mean request latency {np.mean(latencies) * 1000:.0f} ms "
              f"(first {latencies[0] * 1000:.0f} ms), mean time reading inputs {np.mean(prep) * 1000:.0f} ms")
    if args.stats:
        with open(args.stats, "w") as f:
            json.dump({"latency_ms": [round(x * 1000, 1) for x in latencies]}, f)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "wb") as f:
            pickle.dump(saved, f)
        print("saved", args.out)


if __name__ == "__main__":
    main()
