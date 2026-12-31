"""Convert Argoverse 2 logs (tools/download_av2.py) to the nuScenes layout BEVFusion reads.

    python tools/convert_av2.py --raw D:/vinfast/av2/raw --out D:/vinfast/av2/nuscenes-format

The result can replace data/nuscenes for training and evaluation. What changes:

- LiDAR frame: x right, y forward, z up, 1.84 m above the ground, as in nuScenes.
  Only the upper of the two 32-beam LiDARs is used, and its intensity is scaled
  by 0.4 to match the median in nuScenes.
- Cameras: the 7 ring images become 6 undistorted 1600x900 views. The rear view
  is put together from the two rear cameras.
- Classes: mapped as in CLASSES below. Classes without a counterpart (stroller,
  bollard, ...) are kept under their own name, which training and scoring ignore.

To fine-tune on it, mount the output folder over data/nuscenes in the container,
copy nuscenes_dbinfos_train.pkl into it (loaded, but not used) and mount maps:

    python tools/finetune.py <config> --load-from base.pth --out av2.pth \\
        --freeze encoders.camera --epochs 2 --lr 2e-5 gt_paste_stop_epoch=0 \\
        model.encoders.lidar.voxelize.max_voxels=[100000,160000]
"""
import argparse
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

CLASSES = {
    "REGULAR_VEHICLE": "car", "BOX_TRUCK": "truck", "TRUCK": "truck", "TRUCK_CAB": "truck",
    "LARGE_VEHICLE": "truck", "BUS": "bus", "SCHOOL_BUS": "bus", "ARTICULATED_BUS": "bus",
    "VEHICULAR_TRAILER": "trailer", "MOTORCYCLE": "motorcycle", "BICYCLE": "bicycle",
    "PEDESTRIAN": "pedestrian", "CONSTRUCTION_CONE": "traffic_cone",
}
HEIGHT, GROUND, INTENSITY = 1.84, -0.37, 0.4  # GROUND: height of the road in the AV2 car frame
WIDTH, TALL = 1600, 900
VIEWS = {  # name: (source cameras, focal length)
    "CAM_FRONT": (["ring_front_center"], 1810), "CAM_FRONT_RIGHT": (["ring_front_right"], 1300),
    "CAM_FRONT_LEFT": (["ring_front_left"], 1300), "CAM_BACK": (["ring_rear_left", "ring_rear_right"], 800),
    "CAM_BACK_LEFT": (["ring_side_left"], 1300), "CAM_BACK_RIGHT": (["ring_side_right"], 1300),
}
SWEEPS = 5


def matrix(row):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([row.qx, row.qy, row.qz, row.qw]).as_matrix()
    m[:3, 3] = row.tx_m, row.ty_m, row.tz_m
    return m


def wxyz(rotation):
    x, y, z, w = Rotation.from_matrix(rotation).as_quat()
    return [w, x, y, z]


# nuScenes-like LiDAR frame -> AV2 car frame
LIDAR = np.array([[0, 1, 0, 1.35], [-1, 0, 0, 0], [0, 0, 1, HEIGHT + GROUND], [0, 0, 0, 1.0]])
FLOOR = np.eye(4)  # AV2 car frame -> the same on the ground, as the nuScenes car frame
FLOOR[2, 3] = -GROUND


class View:
    """A pinhole camera cut out of one or two distorted ones."""

    def __init__(self, sources, focal, sensors, intrinsics):
        self.sources = sources
        self.K = np.array([[focal, 0, WIDTH / 2], [0, focal, TALL / 2], [0, 0, 1.0]])
        poses = [matrix(sensors.loc[s]) for s in sources]
        self.pose = poses[0].copy()
        if len(sources) > 1:  # looks straight back, from between the two cameras
            self.pose[:3, :3] = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0.0]])
            self.pose[:3, 3] = np.mean([p[:3, 3] for p in poses], axis=0)
        u, v = np.meshgrid(np.arange(WIDTH), np.arange(TALL))
        rays = np.stack([(u - WIDTH / 2) / focal, (v - TALL / 2) / focal, np.ones_like(u, float)], -1)
        self.maps, off = [], []
        for name, pose in zip(sources, poses):
            ray = rays @ (pose[:3, :3].T @ self.pose[:3, :3]).T
            x, y = ray[..., 0] / ray[..., 2], ray[..., 1] / ray[..., 2]
            cam, r2 = intrinsics.loc[name], x ** 2 + y ** 2
            bend = 1 + r2 * (cam.k1 + r2 * (cam.k2 + r2 * cam.k3))
            px, py = cam.fx_px * x * bend + cam.cx_px, cam.fy_px * y * bend + cam.cy_px
            behind = (ray[..., 2] <= 0.1) | (r2 > 1)
            self.maps.append(np.where(behind[None], -1e4, np.stack([py, px])))
            outside = (px < 0) | (px > cam.width_px - 1) | (py < 0) | (py > cam.height_px - 1)
            off.append(np.where(behind | outside, np.inf, r2))
        self.pick = np.argmin(off, axis=0)

    def draw(self, images):
        out = np.zeros((TALL, WIDTH, 3), np.uint8)
        for i, image in enumerate(images):
            use = self.pick == i
            for c in range(3):
                out[use, c] = map_coordinates(image[..., c], self.maps[i][:, use], order=1)
        return out


def read_lidar(path):
    d = pd.read_feather(path)
    d = d[d.laser_number < 32]
    points = d[["x", "y", "z"]].to_numpy(float)
    points = (points - LIDAR[:3, 3]) @ LIDAR[:3, :3]
    return np.column_stack([points, d.intensity * INTENSITY, np.zeros(len(d))]).astype(np.float32)


def count_inside(points, boxes, yaw):
    """Points in each box; boxes are centre + width, length, height."""
    counts = []
    for box, a in zip(boxes, yaw):
        p = points[:, :3] - box[:3]
        along, across = p[:, 0] * np.cos(a) + p[:, 1] * np.sin(a), p[:, 1] * np.cos(a) - p[:, 0] * np.sin(a)
        counts.append(((abs(along) < box[4] / 2) & (abs(across) < box[3] / 2) & (abs(p[:, 2]) < box[5] / 2)).sum())
    return np.array(counts, int)


def labels(annotations, stamp, poses, points):
    now = annotations[annotations.timestamp_ns == stamp]
    to_lidar = np.linalg.inv(LIDAR)
    centre = now[["tx_m", "ty_m", "tz_m"]].to_numpy(float) @ to_lidar[:3, :3].T + to_lidar[:3, 3]
    turn = Rotation.from_quat(now[["qx", "qy", "qz", "qw"]].to_numpy(float)) if len(now) else None
    yaw = (turn.as_euler("zyx")[:, 0] if len(now) else np.zeros(0)) + np.pi / 2
    size = now[["width_m", "length_m", "height_m"]].to_numpy(float)
    velocity = np.full((len(now), 2), np.nan)
    for i, track in enumerate(now.track_uuid):  # from the positions half a second before and after
        t = annotations[(annotations.track_uuid == track) & (abs(annotations.timestamp_ns - stamp) < 0.55e9)]
        first, last = t.iloc[t.timestamp_ns.argmin()], t.iloc[t.timestamp_ns.argmax()]
        dt = (last.timestamp_ns - first.timestamp_ns) / 1e9
        if dt > 0.15:
            a, b = (poses[x.timestamp_ns] @ [x.tx_m, x.ty_m, x.tz_m, 1] for x in (first, last))
            velocity[i] = ((b - a)[:3] / dt @ poses[stamp][:3, :3] @ LIDAR[:3, :3])[:2]
    # the box yaw convention of tools/data_converter/nuscenes_converter.py
    boxes = np.column_stack([centre, size, -yaw - np.pi / 2])
    inside = count_inside(points, boxes, yaw)
    return dict(gt_boxes=boxes, gt_names=np.array([CLASSES.get(c, c.lower()) for c in now.category], dtype="<U24"),
                gt_velocity=velocity, num_lidar_pts=inside, valid_flag=inside > 0)


def convert(job):
    raw, out, name, stamps = job
    log = raw / name
    short = name.split("/")[1][:8]
    sensors = pd.read_feather(log / "calibration/egovehicle_SE3_sensor.feather").set_index("sensor_name")
    intrinsics = pd.read_feather(log / "calibration/intrinsics.feather").set_index("sensor_name")
    poses = pd.read_feather(log / "city_SE3_egovehicle.feather")
    poses = {row.timestamp_ns: matrix(row) for row in poses.itertuples()}
    annotations = pd.read_feather(log / "annotations.feather")
    views = {k: View(s, f, sensors, intrinsics) for k, (s, f) in VIEWS.items()}
    lidar = sorted(int(p.stem) for p in (log / "sensors/lidar").iterdir())
    images = {s: np.array(sorted(int(p.stem) for p in (log / "sensors/cameras" / s).iterdir()))
              for v in views.values() for s in v.sources}

    def lidar_file(stamp):
        file = out / "sweeps/LIDAR_TOP" / f"av2-{short}__LIDAR_TOP__{stamp}.pcd.bin"
        points = read_lidar(log / "sensors/lidar" / f"{stamp}.feather")
        points.tofile(file)
        return "./data/nuscenes/" + file.relative_to(out).as_posix(), points

    infos = []
    for stamp in stamps:
        world = poses[stamp]
        path, points = lidar_file(stamp)
        sweeps = []
        for old in [t for t in lidar if stamp - 0.45e9 < t < stamp][::-1]:
            move = np.linalg.inv(world @ LIDAR) @ poses[old] @ LIDAR
            sweeps.append(dict(data_path=lidar_file(old)[0], timestamp=old // 1000,
                               sensor2lidar_rotation=move[:3, :3], sensor2lidar_translation=move[:3, 3]))
        cams = {}
        for view_name, view in views.items():
            used = [images[s][abs(images[s] - stamp).argmin()] for s in view.sources]
            cameras = log / "sensors/cameras"
            pixels = [np.asarray(Image.open(cameras / s / f"{t}.jpg")) for s, t in zip(view.sources, used)]
            file = out / "samples" / view_name / f"av2-{short}__{view_name}__{stamp}.jpg"
            Image.fromarray(view.draw(pixels)).save(file, quality=92)
            move = np.linalg.inv(world @ LIDAR) @ poses[used[0]] @ view.pose
            ego = FLOOR @ view.pose
            cams[view_name] = dict(
                data_path="./data/nuscenes/" + file.relative_to(out).as_posix(), type=view_name,
                sensor2ego_translation=ego[:3, 3].tolist(), sensor2ego_rotation=wxyz(ego[:3, :3]),
                sensor2lidar_rotation=move[:3, :3], sensor2lidar_translation=move[:3, 3],
                cam_intrinsic=view.K, timestamp=int(used[0] // 1000))
        ego = FLOOR @ LIDAR
        token = f"av2-{short}-{stamp}"
        infos.append(dict(
            lidar_path=path, token=token, prev_token=infos[-1]["token"] if infos else "", sweeps=sweeps, cams=cams,
            lidar2ego_translation=ego[:3, 3].tolist(), lidar2ego_rotation=wxyz(ego[:3, :3]),
            ego2global_translation=world[:3, 3].tolist(), ego2global_rotation=wxyz(world[:3, :3]),
            timestamp=stamp // 1000, **labels(annotations, stamp, poses, points)))
    return name.split("/")[0], infos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--logs", type=int, help="convert only the first logs (for a test)")
    args = ap.parse_args()
    for folder in ["sweeps/LIDAR_TOP"] + [f"samples/{v}" for v in VIEWS]:
        (args.out / folder).mkdir(parents=True, exist_ok=True)
    index = list(json.loads((args.raw / "keyframes.json").read_text()).items())[:args.logs]
    found = {"train": [], "val": []}
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (split, infos) in enumerate(pool.map(convert, [(args.raw, args.out, *x) for x in index])):
            found[split] += infos
            print(f"{i + 1}/{len(index)} logs", flush=True)
    for split, infos in found.items():
        with open(args.out / f"nuscenes_infos_{split}.pkl", "wb") as f:
            pickle.dump(dict(infos=infos, metadata=dict(version="v1.0-av2")), f)
        names, counts = np.unique(np.concatenate([i["gt_names"][i["valid_flag"]] for i in infos] or [[]]),
                                  return_counts=True)
        print(split, len(infos), "samples", dict(zip(names.tolist(), counts.tolist())))


if __name__ == "__main__":
    main()
