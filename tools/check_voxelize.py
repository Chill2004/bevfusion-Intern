"""Check that hard_voxelize_sorted matches the deterministic CUDA op bit for bit.

Runs on a GPU inside the BEVFusion image:

    python tools/check_voxelize.py --samples 10

Uses real nuScenes-mini LiDAR (keyframe + 9 sweeps concatenated, as raw
points), in file order and shuffled, with the fusion config's voxel settings and
with small max_voxels / max_points so that both caps are exercised. Prints the
time of both implementations.
"""

import argparse
import pickle
import time

import numpy as np
import torch

from mmdet3d.ops.voxel.voxel_layer import hard_voxelize
from mmdet3d.ops.voxel.voxelize import hard_voxelize_sorted

VOXEL_SIZE = [0.075, 0.075, 0.2]
PC_RANGE = [-54.0, -54.0, -5.0, 54.0, 54.0, 3.0]


def legacy(points, voxel_size, pc_range, max_points, max_voxels):
    voxels = points.new_zeros((max_voxels, max_points, points.size(1)))
    coors = points.new_zeros((max_voxels, 3), dtype=torch.int)
    num = points.new_zeros((max_voxels,), dtype=torch.int)
    n = hard_voxelize(points, voxels, coors, num, voxel_size, pc_range, max_points, max_voxels, 3, True)
    return voxels[:n], coors[:n], num[:n]


def load(info, sweeps=9):
    def path(p):
        return "data/nuscenes/" + p.replace("\\", "/").split("data/nuscenes/", 1)[1]

    parts = [np.fromfile(path(info["lidar_path"]), dtype=np.float32).reshape(-1, 5)]
    parts += [np.fromfile(path(s["data_path"]), dtype=np.float32).reshape(-1, 5) for s in info["sweeps"][:sweeps]]
    return np.concatenate(parts)


def timed(fn, *args):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn(*args)
    torch.cuda.synchronize()
    return out, (time.perf_counter() - t0) * 1000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=10)
    args = parser.parse_args()

    with open("data/nuscenes/nuscenes_infos_val.pkl", "rb") as f:
        infos = pickle.load(f)["infos"]
    rng = np.random.default_rng(0)
    cases = [  # (max_points, max_voxels)
        (10, 160000),  # fusion config at test time
        (10, 20000),   # voxel cap reached
        (3, 160000),   # per-voxel cap reached often
    ]

    # warm up both paths (CUDA context, kernels)
    warm = torch.from_numpy(load(infos[0])).cuda()
    legacy(warm, VOXEL_SIZE, PC_RANGE, 10, 160000)
    hard_voxelize_sorted(warm, VOXEL_SIZE, PC_RANGE, 10, 160000)

    t_old, t_new, checked = [], [], 0
    for i in np.linspace(0, len(infos) - 1, args.samples).astype(int):
        pts = load(infos[i])
        for shuffled in (False, True):
            p = pts[rng.permutation(len(pts))] if shuffled else pts
            p = torch.from_numpy(np.ascontiguousarray(p)).cuda()
            for max_points, max_voxels in cases:
                a, ta = timed(legacy, p, VOXEL_SIZE, PC_RANGE, max_points, max_voxels)
                b, tb = timed(hard_voxelize_sorted, p, VOXEL_SIZE, PC_RANGE, max_points, max_voxels)
                for name, x, y in zip(("voxels", "coors", "num_points"), a, b):
                    if x.shape != y.shape or x.dtype != y.dtype or not torch.equal(x, y):
                        raise SystemExit(
                            f"MISMATCH sample {i} shuffled={shuffled} max_points={max_points} "
                            f"max_voxels={max_voxels}: {name} {tuple(x.shape)} {x.dtype} vs {tuple(y.shape)} {y.dtype}"
                        )
                checked += 1
                if (max_points, max_voxels) == cases[0] and not shuffled:
                    t_old.append(ta)
                    t_new.append(tb)
        print(f"sample {i}: {len(pts)} points, {len(a[0])} voxels (last case), identical")

    print(f"\n{checked} cases identical (voxels, coors, num_points).")
    print(f"fusion settings, file order: CUDA op {np.mean(t_old):.1f} ms, sorted {np.mean(t_new):.1f} ms per frame")


if __name__ == "__main__":
    main()
