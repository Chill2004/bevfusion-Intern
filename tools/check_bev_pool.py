"""Compare the two ways BEVFusion pools camera features into the BEV grid: values and speed.

Training stores the product of depth and features for ~2M points and sums it with a CUDA op.
Inference gets the same sums from a sparse matrix multiplication (vtransforms/base.py).

    python tools/check_bev_pool.py <config> <checkpoint> [--count 6]

Run it in the Triton image, with production stopped.
"""
import argparse
import time

import numpy as np
import torch
from mmcv import Config
from mmcv.runner import load_checkpoint
from torchpack.utils.config import configs

from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import recursive_eval

MATRICES = ("camera2ego", "lidar2ego", "lidar2camera", "lidar2image", "camera_intrinsics",
            "camera2lidar", "img_aug_matrix", "lidar_aug_matrix")


def dense_lift(depth, context, B):
    x = depth.unsqueeze(1) * context.unsqueeze(2)
    return x.view(B, -1, *x.shape[1:]).permute(0, 1, 3, 4, 5, 2)


def difference(a, b):
    return float((a - b).abs().mean() / b.abs().mean())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("checkpoint")
    ap.add_argument("--count", type=int, default=6)
    args = ap.parse_args()
    configs.load(args.config, recursive=True)
    cfg = Config(recursive_eval(configs), filename=args.config)
    cfg.model.train_cfg = None
    cfg.model.encoders.camera.backbone.init_cfg = None
    model = build_model(cfg.model)
    load_checkpoint(model, args.checkpoint, map_location="cpu", strict=True)
    camera = model.eval().encoders["camera"].cuda()
    transform = camera["vtransform"]
    sparse_lift = transform.lift

    dataset = build_dataset(cfg.data.test)
    times = {"dense": [], "sparse": []}
    for i in np.linspace(0, len(dataset) - 1, args.count).astype(int):
        sample = dataset[i]
        features = camera["neck"](camera["backbone"](sample["img"].data.cuda()))
        features = (features if isinstance(features, torch.Tensor) else features[0]).unsqueeze(0)
        points = sample["points"].data.cuda()
        matrices = [sample[k].data.cuda()[None] for k in MATRICES]

        def run(name):
            transform.lift = dense_lift if name == "dense" else sparse_lift
            torch.cuda.synchronize()
            start = time.perf_counter()
            # the transform changes the points in place
            out = transform(features, [points.clone()], None, *matrices, None)
            torch.cuda.synchronize()
            times[name].append((time.perf_counter() - start) * 1000)
            return out

        for name in times:
            run(name)  # warm up
            times[name].pop()
        dense, again = run("dense"), run("dense")
        sparse = [run("sparse") for _ in range(2)][0]
        print(f"sample {i}: sparse against dense {difference(sparse, dense):.1e}, "
              f"dense against itself {difference(again, dense):.1e}")
    for name, t in times.items():
        print(f"{name}: median {np.median(t):.1f} ms")


if __name__ == "__main__":
    main()
