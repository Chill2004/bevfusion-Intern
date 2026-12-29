"""Compare the TensorRT camera engine with PyTorch on real images: values and speed.

    python tools/check_trt_camera.py <config> <checkpoint> [--count 6]

Run it in the Triton image, with production stopped.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from mmcv import Config
from mmcv.runner import load_checkpoint
from torchpack.utils.config import configs

from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import recursive_eval

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../deploy/triton/model_repository/bevfusion/1"))
import trt_camera  # noqa: E402


@torch.no_grad()
def timed(module, x, rounds=20):
    times = []
    for _ in range(rounds + 3):
        torch.cuda.synchronize()
        t = time.perf_counter()
        module(x)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times[3:]))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("checkpoint")
    ap.add_argument("--count", type=int, default=6)
    ap.add_argument("--cache", default="work_dirs/trt_cache")
    args = ap.parse_args()
    configs.load(args.config, recursive=True)
    cfg = Config(recursive_eval(configs), filename=args.config)
    cfg.model.train_cfg = None
    cfg.model.encoders.camera.backbone.init_cfg = None
    model = build_model(cfg.model)
    load_checkpoint(model, args.checkpoint, map_location="cpu", strict=True)
    normal = trt_camera.CameraEncoder(model.encoders["camera"]).eval()
    trt_camera.replace_camera_encoder(model, cfg.image_size, args.cache)
    engine = model.encoders["camera"]["backbone"]
    normal.cuda()

    dataset = build_dataset(cfg.data.test)
    worst = 0.0
    for i in np.linspace(0, len(dataset) - 1, args.count).astype(int):
        x = dataset[i]["img"].data.cuda()
        a, b = normal(x), engine(x)
        error = (a - b).abs()
        worst = max(worst, (error.mean() / a.abs().mean()).item())
        print(f"sample {i}: mean |feature| {a.abs().mean():.4f}, mean error {error.mean():.2e}, "
              f"max error {error.max():.2e}, finite {bool(torch.isfinite(b).all())}")
    print(f"worst mean relative error {worst:.2e}")
    print(f"PyTorch {timed(normal, x):.1f} ms, TensorRT {timed(engine, x):.1f} ms")


if __name__ == "__main__":
    main()
