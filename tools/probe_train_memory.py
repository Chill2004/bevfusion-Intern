"""Measure peak GPU memory of BEVFusion training steps, with optional freezing.

Runs a few real training iterations: the train dataset with its augmentations
(including ObjectPaste from the GT database), forward with losses, backward and
an optimizer step. Prints the peak memory and the losses. For checking what fits
on a small GPU before launching tools/train.py.

    python tools/probe_train_memory.py <config> --load-from pretrained/bevfusion-det.pth \
        --freeze encoders.camera.backbone --iters 6

--freeze takes module paths (as in model.named_modules()). Frozen modules get
requires_grad=False and stay in eval mode, so BatchNorm statistics are not
updated. --with-cp turns on gradient checkpointing in the Swin backbone.
--mem-fraction caps PyTorch's share of GPU memory (see the option's help).
Extra key=value options are passed to the config, as with tools/train.py.
"""

import argparse
import time

import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import build_optimizer, load_checkpoint
from torchpack.utils.config import configs

from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import recursive_eval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--load-from", default=None)
    parser.add_argument("--freeze", nargs="*", default=[])
    parser.add_argument("--with-cp", action="store_true")
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--mem-fraction", type=float, default=None,
                        help="cap PyTorch's share of GPU memory; at the cap the allocator frees cached "
                             "blocks and retries instead of growing (on WSL growing past VRAM spills to "
                             "system RAM and is very slow)")
    args, opts = parser.parse_known_args()

    configs.load(args.config, recursive=True)
    configs.update(opts)
    cfg = Config(recursive_eval(configs), filename=args.config)
    if args.with_cp:
        cfg.model.encoders.camera.backbone.with_cp = True
    torch.backends.cudnn.benchmark = False
    if args.mem_fraction:
        torch.cuda.set_per_process_memory_fraction(args.mem_fraction, 0)

    dataset = build_dataset(cfg.data.train)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=args.workers, dist=False, shuffle=True, seed=0)

    model = build_model(cfg.model)
    model.init_weights()
    if args.load_from:
        load_checkpoint(model, args.load_from, map_location="cpu")
    frozen = []
    for path in args.freeze:
        module = model.get_submodule(path)
        for p in module.parameters():
            p.requires_grad_(False)
        frozen.append(module)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    total = sum(p.numel() for p in model.parameters()) / 1e6

    model = MMDataParallel(model.cuda(), device_ids=[0])
    model.train()
    for module in frozen:
        module.eval()
    optimizer = build_optimizer(model.module, cfg.optimizer)

    print(f"trainable params {trainable:.2f} M of {total:.2f} M; frozen: {args.freeze or 'none'}; "
          f"with_cp={bool(cfg.model.encoders.camera.backbone.get('with_cp'))}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    it = iter(loader)
    for i in range(args.iters):
        data = next(it)
        t0 = time.perf_counter()
        outputs = model.train_step(data, optimizer)
        optimizer.zero_grad()
        outputs["loss"].backward()
        optimizer.step()
        torch.cuda.synchronize()
        losses = {k: round(float(v), 3) for k, v in outputs["log_vars"].items() if k == "loss" or "heatmap" in k}
        print(f"iter {i}: {time.perf_counter() - t0:.2f} s, peak allocated "
              f"{torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, reserved {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB, "
              f"{losses}", flush=True)
    print(f"RESULT peak_allocated_MiB={torch.cuda.max_memory_allocated() / 2**20:.0f} "
          f"peak_reserved_MiB={torch.cuda.max_memory_reserved() / 2**20:.0f}")


if __name__ == "__main__":
    main()
