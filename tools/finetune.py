"""Fine-tune a BEVFusion checkpoint on one small GPU.

    python tools/finetune.py <config> --load-from base.pth --out new.pth

tools/train.py cannot do this on 4 GB: it has no way to freeze modules or cap
memory. Here batch size is 1, precision FP32, and the modules in --freeze (the
Swin backbone by default) stay as they are. BatchNorm statistics are frozen
too, because a batch of one sample would ruin them. The default learning rate
is the config's (batch 32) scaled down to batch 1.

Writes the checkpoint and, beside it, a .train.json with the settings and
losses. Stops without a checkpoint if a loss or gradient is not finite.
Extra key=value options are passed to the config, as with tools/train.py.
"""
import argparse
import json
import math
import os
import random
import time

import mmcv
import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import build_optimizer, load_checkpoint, save_checkpoint
from torch.nn.modules.batchnorm import _BatchNorm
from torchpack.utils.config import configs

from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import recursive_eval


def lr_factor(step, total, warmup):
    """Linear warm-up, then a cosine down to 0."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def allocate_state(optimizer, params):
    """Create gradients and optimizer state before the first step.

    Created later, they would land between temporary blocks and split the
    memory up, and a large allocation then fails with over 1 GB still free.
    """
    for p in params:
        p.grad = torch.zeros_like(p)
    for group in optimizer.param_groups:
        group["lr"] = 0.0  # so this step changes no weight
    optimizer.step()
    for state in optimizer.state.values():
        state["step"] = torch.zeros_like(state["step"])


def match_sweeps(pipeline, reference):
    """Merge as many LiDAR sweeps as at inference. The detection config trains on a single one (sweeps_num: 0)."""
    sweeps = next(t.sweeps_num for t in reference if t.type == "LoadPointsFromMultiSweeps")
    for t in pipeline:
        if t.type == "LoadPointsFromMultiSweeps":
            t.sweeps_num = sweeps
    return sweeps


def without_radar(pipeline, ann_file):
    """Drop the radar steps if the data has no radar. The config loads it even for models that do not use it."""
    if "radars" in mmcv.load(ann_file)["infos"][0]:
        return pipeline
    pipeline = [t for t in pipeline if t.type != "LoadRadarPointsMultiSweeps"]
    for t in pipeline:
        if t.type == "Collect3D":
            t["keys"] = [k for k in t["keys"] if k != "radar"]
    return pipeline


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--load-from", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--iters", type=int, help="stop after this many steps instead (for a quick test)")
    ap.add_argument("--lr", type=float, default=6e-6)
    ap.add_argument("--freeze", nargs="*", default=["encoders.camera.backbone"])
    ap.add_argument("--mem-fraction", type=float, default=0.88,
                    help="share of GPU memory PyTorch may use; on WSL more would spill into slow system RAM")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args, opts = ap.parse_known_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction, 0)

    configs.load(args.config, recursive=True)
    configs.update(opts)
    cfg = Config(recursive_eval(configs), filename=args.config)
    cfg.model.encoders.camera.backbone.init_cfg = None  # the checkpoint has these weights
    train = cfg.data.train
    if train.type == "CBGSDataset":  # class balancing would repeat rare samples; use each one once
        train = train.dataset
    sweeps = match_sweeps(train.pipeline, cfg.data.val.pipeline)
    train.pipeline = without_radar(train.pipeline, train.ann_file)
    dataset = build_dataset(train)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=args.workers,
                              dist=False, shuffle=True, seed=args.seed)

    model = build_model(cfg.model)
    load_checkpoint(model, args.load_from, map_location="cpu", strict=True)
    still = [model.get_submodule(path) for path in args.freeze]
    for module in still:
        module.requires_grad_(False)
    still += [m for m in model.modules() if isinstance(m, _BatchNorm)]
    model = MMDataParallel(model.cuda(), device_ids=[0])
    model.train()
    for module in still:
        module.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    cfg.optimizer.lr = args.lr
    optimizer = build_optimizer(model.module, cfg.optimizer)
    allocate_state(optimizer, params)

    total = args.iters or args.epochs * len(loader)
    warmup = max(1, total // 10)
    print(f"{len(dataset)} samples, {total} steps, {sum(p.numel() for p in params) / 1e6:.1f} M trainable "
          f"parameters, frozen: {args.freeze}", flush=True)
    losses, step, epoch, skipped, start = [], 0, 0, 0, time.time()
    while step < total:
        dataset.set_epoch(epoch)
        for data in loader:
            for group in optimizer.param_groups:
                group["lr"] = args.lr * lr_factor(step, total, warmup)
            optimizer.zero_grad(set_to_none=False)
            torch.cuda.empty_cache()  # start every step with unfragmented memory
            try:
                loss = model.train_step(data, optimizer)["loss"]
                loss.backward()
            except torch.cuda.OutOfMemoryError:  # a sample with unusually many points
                loss = None  # frees the graph
                skipped += 1
                print(f"step {step}: out of memory, sample skipped ({skipped} so far)", flush=True)
                if skipped > max(1, 0.02 * total):
                    raise SystemExit("too many samples do not fit; lower model.encoders.lidar.voxelize.max_voxels")
                continue
            norm = torch.nn.utils.clip_grad_norm_(params, cfg.optimizer_config.grad_clip.max_norm)
            if not (torch.isfinite(loss) and torch.isfinite(norm)):
                raise SystemExit(f"step {step}: loss {loss.item()}, gradient norm {norm.item()}; no checkpoint written")
            optimizer.step()
            losses.append(loss.item())
            step += 1
            if step % 20 == 0 or step == total:
                print(f"step {step}/{total}  loss {np.mean(losses[-20:]):.3f}  "
                      f"{(time.time() - start) / step:.2f} s/step  "
                      f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
            if step == total:
                break
        epoch += 1

    tenth = max(1, total // 10)
    record = {
        "dataset": train.ann_file, "samples": len(dataset), "lidar_sweeps": sweeps + 1, "steps": total, "lr": args.lr,
        "skipped_out_of_memory": skipped, "frozen": args.freeze, "seed": args.seed, "options": opts,
        "loss_first": round(float(np.mean(losses[:tenth])), 4),
        "loss_last": round(float(np.mean(losses[-tenth:])), 4),
        "minutes": round((time.time() - start) / 60, 1),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "losses": [round(x, 4) for x in losses],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_checkpoint(model, args.out, meta={k: v for k, v in record.items() if k != "losses"})
    with open(os.path.splitext(args.out)[0] + ".train.json", "w") as f:
        json.dump(record, f, indent=1)
    print(f"saved {args.out}: mean loss {record['loss_first']} -> {record['loss_last']}")


if __name__ == "__main__":
    main()
