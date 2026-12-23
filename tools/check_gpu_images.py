"""Compare GPU image preprocessing (Triton gpu_images.py) with the PIL pipeline.

Runs on a GPU inside the Triton or BEVFusion image:

    python tools/check_gpu_images.py --samples 10

For each camera image it reports, in 0-255 pixel levels:
  decode   GPU path's decoded pixels vs PIL, before resizing (expected 0);
  resize   torch bicubic-antialias vs PIL resize, both from the PIL-decoded image;
  total    full GPU path vs full PIL path, after crop (what the model sees);
and checks that img_aug_matrix is identical. It also times both paths.
"""

import argparse
import io
import os
import pickle
import sys
import time

import numpy as np
import torch
from PIL import Image

from mmdet3d.datasets.pipelines.transforms_3d import ImageAug3D, ImageNormalize

sys.path.insert(0, "deploy/triton/model_repository/bevfusion/1")
from gpu_images import GpuImagePreprocessor  # noqa: E402

# test-time image steps of the nuScenes BEVFusion configs
AUG = dict(final_dim=[256, 704], resize_lim=[0.48, 0.48], bot_pct_lim=[0.0, 0.0],
           rot_lim=[0.0, 0.0], rand_flip=False, is_train=False)
NORM = dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def path(p):
    return os.path.join("data/nuscenes", p.replace("\\", "/").split("data/nuscenes/", 1)[1])


def cpu_pipeline(encoded):
    images = [Image.open(io.BytesIO(b)).convert("RGB") for b in encoded]
    data = {"img": images, "ori_shape": images[0].size}
    data = ImageAug3D(**AUG)(data)
    data = ImageNormalize(**NORM)(data)
    return data["img"], data["img_aug_matrix"]


def levels(normalised):
    """Undo Normalize: back to 0-255 levels, [N, 3, H, W]."""
    mean = torch.tensor(NORM["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(NORM["std"]).view(1, 3, 1, 1)
    return (normalised * std + mean) * 255


def stats(a, b):
    d = (a.float() - b.float()).abs()
    return d.mean().item(), d.max().item(), (d > 1.5).float().mean().item() * 100


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=10)
    args = parser.parse_args()

    device = torch.device("cuda", 0)
    gpu = GpuImagePreprocessor(AUG, NORM, device)
    with open("data/nuscenes/nuscenes_infos_val.pkl", "rb") as f:
        infos = pickle.load(f)["infos"]

    rows, t_cpu, t_gpu = [], [], []
    for n, i in enumerate(np.linspace(0, len(infos) - 1, args.samples).astype(int)):
        encoded = []
        for cam in infos[i]["cams"].values():
            with open(path(cam["data_path"]), "rb") as f:
                encoded.append(f.read())

        t0 = time.perf_counter()
        cpu_imgs, cpu_mats = cpu_pipeline(encoded)
        t_cpu.append(time.perf_counter() - t0)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        decoded = gpu.decode(encoded)
        gpu_imgs, gpu_mats = gpu.transform(decoded)
        torch.cuda.synchronize()
        t_gpu.append(time.perf_counter() - t0)

        for a, b in zip(cpu_mats, gpu_mats):
            if not np.array_equal(np.asarray(a, dtype=np.float32), b):
                raise SystemExit(f"img_aug_matrix differs on sample {i}:\n{a}\n{b}")

        pil = [torch.from_numpy(np.asarray(Image.open(io.BytesIO(e)).convert("RGB"))).permute(2, 0, 1)
               for e in encoded]
        dec = stats(torch.stack(decoded).cpu(), torch.stack(pil))
        # resize only: feed the PIL-decoded pixels through the GPU transform
        res_imgs, _ = gpu.transform([p.to(device) for p in pil])
        res = stats(levels(torch.stack(res_imgs).cpu()), levels(torch.stack(cpu_imgs)))
        tot = stats(levels(torch.stack(gpu_imgs).cpu()), levels(torch.stack(cpu_imgs)))
        rows.append((dec, res, tot))
        print(f"sample {i}: decode mean {dec[0]:.3f} max {dec[1]:.0f} | resize mean {res[0]:.3f} max {res[1]:.1f} | "
              f"total mean {tot[0]:.3f} max {tot[1]:.1f} (>1.5 levels: {tot[2]:.2f}% of values)")

    r = np.array([[x for part in row for x in part] for row in rows])
    print(f"\nimg_aug_matrix identical for all {len(rows) * 6} images.")
    print("mean abs difference in 0-255 levels: "
          f"decode {r[:, 0].mean():.3f}, resize {r[:, 3].mean():.3f}, total {r[:, 6].mean():.3f}; "
          f"max total {r[:, 7].max():.1f}")
    print(f"time per sample (6 images), first excluded: PIL {np.mean(t_cpu[1:]) * 1000:.1f} ms, "
          f"GPU {np.mean(t_gpu[1:]) * 1000:.1f} ms")


if __name__ == "__main__":
    main()
