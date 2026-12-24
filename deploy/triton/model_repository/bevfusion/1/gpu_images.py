"""Faster test-time image steps: decode, ImageAug3D and ImageNormalize.

The CPU pipeline decodes each JPEG with PIL, resizes with PIL (Pillow >= 7
default: bicubic with antialiasing), crops, then ToTensor + Normalize, one image
after another. Here:
  * decode: still PIL, so pixels are identical, but the 6 images are decoded
    in parallel threads (PIL releases the GIL while decoding). nvJPEG through
    torchvision was tried: on a GTX 1650 Ti it was no faster (its Huffman stage
    runs on the CPU) and differed from libjpeg by up to ~25 levels at edges;
  * resize, crop, normalise: one batched torch bicubic antialiased resize (the
    filter PIL uses) on the GPU.

Pixels after resizing are not bit-identical to PIL, because PIL rounds to uint8
between its horizontal and vertical passes: mean difference ~0.14 of 255
levels, max 2 (tools/check_gpu_images.py). img_aug_matrix is computed exactly
as ImageAug3D does at test time.
"""

import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class GpuImagePreprocessor:
    def __init__(self, aug_cfg, norm_cfg, device):
        if aug_cfg.get("is_train", False):
            raise ValueError("GPU image preprocessing only implements test-time ImageAug3D")
        self.final_dim = aug_cfg["final_dim"]  # (H, W)
        self.resize = float(np.mean(aug_cfg["resize_lim"]))
        self.bot_pct = float(np.mean(aug_cfg["bot_pct_lim"]))
        self.device = device
        self.mean = torch.tensor(norm_cfg["mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(norm_cfg["std"], device=device).view(1, 3, 1, 1)
        self.pool = ThreadPoolExecutor(max_workers=6)

    @staticmethod
    def _decode_one(data):
        # same call as the CPU path in model.py: Image.open(...).convert("RGB")
        return np.asarray(Image.open(io.BytesIO(bytes(data))).convert("RGB"))

    def decode(self, encoded):
        """Encoded image bytes (any format PIL reads) -> list of uint8 [3, H, W] CUDA tensors (RGB)."""
        arrays = list(self.pool.map(self._decode_one, encoded))
        return [torch.from_numpy(a).to(self.device).permute(2, 0, 1) for a in arrays]

    def augmentation(self, W, H):
        """Test-time ImageAug3D.sample_augmentation: (resize_dims, crop)."""
        fH, fW = self.final_dim
        newW, newH = int(W * self.resize), int(H * self.resize)
        crop_h = int((1 - self.bot_pct) * newH) - fH
        crop_w = int(max(0, newW - fW) / 2)
        return (newW, newH), (crop_w, crop_h, crop_w + fW, crop_h + fH)

    def aug_matrix(self, crop):
        """ImageAug3D.img_transform's matrix with flip=False, rotate=0."""
        m = np.eye(4, dtype=np.float32)
        m[0, 0] = m[1, 1] = np.float32(self.resize)
        m[0, 3], m[1, 3] = -crop[0], -crop[1]
        return m

    def transform(self, images):
        """uint8 images -> (list of normalised float [3, fH, fW], list of img_aug_matrix)."""
        # cameras usually share a size: resize them as one batch
        sizes = {}
        for i, img in enumerate(images):
            sizes.setdefault(tuple(img.shape[-2:]), []).append(i)
        out = [None] * len(images)
        mats = [None] * len(images)
        for (H, W), idx in sizes.items():
            (newW, newH), crop = self.augmentation(W, H)
            x = torch.stack([images[i] for i in idx]).float()
            x = F.interpolate(x, size=(newH, newW), mode="bicubic", antialias=True, align_corners=False)
            x = x.round_().clamp_(0, 255)  # PIL returns uint8
            x = x[:, :, crop[1]:crop[3], crop[0]:crop[2]]
            if x.shape[-2:] != tuple(self.final_dim):
                raise ValueError(f"crop {crop} falls outside the resized {newW}x{newH} image")
            x = (x / 255.0 - self.mean) / self.std
            for j, i in enumerate(idx):
                out[i] = x[j]
                mats[i] = self.aug_matrix(crop)
        return out, mats
