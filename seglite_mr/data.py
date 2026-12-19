"""Training data: random crops from the 3 mm MR cache + GPU augmentation."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .preprocess import AIR, normalize


class CropDataset(Dataset):
    """Yields oversized crops (int16 scaled intensity, uint8 labels); the GPU does the rest.

    `fg_prob` of the crops are centred on a voxel of a structure: the structure
    is drawn first (uniformly, or with `class_weights` to favour the ones the
    model is worst at), then a case that contains it.  The rest are random.
    """

    def __init__(self, root, split="train", crop=(160, 144, 176), length=100000, fg_prob=0.5,
                 class_weights=None, classes=None):
        self.root = Path(root)
        index = json.loads((self.root / "index.json").read_text())["cases"]
        self.cases = [c for c in index.values() if c["split"] == split]
        self.crop = np.array(crop)
        self.length = length
        self.fg_prob = fg_prob
        by_class = {}
        for i, c in enumerate(self.cases):
            for k in c["locs"]:
                by_class.setdefault(int(k), []).append(i)
        self.class_ids = sorted(k for k in by_class if classes is None or k in classes)
        self.by_class = [by_class[k] for k in self.class_ids]
        w = np.ones(len(self.class_ids)) if class_weights is None else \
            np.array([class_weights[k - 1] for k in self.class_ids], dtype=float)
        self.class_p = w / w.sum()

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        rng = np.random.default_rng()
        if rng.random() < self.fg_prob:
            k = rng.choice(len(self.class_ids), p=self.class_p)
            case = self.cases[self.by_class[k][rng.integers(len(self.by_class[k]))]]
            pts = case["locs"][str(self.class_ids[k])]
            center = np.array(pts[rng.integers(len(pts))]) + rng.integers(-24, 25, 3)
        else:
            case = self.cases[rng.integers(len(self.cases))]
            center = None
        img = np.load(self.root / f"{case['id']}_img.npy", mmap_mode="r")
        lab = np.load(self.root / f"{case['id']}_lab.npy", mmap_mode="r")
        shape = np.array(img.shape)
        if center is None:
            center = np.array([rng.integers(0, s) for s in shape])
        # keep the crop inside the volume where the volume is big enough
        lo = center - self.crop // 2
        lo = np.where(shape >= self.crop, np.clip(lo, 0, np.maximum(shape - self.crop, 0)),
                      -((self.crop - shape) // 2))
        hi = lo + self.crop
        src = tuple(slice(max(l, 0), min(h, s)) for l, h, s in zip(lo, hi, shape))
        dst = tuple(slice(max(-l, 0), max(-l, 0) + (s.stop - s.start)) for l, s in zip(lo, src))
        x = np.zeros(self.crop, dtype=np.int16)
        y = np.zeros(self.crop, dtype=np.uint8)
        x[dst] = img[src]
        y[dst] = lab[src]
        return torch.from_numpy(x), torch.from_numpy(y)


def _rotation(angles: torch.Tensor) -> torch.Tensor:
    """(B,3) Euler angles -> (B,3,3)."""
    c, s = angles.cos(), angles.sin()
    one, zero = torch.ones_like(c[:, 0]), torch.zeros_like(c[:, 0])
    rx = torch.stack([one, zero, zero, zero, c[:, 0], -s[:, 0], zero, s[:, 0], c[:, 0]], 1).view(-1, 3, 3)
    ry = torch.stack([c[:, 1], zero, s[:, 1], zero, one, zero, -s[:, 1], zero, c[:, 1]], 1).view(-1, 3, 3)
    rz = torch.stack([c[:, 2], -s[:, 2], zero, s[:, 2], c[:, 2], zero, zero, zero, one], 1).view(-1, 3, 3)
    return rz @ ry @ rx


@torch.no_grad()
def gpu_augment(x: torch.Tensor, y: torch.Tensor, out_size, train: bool = True, fov_prob: float = 0.0):
    """x: (B,X,Y,Z) int16 scaled intensity, y: (B,X,Y,Z) uint8 -> normalised (B,1,*out), long (B,*out).

    Spatial: random rotation (+-20 deg) and isotropic scaling (0.75-1.3), sampled
    straight into the final crop.  No mirroring: left/right are different labels.
    Intensity: bias field, noise, brightness, contrast, gamma, simulated low resolution.
    """
    B, dev = x.shape[0], x.device
    x = normalize(x)[:, None]
    y = y[:, None].float()
    pre = torch.tensor(x.shape[2:], device=dev, dtype=torch.float32)
    out = torch.tensor(out_size, device=dev, dtype=torch.float32)
    if train:
        do_rot = (torch.rand(B, 1, device=dev) < 0.4).float()
        do_scale = (torch.rand(B, device=dev) < 0.4).float()
        angles = (torch.rand(B, 3, device=dev) * 2 - 1) * math.radians(20) * do_rot
        scale = 1 + do_scale * (torch.exp(torch.empty(B, device=dev).uniform_(math.log(0.75), math.log(1.3))) - 1)
    else:
        angles = torch.zeros(B, 3, device=dev)
        scale = torch.ones(B, device=dev)
    # grid_sample's (x,y,z) is our (Z,Y,X): work in that order
    A = scale[:, None, None] * _rotation(angles)
    theta = torch.zeros(B, 3, 4, device=dev)
    theta[:, :, :3] = (2 / pre.flip(0))[None, :, None] * A * (out.flip(0) / 2)[None, None, :]
    grid = F.affine_grid(theta, (B, 1, *out_size), align_corners=False)
    x = F.grid_sample(x - AIR, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + AIR
    y = F.grid_sample(y, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    if train and fov_prob > 0:
        # Simulate small fields of view: keep a random box of the crop, the rest becomes air.
        # (At inference small scans are centred in air; the instance norms must cope with it.)
        for i in range(B):
            if torch.rand(()) < fov_prob:
                keep = torch.ones(out_size, dtype=torch.bool, device=dev)
                for ax, n in enumerate(out_size):
                    size = int(n * float(torch.empty(()).uniform_(0.4, 1.0)))
                    lo = int(torch.randint(0, n - size + 1, ()))
                    idx = [slice(None)] * 3
                    idx[ax] = slice(0, lo)
                    keep[tuple(idx)] = False
                    idx[ax] = slice(lo + size, n)
                    keep[tuple(idx)] = False
                x[i, 0][~keep] = AIR
                y[i, 0][~keep] = 0
    if train:
        def pick(p):
            return (torch.rand(B, 1, 1, 1, 1, device=dev) < p).float()

        def uni(a, b):
            return torch.empty(B, 1, 1, 1, 1, device=dev).uniform_(a, b)

        # smooth multiplicative bias field (coil shading), applied to the signal above the padding value
        if torch.rand(()) < 0.3:
            b = torch.randn(B, 1, 4, 4, 4, device=dev) * float(torch.empty(()).uniform_(0.1, 0.4))
            b = F.interpolate(b, size=tuple(out_size), mode="trilinear", align_corners=True).exp()
            x = (x - AIR) * b + AIR
        # simulated low resolution (thick slices / coarse scans)
        if torch.rand(()) < 0.25:
            f = float(torch.empty(()).uniform_(1.3, 2.5))
            small = [max(8, int(s / f)) for s in out_size]
            x = F.interpolate(F.interpolate(x, size=small, mode="trilinear"), size=tuple(out_size), mode="trilinear")
        x = x + pick(0.15) * torch.randn_like(x) * uni(0.0, 0.1)
        x = (x - AIR) * (1 + pick(0.3) * uni(-0.3, 0.3)) + AIR      # the intensity scale of MR is arbitrary
        mean = x.mean((2, 3, 4), keepdim=True)
        x = (x - mean) * (1 + pick(0.15) * uni(-0.25, 0.25)) + mean
        # gamma on the [0,1]-rescaled intensities
        lo, hi = x.amin((2, 3, 4), keepdim=True), x.amax((2, 3, 4), keepdim=True)
        g = torch.exp(pick(0.3) * uni(math.log(0.6), math.log(1.7)))
        x = ((x - lo) / (hi - lo + 1e-6)).clamp_min(0).pow(g) * (hi - lo) + lo
    return x, y[:, 0].long()
