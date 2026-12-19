"""Resampling to the working resolution, as in SegLite-CT (seglite_ct/preprocess.py).

Everything the network sees is in RAS orientation at `SPACING` mm isotropic. The exact same
`resample_image` is used to build the training set and at inference time.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

SPACING = 3.0            # mm, isotropic working resolution (same as TotalSegmentator --fast)


def target_shape(shape, spacing, new_spacing=SPACING):
    return tuple(max(1, int(round(n * s / new_spacing))) for n, s in zip(shape, spacing))


def _gauss1d(sigma: float, device) -> torch.Tensor:
    r = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _smooth(vol: torch.Tensor, sigmas) -> torch.Tensor:
    """Separable Gaussian on a (1,1,X,Y,Z) tensor; sigma<=0 skips that axis."""
    for ax, s in enumerate(sigmas):
        if s <= 0:
            continue
        k = _gauss1d(s, vol.device)
        shape = [1, 1, 1, 1, 1]
        shape[2 + ax] = k.numel()
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - ax)] = pad[2 * (2 - ax) + 1] = k.numel() // 2
        vol = F.conv3d(F.pad(vol, pad, mode="replicate"), k.view(shape))
    return vol


@torch.no_grad()
def resample_image(vol: torch.Tensor, out_shape, device=None, chunk_voxels: float = 8e6) -> torch.Tensor:
    """Trilinear resampling of an (X,Y,Z) volume, Gaussian anti-aliased when shrinking.

    Equivalent to smoothing the whole volume and calling `F.interpolate(...,
    mode="trilinear", align_corners=False)`, but done in slabs along X so that
    only a slab of the (possibly huge) native volume is on `device` at a time.
    Returns a float32 tensor on `device`.
    """
    device = vol.device if device is None else device
    out_shape = tuple(int(o) for o in out_shape)
    nx, ny, nz = vol.shape
    ox, oy, oz = out_shape
    sig = [(i / o - 1) / 2 if i / o > 1.05 else 0 for i, o in zip(vol.shape, out_shape)]
    halo = max(1, int(math.ceil(3 * sig[0]))) if sig[0] > 0 else 0

    def norm_coords(n):
        return (torch.arange(n, device=device, dtype=torch.float32) + 0.5) * (2.0 / n) - 1.0

    gy, gz = norm_coords(oy), norm_coords(oz)
    out = torch.empty(out_shape, dtype=torch.float32, device=device)
    step = max(1, int(chunk_voxels // (ny * nz * nx / ox)))      # output rows per slab
    for x0 in range(0, ox, step):
        x1 = min(ox, x0 + step)
        src = (torch.arange(x0, x1, device=device, dtype=torch.float32) + 0.5) * (nx / ox) - 0.5
        a = max(0, int(math.floor(float(src[0]))))
        b = max(a + 1, min(nx, int(math.ceil(float(src[-1]))) + 1))
        a0, b0 = max(0, a - halo), min(nx, b + halo)
        v = _smooth(vol[a0:b0].to(device).float()[None, None], sig)[:, :, a - a0:b - a0]
        gx = (src - a + 0.5) * (2.0 / (b - a)) - 1.0
        grid = torch.stack(torch.broadcast_tensors(
            gz[None, None, :], gy[None, :, None], gx[:, None, None]), -1)[None]
        out[x0:x1] = F.grid_sample(v, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
    return out


@torch.no_grad()
def resample_labels(lab: torch.Tensor, out_shape, chunk: int = 8) -> torch.Tensor:
    """Resample an integer label map through one-hot trilinear interpolation.

    Much kinder to thin structures (ribs, vessels) than nearest neighbour.
    Works through the labels that are actually present, `chunk` at a time.
    """
    out_shape = tuple(out_shape)
    present = torch.unique(lab).tolist()
    best = torch.full(out_shape, -1.0, device=lab.device)
    out = torch.zeros(out_shape, dtype=torch.uint8, device=lab.device)
    for i in range(0, len(present), chunk):
        ids = present[i:i + chunk]
        oh = torch.stack([(lab == c) for c in ids])[None].float()
        p = F.interpolate(oh, size=out_shape, mode="trilinear", align_corners=False)[0]
        m, a = p.max(0)
        upd = m > best
        out[upd] = torch.tensor(ids, dtype=torch.uint8, device=lab.device)[a[upd]]
        best = torch.maximum(best, m)
    return out


#: voxels above this (HU) count as body (or table) when the field of view is cropped
BODY_HU, BODY_MARGIN_MM = -500.0, 20.0
