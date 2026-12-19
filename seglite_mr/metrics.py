"""Dice and normalised surface Dice (NSD) per class for integer label maps."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .labels import NUM_CLASSES


def dice_per_class(pred, gt, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """Dice for classes 0..num_classes-1; NaN where the class is absent from the ground truth."""
    pred = torch.as_tensor(pred).flatten().long()
    gt = torch.as_tensor(gt).flatten().long()
    inter = torch.bincount(gt[pred == gt], minlength=num_classes).float()
    ps = torch.bincount(pred, minlength=num_classes).float()
    gs = torch.bincount(gt, minlength=num_classes).float()
    d = 2 * inter / (ps + gs).clamp_min(1)
    d[gs == 0] = float("nan")
    return d


def _surface(mask: torch.Tensor) -> torch.Tensor:
    """Voxels of a boolean (X,Y,Z) mask that have a 6-neighbour outside it."""
    m = F.pad(mask, (1, 1, 1, 1, 1, 1))
    inner = (m[2:, 1:-1, 1:-1] & m[:-2, 1:-1, 1:-1] & m[1:-1, 2:, 1:-1] & m[1:-1, :-2, 1:-1]
             & m[1:-1, 1:-1, 2:] & m[1:-1, 1:-1, :-2])
    return mask & ~inner


def _ball(spacing, tol: float, device) -> torch.Tensor:
    r = [int(tol // s) for s in spacing]
    ax = [torch.arange(-k, k + 1, device=device, dtype=torch.float32) * s for k, s in zip(r, spacing)]
    d2 = ax[0][:, None, None] ** 2 + ax[1][None, :, None] ** 2 + ax[2][None, None, :] ** 2
    return (d2 <= tol * tol + 1e-6).float()[None, None]


@torch.no_grad()
def nsd_per_class(pred, gt, spacing, tol: float = 3.0, num_classes: int = NUM_CLASSES, device="cpu"):
    """Normalised surface Dice at tolerance `tol` (mm) for classes 1..num_classes-1.

    NSD = (pred surface within tol of the GT surface + GT surface within tol of the
    pred surface) / (both surfaces).  Voxel-based: a surface is the set of mask
    voxels with a 6-neighbour outside, and "within tol" is a dilation by a ball
    of radius tol in mm.  NaN where the class is absent from the ground truth.
    Returns a list of length num_classes-1.
    """
    from scipy import ndimage

    pred, gt = np.asarray(pred), np.asarray(gt)
    ball = _ball(spacing, tol, device)
    r = [k // 2 for k in ball.shape[2:]]
    box_g = ndimage.find_objects(gt, max_label=num_classes - 1)
    box_p = ndimage.find_objects(pred, max_label=num_classes - 1)
    out = []
    for c in range(1, num_classes):
        bg, bp = box_g[c - 1], box_p[c - 1]
        if bg is None:
            out.append(float("nan"))
            continue
        if bp is None:
            out.append(0.0)
            continue
        sl = tuple(slice(max(0, min(a.start, b.start) - k - 1), min(n, max(a.stop, b.stop) + k + 1))
                   for a, b, k, n in zip(bg, bp, r, gt.shape))
        g = torch.from_numpy(gt[sl] == c).to(device)
        p = torch.from_numpy(pred[sl] == c).to(device)
        sg, sp = _surface(g), _surface(p)
        near_g = F.conv3d(sg[None, None].float(), ball, padding=r)[0, 0] > 0
        near_p = F.conv3d(sp[None, None].float(), ball, padding=r)[0, 0] > 0
        hit = (sp & near_g).sum() + (sg & near_p).sum()
        out.append(float(hit / (sp.sum() + sg.sum()).clamp_min(1)))
    return out
