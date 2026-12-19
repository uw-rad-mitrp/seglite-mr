"""MR pre-processing: the resampling of SegLite-CT plus an intensity scale that does not depend on units.

MR intensities have no physical unit, so every volume is first mapped to [0, 1] between its 0.5th and
99.5th percentiles (found on the native grid).  The same function builds the training cache and runs
at inference time.
"""
from __future__ import annotations

import torch

from .resample import SPACING, resample_image, resample_labels, target_shape  # noqa: F401

Q = 10000.0               # the training cache stores round(unit intensity * Q) as int16
MEAN, STD = 0.25, 0.25    # unit intensity -> network input
AIR = (0.0 - MEAN) / STD  # network input value of the padding


@torch.no_grad()
def to_unit(vol: torch.Tensor, max_samples: int = 2_000_000) -> torch.Tensor:
    """(X,Y,Z) volume in arbitrary units -> float32 in [0, 1], robust to a few very bright voxels."""
    vol = vol.float()
    flat = vol.flatten()
    step = max(1, flat.numel() // max_samples)
    sample = flat[::step]
    sample = sample[torch.isfinite(sample)]
    lo, hi = torch.quantile(sample, torch.tensor([0.005, 0.995], device=sample.device)).tolist()
    if hi <= lo:
        hi = lo + 1.0
    return ((torch.nan_to_num(vol, nan=lo) - lo) / (hi - lo)).clamp_(0, 1)


def normalize_unit(u: torch.Tensor) -> torch.Tensor:
    return (u.float() - MEAN) / STD


def normalize(x: torch.Tensor) -> torch.Tensor:
    """Cache values (unit intensity * Q) -> network input."""
    return (x.float() / Q - MEAN) / STD
