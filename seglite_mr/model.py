"""Compact dilated-convolution segmentation network.

TotalSegmentator uses a 6-stage nnU-Net (~31 M parameters) that reaches its
receptive field by downsampling five times and decoding all the way back up
with wide skip connections.  This network gets its receptive field from
*dilation* instead:

    stem   (full res, 16 ch)  ── one 3x3x3 conv ───────────────────────┐
    enc    (1/2 res,  32 ch)  ── one residual block ────────────┐      │
    trunk  (1/4 res,  96 ch)  ── residual blocks, dilation      │      │
                                  1,2,3,5,8,5,2,1 (hybrid       │      │
                                  schedule, no gridding)        │      │
    up     (1/2 res,  32 ch)  ── 1x1 + upsample + skip ─────────┘      │
    head   (full res, 24 ch)  ── 1x1 + upsample + skip ────────────────┘
    classifier                ── 1x1x1 conv, 24 -> 51

Only two cheap convolutions ever run at full resolution, and the wide layers
all live at 1/4 resolution, so both the activation memory and the FLOPs are a
fraction of the U-Net's.  The receptive field of the trunk alone is ~110
voxels at 1/4 resolution, i.e. well over a metre at 3 mm input spacing, which
is what is needed to count ribs and vertebrae and tell left from right.

The final classifier is a 1x1x1 convolution kept separate from `features()`.
Because it is linear, it commutes with (tri)linear resampling, which lets both
the loss and the final up-sampling to native resolution run slab by slab
without ever materialising a full 51-channel volume.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .labels import NUM_CLASSES


def _norm(ch: int) -> nn.Module:
    return nn.InstanceNorm3d(ch, affine=True)


class ConvNormAct(nn.Sequential):
    def __init__(self, cin, cout, k=3, stride=1, dilation=1, act=True):
        pad = dilation * (k // 2)
        layers = [nn.Conv3d(cin, cout, k, stride, pad, dilation=dilation, bias=False), _norm(cout)]
        if act:
            layers.append(nn.LeakyReLU(0.01, inplace=True))
        super().__init__(*layers)


class DilatedResBlock(nn.Module):
    """Two 3x3x3 convs with the same dilation and an identity shortcut."""

    def __init__(self, ch: int, dilation: int):
        super().__init__()
        self.c1 = ConvNormAct(ch, ch, dilation=dilation)
        self.c2 = ConvNormAct(ch, ch, dilation=dilation, act=False)
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.act(x + self.c2(self.c1(x)))


class DilatedSegNet(nn.Module):
    #: input spatial sizes must be a multiple of this
    stride = 4

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        widths=(16, 32, 96),
        head_width: int = 24,
        dilations=(1, 2, 3, 5, 8, 5, 2, 1),
    ):
        super().__init__()
        c0, c1, c2 = widths
        self.config = dict(num_classes=num_classes, widths=tuple(widths), head_width=head_width,
                           dilations=tuple(dilations))
        self.stem = ConvNormAct(1, c0)
        self.down1 = ConvNormAct(c0, c1, stride=2)
        self.enc1 = DilatedResBlock(c1, 1)
        self.down2 = ConvNormAct(c1, c2, stride=2)
        self.trunk = nn.Sequential(*[DilatedResBlock(c2, d) for d in dilations])
        self.lat2 = ConvNormAct(c2, c1, k=1)
        self.dec1 = DilatedResBlock(c1, 1)
        self.lat1 = ConvNormAct(c1, c0, k=1)
        self.head = ConvNormAct(2 * c0, head_width)
        self.classifier = nn.Conv3d(head_width, num_classes, 1)
        # auxiliary deep-supervision head on the trunk output (training only)
        self.aux = nn.Conv3d(c2, num_classes, 1)

    def features(self, x, return_trunk: bool = False):
        s0 = self.stem(x)
        s1 = self.enc1(self.down1(s0))
        t = self.trunk(self.down2(s1))
        u1 = F.interpolate(self.lat2(t), size=s1.shape[2:], mode="trilinear", align_corners=False)
        u1 = self.dec1(u1 + s1)
        u0 = F.interpolate(self.lat1(u1), size=s0.shape[2:], mode="trilinear", align_corners=False)
        f = self.head(torch.cat([u0, s0], 1))
        return (f, t) if return_trunk else f

    def forward(self, x):
        return self.classifier(self.features(x))


def count_parameters(model: nn.Module, inference_only: bool = True) -> int:
    return sum(p.numel() for n, p in model.named_parameters()
               if not (inference_only and n.startswith("aux.")))
