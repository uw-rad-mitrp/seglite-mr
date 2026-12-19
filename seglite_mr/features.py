"""The network pass and the upsampling to the native grid, as in SegLite-CT (seglite_ct/infer.py)."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

AIR = -1.0   # network input value of the padding: unit intensity 0, see preprocess.py


def _autocast(t: torch.Tensor):
    return torch.autocast("cuda", dtype=torch.float16, enabled=t.is_cuda)


@torch.no_grad()
def features_lowmem(model, x: torch.Tensor, slab: int | None = None) -> torch.Tensor:
    """Same result as `model.features(x)`, with a much lower memory peak.

    The only expensive layer is the full-resolution head (upsample + concat +
    3x3x3 conv + instance norm).  It is run slab by slab along X, with the
    instance-norm statistics accumulated across slabs and applied in place.
    """
    s0 = model.stem(x)
    s1 = model.enc1(model.down1(s0))
    t = model.trunk(model.down2(s1))
    u1 = F.interpolate(model.lat2(t), size=s1.shape[2:], mode="trilinear", align_corners=False)
    del t
    l1 = model.lat1(model.dec1(u1 + s1))          # 1/2 resolution
    del u1, s1
    conv, norm = model.head[0], model.head[1]
    nx, c = s0.shape[2], conv.out_channels
    if slab is None:                                               # ~0.5 M voxels per slab, even
        slab = max(4, int(5e5 // (s0.shape[3] * s0.shape[4])) // 2 * 2)
    h = torch.empty((1, c, *s0.shape[2:]), dtype=s0.dtype, device=s0.device)
    ssum = torch.zeros(c, dtype=torch.float64, device=s0.device)
    ssq = torch.zeros_like(ssum)
    for a in range(0, nx, slab):
        b = min(nx, a + slab)
        a0, b0 = max(0, a - 2), min(nx, b + 2)                     # halo: 1 for the conv, 2 keeps it even
        i0, i1 = max(0, a0 // 2 - 1), min(l1.shape[2], b0 // 2 + 1)
        up = F.interpolate(l1[:, :, i0:i1], scale_factor=2, mode="trilinear", align_corners=False)
        up = up[:, :, a0 - 2 * i0:b0 - 2 * i0]
        y = conv(torch.cat([up, s0[:, :, a0:b0]], 1))[:, :, a - a0:b - a0]
        del up
        h[:, :, a:b] = y
        y = y.float()
        ssum += y.sum((0, 2, 3, 4)).double()
        ssq += (y * y).sum((0, 2, 3, 4)).double()
        del y
    del s0, l1
    n = h[0, 0].numel()
    mean = ssum / n
    scale = norm.weight.double() / torch.sqrt((ssq / n - mean * mean).clamp_min(0) + norm.eps)
    shift = norm.bias.double() - mean * scale
    for a in range(0, nx, slab):                                   # in place, slab by slab
        v = h[:, :, a:a + slab]
        v.mul_(scale.to(h.dtype).view(1, c, 1, 1, 1)).add_(shift.to(h.dtype).view(1, c, 1, 1, 1))
        F.leaky_relu_(v, 0.01)
    return h


#: scans smaller than this (voxels at working resolution) are centred in air of this size
MIN_SIZE = (112, 112, 128)


@torch.no_grad()
def compute_features(model, x: torch.Tensor, max_voxels: float = 24e6, halo: int = 32,
                     min_size=None, air: float = AIR) -> torch.Tensor:
    """x: normalised (X,Y,Z) volume at working resolution -> (1,C,X,Y,Z) head features.

    Normally a single pass.  Volumes above `max_voxels` are processed in
    overlapping tiles along their longest axis to bound memory.  Volumes
    smaller than the training crop are centred in air of that size first:
    that is how the network saw small scans in training, and its instance
    norms depend on it.
    """
    shape = tuple(x.shape)
    full = [max(s, m) for s, m in zip(shape, MIN_SIZE if min_size is None else min_size)]
    full = [f + (-f) % model.stride for f in full]
    lo = [(f - s) // 2 for f, s in zip(full, shape)]
    hi = [f - s - l for f, s, l in zip(full, shape, lo)]
    x = F.pad(x[None, None], (lo[2], hi[2], lo[1], hi[1], lo[0], hi[0]), value=air)
    n = x.shape[2:]
    with _autocast(x):
        if x[0, 0].numel() <= max_voxels:
            f = features_lowmem(model, x)
        else:
            ax = int(np.argmax(n))
            per_slice = x[0, 0].numel() / n[ax]
            core = max(model.stride, int(max_voxels / per_slice - 2 * halo) // model.stride * model.stride)
            parts = []
            for a in range(0, n[ax], core):
                t0, t1 = max(0, a - halo), min(n[ax], a + core + halo)
                sl = [slice(None)] * 5
                sl[2 + ax] = slice(t0, t1)
                f = features_lowmem(model, x[tuple(sl)])
                sl[2 + ax] = slice(a - t0, a - t0 + min(core, n[ax] - a))
                parts.append(f[tuple(sl)])
            f = torch.cat(parts, 2 + ax)
    return f[:, :, lo[0]:lo[0] + shape[0], lo[1]:lo[1] + shape[1], lo[2]:lo[2] + shape[2]]


@torch.no_grad()
def predict_labels(model, x: torch.Tensor, slab: int = 16, max_voxels: float = 24e6, min_size=None,
                   halo: int = 32, air: float = AIR) -> torch.Tensor:
    """Label map on the working grid itself (used for validation).

    Volumes above `max_voxels` are processed in overlapping tiles along their longest axis and only the
    labels of each tile are kept, so the features of the whole volume are never held at once.
    """
    n = tuple(x.shape)
    out = torch.empty(n, dtype=torch.uint8, device=x.device)
    ax = int(np.argmax(n))
    per_slice = x.numel() / n[ax]
    core = n[ax] if x.numel() <= max_voxels else max(model.stride, int(max_voxels / per_slice - 2 * halo))
    for a in range(0, n[ax], core):
        t0, t1 = max(0, a - halo), min(n[ax], a + core + halo)
        sl = [slice(None)] * 3
        sl[ax] = slice(t0, t1)
        f = compute_features(model, x[tuple(sl)], float("inf"), min_size=min_size, air=air)
        lab = torch.empty(f.shape[2:], dtype=torch.uint8, device=x.device)
        with _autocast(x):
            for i in range(0, f.shape[2], slab):
                lab[i:i + slab] = model.classifier(f[:, :, i:i + slab]).argmax(1)[0]
        del f
        dst, src = [slice(None)] * 3, [slice(None)] * 3
        dst[ax] = slice(a, min(n[ax], a + core))
        src[ax] = slice(a - t0, a - t0 + min(core, n[ax] - a))
        out[tuple(dst)] = lab[tuple(src)]
    return out


@torch.no_grad()
def upsample_and_classify(model, f: torch.Tensor, out_shape, slab_voxels: float = 1e6,
                          refine: bool = True, lab: torch.Tensor | None = None) -> torch.Tensor:
    """Label map on the `out_shape` grid = argmax of trilinearly upsampled logits.

    Done without ever upsampling logits.  Where the 8 working-resolution voxels
    around an output voxel all carry the same label, interpolation cannot change
    the winner, so the label is simply copied.  Only output voxels next to a
    label boundary are refined: features are interpolated at exactly those
    points and classified there (the classifier is linear, so this equals
    interpolating the logits).  With `refine=False` this is plain
    nearest-neighbour upsampling.  Returns a uint8 CPU tensor.

    `lab` is an already post-processed working-resolution label map to start
    from.  When given, refined voxels may only take a label that one of their
    8 working-resolution neighbours has, so nothing the clean-up removed can
    come back at the edges.
    """
    dev = f.device
    nx, ny, nz = out_shape
    fx, fy, fz = f.shape[2:]
    restrict = lab is not None
    if lab is None:
        lab = predict_labels_from_features(model, f)
    l = lab[None, None].float()
    boundary = (F.max_pool3d(l, 3, 1, 1) != -F.max_pool3d(-l, 3, 1, 1))[0, 0]
    del l

    def nearest(n_out, n_in):
        return ((torch.arange(n_out, device=dev) + 0.5) * (n_in / n_out)).long().clamp_(max=n_in - 1)

    def source(n_out, n_in):
        return (torch.arange(n_out, device=dev, dtype=torch.float32) + 0.5) * (n_in / n_out) - 0.5

    ix, iy, iz = nearest(nx, fx), nearest(ny, fy), nearest(nz, fz)
    sx, sy, sz = source(nx, fx), source(ny, fy), source(nz, fz)
    gy, gz = (sy + 0.5) * (2.0 / fy) - 1.0, (sz + 0.5) * (2.0 / fz) - 1.0
    w, bias = model.classifier.weight.flatten(1).float(), model.classifier.bias.float()
    out = torch.empty(tuple(out_shape), dtype=torch.uint8)
    step = max(1, int(slab_voxels // (ny * nz)))
    for x0 in range(0, nx, step):
        x1 = min(nx, x0 + step)
        rows = ix[x0:x1]
        seg = lab[rows][:, iy][:, :, iz]
        if refine:
            pts = boundary[rows][:, iy][:, :, iz].nonzero()
            if len(pts):
                a = max(0, int(math.floor(float(sx[x0]))))
                b = max(a + 1, min(fx, int(math.ceil(float(sx[x1 - 1]))) + 1))
                gx = (sx[x0 + pts[:, 0]] - a + 0.5) * (2.0 / (b - a)) - 1.0
                grid = torch.stack([gz[pts[:, 2]], gy[pts[:, 1]], gx], -1).view(1, -1, 1, 1, 3)
                v = F.grid_sample(f[:, :, a:b].float(), grid, mode="bilinear", padding_mode="border",
                                  align_corners=False)[0, :, :, 0, 0]
                logits = torch.addmm(bias[:, None], w, v)
                if restrict:
                    allowed = torch.zeros(logits.shape, dtype=torch.bool, device=dev)
                    cols = torch.arange(len(pts), device=dev)
                    corners = [(c.floor().long().clamp(0, n - 1), (c.floor().long() + 1).clamp(0, n - 1))
                               for c, n in ((sx[x0 + pts[:, 0]], fx), (sy[pts[:, 1]], fy), (sz[pts[:, 2]], fz))]
                    for cx in corners[0]:
                        for cy in corners[1]:
                            for cz in corners[2]:
                                allowed[lab[cx, cy, cz].long(), cols] = True
                    logits.masked_fill_(~allowed, float("-inf"))
                seg[pts[:, 0], pts[:, 1], pts[:, 2]] = logits.argmax(0).to(torch.uint8)
        out[x0:x1] = seg.cpu()
    return out


@torch.no_grad()
def predict_labels_from_features(model, f, slab: int = 16):
    out = torch.empty(f.shape[2:], dtype=torch.uint8, device=f.device)
    with _autocast(f):
        for i in range(0, f.shape[2], slab):
            out[i:i + slab] = model.classifier(f[:, :, i:i + slab]).argmax(1)[0]
    return out
