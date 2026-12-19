"""Cross-entropy + soft Dice, evaluated slab by slab.

With 51 classes the logits of a single training crop are several GB.  The
classifier is a 1x1x1 conv on a 24-channel feature map, so instead of
materialising all logits we run classifier + loss on thin slabs under
gradient checkpointing.  Only per-class sums leave a slab, which keeps the
Dice term exact (batch Dice over the whole crop) at a fraction of the memory.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _slab_stats(classifier, feat, target, num_classes, keep_ids, ce_weight=None):
    logp = F.log_softmax(classifier(feat).float(), 1)
    ce = F.nll_loss(logp, target, weight=ce_weight, reduction="sum")
    p = logp.exp()
    psum = p.sum((0, 2, 3, 4))
    p_true = p.gather(1, target[:, None]).flatten()
    inter = torch.zeros(num_classes, device=feat.device, dtype=p.dtype).index_add_(0, target.flatten(), p_true)
    return ce, inter, psum, p[:, keep_ids]


def _soft_erode(x):
    return -F.max_pool3d(-x, 3, 1, 1)


def _soft_skeleton(x, iters: int):
    """Differentiable skeleton (Shit et al., clDice, CVPR 2021)."""
    opened = F.max_pool3d(_soft_erode(x), 3, 1, 1)
    skel = F.relu(x - opened)
    for _ in range(iters):
        x = _soft_erode(x)
        delta = F.relu(x - F.max_pool3d(_soft_erode(x), 3, 1, 1))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def cldice_loss(p, t, iters: int = 3, smooth: float = 1.0):
    """Soft centreline Dice for (B,K,X,Y,Z) probabilities `p` and binary targets `t`.

    Rewards keeping thin tubular structures connected along their centreline,
    which plain Dice barely notices.  Averaged over the K channels.
    """
    sp, st = _soft_skeleton(p, iters), _soft_skeleton(t, iters)
    dims = (0, 2, 3, 4)
    tprec = ((sp * t).sum(dims) + smooth) / (sp.sum(dims) + smooth)
    tsens = ((st * p).sum(dims) + smooth) / (st.sum(dims) + smooth)
    return (1 - 2 * tprec * tsens / (tprec + tsens)).mean()


def ce_dice_loss(classifier, feat, target, num_classes, slab: int = 8, smooth: float = 1.0, keep_ids=None,
                 ce_weight=None):
    """feat: (B,C,X,Y,Z) features, target: (B,X,Y,Z) long. Returns (loss, ce, dice_loss, probs).

    `probs` holds the softmax channels listed in `keep_ids` (a LongTensor) for
    extra loss terms, or None.
    """
    ce = feat.new_zeros((), dtype=torch.float32)
    inter = feat.new_zeros(num_classes, dtype=torch.float32)
    psum = feat.new_zeros(num_classes, dtype=torch.float32)
    ids = keep_ids if keep_ids is not None else torch.zeros(0, dtype=torch.long, device=feat.device)
    kept = []
    for i in range(0, feat.shape[2], slab):
        c, n, p, k = checkpoint(_slab_stats, classifier, feat[:, :, i:i + slab], target[:, i:i + slab],
                                num_classes, ids, ce_weight, use_reentrant=False)
        ce, inter, psum = ce + c, inter + n, psum + p
        kept.append(k)
    ce = ce / target.numel()
    tsum = torch.bincount(target.flatten(), minlength=num_classes).float()
    dice = (2 * inter[1:] + smooth) / (psum[1:] + tsum[1:] + smooth)
    dice_loss = 1 - dice.mean()
    probs = torch.cat(kept, 2) if keep_ids is not None else None
    return ce + dice_loss, ce.detach(), dice_loss.detach(), probs
