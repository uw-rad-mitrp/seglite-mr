"""Train the compact dilated network on the 3 mm MR cache.

    python -m seglite_mr.train DATA OUT --iters 60000

Resumable (re-run the same command), memory-capped so it can share a GPU.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import CropDataset, gpu_augment
from .features import predict_labels
from .labels import NUM_CLASSES, VESSEL_IDS
from .loss import ce_dice_loss, cldice_loss
from .metrics import dice_per_class
from .model import DilatedSegNet, count_parameters
from .preprocess import AIR, normalize


@torch.no_grad()
def validate(model, root, split="val", limit=None, lut=None, num_classes=NUM_CLASSES, max_voxels=4e6,
             min_size=None):
    model.eval()
    cases = [c for c in json.loads((Path(root) / "index.json").read_text())["cases"].values()
             if c["split"] == split][:limit]
    ds = []
    for c in cases:
        x = normalize(torch.from_numpy(np.load(Path(root) / f"{c['id']}_img.npy")).cuda())
        y = torch.from_numpy(np.load(Path(root) / f"{c['id']}_lab.npy")).cuda()
        if lut is not None:
            y = lut[y.long()]
        ds.append(dice_per_class(predict_labels(model, x, max_voxels=max_voxels, min_size=min_size, air=AIR), y,
                                 num_classes)[1:])
        del x, y
    d = torch.stack(ds)
    per_class = torch.nanmean(d, 0)
    return float(torch.nanmean(per_class)), per_class.cpu().tolist()


OOM = (torch.OutOfMemoryError, getattr(torch, "AcceleratorError", torch.OutOfMemoryError))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--iters", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--crop", type=int, nargs=3, default=(128, 112, 144))
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--val-every", type=int, default=2500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mem-gb", type=float, default=0, help="cap this process' GPU allocations (0 = no cap)")
    ap.add_argument("--class-weights", type=Path, help="JSON list of 50 sampling weights for foreground crops")
    ap.add_argument("--cldice", type=float, default=0.0, help="weight of the centreline Dice term on vessels")
    ap.add_argument("--cldice-classes", type=int, default=6, help="vessel classes drawn per step for that term")
    ap.add_argument("--var-size", type=float, default=0.0, help="probability of a smaller, unpadded crop")
    ap.add_argument("--fov-prob", type=float, default=0.0, help="probability of truncating a crop to air")
    ap.add_argument("--stop-at", type=int, default=0,
                    help="stop after this many iterations but keep the --iters learning-rate schedule")
    ap.add_argument("--snapshot", type=int, nargs="*", default=(), help="also keep checkpoints at these iterations")
    ap.add_argument("--init", type=Path, help="start from these weights (matching layers only)")
    ap.add_argument("--ce-weights", type=Path, help="JSON list of 50 per-class weights of the cross-entropy term")
    ap.add_argument("--reseed", type=int, nargs=2, action="append", default=[], metavar=("FROM", "TO"),
                    help="with --init: copy the output weights of class FROM to class TO (a class whose output "
                         "has collapsed gets no gradient through the softmax; this gives it one again)")
    ap.add_argument("--val-max-voxels", type=float, default=4e6, help="validation: tile volumes above this size")
    ap.add_argument("--val-limit", type=int)
    ap.add_argument("--widths", type=int, nargs=3, default=(16, 32, 96))
    ap.add_argument("--dilations", type=int, nargs="+", default=(1, 2, 3, 5, 8, 5, 2, 1))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    if a.mem_gb:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2**30 / total))
    torch.backends.cudnn.benchmark = True

    a.group = None
    ids = list(range(1, NUM_CLASSES))
    ncls = len(ids) + 1
    lut = None
    model = DilatedSegNet(num_classes=ncls, widths=a.widths, dilations=a.dilations).to(dev)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    scaler = torch.amp.GradScaler()
    start, best = 0, 0.0
    ckpt = a.out / "last.pt"
    if ckpt.exists():
        s = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"]); ema.load_state_dict(s["ema"])
        opt.load_state_dict(s["opt"]); scaler.load_state_dict(s["scaler"])
        start, best = s["it"], s["best"]
    elif a.init:
        src = torch.load(a.init, map_location=dev, weights_only=False)
        src = src.get("ema", src.get("state_dict"))
        own = model.state_dict()
        ok = {k: v.float() for k, v in src.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(ok, strict=False); ema.load_state_dict(ok, strict=False)
        print(f"initialised {len(ok)}/{len(own)} tensors from {a.init}")
        with torch.no_grad():
            for net in (model, ema):
                for src_c, dst_c in a.reseed:
                    for layer in (net.classifier, net.aux):
                        layer.weight[dst_c] = layer.weight[src_c]
                        layer.bias[dst_c] = layer.bias[src_c]
    log = open(a.out / "train.log", "a")

    def say(*args):
        line = " ".join(str(x) for x in args)
        print(line, flush=True)
        log.write(line + "\n"); log.flush()

    say(f"params {count_parameters(model) / 1e6:.2f}M  start {start}  iters {a.iters}  args {vars(a)}")
    pre_crop = tuple(int(math.ceil(c * 1.25 / 16) * 16) for c in a.crop)
    cw = json.loads(a.class_weights.read_text()) if a.class_weights else None
    loader = DataLoader(CropDataset(a.data, "train", crop=pre_crop, length=(a.iters - start) * a.batch,
                                    class_weights=cw, classes=set(ids) if a.group else None),
                        batch_size=a.batch, num_workers=a.workers, drop_last=True,
                        persistent_workers=True, prefetch_factor=4)

    def save(path, it):
        tmp = path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "it": it, "best": best, "config": model.config,
                    "group": a.group}, tmp)
        tmp.replace(path)

    ce_w = None
    if a.ce_weights:
        ce_w = torch.tensor([1.0] + json.loads(a.ce_weights.read_text()), device=dev)
    vessels = torch.tensor([ids.index(v) + 1 for v in VESSEL_IDS if v in ids], device=dev, dtype=torch.long)
    use_cl = a.cldice > 0 and len(vessels) > 0     # the centreline term applies to vessel classes only
    val_kw = dict(limit=a.val_limit, lut=lut, num_classes=ncls, max_voxels=a.val_max_voxels,
                  min_size=tuple(a.crop) if a.group else None)

    def step(x, y):
        size = tuple(a.crop)
        if torch.rand(()) < a.var_size:      # a smaller field of view with no air around it
            scale = (0.5, 0.625, 0.75)[int(torch.randint(0, 3, ()))]     # few shapes: cuDNN re-tunes per shape
            size = tuple(4 * round(c * scale / 4) for c in a.crop)
        x, y = gpu_augment(x.to(dev, non_blocking=True), y.to(dev, non_blocking=True), size, fov_prob=a.fov_prob)
        if lut is not None:
            y = lut[y]
        with torch.autocast("cuda", dtype=torch.float16):
            f, t = model.features(x, return_trunk=True)
            keep = vessels[torch.randperm(len(vessels), device=dev)[:a.cldice_classes]] if use_cl else None
            loss, ce, dl, probs = ce_dice_loss(model.classifier, f, y, ncls, keep_ids=keep, ce_weight=ce_w)
            aux = F.cross_entropy(model.aux(t).float(), y[:, 2::4, 2::4, 2::4])
            total = loss + 0.4 * aux
            if use_cl:
                cl = cldice_loss(probs, (y[:, None] == keep.view(1, -1, 1, 1, 1)).float())
                total = total + a.cldice * cl
        opt.zero_grad(set_to_none=True)
        scaler.scale(total).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        return total, loss, ce, dl, aux

    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))   # asked to yield the GPU: checkpoint and leave

    t0, run = time.time(), {}
    model.train()
    for it, (x, y) in enumerate(loader, start + 1):
        lr = a.lr * min(1.0, it / a.warmup) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, it / a.iters))))
        for g in opt.param_groups:
            g["lr"] = lr
        # The GPU is shared (an LLM lives on it too): if memory runs out, back off and retry.
        while True:
            try:
                total, loss, ce, dl, aux = step(x, y)
                break
            except OOM as e:
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                say(f"it {it}: GPU error ({str(e)[:300]!r}), retrying in 60s")
                if stop:                                   # asked to yield while waiting for memory
                    say(f"it {it}: stopped on request while waiting for GPU memory")
                    sys.exit(3)
                time.sleep(60)
        with torch.no_grad():
            decay = min(0.999, (1 + it) / (10 + it))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - decay)
        for k, v in (("loss", loss), ("ce", ce), ("dice", dl), ("aux", aux)):
            run[k] = 0.98 * run.get(k, float(v)) + 0.02 * float(v)
        if stop:
            save(ckpt, it)
            say(f"it {it}: stopped on request, checkpoint saved")
            sys.exit(3)
        if it % 100 == 0:
            say(f"it {it} lr {lr:.2e} " + " ".join(f"{k} {v:.4f}" for k, v in run.items())
                + f" {(time.time() - t0) / 100:.3f}s/it mem {torch.cuda.max_memory_allocated() / 2**30:.2f}G")
            t0 = time.time()
        if it % 500 == 0:
            save(ckpt, it)
        if it in a.snapshot:
            save(a.out / f"it{it}.pt", it)
        last = it >= a.iters or (a.stop_at and it >= a.stop_at)
        if it % a.val_every == 0 or last:
            torch.cuda.empty_cache()
            score = None
            for attempt in range(5):                  # never let a busy GPU stall the run for long
                try:
                    score, per_class = validate(ema, a.data, **val_kw)
                    break
                except OOM as e:
                    torch.cuda.empty_cache()
                    say(f"it {it}: GPU error during validation ({str(e)[:300]!r}), retrying in 60s")
                    time.sleep(60)
            if score is None:
                say(f"it {it}: validation skipped")
                save(ckpt, it)
                t0 = time.time()
                if last:
                    break
                continue
            model.train()
            say(f"VAL it {it} ema_dice {score:.4f}")
            if score > best:
                best = score
                save(a.out / "best.pt", it)
            save(ckpt, it)
            (a.out / "val_per_class.json").write_text(json.dumps({"it": it, "dice": score, "per_class": per_class}))
            torch.cuda.empty_cache()
            t0 = time.time()
        if last:
            break
    say("finished", best)


if __name__ == "__main__":
    main()
