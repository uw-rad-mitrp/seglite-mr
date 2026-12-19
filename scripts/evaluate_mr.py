"""Score a model on the official test split, at native resolution.

    python scripts/evaluate_mr.py small   EVAL OUT.json --weights best.pt
    python scripts/evaluate_mr.py teacher EVAL OUT.json            # TotalSegmentator -ta total_mr --fast (3 mm)
    python scripts/evaluate_mr.py teacher EVAL OUT.json --full     # TotalSegmentator -ta total_mr (1.5 mm)

Reports Dice and normalised surface Dice (3 mm tolerance by default) per class.
Both paths are timed from "NIfTI path" to "label map in memory on the input
grid" and report peak GPU memory, so the numbers are directly comparable.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seglite_mr.labels import CLASSES, NUM_CLASSES  # noqa: E402
from seglite_mr.metrics import dice_per_class, nsd_per_class  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["small", "teacher"])
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--weights")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--nearest", action="store_true")
    ap.add_argument("--reload", action="store_true", help="reload the weights for every scan")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save-dir", type=Path, help="also write each predicted label map here")
    ap.add_argument("--nsd-tol", type=float, default=3.0, help="surface Dice tolerance in mm (0 = skip)")
    ap.add_argument("--nsd-tol2", type=float, default=0.0, help="optional second tolerance in mm, stored as nsd2")
    a = ap.parse_args()
    with open(a.raw / "meta.csv", encoding="utf-8-sig") as f:
        ids = sorted(r["image_id"] for r in csv.DictReader(f, delimiter=";") if r["split"] == a.split)[:a.limit]

    if a.mode == "small":
        from seglite_mr.infer import load_model, segment_nifti
        model = load_model(a.weights, a.device)

        def run(path):
            m = load_model(a.weights, a.device) if a.reload else model   # --reload: time it like a fresh CLI call
            return segment_nifti(m, path, None, a.device, a.nearest)[0]
    else:
        from totalsegmentator.python_api import totalsegmentator

        def run(path):
            return totalsegmentator(str(path), None, ml=True, task="total_mr", fast=not a.full, quiet=True,
                                    device="gpu" if a.device == "cuda" else "cpu")

    results = json.loads(a.out.read_text())["cases"] if a.out.exists() else {}     # resume
    for i, cid in enumerate(ids):
        if cid in results:
            continue
        path = a.raw / "Images" / f"{cid}.nii.gz"
        gt = np.asarray(nib.load(a.raw / "Masks" / f"{cid}.nii.gz").dataobj)
        if a.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        seg = run(path)
        if a.device == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        pred = np.asarray(seg.dataobj)
        assert pred.shape == gt.shape, (cid, pred.shape, gt.shape)
        d = dice_per_class(pred, gt, NUM_CLASSES)[1:].tolist()
        gt_img = nib.load(a.raw / "Masks" / f"{cid}.nii.gz")
        nsd = nsd_per_class(pred, gt, gt_img.header.get_zooms()[:3], a.nsd_tol, NUM_CLASSES, device=a.device) if a.nsd_tol else None
        nsd2 = nsd_per_class(pred, gt, gt_img.header.get_zooms()[:3], a.nsd_tol2, NUM_CLASSES, device=a.device) if a.nsd_tol2 else None
        if a.save_dir:
            a.save_dir.mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(pred.astype(np.uint8), gt_img.affine), a.save_dir / f"{cid}.nii.gz")
        results[cid] = {
            "time": dt, "voxels": int(gt.size), "dice": d, "nsd": nsd, "nsd2": nsd2,
            "mem_alloc_gb": torch.cuda.max_memory_allocated() / 2**30 if a.device == "cuda" else None,
            "mem_reserved_gb": torch.cuda.max_memory_reserved() / 2**30 if a.device == "cuda" else None,
        }
        print(i, cid, f"{dt:.1f}s dice {np.nanmean(d):.3f} mem {results[cid]['mem_alloc_gb']}", flush=True)
        a.out.write_text(json.dumps({"classes": [CLASSES[k] for k in sorted(CLASSES)], "cases": results}))
    d = np.array([r["dice"] for r in results.values()], dtype=float)
    print("mean dice over classes:", np.nanmean(np.nanmean(d, 0)))
    if a.nsd_tol:
        n = np.array([r["nsd"] for r in results.values()], dtype=float)
        print(f"mean NSD ({a.nsd_tol:g} mm) over classes:", np.nanmean(np.nanmean(n, 0)))
    if a.nsd_tol2:
        n = np.array([r["nsd2"] for r in results.values()], dtype=float)
        print(f"mean NSD ({a.nsd_tol2:g} mm) over classes:", np.nanmean(np.nanmean(n, 0)))
    print("median time:", np.median([r["time"] for r in results.values()][1:]))


if __name__ == "__main__":
    main()
