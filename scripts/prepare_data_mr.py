"""Build the 3 mm training cache from the TotalSegmentator MRI dataset.

Input  (the layout of the Zenodo archive):
    RAW/<id>/mri.nii.gz, RAW/<id>/segmentations/<structure>.nii.gz, RAW/meta.csv
Output:
    OUT/<id>_img.npy  int16, intensity scaled to [0, 1] * 10000, RAS, 3 mm
    OUT/<id>_lab.npy  uint8 labels (task total_mr)
    OUT/index.json    split, shape and a few voxel locations per class per case
    EVAL/Images/<id>.nii.gz (link), EVAL/Masks/<id>.nii.gz (merged labels, native grid), EVAL/meta.csv
        for the cases of the splits named by --eval-splits, as read by scripts/evaluate_mr.py
"""
import argparse
import csv
import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seglite_mr.labels import CLASSES  # noqa: E402
from seglite_mr.preprocess import Q, SPACING, resample_image, resample_labels, target_shape, to_unit  # noqa: E402


def merged_labels(case: Path, shape):
    lab = np.zeros(shape, dtype=np.uint8)
    for idx, name in CLASSES.items():
        f = case / "segmentations" / f"{name}.nii.gz"
        if f.exists():
            m = np.asarray(nib.load(f).dataobj)
            if m.shape == tuple(shape):
                lab[m > 0] = idx
    return lab


def process(args):
    raw, out, evald, cid, split, for_eval = args
    torch.set_num_threads(2)
    try:
        if (out / f"{cid}_lab.npy").exists() and (out / f"{cid}.json").exists():
            return json.loads((out / f"{cid}.json").read_text())
        src = nib.load(raw / cid / "mri.nii.gz")
        vol = np.asarray(src.dataobj, dtype=np.float32)
        if vol.ndim == 4:
            vol = vol[..., 0]
        lab_native = merged_labels(raw / cid, vol.shape)
        if for_eval:
            hdr = src.header.copy()
            hdr.set_data_dtype(np.uint8)
            hdr.set_slope_inter(1, 0)
            nib.save(nib.Nifti1Image(lab_native, src.affine, hdr), evald / "Masks" / f"{cid}.nii.gz")
            link = evald / "Images" / f"{cid}.nii.gz"
            if not link.exists():
                link.symlink_to((raw / cid / "mri.nii.gz").resolve())
        ornt = nib.orientations.ornt_transform(nib.io_orientation(src.affine), nib.orientations.axcodes2ornt("RAS"))
        vol = np.ascontiguousarray(nib.orientations.apply_orientation(vol, ornt))
        lab = np.ascontiguousarray(nib.orientations.apply_orientation(lab_native, ornt))
        zooms = [0.0, 0.0, 0.0]
        for ax, z in enumerate(src.header.get_zooms()[:3]):
            zooms[int(ornt[ax, 0])] = float(z)
        shape = target_shape(vol.shape, zooms)
        x = resample_image(to_unit(torch.from_numpy(vol)), shape)
        x = (x * Q).round().clamp(0, Q).short().numpy()
        y = resample_labels(torch.from_numpy(lab), shape).numpy()
        rng = np.random.default_rng(zlib.crc32(cid.encode()))
        locs = {}
        for c in np.unique(y):
            if c == 0:
                continue
            idx = np.argwhere(y == c)
            locs[int(c)] = idx[rng.choice(len(idx), min(len(idx), 20), replace=False)].tolist()
        np.save(out / f"{cid}_img.npy", x)
        np.save(out / f"{cid}_lab.npy", y)
        info = {"id": cid, "shape": list(shape), "locs": locs, "zooms": [float(z) for z in zooms],
                "native_shape": list(vol.shape)}
        (out / f"{cid}.json").write_text(json.dumps(info))
        return info
    except Exception as e:  # keep going, report at the end
        return {"id": cid, "error": repr(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("eval", type=Path)
    ap.add_argument("--eval-splits", nargs="*", default=["test"])
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.eval / "Images").mkdir(parents=True, exist_ok=True)
    (a.eval / "Masks").mkdir(parents=True, exist_ok=True)
    with open(a.raw / "meta.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    meta = {r["image_id"]: r["split"] for r in rows if (a.raw / r["image_id"] / "mri.nii.gz").exists()}
    print(len(rows), "rows in meta.csv,", len(meta), "with an image", flush=True)
    with open(a.eval / "meta.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        w.writeheader()
        w.writerows(r for r in rows if r["image_id"] in meta and r["split"] in a.eval_splits)
    cases, errors = {}, []
    jobs = [(a.raw, a.out, a.eval, c, s, s in a.eval_splits) for c, s in sorted(meta.items())]
    with ProcessPoolExecutor(a.workers) as ex:
        for i, info in enumerate(ex.map(process, jobs)):
            if "error" in info:
                errors.append(info)
                print("ERROR", info, flush=True)
            else:
                info["split"] = meta[info["id"]]
                cases[info["id"]] = info
            if i % 50 == 0:
                print(i, len(meta), flush=True)
    (a.out / "index.json").write_text(json.dumps({"spacing": SPACING, "cases": cases}))
    print("done", len(cases), "ok", len(errors), "errors")
    os._exit(0)


if __name__ == "__main__":
    main()
