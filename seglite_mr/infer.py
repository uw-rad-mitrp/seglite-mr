"""Inference: MR NIfTI in, TotalSegmentator-compatible label map (task total_mr) out.

    seglite-mr -i mr.nii.gz -o seg.nii.gz          # one multilabel file (like `TotalSegmentator --ml`)
    seglite-mr -i mr.nii.gz -o segmentations/      # one binary mask per structure

Pipeline: reorient to RAS -> scale intensities to [0, 1] -> resample to 3 mm -> one whole-volume pass
of the network (no sliding window) -> features are interpolated back to the native grid slab by slab,
classified and arg-maxed there.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from .features import compute_features, upsample_and_classify
from .labels import CLASSES
from .model import DilatedSegNet
from .preprocess import AIR, normalize_unit, resample_image, target_shape, to_unit

DEFAULT_WEIGHTS = Path(os.environ.get("SEGLITE_MR_WEIGHTS",
                                      Path(__file__).resolve().parents[1] / "weights" / "seglite_mr_3mm.pt"))


def load_model(weights=DEFAULT_WEIGHTS, device="cuda"):
    s = torch.load(weights, map_location="cpu", weights_only=False)
    state = s["ema"] if "ema" in s else s["state_dict"]
    model = DilatedSegNet(**s["config"])
    model.load_state_dict({k: v.float() for k, v in state.items()}, strict=False)
    return model.to(device).eval()


@torch.no_grad()
def segment_array(model, vol: np.ndarray, spacing, device="cuda", nearest: bool = False):
    """vol: (X,Y,Z) MR array in RAS orientation -> (uint8 label array of the same shape, timings)."""
    t = {}
    t0 = time.time()
    shape = target_shape(vol.shape, spacing)
    u = to_unit(torch.from_numpy(np.ascontiguousarray(vol)).to(device))
    x = normalize_unit(resample_image(u, shape, device))
    del u
    t["resample"] = time.time() - t0
    t0 = time.time()
    f = compute_features(model, x, air=AIR)
    if device != "cpu":
        torch.cuda.synchronize()
    t["network"] = time.time() - t0
    del x
    if device != "cpu":
        torch.cuda.empty_cache()
    t0 = time.time()
    seg = upsample_and_classify(model, f, vol.shape, refine=not nearest)
    t["upsample"] = time.time() - t0
    return seg.numpy(), t


def segment_nifti(model, input_path, output_path=None, device="cuda", nearest=False):
    """Segment a NIfTI file. Returns (nibabel image of labels in the input's own grid, timings)."""
    import nibabel as nib

    t0 = time.time()
    img = nib.load(str(input_path))
    canon = nib.as_closest_canonical(img)
    vol = np.asarray(canon.dataobj, dtype=np.float32)
    if vol.ndim == 4:
        vol = vol[..., 0]
    t_load = time.time() - t0
    seg, t = segment_array(model, vol, canon.header.get_zooms()[:3], device, nearest)
    t["load"] = t_load
    t0 = time.time()
    # undo the reorientation so the output lines up voxel-for-voxel with the input
    back = nib.orientations.ornt_transform(nib.io_orientation(canon.affine), nib.io_orientation(img.affine))
    seg = nib.orientations.apply_orientation(seg, back)
    assert seg.shape == img.shape[:3], (seg.shape, img.shape)
    hdr = img.header.copy()
    hdr.set_data_dtype(np.uint8)
    hdr.set_slope_inter(1, 0)
    out = nib.Nifti1Image(np.ascontiguousarray(seg), img.affine, hdr)
    if output_path is not None:
        output_path = Path(output_path)
        if output_path.name.endswith((".nii", ".nii.gz")):
            output_path.parent.mkdir(parents=True, exist_ok=True)
            nib.save(out, str(output_path))
        else:
            output_path.mkdir(parents=True, exist_ok=True)
            for idx, name in CLASSES.items():
                nib.save(nib.Nifti1Image((seg == idx).astype(np.uint8), img.affine, hdr),
                         str(output_path / f"{name}.nii.gz"))
    t["save"] = time.time() - t0
    return out, t


def main():
    ap = argparse.ArgumentParser(description="SegLite-MR: compact dilated-convolution network for 50 structures in MR.")
    ap.add_argument("-i", "--input", required=True, help="MR NIfTI file")
    ap.add_argument("-o", "--output", required=True,
                    help="*.nii.gz -> one multilabel file; otherwise a directory with one mask per structure")
    ap.add_argument("-w", "--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("-d", "--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--nearest", action="store_true",
                    help="nearest-neighbour upsampling of the 3 mm labels (fastest, blockier edges)")
    a = ap.parse_args()
    t0 = time.time()
    model = load_model(a.weights, a.device)
    _, t = segment_nifti(model, a.input, a.output, a.device, a.nearest)
    print(f"done in {time.time() - t0:.1f}s  (" + ", ".join(f"{k} {v:.2f}s" for k, v in t.items()) + ")")
    if a.device != "cpu":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
