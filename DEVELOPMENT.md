# SegLite-MR in the browser: development notes

## Its own site (2026-12-18)

SegLite-MR was first added to the SegLite-CT page behind a "Scan type" selector. That was undone the
next day: this repository is the MR page alone, and <https://github.com/uw-rad-mitrp/seglite-ct> is CT
alone. Each links to the other in the navigation at the top.

- The code started as a copy of the SegLite-CT site's (`js/`, `css/`, `vendor/`, `serve.py`,
  `sw.js`), which has a longer `DEVELOPMENT.md` on the viewer, DICOM reading and writing, memory
  modes and cross-origin isolation. A fix to any of those has to be made in both repositories.
- `js/worker.js` has `const MR = true`. What differs from CT follows that flag and
  `meta.modality` in `model/meta.json`; the CT branches are still in the code but never run here.
  The benchmark page was not brought over (its examinations are CT), though the worker still
  carries its `?bench=1` code.
- The two sites share the origin `uw-rad-mitrp.github.io`, so browser storage keys differ:
  `seglite-mr-run` and `seglite-mr-isolate` here, `seglite-ct-*` there.
- `serve.py` listens on 8378 by default (the CT site uses 8377).
- The wordmark is the SegLite-CT artwork with "CT" replaced by "MR" set in Montserrat ExtraBold
  (SIL Open Font License); it is a stand-in until there is artwork drawn for this name.

## Python package, weights and results (2026-12-18)

`seglite_mr/`, `scripts/`, `weights/seglite_mr_3mm.pt` and `results/public_test/` were added, laid out
as in the SegLite-CT repository.

- The package as developed imported the network, the feature pass, the resampling, the loss and the
  metrics from `seglite_ct`. Here it stands alone: those parts were copied in as `model.py`,
  `features.py` (from `seglite_ct/infer.py`), `resample.py` (from `seglite_ct/preprocess.py`),
  `loss.py` and `metrics.py`, with the CT intensity scale, body crop and island clean-up left out.
  Nothing else was changed.
- Checked: installed from this repository, with `seglite_ct` not imported, `seglite-mr -d cpu` gives
  byte-identical label maps to the original package on s0015 (refined and `--nearest`) and s0027
  (refined). `scripts/stats.py` runs on the result files and gives the README's Dice and surface Dice.
- Not checked here: training (`seglite_mr.train`), `prepare_data_mr.py` and `evaluate_mr.py` were not
  run again after the move, only imported or asked for their help text; the GPU path of the installed
  package was not run.

## How MR differs from CT

Mirrors `seglite_mr/preprocess.py` and `seglite_mr/infer.py` of the Python implementation.

- **Scaling.** No Hounsfield clip. `unitRange` in `js/pipeline.js` takes the 0.5th and 99.5th
  percentiles of every k-th voxel (k = floor(N / 2,000,000), z-fastest order as in Python, float32,
  linear interpolation as `torch.quantile`); `toUnit` maps the scan to [0, 1] between them and the
  network input is `(u - 0.25) / 0.25`. Padding uses `meta.air` (-1).
- **No body crop** and **no largest-component clean-up** (`postprocess.largest_component` is empty,
  so the "Remove stray islands" option is hidden).
- **Input.** DICOM MR Image Storage, Enhanced MR and Legacy Converted Enhanced MR; a CT series is refused. A
  NIfTI file whose values look like CT (below -200 and above 200, with a low percentile at or under
  -900) gets a warning.
- **Viewer.** Windows are fractions of the scan's percentile range (Standard, Brighter, Darker); the
  hover read-out says "intensity". Float-valued scans are previewed in 10,000 steps of that range.
- **Table and CSV.** Volumes and voxel counts only.
- **DICOM outputs.** Manufacturer and algorithm name "SegLite-MR". `vertebrae` and
  `intervertebral_discs` have no entry in TotalSegmentator's SNOMED table and are written with the
  private scheme `99TOTALSEG`; `lung_left` and `lung_right` use 39607008 (Lung) with laterality.

## Checks (2026-12-17 and 2026-12-18)

Headless Chromium, WebAssembly with 4 threads, against `python -m seglite_mr.infer -d cpu` on two
images of the TotalSegmentator MRI dataset, each on its own grid.

| Image | Output detail | Voxels that differ | Min / mean Dice | Structures |
|---|---|---|---|---|
| s0015 | refined | 908 of 9,175,040 (0.0099%) | 0.9841 / 0.99904 | 31 |
| s0015 | nearest | 1,142 (0.0124%) | 0.9739 / 0.99878 | 31 |
| s0027 | refined | 519 of 7,864,320 (0.0066%) | 0.9953 / 0.99751 | 3 |
| s0027 | nearest | 631 (0.0080%) | 0.9997 / 0.99991 | 3 |

- The percentiles equal Python's exactly (s0015: 0 and 542; s0027: 0 and 1498).
- Low-memory mode gives the same bytes as fast mode.
- A synthetic MR DICOM series made from s0015 loads and runs; the DICOM Segmentation reads back
  with 31 segments whose voxels equal the label map, and the RT Structure Set has 31 ROIs.
- After the move to this repository (2026-12-18): s0015 refined gives the same bytes as before, and
  s0027 nearest in low-memory mode and the DICOM series run without console messages.

Not checked: MR DICOM from a real scanner, enhanced multi-frame MR, float-valued scans, WebGPU,
Safari, Firefox, phones, and the DICOM outputs in a clinical viewer.
