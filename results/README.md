# Results on the public test partition

Per-image results on the 112 images of the test partition of the TotalSegmentator MRI dataset v3.0.0,
at native resolution. Written by `scripts/evaluate_mr.py`. Each file has the 50 structure names and,
per image, Dice and normalized surface Dice (`nsd`, 3 mm tolerance) per structure, the time in seconds
from file path to label map, and peak GPU memory in GB; a structure absent from an image is `NaN`.

| File | Model | Device |
|---|---|---|
| `public_test/seglite_mr_3mm.json` | SegLite-MR 3 mm (the released weights), weights reloaded for every image | GPU (NVIDIA TITAN V, 12 GB) |
| `public_test/seglite_mr_3mm_cpu.json` | the same; times only | 32-core CPU |
| `public_test/seglite_mr_3mm_before_finetune.json` | SegLite-MR before the 6,000 further iterations that restored the right adrenal gland | GPU |
| `public_test/totalsegmentator_mr_3mm.json` | TotalSegmentator 2.18.0, `-ta total_mr --fast` | GPU |
| `public_test/totalsegmentator_mr_3mm_cpu_timing.json` | the same, first 30 images; times only | 32-core CPU |
| `public_test/totalsegmentator_mr_1p5mm.json` | TotalSegmentator 2.18.0, `-ta total_mr`. Times are not clean (run beside other jobs, on the CPU) | CPU |

`public_test/validation_ids.json` lists the 40 images of the dataset's training split that were set
aside for validation (the dataset has no validation split of its own).

`public_test/per_structure.csv` gives the mean Dice and surface Dice of each structure for both 3 mm
models, and the Dice of the 1.5 mm reference.

Paired comparison of two files (Wilcoxon signed-rank test, bootstrap confidence intervals):

```bash
python scripts/stats.py results/public_test/seglite_mr_3mm.json results/public_test/totalsegmentator_mr_3mm.json --keys dice nsd
```
