<p align="center"><img src="img/logo.webp" alt="SegLite-MR" width="520"></p>

<p align="center"><a href="https://uw-rad-mitrp.github.io/seglite-mr/"><b>Open SegLite-MR in your browser</b></a> · For CT: <a href="https://uw-rad-mitrp.github.io/seglite-ct/">SegLite-CT</a> (<a href="https://github.com/uw-rad-mitrp/seglite-ct">repository</a>)</p>

# SegLite-MR

Resource-efficient whole-body MR segmentation. SegLite-MR labels the 50 anatomical structures of
TotalSegmentator's `total_mr` task with one compact dilated-convolution network (4.2 million
parameters, 8 MB) that processes the whole examination in one pass at 3 mm. It runs on a GPU in under
a second, on a processor without a GPU in a few seconds, and in a web page on a laptop or a telephone.

**Research use only. Not a medical device.** Not for diagnosis, treatment decisions or any other
clinical use.

This repository holds the website (try it at <https://uw-rad-mitrp.github.io/seglite-mr/>), the Python
package with its trained weights, and the per-image results on the public test partition.

## Results

On the 112 images of the test partition of the TotalSegmentator MRI dataset v3.0.0, at native
resolution (mean over 50 structures; time is the median per image):

| | Dice | Surface Dice (3 mm) | Time, GPU | Time, 32-core CPU | Peak GPU memory |
|---|---|---|---|---|---|
| TotalSegmentator `total_mr` 3 mm | 0.635 | 0.678 | 8.5 s | 14.6 s | 0.85 GB |
| **SegLite-MR 3 mm** | 0.711 | 0.754 | 0.30 s | 3.5 s | 0.43 GB |
| TotalSegmentator `total_mr` 1.5 mm | 0.821 | 0.870 | | | |

SegLite-MR is ahead of the TotalSegmentator 3 mm model on average, but behind it on some small
structures (both adrenal glands, the portal and splenic vein), and both are well below the
TotalSegmentator 1.5 mm configuration, which remains the tool to use where accuracy matters. The GPU
is one NVIDIA TITAN V; memory is the peak allocated by PyTorch; the CPU time of TotalSegmentator is
from the first 30 images. The per-image numbers behind the table, and the mean per structure, are in
[results/](results/README.md).

## Python package

```bash
pip install git+https://github.com/uw-rad-mitrp/seglite-mr.git
```

or, from a clone, `pip install -e .`. The weights are in `weights/` (clone the repository to get them).

```bash
seglite-mr -i mr.nii.gz -o seg.nii.gz -w weights/seglite_mr_3mm.pt
```

An output name ending in `.nii.gz` gives one multilabel file; any other name gives a directory with
one binary mask per structure. Output is on the input's own voxel grid and orientation, and the label
numbers ([seglite_mr/labels.py](seglite_mr/labels.py)) are those of TotalSegmentator's `total_mr` task.
Options: `-d cpu` to run without a GPU, `--nearest` for the fastest, blockier upsampling.

From Python:

```python
from seglite_mr.infer import load_model, segment_nifti
model = load_model("weights/seglite_mr_3mm.pt", device="cuda")
seg_img, timings = segment_nifti(model, "mr.nii.gz", "seg.nii.gz")
```

### How it works

The network has the design of [SegLite-CT](https://github.com/uw-rad-mitrp/seglite-ct):

```
stem   (full res, 16 ch)  -- one 3x3x3 conv ------------------------+
enc    (1/2 res,  32 ch)  -- one residual block -------------+      |
trunk  (1/4 res,  96 ch)  -- 8 residual blocks, dilation     |      |
                              1,2,3,5,8,5,2,1                |      |
up     (1/2 res,  32 ch)  -- 1x1 + upsample + skip ----------+      |
head   (full res, 24 ch)  -- 1x1 + upsample + skip -----------------+
classifier                -- 1x1x1 conv, 24 -> 51
```

- **Dilation instead of depth.** The wide layers sit at one quarter resolution, where dilations up to
  8 give a receptive field of more than a metre at 3 mm. Only two cheap convolutions run at full
  resolution ([model.py](seglite_mr/model.py)).
- **One pass, no sliding window.** The whole 3 mm volume goes through the network at once.
- **No 51-channel volume.** The classifier is a 1x1x1 convolution, so it commutes with trilinear
  interpolation: labels are copied where all neighbours agree, and features are interpolated and
  classified only next to a label boundary ([features.py](seglite_mr/features.py)).
- **Any sequence.** MR intensities have no unit, so each scan is scaled between its own 0.5th and
  99.5th percentiles ([preprocess.py](seglite_mr/preprocess.py)). Unlike SegLite-CT there is no crop
  to the body and no 1.5 mm stage.

### Reproduce

`RAW` holds the TotalSegmentator MRI dataset as unpacked from Zenodo: `<id>/mri.nii.gz`,
`<id>/segmentations/<structure>.nii.gz` and `meta.csv`.

```bash
python scripts/prepare_data_mr.py RAW DATA3MM EVAL
```

```bash
python -m seglite_mr.train DATA3MM runs/mr --iters 60000
```

```bash
python scripts/evaluate_mr.py small EVAL results/my_run.json --weights runs/mr/best.pt
```

`scripts/stats.py` compares two result files (paired tests). The ONNX files in `model/` were exported
with `scripts/export_onnx.py` of the SegLite-CT repository.

## In the browser

The website runs the network entirely in a web page. The scan is read and processed on the user's
own device: **nothing is uploaded**.

### What it does

- Reads one NIfTI file or one DICOM MR series (classic or enhanced; uncompressed, RLE, JPEG,
  JPEG Lossless, JPEG-LS, JPEG 2000, HTJ2K).
- Runs the network with ONNX Runtime Web on WebAssembly (threads and SIMD) or WebGPU.
- Shows the result in a tri-planar viewer with a table of volumes (no intensity statistics).
- Exports a NIfTI label map and a CSV table and, for DICOM input, a DICOM Segmentation object and
  an RT Structure Set.

### Run it

It is a static site: any web server will do.

```bash
python3 serve.py
```

then open <http://127.0.0.1:8378/>. `python3 serve.py --lan` serves HTTPS on the local network for
phones and tablets.

The site sends nothing to any other origin and its content-security policy forbids it. For
WebAssembly threads the page must be cross-origin isolated; `serve.py` and `_headers` send the
headers for that, and on hosts that cannot (GitHub Pages) a small service worker adds them.

### Layout

| | |
|---|---|
| `index.html` | the app |
| `js/`, `css/`, `img/` | page code, styles, logos and icons |
| `model/` | the network as ONNX files, with `meta.json` |
| `vendor/` | ONNX Runtime Web and the DICOM codecs, with their licences |
| `serve.py` | local server with the right headers |
| [DEVELOPMENT.md](DEVELOPMENT.md) | how the website works and what was checked |
| `seglite_mr/`, `scripts/`, `weights/` | the Python package, its scripts and the trained weights |
| `results/` | per-image results on the public test partition |

## Credits

Built on [ONNX Runtime Web](https://onnxruntime.ai/) (MIT). Compressed DICOM is decoded with CharLS,
OpenJPEG and OpenJPH through the Cornerstone codecs (MIT/BSD). Label definitions come from
TotalSegmentator, and the network was trained and evaluated on the TotalSegmentator MRI dataset v3.0.0
(Akinci D'Antonoli et al., [arXiv:2405.19492](https://arxiv.org/abs/2405.19492); dataset CC BY 4.0,
doi:10.5281/zenodo.22688334). SegLite-MR is an independent project and is not affiliated with
TotalSegmentator.

## License

The code in this repository is released under the [Apache License 2.0](LICENSE). The files in
`vendor/` keep their own licences, which are included there. The weights in `weights/` and `model/`
were trained on the TotalSegmentator MRI dataset, which is under CC BY 4.0.
