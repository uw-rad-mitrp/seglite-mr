<p align="center"><img src="img/logo.webp" alt="SegLite-MR" width="520"></p>

<p align="center"><a href="https://uw-rad-mitrp.github.io/seglite-mr/"><b>Open SegLite-MR in your browser</b></a> · For CT: <a href="https://uw-rad-mitrp.github.io/seglite-ct/">SegLite-CT</a> (<a href="https://github.com/uw-rad-mitrp/seglite-ct">repository</a>)</p>

# SegLite-MR

Resource-efficient whole-body MR segmentation. SegLite-MR labels the 50 anatomical structures of
TotalSegmentator's `total_mr` task with one compact dilated-convolution network (about 4 million
parameters) that processes the whole examination in one pass at 3 mm. It runs in a web page on a
laptop or a telephone.

**Research use only. Not a medical device.** Not for diagnosis, treatment decisions or any other
clinical use.

This repository holds the website (try it at <https://uw-rad-mitrp.github.io/seglite-mr/>) and the
network as ONNX files. The Python package, the trained weights and the results on the public test
partition are not in this repository yet.

## How it works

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
  resolution.
- **One pass, no sliding window.** The whole 3 mm volume goes through the network at once.
- **No 51-channel volume.** The classifier is a 1x1x1 convolution, so it commutes with trilinear
  interpolation: labels are copied where all neighbours agree, and features are interpolated and
  classified only next to a label boundary.
- **Any sequence.** MR intensities have no unit, so each scan is scaled between its own 0.5th and
  99.5th percentiles. Unlike SegLite-CT there is no crop to the body and no 1.5 mm stage.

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

## Credits

Built on [ONNX Runtime Web](https://onnxruntime.ai/) (MIT). Compressed DICOM is decoded with CharLS,
OpenJPEG and OpenJPH through the Cornerstone codecs (MIT/BSD). Label definitions come from
TotalSegmentator, and the network was trained and evaluated on the TotalSegmentator MRI dataset v3.0.0
(Akinci D'Antonoli et al., [arXiv:2405.19492](https://arxiv.org/abs/2405.19492); dataset CC BY 4.0,
doi:10.5281/zenodo.22688334). SegLite-MR is an independent project and is not affiliated with
TotalSegmentator.

## License

The code in this repository is released under the [Apache License 2.0](LICENSE). The files in
`vendor/` keep their own licences, which are included there. The weights in `model/` were trained on
the TotalSegmentator MRI dataset.
