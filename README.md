<p align="center"><img src="img/logo.webp" alt="SegLite-MR" width="520"></p>

# SegLite-MR

Whole-body MR segmentation that runs entirely in a web page. SegLite-MR labels the 50 anatomical
structures of TotalSegmentator's `total_mr` task with one compact dilated-convolution network (about
4 million parameters, 3 mm, one pass). The scan is read and processed on the user's own device:
**nothing is uploaded**.

Try it at <https://uw-rad-mitrp.github.io/seglite-mr/>. For CT, see
[SegLite-CT](https://github.com/uw-rad-mitrp/seglite-ct).

**Research use only. Not a medical device.** Not for diagnosis, treatment decisions or any other
clinical use.

## What it does

- Reads one NIfTI file or one DICOM MR series (classic or enhanced; uncompressed, RLE, JPEG,
  JPEG Lossless, JPEG-LS, JPEG 2000, HTJ2K). Any sequence: intensities are scaled between each
  scan's own 0.5th and 99.5th percentiles.
- Runs the network with ONNX Runtime Web on WebAssembly (threads and SIMD) or WebGPU.
- Shows the result in a tri-planar viewer with a table of volumes (no intensity statistics: MR
  values have no unit).
- Exports a NIfTI label map and a CSV table and, for DICOM input, a DICOM Segmentation object and
  an RT Structure Set.

## Run it

It is a static site: any web server will do.

```bash
python3 serve.py
```

then open <http://127.0.0.1:8378/>. `python3 serve.py --lan` serves HTTPS on the local network for
phones and tablets.

The site sends nothing to any other origin and its content-security policy forbids it. For
WebAssembly threads the page must be cross-origin isolated; `serve.py` and `_headers` send the
headers for that, and on hosts that cannot (GitHub Pages) a small service worker adds them.

## Layout

| | |
|---|---|
| `index.html` | the app |
| `js/`, `css/`, `img/` | page code, styles, logos and icons |
| `model/` | the network as ONNX files, with `meta.json` (sizes, SHA-256 digests, preprocessing) |
| `vendor/` | ONNX Runtime Web and the DICOM image decoders |
| `serve.py`, `_headers`, `sw.js` | local server and the headers for cross-origin isolation |
| `DEVELOPMENT.md` | how it works and what was checked |

## Credits

Trained and evaluated on the [TotalSegmentator MRI dataset](https://doi.org/10.5281/zenodo.22688334)
v3.0.0 ([Akinci D'Antonoli et al.](https://arxiv.org/abs/2405.19492)), used under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Label definitions are those of
TotalSegmentator (Apache-2.0). SegLite-MR is an independent project and is not affiliated with
TotalSegmentator. Built on ONNX Runtime Web (MIT); compressed DICOM is decoded with CharLS, OpenJPEG
and OpenJPH via the Cornerstone codecs (MIT/BSD).
