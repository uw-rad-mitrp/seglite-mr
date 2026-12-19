# Image codecs (WebAssembly)

Decoders for compressed DICOM pixel data, from the Cornerstone codecs project
(https://github.com/cornerstonejs/codecs, MIT, see LICENSE). Only the decode-only builds are here.

| File | npm package | Wraps | Library licence |
|---|---|---|---|
| `charls.mjs`, `charls.wasm` | `@cornerstonejs/codec-charls` 1.2.7 (`dist/charlswasm_decode.*`) | CharLS (JPEG-LS) | BSD-3-Clause |
| `openjpeg.mjs`, `openjpeg.wasm` | `@cornerstonejs/codec-openjpeg` 1.3.6 (`dist/openjpegwasm_decode.*`) | OpenJPEG (JPEG 2000) | BSD-2-Clause |
| `openjph.mjs`, `openjph.wasm` | `@cornerstonejs/codec-openjph` 2.4.11 (`dist/openjphjs.*`) | OpenJPH (HTJ2K) | BSD-2-Clause |

The `.wasm` files are byte-for-byte the published ones. Each `.mjs` is the published `.js` with one
line appended (`export default <factory>;`) so that it can be imported by a module worker under
this app's Content-Security-Policy. `js/codecs.js` fetches a codec the first time a file needs it
and passes the `.wasm` bytes in, so the file names inside the glue code are not used.
