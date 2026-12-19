// DICOM reader for CT image series: classic single-frame CT and enhanced (multi-frame) CT.
// MR image series (classic and enhanced) are read the same way when the MR model is chosen.
// No dependencies apart from the pixel decoders in codecs.js.
//
// Transfer syntaxes read:
//   Implicit / Explicit VR Little Endian, Deflated Explicit VR Little Endian, Explicit VR Big Endian,
//   Encapsulated Uncompressed, RLE Lossless, JPEG Baseline / Extended (8 and 12 bit),
//   JPEG Lossless (both), JPEG-LS (lossless and near-lossless), JPEG 2000 (both), HTJ2K (all three).
// Anything else (video, JPEG XL, ...) is refused with a message naming the syntax.
//
// Patient and study identifiers are copied as raw bytes for one purpose only: writing them into the
// DICOM exports (dicomwrite.js) so that those files belong to the same patient and study. They are
// never decoded, shown or sent anywhere.

import { decodeFrame } from './codecs.js';

const TS = (name, o = {}) => ({ name, explicit: true, le: true, ...o });
export const TRANSFER_SYNTAXES = {
  '1.2.840.10008.1.2': TS('Implicit VR Little Endian', { explicit: false }),
  '1.2.840.10008.1.2.1': TS('Explicit VR Little Endian'),
  '1.2.840.10008.1.2.1.98': TS('Encapsulated Uncompressed Explicit VR Little Endian', { codec: 'raw' }),
  '1.2.840.10008.1.2.1.99': TS('Deflated Explicit VR Little Endian', { deflated: true }),
  '1.2.840.10008.1.2.2': TS('Explicit VR Big Endian', { le: false }),
  '1.2.840.10008.1.2.5': TS('RLE Lossless', { codec: 'rle' }),
  '1.2.840.10008.1.2.4.50': TS('JPEG Baseline', { codec: 'jpeg' }),
  '1.2.840.10008.1.2.4.51': TS('JPEG Extended', { codec: 'jpeg' }),
  '1.2.840.10008.1.2.4.57': TS('JPEG Lossless', { codec: 'jpeg' }),
  '1.2.840.10008.1.2.4.70': TS('JPEG Lossless (first-order prediction)', { codec: 'jpeg' }),
  '1.2.840.10008.1.2.4.80': TS('JPEG-LS Lossless', { codec: 'jpegls' }),
  '1.2.840.10008.1.2.4.81': TS('JPEG-LS Near-lossless', { codec: 'jpegls' }),
  '1.2.840.10008.1.2.4.90': TS('JPEG 2000 Lossless', { codec: 'j2k' }),
  '1.2.840.10008.1.2.4.91': TS('JPEG 2000', { codec: 'j2k' }),
  '1.2.840.10008.1.2.4.201': TS('HTJ2K Lossless', { codec: 'htj2k' }),
  '1.2.840.10008.1.2.4.202': TS('HTJ2K Lossless (RPCL)', { codec: 'htj2k' }),
  '1.2.840.10008.1.2.4.203': TS('HTJ2K', { codec: 'htj2k' }),
};

const UNSUPPORTED_NAMES = {
  '1.2.840.10008.1.2.4.92': 'JPEG 2000 Multi-component Lossless', '1.2.840.10008.1.2.4.93': 'JPEG 2000 Multi-component',
  '1.2.840.10008.1.2.4.94': 'JPIP', '1.2.840.10008.1.2.4.95': 'JPIP Deflate',
  '1.2.840.10008.1.2.4.110': 'JPEG XL Lossless', '1.2.840.10008.1.2.4.111': 'JPEG XL (recompressed JPEG)', '1.2.840.10008.1.2.4.112': 'JPEG XL',
};

const CT_CLASSES = {
  '1.2.840.10008.5.1.4.1.1.2': 'CT Image',
  '1.2.840.10008.5.1.4.1.1.2.1': 'Enhanced CT Image',
  '1.2.840.10008.5.1.4.1.1.2.2': 'Legacy Converted Enhanced CT Image',
};
const MR_CLASSES = {
  '1.2.840.10008.5.1.4.1.1.4': 'MR Image',
  '1.2.840.10008.5.1.4.1.1.4.1': 'Enhanced MR Image',
  '1.2.840.10008.5.1.4.1.1.4.4': 'Legacy Converted Enhanced MR Image',
};
const SOP_NAMES = {
  '1.2.840.10008.5.1.4.1.1.7': 'Secondary Capture',
  '1.2.840.10008.5.1.4.1.1.481.3': 'RT Structure Set',
  '1.2.840.10008.5.1.4.1.1.66.4': 'Segmentation',
  '1.2.840.10008.5.1.4.1.1.481.2': 'RT Dose',
  '1.2.840.10008.5.1.4.1.1.88.67': 'Radiation Dose Structured Report',
  '1.2.840.10008.1.3.10': 'DICOMDIR',
};

// tag -> [key, kind]; kind: s = string, n = number list (DS/IS), u = unsigned short
const WANTED = new Map([
  [0x00080008, ['imageType', 's']], [0x00080016, ['sopClass', 's']], [0x00080018, ['sopInstance', 's']],
  [0x00080060, ['modality', 's']], [0x0008103e, ['seriesDescription', 's']], [0x00180050, ['sliceThickness', 'n']],
  [0x0020000d, ['studyUid', 's']], [0x0020000e, ['seriesUid', 's']], [0x00200013, ['instanceNumber', 'n']],
  [0x00200032, ['position', 'n']], [0x00200037, ['orientation', 'n']], [0x00200052, ['frameOfReference', 's']],
  [0x00280002, ['samples', 'u']], [0x00280004, ['photometric', 's']], [0x00280008, ['frames', 'n']],
  [0x00280010, ['rows', 'u']], [0x00280011, ['cols', 'u']], [0x00280030, ['pixelSpacing', 'n']],
  [0x00280100, ['bitsAllocated', 'u']], [0x00280101, ['bitsStored', 'u']], [0x00280103, ['pixelRepresentation', 'u']],
  [0x00281052, ['intercept', 'n']], [0x00281053, ['slope', 'n']], [0x00282110, ['lossy', 's']],
]);
// Sequences that are read (enhanced multi-frame functional groups); all others are skipped.
const SEQUENCES = new Map([
  [0x52009229, 'shared'], [0x52009230, 'perFrame'], [0x00209113, 'planePosition'], [0x00209116, 'planeOrientation'],
  [0x00289110, 'pixelMeasures'], [0x00289145, 'pixelValueTransformation'],
]);
// Copied verbatim (raw bytes) into DICOM exports. All are text, so byte order does not matter.
export const CARRIED = new Map([
  [0x00080005, 'CS'], [0x00080020, 'DA'], [0x00080030, 'TM'], [0x00080050, 'SH'], [0x00080090, 'PN'], [0x00081030, 'LO'],
  [0x00100010, 'PN'], [0x00100020, 'LO'], [0x00100021, 'LO'], [0x00100030, 'DA'], [0x00100040, 'CS'],
  [0x00200010, 'SH'], [0x00201040, 'LO'],
]);
const LONG_VRS = new Set(['OB', 'OW', 'OF', 'OD', 'OL', 'OV', 'SQ', 'UC', 'UR', 'UT', 'UN', 'SV', 'UV']);
const PIXEL_DATA = 0x7fe00010, ITEM = 0xfffee000, ITEM_END = 0xfffee00d, SEQ_END = 0xfffee0dd;

class Malformed extends Error {}

function text(bytes, a, n) {
  let s = '';
  for (let i = a; i < a + n; i++) s += String.fromCharCode(bytes[i]);
  return s.replace(/[\0 ]+$/, '').trim();
}

/** Skip a sequence or item of undefined length by walking its nested elements. */
function skipUndefined(dv, pos, explicit, le, endTag, depth = 0) {
  if (depth > 32) throw new Malformed('nesting too deep');
  const end = dv.byteLength;
  while (pos + 8 <= end) {
    const tag = (dv.getUint16(pos, le) << 16 | dv.getUint16(pos + 2, le)) >>> 0;
    if (tag === ITEM || tag === ITEM_END || tag === SEQ_END) {
      const len = dv.getUint32(pos + 4, le);
      pos += 8;
      if (tag === endTag) return pos;
      if (tag === ITEM) pos = len === 0xffffffff ? skipUndefined(dv, pos, explicit, le, ITEM_END, depth + 1) : pos + len;
      continue;
    }
    let len, vr = '';
    if (explicit) {
      vr = String.fromCharCode(dv.getUint8(pos + 4), dv.getUint8(pos + 5));
      if (LONG_VRS.has(vr)) { len = dv.getUint32(pos + 8, le); pos += 12; } else { len = dv.getUint16(pos + 6, le); pos += 8; }
    } else { len = dv.getUint32(pos + 4, le); pos += 8; }
    if (len === 0xffffffff) pos = skipUndefined(dv, pos, explicit && vr !== 'UN', le, SEQ_END, depth + 1);
    else pos += len;
  }
  throw new Malformed('unterminated sequence');
}

async function inflateRaw(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/**
 * Read the elements of one data set (the file's, or a sequence item's) into `out`.
 * Returns the position after it. `top` is true for the file's own data set.
 */
function readSet(c, pos, end, explicit, out, depth, top) {
  const { dv, bytes, le } = c;
  if (depth > 16) throw new Malformed('nesting too deep');
  while (pos + 8 <= end) {
    const tag = (dv.getUint16(pos, le) << 16 | dv.getUint16(pos + 2, le)) >>> 0;
    if (tag === ITEM_END) return pos + 8;
    let len, vr = '';
    if (explicit) {
      vr = String.fromCharCode(bytes[pos + 4], bytes[pos + 5]);
      if (LONG_VRS.has(vr)) { len = dv.getUint32(pos + 8, le); pos += 12; } else { len = dv.getUint16(pos + 6, le); pos += 8; }
    } else { len = dv.getUint32(pos + 4, le); pos += 8; }
    if (top && tag === PIXEL_DATA) {
      if (len === 0xffffffff) {
        const fragments = [];
        while (pos + 8 <= end) {
          const t = (dv.getUint16(pos, true) << 16 | dv.getUint16(pos + 2, true)) >>> 0, l = dv.getUint32(pos + 4, true);
          pos += 8;
          if (t === SEQ_END) break;
          if (t !== ITEM || pos + l > end) throw new Malformed('bad encapsulated pixel data');
          fragments.push([pos, l]);
          pos += l;
        }
        out.pixel = { fragments };
      } else {
        if (pos + len > end) throw new Malformed('pixel data is truncated');
        out.pixel = { offset: pos, length: len };
      }
      return end;
    }
    if (top && tag > PIXEL_DATA) return end;
    const key = SEQUENCES.get(tag);
    if (vr === 'SQ' || len === 0xffffffff || (!explicit && key)) {
      const inner = explicit && vr !== 'UN';
      if (!key) { pos = len === 0xffffffff ? skipUndefined(dv, pos, inner, le, SEQ_END) : pos + len; continue; }
      const items = [], stop = len === 0xffffffff ? end : pos + len;
      if (stop > end) throw new Malformed('sequence runs past the end of the file');
      while (pos + 8 <= stop) {
        const t = (dv.getUint16(pos, le) << 16 | dv.getUint16(pos + 2, le)) >>> 0, l = dv.getUint32(pos + 4, le);
        pos += 8;
        if (t === SEQ_END) break;
        if (t !== ITEM) throw new Malformed('bad sequence item');
        const item = {};
        if (l === 0xffffffff) pos = readSet(c, pos, end, inner, item, depth + 1, false);
        else { if (pos + l > end) throw new Malformed('sequence item runs past the end of the file'); readSet(c, pos, pos + l, inner, item, depth + 1, false); pos += l; }
        items.push(item);
      }
      out[key] = items;
      continue;
    }
    if (pos + len > end) throw new Malformed('element runs past the end of the file');
    const want = WANTED.get(tag);
    if (want) {
      const [k, kind] = want;
      if (kind === 'u') out[k] = len >= 2 ? dv.getUint16(pos, le) : undefined;
      else if (kind === 's') out[k] = text(bytes, pos, len);
      else out[k] = text(bytes, pos, len).split('\\').map((v) => parseFloat(v));
    } else if (top && CARRIED.has(tag) && len <= 1024) {
      out.carry.set(tag, bytes.slice(pos, pos + len));
    }
    pos += len;
  }
  return pos;
}

/**
 * Parse one file. Returns null if it is not a DICOM file, otherwise
 * { tsUid, ts, ...wanted elements, carry, shared, perFrame,
 *   pixel: { offset, length } | { fragments: [[offset, length]...] } | null, bytes }.
 * `bytes` is the (possibly inflated) data the offsets refer to.
 */
export async function parseDicom(bytes) {
  if (bytes.length < 140) return null;
  let pos, tsUid = '1.2.840.10008.1.2';
  if (text(bytes, 128, 4) === 'DICM') {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    pos = 132;
    while (pos + 8 <= bytes.length && dv.getUint16(pos, true) === 0x0002) {
      const el = dv.getUint16(pos + 2, true), vr = text(bytes, pos + 4, 2);
      let len;
      if (LONG_VRS.has(vr)) { len = dv.getUint32(pos + 8, true); pos += 12; } else { len = dv.getUint16(pos + 6, true); pos += 8; }
      if (el === 0x0010) tsUid = text(bytes, pos, len);
      pos += len;
    }
  } else {
    // no preamble: accept only what looks like an implicit little-endian data set starting in group 0008
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (dv.getUint16(0, true) !== 0x0008 || dv.getUint32(4, true) > 256) return null;
    pos = 0;
  }
  const ts = TRANSFER_SYNTAXES[tsUid] || { name: UNSUPPORTED_NAMES[tsUid] || 'an unrecognised method', explicit: true, le: true, unsupported: true };
  if (ts.deflated) {
    try { bytes = await inflateRaw(bytes.subarray(pos)); } catch { throw new Malformed('deflated data set could not be inflated'); }
    pos = 0;
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = { tsUid, ts, pixel: null, bytes, carry: new Map() };
  readSet({ dv, bytes, le: ts.le }, pos, bytes.length, ts.explicit, out, 0, true);
  return out;
}

/**
 * The per-slice headers of one parsed file: itself for a single-frame image, one per frame for a
 * multi-frame image (geometry and rescale taken from the functional groups).
 */
function sliceHeaders(d) {
  const n = d.frames && d.frames[0] > 1 ? d.frames[0] : 1;
  const { bytes, shared, perFrame, ...base } = d;
  if (n === 1 && !perFrame) return [base];
  const sh = (shared && shared[0]) || {};
  const pick = (pf, group, key) => (pf[group] && pf[group][0] && pf[group][0][key]) || (sh[group] && sh[group][0] && sh[group][0][key]) || base[key];
  const out = [];
  for (let f = 0; f < n; f++) {
    const pf = (perFrame && perFrame[f]) || {};
    out.push({
      ...base, frame: f + 1, nFrames: n,
      position: pick(pf, 'planePosition', 'position'), orientation: pick(pf, 'planeOrientation', 'orientation'),
      pixelSpacing: pick(pf, 'pixelMeasures', 'pixelSpacing'), sliceThickness: pick(pf, 'pixelMeasures', 'sliceThickness'),
      slope: pick(pf, 'pixelValueTransformation', 'slope'), intercept: pick(pf, 'pixelValueTransformation', 'intercept'),
    });
  }
  return out;
}

function decodeRle(bytes, frag, nPixels) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset + frag[0], frag[1]);
  const nSeg = dv.getUint32(0, true);
  if (nSeg !== 2) throw new Error(`RLE frame has ${nSeg} segments; expected 2 for 16-bit greyscale.`);
  const out = new Uint16Array(nPixels);
  for (let s = 0; s < 2; s++) {
    let p = frag[0] + dv.getUint32(4 + 4 * s, true);
    const stop = s === 0 ? frag[0] + dv.getUint32(8, true) : frag[0] + frag[1];
    const shift = s === 0 ? 8 : 0;
    let o = 0;
    while (o < nPixels && p < stop) {
      const c = bytes[p++];
      if (c < 128) { for (let k = 0; k <= c && o < nPixels; k++) out[o++] |= bytes[p++] << shift; }
      else if (c > 128) { const v = bytes[p++] << shift; for (let k = 0; k < 257 - c && o < nPixels; k++) out[o++] |= v; }
    }
    if (o !== nPixels) throw new Error('RLE pixel data ended early (corrupt or truncated file).');
  }
  return out;
}

/** The bytes of frame `f` (0-based) of encapsulated pixel data. */
function frameBytes(d, f, nFrames) {
  const fr = d.pixel.fragments;
  if (!fr || fr.length < 2) throw new Error('Compressed pixel data has no frame.');
  const data = fr.slice(1);
  let parts;
  if (nFrames === 1) parts = data;
  else if (data.length === nFrames) parts = [data[f]];
  else if (fr[0][1] >= 4 * nFrames) {
    const dv = new DataView(d.bytes.buffer, d.bytes.byteOffset + fr[0][0], fr[0][1]);
    const origin = data[0][0] - 8, a = origin + dv.getUint32(4 * f, true), b = f + 1 < nFrames ? origin + dv.getUint32(4 * f + 4, true) : Infinity;
    parts = data.filter(([p]) => p - 8 >= a && p - 8 < b);
    if (!parts.length) throw new Error('The offset table of the compressed pixel data is wrong.');
  } else throw new Error('Compressed frames are split into fragments without an offset table; the frames cannot be told apart.');
  if (parts.length === 1) return d.bytes.subarray(parts[0][0], parts[0][0] + parts[0][1]);
  const out = new Uint8Array(parts.reduce((s, p) => s + p[1], 0));
  let o = 0;
  for (const [p, l] of parts) { out.set(d.bytes.subarray(p, p + l), o); o += l; }
  return out;
}

/**
 * Decode one slice into `dst` (Float32Array view of rows*cols) as HU. `d` is the parsed file,
 * `h` the slice's header (see sliceHeaders). Returns true if the stored data was lossy-compressed.
 */
async function decodePixels(d, h, dst) {
  const n = h.rows * h.cols, f = (h.frame || 1) - 1, nFrames = h.nFrames || 1, codec = d.ts.codec;
  let raw, lossy = false;
  if (codec === 'rle') {
    if (!d.pixel.fragments || d.pixel.fragments.length < 2 + f) throw new Error('RLE pixel data has no frame.');
    raw = decodeRle(d.bytes, d.pixel.fragments[1 + f], n);
  } else if (codec && codec !== 'raw') {
    if (!d.pixel.fragments) throw new Error(`Pixel data is not encapsulated although the file says it is ${d.ts.name}.`);
    const res = await decodeFrame(codec, frameBytes(d, f, nFrames));
    if (res.rows !== h.rows || res.cols !== h.cols) throw new Error(`The compressed image is ${res.cols}x${res.rows} but the header says ${h.cols}x${h.rows}.`);
    raw = res.data; lossy = res.lossy;
  } else {
    let off, len;
    if (codec === 'raw') { const b = frameBytes(d, f, nFrames); off = b.byteOffset - d.bytes.byteOffset; len = b.length; if (b.buffer !== d.bytes.buffer) throw new Error('Fragmented uncompressed frames are not supported.'); }
    else { off = d.pixel.offset + 2 * n * f; len = d.pixel.length - 2 * n * f; if (d.pixel.fragments) throw new Error('Pixel data is encapsulated although the transfer syntax is uncompressed.'); }
    if (len < 2 * n) throw new Error('Pixel data is shorter than rows x columns x 2 bytes.');
    raw = new Uint16Array(n);
    const dv = new DataView(d.bytes.buffer, d.bytes.byteOffset + off, 2 * n);
    for (let i = 0; i < n; i++) raw[i] = dv.getUint16(2 * i, d.ts.le);
  }
  const bs = h.bitsStored || 16, signed = h.pixelRepresentation === 1;
  const slope = h.slope && Number.isFinite(h.slope[0]) ? h.slope[0] : 1;
  const inter = h.intercept && Number.isFinite(h.intercept[0]) ? h.intercept[0] : 0;
  const mask = bs >= 16 ? 0xffff : (1 << bs) - 1, sh = 32 - bs;
  for (let i = 0; i < n; i++) {
    let v = raw[i] & mask;
    if (signed) v = (v << sh) >> sh;
    dst[i] = v * slope + inter;
  }
  return lossy || h.lossy === '01';
}

const close = (a, b, tol) => a.length === b.length && a.every((v, i) => Math.abs(v - b[i]) <= tol);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** Why a slice cannot be used, or null. */
function imageProblem(d, want = 'CT') {
  const classes = want === 'MR' ? MR_CLASSES : CT_CLASSES, other = want === 'MR' ? CT_CLASSES : MR_CLASSES;
  if (d.modality && d.modality !== want) return `modality is ${d.modality}, not ${want}`;
  if (d.sopClass && !classes[d.sopClass]) return `it is a ${SOP_NAMES[d.sopClass] || other[d.sopClass] || 'non-' + want + '-image object (SOP class ' + d.sopClass + ')'}, not a ${want} image`;
  if (!d.modality && !d.sopClass) return `it does not say it is a ${want} image (no Modality / SOP class)`;
  if (d.ts.unsupported) return `its pixel data is stored with ${d.ts.name} (transfer syntax ${d.tsUid}), which this app does not decode`;
  if (!d.pixel) return 'it has no pixel data';
  if (!d.rows || !d.cols) return 'it has no Rows/Columns';
  if ((d.samples || 1) !== 1 || (d.photometric && d.photometric !== 'MONOCHROME2')) return `unexpected photometric interpretation (${d.photometric || '?'}, ${d.samples} samples per pixel)`;
  if (d.bitsAllocated !== 16) return `${d.bitsAllocated}-bit pixel data is not supported (expected 16)`;
  if (!d.position || d.position.length !== 3 || !d.position.every(Number.isFinite)) return 'it has no ImagePositionPatient';
  if (!d.orientation || d.orientation.length !== 6 || !d.orientation.every(Number.isFinite)) return 'it has no ImageOrientationPatient';
  if (!d.pixelSpacing || d.pixelSpacing.length !== 2 || !d.pixelSpacing.every((v) => v > 0)) return 'it has no PixelSpacing';
  return null;
}

/**
 * Read headers of all files and group them into series.
 * Returns { series: [{ uid, description, files: [{file, d}], count, problem }], skipped, notDicom }.
 * `read(file)` returns a Uint8Array. `modality`: 'CT' or 'MR', the only kind of image accepted.
 */
export async function scanDicomFiles(files, read, progress = () => {}, modality = 'CT') {
  const groups = new Map();
  const reasons = new Map();
  let notDicom = 0, done = 0;
  for (const file of files) {
    let d = null;
    try { d = await parseDicom(await read(file)); } catch (e) { if (!(e instanceof Malformed)) throw e; reasons.set('the file is damaged (' + e.message + ')', (reasons.get('the file is damaged (' + e.message + ')') || 0) + 1); done++; continue; }
    progress(++done / files.length);
    if (!d) { notDicom++; continue; }
    if (/LOCALIZER/i.test(d.imageType || '')) { reasons.set('it is a localizer (scout) image', (reasons.get('it is a localizer (scout) image') || 0) + 1); continue; }
    const uid = d.seriesUid || '(no series UID)';
    if (!groups.has(uid)) groups.set(uid, { uid, description: d.seriesDescription || '', images: [], problems: new Map() });
    const g = groups.get(uid);
    for (const h of sliceHeaders(d)) {
      const problem = imageProblem(h, modality);
      if (problem) g.problems.set(problem, (g.problems.get(problem) || 0) + 1);
      else g.images.push({ file, d: h });
    }
  }
  const series = [...groups.values()].map((g) => {
    let problem = null;
    if (!g.images.length) problem = [...g.problems.keys()][0];
    else { try { planSeries(g.images); } catch (e) { problem = e.message; } }
    return { uid: g.uid, description: g.description, count: g.images.length, images: g.images, problem,
             excluded: [...g.problems.entries()].map(([k, v]) => `${v} image(s) left out: ${k}`),
             dims: g.images.length ? [g.images[0].d.cols, g.images[0].d.rows, g.images.length] : null };
  });
  return { series, notDicom, skipped: [...reasons.entries()].map(([k, v]) => `${v} file(s) skipped: ${k}`) };
}

/** Sort the slices and derive the geometry; throws a readable Error if the series is not one regular volume. */
function planSeries(images) {
  const first = images[0].d;
  for (const { d } of images) {
    if (d.rows !== first.rows || d.cols !== first.cols) throw new Error(`The series is inconsistent: image sizes differ (${first.cols}x${first.rows} and ${d.cols}x${d.rows}).`);
    if (!close(d.orientation, first.orientation, 1e-3)) throw new Error('The series is inconsistent: slices have different orientations.');
    if (!close(d.pixelSpacing, first.pixelSpacing, 1e-4)) throw new Error('The series is inconsistent: slices have different pixel spacing.');
  }
  if (images.length < 2) throw new Error('The series has only one usable image; a volume needs at least two slices.');
  const rowDir = first.orientation.slice(0, 3), colDir = first.orientation.slice(3, 6);
  if (Math.abs(Math.hypot(...rowDir) - 1) > 1e-2 || Math.abs(Math.hypot(...colDir) - 1) > 1e-2 || Math.abs(dot(rowDir, colDir)) > 1e-2) {
    throw new Error('ImageOrientationPatient is not a pair of perpendicular unit vectors.');
  }
  const normal = cross(rowDir, colDir);
  const sorted = images.map((im) => ({ ...im, loc: dot(im.d.position, normal) })).sort((a, b) => a.loc - b.loc);
  const gaps = [];
  for (let i = 1; i < sorted.length; i++) gaps.push(sorted[i].loc - sorted[i - 1].loc);
  const med = [...gaps].sort((a, b) => a - b)[gaps.length >> 1];
  const tol = Math.max(0.01, 0.02 * med);
  if (gaps.some((g) => g < tol)) {
    throw new Error('The series holds several images at the same slice position (for example more than one phase, reconstruction or dose series in one folder). Select a single volume.');
  }
  const bad = gaps.findIndex((g) => Math.abs(g - med) > tol);
  if (bad >= 0) {
    const g = gaps[bad];
    throw new Error(Math.abs(g / med - Math.round(g / med)) < 0.05
      ? `Slices are missing: the gap after slice ${bad + 1} is ${g.toFixed(2)} mm where ${med.toFixed(2)} mm is expected.`
      : `Slice spacing is not uniform (${med.toFixed(2)} mm typical, ${g.toFixed(2)} mm after slice ${bad + 1}); variable-spacing series are not supported.`);
  }
  const p0 = sorted[0].d.position, p1 = sorted[sorted.length - 1].d.position;
  const step = [0, 1, 2].map((r) => (p1[r] - p0[r]) / (sorted.length - 1));
  const along = dot(step, normal);
  const shear = Math.hypot(...step.map((v, r) => v - along * normal[r]));
  if (shear > 0.01 * Math.abs(along) + 1e-3) {
    const deg = Math.atan2(shear, Math.abs(along)) * 180 / Math.PI;
    throw new Error(`The series was acquired with gantry tilt (${deg.toFixed(1)} degrees); tilted series are not supported. Resample it to an untilted volume first.`);
  }
  const [rowSpacing, colSpacing] = first.pixelSpacing;
  // voxel (i = column, j = row, k = slice) -> LPS mm, then LPS -> RAS
  const affine = new Array(16).fill(0);
  for (let r = 0; r < 3; r++) {
    const s = r < 2 ? -1 : 1;
    affine[4 * r] = s * rowDir[r] * colSpacing;
    affine[4 * r + 1] = s * colDir[r] * rowSpacing;
    affine[4 * r + 2] = s * step[r];
    affine[4 * r + 3] = s * p0[r];
  }
  affine[15] = 1;
  return { sorted, affine, step, dims: [first.cols, first.rows, sorted.length] };
}

/**
 * Load the pixel data of one scanned series. Returns { data: Float32Array (HU), dims, affine, lossy,
 * dicom }, where `dicom` is what the DICOM exports need: the slices in volume order with their
 * SOP instances and positions, the geometry in patient (LPS) coordinates and the carried elements.
 */
export async function loadSeries(series, read, progress = () => {}) {
  const { sorted, affine, dims, step } = planSeries(series.images);
  const plane = dims[0] * dims[1];
  const data = new Float32Array(plane * dims[2]);
  let cur = null, lossy = false;
  for (let k = 0; k < sorted.length; k++) {
    const { file, d: h } = sorted[k];
    if (!cur || cur.file !== file) {
      cur = { file, d: await parseDicom(await read(file)) };
      if (!cur.d || !cur.d.pixel) throw new Error(`Could not re-read ${file.name}.`);
    }
    try { lossy = (await decodePixels(cur.d, h, data.subarray(k * plane, (k + 1) * plane))) || lossy; }
    catch (e) { throw new Error(`${file.name}${h.frame ? ', frame ' + h.frame : ''}: ${e.message}`); }
    progress((k + 1) / sorted.length);
  }
  const first = sorted[0].d;
  const missing = !first.studyUid ? 'StudyInstanceUID' : !first.seriesUid ? 'SeriesInstanceUID' : !first.frameOfReference ? 'FrameOfReferenceUID'
    : sorted.some((s) => !s.d.sopInstance || !s.d.sopClass) ? 'SOPInstanceUID' : null;
  const dicom = {
    problem: missing ? `the source images have no ${missing}` : null,
    carry: first.carry, studyUid: first.studyUid, seriesUid: first.seriesUid,
    frameOfReference: first.frameOfReference || null,
    rowDir: first.orientation.slice(0, 3), colDir: first.orientation.slice(3, 6), pixelSpacing: first.pixelSpacing, step,
    thickness: first.sliceThickness && first.sliceThickness[0] > 0 ? first.sliceThickness[0] : null,
    cols: dims[0], rows: dims[1],
    slices: sorted.map((s) => ({ sopClass: s.d.sopClass, sopInstance: s.d.sopInstance, frame: s.d.frame || 0, position: s.d.position })),
  };
  return { data, dims, affine, lossy, dicom };
}
