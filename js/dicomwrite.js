// Writers for the two DICOM result objects: Segmentation (binary, one frame per structure and
// slice) and RT Structure Set (closed planar contours). Both reference the source images (CT or MR) and
// carry its patient, study and frame-of-reference identifiers. No dependencies.
//
// `src` everywhere is the `dicom` object returned by loadSeries() in dicom.js; `labels` is the label
// volume on the source grid (column fastest, then row, then slice in `src.slices` order).

import { CARRIED } from './dicom.js';
import { CODES } from './codes.js';

const SEG_CLASS = '1.2.840.10008.5.1.4.1.1.66.4', RTSTRUCT_CLASS = '1.2.840.10008.5.1.4.1.1.481.3';
const EXPLICIT_LE = '1.2.840.10008.1.2.1', IMPLICIT_LE = '1.2.840.10008.1.2';
const IMPLEMENTATION_UID = '2.25.211403758126911694870238246415398721453';
const IMPLEMENTATION_NAME = 'TOTALSEGSMALLWEB';
const LONG = new Set(['OB', 'OW', 'SQ', 'UT', 'UN', 'UC', 'UR', 'OF', 'OD', 'OL']);
// Type 2 elements: written empty when the source has no value.
const REQUIRED = new Set([0x00080020, 0x00080030, 0x00080050, 0x00080090, 0x00100010, 0x00100020, 0x00100030, 0x00100040, 0x00200010, 0x00201040]);

/** A new unique identifier derived from a random UUID (PS3.5 B.2). */
export function newUid() {
  let n = 0n;
  for (const b of crypto.getRandomValues(new Uint8Array(16))) n = n << 8n | BigInt(b);
  return '2.25.' + n.toString();
}

/** Decimal string of at most 16 characters. */
function ds(v) {
  let s = v.toFixed(8);
  if (s.length > 16) s = v.toFixed(Math.max(0, 24 - s.length));
  if (s.includes('.')) s = s.replace(/\.?0+$/, '');
  return s === '-0' ? '0' : s;
}

class Writer {
  constructor(explicit) {
    this.explicit = explicit;
    this.buf = new Uint8Array(1 << 16);
    this.dv = new DataView(this.buf.buffer);
    this.n = 0;
    this.enc = new TextEncoder();
  }
  need(k) {
    if (this.n + k <= this.buf.length) return;
    const next = new Uint8Array(Math.max(2 * this.buf.length, this.n + k));
    next.set(this.buf.subarray(0, this.n));
    this.buf = next; this.dv = new DataView(next.buffer);
  }
  u16(v) { this.need(2); this.dv.setUint16(this.n, v, true); this.n += 2; }
  u32(v) { this.need(4); this.dv.setUint32(this.n, v, true); this.n += 4; }
  tag(t) { this.u16(t >>> 16); this.u16(t & 0xffff); }
  /** Element header; returns the position of a 32-bit length field to patch, or -1. */
  header(tag, vr, len) {
    this.tag(tag);
    if (!this.explicit) { this.u32(len); return this.n - 4; }
    this.need(2); this.buf[this.n++] = vr.charCodeAt(0); this.buf[this.n++] = vr.charCodeAt(1);
    if (LONG.has(vr)) { this.u16(0); this.u32(len); return this.n - 4; }
    if (len > 0xfffe) throw new Error(`Value of element ${tag.toString(16)} is too long for explicit VR.`);
    this.u16(len);
    return -1;
  }
  element(tag, vr, value) {
    let bytes;
    if (value instanceof Uint8Array) bytes = value;
    else if (vr === 'US' || vr === 'UL' || vr === 'AT') {
      const list = Array.isArray(value) ? value : [value], w = vr === 'UL' ? 4 : 2;
      bytes = new Uint8Array(list.length * (vr === 'AT' ? 4 : w));
      const dv = new DataView(bytes.buffer);
      list.forEach((v, i) => {
        if (vr === 'AT') { dv.setUint16(4 * i, v >>> 16, true); dv.setUint16(4 * i + 2, v & 0xffff, true); }
        else if (w === 4) dv.setUint32(4 * i, v, true); else dv.setUint16(2 * i, v, true);
      });
    } else {
      const s = Array.isArray(value) ? value.map((v) => (typeof v === 'number' ? (vr === 'DS' ? ds(v) : String(v)) : v)).join('\\')
        : typeof value === 'number' ? (vr === 'DS' ? ds(value) : String(value)) : value;
      const len = s.length + (s.length & 1);
      this.header(tag, vr, len);
      this.need(len);
      const { read, written } = this.enc.encodeInto(s, this.buf.subarray(this.n, this.n + s.length));
      if (read !== s.length || written !== s.length) throw new Error('Non-ASCII text cannot be written.');
      this.n += s.length;
      if (s.length & 1) this.buf[this.n++] = vr === 'UI' ? 0 : 0x20;
      return;
    }
    const pad = bytes.length & 1;
    this.header(tag, vr, bytes.length + pad);
    this.need(bytes.length + pad);
    this.buf.set(bytes, this.n); this.n += bytes.length;
    if (pad) this.buf[this.n++] = vr === 'UI' || vr === 'OB' ? 0 : 0x20;
  }
  /** Elements are [tag, vr, value]; a sequence's value is a list of items, each a list of elements. */
  dataset(elements) {
    for (const [tag, vr, value] of [...elements].sort((a, b) => a[0] - b[0])) {
      if (vr !== 'SQ') { this.element(tag, vr, value); continue; }
      const at = this.header(tag, 'SQ', 0), start = this.n;
      for (const item of value) {
        this.tag(0xfffee000); this.u32(0);
        const s = this.n;
        this.dataset(item);
        this.dv.setUint32(s - 4, this.n - s, true);
      }
      this.dv.setUint32(at, this.n - start, true);
    }
  }
  bytes() { return this.buf.subarray(0, this.n); }
}

function fileMeta(sopClass, sopInstance, transferSyntax) {
  const w = new Writer(true);
  w.dataset([[0x00020001, 'OB', new Uint8Array([0, 1])], [0x00020002, 'UI', sopClass], [0x00020003, 'UI', sopInstance],
             [0x00020010, 'UI', transferSyntax], [0x00020012, 'UI', IMPLEMENTATION_UID], [0x00020013, 'SH', IMPLEMENTATION_NAME]]);
  const body = w.bytes(), out = new Uint8Array(132 + 12 + body.length);
  out.set([0x44, 0x49, 0x43, 0x4d], 128);
  const dv = new DataView(out.buffer);
  dv.setUint16(132, 2, true); dv.setUint16(134, 0, true); out[136] = 0x55; out[137] = 0x4c; dv.setUint16(138, 4, true);
  dv.setUint32(140, body.length, true);
  out.set(body, 144);
  return out;
}

const code = (value, meaning, scheme = 'SCT') => [[0x00080100, 'SH', value], [0x00080102, 'SH', scheme], [0x00080104, 'LO', meaning]];

function stamp() {
  const d = new Date(), p = (v) => String(v).padStart(2, '0');
  return { date: `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}`, time: `${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}` };
}

/** Patient, study, series, equipment and SOP common elements shared by both objects. */
function common(src, o) {
  const els = [];
  for (const [tag, vr] of CARRIED) {
    const raw = src.carry.get(tag);
    if (raw && raw.length) els.push([tag, vr, raw]);
    else if (REQUIRED.has(tag)) els.push([tag, vr, '']);
  }
  els.push(
    [0x00080012, 'DA', o.now.date], [0x00080013, 'TM', o.now.time],
    [0x00080016, 'UI', o.sopClass], [0x00080018, 'UI', o.sopInstance],
    [0x00080021, 'DA', o.now.date], [0x00080031, 'TM', o.now.time],
    [0x00080060, 'CS', o.modality], [0x00080070, 'LO', o.product || 'SegLite-MR'],
    [0x0008103e, 'LO', o.description], [0x00081090, 'LO', `${o.product || 'SegLite-MR'} in the browser`],
    [0x00181000, 'LO', 'none'], [0x00181020, 'LO', o.software],
    [0x0020000d, 'UI', src.studyUid], [0x0020000e, 'UI', o.seriesUid],
    [0x00200011, 'IS', o.seriesNumber], [0x00200013, 'IS', 1],
  );
  if (src.frameOfReference) els.push([0x00200052, 'UI', src.frameOfReference]);
  return els;
}

/** Unique source instances as items of a referenced-instance sequence. */
function instanceItems(src) {
  const seen = new Set(), items = [];
  for (const s of src.slices) {
    if (seen.has(s.sopInstance)) continue;
    seen.add(s.sopInstance);
    items.push([[0x00081150, 'UI', s.sopClass], [0x00081155, 'UI', s.sopInstance]]);
  }
  return items;
}

/** sRGB (0-255) to the 16-bit scaled CIELab triplet DICOM uses for display colours. */
function cielab(r, g, b) {
  const lin = (v) => { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
  const R = lin(r), G = lin(g), B = lin(b);
  const f = (t) => (t > 216 / 24389 ? Math.cbrt(t) : (24389 / 27 * t + 16) / 116);
  const x = f((0.4124564 * R + 0.3575761 * G + 0.1804375 * B) / 0.950456), y = f(0.2126729 * R + 0.7151522 * G + 0.072175 * B);
  const z = f((0.0193339 * R + 0.119192 * G + 0.9503041 * B) / 1.088754);
  const L = 116 * y - 16, a = 500 * (x - y), bb = 200 * (y - z);
  const clamp = (v) => Math.max(0, Math.min(65535, Math.round(v)));
  return [clamp(L * 65535 / 100), clamp((a + 128) * 65535 / 255), clamp((bb + 128) * 65535 / 255)];
}

function segmentItem(number, name, rgb, algorithm) {
  const c = CODES[name] || ['123037004', 'Anatomical Structure', name.slice(0, 16), name.replaceAll('_', ' ')];
  const local = !CODES[name];
  const type = code(c[2], c[3], local ? '99TOTALSEG' : 'SCT');
  if (c[4]) type.push([0x00620011, 'SQ', [code(c[4], c[5])]]);
  const item = [
    [0x00620003, 'SQ', [code(c[0], c[1])]], [0x00620004, 'US', number], [0x00620005, 'LO', name],
    [0x00620008, 'CS', 'AUTOMATIC'], [0x00620009, 'LO', algorithm], [0x0062000d, 'US', cielab(...rgb)],
    [0x0062000f, 'SQ', [type]],
  ];
  if (c[6]) {
    const region = code(c[6], c[7]);
    if (c[8]) region.push([0x00082220, 'SQ', [code(c[8], c[9])]]);
    item.push([0x00082218, 'SQ', [region]]);
  }
  return item;
}

/** Which labels occur, and on which slices. Returns { ids, onSlice: Uint8Array(256 * nSlices) }. */
function presence(labels, plane, nSlices) {
  const onSlice = new Uint8Array(256 * nSlices), any = new Uint8Array(256);
  for (let k = 0, i = 0; k < nSlices; k++) {
    const row = k * 256;
    for (const end = i + plane; i < end; i++) onSlice[row + labels[i]] = 1;
  }
  for (let k = 0; k < nSlices; k++) for (let l = 1; l < 256; l++) if (onSlice[256 * k + l]) any[l] = 1;
  const ids = [];
  for (let l = 1; l < 256; l++) if (any[l]) ids.push(l);
  return { ids, onSlice };
}

/**
 * DICOM Segmentation, BINARY, Explicit VR Little Endian. Segments are numbered 1..N in label
 * order; SegmentLabel is the TotalSegmentator name. Only slices where a structure occurs get a
 * frame. Returns { blob, segments, frames }.
 * o: { names: {id: name}, colors: Uint8 lut (3 per label), software, description, progress }
 */
export function buildSegmentation(src, labels, o) {
  if (src.problem) throw new Error(`A DICOM Segmentation cannot be written: ${src.problem}.`);
  const { rows, cols, slices } = src, plane = rows * cols, K = slices.length;
  const { ids, onSlice } = presence(labels, plane, K);
  if (!ids.length) throw new Error('The segmentation is empty; there is nothing to write.');
  const frameOf = new Int32Array(256 * K).fill(-1);
  const frames = [];
  ids.forEach((id, s) => { for (let k = 0; k < K; k++) if (onSlice[256 * k + id]) { frameOf[256 * k + id] = frames.length; frames.push([s + 1, k]); } });
  const nBytes = Math.ceil(frames.length * plane / 8);
  if (nBytes > 1.6e9) throw new Error(`The DICOM Segmentation would be ${(nBytes / 1e9).toFixed(1)} GB (${frames.length} frames of ${cols}x${rows}), too large to build in the browser. Use the NIfTI label map or the RT Structure Set instead.`);
  const pixels = new Uint8Array(nBytes + (nBytes & 1));
  for (let k = 0, i = 0; k < K; k++) {
    for (let j = 0; j < plane; j++, i++) {
      const l = labels[i];
      if (!l) continue;
      const bit = frameOf[256 * k + l] * plane + j;        // may exceed 2^32: keep it a double
      pixels[Math.floor(bit / 8)] |= 1 << (bit % 8);
    }
    if ((k & 15) === 0) o.progress?.(0.6 * k / K);
  }

  const now = stamp(), sopInstance = newUid(), dimension = newUid();
  const spacing = Math.hypot(...src.step);
  const purpose = [code('121322', 'Source image for image processing operation', 'DCM')];
  const derivation = [code('113076', 'Segmentation', 'DCM')];
  const perFrame = frames.map(([segment, k]) => {
    const s = slices[k];
    const source = [[0x00081150, 'UI', s.sopClass], [0x00081155, 'UI', s.sopInstance], [0x0040a170, 'SQ', purpose]];
    if (s.frame) source.push([0x00081160, 'IS', s.frame]);
    return [
      [0x00089124, 'SQ', [[[0x00082112, 'SQ', [source]], [0x00089215, 'SQ', derivation]]]],
      [0x00209111, 'SQ', [[[0x00209157, 'UL', [segment, k + 1]]]]],
      [0x00209113, 'SQ', [[[0x00200032, 'DS', s.position]]]],
      [0x0062000a, 'SQ', [[[0x0062000b, 'US', segment]]]],
    ];
  });
  const els = common(src, { now, sopClass: SEG_CLASS, sopInstance, modality: 'SEG', seriesUid: newUid(), seriesNumber: 9901,
                            description: o.description, software: o.software, product: o.product });
  els.push(
    [0x00080008, 'CS', ['DERIVED', 'PRIMARY']], [0x00080023, 'DA', now.date], [0x00080033, 'TM', now.time],
    [0x00081115, 'SQ', [[[0x0008114a, 'SQ', instanceItems(src)], [0x0020000e, 'UI', src.seriesUid]]]],
    [0x00209221, 'SQ', [[[0x00209164, 'UI', dimension]]]],
    [0x00209222, 'SQ', [
      [[0x00209164, 'UI', dimension], [0x00209165, 'AT', 0x0062000b], [0x00209167, 'AT', 0x0062000a], [0x00209421, 'LO', 'ReferencedSegmentNumber']],
      [[0x00209164, 'UI', dimension], [0x00209165, 'AT', 0x00200032], [0x00209167, 'AT', 0x00209113], [0x00209421, 'LO', 'ImagePositionPatient']],
    ]],
    [0x00280002, 'US', 1], [0x00280004, 'CS', 'MONOCHROME2'], [0x00280008, 'IS', frames.length],
    [0x00280010, 'US', rows], [0x00280011, 'US', cols], [0x00280100, 'US', 1], [0x00280101, 'US', 1], [0x00280102, 'US', 0],
    [0x00280103, 'US', 0], [0x00282110, 'CS', '00'],
    [0x00620001, 'CS', 'BINARY'], [0x00620013, 'CS', 'NO'],
    [0x00620002, 'SQ', ids.map((id, s) => segmentItem(s + 1, o.names[id] || `label_${id}`, [o.colors[3 * id], o.colors[3 * id + 1], o.colors[3 * id + 2]], o.product || 'SegLite-MR'))],
    [0x00700080, 'CS', 'TOTALSEG_SMALL'], [0x00700081, 'LO', o.description], [0x00700084, 'PN', ''],
    [0x52009229, 'SQ', [[
      [0x00209116, 'SQ', [[[0x00200037, 'DS', [...src.rowDir, ...src.colDir]]]]],
      [0x00289110, 'SQ', [[[0x00180050, 'DS', src.thickness || spacing], [0x00180088, 'DS', spacing], [0x00280030, 'DS', src.pixelSpacing]]]],
    ]]],
    [0x52009230, 'SQ', perFrame],
  );
  const w = new Writer(true);
  w.dataset(els);
  w.tag(0x7fe00010); w.need(8); w.buf[w.n++] = 0x4f; w.buf[w.n++] = 0x42; w.u16(0); w.u32(pixels.length);
  o.progress?.(1);
  return { blob: new Blob([fileMeta(SEG_CLASS, sopInstance, EXPLICIT_LE), w.bytes(), pixels], { type: 'application/dicom' }), segments: ids.length, frames: frames.length };
}

// Outward normal and direction of travel for the four sides of a pixel (top, right, bottom, left),
// walking clockwise on screen with the structure on the right-hand side.
const OX = [0, 1, 0, -1], OY = [-1, 0, 1, 0], DX = [1, 0, -1, 0], DY = [0, 1, 0, -1];

/**
 * Outline every structure on one slice. Each boundary (outer edges and holes alike) becomes one
 * closed polygon through the midpoints between a structure's pixels and their neighbours outside
 * it, i.e. marching squares on the binary mask; pixels touching only at a corner are separate.
 * A pixel centre is inside the polygons exactly when the pixel belongs to the structure.
 * visit(label, points) gets [x0, y0, x1, y1, ...] in doubled pixel coordinates (2 = one pixel).
 */
export function traceSlice(lab, W, H, visit) {
  const seen = new Uint8Array(W * H);
  const at = (x, y) => (x < 0 || y < 0 || x >= W || y >= H ? 0 : lab[y * W + x]);
  for (let y = 0, i = 0; y < H; y++) {
    for (let x = 0; x < W; x++, i++) {
      const L = lab[i];
      if (!L) continue;
      for (let s = 0; s < 4; s++) {
        if (seen[i] & (1 << s) || at(x + OX[s], y + OY[s]) === L) continue;
        const raw = [];
        let cx = x, cy = y, cs = s;
        do {
          seen[cy * W + cx] |= 1 << cs;
          raw.push(2 * cx + OX[cs], 2 * cy + OY[cs]);
          const ax = cx + DX[cs], ay = cy + DY[cs];
          if (at(ax, ay) !== L) cs = (cs + 1) & 3;
          else if (at(ax + OX[cs], ay + OY[cs]) === L) { cx = ax + OX[cs]; cy = ay + OY[cs]; cs = (cs + 3) & 3; }
          else { cx = ax; cy = ay; }
        } while (cx !== x || cy !== y || cs !== s);
        const n = raw.length / 2, pts = [];
        for (let p = 0; p < n; p++) {                      // drop points on a straight run
          const a = 2 * ((p + n - 1) % n), b = 2 * p, c = 2 * ((p + 1) % n);
          if ((raw[b] - raw[a]) * (raw[c + 1] - raw[b + 1]) !== (raw[b + 1] - raw[a + 1]) * (raw[c] - raw[b])) pts.push(raw[b], raw[b + 1]);
        }
        visit(L, pts);
      }
    }
  }
}

/**
 * RT Structure Set, Implicit VR Little Endian (contour data can exceed the 64 KB limit of explicit
 * VR). One ROI per structure, numbered with the TotalSegmentator label; holes are separate
 * contours. Returns { blob, rois, contours, points }.
 * o: { names, colors, software, description, progress }
 */
export function buildStructureSet(src, labels, o) {
  if (src.problem) throw new Error(`An RT Structure Set cannot be written: ${src.problem}.`);
  if (!src.frameOfReference) throw new Error('An RT Structure Set cannot be written: the source images have no FrameOfReferenceUID.');
  const { rows, cols, slices } = src, plane = rows * cols, K = slices.length;
  const [rowSp, colSp] = src.pixelSpacing, r = src.rowDir, c = src.colDir;
  const contours = new Map();
  let nContours = 0, nPoints = 0;
  const r3 = (v) => Math.round(v * 1000) / 1000;
  for (let k = 0; k < K; k++) {
    const s = slices[k], p = s.position;
    const image = [[0x00081150, 'UI', s.sopClass], [0x00081155, 'UI', s.sopInstance]];
    if (s.frame) image.push([0x00081160, 'IS', s.frame]);
    traceSlice(labels.subarray(k * plane, (k + 1) * plane), cols, rows, (L, pts) => {
      const n = pts.length / 2, out = new Array(3 * n);
      for (let i = 0; i < n; i++) {
        const u = pts[2 * i] / 2 * colSp, v = pts[2 * i + 1] / 2 * rowSp;
        out[3 * i] = r3(p[0] + u * r[0] + v * c[0]); out[3 * i + 1] = r3(p[1] + u * r[1] + v * c[1]); out[3 * i + 2] = r3(p[2] + u * r[2] + v * c[2]);
      }
      if (!contours.has(L)) contours.set(L, []);
      const list = contours.get(L);
      list.push([[0x30060016, 'SQ', [image]], [0x30060042, 'CS', 'CLOSED_PLANAR'], [0x30060046, 'IS', n],
                 [0x30060048, 'IS', list.length + 1], [0x30060050, 'DS', out.join('\\')]]);
      nContours++; nPoints += n;
    });
    if ((k & 7) === 0) o.progress?.(0.8 * k / K);
  }
  const ids = [...contours.keys()].sort((a, b) => a - b);
  if (!ids.length) throw new Error('The segmentation is empty; there is nothing to write.');
  const now = stamp(), sopInstance = newUid();
  const name = (id) => o.names[id] || `label_${id}`;
  const els = common(src, { now, sopClass: RTSTRUCT_CLASS, sopInstance, modality: 'RTSTRUCT', seriesUid: newUid(), seriesNumber: 9902,
                            description: o.description, software: o.software, product: o.product });
  els.push(
    [0x00081070, 'PN', ''],
    [0x30060002, 'SH', o.product || 'SegLite-MR'], [0x30060004, 'LO', o.description], [0x30060008, 'DA', now.date], [0x30060009, 'TM', now.time],
    [0x30060010, 'SQ', [[
      [0x00200052, 'UI', src.frameOfReference],
      [0x30060012, 'SQ', [[
        [0x00081150, 'UI', '1.2.840.10008.3.1.2.3.1'], [0x00081155, 'UI', src.studyUid],
        [0x30060014, 'SQ', [[[0x0020000e, 'UI', src.seriesUid], [0x30060016, 'SQ', instanceItems(src)]]]],
      ]]],
    ]]],
    [0x30060020, 'SQ', ids.map((id) => [[0x30060022, 'IS', id], [0x30060024, 'UI', src.frameOfReference], [0x30060026, 'LO', name(id)], [0x30060036, 'CS', 'AUTOMATIC']])],
    [0x30060039, 'SQ', ids.map((id) => [[0x3006002a, 'IS', [o.colors[3 * id], o.colors[3 * id + 1], o.colors[3 * id + 2]]], [0x30060040, 'SQ', contours.get(id)], [0x30060084, 'IS', id]])],
    [0x30060080, 'SQ', ids.map((id, i) => [[0x30060082, 'IS', i + 1], [0x30060084, 'IS', id], [0x300600a4, 'CS', 'ORGAN'], [0x300600a6, 'PN', '']])],
    [0x300e0002, 'CS', 'UNAPPROVED'],
  );
  const w = new Writer(false);
  w.dataset(els);
  o.progress?.(1);
  return { blob: new Blob([fileMeta(RTSTRUCT_CLASS, sopInstance, IMPLICIT_LE), w.bytes()], { type: 'application/dicom' }), rois: ids.length, contours: nContours, points: nPoints };
}
