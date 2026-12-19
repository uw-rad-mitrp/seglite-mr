// Minimal NIfTI-1 / NIfTI-2 reader and NIfTI-1 label-map writer. No dependencies:
// gzip goes through the browser's own DecompressionStream / CompressionStream.

export async function gunzip(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/**
 * Decompress a gzip File/Blob straight from its stream. The last four bytes of a gzip file give
 * the decompressed size, so the result is written into one buffer of that size: neither the
 * compressed bytes nor a second copy of the decompressed ones is ever held.
 */
export async function gunzipFile(file) {
  const tail = new DataView(await file.slice(Math.max(0, file.size - 4)).arrayBuffer());
  const size = tail.byteLength === 4 ? tail.getUint32(0, true) : 0;
  const reader = file.stream().pipeThrough(new DecompressionStream('gzip')).getReader();
  let out = new Uint8Array(size), n = 0, spill = null;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (!spill && n + value.length <= out.length) out.set(value, n);
    else (spill ||= []).push(value);            // the size field was wrong (several members, or over 4 GB)
    n += value.length;
  }
  if (!spill) return n === out.length ? out : out.subarray(0, n);
  const all = new Uint8Array(n);
  let at = n - spill.reduce((a, c) => a + c.length, 0);
  all.set(out.subarray(0, at));
  for (const c of spill) { all.set(c, at); at += c.length; }
  return all;
}

export async function gzip(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

export function isGzip(bytes) {
  return bytes.length > 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
}

const DTYPES = {
  2: [Uint8Array, 1, 'getUint8'], 4: [Int16Array, 2, 'getInt16'], 8: [Int32Array, 4, 'getInt32'],
  16: [Float32Array, 4, 'getFloat32'], 64: [Float64Array, 8, 'getFloat64'], 256: [Int8Array, 1, 'getInt8'],
  512: [Uint16Array, 2, 'getUint16'], 768: [Uint32Array, 4, 'getUint32'],
};

function quaternToMat(b, c, d, qfac, pix, off) {
  const a2 = 1 - (b * b + c * c + d * d);
  let a = 0;
  if (a2 < 1e-7) { const s = 1 / Math.sqrt(b * b + c * c + d * d); b *= s; c *= s; d *= s; } else a = Math.sqrt(a2);
  const R = [a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c),
             2 * (b * c + a * d), a * a + c * c - b * b - d * d, 2 * (c * d - a * b),
             2 * (b * d - a * c), 2 * (c * d + a * b), a * a + d * d - b * b - c * c];
  const z = [pix[0], pix[1], pix[2] * (qfac < 0 ? -1 : 1)];
  const m = new Array(16).fill(0);
  for (let r = 0; r < 3; r++) { for (let k = 0; k < 3; k++) m[4 * r + k] = R[3 * r + k] * z[k]; m[4 * r + 3] = off[r]; }
  m[15] = 1;
  return m;
}

/**
 * Parse a (possibly gzipped) NIfTI file. Returns
 * { data (x fastest, first volume if 4D), dims, affine, pixdim, volumes, header: Uint8Array|null }.
 * `data` is a Float32Array, except that 8- and 16-bit integers stored without scaling are returned
 * as they are (a view of `bytes` where possible): the same values in a quarter or half the memory.
 * `header` is the original 348-byte NIfTI-1 header, reused when writing the label map.
 */
export async function readNifti(bytes, mark = () => {}) {
  if (isGzip(bytes)) {
    try { bytes = await gunzip(bytes); } catch { throw new Error('The file looks gzip-compressed but could not be decompressed (truncated or corrupt).'); }
  }
  mark('gunzip');
  if (bytes.length < 348) throw new Error('Not a NIfTI file (too short).');
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let le = true, version = 0;
  for (const tryLe of [true, false]) {
    const s = dv.getInt32(0, tryLe);
    if (s === 348) { le = tryLe; version = 1; break; }
    if (s === 540) { le = tryLe; version = 2; break; }
  }
  if (!version) throw new Error('Not a NIfTI file (unrecognised header).');
  let dim, datatype, pixdim, voxOffset, slope, inter, qcode, scode, quat, qoff, srow, magic;
  if (version === 1) {
    magic = String.fromCharCode(...bytes.subarray(344, 347));
    if (magic !== 'n+1' && magic !== 'ni1') throw new Error('Not a NIfTI-1 file (bad magic string).');
    if (magic === 'ni1') throw new Error('Two-file NIfTI/Analyze (.hdr + .img) is not supported; please provide a single .nii or .nii.gz file.');
    dim = Array.from({ length: 8 }, (_, i) => dv.getInt16(40 + 2 * i, le));
    datatype = dv.getInt16(70, le);
    pixdim = Array.from({ length: 8 }, (_, i) => dv.getFloat32(76 + 4 * i, le));
    voxOffset = dv.getFloat32(108, le);
    slope = dv.getFloat32(112, le); inter = dv.getFloat32(116, le);
    qcode = dv.getInt16(252, le); scode = dv.getInt16(254, le);
    quat = [0, 1, 2].map((i) => dv.getFloat32(256 + 4 * i, le));
    qoff = [0, 1, 2].map((i) => dv.getFloat32(268 + 4 * i, le));
    srow = Array.from({ length: 12 }, (_, i) => dv.getFloat32(280 + 4 * i, le));
  } else {
    dim = Array.from({ length: 8 }, (_, i) => Number(dv.getBigInt64(16 + 8 * i, le)));
    datatype = dv.getInt16(12, le);
    pixdim = Array.from({ length: 8 }, (_, i) => dv.getFloat64(104 + 8 * i, le));
    voxOffset = Number(dv.getBigInt64(168, le));
    slope = dv.getFloat64(176, le); inter = dv.getFloat64(184, le);
    qcode = dv.getInt32(344, le); scode = dv.getInt32(348, le);
    quat = [0, 1, 2].map((i) => dv.getFloat64(352 + 8 * i, le));
    qoff = [0, 1, 2].map((i) => dv.getFloat64(376 + 8 * i, le));
    srow = Array.from({ length: 12 }, (_, i) => dv.getFloat64(400 + 8 * i, le));
  }
  if (dim[0] < 3 || dim[0] > 7) throw new Error(`Expected a 3D volume; this NIfTI file has ${dim[0]} dimension(s).`);
  const dims = [dim[1], dim[2], dim[3]];
  if (dims.some((n) => n < 1)) throw new Error('The NIfTI header has invalid dimensions.');
  const extra = dim.slice(4, dim[0] + 1).reduce((a, b) => a * Math.max(1, b), 1);
  const dt = DTYPES[datatype];
  if (!dt) throw new Error(`Unsupported NIfTI data type code ${datatype} (supported: 8/16/32-bit integers, 32/64-bit floats).`);
  const n = dims[0] * dims[1] * dims[2];
  const start = Math.max(Math.round(voxOffset), version === 1 ? 352 : 544);
  if (start + n * dt[1] > bytes.length) throw new Error('The NIfTI file is truncated: it holds less image data than its header declares.');

  let affine;
  if (scode > 0) affine = [...srow, 0, 0, 0, 1];
  else if (qcode > 0) affine = quaternToMat(quat[0], quat[1], quat[2], pixdim[0], pixdim.slice(1, 4), qoff);
  else {
    affine = new Array(16).fill(0);
    for (let a = 0; a < 3; a++) { const z = Math.abs(pixdim[1 + a]) || 1; affine[5 * a] = z; affine[4 * a + 3] = -z * (dims[a] - 1) / 2; }
    affine[15] = 1;
  }
  if (!affine.every(Number.isFinite)) throw new Error('The NIfTI header has a non-finite orientation matrix.');

  // scaling as nibabel: applied only when slope is a finite, non-zero number
  const scale = Number.isFinite(slope) && slope !== 0 && Number.isFinite(inter) && !(slope === 1 && inter === 0);
  const hostLe = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
  const abs = bytes.byteOffset + start;
  const compact = !scale && (dt[0] === Int16Array || dt[0] === Uint8Array || dt[0] === Int8Array);
  let data;
  if (compact && (dt[1] === 1 || le === hostLe)) {
    data = abs % dt[1] === 0 ? new dt[0](bytes.buffer, abs, n) : new dt[0](bytes.slice(start, start + n * dt[1]).buffer);
  } else if (compact) {
    data = new dt[0](n);
    for (let i = 0; i < n; i++) data[i] = dv.getInt16(start + 2 * i, le);
  } else if (le === hostLe && abs % dt[1] === 0) {
    data = new Float32Array(n);
    const src = new dt[0](bytes.buffer, abs, n);
    if (scale) for (let i = 0; i < n; i++) data[i] = src[i] * slope + inter;
    else data.set(src);
  } else {
    data = new Float32Array(n);
    const get = dv[dt[2]].bind(dv);
    if (scale) for (let i = 0; i < n; i++) data[i] = get(start + i * dt[1], le) * slope + inter;
    else for (let i = 0; i < n; i++) data[i] = get(start + i * dt[1], le);
  }
  return {
    data, dims, affine, volumes: extra, pixdim: pixdim.slice(1, 4).map((v) => Math.fround(Math.abs(v))),
    header: version === 1 && le ? bytes.slice(0, 348) : null,
  };
}

/**
 * Write a uint8 label map as NIfTI-1 (.nii bytes). When the input was a little-endian NIfTI-1
 * file its header is reused (as the Python tool does), otherwise a fresh header with the
 * affine as sform is written.
 */
export function writeLabelNifti(labels, dims, affine, srcHeader = null, product = 'SegLite-MR') {
  const out = new Uint8Array(352 + labels.length);
  const dv = new DataView(out.buffer);
  if (srcHeader) {
    out.set(srcHeader.subarray(0, 348));
    for (let i = 5; i < 8; i++) dv.setInt16(40 + 2 * i, 1, true);
  } else {
    dv.setInt32(0, 348, true);
    dv.setFloat32(76, 1, true);
    const z = [0, 1, 2].map((c) => Math.hypot(affine[c], affine[4 + c], affine[8 + c]));
    for (let a = 0; a < 3; a++) dv.setFloat32(80 + 4 * a, z[a], true);
    dv.setUint8(123, 2);                      // xyzt_units: millimetres
    dv.setInt16(252, 0, true);                // qform_code: none
    dv.setInt16(254, 1, true);                // sform_code: scanner coordinates
    for (let i = 0; i < 12; i++) dv.setFloat32(280 + 4 * i, affine[i], true);
    const desc = new TextEncoder().encode(`${product} (browser)`);
    out.set(desc, 148);
  }
  dv.setInt16(40, 3, true);
  for (let a = 0; a < 3; a++) dv.setInt16(42 + 2 * a, dims[a], true);
  dv.setInt16(48, 1, true);
  dv.setInt16(70, 2, true);                   // uint8
  dv.setInt16(72, 8, true);                   // bitpix
  dv.setFloat32(108, 352, true);              // vox_offset
  dv.setFloat32(112, 1, true);                // scl_slope
  dv.setFloat32(116, 0, true);                // scl_inter
  dv.setFloat32(124, 0, true); dv.setFloat32(128, 0, true);   // cal_max / cal_min
  out.set([0x6e, 0x2b, 0x31, 0x00], 344);     // "n+1\0"
  out.set(labels, 352);
  return out;
}
