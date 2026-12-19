// Decoders for compressed DICOM pixel data. Each returns the stored 16-bit samples of one
// greyscale frame as a Uint16Array (two's complement bit patterns for signed data).
//
//   JPEG Lossless (SOF3) and sequential DCT JPEG (SOF0/SOF1, 8 or 12 bit): written here, plain JS.
//   JPEG-LS, JPEG 2000, HTJ2K: CharLS, OpenJPEG and OpenJPH compiled to WebAssembly
//   (vendor/codecs), fetched from this app's own origin the first time such a file is opened.

const ZIGZAG = new Uint8Array([
  0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
  35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63]);

/** Huffman table as a 16-bit lookup: entry = code length << 8 | symbol, 0 where no code exists. */
function huffmanLut(b, p) {
  const lut = new Uint16Array(65536);
  let code = 0, v = p + 16;
  for (let len = 1; len <= 16; len++) {
    for (let k = 0; k < b[p + len - 1]; k++) {
      const a = code << (16 - len);
      if (a + (1 << (16 - len)) > 65536) throw new Error('JPEG Huffman table is invalid.');
      lut.fill(len << 8 | b[v++], a, a + (1 << (16 - len)));
      code++;
    }
    code <<= 1;
  }
  return lut;
}

/** Read the marker segments up to the first scan. */
function parseJpegHeader(b) {
  if (b.length < 4 || b[0] !== 0xff || b[1] !== 0xd8) throw new Error('JPEG data does not start with a start-of-image marker.');
  const h = { sof: null, dc: [], ac: [], q: [], ri: 0, scan: null };
  let p = 2;
  while (p + 4 <= b.length) {
    if (b[p] !== 0xff) throw new Error('JPEG marker expected.');
    const m = b[p + 1];
    if (m === 0xff) { p++; continue; }
    const len = b[p + 2] << 8 | b[p + 3], end = p + 2 + len;
    if (len < 2 || end > b.length) throw new Error('JPEG segment runs past the end of the data.');
    let q = p + 4;
    if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc || m === 0xf7) {
      const n = b[q + 5];
      h.sof = { type: m, precision: b[q], rows: b[q + 1] << 8 | b[q + 2], cols: b[q + 3] << 8 | b[q + 4], comps: [] };
      for (let i = 0; i < n; i++) h.sof.comps.push({ id: b[q + 6 + 3 * i], tq: b[q + 8 + 3 * i] });
      if (m === 0xf7) return h;                      // JPEG-LS: the caller hands the stream to CharLS
    } else if (m === 0xc4) {
      while (q < end) {
        const tc = b[q] >> 4, th = b[q] & 15;
        let n = 0;
        for (let i = 1; i <= 16; i++) n += b[q + i];
        (tc ? h.ac : h.dc)[th] = huffmanLut(b, q + 1);
        q += 17 + n;
      }
    } else if (m === 0xdb) {
      while (q < end) {
        const pq = b[q] >> 4, tq = b[q] & 15, t = new Int32Array(64);
        q++;
        for (let i = 0; i < 64; i++) { t[i] = pq ? b[q] << 8 | b[q + 1] : b[q]; q += pq ? 2 : 1; }
        h.q[tq] = t;
      }
    } else if (m === 0xdd) {
      h.ri = b[q] << 8 | b[q + 1];
    } else if (m === 0xda) {
      const ns = b[q];
      h.scan = { comps: [], ss: b[q + 1 + 2 * ns], se: b[q + 2 + 2 * ns], al: b[q + 3 + 2 * ns] & 15, start: end };
      for (let i = 0; i < ns; i++) h.scan.comps.push({ id: b[q + 1 + 2 * i], td: b[q + 2 + 2 * i] >> 4, ta: b[q + 2 + 2 * i] & 15 });
      return h;
    }
    p = end;
  }
  throw new Error('JPEG data has no scan.');
}

/** Bit reader over an entropy-coded segment (removes byte stuffing, stops at markers). */
function bitReader(b, pos) {
  const end = b.length;
  let acc = 0, n = 0, marker = 0;
  const fill = () => {
    while (n <= 24) {
      let v = 0;
      if (!marker && pos < end) {
        v = b[pos];
        if (v === 0xff) {
          const m = pos + 1 < end ? b[pos + 1] : 0xd9;
          if (m === 0) pos += 2; else { marker = m; v = 0; }
        } else pos++;
      }
      acc = (acc << 8 | v) >>> 0;
      n += 8;
    }
  };
  return {
    /** Decode one Huffman symbol. */
    symbol(lut) {
      if (n < 16) fill();
      const e = lut[(acc >>> (n - 16)) & 0xffff];
      if (!e) throw new Error('JPEG data is corrupt (invalid Huffman code).');
      n -= e >> 8;
      return e & 255;
    },
    bits(k) {
      if (n < k) fill();
      n -= k;
      return (acc >>> n) & ((1 << k) - 1);
    },
    /** Skip to just after the next restart marker. */
    restart() {
      acc = 0; n = 0;
      if (!marker) { while (pos + 1 < end && !(b[pos] === 0xff && b[pos + 1] >= 0xd0 && b[pos + 1] <= 0xd7)) pos++; }
      else if (marker < 0xd0 || marker > 0xd7) throw new Error('JPEG data is corrupt (restart marker missing).');
      marker = 0; pos += 2;
    },
  };
}

function decodeLossless(b, h) {
  const { precision: P, rows, cols } = h.sof, psv = h.scan.ss, pt = h.scan.al;
  const lut = h.dc[h.scan.comps[0].td];
  if (!lut) throw new Error('JPEG Lossless data has no Huffman table.');
  if (psv < 1 || psv > 7) throw new Error(`JPEG Lossless predictor ${psv} is not valid.`);
  if (h.ri && h.ri % cols) throw new Error('JPEG Lossless restart intervals that are not whole lines are not supported.');
  const out = new Uint16Array(rows * cols), r = bitReader(b, h.scan.start);
  const init = 1 << (P - pt - 1), riRows = h.ri ? h.ri / cols : 0;
  for (let y = 0, i = 0; y < rows; y++) {
    const first = riRows ? y % riRows === 0 : y === 0;
    if (first && y) r.restart();
    for (let x = 0; x < cols; x++, i++) {
      const t = r.symbol(lut);
      let diff = 0;
      if (t === 16) diff = 32768;
      else if (t) { diff = r.bits(t); if (diff < 1 << (t - 1)) diff -= (1 << t) - 1; }
      let pred;
      if (first) pred = x ? out[i - 1] : init;
      else if (!x) pred = out[i - cols];
      else {
        const ra = out[i - 1], rb = out[i - cols], rc = out[i - cols - 1];
        pred = psv === 1 ? ra : psv === 2 ? rb : psv === 3 ? rc : psv === 4 ? ra + rb - rc
          : psv === 5 ? ra + ((rb - rc) >> 1) : psv === 6 ? rb + ((ra - rc) >> 1) : (ra + rb) >> 1;
      }
      out[i] = pred + diff;
    }
  }
  if (pt) for (let i = 0; i < out.length; i++) out[i] <<= pt;
  return out;
}

const IDCT = (() => {
  const c = new Float64Array(64);
  for (let u = 0; u < 8; u++) for (let x = 0; x < 8; x++) c[8 * u + x] = (u ? 0.5 : Math.SQRT1_2 / 2) * Math.cos((2 * x + 1) * u * Math.PI / 16);
  return c;
})();

function decodeDct(b, h) {
  const { precision: P, rows, cols } = h.sof, sc = h.scan.comps[0];
  const dc = h.dc[sc.td], ac = h.ac[sc.ta], q = h.q[h.sof.comps[0].tq];
  if (!dc || !ac || !q) throw new Error('JPEG data is missing a Huffman or quantisation table.');
  if (P !== 8 && P !== 12) throw new Error(`${P}-bit lossy JPEG is not supported.`);
  const bw = (cols + 7) >> 3, bh = (rows + 7) >> 3, out = new Uint16Array(rows * cols);
  const r = bitReader(b, h.scan.start), F = new Float64Array(64), T = new Float64Array(64);
  const shift = 1 << (P - 1), max = (1 << P) - 1;
  const ext = (v, t) => (v < 1 << (t - 1) ? v - (1 << t) + 1 : v);
  let pred = 0, count = 0;
  for (let by = 0; by < bh; by++) {
    for (let bx = 0; bx < bw; bx++) {
      if (h.ri && count && count % h.ri === 0) { r.restart(); pred = 0; }
      count++;
      F.fill(0);
      const t = r.symbol(dc);
      if (t) pred += ext(r.bits(t), t);
      F[0] = pred * q[0];
      for (let k = 1; k < 64; k++) {
        const rs = r.symbol(ac), s = rs & 15;
        if (!s) { if (rs >> 4 === 15) { k += 15; continue; } break; }
        k += rs >> 4;
        if (k > 63) throw new Error('JPEG data is corrupt (coefficient index out of range).');
        F[ZIGZAG[k]] = ext(r.bits(s), s) * q[k];
      }
      // separable inverse DCT: F[v*8+u] -> T (rows) -> pixels (columns)
      for (let v = 0; v < 8; v++) {
        for (let x = 0; x < 8; x++) {
          let s = 0;
          for (let u = 0; u < 8; u++) s += IDCT[8 * u + x] * F[8 * v + u];
          T[8 * v + x] = s;
        }
      }
      for (let y = 0; y < 8; y++) {
        const py = 8 * by + y;
        if (py >= rows) break;
        for (let x = 0; x < 8; x++) {
          const px = 8 * bx + x;
          if (px >= cols) break;
          let s = 0;
          for (let v = 0; v < 8; v++) s += IDCT[8 * v + y] * T[8 * v + x];
          const val = Math.round(s) + shift;
          out[py * cols + px] = val < 0 ? 0 : val > max ? max : val;
        }
      }
    }
  }
  return out;
}

// ------------------------------------------------------------------------ WebAssembly codecs
const BASE = new URL('../vendor/codecs/', import.meta.url);
const CLASSES = { charls: 'JpegLSDecoder', openjpeg: 'J2KDecoder', openjph: 'HTJ2KDecoder' };
const NAMES = { charls: 'JPEG-LS', openjpeg: 'JPEG 2000', openjph: 'HTJ2K' };
const modules = new Map();

function wasmModule(name) {
  if (!modules.has(name)) {
    modules.set(name, (async () => {
      const [{ default: factory }, res] = await Promise.all([import(new URL(`${name}.mjs`, BASE).href), fetch(new URL(`${name}.wasm`, BASE))]);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return factory({ wasmBinary: await res.arrayBuffer(), print: () => {}, printErr: () => {} });
    })().catch((e) => {
      modules.delete(name);
      throw new Error(`The ${NAMES[name]} decoder could not be loaded (${e.message}). It is fetched from this site the first time it is needed; check the connection and try again.`);
    }));
  }
  return modules.get(name);
}

async function decodeWasm(name, b) {
  const M = await wasmModule(name);
  const dec = new M[CLASSES[name]]();
  try {
    dec.getEncodedBuffer(b.length).set(b);
    try { dec.decode(); } catch (e) { throw new Error(`${NAMES[name]} data could not be decoded${typeof e === 'object' && e && e.message ? ' (' + e.message + ')' : ''}.`); }
    const info = dec.getFrameInfo(), px = dec.getDecodedBuffer();
    if (info.componentCount !== 1) throw new Error(`${NAMES[name]} image has ${info.componentCount} components; expected greyscale.`);
    const n = info.width * info.height, out = new Uint16Array(n);
    if (info.bitsPerSample > 8) {
      if (px.length < 2 * n) throw new Error(`${NAMES[name]} decoder returned too little data.`);
      const dv = new DataView(px.buffer, px.byteOffset, 2 * n);
      for (let i = 0; i < n; i++) out[i] = dv.getUint16(2 * i, true);
    } else if (info.isSigned) { for (let i = 0; i < n; i++) out[i] = px[i] << 24 >> 24; }
    else out.set(px.subarray(0, n));
    return { data: out, rows: info.height, cols: info.width, lossy: name === 'charls' && dec.getNearLossless() > 0 };
  } finally {
    dec.delete();
  }
}

/**
 * Decode one compressed frame. `codec` is 'jpeg', 'jpegls', 'j2k' or 'htj2k'.
 * Returns { data: Uint16Array, rows, cols, lossy }.
 */
export async function decodeFrame(codec, b) {
  if (codec === 'j2k') return decodeWasm('openjpeg', b);
  if (codec === 'htj2k') return decodeWasm('openjph', b);
  if (codec === 'jpegls') return decodeWasm('charls', b);
  const h = parseJpegHeader(b);
  if (!h.sof) throw new Error('JPEG data has no frame header.');
  if (h.sof.type === 0xf7) return decodeWasm('charls', b);
  if (h.sof.comps.length !== 1 || !h.scan || h.scan.comps.length !== 1) throw new Error('Colour JPEG data is not supported; expected one greyscale component.');
  const { rows, cols } = h.sof;
  if (!rows || !cols) throw new Error('JPEG frame header has no size.');
  if (h.sof.type === 0xc3) return { data: decodeLossless(b, h), rows, cols, lossy: false };
  if (h.sof.type === 0xc0 || h.sof.type === 0xc1) return { data: decodeDct(b, h), rows, cols, lossy: true };
  throw new Error(`This kind of JPEG (${h.sof.type === 0xc2 ? 'progressive' : 'frame type 0x' + h.sof.type.toString(16)}) is not supported.`);
}
