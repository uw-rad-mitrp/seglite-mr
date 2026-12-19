// Orientation and resampling. Mirrors nibabel's as_closest_canonical and
// seglite_ct/preprocess.py (target_shape, resample_image).
//
// Volumes are stored like NIfTI: index = i + nx * (j + ny * k) ("x fastest").
// Affines are 16 numbers, row-major, mapping voxel indices to RAS millimetres.

const AXIS_CODES = [['L', 'R'], ['P', 'A'], ['I', 'S']];

function inv3(m) {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) return null;
  return [A / det, (c * h - b * i) / det, (b * f - c * e) / det,
          B / det, (a * i - c * g) / det, (c * d - a * f) / det,
          C / det, (b * g - a * h) / det, (a * e - b * d) / det];
}

/** Voxel sizes (column norms of the affine), as nibabel reports them (float32). */
export function zooms(aff) {
  return [0, 1, 2].map((c) => Math.fround(Math.hypot(aff[c], aff[4 + c], aff[8 + c])));
}

/** |det| of the 3x3 part: the volume of one voxel in mm^3. */
export function voxelVolume(aff) {
  const [a, b, c, , d, e, f, , g, h, i] = aff;
  return Math.abs(a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g));
}

/**
 * nibabel.io_orientation: for each input axis, the closest output (R, A, S) axis and direction.
 * Returns the canonical description: for output axis o, `inAxis[o]` is the input axis it comes
 * from and `flip[o]` says whether that input axis runs the other way.
 */
export function canonicalOrientation(aff) {
  const z = [0, 1, 2].map((c) => Math.hypot(aff[c], aff[4 + c], aff[8 + c]) || 1);
  let R = [];
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) R.push(aff[4 * r + c] / z[c]);
  // nearest orthogonal matrix (polar factor) by Newton iteration; equals nibabel's SVD route
  for (let it = 0; it < 30; it++) {
    const inv = inv3(R);
    if (!inv) throw new Error('The image geometry (affine) is degenerate.');
    const next = R.map((v, k) => 0.5 * (v + inv[3 * (k % 3) + Math.floor(k / 3)]));
    const delta = Math.max(...next.map((v, k) => Math.abs(v - R[k])));
    R = next;
    if (delta < 1e-12) break;
  }
  const inAxis = [-1, -1, -1], flip = [false, false, false], codes = ['?', '?', '?'];
  for (let a = 0; a < 3; a++) {
    let best = 0;
    for (let r = 1; r < 3; r++) if (Math.abs(R[3 * r + a]) > Math.abs(R[3 * best + a])) best = r;
    const neg = R[3 * best + a] < 0;
    inAxis[best] = a;
    flip[best] = neg;
    codes[a] = AXIS_CODES[best][neg ? 0 : 1];
    for (let c = 0; c < 3; c++) R[3 * best + c] = 0;
  }
  if (inAxis.includes(-1)) throw new Error('Could not determine the image orientation.');
  return { inAxis, flip, codes: codes.join(''), identity: inAxis.every((a, o) => a === o) && !flip.some(Boolean) };
}

/** Strides/offset that walk an input-grid array in canonical (RAS) order. */
export function canonicalLayout(dims, ornt) {
  const inStride = [1, dims[0], dims[0] * dims[1]];
  const cdims = ornt.inAxis.map((a) => dims[a]);
  const stride = ornt.inAxis.map((a, o) => (ornt.flip[o] ? -inStride[a] : inStride[a]));
  let offset = 0;
  ornt.inAxis.forEach((a, o) => { if (ornt.flip[o]) offset += (dims[a] - 1) * inStride[a]; });
  return { cdims, stride, offset };
}

/** Input grid -> canonical grid (toCanonical) or back. Returns a new array of the same type. */
export function reorient(data, dims, ornt, toCanonical = true) {
  if (ornt.identity) return data;
  const { cdims, stride, offset } = canonicalLayout(dims, ornt);
  const out = new data.constructor(data.length);
  const [cx, cy, cz] = cdims, [sx, sy, sz] = stride;
  let p = 0;
  for (let k = 0; k < cz; k++) {
    for (let j = 0; j < cy; j++) {
      let q = offset + k * sz + j * sy;
      if (toCanonical) for (let i = 0; i < cx; i++, q += sx) out[p++] = data[q];
      else for (let i = 0; i < cx; i++, q += sx) out[q] = data[p++];
    }
  }
  return out;
}

/** The affine of the canonical (reoriented) grid. */
export function canonicalAffine(aff, dims, ornt) {
  const out = new Array(16).fill(0);
  out[15] = 1;
  const origin = [aff[3], aff[7], aff[11]];
  ornt.inAxis.forEach((a, o) => {
    const s = ornt.flip[o] ? -1 : 1;
    for (let r = 0; r < 3; r++) {
      out[4 * r + o] = s * aff[4 * r + a];
      if (ornt.flip[o]) origin[r] += (dims[a] - 1) * aff[4 * r + a];
    }
  });
  for (let r = 0; r < 3; r++) out[4 * r + 3] = origin[r];
  return out;
}

function roundHalfEven(v) {
  const f = Math.floor(v), d = v - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

/** preprocess.target_shape, including its float32 arithmetic and Python's round(). */
export function targetShape(dims, spacing, newSpacing = 3.0) {
  return dims.map((n, a) => Math.max(1, roundHalfEven(Math.fround(Math.fround(n * Math.fround(spacing[a])) / newSpacing))));
}

/**
 * 1D operator "Gaussian smooth (replicate padding), then linear interpolation with
 * align_corners=False and border clamping", as sparse rows: output o reads inputs
 * lo[o] .. lo[o]+len[o]-1 with weights w[off[o] + j].
 */
function axisOperator(n, out) {
  const ratio = n / out;
  const sigma = ratio > 1.05 ? (ratio - 1) / 2 : 0;
  let kernel = [1], r = 0;
  if (sigma > 0) {
    r = Math.max(1, Math.ceil(3 * sigma));
    kernel = [];
    let sum = 0;
    for (let x = -r; x <= r; x++) { const v = Math.fround(Math.exp(-0.5 * (x / sigma) ** 2)); kernel.push(v); sum += v; }
    kernel = kernel.map((v) => Math.fround(v / Math.fround(sum)));
  }
  const lo = new Int32Array(out), len = new Int32Array(out), off = new Int32Array(out);
  const weights = [];
  const acc = new Float64Array(n);
  for (let o = 0; o < out; o++) {
    const src = Math.min(Math.max((o + 0.5) * ratio - 0.5, 0), n - 1);
    const i0 = Math.floor(src), i1 = Math.min(i0 + 1, n - 1), t = src - i0;
    let a = n, b = -1;
    for (const [idx, wt] of [[i0, 1 - t], [i1, t]]) {
      if (wt === 0) continue;
      for (let k = -r; k <= r; k++) {
        const q = Math.min(Math.max(idx + k, 0), n - 1);
        acc[q] += wt * kernel[k + r];
        if (q < a) a = q;
        if (q > b) b = q;
      }
    }
    lo[o] = a; len[o] = b - a + 1; off[o] = weights.length;
    for (let q = a; q <= b; q++) { weights.push(acc[q]); acc[q] = 0; }
  }
  return { lo, len, off, w: Float64Array.from(weights) };
}

/**
 * preprocess.resample_image: (nx,ny,nz) -> outShape, x-fastest Float32Array in and out.
 * Smoothing and interpolation are separable and act on different axes, so they are applied
 * one axis at a time (z, then y, then x), which is mathematically the same as smoothing the
 * whole volume and then sampling it trilinearly. With `box` ({lo, dims}, see bodyBox) only that
 * part of the volume is resampled, exactly as if it had been cut out first.
 */
export function resampleImage(vol, dims, outShape, progress = () => {}, box = null) {
  const [x0, y0, z0] = box ? box.lo : [0, 0, 0];
  const [fx, fy] = dims;                      // the stored volume's row and plane strides
  let [nx, ny, nz] = box ? box.dims : dims;   // the part that is resampled
  const [ox, oy, oz] = outShape;
  let cur = vol;
  // z (reads the box straight out of the stored volume, so no cropped copy is made)
  {
    const op = axisOperator(nz, oz), plane = nx * ny;
    const out = new Float32Array(plane * oz);
    for (let o = 0; o < oz; o++) {
      const d0 = o * plane;
      for (let j = 0; j < op.len[o]; j++) {
        const w = op.w[op.off[o] + j], s0 = ((z0 + op.lo[o] + j) * fy + y0) * fx + x0;
        for (let r = 0; r < ny; r++) {
          const src = cur.subarray(s0 + r * fx, s0 + r * fx + nx), dst = out.subarray(d0 + r * nx, d0 + (r + 1) * nx);
          if (j === 0) for (let p = 0; p < nx; p++) dst[p] = w * src[p];
          else for (let p = 0; p < nx; p++) dst[p] += w * src[p];
        }
      }
      if ((o & 15) === 0) progress(0.6 * o / oz);
    }
    cur = out; nz = oz;
  }
  // y
  {
    const op = axisOperator(ny, oy);
    const out = new Float32Array(nx * oy * nz);
    for (let k = 0; k < nz; k++) {
      for (let o = 0; o < oy; o++) {
        const d0 = (k * oy + o) * nx;
        for (let j = 0; j < op.len[o]; j++) {
          const w = op.w[op.off[o] + j], s0 = (k * ny + op.lo[o] + j) * nx;
          if (j === 0) for (let p = 0; p < nx; p++) out[d0 + p] = w * cur[s0 + p];
          else for (let p = 0; p < nx; p++) out[d0 + p] += w * cur[s0 + p];
        }
      }
    }
    cur = out; ny = oy;
    progress(0.85);
  }
  // x
  {
    const op = axisOperator(nx, ox);
    const out = new Float32Array(ox * ny * nz);
    const lines = ny * nz;
    for (let l = 0; l < lines; l++) {
      const s0 = l * nx, d0 = l * ox;
      for (let o = 0; o < ox; o++) {
        let v = 0;
        const base = s0 + op.lo[o], wo = op.off[o];
        for (let j = 0; j < op.len[o]; j++) v += op.w[wo + j] * cur[base + j];
        out[d0 + o] = v;
      }
    }
    cur = out;
    progress(1);
  }
  return cur;
}

// Voxels above BODY_HU count as body (or table); the box around them gets BODY_MARGIN_MM on each side.
const BODY_HU = -500, BODY_MARGIN_MM = 20;

/**
 * preprocess.body_box: the bounding box of everything denser than BODY_HU on the canonical grid,
 * found on every `step`-th voxel, with a margin. Returns {lo, dims}, or null when nothing is that
 * dense or the box is the whole volume (preprocess.run_in_body_box then runs on the whole volume).
 * The network's feature normalisation uses statistics over all it is given, so a wide field of
 * view that is mostly air shifts them; it is therefore given this box only.
 */
export function bodyBox(vol, dims, spacing, step = 2) {
  const [nx, ny, nz] = dims;
  const first = [nx, ny, nz], last = [-1, -1, -1];
  for (let k = 0; k < nz; k += step) {
    for (let j = 0; j < ny; j += step) {
      const row = (k * ny + j) * nx;
      let a = -1, b = -1;
      for (let i = 0; i < nx; i += step) if (vol[row + i] > BODY_HU) { a = i; break; }
      if (a < 0) continue;
      for (let i = nx - 1 - ((nx - 1) % step); i >= a; i -= step) if (vol[row + i] > BODY_HU) { b = i; break; }
      if (a < first[0]) first[0] = a;
      if (b > last[0]) last[0] = b;
      if (j < first[1]) first[1] = j;
      if (j > last[1]) last[1] = j;
      if (k < first[2]) first[2] = k;
      if (k > last[2]) last[2] = k;
    }
  }
  if (last[0] < 0) return null;
  const lo = [], size = [];
  for (let a = 0; a < 3; a++) {
    const m = Math.ceil(BODY_MARGIN_MM / spacing[a]) + step;
    lo.push(Math.max(0, first[a] - m));
    size.push(Math.min(dims[a], last[a] + step + m) - lo[a]);
  }
  if (lo.every((v) => v === 0) && size.every((v, a) => v === dims[a])) return null;
  return { lo, dims: size };
}

/** Put the labels of a box back into a zero-filled label map of the whole grid. */
export function pasteBox(part, box, dims) {
  const out = new part.constructor(dims[0] * dims[1] * dims[2]);
  const [bx, by, bz] = box.dims, [x0, y0, z0] = box.lo;
  for (let k = 0; k < bz; k++) {
    for (let j = 0; j < by; j++) {
      const s = (k * by + j) * bx;
      out.set(part.subarray(s, s + bx), ((k + z0) * dims[1] + j + y0) * dims[0] + x0);
    }
  }
  return out;
}

export const _test = { axisOperator, roundHalfEven };
