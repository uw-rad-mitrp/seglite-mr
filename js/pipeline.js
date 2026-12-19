// The numerical pipeline around the network, mirroring seglite_ct/infer.py:
// compute_features / features_lowmem, predict_labels_from_features, upsample_and_classify.
//
// Tensors from the network are (C, X, Y, Z) with z fastest ("C order"); image volumes are
// x fastest (NIfTI order). `run(name, feeds)` executes one of the ONNX graphs and returns
// its first outputs as { name: { data, dims } }.

/**
 * Give an array's memory back now instead of whenever the garbage collector gets to it. The
 * array must not be used afterwards. (ArrayBuffer.prototype.transfer; without it this does nothing.)
 */
export function release(...arrays) {
  for (const a of arrays) {
    try { if (a && a.buffer instanceof ArrayBuffer && typeof a.buffer.transfer === 'function') a.buffer.transfer(0); } catch { /* shared, or already gone */ }
  }
}

/**
 * MR, seglite_mr/preprocess.py::to_unit, first half: the two percentiles (in percent) of the
 * volume that its intensities are scaled between. As there, they are taken on every `step`-th
 * voxel in the order of a (X,Y,Z) array with z fastest, so that at most about `maxSamples` are
 * sorted, and interpolated linearly in float32 as torch.quantile does. `vol` is x fastest.
 */
export function unitRange(vol, dims, percentiles = [0.5, 99.5], maxSamples = 2e6) {
  const [nx, ny, nz] = dims, n = nx * ny * nz, step = Math.max(1, Math.floor(n / maxSamples));
  const sample = new Float32Array(Math.ceil(n / step));
  let m = 0;
  for (let t = 0; t < n; t += step) {
    const k = t % nz, r = (t - k) / nz, j = r % ny, i = (r - j) / ny;
    const v = vol[i + nx * (j + ny * k)];
    if (Number.isFinite(v)) sample[m++] = v;
  }
  if (!m) return { lo: 0, hi: 1 };
  const s = sample.subarray(0, m).sort();
  const quantile = (p) => {
    const rank = Math.fround(Math.fround(p / 100) * (m - 1)), below = Math.floor(rank), w = Math.fround(rank - below);
    const a = s[below], b = s[Math.min(below + 1, m - 1)], d = Math.fround(b - a);
    return w < 0.5 ? Math.fround(a + Math.fround(w * d)) : Math.fround(b - Math.fround(d * Math.fround(1 - w)));
  };
  const lo = quantile(percentiles[0]);
  let hi = quantile(percentiles[1]);
  if (!(hi > lo)) hi = lo + 1;
  release(sample);
  return { lo, hi };
}

/** to_unit, second half: the volume as float32 in [0, 1] between `lo` and `hi` (NaN counts as `lo`). */
export function toUnit(vol, lo, hi) {
  const out = new Float32Array(vol.length), d = Math.fround(hi - lo);
  for (let i = 0; i < vol.length; i++) {
    const v = vol[i], u = v !== v ? 0 : Math.fround(Math.fround(v - lo) / d);
    out[i] = u < 0 ? 0 : u > 1 ? 1 : u;
  }
  return out;
}

/**
 * Normalise, and centre in air of at least `minSize`, rounded up to the network stride.
 * CT: `vol3` is in Hounsfield units, clipped here. MR (meta.modality 'mr'): `vol3` is the unit
 * intensity of toUnit, already within [0, 1], and the padding is meta.air.
 */
export function buildInput(vol3, shape, meta) {
  const [sx, sy, sz] = shape;
  const full = shape.map((s, a) => { const f = Math.max(s, meta.min_size[a]); return f + ((meta.stride - (f % meta.stride)) % meta.stride); });
  const lo = full.map((f, a) => Math.floor((f - shape[a]) / 2));
  const mr = meta.modality === 'mr';
  const air = mr ? Math.fround(meta.air) : Math.fround((meta.hu_min - meta.hu_mean) / meta.hu_std);
  const vmin = mr ? -Infinity : meta.hu_min, vmax = mr ? Infinity : meta.hu_max;
  const [X, Y, Z] = full;
  const x = new Float32Array(X * Y * Z).fill(air);
  const mean = Math.fround(mr ? meta.unit_mean : meta.hu_mean), std = Math.fround(mr ? meta.unit_std : meta.hu_std);
  for (let k = 0; k < sz; k++) {
    for (let j = 0; j < sy; j++) {
      const src = (k * sy + j) * sx;
      for (let i = 0; i < sx; i++) {
        let v = vol3[src + i];
        v = v < vmin ? vmin : v > vmax ? vmax : v;
        x[((i + lo[0]) * Y + j + lo[1]) * Z + k + lo[2]] = Math.fround(Math.fround(v - mean) / std);
      }
    }
  }
  return { x, full, lo };
}

/** Source index pair and weight for 2x linear upsampling with align_corners=False. */
function up2(o, n) {
  const src = Math.max(0, (o + 0.5) * 0.5 - 0.5);
  const i0 = Math.floor(src);
  return [i0, Math.min(i0 + 1, n - 1), src - i0];
}

/** Rows [a0, b0) of the 2x trilinear upsampling of l1 (C, X2, Y2, Z2), written to out (C, d, Y, Z). */
function upsampleSlab(l1, c, dims2, a0, b0, out, Y, Z) {
  const [X2, Y2, Z2] = dims2, d = b0 - a0, plane2 = Y2 * Z2;
  const ky = new Int32Array(2 * Y), wy = new Float32Array(Y), kz = new Int32Array(2 * Z), wz = new Float32Array(Z);
  for (let y = 0; y < Y; y++) { const [i0, i1, t] = up2(y, Y2); ky[2 * y] = i0 * Z2; ky[2 * y + 1] = i1 * Z2; wy[y] = t; }
  for (let z = 0; z < Z; z++) { const [i0, i1, t] = up2(z, Z2); kz[2 * z] = i0; kz[2 * z + 1] = i1; wz[z] = t; }
  const row = new Float32Array(Z2);
  for (let ch = 0; ch < c; ch++) {
    for (let x = 0; x < d; x++) {
      const [i0, i1, tx] = up2(a0 + x, X2);
      const p0 = (ch * X2 + i0) * plane2, p1 = (ch * X2 + i1) * plane2;
      for (let y = 0; y < Y; y++) {
        const ty = wy[y], j0 = ky[2 * y], j1 = ky[2 * y + 1];
        const w00 = (1 - tx) * (1 - ty), w01 = (1 - tx) * ty, w10 = tx * (1 - ty), w11 = tx * ty;
        for (let z = 0; z < Z2; z++) {
          row[z] = w00 * l1[p0 + j0 + z] + w01 * l1[p0 + j1 + z] + w10 * l1[p1 + j0 + z] + w11 * l1[p1 + j1 + z];
        }
        const dst = ((ch * d + x) * Y + y) * Z;
        for (let z = 0; z < Z; z++) { const t = wz[z]; out[dst + z] = (1 - t) * row[kz[2 * z]] + t * row[kz[2 * z + 1]]; }
      }
    }
  }
}

/**
 * The inverse of "instance norm + LeakyReLU" has known statistics: undoing the LeakyReLU must
 * give, per channel, mean = bias and standard deviation = |weight|. A GPU backend that dropped
 * part of the work (timeouts and lost devices return zeros without an error) fails this.
 */
export function checkNormalised(data, channels, params, slope, what) {
  const n = data.length / channels;
  for (let c = 0; c < channels; c++) {
    let s = 0, q = 0;
    for (let i = c * n, e = i + n; i < e; i++) { let v = data[i]; if (v < 0) v /= slope; s += v; q += v * v; }
    const mean = s / n, sd = Math.sqrt(Math.max(q / n - mean * mean, 0));
    const w = Math.abs(params.weight[c]), b = params.bias[c];
    if (!(Math.abs(mean - b) <= 0.03 * w + 1e-3) || !(Math.abs(sd - w) <= 0.03 * w + 1e-3)) {
      throw new Error(`Backend self-check failed: ${what} channel ${c} has mean ${mean.toFixed(4)} / sd ${sd.toFixed(4)}, expected ${b.toFixed(4)} / ${w.toFixed(4)}.`);
    }
  }
}

/**
 * compute_features + features_lowmem. Returns the head features (C, X, Y, Z) on the padded
 * grid `full` (the scan itself occupies lo .. lo + shape).
 */
export async function computeFeatures(run, x, full, meta, { progress = () => {}, validate = false, prof = {}, mark = () => {} } = {}) {
  const [X, Y, Z] = full, plane = Y * Z, vox = X * plane;
  const tick = (k, t) => { prof[k] = (prof[k] || 0) + performance.now() - t; };
  let tt = performance.now();
  const c0 = meta.config.widths[0], C = meta.config.head_width;
  let { s0, l1 } = await run('trunk', { x: { data: x, dims: [1, 1, X, Y, Z] } });
  if (validate) {
    checkNormalised(s0.data, c0, meta.checks.stem, meta.leaky_slope, 'stem');
    checkNormalised(l1.data, c0, meta.checks.lat1, meta.leaky_slope, 'decoder');
  }
  tick('trunk', tt);
  mark('trunk');
  progress(0.5);
  const dims2 = [X / 2, Y / 2, Z / 2];
  const slab = Math.max(4, Math.floor(Math.floor(5e5 / plane) / 2) * 2);
  const f = new Float32Array(C * vox);
  const ssum = new Float64Array(C), ssq = new Float64Array(C);
  for (let a = 0; a < X; a += slab) {
    const b = Math.min(X, a + slab), a0 = Math.max(0, a - 1), b0 = Math.min(X, b + 1), d = b0 - a0;   // halo of 1 for the 3x3x3 conv
    tt = performance.now();
    const u = new Float32Array(2 * c0 * d * plane);
    upsampleSlab(l1.data, c0, dims2, a0, b0, u, Y, Z);
    for (let ch = 0; ch < c0; ch++) {
      u.set(s0.data.subarray((ch * X + a0) * plane, (ch * X + b0) * plane), (c0 + ch) * d * plane);
    }
    tick('headPrep', tt); tt = performance.now();
    const { h } = await run('head', { u: { data: u, dims: [1, 2 * c0, d, Y, Z] } });
    tick('headConv', tt); tt = performance.now();
    release(u);
    for (let ch = 0; ch < C; ch++) {
      const src = h.data.subarray((ch * d + a - a0) * plane, (ch * d + b - a0) * plane);
      f.set(src, (ch * X + a) * plane);
      let s = 0, q = 0;
      for (let i = 0; i < src.length; i++) { const v = src[i]; s += v; q += v * v; }
      if (validate && !(q > 0)) throw new Error('Backend self-check failed: the head convolution returned an empty slab.');
      ssum[ch] += s; ssq[ch] += q;
    }
    release(h.data);
    tick('headCopy', tt);
    progress(0.5 + 0.5 * b / X);
  }
  release(s0.data, l1.data);
  s0 = null; l1 = null;
  tt = performance.now();
  const { weight, bias, eps } = meta.head_norm, slope = Math.fround(meta.leaky_slope);
  for (let ch = 0; ch < C; ch++) {
    const mean = ssum[ch] / vox;
    const scale = weight[ch] / Math.sqrt(Math.max(ssq[ch] / vox - mean * mean, 0) + eps);
    const sc = Math.fround(scale), sh = Math.fround(bias[ch] - mean * scale);
    for (let i = ch * vox, e = i + vox; i < e; i++) {
      const v = Math.fround(Math.fround(f[i] * sc) + sh);
      f[i] = v < 0 ? v * slope : v;
    }
  }
  tick('headNorm', tt);
  return f;
}

/** predict_labels_from_features on the scan's own (unpadded) 3 mm grid: Uint8Array (X, Y, Z), z fastest. */
export async function classifyVolume(run, f, full, lo, shape, C, progress = () => {}) {
  const [X, Y, Z] = full, [sx, sy, sz] = shape, slab = 16;
  const lab = new Uint8Array(sx * sy * sz);
  for (let a = 0; a < sx; a += slab) {
    const d = Math.min(slab, sx - a);
    const t = new Float32Array(C * d * sy * sz);
    let p = 0;
    for (let ch = 0; ch < C; ch++) {
      for (let x = 0; x < d; x++) {
        for (let y = 0; y < sy; y++) {
          const src = ((ch * X + a + x + lo[0]) * Y + y + lo[1]) * Z + lo[2];
          t.set(f.subarray(src, src + sz), p);
          p += sz;
        }
      }
    }
    const { label } = await run('classify', { f: { data: t, dims: [1, C, d, sy, sz] } });
    lab.set(label.data, a * sy * sz);
    release(t);
    progress((a + d) / sx);
  }
  return lab;
}

/**
 * postprocess.remove_islands: for each label in `classes`, keep its largest 26-connected
 * component on the 3 mm grid and give every other voxel of it the best-scoring other label.
 * `lab` (X, Y, Z of `shape`, z fastest) is changed in place. Returns the number of voxels moved.
 */
export function removeIslands(lab, shape, f, full, lo, C, classifier, classes) {
  const [X, Y, Z] = shape, n = lab.length, vox = full[0] * full[1] * full[2];
  const comp = new Int32Array(n), stack = new Int32Array(n), removed = [];
  let next = 0;
  for (const c of classes) {
    const first = next + 1, sizes = [];
    for (let s = 0; s < n; s++) {          // scan order = scipy.ndimage.label numbering
      if (lab[s] !== c || comp[s]) continue;
      const id = ++next;
      let top = 0, size = 0;
      stack[top++] = s; comp[s] = id;
      while (top) {
        const v = stack[--top];
        size++;
        const z = v % Z, y = ((v - z) / Z) % Y, x = (v - z - y * Z) / (Y * Z);
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx; if (xx < 0 || xx >= X) continue;
          for (let dy = -1; dy <= 1; dy++) {
            const yy = y + dy; if (yy < 0 || yy >= Y) continue;
            for (let dz = -1; dz <= 1; dz++) {
              const zz = z + dz; if (zz < 0 || zz >= Z) continue;
              const q = (xx * Y + yy) * Z + zz;
              if (lab[q] === c && !comp[q]) { comp[q] = id; stack[top++] = q; }
            }
          }
        }
      }
      sizes.push(size);
    }
    if (sizes.length < 2) continue;
    let keep = 0;
    for (let i = 1; i < sizes.length; i++) if (sizes[i] > sizes[keep]) keep = i;   // first largest, as argmax
    keep += first;
    for (let s = 0; s < n; s++) if (comp[s] >= first && comp[s] !== keep) removed.push(s);
  }
  // all islands are found on the original map before any voxel is relabelled, as in Python
  const K = classifier.bias.length, W = classifier.weight, v = new Float32Array(C);
  const relabel = new Uint8Array(removed.length);
  for (let r = 0; r < removed.length; r++) {
    const s = removed[r], z = s % Z, y = ((s - z) / Z) % Y, x = (s - z - y * Z) / (Y * Z);
    const p = ((x + lo[0]) * full[1] + y + lo[1]) * full[2] + z + lo[2];
    for (let ch = 0; ch < C; ch++) v[ch] = f[ch * vox + p];
    relabel[r] = bestLabel(W, classifier.bias, v, 0, 1, C, K, (k) => k !== lab[s]);
  }
  for (let r = 0; r < removed.length; r++) lab[removed[r]] = relabel[r];
  return removed.length;
}

/** argmax over the allowed classes of bias + W . v (float32, lowest index wins ties); v[off + ch * step]. */
function bestLabel(W, bias, v, off, step, C, K, allowed) {
  let best = 0, bestScore = -Infinity;
  for (let k = 0; k < K; k++) {
    if (!allowed(k)) continue;
    const w = W[k];
    let s = Math.fround(bias[k]);
    for (let ch = 0; ch < C; ch++) s = Math.fround(s + Math.fround(w[ch] * v[off + ch * step]));
    if (s > bestScore) { bestScore = s; best = k; }
  }
  return best;
}

/** True where a 3x3x3 neighbourhood holds more than one label (max-pool != min-pool). */
export function boundaryMask(lab, shape) {
  const [X, Y, Z] = shape, n = lab.length;
  let mx = Uint8Array.from(lab), mn = Uint8Array.from(lab);
  for (const stride of [1, Z, Y * Z]) {
    const len = stride === 1 ? Z : stride === Z ? Y : X;
    const nmx = new Uint8Array(n), nmn = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const pos = Math.floor(i / stride) % len;
      let a = mx[i], b = mn[i];
      if (pos > 0) { const v = mx[i - stride], w = mn[i - stride]; if (v > a) a = v; if (w < b) b = w; }
      if (pos < len - 1) { const v = mx[i + stride], w = mn[i + stride]; if (v > a) a = v; if (w < b) b = w; }
      nmx[i] = a; nmn[i] = b;
    }
    mx = nmx; mn = nmn;
  }
  for (let i = 0; i < n; i++) mx[i] = mx[i] !== mn[i] ? 1 : 0;
  return mx;
}

// torch computes these index maps in float32; reproduce that so ties fall the same way
function nearestIndex(nOut, nIn) {
  const r = Math.fround(nIn / nOut), out = new Int32Array(nOut);
  for (let o = 0; o < nOut; o++) out[o] = Math.min(Math.trunc(Math.fround(Math.fround(o + 0.5) * r)), nIn - 1);
  return out;
}
function sourceCoord(nOut, nIn) {
  const r = Math.fround(nIn / nOut), out = new Float32Array(nOut);
  for (let o = 0; o < nOut; o++) out[o] = Math.fround(Math.fround(o + 0.5) * r) - 0.5;
  return out;
}
function corners(src, n) {
  const i0 = new Int32Array(src.length), i1 = new Int32Array(src.length), t = new Float32Array(src.length);
  for (let o = 0; o < src.length; o++) {
    const s = Math.min(Math.max(src[o], 0), n - 1);
    i0[o] = Math.floor(s); i1[o] = Math.min(i0[o] + 1, n - 1); t[o] = s - i0[o];
  }
  return { i0, i1, t };
}

/**
 * upsample_and_classify: labels on the native canonical grid `outDims` (x fastest).
 * Copies the 3 mm label where its 3x3x3 neighbourhood is uniform; elsewhere (refine=true)
 * interpolates the features trilinearly at the voxel and classifies them there.
 * `restrict` (the classifier, given when `lab` has been cleaned up) limits each refined voxel to
 * the labels of the 8 voxels of `lab` around it, so that nothing the clean-up removed returns.
 */
export async function upsampleAndClassify(run, f, full, lo, shape, lab, outDims, C, { refine = true, batch = 1 << 17, progress = () => {}, prof = {}, restrict = null } = {}) {
  const [nx, ny, nz] = outDims, [fx, fy, fz] = shape, [X, Y, Z] = full;
  const vox = X * Y * Z;
  const ix = nearestIndex(nx, fx), iy = nearestIndex(ny, fy), iz = nearestIndex(nz, fz);
  const xo = Int32Array.from(ix, (v) => v * fy * fz), yo = Int32Array.from(iy, (v) => v * fz);
  const seg = new Uint8Array(nx * ny * nz);
  // 1. nearest-neighbour copy of the 3 mm labels, in the output's own order
  for (let k = 0; k < nz; k++) {
    const zk = iz[k];
    for (let j = 0; j < ny; j++) {
      const base = yo[j] + zk, row = (k * ny + j) * nx;
      for (let i = 0; i < nx; i++) seg[row + i] = lab[xo[i] + base];
    }
  }
  if (!refine) { progress(1); return { seg, refined: 0 }; }

  // 2. boundary voxels. They are visited x-outermost / z-innermost, the order in which the
  // features are stored, and each batch is interpolated one channel at a time, so that memory
  // is read in a few forward-moving streams instead of 8 x C scattered ones per voxel.
  const boundary = boundaryMask(lab, shape);
  const cx = corners(sourceCoord(nx, fx), fx), cy = corners(sourceCoord(ny, fy), fy), cz = corners(sourceCoord(nz, fz), fz);
  const pts = new Int32Array(batch), idx = new Int32Array(8 * batch), wgt = new Float32Array(8 * batch);
  const feat = new Float32Array(C * batch);
  let count = 0, refined = 0;
  // Python takes the 8 neighbours from floor(source) and floor(source) + 1, each clamped
  const near = (src, n, mul) => {
    const a = new Int32Array(src.length), b = new Int32Array(src.length);
    for (let o = 0; o < src.length; o++) {
      const fl = Math.floor(src[o]);
      a[o] = Math.min(Math.max(fl, 0), n - 1) * mul; b[o] = Math.min(Math.max(fl + 1, 0), n - 1) * mul;
    }
    return [a, b];
  };
  const nbr = restrict ? new Uint8Array(8 * batch) : null;
  const [nxa, nxb] = restrict ? near(sourceCoord(nx, fx), fx, fy * fz) : [], [nya, nyb] = restrict ? near(sourceCoord(ny, fy), fy, fz) : [];
  const [nza, nzb] = restrict ? near(sourceCoord(nz, fz), fz, 1) : [];
  const K = restrict ? restrict.bias.length : 0;
  const flush = async () => {
    if (!count) return;
    const t0 = performance.now();
    const data = count === batch ? feat : new Float32Array(C * count);
    for (let ch = 0; ch < C; ch++) {
      const o = ch * vox, d = ch * count;
      for (let p = 0, b = 0; p < count; p++, b += 8) {
        data[d + p] = wgt[b] * f[o + idx[b]] + wgt[b + 1] * f[o + idx[b + 1]] + wgt[b + 2] * f[o + idx[b + 2]] + wgt[b + 3] * f[o + idx[b + 3]]
          + wgt[b + 4] * f[o + idx[b + 4]] + wgt[b + 5] * f[o + idx[b + 5]] + wgt[b + 6] * f[o + idx[b + 6]] + wgt[b + 7] * f[o + idx[b + 7]];
      }
    }
    const t1 = performance.now();
    const { label } = await run('classify', { f: { data, dims: [1, C, count, 1, 1] } });
    if (restrict) {
      for (let p = 0, b = 0; p < count; p++, b += 8) {
        let l = label.data[p];
        if (l !== nbr[b] && l !== nbr[b + 1] && l !== nbr[b + 2] && l !== nbr[b + 3] && l !== nbr[b + 4] && l !== nbr[b + 5] && l !== nbr[b + 6] && l !== nbr[b + 7]) {
          const ok = (k) => k === nbr[b] || k === nbr[b + 1] || k === nbr[b + 2] || k === nbr[b + 3] || k === nbr[b + 4] || k === nbr[b + 5] || k === nbr[b + 6] || k === nbr[b + 7];
          l = bestLabel(restrict.weight, restrict.bias, data, p, count, C, K, ok);
        }
        seg[pts[p]] = l;
      }
    } else {
      for (let p = 0; p < count; p++) seg[pts[p]] = label.data[p];
    }
    prof.refineGather = (prof.refineGather || 0) + t1 - t0;
    prof.refineClassify = (prof.refineClassify || 0) + performance.now() - t1;
    refined += count; count = 0;
  };
  const plane = nx * ny;
  for (let i = 0; i < nx; i++) {
    const tx = cx.t[i], x0 = (cx.i0[i] + lo[0]) * Y, x1 = (cx.i1[i] + lo[0]) * Y, xq = xo[i];
    for (let j = 0; j < ny; j++) {
      const ty = cy.t[j], q0 = xq + yo[j], out = j * nx + i;
      const a00 = (x0 + cy.i0[j] + lo[1]) * Z + lo[2], a01 = (x0 + cy.i1[j] + lo[1]) * Z + lo[2];
      const a10 = (x1 + cy.i0[j] + lo[1]) * Z + lo[2], a11 = (x1 + cy.i1[j] + lo[1]) * Z + lo[2];
      for (let k = 0; k < nz; k++) {
        if (!boundary[q0 + iz[k]]) continue;
        const tz = cz.t[k], z0 = cz.i0[k], z1 = cz.i1[k], b = 8 * count;
        idx[b] = a00 + z0; wgt[b] = (1 - tx) * (1 - ty) * (1 - tz);
        idx[b + 1] = a00 + z1; wgt[b + 1] = (1 - tx) * (1 - ty) * tz;
        idx[b + 2] = a01 + z0; wgt[b + 2] = (1 - tx) * ty * (1 - tz);
        idx[b + 3] = a01 + z1; wgt[b + 3] = (1 - tx) * ty * tz;
        idx[b + 4] = a10 + z0; wgt[b + 4] = tx * (1 - ty) * (1 - tz);
        idx[b + 5] = a10 + z1; wgt[b + 5] = tx * (1 - ty) * tz;
        idx[b + 6] = a11 + z0; wgt[b + 6] = tx * ty * (1 - tz);
        idx[b + 7] = a11 + z1; wgt[b + 7] = tx * ty * tz;
        if (restrict) {
          const pa = nxa[i] + nya[j], pb = nxa[i] + nyb[j], pc = nxb[i] + nya[j], pd = nxb[i] + nyb[j], za = nza[k], zb = nzb[k];
          nbr[b] = lab[pa + za]; nbr[b + 1] = lab[pa + zb]; nbr[b + 2] = lab[pb + za]; nbr[b + 3] = lab[pb + zb];
          nbr[b + 4] = lab[pc + za]; nbr[b + 5] = lab[pc + zb]; nbr[b + 6] = lab[pd + za]; nbr[b + 7] = lab[pd + zb];
        }
        pts[count++] = k * plane + out;
        if (count === batch) await flush();
      }
    }
    if ((i & 7) === 0) progress(i / nx);
  }
  await flush();
  progress(1);
  return { seg, refined };
}

// ------------------------------------------------------------------------------------------
// Low-memory trunk. trunk.onnx sees the whole volume; its stem alone (16 channels at full
// resolution, before and after normalisation, plus the copy handed back) costs about 200 bytes
// per voxel of the padded grid. Here the two full-resolution convolutions run slab by slab
// (stem.onnx, down.onnx), the runtime normalises one stem channel at a time (norm1.onnx), and
// the stem features are never stored: the runtime's normalisation is y = x * scale + shift in
// float32 with one scale and one shift per channel, so those two numbers are recovered from its
// output, checked against every voxel, and the features recomputed from them where needed.
// The same nodes and weights as trunk.onnx (see web/split_trunk.py), so the same numbers.

const fbuf = new Float32Array(1), ubuf = new Uint32Array(fbuf.buffer);
/** The float32 `k` representable steps away from `v`. */
function stepFloat(v, k) {
  fbuf[0] = v;
  let i = ubuf[0] & 0x80000000 ? -(ubuf[0] & 0x7fffffff) : ubuf[0];
  i += k;
  ubuf[0] = i < 0 ? (0x80000000 | -i) >>> 0 : i;
  return fbuf[0];
}

/**
 * A float32 pair (scale, shift) with y[i] === fround(fround(x[i] * scale) + shift) for every i,
 * or null if there is none close to the least-squares answer.
 */
export function fitAffine(x, y) {
  const n = x.length;
  // least squares in double precision lands within a few float32 steps of the pair that was used
  let sx = 0, sy = 0;
  for (let i = 0; i < n; i++) { sx += x[i]; sy += y[i]; }
  const mx = sx / n, my = sy / n;
  let sxx = 0, sxy = 0, small = 0;
  for (let i = 0; i < n; i++) {
    const dx = x[i] - mx; sxx += dx * dx; sxy += dx * (y[i] - my);
    if (Math.abs(y[i]) < Math.abs(y[small])) small = i;
  }
  const est = sxx > 0 ? sxy / sxx : 0, estShift = my - est * mx;
  const stride = Math.max(1, Math.floor(n / 257));
  const fits = (sc, sh) => {
    for (let i = 0; i < n; i += stride) if (Math.fround(Math.fround(x[i] * sc) + sh) !== y[i]) return false;
    for (let i = 0; i < n; i++) if (Math.fround(Math.fround(x[i] * sc) + sh) !== y[i]) return false;
    return true;
  };
  const steps = (k) => { const o = [0]; for (let i = 1; i <= k; i++) o.push(i, -i); return o; };
  const near = steps(8), wide = steps(256);
  for (const ks of steps(32)) {
    const sc = stepFloat(Math.fround(est), ks);
    // the shift is pinned down best by the output closest to zero, where float32 is finest
    const pinned = Math.fround(y[small] - Math.fround(x[small] * sc));
    for (const js of near) { const sh = stepFloat(pinned, js); if (fits(sc, sh)) return { scale: sc, shift: sh }; }
    for (const js of wide) { const sh = stepFloat(Math.fround(estShift), js); if (fits(sc, sh)) return { scale: sc, shift: sh }; }
  }
  return null;
}

/** trunk.onnx as it is: both outputs held. `fill` copies stem rows [a0, b0) of every channel into u at `at`. */
async function wholeTrunk(run, x, full, meta, { validate = false, mark = () => {} } = {}) {
  const [X, Y, Z] = full, plane = Y * Z, c0 = meta.config.widths[0];
  const { s0, l1 } = await run('trunk', { x: { data: x, dims: [1, 1, X, Y, Z] } });
  if (validate) {
    checkNormalised(s0.data, c0, meta.checks.stem, meta.leaky_slope, 'stem');
    checkNormalised(l1.data, c0, meta.checks.lat1, meta.leaky_slope, 'decoder');
  }
  mark('trunk');
  return {
    kind: 'whole', l1: l1.data,
    async fill(u, at, a0, b0) {
      const n = (b0 - a0) * plane;
      for (let ch = 0; ch < c0; ch++) u.set(s0.data.subarray((ch * X + a0) * plane, (ch * X + b0) * plane), at + ch * n);
    },
    free() { release(s0.data, l1.data); },
  };
}

/** The same two outputs from the pieces; the stem features are recomputed on demand instead of held. */
async function splitTrunk(run, x, full, meta, { progress = () => {}, prof = {}, mark = () => {} } = {}) {
  const [X, Y, Z] = full, plane = Y * Z, vox = X * plane;
  const [c0, c1] = meta.config.widths, slope = Math.fround(meta.leaky_slope);
  const slab = Math.max(4, Math.floor(Math.floor(5e5 / plane) / 2) * 2);
  const tick = (k, t) => { prof[k] = (prof[k] || 0) + performance.now() - t; };
  /** Raw stem convolution for rows [a0, b0): (c0, d, Y, Z) with row a0 at `skip`. */
  const stemRows = async (a0, b0) => {
    const i0 = Math.max(0, a0 - 1), i1 = Math.min(X, b0 + 1);          // halo of 1 for the 3x3x3 conv
    const { c } = await run('stem', { x: { data: x.subarray(i0 * plane, i1 * plane), dims: [1, 1, i1 - i0, Y, Z] } });
    return { data: c.data, d: i1 - i0, skip: a0 - i0 };
  };

  /** The stem features (convolution, normalisation, LeakyReLU) of rows [a0, b0), all channels, into u at `at`. */
  async function stemFeatures(u, at, a0, b0) {
    const { data, d, skip } = await stemRows(a0, b0);
    const n = (b0 - a0) * plane;
    for (let ch = 0; ch < c0; ch++) {
      const k = sc[ch], o = sh[ch];
      for (let i = (ch * d + skip) * plane, e = i + n, q = at + ch * n; i < e; i++, q++) {
        const v = Math.fround(Math.fround(data[i] * k) + o);
        u[q] = v < 0 ? v * slope : v;
      }
    }
    release(data);
  }

  // 1. The runtime's own instance normalisation of the stem, one channel at a time, reduced to a
  // scale and a shift per channel. A channel has to be whole for that, so the stem convolution is
  // run over the volume once per group of four channels and only those four are kept.
  let tt = performance.now();
  const sc = new Float32Array(c0), sh = new Float32Array(c0);
  const { weight, bias } = meta.checks.stem, group = 4;
  for (let g = 0; g < c0; g += group) {
    const chans = Math.min(group, c0 - g);
    const raw = Array.from({ length: chans }, () => new Float32Array(vox));
    for (let a = 0; a < X; a += slab) {
      const b = Math.min(X, a + slab);
      const { data, d, skip } = await stemRows(a, b);
      for (let k = 0; k < chans; k++) raw[k].set(data.subarray(((g + k) * d + skip) * plane, ((g + k) * d + skip + b - a) * plane), a * plane);
      release(data);
    }
    for (let k = 0; k < chans; k++) {
      const ch = g + k;
      const { y } = await run('norm1', {
        v: { data: raw[k], dims: [1, 1, X, Y, Z] },
        scale: { data: Float32Array.of(weight[ch]), dims: [1] }, bias: { data: Float32Array.of(bias[ch]), dims: [1] },
      });
      const fit = fitAffine(raw[k], y.data);
      release(y.data);
      if (!fit) { release(...raw); throw Object.assign(new Error('the normalisation of the stem could not be reproduced'), { splitUnavailable: true }); }
      sc[ch] = fit.scale; sh[ch] = fit.shift;
    }
    release(...raw);
    progress(0.15 * (g + chans) / c0, 'trunk');
  }
  tick('stemNorm', tt); tt = performance.now();
  mark('norm');

  // 3. the stride-2 convolution after the stem, on slabs of the normalised stem features
  const X2 = X / 2, plane2 = plane / 4;
  const down = new Float32Array(c1 * X2 * plane2);
  const rows = Math.max(2, slab / 2);
  for (let oa = 0; oa < X2; oa += rows) {
    // output row o reads input rows 2o-1 .. 2o+1: start one output row early and drop that row
    const ob = Math.min(X2, oa + rows), ia = Math.max(0, 2 * (oa - 1)), ib = 2 * ob, d = ib - ia;
    const s = new Float32Array(c0 * d * plane);
    await stemFeatures(s, 0, ia, ib);
    const { r } = await run('down', { s: { data: s, dims: [1, c0, d, Y, Z] } });
    release(s);
    const od = d / 2, skip = oa - ia / 2;
    for (let k = 0; k < c1; k++) down.set(r.data.subarray((k * od + skip) * plane2, (k * od + skip + ob - oa) * plane2), (k * X2 + oa) * plane2);
    release(r.data);
    progress(0.15 + 0.1 * ob / X2, 'trunk');
  }
  tick('downConv', tt); tt = performance.now();
  mark('down');

  // 4. everything after it, at half resolution and below
  const { l1 } = await run('rest', { r: { data: down, dims: [1, c1, X2, Y / 2, Z / 2] } });
  release(down);
  tick('trunk', tt);
  mark('trunk');
  return { kind: 'split', l1: l1.data, fill: stemFeatures, free() { release(l1.data); } };
}

/**
 * The low-memory pipeline: the whole of compute_features, predict_labels_from_features and
 * upsample_and_classify without ever holding the stem features (splitTrunk above) or the feature
 * array (head_width x the padded 3 mm grid, in float32: the largest array of the pipeline). The
 * head convolution is run twice instead. The first pass only gathers
 * each channel's mean and variance, which the normalisation needs before any feature can be
 * used. The second pass normalises each slab as it comes and keeps the last few x-rows of
 * features in a ring; labelling (16 rows at a time) and boundary refinement follow close behind
 * it and read from that ring.
 *
 * Every number is computed by the same operations, on the same slabs and batches, in the same
 * order as computeFeatures + classifyVolume + upsampleAndClassify, so the label map is identical.
 * There is no clean-up here: removing islands needs the features of arbitrary voxels afterwards.
 *
 * Returns { seg (native canonical grid, x fastest), refined, ms: { network, classify, upsample },
 * trunk: 'split', or 'whole' when the pieces could not be used and trunk.onnx was run instead }.
 * `split: false` asks for trunk.onnx from the start (a GPU backend: its arithmetic is not the
 * runtime's float32, so the normalisation could not be recovered).
 */
export async function segmentStreaming(run, x, full, lo, shape, outDims, meta, { refine = true, batch = 1 << 17, progress = () => {}, validate = false, prof = {}, mark = () => {}, split = true } = {}) {
  const [X, Y, Z] = full, plane = Y * Z, vox = X * plane;
  const [fx, fy, fz] = shape, [nx, ny, nz] = outDims, [lo0, lo1, lo2] = lo;
  const c0 = meta.config.widths[0], C = meta.config.head_width;
  const ms = { network: 0, classify: 0, upsample: 0 };
  const tick = (k, t) => { prof[k] = (prof[k] || 0) + performance.now() - t; };
  let tt = performance.now(), t0 = tt;

  progress(0, 'trunk');
  let src = null;
  if (split) {
    try { src = await splitTrunk(run, x, full, meta, { progress, prof, mark }); } catch (e) { if (!e.splitUnavailable) throw e; }
  }
  if (!src) { src = await wholeTrunk(run, x, full, meta, { validate, mark }); tick('trunk', tt); }
  progress(0.3, 'stats');

  const dims2 = [X / 2, Y / 2, Z / 2];
  const slab = Math.max(4, Math.floor(Math.floor(5e5 / plane) / 2) * 2);
  /** The head convolution for rows [a, b): its raw output (C, d, Y, Z) and the offset of row a in it. */
  const head = async (a, b) => {
    const a0 = Math.max(0, a - 1), b0 = Math.min(X, b + 1), d = b0 - a0;   // halo of 1 for the 3x3x3 conv
    let t = performance.now();
    const u = new Float32Array(2 * c0 * d * plane);
    upsampleSlab(src.l1, c0, dims2, a0, b0, u, Y, Z);
    await src.fill(u, c0 * d * plane, a0, b0);
    tick('headPrep', t); t = performance.now();
    const { h } = await run('head', { u: { data: u, dims: [1, 2 * c0, d, Y, Z] } });
    tick('headConv', t);
    release(u);
    return { h: h.data, d, skip: a - a0 };
  };

  // pass 1: the statistics of every channel over the whole padded grid
  const ssum = new Float64Array(C), ssq = new Float64Array(C);
  for (let a = 0; a < X; a += slab) {
    const b = Math.min(X, a + slab);
    const { h, d, skip } = await head(a, b);
    tt = performance.now();
    for (let ch = 0; ch < C; ch++) {
      const src = h.subarray((ch * d + skip) * plane, (ch * d + skip + b - a) * plane);
      let s = 0, q = 0;
      for (let i = 0; i < src.length; i++) { const v = src[i]; s += v; q += v * v; }
      if (validate && !(q > 0)) throw new Error('Backend self-check failed: the head convolution returned an empty slab.');
      ssum[ch] += s; ssq[ch] += q;
    }
    release(h);
    tick('headStats', tt);
    progress(0.3 + 0.2 * b / X, 'stats');
  }
  const { weight, bias, eps } = meta.head_norm, slope = Math.fround(meta.leaky_slope);
  const sc = new Float32Array(C), sh = new Float32Array(C);
  for (let ch = 0; ch < C; ch++) {
    const mean = ssum[ch] / vox;
    const scale = weight[ch] / Math.sqrt(Math.max(ssq[ch] / vox - mean * mean, 0) + eps);
    sc[ch] = scale; sh[ch] = bias[ch] - mean * scale;
  }
  ms.network += performance.now() - t0;
  mark('stats');

  // pass 2. The ring holds the normalised features of the last W rows, channel last:
  // win[((row % W) * plane + y * Z + z) * C + ch]. A row is needed until the 16-row labelling slab
  // it belongs to is done and the native columns that interpolate from it are refined; both
  // trail the newest row by fewer than slab + 18 rows (see the checks below).
  const W = slab + 20, rowSize = plane * C;
  const win = new Float32Array(W * rowSize);
  let top = 0;                                   // rows [0, top) have been delivered
  const rowVox = fy * fz;
  const lab = new Uint8Array(fx * rowVox);
  const mx2 = refine ? new Uint8Array(lab.length) : null, mn2 = refine ? new Uint8Array(lab.length) : null;
  const boundary = refine ? new Uint8Array(lab.length) : null;
  let ca = 0, ba = 0, ri = 0;                    // rows labelled, rows with a boundary mask, native columns refined

  const ix = nearestIndex(nx, fx), iy = nearestIndex(ny, fy), iz = nearestIndex(nz, fz);
  const xo = Int32Array.from(ix, (v) => v * rowVox), yo = Int32Array.from(iy, (v) => v * fz);
  const seg = new Uint8Array(nx * ny * nz);
  const cx = corners(sourceCoord(nx, fx), fx), cy = corners(sourceCoord(ny, fy), fy), cz = corners(sourceCoord(nz, fz), fz);
  const pts = new Int32Array(batch), feat = new Float32Array(C * batch);
  let count = 0, refined = 0;
  const nativePlane = nx * ny;

  const flush = async () => {
    if (!count) return;
    const t1 = performance.now();
    let data = feat;
    if (count !== batch) {
      data = new Float32Array(C * count);
      for (let ch = 0; ch < C; ch++) data.set(feat.subarray(ch * batch, ch * batch + count), ch * count);
    }
    const { label } = await run('classify', { f: { data, dims: [1, C, count, 1, 1] } });
    for (let p = 0; p < count; p++) seg[pts[p]] = label.data[p];
    prof.refineClassify = (prof.refineClassify || 0) + performance.now() - t1;
    refined += count; count = 0;
  };

  // label the scan rows whose features have all arrived, 16 at a time as classifyVolume does
  const labelRows = async () => {
    for (;;) {
      const d = Math.min(16, fx - ca);
      if (d <= 0 || lo0 + ca + d > top) break;
      if (lo0 + ca < top - W) throw new Error('Internal error: the feature window is too small for labelling.');
      const t1 = performance.now();
      const t = new Float32Array(C * d * rowVox);
      for (let r = 0; r < d; r++) {
        const rowAt = ((lo0 + ca + r) % W) * plane;
        for (let y = 0; y < fy; y++) {
          let src = (rowAt + (y + lo1) * Z + lo2) * C;
          const dst = (r * fy + y) * fz;
          for (let z = 0; z < fz; z++, src += C) {
            for (let ch = 0; ch < C; ch++) t[ch * d * rowVox + dst + z] = win[src + ch];
          }
        }
      }
      const { label } = await run('classify', { f: { data: t, dims: [1, C, d, fy, fz] } });
      lab.set(label.data, ca * rowVox);
      release(t);
      if (refine) {
        // 3x3 maximum and minimum within each new row (z, then y), as the first two passes of boundaryMask
        const tz1 = new Uint8Array(rowVox), tz2 = new Uint8Array(rowVox);
        for (let r = ca; r < ca + d; r++) {
          const o = r * rowVox;
          for (let y = 0; y < fy; y++) {
            for (let z = 0; z < fz; z++) {
              const p = o + y * fz + z;
              let a = lab[p], b = a;
              if (z > 0) { const v = lab[p - 1]; if (v > a) a = v; if (v < b) b = v; }
              if (z < fz - 1) { const v = lab[p + 1]; if (v > a) a = v; if (v < b) b = v; }
              tz1[y * fz + z] = a; tz2[y * fz + z] = b;
            }
          }
          for (let y = 0; y < fy; y++) {
            for (let z = 0; z < fz; z++) {
              const q = y * fz + z;
              let a = tz1[q], b = tz2[q];
              if (y > 0) { if (tz1[q - fz] > a) a = tz1[q - fz]; if (tz2[q - fz] < b) b = tz2[q - fz]; }
              if (y < fy - 1) { if (tz1[q + fz] > a) a = tz1[q + fz]; if (tz2[q + fz] < b) b = tz2[q + fz]; }
              mx2[o + q] = a; mn2[o + q] = b;
            }
          }
        }
      }
      ca += d;
      if (refine) {
        // a row's mask needs the rows on both sides of it
        for (; ba < fx && (ba + 1 < ca || ca === fx); ba++) {
          const o = ba * rowVox;
          for (let q = 0; q < rowVox; q++) {
            let a = mx2[o + q], b = mn2[o + q];
            if (ba > 0) { if (mx2[o - rowVox + q] > a) a = mx2[o - rowVox + q]; if (mn2[o - rowVox + q] < b) b = mn2[o - rowVox + q]; }
            if (ba < fx - 1) { if (mx2[o + rowVox + q] > a) a = mx2[o + rowVox + q]; if (mn2[o + rowVox + q] < b) b = mn2[o + rowVox + q]; }
            boundary[o + q] = a !== b ? 1 : 0;
          }
        }
      }
      ms.classify += performance.now() - t1;
    }
  };

  // refine the native columns (x) whose two feature rows and boundary mask are there
  const refineColumns = async () => {
    if (!refine) return;
    const began = performance.now();
    let t1 = began;
    for (; ri < nx; ri++) {
      const i = ri, r0 = cx.i0[i] + lo0, r1 = cx.i1[i] + lo0;
      if (r1 >= top || ix[i] >= ba) break;
      if (r0 < top - W) throw new Error('Internal error: the feature window is too small for refinement.');
      const tx = cx.t[i], x0 = (r0 % W) * plane, x1 = (r1 % W) * plane, xq = xo[i];
      for (let j = 0; j < ny; j++) {
        const ty = cy.t[j], q0 = xq + yo[j], out = j * nx + i;
        const a00 = x0 + (cy.i0[j] + lo1) * Z + lo2, a01 = x0 + (cy.i1[j] + lo1) * Z + lo2;
        const a10 = x1 + (cy.i0[j] + lo1) * Z + lo2, a11 = x1 + (cy.i1[j] + lo1) * Z + lo2;
        for (let k = 0; k < nz; k++) {
          if (!boundary[q0 + iz[k]]) continue;
          const tz = cz.t[k], z0 = cz.i0[k], z1 = cz.i1[k];
          // the weights are rounded to float32 before use, as upsampleAndClassify stores them
          const w0 = Math.fround((1 - tx) * (1 - ty) * (1 - tz)), w1 = Math.fround((1 - tx) * (1 - ty) * tz);
          const w2 = Math.fround((1 - tx) * ty * (1 - tz)), w3 = Math.fround((1 - tx) * ty * tz);
          const w4 = Math.fround(tx * (1 - ty) * (1 - tz)), w5 = Math.fround(tx * (1 - ty) * tz);
          const w6 = Math.fround(tx * ty * (1 - tz)), w7 = Math.fround(tx * ty * tz);
          const o0 = (a00 + z0) * C, o1 = (a00 + z1) * C, o2 = (a01 + z0) * C, o3 = (a01 + z1) * C;
          const o4 = (a10 + z0) * C, o5 = (a10 + z1) * C, o6 = (a11 + z0) * C, o7 = (a11 + z1) * C;
          for (let ch = 0, d = count; ch < C; ch++, d += batch) {
            feat[d] = w0 * win[o0 + ch] + w1 * win[o1 + ch] + w2 * win[o2 + ch] + w3 * win[o3 + ch]
              + w4 * win[o4 + ch] + w5 * win[o5 + ch] + w6 * win[o6 + ch] + w7 * win[o7 + ch];
          }
          pts[count++] = k * nativePlane + out;
          if (count === batch) {
            prof.refineGather = (prof.refineGather || 0) + performance.now() - t1;
            await flush();
            t1 = performance.now();
          }
        }
      }
    }
    prof.refineGather = (prof.refineGather || 0) + performance.now() - t1;
    ms.upsample += performance.now() - began;
  };

  for (let a = 0; a < X; a += slab) {
    const b = Math.min(X, a + slab);
    t0 = performance.now();
    const { h, d, skip } = await head(a, b);
    tt = performance.now();
    for (let ch = 0; ch < C; ch++) {
      const s = sc[ch], o = sh[ch];
      for (let r = a; r < b; r++) {
        let src = (ch * d + skip + r - a) * plane, dst = (r % W) * rowSize + ch;
        for (let e = src + plane; src < e; src++, dst += C) {
          const v = Math.fround(Math.fround(h[src] * s) + o);
          win[dst] = v < 0 ? v * slope : v;
        }
      }
    }
    release(h);
    top = b;
    tick('headNorm', tt);
    ms.network += performance.now() - t0;
    await labelRows();
    await refineColumns();
    progress(0.5 + 0.5 * b / X, 'stream');
  }
  src.free();
  release(win);
  if (ca !== fx || (refine && (ba !== fx || ri !== nx))) throw new Error('Internal error: the streaming pass did not reach the end of the volume.');
  t0 = performance.now();
  await flush();
  mark('stream');

  // nearest-neighbour copy of the 3 mm labels everywhere else, in the output's own order
  for (let k = 0; k < nz; k++) {
    const zk = iz[k];
    for (let j = 0; j < ny; j++) {
      const base = yo[j] + zk, row = (k * ny + j) * nx;
      if (refine) { for (let i = 0; i < nx; i++) { const q = xo[i] + base; if (!boundary[q]) seg[row + i] = lab[q]; } }
      else for (let i = 0; i < nx; i++) seg[row + i] = lab[xo[i] + base];
    }
  }
  ms.upsample += performance.now() - t0;
  progress(1, 'stream');
  return { seg, refined, ms, trunk: src.kind };
}

/**
 * Voxel counts, centroids (canonical voxel coordinates) and, when `hu` (the scan on the same grid)
 * is given, mean and standard deviation (population, divisor N) of the intensities per label.
 */
export function labelStats(seg, dims, hu = null) {
  const [nx, ny, nz] = dims;
  const count = new Float64Array(256), sx = new Float64Array(256), sy = new Float64Array(256), sz = new Float64Array(256);
  const s1 = new Float64Array(256), s2 = new Float64Array(256);
  let p = 0;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const l = seg[p];
    if (l) {
      count[l]++; sx[l] += i; sy[l] += j; sz[l] += k;
      if (hu) { const v = hu[p]; s1[l] += v; s2[l] += v * v; }
    }
    p++;
  }
  const out = [];
  for (let l = 1; l < 256; l++) {
    const n = count[l];
    if (!n) continue;
    const s = { id: l, voxels: n, centroid: [sx[l] / n, sy[l] / n, sz[l] / n] };
    if (hu) { s.mean = s1[l] / n; s.sd = Math.sqrt(Math.max(0, s2[l] / n - s.mean * s.mean)); }
    out.push(s);
  }
  return out;
}
