// Everything heavy happens here, off the main thread: file parsing, preprocessing, the
// network (onnxruntime-web, WebGPU or WebAssembly) and post-processing. Nothing is sent
// anywhere: the only network requests are for this app's own model and runtime files.

import * as ort from '../vendor/ort/ort.webgpu.min.mjs';
import { readNifti, writeLabelNifti, gzip, gunzipFile, isGzip } from './nifti.js';
import { scanDicomFiles, loadSeries } from './dicom.js';
import { buildSegmentation, buildStructureSet } from './dicomwrite.js';
import { makeColors } from './viewer.js';
import * as G from './geometry.js';
import * as P from './pipeline.js';

// This site runs SegLite-MR only. The code comes from the SegLite-CT site, where MR would be false;
// everything that differs between the two follows this flag and meta.modality.
const MR = true;
const MODEL_URL = new URL('../model/', import.meta.url);
const PRODUCT = MR ? 'SegLite-MR' : 'SegLite-CT', KIND = MR ? 'MR' : 'CT';
// Largest padded 3 mm grid accepted (voxels). Set from measured memory use: see DEVELOPMENT.md.
const MAX_VOXELS = 9e6;

ort.env.wasm.wasmPaths = new URL('../vendor/ort/', import.meta.url).href;
// The benchmark page (bench.html) starts this worker with ?bench=1 and optionally ?threads=N.
// ?memory=low|fast says which mode's graphs to have ready at start-up (the other mode still
// works: its graphs are fetched when it is first used).
const PARAMS = new URL(self.location.href).searchParams;
const BENCH = PARAMS.has('bench');
const asked = Math.floor(Number(PARAMS.get('threads')));
ort.env.wasm.numThreads = !self.crossOriginIsolated ? 1
  : asked >= 1 ? Math.min(16, asked) : Math.max(1, Math.min(8, navigator.hardwareConcurrency || 4));
// Benchmark only: remember the runtime's WebAssembly memory. It only ever grows, so its size
// after a run is the most the runtime has needed since the worker started.
const wasmMemories = [];
if (BENCH) {
  const Native = WebAssembly.Memory;
  WebAssembly.Memory = function Memory(descriptor) { const m = new Native(descriptor); wasmMemories.push(m); return m; };
  WebAssembly.Memory.prototype = Native.prototype;
}
const wasmHeapBytes = () => (wasmMemories.length ? Math.max(...wasmMemories.map((m) => m.buffer.byteLength)) : null);
// Benchmark only: where each stage ended, and the runtime's memory at that moment.
const marks = [];
const mark = BENCH ? (stage) => { marks.push({ stage, at: Date.now(), wasm_heap_bytes: wasmHeapBytes() }); } : () => {};
const hex = (buf) => [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, '0')).join('');
ort.env.logLevel = 'error';

// While WebGPU is being tried, progress messages say so (`gpu`: 'self-test' or 'run'). A WebGPU
// call that never comes back cannot be interrupted from in here, so the page watches these
// messages: if nothing follows one for too long it replaces this worker (see gpuwatch.js) and
// starts the next one with ?nogpu=<why>, which rules WebGPU out for automatic mode.
let gpuPhase = null;
const post = (msg, transfer = []) => {
  if (msg.type === 'progress' && gpuPhase) msg.gpu = gpuPhase;
  self.postMessage(msg, transfer);
};

// The runtime's threads are workers that this worker starts from the runtime's own script. Chromium
// refuses such a script (with an error event and nothing in the console) when the site's certificate
// is not trusted and the warning was clicked through, although it lets the page and this worker
// load. The runtime then waits for its threads for ever. So: try it with a two-line script first,
// and if that is refused, start the runtime's threads from a copy of its script held in memory
// (a blob: URL, which the page's Content-Security-Policy allows for workers).
let threadWorkers = 'not used';
const startupSteps = [];
async function prepareThreads() {
  if (ort.env.wasm.numThreads < 2) return;
  const refused = await new Promise((resolve) => {
    let w = null;
    const done = (v) => { clearTimeout(timer); w?.terminate(); resolve(v); };
    const timer = setTimeout(() => done(true), 5000);
    try {
      w = new Worker(new URL('./ping.js', import.meta.url));
      w.onmessage = () => done(false);
      w.onerror = (e) => { e.preventDefault?.(); done(true); };
    } catch { done(true); }
  });
  threadWorkers = 'from the site';
  if (!refused) return;
  const file = 'ort-wasm-simd-threaded.asyncify.mjs';
  const r = await fetch(new URL(file, ort.env.wasm.wasmPaths));
  if (!r.ok) throw new Error(`Could not load the runtime (HTTP ${r.status}).`);
  const copy = URL.createObjectURL(new Blob([await r.text()], { type: 'text/javascript' }));
  const Native = self.Worker;
  self.Worker = function Worker(url, options) { return new Native(String(url).split('?')[0].endsWith(file) ? copy : url, options); };
  self.Worker.prototype = Native.prototype;
  threadWorkers = 'from a copy in memory (the browser refused to start them from the site: is its certificate trusted?)';
}
const read = async (file) => new Uint8Array(await file.arrayBuffer());

let meta = null;
const modelBytes = new Map();
const sessions = new Map();
let vol = null;          // the loaded scan in canonical orientation
let scan = null;         // pending DICOM scan awaiting a series choice
let last = null;         // label volume of the latest run on the source grid, for the DICOM exports
let autoChoice = PARAMS.get('nogpu') ? { ep: 'wasm', why: PARAMS.get('nogpu') } : null;   // cached result of the WebGPU preflight

async function loadMeta() {
  if (meta) return meta;
  const r = await fetch(new URL('meta.json', MODEL_URL));
  if (!r.ok) throw new Error(`Could not load the model description (HTTP ${r.status}).`);
  meta = await r.json();
  meta.modality ||= 'ct';
  if ((meta.modality === 'mr') !== MR) throw new Error(`The model in model/ is not a ${KIND} model.`);
  return meta;
}

async function modelFile(name) {
  const file = `${name}.onnx`;
  if (!modelBytes.has(file)) {
    const r = await fetch(new URL(file, MODEL_URL));
    if (!r.ok) throw new Error(`Could not load the model file ${file} (HTTP ${r.status}).`);
    const buf = await r.arrayBuffer();
    const digest = hex(await crypto.subtle.digest('SHA-256', buf));
    if (digest !== meta.files[file].sha256) throw new Error(`The model file ${file} does not match its checksum; reload the page to fetch it again.`);
    modelBytes.set(file, new Uint8Array(buf));
  }
  return modelBytes.get(file);
}

async function getSession(ep, name) {
  const key = `${ep}:${name}`;
  if (sessions.has(key)) return sessions.get(key);
  const session = await ort.InferenceSession.create(await modelFile(name), {
    executionProviders: [ep], graphOptimizationLevel: 'all', enableMemPattern: false,
  });
  // the runtime has its own copy now; without WebGPU no second session will be made from these bytes
  if (!navigator.gpu) modelBytes.delete(`${name}.onnx`);
  sessions.set(key, session);
  return session;
}

function runner(ep) {
  return async (name, feeds) => {
    const session = await getSession(ep, name);
    const input = {};
    for (const [k, v] of Object.entries(feeds)) input[k] = new ort.Tensor('float32', v.data, v.dims);
    const out = await session.run(input);
    const res = {};
    for (const k of Object.keys(out)) res[k] = { data: out[k].data, dims: out[k].dims };
    return res;
  };
}

/**
 * "auto": use WebGPU only if a real adapter exists, it reproduces the WebAssembly result on a
 * small slab of the head convolution, and it is clearly faster there.
 */
async function chooseBackend() {
  if (autoChoice) return autoChoice;
  const decide = (ep, why) => {
    if (ep !== 'webgpu') {          // do not keep GPU sessions around that will not be used
      for (const [key, session] of sessions) if (key.startsWith('webgpu:')) { sessions.delete(key); session.release().catch(() => {}); }
    }
    return (autoChoice = { ep, why });
  };
  if (!navigator.gpu) return decide('wasm', 'WebGPU is not available in this browser');
  gpuPhase = 'self-test';
  post({ type: 'progress', text: 'Checking whether the GPU can be used', value: 0.01 });
  try { return await testGpu(decide); } finally { gpuPhase = null; }
}
async function testGpu(decide) {
  let adapter = null;
  try { adapter = await navigator.gpu.requestAdapter(); } catch { /* treated as absent */ }
  if (!adapter) return decide('wasm', 'no WebGPU adapter');
  if (adapter.info && adapter.info.isFallbackAdapter) return decide('wasm', 'WebGPU would run on a software adapter');
  try {
    const dims = [1, 2 * meta.config.widths[0], 8, 64, 64], n = dims.reduce((a, b) => a * b, 1);
    const u = new Float32Array(n);
    let s = 12345;
    for (let i = 0; i < n; i++) { s = (Math.imul(s, 1103515245) + 12345) >>> 0; u[i] = s / 2147483648 - 1; }
    const time = async (ep) => {
      const run = runner(ep);
      await run('head', { u: { data: u, dims } });
      const t = performance.now();
      const { h } = await run('head', { u: { data: u, dims } });
      return { ms: performance.now() - t, h: h.data };
    };
    const cpu = await time('wasm'), gpu = await time('webgpu');
    let diff = 0, scale = 0;
    for (let i = 0; i < cpu.h.length; i++) { diff = Math.max(diff, Math.abs(cpu.h[i] - gpu.h[i])); scale = Math.max(scale, Math.abs(cpu.h[i])); }
    if (!(diff <= 1e-3 * scale)) return decide('wasm', 'WebGPU gave different numbers from WebAssembly on a test convolution');
    if (!(gpu.ms < 0.5 * cpu.ms)) return decide('wasm', `WebGPU is not faster than WebAssembly on this device (${gpu.ms.toFixed(0)} ms vs ${cpu.ms.toFixed(0)} ms on a test convolution)`);
    return decide('webgpu', `WebGPU passed the self-test (${gpu.ms.toFixed(0)} ms vs ${cpu.ms.toFixed(0)} ms)`);
  } catch (e) {
    return decide('wasm', `WebGPU could not run the network (${gpuError(e)})`);
  }
}

/**
 * A volume whose values are all whole numbers that fit 16 bits (CT in Hounsfield units nearly
 * always is) is kept as Int16Array: the same values in half the memory.
 */
function compactVolume(data) {
  if (!(data instanceof Float32Array)) return data;
  for (let i = 0; i < data.length; i++) { const v = data[i]; if (!(v >= -32768 && v <= 32767 && v === Math.trunc(v))) return data; }
  const out = Int16Array.from(data);
  P.release(data);
  return out;
}

function describe(src, kind, name, extra = {}) {
  const ornt = G.canonicalOrientation(src.affine);
  const z = G.zooms(src.affine);
  const spacingIn = kind === 'nifti' && ornt.identity && src.pixdim.every((v) => v > 0) ? src.pixdim : z;
  const spacing = ornt.inAxis.map((a) => spacingIn[a]);
  const cdims = ornt.inAxis.map((a) => src.dims[a]);
  const stored = compactVolume(src.data);
  const data = G.reorient(stored, src.dims, ornt, true);
  if (data !== stored) P.release(stored);
  src.data = null;
  mark('reorient');
  // The network is given the bounding box of the body only (as the Python pipeline; null: the whole
  // volume), so the grid sizes below are those of the box.
  // MR has no body box: its values have no unit to find the body by, and the network was trained
  // on whole volumes. Instead the two percentiles its intensities are scaled between are found here.
  const box = MR ? null : G.bodyBox(data, cdims, spacing);
  const range = MR ? P.unitRange(data, cdims, meta.percentiles) : null;
  mark('body-box');
  const shape = G.targetShape(box ? box.dims : cdims, spacing, meta.spacing);
  const full = shape.map((s, a) => { const f = Math.max(s, meta.min_size[a]); return f + ((meta.stride - (f % meta.stride)) % meta.stride); });
  const warnings = [...(extra.warnings || [])];
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < data.length; i += 7) { const v = data[i]; if (v < lo) lo = v; if (v > hi) hi = v; }
  if (MR) {
    if (!(hi > lo)) warnings.push('Every value in this volume is the same. The result will be meaningless.');
    else if (lo < -200 && hi > 200 && range.lo <= -900) warnings.push(`The values range from ${Math.round(lo)} to ${Math.round(hi)}, which looks like CT in Hounsfield units, not MR. Choose "CT" above for a CT scan.`);
  } else if (!(lo < -200 && hi > 200)) warnings.push(`The values range from ${Math.round(lo)} to ${Math.round(hi)}, which does not look like CT in Hounsfield units. The result may be meaningless.`);
  if (spacing.some((s) => s > 6)) warnings.push(`The voxel spacing is coarse (${spacing.map((s) => s.toFixed(1)).join(' x ')} mm); expect a poor result.`);
  vol = { data, cdims, box, range, spacing, ornt, srcDims: src.dims, affine: src.affine, header: src.header || null, name, kind, shape, full, dicom: src.dicom || null };
  const voxels = full[0] * full[1] * full[2];
  const tooLarge = voxels > MAX_VOXELS;
  if (tooLarge) warnings.push(`This scan is too large for the browser: ${(voxels / 1e6).toFixed(1)} million voxels at ${meta.spacing} mm (limit ${(MAX_VOXELS / 1e6).toFixed(0)} million). Crop it, or use the Python tool, which tiles very large volumes.`);
  // the picture for the viewer; the benchmark page shows none
  // `display` (MR): preview value * slope + inter is the scan's value, and lo..hi the percentile range
  let preview = null, display = null;
  if (MR) display = { lo: range.lo, hi: range.hi, slope: 1, inter: 0 };
  if (BENCH) { /* none */ } else if (data instanceof Int16Array) preview = data.slice();
  else if (MR) {
    // MR stored as real numbers may span less than one unit, so the picture is the percentile range in 10,000 steps
    display.slope = (range.hi - range.lo) / 10000; display.inter = range.lo;
    preview = new Int16Array(data.length);
    for (let i = 0; i < data.length; i++) { const v = Math.round((data[i] - display.inter) / display.slope); preview[i] = v < -32768 ? -32768 : v > 32767 ? 32767 : v; }
  } else {
    preview = new Int16Array(data.length);
    for (let i = 0; i < data.length; i++) { const v = Math.round(data[i]); preview[i] = v < -32768 ? -32768 : v > 32767 ? 32767 : v; }
  }
  mark('preview');
  post({
    type: 'loaded', preview, tooLarge, marks: marks.splice(0),
    info: { name, kind, modality: meta.modality, display, dims: cdims, box, spacing, srcDims: src.dims, orientation: ornt.codes, shape, warnings, notes: extra.notes || [],
            // null: not DICOM; '': DICOM exports possible; otherwise why they are not
            dicomExport: vol.dicom ? vol.dicom.problem || '' : null },
  }, preview ? [preview.buffer] : []);
}

async function load(files) {
  await loadMeta();
  vol = null; scan = null; last = null;
  const nii = files.filter((f) => /\.nii(\.gz)?$/i.test(f.name));
  if (nii.length > 1) throw new Error(`${nii.length} NIfTI files were given. Please provide one NIfTI file (one ${KIND} volume) at a time.`);
  let asNifti = nii[0] || null, first = null;
  if (!asNifti && files.length === 1) {
    first = await read(files[0]);
    const magic = first.length > 348 ? String.fromCharCode(...first.subarray(344, 347)) : '';
    if (isGzip(first) || magic === 'n+1') asNifti = files[0];
  }
  if (asNifti) {
    post({ type: 'progress', text: 'Reading NIfTI file', value: 0.2 });
    mark('start');
    let bytes = first;
    if (!bytes && isGzip(new Uint8Array(await asNifti.slice(0, 3).arrayBuffer()))) {
      try { bytes = await gunzipFile(asNifti); } catch { throw new Error('The file looks gzip-compressed but could not be decompressed (truncated or corrupt).'); }
    }
    bytes ||= await read(asNifti);
    mark('read');
    const img = await readNifti(bytes, mark);
    bytes = null;
    const notes = [];
    if (files.length > 1) notes.push(`${files.length - 1} other file(s) in the selection were ignored.`);
    if (img.volumes > 1) notes.push(`The file holds ${img.volumes} volumes; only the first is used.`);
    describe(img, 'nifti', asNifti.name, { notes });
    mark('loaded');
    return;
  }
  post({ type: 'progress', text: `Reading ${files.length} file header(s)`, value: 0 });
  const res = await scanDicomFiles(files, read, (f) => post({ type: 'progress', text: `Reading ${files.length} file header(s)`, value: 0.5 * f }), KIND);
  const usable = res.series.filter((s) => !s.problem);
  if (!res.series.length) {
    throw new Error(res.notDicom === files.length
      ? 'None of the selected files is a DICOM or NIfTI file. Provide one .nii / .nii.gz file, or the folder (or all files) of one DICOM ' + KIND + ' series.'
      : `No ${KIND} image series was found. ${res.skipped.join('; ')}`);
  }
  if (!usable.length) {
    const s = res.series.sort((a, b) => b.count - a.count)[0];
    throw new Error(res.series.length === 1 ? `This series cannot be used: ${s.problem}` : `None of the ${res.series.length} series can be used. For example: ${s.problem}`);
  }
  scan = res;
  if (usable.length === 1) return pick(usable[0].uid);
  post({ type: 'series', list: res.series.map((s) => ({ uid: s.uid, description: s.description, count: s.count, dims: s.dims, problem: s.problem })) });
}

async function pick(uid) {
  const s = scan && scan.series.find((x) => x.uid === uid);
  if (!s || s.problem) throw new Error('That series is not available.');
  last = null;
  const img = await loadSeries(s, read, (f) => post({ type: 'progress', text: `Reading ${s.count} DICOM slices`, value: 0.5 + 0.5 * f }));
  const notes = [...s.excluded, ...scan.skipped];
  if (img.lossy) notes.unshift('This series was stored with lossy compression, so its values are not exactly those the scanner produced.');
  if (scan.notDicom) notes.push(`${scan.notDicom} non-DICOM file(s) ignored.`);
  const others = scan.series.length - 1;
  if (others > 0) notes.push(`${others} other series in the selection not used.`);
  describe(img, 'dicom', s.description || 'DICOM series', { notes });
}

async function segment({ mode, backend, cleanup, memory }) {
  if (!vol) throw new Error('No scan is loaded.');
  if (!vol.data) throw new Error('Load the scan again before running it a second time.');
  await loadMeta();
  last = null;
  const t = {}, prof = {}, C = meta.config.head_width;
  const stage = (text, a, b) => (f) => post({ type: 'progress', text, value: a + (b - a) * f });
  let t0 = performance.now();

  post({ type: 'progress', text: 'Preparing', value: 0.01 });
  let ep = backend, note = '';
  if (backend === 'auto') { const c = await chooseBackend(); ep = c.ep; note = c.why; }
  if (ep === 'webgpu' && !navigator.gpu) throw new Error('WebGPU is not available in this browser. Choose WebAssembly instead.');
  t.model = performance.now() - t0; t0 = performance.now();
  mark('model');

  // what the network works on: the body box where there is one, else the whole canonical grid
  const ndims = vol.box ? vol.box.dims : vol.cdims;
  // MR: the intensities are scaled to [0, 1] on the scan's own grid first, as seglite_mr/infer.py does
  const unit = MR ? P.toUnit(vol.data, vol.range.lo, vol.range.hi) : null;
  const v3 = G.resampleImage(unit || vol.data, vol.cdims, vol.shape, stage('Resampling to 3 mm', 0.03, 0.08), vol.box);
  P.release(unit);
  const { x, full, lo } = P.buildInput(v3, vol.shape, meta);
  P.release(v3);
  // The benchmark runs each scan once and reports no intensities, so it lets go of the scan here.
  if (BENCH) { P.release(vol.data); vol.data = null; }
  t.resample = performance.now() - t0; t0 = performance.now();
  mark('resample');

  // optional clean-up, as segment_array(postprocess=True)
  const classes = (meta.postprocess && meta.postprocess.largest_component) || [];
  const clean = !!cleanup && classes.length > 0 && !!meta.classifier;
  const refine = mode !== 'nearest';
  const backendName = (e) => (e === 'webgpu' ? 'WebGPU' : 'WebAssembly');
  let moved = 0;

  // Low memory: nothing the size of the padded grid times a channel count is held (segmentStreaming).
  const streamed = (e) => {
    const texts = { trunk: `Running the network (${backendName(e)})`, stats: `Running the network (${backendName(e)}), first pass`,
                    stream: refine ? 'Labelling and refining boundaries' : 'Labelling' };
    return P.segmentStreaming(runner(e), x, full, lo, vol.shape, ndims, meta, {
      refine, validate: e === 'webgpu', prof, mark, split: e !== 'webgpu',
      progress: (f, phase) => post({ type: 'progress', text: texts[phase], value: 0.08 + 0.88 * f }),
    });
  };
  // Fast: trunk.onnx on the whole volume and all head features kept, each layer run once. Clean-up
  // always goes this way, because it needs the features of arbitrary voxels after labelling.
  const whole = async (e) => {
    let t1 = performance.now();
    const ms = {};
    const f = await P.computeFeatures(runner(e), x, full, meta, { progress: stage(`Running the network (${backendName(e)})`, 0.08, 0.6), validate: e === 'webgpu', prof, mark });
    ms.network = performance.now() - t1; t1 = performance.now();
    const run = runner(e);
    const lab = await P.classifyVolume(run, f, full, lo, vol.shape, C, stage('Labelling', 0.6, 0.68));
    if (clean) post({ type: 'progress', text: 'Removing stray islands', value: 0.68 });
    if (clean) moved = P.removeIslands(lab, vol.shape, f, full, lo, C, meta.classifier, classes);
    ms.classify = performance.now() - t1; t1 = performance.now();
    const out = await P.upsampleAndClassify(run, f, full, lo, vol.shape, lab, ndims, C, {
      refine, progress: stage(refine ? 'Refining boundaries on the scan grid' : 'Upsampling to the scan grid', 0.68, 0.96), prof, restrict: clean ? meta.classifier : null,
    });
    P.release(f, lab);
    ms.upsample = performance.now() - t1;
    return { ...out, ms };
  };
  const low = memory === 'low' && !clean;
  const run = low ? streamed : whole;
  const compute = async (e) => {
    gpuPhase = e === 'webgpu' ? 'run' : null;
    post({ type: 'progress', text: `Running the network (${backendName(e)})`, value: 0.08 });
    try { return await run(e); } finally { gpuPhase = null; }
  };
  let res;
  try {
    res = await compute(ep);
  } catch (e) {
    if (ep === 'webgpu' && backend !== 'auto') {
      throw new Error(`WebGPU did not complete the computation correctly on this device (${gpuError(e)}) Choose "Automatic" or "CPU (WebAssembly)" instead.`);
    }
    if (ep !== 'webgpu') throw e;
    note = `WebGPU failed (${gpuError(e)}); WebAssembly was used instead`;
    autoChoice = { ep: 'wasm', why: note };
    ep = 'wasm';
    res = await compute(ep);
  }
  P.release(x);
  const { refined } = res;
  // outside the box everything is background
  const seg = vol.box ? G.pasteBox(res.seg, vol.box, vol.cdims) : res.seg;
  if (vol.box) P.release(res.seg);
  if (memory === 'low' && clean) note = [note, 'clean-up needs all features, so the fast path was used'].filter(Boolean).join('; ');
  if (low && res.trunk !== 'split' && ep === 'wasm') note = [note, 'the low-memory trunk could not be used; trunk.onnx was run whole'].filter(Boolean).join('; ');
  // network: trunk and head convolutions; classify: labelling at 3 mm; upsample: refinement and the copy to the scan grid
  Object.assign(t, res.ms);
  t0 = performance.now();
  mark('upsample');

  post({ type: 'progress', text: 'Preparing the result', value: 0.97 });
  const mm3 = G.voxelVolume(vol.affine);
  // MR values have no unit and differ from scan to scan, so no intensity statistics are reported for MR
  const stats = P.labelStats(seg, vol.cdims, MR ? null : vol.data).map((s) => ({ ...s, name: meta.labels[s.id] || `label_${s.id}`, mL: s.voxels * mm3 / 1000 }));
  const native = G.reorient(seg, vol.srcDims, vol.ornt, false);
  const nii = await gzip(writeLabelNifti(native, vol.srcDims, vol.affine, vol.header, PRODUCT));
  // in canonical orientation `native` is `seg` itself, whose buffer is handed to the page below
  last = { native: native === seg ? seg.slice() : native };
  t.finish = performance.now() - t0;
  mark('finish');
  post({
    type: 'result', labels: seg, stats, names: meta.labels, modality: meta.modality, nifti: new Blob([nii], { type: 'application/gzip' }),
    run: { backend: ep, note, mode: mode === 'nearest' ? 'nearest' : 'refined', refined, timings: t, profile: prof, cleanup: clean, memory: low ? 'low' : 'fast', trunk: low ? res.trunk : 'whole', moved, spacing: meta.spacing,
           threads: ep === 'wasm' ? ort.env.wasm.numThreads : null, grid: vol.shape, padded: full, dims: vol.srcDims, box: vol.box,
           wasmHeapBytes: wasmHeapBytes(), marks: marks.splice(0),
           model: { source: meta.source, iteration: meta.iteration } },
  }, [seg.buffer]);
}

/** Build a DICOM Segmentation ('seg') or RT Structure Set ('rtstruct') from the latest result. */
async function exportDicom({ format }) {
  if (!vol || !vol.dicom) throw new Error('DICOM files can only be written when the scan was loaded from DICOM.');
  if (!last) throw new Error('Run the segmentation again before exporting it.');
  await loadMeta();
  const what = format === 'seg' ? 'DICOM Segmentation' : 'RT Structure Set';
  post({ type: 'progress', text: `Building the ${what}`, value: 0 });
  const o = {
    names: meta.labels, colors: makeColors(),
    software: `${meta.source}${meta.iteration >= 0 ? ' it' + meta.iteration : ''}`.slice(0, 64),
    description: `${PRODUCT} segmentation (research use only)`, product: PRODUCT,
    progress: (f) => post({ type: 'progress', text: `Building the ${what}`, value: f }),
  };
  const { blob, ...info } = (format === 'seg' ? buildSegmentation : buildStructureSet)(vol.dicom, last.native, o);
  post({ type: 'exported', format, blob, info });
}

/**
 * Benchmark: checksum of the latest label map (source grid, x fastest) and, when a reference
 * label map on the same grid is given, how far the two agree.
 */
async function check({ ref }) {
  if (!vol || !last) throw new Error('There is no result to check.');
  const a = last.native;
  mark('check-start');
  const out = { type: 'checked', sha256: hex(await crypto.subtle.digest('SHA-256', a)), agreement: null, agreementError: null };
  if (ref) {
    try {
      const img = await readNifti(isGzip(new Uint8Array(await ref.slice(0, 3).arrayBuffer())) ? await gunzipFile(ref) : await read(ref));
      if (img.dims.some((d, i) => d !== vol.srcDims[i])) throw new Error(`the reference label map is ${img.dims.join(' x ')} voxels but the scan is ${vol.srcDims.join(' x ')}`);
      const b = img.data, n = a.length;
      const na = new Float64Array(256), nb = new Float64Array(256), both = new Float64Array(256);
      let differ = 0;
      for (let i = 0; i < n; i++) {
        const x = a[i], y = b[i];
        if (!(y >= 0 && y <= 255 && y === Math.floor(y))) throw new Error(`the reference holds the value ${y}, which is not a label`);
        na[x]++; nb[y]++;
        if (x === y) both[x]++; else differ++;
      }
      const structures = [];
      for (let l = 1; l < 256; l++) {
        if (na[l] || nb[l]) structures.push({ id: l, name: meta.labels[l] || `label_${l}`, browser: na[l], reference: nb[l], dice: 2 * both[l] / (na[l] + nb[l]) });
      }
      const dice = structures.map((s) => s.dice);
      out.agreement = {
        voxels: n, differ, fraction: differ / n,
        mean_dice: dice.length ? dice.reduce((p, q) => p + q, 0) / dice.length : null,
        min_dice: dice.length ? Math.min(...dice) : null, structures,
      };
    } catch (e) {
      out.agreementError = String((e && e.message) || e);
    }
  }
  mark('compare');
  out.marks = marks.splice(0);
  post(out);
}

// Full text goes to the console; the page gets it without the runtime's build-machine paths.
function gpuError(e) {
  const m = String((e && e.message) || e);
  console.warn('[SegLite] WebGPU error:', m);
  if (/Failed to compile the shader/i.test(m)) return "this browser's WebGPU could not compile the 3D convolution shader";
  const core = /\[ONNXRuntimeError\][^\n]*/.exec(m);
  return (core ? core[0] : m).replace(/\/\S*\/onnxruntime\/core\//g, '').replace(/\s+/g, ' ').trim().slice(0, 300);
}

function friendly(e) {
  const m = String((e && e.message) || e);
  if (/out of memory|allocation failed|bad_alloc|Cannot enlarge|failed to allocate|memory access out of bounds/i.test(m)) {
    return 'The browser ran out of memory. Close other tabs and reload this page, and under "Memory use" choose "Automatic" or "Low memory only" if "Fast only" was chosen; if it happens again the scan is too large for this device.';
  }
  return m;
}

let busy = Promise.resolve();
self.onmessage = (ev) => {
  const msg = ev.data;
  busy = busy.then(async () => {
    try {
      if (msg.type === 'load') await load(msg.files);
      else if (msg.type === 'pick') await pick(msg.uid);
      else if (msg.type === 'run') await segment(msg);
      else if (msg.type === 'export') await exportDicom(msg);
      else if (msg.type === 'check') await check(msg);
    } catch (e) {
      post({ type: 'error', during: msg.type, message: friendly(e) });
    }
  });
};

// Fetch the model and the runtime up front, so that nothing needs the network after "Ready".
(async () => {
  try {
    // Each step is announced before it starts (the page shows it with the time it has been waiting,
    // and gives up on a step that makes no progress) and timed (benchmark: `startup_steps`).
    const step = async (text, work) => {
      post({ type: 'progress', text: `Loading the model: ${text}`, value: null, startup: text });
      const t0 = performance.now();
      const r = await work();
      startupSteps.push({ step: text, ms: Math.round(performance.now() - t0) });
      return r;
    };
    const nt = ort.env.wasm.numThreads, threads = `${nt} thread${nt > 1 ? 's' : ''}`;
    await step('fetching its description', loadMeta);
    await step('checking that worker threads can start', prepareThreads);
    const names = PARAMS.get('memory') === 'low' ? ['classify', 'head', 'stem', 'norm1', 'down', 'rest'] : ['classify', 'head', 'trunk'];
    for (const [k, name] of names.entries()) {
      await step(`fetching ${name}.onnx`, () => modelFile(name));
      await step(k ? `preparing ${name}.onnx` : `starting the runtime (${threads}) and preparing ${name}.onnx`, () => getSession('wasm', name));
    }
    const lcc = (meta.postprocess && meta.classifier && meta.postprocess.largest_component) || [];
    const ready = { type: 'ready', modality: meta.modality, structures: Object.keys(meta.labels).length, cleanup: lcc.map((c) => meta.labels[c] || `label_${c}`), spacing: meta.spacing, threads: ort.env.wasm.numThreads, isolated: !!self.crossOriginIsolated, webgpu: !!navigator.gpu };
    if (BENCH) {
      ready.bench = {
        model: { source: meta.source, iteration: meta.iteration, spacing: meta.spacing, maxVoxels: MAX_VOXELS,
                 files: Object.fromEntries(Object.entries(meta.files).map(([k, v]) => [k, v.sha256])) },
        labels: meta.labels,
        runtime: `onnxruntime-web ${ort.env.versions?.web || ''}`.trim(),
        thread_workers: threadWorkers, startup_steps: startupSteps,
        // what was fetched to get ready, and whether it came from the HTTP cache (transferred 0)
        fetched: performance.getEntriesByType('resource').map((r) => ({ file: r.name.split('/').pop().split('?')[0], ms: Math.round(r.duration), bytes: r.decodedBodySize, transferred: r.transferSize })),
      };
    }
    post(ready);
  } catch (e) {
    post({ type: 'error', during: 'start', message: `The model could not be loaded: ${friendly(e)}` });
  }
})();
