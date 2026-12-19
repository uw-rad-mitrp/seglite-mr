// Page logic: file selection, talking to the worker, viewer, table and downloads.
import { Viewer, WINDOWS, mrWindows } from './viewer.js';
import { gpuWatch, stallError } from './gpuwatch.js';
import { startWatch, startError } from './startwatch.js';

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};
const pretty = (name) => name.replaceAll('_', ' ');

const ui = {
  drop: $('drop'), error: $('error'), series: $('series'), seriesList: $('series-list'), info: $('scan-info'),
  warnings: $('warnings'), run: $('btn-run'), runForm: $('run-form'), mode: $('mode'), backend: $('backend'),
  progress: $('progress'), status: $('status'), env: $('env'), viewSection: $('view-section'),
  resultSection: $('result-section'), hover: $('hover'), tbody: document.querySelector('#table tbody'),
  filter: $('filter'), summary: $('run-summary'), clear: $('clear-highlight'), cancel: $('btn-cancel'),
};

const state = { ready: false, busy: false, running: false, loaded: null, result: null, names: {}, tooLarge: false,
                files: null, uid: null, restoring: false, autoMemory: 'fast', attempt: null, retry: null, noGpu: null,
                modality: 'mr', display: null };
// This site runs SegLite-MR only (the code comes from the SegLite-CT site).
const MODALITIES = {
  mr: { kind: 'MR', product: 'SegLite-MR', suffix: 'seglite-mr' },
};
const mod = () => MODALITIES[state.modality];
// "Memory use": 'auto' is fast, and low memory once a run has failed in fast (for the rest of the
// session: a device that ran out once will again); 'fast' and 'low' are that mode, with no fallback.
const memoryNow = () => ($('memory').value === 'auto' ? state.autoMemory : $('memory').value);
// A note that a run is in progress (the mode and the time, nothing about the scan). If the browser
// ends the page during a run it is still there when the page comes back, which is the only sign
// such an ending leaves. Leaving the page in the ordinary way removes it.
const RUN_FLAG = 'seglite-mr-run';
const flagRun = (memory) => { try { memory ? localStorage.setItem(RUN_FLAG, JSON.stringify({ memory, at: Date.now() })) : localStorage.removeItem(RUN_FLAG); } catch { /* not kept */ } };
window.addEventListener('pagehide', (e) => { if (!e.persisted) flagRun(null); });
const TITLE = document.title;

const viewer = new Viewer({
  axial: { canvas: $('cv-axial'), slider: $('sl-axial'), output: $('out-axial') },
  coronal: { canvas: $('cv-coronal'), slider: $('sl-coronal'), output: $('out-coronal') },
  sagittal: { canvas: $('cv-sagittal'), slider: $('sl-sagittal'), output: $('out-sagittal') },
}, (h) => {
  const d = state.display;   // MR: the picture's value * slope + inter is the scan's value, which has no unit
  const value = !h ? '' : d ? `intensity ${Number((h.hu * d.slope + d.inter).toPrecision(4))}` : `${h.hu} HU`;
  ui.hover.textContent = h ? `${value}${h.label ? ' · ' + pretty(state.names[h.label] || 'label ' + h.label) : ''}` : '';
});

function setWindows(table) {
  $('window').replaceChildren(...Object.entries(table).map(([key, w]) => el('option', { value: key, textContent: w.label })));
  viewer.setWindows(table);
}
setWindows(WINDOWS);
$('window').addEventListener('change', (e) => viewer.setWindow(e.target.value));
$('overlay').addEventListener('change', (e) => viewer.setOverlay(e.target.checked));
$('opacity').addEventListener('input', (e) => viewer.setOpacity(Number(e.target.value)));

function setStatus(text, value = null) {
  ui.status.textContent = text;
  ui.progress.hidden = value === null;
  if (value !== null) ui.progress.value = value;
  if (state.running && value !== null) document.title = `${Math.round(100 * value)}% · ${TITLE}`;
}
// The tab title carries the outcome while the tab is in the background.
function setTitle(prefix) { document.title = prefix && document.hidden ? `${prefix} · ${TITLE}` : TITLE; }
document.addEventListener('visibilitychange', () => { if (!document.hidden && !state.running) document.title = TITLE; });

// While a run is in progress: hold a Web Lock (browsers do not freeze or discard background tabs
// that hold one) and ask before the tab is closed.
let releaseLock = null;
const warnUnload = (e) => { e.preventDefault(); e.returnValue = ''; };
function setRunning(on) {
  state.running = on;
  ui.cancel.hidden = !on;
  if (on) {
    window.addEventListener('beforeunload', warnUnload);
    if (navigator.locks && !releaseLock) {
      navigator.locks.request('seglite-mr-run', () => new Promise((res) => { releaseLock = res; })).catch(() => {});
    }
  } else {
    window.removeEventListener('beforeunload', warnUnload);
    releaseLock?.(); releaseLock = null;
  }
}
function showError(message) {
  ui.error.textContent = message;
  ui.error.hidden = !message;
}
function refresh() {
  ui.run.disabled = !state.ready || state.busy || !state.loaded || state.tooLarge;
  for (const id of ['btn-file', 'btn-folder', 'btn-files', 'mode', 'backend', 'memory', 'cleanup', 'dl-seg', 'dl-rtstruct']) $(id).disabled = state.busy;
  ui.drop.setAttribute('aria-busy', String(state.busy));
}

// ---------------------------------------------------------------------------------- worker
let worker, starting = null;
function startWorker() {
  // which start-up step is running and for how long; a step that hangs is reported (see startwatch.js)
  starting?.stop();
  const mine = starting = startWatch({
    tick: (step, s) => { if (!state.ready && s >= 2) setStatus(`Loading the model: ${step}, ${s} s so far`, state.running ? 0 : null); },
    onStall: (stall) => {
      if (state.ready || starting !== mine) return;
      // Automatic memory use, nothing under way yet: try once with the low-memory graphs, which do not include the whole trunk
      if ($('memory').value === 'auto' && state.autoMemory === 'fast' && !state.busy) {
        state.autoMemory = 'low'; state.startNote = `In fast mode the model was not ready (the step "${stall.step}" did not finish within ${stall.seconds} s), so "Automatic" uses low memory.`;
        worker.terminate();
        startWorker();
        return;
      }
      flagRun(null);
      state.busy = false; state.restoring = false; state.retry = null; state.attempt = null;
      setRunning(false);
      showError(startError(stall));
      setStatus('Unavailable.');
      refresh();
    },
  });
  const url = new URL('./worker.js', import.meta.url);
  url.searchParams.set('memory', memoryNow());
  if (state.noGpu) url.searchParams.set('nogpu', state.noGpu);
  worker = new Worker(url, { type: 'module' });
  worker.onmessage = (ev) => { mine.seen(ev.data); if (ev.data.type === 'ready' || ev.data.type === 'error') mine.stop(); watch.seen(ev.data); handlers[ev.data.type]?.(ev.data); };
  worker.onerror = (ev) => {
    // during a run this is handled like any other failure of the run (automatic mode tries low memory)
    if (state.attempt) { handlers.error({ during: 'run', message: `The processing thread stopped unexpectedly${ev.message ? ': ' + ev.message : ''}. Reload the page to continue.` }); return; }
    state.busy = false; state.restoring = false;
    setRunning(false); setTitle('Failed');
    showError(`The processing thread stopped unexpectedly${ev.message ? ': ' + ev.message : ''}. Reload the page to continue.`);
    setStatus('Stopped.');
    refresh();
  };
}

// WebGPU that stops answering raises no error and cannot be interrupted, so the processing thread
// is replaced and the scan read again. Automatic then runs on the CPU, with WebGPU ruled out until
// the page is reloaded; with WebGPU chosen outright it is reported as a failure.
const watch = gpuWatch((stall) => {
  if (!state.running) return;
  flagRun(null);
  state.attempt = null;
  worker.terminate();
  state.ready = false; state.restoring = true; state.cancelled = false;
  if (state.result) showDicomExports(false);
  if (ui.backend.value === 'auto') {
    state.noGpu = stall.text;
    state.retry = { kind: 'gpu' };
    setStatus('The GPU did not respond; starting again on the CPU…', 0);
  } else {
    state.retry = null;
    setRunning(false); setTitle('Failed');
    showError(stallError(stall.phase, stall.seconds));
    setStatus('Segmentation failed.');
    document.documentElement.dataset.gpuStall = stall.phase;
  }
  refresh();
  startWorker();
  worker.postMessage({ type: 'load', files: state.files });
});

const handlers = {
  ready(msg) {
    state.ready = true;
    const parts = [msg.isolated ? `${msg.threads} CPU thread${msg.threads > 1 ? 's' : ''}` : 'single CPU thread (this server does not send the cross-origin isolation headers, so WebAssembly threads are off)',
                   msg.webgpu ? 'WebGPU available' : 'WebGPU not available'];
    ui.env.textContent = `This browser: ${parts.join('; ')}.`;
    if (!msg.webgpu) ui.backend.querySelector('[value=webgpu]').disabled = true;
    $('cleanup-wrap').hidden = !msg.cleanup.length;
    $('cleanup-hint').hidden = true;
    if (!msg.cleanup.length) $('cleanup').checked = false;
    if (msg.cleanup.length) {
      const hint = $('cleanup-hint');
      hint.textContent = `"Remove stray islands" keeps only the largest connected piece of ${msg.cleanup.length} structure${msg.cleanup.length > 1 ? 's' : ''} (${msg.cleanup.map(pretty).join(', ')}) and relabels the rest. It is off by default, as in the Python tool, where it changed the average validation score very little.`;
      hint.hidden = false;
    }
    if (state.startNote) { showError(state.startNote); state.startNote = null; }
    if (!state.busy) setStatus(!state.loaded ? 'Ready. Choose a scan to begin.' : state.cancelled ? 'Cancelled. Ready to segment.' : 'Ready to segment.');
    refresh();
  },
  progress(msg) { setStatus(msg.text, msg.value); },
  error(msg) {
    flagRun(null);
    const a = state.attempt;
    state.attempt = null;
    // Automatic: a run that failed in fast is started again in low memory, once. (With "Remove stray
    // islands" both modes take the same path, so there is nothing to fall back to.)
    if (msg.during === 'run' && a && a.auto && a.memory === 'fast' && !a.cleanup && state.files) {
      state.retry = { kind: 'memory', error: msg.message, lostMs: performance.now() - a.started };
      watch.clear();
      state.autoMemory = 'low';
      worker.terminate();                       // its memory is in an unknown state
      state.ready = false; state.restoring = true;
      setStatus('Fast mode failed; starting again in low memory…', 0);
      startWorker();
      worker.postMessage({ type: 'load', files: state.files });
      return;
    }
    state.retry = null;
    state.busy = false; state.restoring = false;
    setRunning(false);
    if (msg.during === 'run') setTitle('Failed');
    showError(msg.message);
    setStatus({ run: 'Segmentation failed.', start: 'Unavailable.', export: 'The DICOM file could not be written.' }[msg.during] || 'Could not read the scan.');
    refresh();
  },
  series(msg) {
    if (state.restoring && state.uid) { worker.postMessage({ type: 'pick', uid: state.uid }); return; }
    state.busy = false;
    ui.seriesList.replaceChildren(...msg.list.map((s, i) => {
      const id = `series-${i}`;
      const text = `${s.description || 'Unnamed series'} — ${s.count} image${s.count === 1 ? '' : 's'}${s.dims ? `, ${s.dims[0]}×${s.dims[1]}` : ''}${s.problem ? ` — cannot be used: ${s.problem}` : ''}`;
      return el('div', { className: 'radio' },
        el('input', { type: 'radio', name: 'series', id, value: s.uid, disabled: !!s.problem, required: true }),
        el('label', { htmlFor: id, textContent: text }));
    }));
    const firstOk = ui.seriesList.querySelector('input:not(:disabled)');
    if (firstOk) firstOk.checked = true;
    ui.series.hidden = false;
    setStatus('Choose a series.');
    refresh();
    firstOk?.focus();
  },
  loaded(msg) {
    state.busy = false;
    state.loaded = msg.info;
    state.tooLarge = msg.tooLarge;
    const i = msg.info;
    const rows = [
      ['Scan', i.kind === 'dicom' ? `DICOM series: ${i.name}` : i.name],
      ['Size', `${i.srcDims.join(' × ')} voxels, ${i.spacing.map((s) => Number(s.toFixed(3))).join(' × ')} mm (as R-A-S)`],
      ['Orientation', `${i.orientation} (axes point towards ${[...i.orientation].join(', ')})`],
      ['Network grid', `${i.shape.join(' × ')} at 3 mm` + (i.box ? ` (the body only: ${i.box.dims.join(' × ')} of the scan's voxels)` : '')],
    ];
    ui.info.replaceChildren(...rows.flatMap(([k, v]) => [el('dt', { textContent: k }), el('dd', { textContent: v })]));
    ui.info.hidden = false;
    const notes = [...i.warnings.map((w) => ['warn', w]), ...i.notes.map((n) => ['note', n])];
    ui.warnings.replaceChildren(...notes.map(([cls, t]) => el('li', { className: cls, textContent: t })));
    ui.warnings.hidden = !notes.length;
    ui.viewSection.hidden = false;
    if (state.restoring) {            // the scan was reloaded after a cancelled or failed run: keep the view as it was
      state.restoring = false;
      if (state.retry) { postRun(); return; }
      setStatus(state.cancelled ? 'Cancelled. Ready to segment.' : 'Ready to segment.');
      refresh();
      ui.run.focus();
      return;
    }
    state.display = i.display || null;
    setWindows(i.display ? mrWindows((i.display.lo - i.display.inter) / i.display.slope, (i.display.hi - i.display.inter) / i.display.slope) : WINDOWS);
    viewer.setVolume(msg.preview, i.dims, i.spacing);
    setStatus(msg.tooLarge ? 'This scan cannot be segmented here.' : 'Scan loaded. Ready to segment.');
    refresh();
    if (!msg.tooLarge) ui.run.focus();
  },
  result(msg) {
    flagRun(null);
    const retry = state.retry?.kind === 'memory' ? state.retry : null;
    state.retry = null; state.attempt = null;
    state.busy = false;
    setRunning(false);
    state.result = msg;
    state.names = msg.names;
    viewer.setLabels(msg.labels);
    renderTable();
    const t = msg.run.timings, total = Object.values(t).reduce((a, b) => a + b, 0) / 1000;
    const backend = msg.run.backend === 'webgpu' ? 'WebGPU' : `WebAssembly, ${msg.run.threads} thread${msg.run.threads > 1 ? 's' : ''}`;
    ui.summary.textContent = `${msg.stats.length} structures found in ${total.toFixed(1)} s on ${backend}, ${msg.run.memory === 'low' ? 'low-memory' : 'fast'} mode`
      + ` (network ${(t.network / 1000).toFixed(1)} s, ${msg.run.mode === 'nearest' ? 'upsampling' : 'boundary refinement'} ${(t.upsample / 1000).toFixed(1)} s).`
      + (msg.run.note ? ` ${msg.run.note}.` : '')
      + (retry ? ` Fast mode failed after ${(retry.lostMs / 1000).toFixed(1)} s (${retry.error.split('. ')[0].replace(/\.$/, '')}), so the scan was run again in low memory; "Automatic" stays in low memory until the page is reloaded.`
        : $('memory').value === 'auto' && msg.run.memory === 'low' ? ' Low memory was used because an earlier run in fast mode failed.' : '')
      + (msg.run.cleanup ? ` Stray islands removed: ${msg.run.moved} voxel${msg.run.moved === 1 ? '' : 's'} relabelled on the ${msg.run.spacing} mm grid.` : '')
      + ` Model: ${msg.run.model.source}${msg.run.model.iteration >= 0 ? `, iteration ${msg.run.model.iteration}` : ''}.`;
    showDicomExports(true);
    ui.resultSection.hidden = false;
    state.doneText = `Done: ${msg.stats.length} structures found in ${total.toFixed(1)} s on ${backend}.`;
    setStatus(`Done: ${msg.stats.length} structures found in ${total.toFixed(1)} s on ${backend}.`);
    setTitle('Done');
    refresh();
    document.documentElement.dataset.run = JSON.stringify({ ...msg.run, memory_requested: $('memory').value, fallback: retry ? { reason: 'error', error: retry.error, failed_attempt_ms: Math.round(retry.lostMs) } : null });
    document.documentElement.dataset.done = String(Date.now());
  },
};

// The two DICOM downloads exist only for DICOM input, and only while the processing thread still
// holds the result (a cancelled run replaces that thread).
function showDicomExports(available) {
  const why = state.loaded?.dicomExport, ok = available && why === '';
  $('dl-seg').hidden = !ok; $('dl-rtstruct').hidden = !ok;
  const hint = $('dicom-hint');
  hint.hidden = false;
  hint.textContent = ok ? 'The DICOM-SEG and RT Structure Set files reference the source images and contain the patient and study identifiers of the source series, copied unchanged, so that viewers, PACS and planning systems file them with it. They are written on this computer and go nowhere else.'
    : why === null ? 'DICOM-SEG and RT Structure Set downloads are offered when the scan is loaded from DICOM.'
    : why ? `DICOM-SEG and RT Structure Set downloads are not available for this series: ${why}.`
    : 'Run the segmentation again to download it as DICOM-SEG or RT Structure Set.';
}
handlers.exported = (msg) => {
  state.busy = false;
  const i = msg.info, mb = (msg.blob.size / 1e6).toFixed(1);
  download(msg.blob, `${baseName()}_${mod().suffix}_${msg.format}.dcm`);
  setStatus(msg.format === 'seg' ? `DICOM Segmentation written: ${i.segments} structures in ${i.frames} frames, ${mb} MB.`
    : `RT Structure Set written: ${i.rois} structures as ${i.contours} contours, ${mb} MB.`);
  refresh();
};
for (const format of ['seg', 'rtstruct']) {
  $(`dl-${format}`).addEventListener('click', () => {
    if (!state.result || state.busy) return;
    showError('');
    state.busy = true;
    setStatus('Building the DICOM file…', 0);
    refresh();
    worker.postMessage({ type: 'export', format });
  });
}

// ---------------------------------------------------------------------------------- input
function resetForNewScan() {
  showError('');
  state.loaded = null; state.result = null; state.tooLarge = false;
  ui.series.hidden = true; ui.info.hidden = true; ui.warnings.hidden = true;
  ui.resultSection.hidden = true; ui.viewSection.hidden = true; ui.clear.hidden = true;
  ui.tbody.replaceChildren();
  $('dl-seg').hidden = true; $('dl-rtstruct').hidden = true; $('dicom-hint').hidden = true;
  delete document.documentElement.dataset.done;
}

function submitFiles(files) {
  files = files.filter((f) => f.size > 0 && !f.name.startsWith('.'));
  if (!files.length) { showError('No files were selected.'); return; }
  if (state.busy) return;
  resetForNewScan();
  state.busy = true;
  state.files = files; state.uid = null; state.cancelled = false;
  setStatus('Reading…', 0);
  refresh();
  worker.postMessage({ type: 'load', files });
}

for (const [btn, input] of [['btn-file', 'in-file'], ['btn-folder', 'in-folder'], ['btn-files', 'in-files']]) {
  $(btn).addEventListener('click', () => $(input).click());
  $(input).addEventListener('change', (e) => { submitFiles([...e.target.files]); e.target.value = ''; });
}

async function entryFiles(entry, out) {
  if (entry.isFile) out.push(await new Promise((res, rej) => entry.file(res, rej)));
  else if (entry.isDirectory) {
    const reader = entry.createReader();
    for (;;) {
      const batch = await new Promise((res, rej) => reader.readEntries(res, rej));
      if (!batch.length) break;
      for (const e of batch) await entryFiles(e, out);
    }
  }
}

ui.drop.addEventListener('dragover', (e) => { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; ui.drop.classList.add('over'); });
ui.drop.addEventListener('dragleave', () => ui.drop.classList.remove('over'));
ui.drop.addEventListener('drop', async (e) => {
  e.preventDefault();
  ui.drop.classList.remove('over');
  const entries = [...e.dataTransfer.items].map((it) => it.webkitGetAsEntry?.()).filter(Boolean);
  const files = [];
  try {
    if (entries.length) for (const en of entries) await entryFiles(en, files);
    else files.push(...e.dataTransfer.files);
  } catch { showError('The dropped items could not be read.'); return; }
  submitFiles(files);
});
// a file dropped beside the drop zone must not make the browser navigate to it
window.addEventListener('dragover', (e) => e.preventDefault());
window.addEventListener('drop', (e) => e.preventDefault());

ui.series.addEventListener('submit', (e) => {
  e.preventDefault();
  const uid = new FormData(ui.series).get('series');
  if (!uid || state.busy) return;
  ui.series.hidden = true;
  state.busy = true;
  state.uid = uid;
  setStatus('Reading the series…', 0.5);
  refresh();
  worker.postMessage({ type: 'pick', uid });
});

ui.runForm.addEventListener('submit', (e) => {
  e.preventDefault();
  if (ui.run.disabled) return;
  showError('');
  state.busy = true; state.cancelled = false;
  setRunning(true);
  setStatus('Starting…', 0);
  refresh();
  delete document.documentElement.dataset.done;
  postRun();
});
function postRun() {
  const memory = memoryNow(), cleanup = $('cleanup').checked;
  state.attempt = { auto: $('memory').value === 'auto', memory, cleanup, started: performance.now() };
  flagRun(memory);
  worker.postMessage({ type: 'run', mode: ui.mode.value, backend: ui.backend.value, cleanup, memory });
}

// Cancelling stops the processing thread outright (the network cannot be interrupted midway),
// starts a fresh one and reloads the same scan into it. A previous result stays on screen.
ui.cancel.addEventListener('click', () => {
  if (!state.running) return;
  watch.clear();
  worker.terminate();
  setRunning(false);
  document.title = TITLE;
  flagRun(null);
  state.retry = null; state.attempt = null;
  state.ready = false; state.restoring = true; state.cancelled = true;
  if (state.result) showDicomExports(false);
  setStatus('Cancelling…', 0);
  refresh();
  startWorker();
  worker.postMessage({ type: 'load', files: state.files });
});

// ---------------------------------------------------------------------------------- results
// Column headings sort the table: first click ascending for names and labels, descending for
// the numeric columns; clicking the same heading again reverses it.
const sort = { key: 'id', dir: 1 };
for (const btn of document.querySelectorAll('#table button.sort')) {
  btn.addEventListener('click', () => {
    const key = btn.dataset.sort;
    sort.dir = sort.key === key ? -sort.dir : (key === 'name' || key === 'id' ? 1 : -1);
    sort.key = key;
    for (const b of document.querySelectorAll('#table button.sort')) {
      const th = b.closest('th');
      if (b === btn) th.setAttribute('aria-sort', sort.dir > 0 ? 'ascending' : 'descending');
      else th.removeAttribute('aria-sort');
    }
    if (state.result) renderTable();
  });
}
function renderTable() {
  const hu = state.modality !== 'mr';      // MR: no intensity statistics (the values have no unit)
  const q = ui.filter.value.trim().toLowerCase();
  const rows = state.result.stats.filter((s) => !q || pretty(s.name).toLowerCase().includes(q) || String(s.id) === q);
  const { key, dir } = sort;
  rows.sort((a, b) => dir * (key === 'name' ? pretty(a.name).localeCompare(pretty(b.name)) : a[key] - b[key]) || a.id - b.id);
  ui.tbody.replaceChildren(...rows.map((s) => {
    const swatch = el('span', { className: 'swatch' });
    swatch.style.backgroundColor = `rgb(${viewer.colors[3 * s.id]} ${viewer.colors[3 * s.id + 1]} ${viewer.colors[3 * s.id + 2]})`;
    const btn = el('button', { type: 'button', className: 'link' }, swatch, pretty(s.name));
    btn.setAttribute('aria-pressed', String(viewer.highlight === s.id));
    btn.addEventListener('click', () => {
      viewer.goTo(s.centroid);
      viewer.setHighlight(s.id);
      ui.clear.hidden = false;
      for (const b of ui.tbody.querySelectorAll('button')) b.setAttribute('aria-pressed', String(b === btn));
    });
    return el('tr', {}, el('th', { scope: 'row' }, btn), el('td', { className: 'num', textContent: s.id }),
      el('td', { className: 'num', textContent: s.mL.toFixed(s.mL < 10 ? 2 : 1) }),
      ...(hu ? [el('td', { className: 'num', textContent: s.mean.toFixed(1) }), el('td', { className: 'num', textContent: s.sd.toFixed(1) })] : []));
  }));
  if (!rows.length) ui.tbody.append(el('tr', {}, el('td', { colSpan: hu ? 5 : 3, textContent: 'No structure matches the filter.' })));
}
ui.filter.addEventListener('input', () => state.result && renderTable());
ui.clear.addEventListener('click', () => {
  viewer.setHighlight(0);
  ui.clear.hidden = true;
  for (const b of ui.tbody.querySelectorAll('button')) b.setAttribute('aria-pressed', 'false');
});

function baseName() {
  const n = state.loaded?.name || 'scan';
  return n.replace(/\.nii(\.gz)?$/i, '').replace(/[^\w.-]+/g, '_').slice(0, 80) || 'scan';
}
function download(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = el('a', { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}
$('dl-nifti').addEventListener('click', () => state.result && download(state.result.nifti, `${baseName()}_${mod().suffix}.nii.gz`));
$('dl-csv').addEventListener('click', () => {
  if (!state.result) return;
  const found = new Map(state.result.stats.map((s) => [s.id, s]));
  // MR: no mean_HU / sd_HU columns
  const hu = state.modality !== 'mr';
  const lines = [`label_id,structure,volume_mL,voxels${hu ? ',mean_HU,sd_HU' : ''}`];
  for (const [id, name] of Object.entries(state.names)) {
    const s = found.get(Number(id));
    lines.push(`${id},${name},${s ? s.mL.toFixed(3) : '0.000'},${s ? s.voxels : 0}` + (hu ? `,${s ? s.mean.toFixed(2) : ''},${s ? s.sd.toFixed(2) : ''}` : ''));
  }
  download(new Blob([lines.join('\r\n') + '\r\n'], { type: 'text/csv' }), `${baseName()}_volumes.csv`);
});


// ---------------------------------------------------------------------------------- start
const missing = [];
if (typeof WebAssembly !== 'object') missing.push('WebAssembly');
if (typeof DecompressionStream !== 'function' || typeof CompressionStream !== 'function') missing.push('compression streams');
if (!window.isSecureContext) {
  // Without a secure context the browser withholds the checksum function the model files are
  // verified with, as well as WebAssembly threads and WebGPU.
  showError('This page has to be opened over https:// (or from localhost on the same computer). Over plain http:// the browser withholds features it needs. See "Running on a phone or tablet" in DEVELOPMENT.md.');
  setStatus('Unavailable.');
} else if (missing.length) {
  showError(`This browser is too old to run the app (missing: ${missing.join(', ')}). Use a current version of Chrome, Edge, Firefox or Safari.`);
  setStatus('Unavailable.');
} else {
  setStatus('Loading the model…');
  // ?memory=fast|low chooses a mode outright; otherwise automatic, on every device
  const asked = new URLSearchParams(location.search).get('memory');
  $('memory').value = asked === 'fast' || asked === 'low' ? asked : 'auto';
  // Was the page ended by the browser in the middle of a run in fast mode? Then automatic uses low memory.
  try {
    const flag = JSON.parse(localStorage.getItem(RUN_FLAG) || 'null');
    flagRun(null);
    if (flag && flag.memory === 'fast' && Date.now() - flag.at < 30 * 60000) {
      state.autoMemory = 'low';
      showError('This page was closed by the browser while a scan was being segmented in fast mode, most likely because the device ran out of memory. '
        + ($('memory').value === 'auto' ? '"Automatic" now uses low memory.' : 'Memory use is set to "Fast only", so the next run is in fast mode again; choose "Automatic" or "Low memory only" to use low memory.')
        + ' Choose the scan again: the browser does not let a page keep it.');
      document.documentElement.dataset.pageEnded = '1';
    }
  } catch { /* no note kept */ }
  startWorker();
}
