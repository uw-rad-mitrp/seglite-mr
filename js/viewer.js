// Tri-planar slice viewer with a label overlay. Works on the canonical (RAS) grid,
// x fastest. Radiological display: patient right is on screen left.

export const WINDOWS = {
  soft: { label: 'Soft tissue', center: 40, width: 400 },
  lung: { label: 'Lung', center: -600, width: 1500 },
  bone: { label: 'Bone', center: 400, width: 1800 },
  wide: { label: 'Full range', center: 240, width: 2500 },
};

/**
 * Windows for MR, whose values have no unit: fractions of the range between the two percentiles
 * the intensities are scaled between (`lo`, `hi`, in the units of the picture given to the viewer).
 */
export function mrWindows(lo, hi) {
  const w = hi - lo, win = (label, a, b) => ({ label, center: lo + w * (a + b) / 2, width: w * (b - a) });
  return { std: win('Standard', 0, 1), bright: win('Brighter', 0, 0.5), dark: win('Darker', 0, 1.6) };
}

/** 256 x 3 colour table; distinct hues with three lightness levels. Index 0 is unused. */
export function makeColors() {
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 1; i < 256; i++) {
    const h = (i * 137.508) % 360, s = 0.62 + 0.3 * ((i * 7) % 3) / 2, l = 0.46 + 0.2 * ((i * 5) % 3) / 2;
    const k = (n) => (n + h / 30) % 12, a = s * Math.min(l, 1 - l);
    const ch = (n) => l - a * Math.max(-1, Math.min(k(n) - 3, 9 - k(n), 1));
    lut[3 * i] = 255 * ch(0); lut[3 * i + 1] = 255 * ch(8); lut[3 * i + 2] = 255 * ch(4);
  }
  return lut;
}

// h: axis across the screen, v: axis up the screen, s: axis the slider moves along
const PLANES = { axial: { h: 0, v: 1, s: 2 }, coronal: { h: 0, v: 2, s: 1 }, sagittal: { h: 1, v: 2, s: 0 } };

export class Viewer {
  /** views: { axial: { canvas, slider, output }, coronal: ..., sagittal: ... } */
  constructor(views, onHover = () => {}) {
    this.colors = makeColors();
    this.windows = WINDOWS;
    this.window = WINDOWS.soft;
    this.opacity = 0.5;
    this.overlay = true;
    this.highlight = 0;
    this.ct = null; this.labels = null;
    this.onHover = onHover;
    this.views = {};
    this.pending = false;
    for (const [name, el] of Object.entries(views)) {
      const view = { ...el, ...PLANES[name], name, buffer: document.createElement('canvas') };
      this.views[name] = view;
      this.bind(view);
    }
    this.resizer = new ResizeObserver(() => this.draw());
    for (const v of Object.values(this.views)) this.resizer.observe(v.canvas);
  }

  setVolume(ct, dims, spacing) {
    this.ct = ct; this.dims = dims; this.spacing = spacing; this.labels = null; this.highlight = 0;
    this.strides = [1, dims[0], dims[0] * dims[1]];
    this.cursor = dims.map((n) => Math.floor(n / 2));
    for (const v of Object.values(this.views)) {
      v.buffer.width = dims[v.h]; v.buffer.height = dims[v.v];
      v.image = new ImageData(dims[v.h], dims[v.v]);
      v.canvas.style.aspectRatio = `${dims[v.h] * spacing[v.h]} / ${dims[v.v] * spacing[v.v]}`;
      v.slider.min = 0; v.slider.max = dims[v.s] - 1; v.slider.disabled = false;
    }
    this.draw();
  }

  setLabels(labels) { this.labels = labels; this.draw(); }
  /** Replace the table of windows (see WINDOWS, mrWindows); the first one becomes current. */
  setWindows(table) { this.windows = table; this.window = Object.values(table)[0]; this.draw(); }
  setWindow(key) { this.window = this.windows[key] || Object.values(this.windows)[0]; this.draw(); }
  setOpacity(v) { this.opacity = v; this.draw(); }
  setOverlay(on) { this.overlay = on; this.draw(); }
  setHighlight(id) { this.highlight = id; this.draw(); }

  goTo(pos) {
    this.cursor = pos.map((p, a) => Math.max(0, Math.min(this.dims[a] - 1, Math.round(p))));
    this.draw();
  }

  step(view, delta) {
    const c = [...this.cursor];
    c[view.s] += delta;
    this.goTo(c);
  }

  /** Canvas client coordinates -> voxel indices along the view's h and v axes. */
  pick(view, ev) {
    const r = view.canvas.getBoundingClientRect();
    const fx = (ev.clientX - r.left) / r.width, fy = (ev.clientY - r.top) / r.height;
    if (!(fx >= 0 && fx < 1 && fy >= 0 && fy < 1)) return null;
    const c = [...this.cursor];
    c[view.h] = this.dims[view.h] - 1 - Math.floor(fx * this.dims[view.h]);
    c[view.v] = this.dims[view.v] - 1 - Math.floor(fy * this.dims[view.v]);
    return c;
  }

  bind(view) {
    const { canvas, slider } = view;
    let dragging = false;
    canvas.addEventListener('pointerdown', (ev) => {
      if (!this.ct || ev.button !== 0) return;
      dragging = true;
      canvas.setPointerCapture(ev.pointerId);
      const c = this.pick(view, ev);
      if (c) this.goTo(c);
    });
    canvas.addEventListener('pointermove', (ev) => {
      if (!this.ct) return;
      const c = this.pick(view, ev);
      if (!c) return;
      if (dragging) this.goTo(c);
      const i = c[0] + this.strides[1] * c[1] + this.strides[2] * c[2];
      this.onHover({ voxel: c, hu: this.ct[i], label: this.labels ? this.labels[i] : 0 });
    });
    const stop = () => { dragging = false; };
    canvas.addEventListener('pointerup', stop);
    canvas.addEventListener('pointercancel', stop);
    canvas.addEventListener('pointerleave', () => this.onHover(null));
    canvas.addEventListener('wheel', (ev) => {
      if (!this.ct) return;
      ev.preventDefault();
      this.step(view, ev.deltaY > 0 ? -1 : 1);
    }, { passive: false });
    canvas.addEventListener('keydown', (ev) => {
      if (!this.ct) return;
      const d = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1, PageUp: 10, PageDown: -10 }[ev.key];
      if (d) { ev.preventDefault(); this.step(view, d); }
      else if (ev.key === 'Home') { ev.preventDefault(); this.step(view, -this.dims[view.s]); }
      else if (ev.key === 'End') { ev.preventDefault(); this.step(view, this.dims[view.s]); }
    });
    slider.addEventListener('input', () => {
      if (!this.ct) return;
      const c = [...this.cursor];
      c[view.s] = Number(slider.value);
      this.goTo(c);
    });
  }

  draw() {
    if (this.pending || !this.ct) return;
    this.pending = true;
    requestAnimationFrame(() => { this.pending = false; for (const v of Object.values(this.views)) this.render(v); });
  }

  render(view) {
    const { dims, strides, ct, labels, colors } = this;
    const w = dims[view.h], h = dims[view.v], px = view.image.data;
    const lo = this.window.center - this.window.width / 2, k = 255 / this.window.width;
    const show = this.overlay && labels, a = this.opacity, hl = this.highlight;
    const base = this.cursor[view.s] * strides[view.s], sh = strides[view.h], sv = strides[view.v];
    let p = 0;
    for (let r = 0; r < h; r++) {
      let i = base + (h - 1 - r) * sv + (w - 1) * sh;
      for (let c = 0; c < w; c++, i -= sh, p += 4) {
        let g = (ct[i] - lo) * k;
        g = g < 0 ? 0 : g > 255 ? 255 : g;
        const l = show ? labels[i] : 0;
        if (l) {
          const al = hl && l !== hl ? a * 0.25 : hl ? Math.min(1, a + 0.3) : a;
          px[p] = g + (colors[3 * l] - g) * al; px[p + 1] = g + (colors[3 * l + 1] - g) * al; px[p + 2] = g + (colors[3 * l + 2] - g) * al;
        } else { px[p] = g; px[p + 1] = g; px[p + 2] = g; }
        px[p + 3] = 255;
      }
    }
    view.buffer.getContext('2d').putImageData(view.image, 0, 0);
    const cv = view.canvas, dpr = window.devicePixelRatio || 1;
    const W = Math.max(1, Math.round(cv.clientWidth * dpr)), H = Math.max(1, Math.round(cv.clientHeight * dpr));
    if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
    const ctx = cv.getContext('2d');
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(view.buffer, 0, 0, W, H);
    const x = (w - 1 - this.cursor[view.h] + 0.5) / w * W, y = (h - 1 - this.cursor[view.v] + 0.5) / h * H;
    ctx.strokeStyle = 'rgba(120, 220, 255, 0.75)';
    ctx.lineWidth = Math.max(1, dpr);
    ctx.beginPath();
    ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.moveTo(0, y); ctx.lineTo(W, y);
    ctx.stroke();
    view.slider.value = this.cursor[view.s];
    const n = dims[view.s];
    view.slider.setAttribute('aria-valuetext', `slice ${this.cursor[view.s] + 1} of ${n}`);
    view.output.textContent = `${this.cursor[view.s] + 1} / ${n}`;
  }
}
