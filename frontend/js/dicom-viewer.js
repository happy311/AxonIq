/**
 * AxonIQ — three-plane MRI viewer (axial / coronal / sagittal).
 *
 * Each plane has its OWN slider: dragging the "Axial" slider only scrolls the axial series,
 * "Coronal" only the coronal series, "Sagittal" only the sagittal series. The mouse wheel over a
 * plane scrolls that plane too, and clicking a plane places the crosshair (which moves the other
 * two planes to that point).
 *
 * Input volume (see api/mri_engine/viewer_volume.py): bytes, RAS+ frame, index = (k*ny + j)*nx + i,
 * i = x (towards patient's Right), j = y (Anterior), k = z (Superior).
 * Display follows radiological convention (patient's right on the screen's left).
 *
 * No innerHTML, no inline handlers, no third-party code: fits the page's strict CSP.
 */
(function (root) {
  'use strict';

  const PLANES = ['axial', 'coronal', 'sagittal'];
  const TITLES = { axial: 'Axial', coronal: 'Coronal', sagittal: 'Sagittal' };
  // Orientation letters at left / right / top / bottom of each plane.
  const SIDES = {
    axial:    { left: 'R', right: 'L', top: 'A', bottom: 'P' },
    coronal:  { left: 'R', right: 'L', top: 'S', bottom: 'I' },
    sagittal: { left: 'A', right: 'P', top: 'S', bottom: 'I' },
  };

  // ── pure geometry (unit-tested under node) ──────────────────────────────────
  function sliceCount(plane, d) { return plane === 'axial' ? d.nz : plane === 'coronal' ? d.ny : d.nx; }
  function imageSize(plane, d) {
    return plane === 'axial' ? [d.nx, d.ny] : plane === 'coronal' ? [d.nx, d.nz] : [d.ny, d.nz];
  }
  // physical (mm) width/height of the displayed image, for the aspect ratio
  function physicalSize(plane, d, s) {
    const [w, h] = imageSize(plane, d);
    return plane === 'axial' ? [w * s.dx, h * s.dy]
         : plane === 'coronal' ? [w * s.dx, h * s.dz]
         : [w * s.dy, h * s.dz];
  }
  // display pixel (col,row) → voxel index {i,j,k}, given the current position (supplies the fixed axis)
  function pixelToVoxel(plane, c, r, pos, d) {
    if (plane === 'axial')   return { i: d.nx - 1 - c, j: d.ny - 1 - r, k: pos.k };
    if (plane === 'coronal') return { i: d.nx - 1 - c, j: pos.j,        k: d.nz - 1 - r };
    return                          { i: pos.i,        j: d.ny - 1 - c, k: d.nz - 1 - r };
  }
  // position → display pixel (col,row) of the crosshair in that plane
  function voxelToPixel(plane, pos, d) {
    if (plane === 'axial')   return [d.nx - 1 - pos.i, d.ny - 1 - pos.j];
    if (plane === 'coronal') return [d.nx - 1 - pos.i, d.nz - 1 - pos.k];
    return                          [d.ny - 1 - pos.j, d.nz - 1 - pos.k];
  }
  function buildLut(center, width) {
    const lut = new Uint8ClampedArray(256);
    const w = Math.max(1, width), lo = center - w / 2;
    for (let v = 0; v < 256; v++) lut[v] = ((v - lo) / w) * 255;
    return lut;
  }
  // Fill an RGBA buffer (w*h*4) with the requested slice.
  function renderSlice(plane, vol, d, pos, lut, out) {
    const [w, h] = imageSize(plane, d);
    const nx = d.nx, ny = d.ny;
    let p = 0;
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        let i, j, k;
        if (plane === 'axial')        { i = nx - 1 - c; j = ny - 1 - r; k = pos.k; }
        else if (plane === 'coronal') { i = nx - 1 - c; j = pos.j;      k = d.nz - 1 - r; }
        else                          { i = pos.i;      j = ny - 1 - c; k = d.nz - 1 - r; }
        const g = lut[vol[(k * ny + j) * nx + i]];
        out[p++] = g; out[p++] = g; out[p++] = g; out[p++] = 255;
      }
    }
  }

  // ── DOM ─────────────────────────────────────────────────────────────────────
  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }

  /**
   * mount(container, { volume:Uint8Array, dims:{nx,ny,nz}, spacing:{dx,dy,dz} })
   * Returns { destroy() }.
   */
  function mount(container, opts) {
    const d = opts.dims, sp = opts.spacing, vol = opts.volume;
    const pos = { i: d.nx >> 1, j: d.ny >> 1, k: d.nz >> 1 };      // start in the middle of each series
    const state = { center: 128, width: 256, cross: true };
    const panes = {};

    container.textContent = '';
    const root_ = el('div', 'vw');
    const grid = el('div', 'vw-grid');

    PLANES.forEach(plane => {
      const [w, h] = imageSize(plane, d);
      const [pw, ph] = physicalSize(plane, d, sp);
      const box = el('div', 'vw-pane');
      const head = el('div', 'vw-head');
      const name = el('strong', null, TITLES[plane]);
      const count = el('span', 'vw-count');
      head.append(name, count);

      const stage = el('div', 'vw-stage');
      const canvas = el('canvas', 'vw-canvas');
      canvas.width = w; canvas.height = h;
      canvas.style.aspectRatio = pw + ' / ' + ph;
      canvas.setAttribute('aria-label', TITLES[plane] + ' slice');
      stage.appendChild(canvas);
      ['left', 'right', 'top', 'bottom'].forEach(side => stage.appendChild(el('span', 'vw-side vw-' + side, SIDES[plane][side])));

      const slider = el('input', 'vw-slider');
      slider.type = 'range'; slider.min = '0'; slider.max = String(sliceCount(plane, d) - 1); slider.step = '1';
      slider.setAttribute('aria-label', TITLES[plane] + ' slice');

      box.append(head, stage, slider);
      grid.appendChild(box);

      const ctx = canvas.getContext('2d');
      const img = ctx.createImageData(w, h);
      panes[plane] = { canvas, ctx, img, slider, count, w, h };
    });

    // global controls
    const ctl = el('div', 'vw-controls');
    const mk = (label, min, max, val) => {
      const wrap = el('label', 'vw-ctl'); wrap.appendChild(el('span', null, label));
      const inp = el('input'); inp.type = 'range'; inp.min = min; inp.max = max; inp.step = '1'; inp.value = val;
      wrap.appendChild(inp); ctl.appendChild(wrap); return inp;
    };
    const brightness = mk('Brightness', 0, 255, state.center);
    const contrast = mk('Contrast', 8, 512, state.width);
    const crossWrap = el('label', 'vw-ctl vw-check');
    const crossBox = el('input'); crossBox.type = 'checkbox'; crossBox.checked = true;
    crossWrap.append(crossBox, el('span', null, 'Crosshair'));
    const reset = el('button', 'export-btn', 'Reset view'); reset.type = 'button';
    ctl.append(crossWrap, reset);

    root_.append(ctl, grid, el('p', 'hint',
      'Each slider scrolls only its own plane. Mouse wheel over a plane scrolls it; click a plane to place the crosshair. ' +
      'Radiological view: R/L = patient right/left, A/P = anterior/posterior, S/I = superior/inferior.'));
    container.appendChild(root_);

    function axisKey(plane) { return plane === 'axial' ? 'k' : plane === 'coronal' ? 'j' : 'i'; }

    function draw(plane) {
      const P = panes[plane];
      const lut = buildLut(state.center, state.width);
      renderSlice(plane, vol, d, pos, lut, P.img.data);
      P.ctx.putImageData(P.img, 0, 0);
      if (state.cross) {
        const [cx, cy] = voxelToPixel(plane, pos, d);
        P.ctx.save();
        P.ctx.strokeStyle = 'rgba(0, 200, 255, 0.85)';
        P.ctx.lineWidth = Math.max(1, Math.round(P.w / 256));
        P.ctx.beginPath();
        P.ctx.moveTo(cx + 0.5, 0); P.ctx.lineTo(cx + 0.5, P.h);
        P.ctx.moveTo(0, cy + 0.5); P.ctx.lineTo(P.w, cy + 0.5);
        P.ctx.stroke();
        P.ctx.restore();
      }
      const n = sliceCount(plane, d);
      P.count.textContent = (pos[axisKey(plane)] + 1) + ' / ' + n;
      P.slider.value = String(pos[axisKey(plane)]);
    }
    const drawAll = () => PLANES.forEach(draw);

    function setSlice(plane, value) {
      const n = sliceCount(plane, d);
      const v = Math.min(n - 1, Math.max(0, Math.round(value)));
      if (v === pos[axisKey(plane)]) return;
      pos[axisKey(plane)] = v;
      // A slice change alters this plane's image, and (only for the crosshair lines) the other two.
      if (state.cross) drawAll(); else draw(plane);
    }

    const cleanups = [];
    const on = (t, ev, fn, o) => { t.addEventListener(ev, fn, o); cleanups.push(() => t.removeEventListener(ev, fn, o)); };

    PLANES.forEach(plane => {
      const P = panes[plane];
      on(P.slider, 'input', () => setSlice(plane, Number(P.slider.value)));
      on(P.canvas, 'wheel', ev => {
        ev.preventDefault();
        setSlice(plane, pos[axisKey(plane)] + (ev.deltaY > 0 ? 1 : -1));
      }, { passive: false });
      on(P.canvas, 'click', ev => {
        const rect = P.canvas.getBoundingClientRect();
        const c = Math.min(P.w - 1, Math.max(0, Math.floor((ev.clientX - rect.left) / rect.width * P.w)));
        const r = Math.min(P.h - 1, Math.max(0, Math.floor((ev.clientY - rect.top) / rect.height * P.h)));
        const v = pixelToVoxel(plane, c, r, pos, d);
        pos.i = v.i; pos.j = v.j; pos.k = v.k;
        drawAll();
      });
    });
    on(brightness, 'input', () => { state.center = Number(brightness.value); drawAll(); });
    on(contrast, 'input', () => { state.width = Number(contrast.value); drawAll(); });
    on(crossBox, 'change', () => { state.cross = crossBox.checked; drawAll(); });
    on(reset, 'click', () => {
      pos.i = d.nx >> 1; pos.j = d.ny >> 1; pos.k = d.nz >> 1;
      state.center = 128; state.width = 256;
      brightness.value = '128'; contrast.value = '256';
      drawAll();
    });

    drawAll();
    return { destroy() { cleanups.forEach(f => f()); container.textContent = ''; }, getPosition: () => ({ ...pos }) };
  }

  const api = { mount, renderSlice, pixelToVoxel, voxelToPixel, imageSize, sliceCount, buildLut, physicalSize, PLANES };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.AxonViewer = api;
})(typeof window !== 'undefined' ? window : globalThis);
