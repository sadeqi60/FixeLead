/**
 * CerebelFixel — Brainchop-Style Interactive Registration & Normalization QC Studio
 * ---------------------------------------------------------------------------------
 * Provides dynamic, visually explicit multi-planar Quality Control for:
 *   1. Co-Registration QC (Post-op CT/MRI vs Pre-op MRI)
 *   2. Normalization QC  (Warped Native MRI/CT vs MNI152 7T Template + Live 3D Atlas Contours + Warp Heatmap)
 *
 * Visual comparison modes:
 *   - Split Wipe (draggable curtain divider directly on slices)
 *   - Checkerboard (adjustable grid size)
 *   - Dual Edge Contours (Cyan = Reference edges, Orange = Moving edges, White = Aligned)
 *   - Red-Cyan Anaglyph Fusion (aligned = neutral gray, deviation = red/cyan fringes)
 *   - Alpha Blend & Auto-Flicker (blink comparator)
 * Plus interactive Point-to-Point mm Caliper, live 3D-to-2D Atlas Contour slicing,
 * Nonlinear Warp Displacement Heatmap, and quantitative Boundary Deviation (mm) metrics.
 */

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function turboColor(t) {
  const x = clamp(t, 0, 1);
  const r = Math.round(clamp(34.61 + x * (1172.33 - x * (10793.56 - x * (33300.12 - x * (38394.49 - x * 14825.05)))), 0, 255));
  const g = Math.round(clamp(23.31 + x * (557.33 + x * (1225.33 - x * (3574.96 - x * (1073.77 + x * 707.56)))), 0, 255));
  const b = Math.round(clamp(27.2 + x * (3211.1 - x * (15327.97 - x * (27814.0 - x * (22569.18 - x * 6838.66)))), 0, 255));
  return [r, g, b];
}

/**
 * Sample nonlinear warp field magnitude (mm) at MNI coordinate (x, y, z).
 */
function sampleWarpMagMm(wf, x, y, z) {
  if (!wf || !wf.disp || !wf.N) return 0;
  const N = wf.N, sp = wf.spacing || 2.0, o = wf.origin;
  const gx = (x - o[0]) / sp;
  const gy = (y - o[1]) / sp;
  const gz = (z - o[2]) / sp;
  if (gx < 0 || gx > N - 1 || gy < 0 || gy > N - 1 || gz < 0 || gz > N - 1) return 0;
  const ix = Math.min(N - 2, Math.max(0, Math.floor(gx)));
  const iy = Math.min(N - 2, Math.max(0, Math.floor(gy)));
  const iz = Math.min(N - 2, Math.max(0, Math.floor(gz)));
  const fx = gx - ix, fy = gy - iy, fz = gz - iz;
  const disp = wf.disp;
  let dx = 0, dy = 0, dz = 0;
  for (let a = 0; a < 2; a++) {
    const wx = a ? fx : 1 - fx;
    for (let b = 0; b < 2; b++) {
      const wy = b ? fy : 1 - fy;
      for (let c = 0; c < 2; c++) {
        const w = wx * wy * (c ? fz : 1 - fz);
        const idx = (((ix + a) * N + (iy + b)) * N + (iz + c)) * 3;
        dx += disp[idx] * w;
        dy += disp[idx + 1] * w;
        dz += disp[idx + 2] * w;
      }
    }
  }
  return Math.hypot(dx, dy, dz);
}

/**
 * Compute Sobel edge magnitude [0..255] for a 2D grayscale slice (w x h).
 */
function computeSobelEdges(gray, w, h) {
  const out = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const i = row + x;
      const gx = -gray[i - w - 1] + gray[i - w + 1]
        - 2 * gray[i - 1] + 2 * gray[i + 1]
        - gray[i + w - 1] + gray[i + w + 1];
      const gy = -gray[i - w - 1] - 2 * gray[i - w] - gray[i - w + 1]
        + gray[i + w - 1] + 2 * gray[i + w] + gray[i + w + 1];
      const mag = Math.sqrt(gx * gx + gy * gy) * 0.35;
      out[i] = mag > 255 ? 255 : mag | 0;
    }
  }
  return out;
}

/**
 * Modality-invariant 2D Local NMI Peak Shift Estimator (mm) for cross-modal Co-Registration QC
 * (Post-op CT vs Pre-op MRI). Avoids false 6-7mm edge errors caused by bright CT skull/metal
 * streaks having no counterpart in T1 MRI, while faithfully detecting real anatomical shifts.
 */
function computeCrossModalNmiShift(rawA, rawB, w, h, spU, spV) {
  // Compute robust p2..p98 intensity normalization directly on raw (un-contrasted) slice pixels
  // so low-HU brain parenchyma in CT (-200..2200 HU windowed u8) is never clipped to zero.
  const valsA = [], valsB = [];
  for (let i = 0; i < w * h; i++) {
    const a = rawA[i], b = rawB[i];
    if (a > 6) valsA.push(a);
    if (b > 2 && b < 210) valsB.push(b); // exclude air & bright CT metal streaks (>1800 HU)
  }
  if (valsA.length < 80 || valsB.length < 80 || w < 18 || h < 18) {
    return { ncc: 0, edgeNcc: 1, meanDevMm: 0, hd95Mm: 0, edgeOverlapPct: 0, sliceNmi: 1, valid: false };
  }
  valsA.sort((x, y) => x - y);
  valsB.sort((x, y) => x - y);
  const aLo = valsA[Math.floor(valsA.length * 0.02)];
  const aHi = Math.max(aLo + 4, valsA[Math.floor(valsA.length * 0.98)]);
  const bLo = valsB[Math.floor(valsB.length * 0.02)];
  const bHi = Math.max(bLo + 4, valsB[Math.floor(valsB.length * 0.98)]);

  const bins = 16;
  const maxC = bins - 1 - 1e-4;
  const invSpanA = (bins - 1) / (aHi - aLo);
  const invSpanB = (bins - 1) / (bHi - bLo);

  // Build fixed eroded interior support of A (2-px erosion away from 7T slab-crop zeros + 6-px margin)
  // so every candidate shift (du, dv) evaluates over the EXACT same anatomical pixels (zero border bias!).
  const ptsX = [], ptsY = [], ptsFc = [];
  const margin = 6;
  for (let y = margin; y < h - margin; y++) {
    const r = y * w;
    for (let x = margin; x < w - margin; x++) {
      const i = r + x;
      if (rawA[i] <= 6 || rawA[i - 2] <= 6 || rawA[i + 2] <= 6 || rawA[i - 2 * w] <= 6 || rawA[i + 2 * w] <= 6) continue;
      if (rawB[i] <= 2 || rawB[i] >= 210) continue;
      ptsX.push(x);
      ptsY.push(y);
      ptsFc.push(clamp((rawA[i] - aLo) * invSpanA, 0, maxC));
    }
  }
  if (ptsX.length < 80) {
    return { ncc: 0, edgeNcc: 1, meanDevMm: 0, hd95Mm: 0, edgeOverlapPct: 0, sliceNmi: 1, valid: false };
  }

  const hist = new Float64Array(bins * bins);
  const hxArr = new Float64Array(bins);
  const hyArr = new Float64Array(bins);

  // Continuous bilinear sampling of rawB + Parzen linear B-spline partial-volume histogram
  const evalNmi = (du, dv) => {
    hist.fill(0);
    hxArr.fill(0);
    hyArr.fill(0);
    let cnt = 0;
    for (let k = 0; k < ptsX.length; k++) {
      const fx = ptsX[k] + du;
      const fy = ptsY[k] + dv;
      const x0 = Math.floor(fx), y0 = Math.floor(fy);
      if (x0 < 1 || y0 < 1 || x0 >= w - 2 || y0 >= h - 2) continue;
      const tx = fx - x0, ty = fy - y0;
      const i00 = y0 * w + x0;
      const b00 = rawB[i00], b10 = rawB[i00 + 1], b01 = rawB[i00 + w], b11 = rawB[i00 + w + 1];
      if (b00 >= 210 || b10 >= 210 || b01 >= 210 || b11 >= 210) continue;
      const bv = (b00 * (1 - tx) + b10 * tx) * (1 - ty) + (b01 * (1 - tx) + b11 * tx) * ty;
      if (bv <= 2) continue;
      const fc = ptsFc[k];
      const mc = clamp((bv - bLo) * invSpanB, 0, maxC);
      const f0 = Math.floor(fc), m0 = Math.floor(mc);
      const wf = fc - f0, wm = mc - m0;
      const r0 = f0 * bins, r1 = r0 + bins;
      hist[r0 + m0] += (1 - wf) * (1 - wm);
      hist[r0 + m0 + 1] += (1 - wf) * wm;
      hist[r1 + m0] += wf * (1 - wm);
      hist[r1 + m0 + 1] += wf * wm;
      cnt++;
    }
    if (cnt < 60) return 1.0;
    const inv = 1.0 / cnt;
    let hx = 0, hy = 0, hxy = 0;
    for (let a = 0; a < bins; a++) {
      for (let b = 0; b < bins; b++) {
        const c = hist[a * bins + b];
        if (c > 0) { hxArr[a] += c; hyArr[b] += c; const p = c * inv; hxy -= p * Math.log(p); }
      }
    }
    for (let i = 0; i < bins; i++) {
      if (hxArr[i] > 0) { const p = hxArr[i] * inv; hx -= p * Math.log(p); }
      if (hyArr[i] > 0) { const p = hyArr[i] * inv; hy -= p * Math.log(p); }
    }
    return hxy > 1e-9 ? (hx + hy) / hxy : 1.0;
  };

  const nmi0 = evalNmi(0, 0);
  let bestU = 0, bestV = 0, bestNmi = nmi0;
  for (let dv = -4; dv <= 4; dv += 2) {
    for (let du = -4; du <= 4; du += 2) {
      const v = evalNmi(du, dv);
      if (v > bestNmi + 1e-4) { bestNmi = v; bestU = du; bestV = dv; }
    }
  }
  for (const step of [1.0, 0.4]) {
    const cU = bestU, cV = bestV;
    for (const kv of [-1, 0, 1]) {
      for (const ku of [-1, 0, 1]) {
        const u = cU + ku * step, v = cV + kv * step;
        if (Math.abs(u) > 5 || Math.abs(v) > 5) continue;
        const sc = evalNmi(u, v);
        if (sc > bestNmi + 2e-5) { bestNmi = sc; bestU = u; bestV = v; }
      }
    }
  }
  // Sub-pixel parabolic refinement around peak (h = 0.4 px)
  const hStep = 0.4;
  let subU = bestU, subV = bestV;
  const uL = evalNmi(bestU - hStep, bestV), uR = evalNmi(bestU + hStep, bestV);
  const dU = uL - 2 * bestNmi + uR;
  if (dU < -1e-7) subU += clamp(0.5 * (uL - uR) / dU * hStep, -hStep, hStep);
  const vL = evalNmi(bestU, bestV - hStep), vR = evalNmi(bestU, bestV + hStep);
  const dV = vL - 2 * bestNmi + vR;
  if (dV < -1e-7) subV += clamp(0.5 * (vL - vR) / dV * hStep, -hStep, hStep);

  // Attenuate 2D cross-contrast finite-sample jitter when NMI gain over zero-shift is negligible
  const gain = Math.max(0, evalNmi(subU, subV) - nmi0);
  const confWeight = clamp((gain - 0.0015) / 0.008, 0, 1);
  const effU = subU * confWeight;
  const effV = subV * confWeight;
  const shiftMm = Math.hypot(effU * spU, effV * spV);
  const maxAxisMm = Math.max(Math.abs(effU * spU), Math.abs(effV * spV));
  const alignPct = clamp(100 - shiftMm * 14, 0, 100);
  return {
    ncc: nmi0 - 1.0,
    edgeNcc: bestNmi,
    meanDevMm: shiftMm,
    hd95Mm: maxAxisMm,
    edgeOverlapPct: alignPct,
    sliceNmi: nmi0,
    valid: nmi0 > 1.0005,
  };
}

/**
 * Compute explicit quantitative alignment & boundary deviation (mm) metrics
 * between two 2D slices on the same grid. Uses modality-invariant NMI shift
 * for cross-modal Co-Registration (CT <-> MRI) and Sobel edge Chamfer distance
 * for same-modal Normalization (Warped MRI <-> 7T Template).
 */
function computeSliceDeviationMetrics(grayA, grayB, w, h, spU, spV, edgeThresh = 42, isCrossModal = false) {
  if (isCrossModal) {
    return computeCrossModalNmiShift(grayA, grayB, w, h, spU, spV);
  }
  const n = w * h;
  let sumA = 0, sumB = 0, cnt = 0;
  for (let i = 0; i < n; i++) {
    if (grayA[i] > 12 || grayB[i] > 12) {
      sumA += grayA[i];
      sumB += grayB[i];
      cnt++;
    }
  }
  if (cnt < 20) return { ncc: 0, edgeNcc: 0, meanDevMm: 0, hd95Mm: 0, edgeOverlapPct: 0, valid: false };
  const meanA = sumA / cnt, meanB = sumB / cnt;
  let num = 0, dA = 0, dB = 0;
  for (let i = 0; i < n; i++) {
    if (grayA[i] > 12 || grayB[i] > 12) {
      const a = grayA[i] - meanA, b = grayB[i] - meanB;
      num += a * b; dA += a * a; dB += b * b;
    }
  }
  const ncc = (dA > 1e-6 && dB > 1e-6) ? num / Math.sqrt(dA * dB) : 0;

  // Sobel edge maps & Chamfer boundary deviation in mm
  const eA = computeSobelEdges(grayA, w, h);
  const eB = computeSobelEdges(grayB, w, h);
  let eNum = 0, eDa = 0, eDb = 0;
  const ptsA = [], ptsB = [];
  for (let y = 2; y < h - 2; y++) {
    const row = y * w;
    for (let x = 2; x < w - 2; x++) {
      const i = row + x;
      const va = eA[i], vb = eB[i];
      if (va > 10 || vb > 10) {
        eNum += va * vb; eDa += va * va; eDb += vb * vb;
      }
      if (va >= edgeThresh) ptsA.push(x, y);
      if (vb >= edgeThresh) ptsB.push(x, y);
    }
  }
  const edgeNcc = (eDa > 1e-6 && eDb > 1e-6) ? eNum / Math.sqrt(eDa * eDb) : 0;

  // Compute fast bounded nearest-edge distance (symmetric Chamfer distance in mm, search radius <= 12 px)
  const rad = 12;
  const dists = [];
  let within2mm = 0;
  const stepA = Math.max(1, Math.floor((ptsA.length / 2) / 360));
  for (let k = 0; k < ptsA.length; k += 2 * stepA) {
    const x0 = ptsA[k], y0 = ptsA[k + 1];
    let bestD2 = (rad * spU) * (rad * spU) + (rad * spV) * (rad * spV);
    const yMin = Math.max(1, y0 - rad), yMax = Math.min(h - 2, y0 + rad);
    const xMin = Math.max(1, x0 - rad), xMax = Math.min(w - 2, x0 + rad);
    for (let y = yMin; y <= yMax; y++) {
      const rOff = y * w;
      const dyMm = (y - y0) * spV;
      const dy2 = dyMm * dyMm;
      if (dy2 >= bestD2) continue;
      for (let x = xMin; x <= xMax; x++) {
        if (eB[rOff + x] >= edgeThresh) {
          const dxMm = (x - x0) * spU;
          const d2 = dxMm * dxMm + dy2;
          if (d2 < bestD2) bestD2 = d2;
        }
      }
    }
    const dMm = Math.sqrt(bestD2);
    dists.push(dMm);
    if (dMm <= 2.0) within2mm++;
  }

  if (dists.length === 0) {
    return { ncc, edgeNcc, meanDevMm: 0, hd95Mm: 0, edgeOverlapPct: 0, valid: false };
  }
  dists.sort((a, b) => a - b);
  const meanDevMm = dists.reduce((s, v) => s + v, 0) / dists.length;
  const hd95Mm = dists[Math.min(dists.length - 1, Math.floor(dists.length * 0.95))];
  const edgeOverlapPct = (within2mm / dists.length) * 100;
  return { ncc, edgeNcc, meanDevMm, hd95Mm, edgeOverlapPct, valid: true };
}

/**
 * Intersect a 3D Three.js BufferGeometry mesh with an axis-aligned MNI plane
 * (planeType: 'ax' -> z=val, 'cor' -> y=val, 'sag' -> x=val).
 * Returns flat array of 2D line segments [u0, v0, u1, v1, ...] in MNI mm.
 */
function sliceMeshAtPlane(geometry, planeType, planeVal) {
  if (!geometry) return [];
  const posAttr = geometry.getAttribute("position");
  if (!posAttr) return [];
  const arr = posAttr.array;
  const index = geometry.getIndex();
  const idxArr = index ? index.array : null;
  const nTri = idxArr ? (idxArr.length / 3) | 0 : (posAttr.count / 3) | 0;

  // Axis indices: ax=(x,y, cut=z), cor=(x,z, cut=y), sag=(y,z, cut=x)
  const uAxis = planeType === "sag" ? 1 : 0;
  const vAxis = planeType === "ax" ? 1 : 2;
  const cAxis = planeType === "ax" ? 2 : planeType === "cor" ? 1 : 0;

  const segs = [];
  const ptsU = [0, 0, 0];
  const ptsV = [0, 0, 0];

  for (let t = 0; t < nTri; t++) {
    const i0 = (idxArr ? idxArr[t * 3] : t * 3) * 3;
    const i1 = (idxArr ? idxArr[t * 3 + 1] : t * 3 + 1) * 3;
    const i2 = (idxArr ? idxArr[t * 3 + 2] : t * 3 + 2) * 3;
    const d0 = arr[i0 + cAxis] - planeVal;
    const d1 = arr[i1 + cAxis] - planeVal;
    const d2 = arr[i2 + cAxis] - planeVal;

    // Fast reject: all vertices strictly on same side of plane
    if ((d0 > 0 && d1 > 0 && d2 > 0) || (d0 < 0 && d1 < 0 && d2 < 0)) continue;

    let hit = 0;
    const edges = [[i0, d0, i1, d1], [i1, d1, i2, d2], [i2, d2, i0, d0]];
    for (let e = 0; e < 3; e++) {
      const [ia, da, ib, db] = edges[e];
      if ((da >= 0 && db < 0) || (da < 0 && db >= 0) || (da === 0 && db !== 0)) {
        const denom = da - db;
        const f = Math.abs(denom) > 1e-7 ? da / denom : 0;
        ptsU[hit] = arr[ia + uAxis] + f * (arr[ib + uAxis] - arr[ia + uAxis]);
        ptsV[hit] = arr[ia + vAxis] + f * (arr[ib + vAxis] - arr[ia + vAxis]);
        hit++;
        if (hit === 2) break;
      }
    }
    if (hit === 2) {
      segs.push(ptsU[0], ptsV[0], ptsU[1], ptsV[1]);
    }
  }
  return segs;
}

/**
 * Create and manage the interactive Brainchop-style Registration QC Studio Modal.
 */
export function createQCInspector({
  root,
  getState, // () => { mriMeta, mriU8, patient, structEntries, leads, slicePos }
  onSliceChange, // ({ x, y, z }) => void
}) {
  const modal = document.createElement("div");
  modal.className = "qc-modal hidden";
  modal.innerHTML = `
    <div class="qc-shell">
      <div class="qc-topbar">
        <div class="qc-brand">
          <div class="qc-brand-title">Registration QC</div>
        </div>
        <div class="qc-mode-switch" id="qc-domain-switch">
          <button class="qc-seg-btn active" data-domain="coreg">1. Co-registration <span class="qc-seg-tag">CT/MRI to MRI</span></button>
          <button class="qc-seg-btn" data-domain="norm">2. Normalization <span class="qc-seg-tag">Native to 7T and atlases</span></button>
        </div>
        <div class="qc-top-actions">
          <button class="qc-btn qc-btn-close" id="qc-close" title="Close Registration QC (Esc)"><svg class="fdbs-i " viewBox="0 0 24 24" aria-hidden="true"><path d="M18 6 6 18M6 6l12 12"/></svg>Close</button>
        </div>
      </div>

      <div class="qc-scorecard" id="qc-scorecard"></div>

      <div class="qc-toolbar">
        <div class="qc-tool-group">
          <span class="qc-tool-lbl">Compare</span>
          <div class="qc-pill-bar" id="qc-vis-modes">
            <button class="qc-pill active" data-vis="wipe" title="Draggable split-screen curtain between Reference and Moving">Split wipe</button>
            <button class="qc-pill" data-vis="checker" title="Alternating checkerboard tiles to expose boundary shifts">Checkerboard</button>
            <button class="qc-pill" data-vis="edges" title="Two-color Sobel edges (Cyan = Ref, Orange = Moving, White = Aligned)">Edges</button>
            <button class="qc-pill" data-vis="redcyan" title="Red-Cyan anaglyph fusion (aligned = neutral gray, deviation = color fringe)">Red-cyan</button>
            <button class="qc-pill" data-vis="blend" title="Alpha opacity blend with optional auto-flicker blink comparator">Blend</button>
          </div>
        </div>

        <div class="qc-tool-group" id="qc-param-group">
          <label class="qc-ctrl" id="qc-wipe-wrap"><span>Wipe</span><input type="range" id="qc-wipe" min="0" max="100" value="50"/><b id="qc-wipe-v">50%</b></label>
          <button class="qc-pill-sm" id="qc-wipe-orient" title="Toggle Vertical / Horizontal Split Wipe">Vert</button>
          <label class="qc-ctrl hidden" id="qc-grid-wrap"><span>Grid</span><input type="range" id="qc-grid" min="3" max="14" value="6"/><b id="qc-grid-v">6×6</b></label>
          <label class="qc-ctrl hidden" id="qc-edge-wrap"><span>Threshold</span><input type="range" id="qc-edge-thr" min="15" max="110" value="38"/><b id="qc-edge-v">38</b></label>
          <label class="qc-ctrl hidden" id="qc-alpha-wrap"><span>Opacity</span><input type="range" id="qc-alpha" min="0" max="100" value="50"/><b id="qc-alpha-v">50%</b></label>
          <button class="qc-pill-sm hidden" id="qc-flicker-btn" title="Auto-blink between Reference and Moving to spot sub-mm drift">Flicker: Off</button>
        </div>

        <div class="qc-tool-group">
          <label class="qc-ctrl"><span>Zoom</span><input type="range" id="qc-zoom" min="100" max="320" step="10" value="100"/><b id="qc-zoom-v">1.0×</b></label>
          <label class="qc-ctrl"><span>Contrast</span><input type="range" id="qc-contrast" min="60" max="260" step="5" value="130"/><b id="qc-contrast-v">1.3</b></label>
        </div>

        <div class="qc-tool-group">
          <button class="qc-pill-sm active" id="qc-tog-crosshair" title="Show synchronized MNI crosshairs">Crosshair</button>
          <button class="qc-pill-sm active" id="qc-tog-atlas" title="Overlay live 2D-sliced 3D cerebellar atlas ROI contours">Atlas ROIs</button>
          <button class="qc-pill-sm active" id="qc-tog-leads" title="Overlay reconstructed DBS electrode positions">Leads</button>
          <button class="qc-pill-sm" id="qc-tog-warp" title="Overlay nonlinear warp displacement heatmap (mm)">Warp map</button>
          <button class="qc-pill-sm" id="qc-tog-caliper" title="Click two points on any slice to measure exact mm deviation">Caliper</button>
          <button class="qc-pill-sm hidden" id="qc-norm-src" title="Switch between Warped Pre-op MRI and Warped Post-op CT/MRI">Src: MRI</button>
        </div>
      </div>

      <div class="qc-legend-bar" id="qc-legend-bar"></div>

      <div class="qc-grid" id="qc-grid-views">
        <div class="qc-pane" data-plane="ax">
          <div class="qc-pane-hdr">
            <span class="qc-pane-title">Axial <span class="qc-coord" id="qc-coord-ax">z = 0.0 mm</span></span>
            <div class="qc-pane-btns">
              <span class="qc-pane-metric" id="qc-m-ax"></span>
              <button class="qc-pane-exp" data-exp="ax" title="Maximize / Restore Axial view"><svg class="fdbs-i " viewBox="0 0 24 24" aria-hidden="true"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg></button>
            </div>
          </div>
          <div class="qc-canvas-wrap"><canvas id="qc-c-ax"></canvas></div>
          <div class="qc-scrubber"><input type="range" id="qc-s-ax" min="0" max="97" value="48"/></div>
        </div>

        <div class="qc-pane" data-plane="cor">
          <div class="qc-pane-hdr">
            <span class="qc-pane-title">Coronal <span class="qc-coord" id="qc-coord-cor">y = 0.0 mm</span></span>
            <div class="qc-pane-btns">
              <span class="qc-pane-metric" id="qc-m-cor"></span>
              <button class="qc-pane-exp" data-exp="cor" title="Maximize / Restore Coronal view"><svg class="fdbs-i " viewBox="0 0 24 24" aria-hidden="true"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg></button>
            </div>
          </div>
          <div class="qc-canvas-wrap"><canvas id="qc-c-cor"></canvas></div>
          <div class="qc-scrubber"><input type="range" id="qc-s-cor" min="0" max="112" value="56"/></div>
        </div>

        <div class="qc-pane" data-plane="sag">
          <div class="qc-pane-hdr">
            <span class="qc-pane-title">Sagittal <span class="qc-coord" id="qc-coord-sag">x = 0.0 mm</span></span>
            <div class="qc-pane-btns">
              <span class="qc-pane-metric" id="qc-m-sag"></span>
              <button class="qc-pane-exp" data-exp="sag" title="Maximize / Restore Sagittal view"><svg class="fdbs-i " viewBox="0 0 24 24" aria-hidden="true"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg></button>
            </div>
          </div>
          <div class="qc-canvas-wrap"><canvas id="qc-c-sag"></canvas></div>
          <div class="qc-scrubber"><input type="range" id="qc-s-sag" min="0" max="145" value="72"/></div>
        </div>
      </div>

      <div class="qc-footer" id="qc-footer">
        <span>Scroll to move through slices. Drag to move the crosshair or the split. Use the caliper to measure a deviation in mm.</span>
        <span id="qc-caliper-readout" class="qc-caliper-readout"></span>
      </div>
    </div>
  `;
  root.appendChild(modal);

  // Internal QC state
  const st = {
    open: false,
    domain: "coreg", // "coreg" | "norm"
    normMovingSrc: "mri", // "mri" | "ct"
    visMode: "wipe", // "wipe" | "checker" | "edges" | "redcyan" | "blend"
    wipePct: 50,
    wipeHorizontal: false,
    gridN: 6,
    edgeThresh: 38,
    alphaPct: 50,
    flickerOn: false,
    flickerPhase: 0,
    flickerTimer: null,
    zoom: 1.0,
    contrast: 1.3,
    showCrosshair: true,
    showAtlas: true,
    showLeads: true,
    showWarp: false,
    caliperMode: false,
    caliper: { plane: null, p1: null, p2: null }, // { u, v, mmU, mmV }
    expandedPlane: null, // null | "ax" | "cor" | "sag"
    ix: 72, iy: 56, iz: 48,
    draggingWipe: false,
    draggingCrosshair: false,
    lastMetrics: { ax: null, cor: null, sag: null },
  };

  const els = {
    scorecard: modal.querySelector("#qc-scorecard"),
    legendBar: modal.querySelector("#qc-legend-bar"),
    gridViews: modal.querySelector("#qc-grid-views"),
    caliperReadout: modal.querySelector("#qc-caliper-readout"),
    cAx: modal.querySelector("#qc-c-ax"),
    cCor: modal.querySelector("#qc-c-cor"),
    cSag: modal.querySelector("#qc-c-sag"),
    sAx: modal.querySelector("#qc-s-ax"),
    sCor: modal.querySelector("#qc-s-cor"),
    sSag: modal.querySelector("#qc-s-sag"),
    coordAx: modal.querySelector("#qc-coord-ax"),
    coordCor: modal.querySelector("#qc-coord-cor"),
    coordSag: modal.querySelector("#qc-coord-sag"),
    mAx: modal.querySelector("#qc-m-ax"),
    mCor: modal.querySelector("#qc-m-cor"),
    mSag: modal.querySelector("#qc-m-sag"),
    wipeWrap: modal.querySelector("#qc-wipe-wrap"),
    wipeOrient: modal.querySelector("#qc-wipe-orient"),
    gridWrap: modal.querySelector("#qc-grid-wrap"),
    edgeWrap: modal.querySelector("#qc-edge-wrap"),
    alphaWrap: modal.querySelector("#qc-alpha-wrap"),
    flickerBtn: modal.querySelector("#qc-flicker-btn"),
    normSrcBtn: modal.querySelector("#qc-norm-src"),
    warpBtn: modal.querySelector("#qc-tog-warp"),
    atlasBtn: modal.querySelector("#qc-tog-atlas"),
    caliperBtn: modal.querySelector("#qc-tog-caliper"),
  };

  function getVolumes() {
    const { mriMeta, mriU8, patient } = getState();
    const [nx, ny, nz] = mriMeta.shape || [146, 113, 98];
    const orig = mriMeta.origin || [-58, -92, -60];
    const sp = mriMeta.spacing || [0.8, 0.8, 0.8];
    const postLbl = patient.postopModality === "mri" ? "Post-op MRI" : "Post-op CT";

    if (st.domain === "coreg") {
      return {
        nx, ny, nz, orig, sp,
        volA: patient.warpedMriU8 || null,
        volB: patient.warpedCtU8 || null,
        labelA: "Pre-op MRI (Reference)",
        labelB: `${postLbl} (Co-Registered)`,
        missingMsg: (!patient.warpedMriU8 || !patient.warpedCtU8)
          ? "Load Pre-op MRI & Post-op CT/MRI and run Co-Registration (or load the Default Ataxia Session) to inspect Co-Registration deviation."
          : null,
      };
    } else {
      const useCt = st.normMovingSrc === "ct" && patient.warpedCtU8;
      return {
        nx, ny, nz, orig, sp,
        volA: mriU8 || null,
        volB: useCt ? patient.warpedCtU8 : (patient.warpedMriU8 || patient.warpedCtU8 || null),
        labelA: "MNI152 7T Ex Vivo Template",
        labelB: useCt ? `Warped Native ${postLbl}` : "Warped Native Pre-op MRI",
        missingMsg: (!patient.warpedMriU8 && !patient.warpedCtU8)
          ? "Load a patient MRI/CT and run Normalization (or load the Default Ataxia Session) to inspect Normalization deviation against the 7T Template & Atlases."
          : null,
      };
    }
  }

  function applyContrast(raw) {
    const v = ((raw / 255 - 0.5) * st.contrast + 0.5) * 255;
    return v < 0 ? 0 : v > 255 ? 255 : v | 0;
  }

  function extractSlice(vol, planeType, nx, ny, nz, ix, iy, iz) {
    let w, h;
    if (planeType === "ax") { w = nx; h = ny; }
    else if (planeType === "cor") { w = nx; h = nz; }
    else { w = ny; h = nz; }

    const out = new Uint8Array(w * h);
    const raw = new Uint8Array(w * h);
    if (!vol) return { data: out, raw, w, h };

    if (planeType === "ax") {
      for (let y = 0; y < ny; y++) {
        const dstRow = (ny - 1 - y) * nx;
        for (let x = 0; x < nx; x++) {
          const rv = vol[(x * ny + y) * nz + iz];
          raw[dstRow + x] = rv;
          out[dstRow + x] = applyContrast(rv);
        }
      }
    } else if (planeType === "cor") {
      for (let z = 0; z < nz; z++) {
        const dstRow = (nz - 1 - z) * nx;
        for (let x = 0; x < nx; x++) {
          const rv = vol[(x * ny + iy) * nz + z];
          raw[dstRow + x] = rv;
          out[dstRow + x] = applyContrast(rv);
        }
      }
    } else {
      for (let z = 0; z < nz; z++) {
        const dstRow = (nz - 1 - z) * ny;
        for (let y = 0; y < ny; y++) {
          const rv = vol[(ix * ny + y) * nz + z];
          raw[dstRow + y] = rv;
          out[dstRow + y] = applyContrast(rv);
        }
      }
    }
    return { data: out, raw, w, h };
  }

  function renderPlane(canvas, planeType, vols) {
    const { nx, ny, nz, orig, sp, volA, volB } = vols;
    const { patient, structEntries, leads } = getState();
    const sA = extractSlice(volA, planeType, nx, ny, nz, st.ix, st.iy, st.iz);
    const sB = extractSlice(volB, planeType, nx, ny, nz, st.ix, st.iy, st.iz);
    const w = sA.w, h = sA.h;

    const spU = planeType === "sag" ? sp[1] : sp[0];
    const spV = planeType === "ax" ? sp[1] : sp[2];
    const origU = planeType === "sag" ? orig[1] : orig[0];
    const origV = planeType === "ax" ? orig[1] : orig[2];
    const planeVal = planeType === "ax" ? orig[2] + st.iz * sp[2]
      : planeType === "cor" ? orig[1] + st.iy * sp[1]
      : orig[0] + st.ix * sp[0];

    // Quantitative metrics for this slice: modality-invariant raw-intensity 2D NMI shift
    // works cleanly for both Co-Reg (CT <-> MRI) and Normalization (3T Clinical T1 <-> 7T Ex Vivo Template)
    const metrics = (volA && volB)
      ? computeSliceDeviationMetrics(sA.raw, sB.raw, w, h, spU, spV, st.edgeThresh, true)
      : { ncc: 0, edgeNcc: 0, meanDevMm: 0, hd95Mm: 0, edgeOverlapPct: 0, valid: false };
    st.lastMetrics[planeType] = metrics;

    // Render crisp high-DPI output canvas (scale up 3x for razor-sharp vector overlays!)
    const scale = 3;
    const cw = w * scale, ch = h * scale;
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
      canvas.style.aspectRatio = `${w} / ${h}`;
    }

    // Build base raster at native resolution (w x h)
    const off = document.createElement("canvas");
    off.width = w; off.height = h;
    const octx = off.getContext("2d");
    const img = octx.createImageData(w, h);
    const dst = img.data;

    const edgesA = st.visMode === "edges" ? computeSobelEdges(sA.data, w, h) : null;
    const edgesB = st.visMode === "edges" ? computeSobelEdges(sB.data, w, h) : null;

    const wipeX = Math.round((st.wipePct / 100) * w);
    const wipeY = Math.round((st.wipePct / 100) * h);
    const cellW = Math.max(4, Math.round(w / st.gridN));
    const cellH = Math.max(4, Math.round(h / st.gridN));
    const alpha = st.flickerOn ? (st.flickerPhase % 2 === 0 ? 0.0 : 1.0) : (st.alphaPct / 100);
    const wf = (st.domain === "norm" && st.showWarp) ? patient.warpField : null;
    const maxWf = Math.max(1.5, patient.normRes?.synthStats?.maxDispMm || 6.0);

    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const i = row + x;
        const a = sA.data[i];
        const b = sB.data[i];
        let r = a, g = a, bl = a;

        if (st.visMode === "wipe") {
          const useB = st.wipeHorizontal ? (y >= wipeY) : (x >= wipeX);
          const v = useB ? b : a;
          if (useB) {
            // Subtle warm/cool tint difference so user can effortlessly tell Moving vs Reference apart
            r = v; g = Math.min(255, (v * 0.96) | 0); bl = Math.min(255, (v * 0.88) | 0);
          } else {
            r = Math.min(255, (v * 0.90) | 0); g = Math.min(255, (v * 0.97) | 0); bl = v;
          }
        } else if (st.visMode === "checker") {
          const cx = Math.floor(x / cellW), cy = Math.floor(y / cellH);
          const useB = ((cx + cy) & 1) === 1;
          const v = useB ? b : a;
          if (useB) {
            r = v; g = Math.min(255, (v * 0.95) | 0); bl = Math.min(255, (v * 0.86) | 0);
          } else {
            r = Math.min(255, (v * 0.88) | 0); g = Math.min(255, (v * 0.97) | 0); bl = v;
          }
        } else if (st.visMode === "edges") {
          // Dimmed Reference background + glowing Cyan (Ref) vs Orange (Moving) edges -> White where aligned!
          const bg = (a * 0.55) | 0;
          const ea = edgesA[i] >= st.edgeThresh ? Math.min(1, edgesA[i] / 120) : 0;
          const eb = edgesB[i] >= st.edgeThresh ? Math.min(1, edgesB[i] / 120) : 0;
          r = clamp(Math.round(bg + eb * 255), 0, 255);
          g = clamp(Math.round(bg + ea * 225 + eb * 110), 0, 255);
          bl = clamp(Math.round(bg + ea * 255), 0, 255);
        } else if (st.visMode === "redcyan") {
          // Reference = Cyan (G+B), Moving = Red/Orange (R) -> Perfect alignment = neutral gray/white!
          r = b;
          g = Math.round(a * 0.85 + b * 0.15);
          bl = a;
        } else {
          // Alpha blend / Flicker
          const v = Math.round(a * (1 - alpha) + b * alpha);
          r = v; g = v; bl = v;
        }

        // Optional Nonlinear Warp Displacement Magnitude Heatmap overlay
        if (wf && (a > 14 || b > 14)) {
          const mniU = origU + x * spU;
          const mniV = origV + (h - 1 - y) * spV;
          const mx = planeType === "sag" ? planeVal : mniU;
          const my = planeType === "ax" ? mniV : (planeType === "cor" ? planeVal : mniU);
          const mz = planeType === "ax" ? planeVal : mniV;
          const dispMm = sampleWarpMagMm(wf, mx, my, mz);
          if (dispMm > 0.15) {
            const [tr, tg, tb] = turboColor(dispMm / maxWf);
            const blend = 0.44;
            r = Math.round(r * (1 - blend) + tr * blend);
            g = Math.round(g * (1 - blend) + tg * blend);
            bl = Math.round(bl * (1 - blend) + tb * blend);
          }
        }

        const o = i * 4;
        dst[o] = r; dst[o + 1] = g; dst[o + 2] = bl; dst[o + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);

    // Draw zoomed image onto high-DPI display canvas
    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.fillStyle = "#020611";
    ctx.fillRect(0, 0, cw, ch);

    const crossU = planeType === "sag" ? st.iy : st.ix;
    const crossV = planeType === "ax" ? (h - 1 - st.iy) : (h - 1 - st.iz);
    const z = st.zoom;
    const cxPx = crossU * scale;
    const cyPx = crossV * scale;

    // Center zoom smoothly around current crosshair
    ctx.translate(cw / 2, ch / 2);
    ctx.scale(z, z);
    ctx.translate(-clamp(cxPx, cw / (2 * z), cw - cw / (2 * z)), -clamp(cyPx, ch / (2 * z), ch - ch / (2 * z)));

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(off, 0, 0, cw, ch);

    // Helper: MNI (u, v) -> canvas pixel (px, py)
    const mniToPx = (uMm, vMm) => [
      ((uMm - origU) / spU) * scale,
      (h - 1 - (vMm - origV) / spV) * scale,
    ];

    // 1. Live 3D-to-2D Atlas ROI Contours
    if (st.showAtlas && structEntries?.length) {
      ctx.lineWidth = Math.max(1.2, 1.8 / z);
      for (const entry of structEntries) {
        if (!entry.mesh?.visible) continue;
        const segs = sliceMeshAtPlane(entry.mesh.geometry, planeType, planeVal);
        if (segs.length === 0) continue;
        ctx.strokeStyle = entry.meta.color || "#38bdf8";
        ctx.shadowColor = entry.meta.color || "#38bdf8";
        ctx.shadowBlur = 4 / z;
        ctx.beginPath();
        for (let k = 0; k < segs.length; k += 4) {
          const [x0, y0] = mniToPx(segs[k], segs[k + 1]);
          const [x1, y1] = mniToPx(segs[k + 2], segs[k + 3]);
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
        }
        ctx.stroke();
      }
      ctx.shadowBlur = 0;
    }

    // 2. DBS Lead Contact Markers
    if (st.showLeads && leads?.length) {
      for (const l of leads) {
        if (!l.enabled) continue;
        const pt = l.tip;
        const cCoord = planeType === "ax" ? pt[2] : planeType === "cor" ? pt[1] : pt[0];
        if (Math.abs(cCoord - planeVal) > 5.0) continue;
        const uMm = planeType === "sag" ? pt[1] : pt[0];
        const vMm = planeType === "ax" ? pt[1] : pt[2];
        const [lx, ly] = mniToPx(uMm, vMm);
        ctx.beginPath();
        ctx.arc(lx, ly, 4.5 / z, 0, Math.PI * 2);
        ctx.strokeStyle = "#facc15";
        ctx.lineWidth = 2 / z;
        ctx.stroke();
        ctx.fillStyle = "rgba(250, 70, 22, 0.85)";
        ctx.fill();
      }
    }

    // 3. Synchronized Crosshairs
    if (st.showCrosshair) {
      ctx.strokeStyle = "rgba(56, 189, 248, 0.72)";
      ctx.lineWidth = 1.2 / z;
      ctx.setLineDash([4 / z, 4 / z]);
      ctx.beginPath();
      ctx.moveTo(cxPx, 0); ctx.lineTo(cxPx, ch);
      ctx.moveTo(0, cyPx); ctx.lineTo(cw, cyPx);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // 4. Split-Wipe Glowing Divider Line
    if (st.visMode === "wipe") {
      ctx.strokeStyle = "#FA4616";
      ctx.lineWidth = 2.2 / z;
      ctx.shadowColor = "rgba(250, 70, 22, 0.8)";
      ctx.shadowBlur = 6 / z;
      ctx.beginPath();
      if (st.wipeHorizontal) {
        const wy = wipeY * scale;
        ctx.moveTo(0, wy); ctx.lineTo(cw, wy);
      } else {
        const wx = wipeX * scale;
        ctx.moveTo(wx, 0); ctx.lineTo(wx, ch);
      }
      ctx.stroke();
      ctx.shadowBlur = 0;
    }

    // 5. Interactive Point-to-Point Caliper Overlay
    if (st.caliper.plane === planeType && st.caliper.p1) {
      const [x1, y1] = [st.caliper.p1.u * scale, st.caliper.p1.v * scale];
      ctx.fillStyle = "#4ade80";
      ctx.beginPath(); ctx.arc(x1, y1, 4.5 / z, 0, Math.PI * 2); ctx.fill();
      if (st.caliper.p2) {
        const [x2, y2] = [st.caliper.p2.u * scale, st.caliper.p2.v * scale];
        ctx.strokeStyle = "#4ade80";
        ctx.lineWidth = 2.2 / z;
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
        ctx.fillStyle = "#facc15";
        ctx.beginPath(); ctx.arc(x2, y2, 4.5 / z, 0, Math.PI * 2); ctx.fill();
        const du = (st.caliper.p2.u - st.caliper.p1.u) * spU;
        const dv = (st.caliper.p1.v - st.caliper.p2.v) * spV;
        const dist = Math.hypot(du, dv);
        const mx = (x1 + x2) / 2, my = (y1 + y2) / 2 - 8 / z;
        ctx.font = `bold ${Math.round(13 / z)}px "Helvetica Neue", Arial, sans-serif`;
        const txt = `${dist.toFixed(2)} mm`;
        const tw = ctx.measureText(txt).width;
        ctx.fillStyle = "rgba(2, 6, 23, 0.88)";
        ctx.fillRect(mx - tw / 2 - 5 / z, my - 11 / z, tw + 10 / z, 15 / z);
        ctx.fillStyle = "#4ade80";
        ctx.textAlign = "center";
        ctx.fillText(txt, mx, my);
        ctx.textAlign = "left";
      }
    }

    ctx.restore();

    // Orientation letters (R / L, A / P, S / I) in screen space
    ctx.fillStyle = "rgba(226, 232, 240, 0.85)";
    ctx.font = 'bold 13px "Helvetica Neue", Arial, sans-serif';
    if (planeType === "ax") {
      ctx.fillText("L", 8, ch / 2); ctx.fillText("R", cw - 18, ch / 2);
      ctx.fillText("A", cw / 2 - 4, 16); ctx.fillText("P", cw / 2 - 4, ch - 8);
    } else if (planeType === "cor") {
      ctx.fillText("L", 8, ch / 2); ctx.fillText("R", cw - 18, ch / 2);
      ctx.fillText("S", cw / 2 - 4, 16); ctx.fillText("I", cw / 2 - 4, ch - 8);
    } else {
      ctx.fillText("P", 8, ch / 2); ctx.fillText("A", cw - 18, ch / 2);
      ctx.fillText("S", cw / 2 - 4, 16); ctx.fillText("I", cw / 2 - 4, ch - 8);
    }

    // Store transform metadata on canvas for exact pointer hit-testing
    canvas._qcMeta = { w, h, scale, spU, spV, origU, origV, cw, ch, cxPx, cyPx, z };
  }

  function updateScorecardAndLegend(vols) {
    const { patient } = getState();
    const mAx = st.lastMetrics.ax, mCor = st.lastMetrics.cor, mSag = st.lastMetrics.sag;
    const validArr = [mAx, mCor, mSag].filter((m) => m && m.valid);
    const meanDev = validArr.length ? validArr.reduce((s, m) => s + m.meanDevMm, 0) / validArr.length : 0;
    const hd95 = validArr.length ? Math.max(...validArr.map((m) => m.hd95Mm)) : 0;
    const avgNcc = validArr.length ? validArr.reduce((s, m) => s + m.ncc, 0) / validArr.length : 0;
    const avgOverlap = validArr.length ? validArr.reduce((s, m) => s + m.edgeOverlapPct, 0) / validArr.length : 0;

    // Per-pane badges
    const fmtM = (m) => m && m.valid ? `Slice Δ: ${m.meanDevMm.toFixed(2)} mm · NMI+ ${m.ncc.toFixed(2)}` : "";
    els.mAx.textContent = fmtM(mAx);
    els.mCor.textContent = fmtM(mCor);
    els.mSag.textContent = fmtM(mSag);

    const activeRes = st.domain === "coreg" ? patient.coregRes : patient.normRes;
    const tre3d = activeRes?.tre?.meanMm ?? null;
    const primaryErr = tre3d != null ? tre3d : meanDev;

    // QC Status badge (highlighting clinical < 0.50 mm sub-millimetre target)
    // Without a known answer this is only the offset left between the images, so it can't be called a pass
    const known = tre3d == null || activeRes.tre.exactGroundTruth;
    let statusCls = "qc-badge-pass", statusTxt = known ? "Pass, under 0.5 mm" : "Shift under 0.5 mm";
    if (!validArr.length && tre3d == null) {
      statusCls = "qc-badge-warn"; statusTxt = "No data";
    } else if (primaryErr > 2.5) {
      statusCls = "qc-badge-fail"; statusTxt = "Check, high deviation";
    } else if (primaryErr > 1.5) {
      statusCls = "qc-badge-warn"; statusTxt = "Review, moderate shift";
    } else if (primaryErr > 0.5) {
      statusCls = "qc-badge-pass"; statusTxt = known ? "Pass, under 1.5 mm" : "Shift under 1.5 mm";
    }

    const fmtMatPose = (mat, p) => {
      if (p && (p.tx || p.ty || p.tz || p.rx || p.ry || p.rz)) {
        return `t=(${(p.tx || 0).toFixed(1)}, ${(p.ty || 0).toFixed(1)}, ${(p.tz || 0).toFixed(1)}) mm · r=(${(p.rx || 0).toFixed(1)}, ${(p.ry || 0).toFixed(1)}, ${(p.rz || 0).toFixed(1)})°`;
      }
      if (!mat) return "Loaded from session";
      const deg = 180 / Math.PI;
      const ry = Math.asin(clamp(-mat[8], -1, 1)) * deg;
      const rx = Math.atan2(mat[9], mat[10]) * deg;
      const rz = Math.atan2(mat[4], mat[0]) * deg;
      return `t=(${mat[3].toFixed(1)}, ${mat[7].toFixed(1)}, ${mat[11].toFixed(1)}) mm · r=(${rx.toFixed(1)}, ${ry.toFixed(1)}, ${rz.toFixed(1)})°`;
    };

    if (st.domain === "coreg") {
      const cr = patient.coregRes;
      const nmiStr = cr ? `${cr.nmiBefore} → ${cr.nmiAfter}` : "—";
      const engStr = cr?.engine || "6-DOF Rigid NMI";
      const xformStr = cr ? fmtMatPose(cr.mriToCtMat, cr.params) : "Loaded from session";
      const errDisp = tre3d != null ? `${tre3d.toFixed(2)} mm` : (validArr.length ? `${meanDev.toFixed(2)} mm` : "—");
      els.scorecard.innerHTML = `
        <div class="qc-stat"><span class="qc-stat-k">Status</span><span class="qc-badge ${statusCls}">${statusTxt}</span></div>
        <div class="qc-stat"><span class="qc-stat-k">${known ? "3D error" : "Residual shift"}</span><span class="qc-stat-v ${primaryErr <= 0.5 ? "good" : primaryErr <= 1.5 ? "good" : primaryErr <= 2.5 ? "mid" : "bad"}">${errDisp}</span></div>
        <div class="qc-stat"><span class="qc-stat-k">2D slice shift</span><span class="qc-stat-v">${validArr.length ? `${meanDev.toFixed(2)} mm` : "—"}</span></div>
        <div class="qc-stat"><span class="qc-stat-k">Alignment score</span><span class="qc-stat-v">${validArr.length ? `${avgOverlap.toFixed(0)}%` : "—"}</span></div>
        <div class="qc-stat"><span class="qc-stat-k">NMI, before and after</span><span class="qc-stat-v">${nmiStr}</span></div>
        <div class="qc-stat"><span class="qc-stat-k">Engine and transform</span><span class="qc-stat-v qc-stat-sm">${engStr} · ${xformStr}</span></div>
      `;
    } else {
      const nr = patient.normRes;
      const nmiStr = nr ? `${nr.nmiBefore} → ${nr.nmiAfter}` : "—";
      const sm = nr?.synthStats;
      const warpStr = sm ? `Mean ${sm.meanSubcortexDispMm} mm · Max ${sm.maxDispMm} mm (${sm.gridSize}³)` : "12-DOF Sub-mm Affine";
      const errDisp = tre3d != null ? `${tre3d.toFixed(2)} mm` : (validArr.length ? `${meanDev.toFixed(2)} mm` : "—");
      els.scorecard.innerHTML = `
        <div class="qc-stat"><span class="qc-stat-k">Status</span><span class="qc-badge ${statusCls}">${statusTxt}</span></div>
        <div class="qc-stat"><span class="qc-stat-k">${known ? "3D error" : "Residual shift"}</span><span class="qc-stat-v ${primaryErr <= 0.5 ? "good" : primaryErr <= 1.5 ? "good" : primaryErr <= 2.5 ? "mid" : "bad"}">${errDisp}</span></div>
        <div class="qc-stat"><span class="qc-stat-k">2D slice shift</span><span class="qc-stat-v">${validArr.length ? `${meanDev.toFixed(2)} mm` : "—"}</span></div>
        <div class="qc-stat"><span class="qc-stat-k">Alignment score</span><span class="qc-stat-v">${validArr.length ? `${avgOverlap.toFixed(0)}%` : "—"}</span></div>
        <div class="qc-stat"><span class="qc-stat-k">NMI, before and after</span><span class="qc-stat-v">${nmiStr}</span></div>
        <div class="qc-stat"><span class="qc-stat-k">Nonlinear warp</span><span class="qc-stat-v qc-stat-sm">${warpStr}</span></div>
      `;
    }

    // Dynamic color legend
    let leg = "";
    if (vols.missingMsg) {
      leg = `<span class="qc-legend-warn">${vols.missingMsg}</span>`;
    } else if (st.visMode === "wipe") {
      leg = `<span><b>${st.wipeHorizontal ? "Top" : "Left"}:</b> ${vols.labelA}</span>
             <span><b>${st.wipeHorizontal ? "Bottom" : "Right"}:</b> ${vols.labelB}</span>
             <span>Drag the divider on any slice</span>`;
    } else if (st.visMode === "checker") {
      leg = `<span><i class="fdbs-key" style="background:#7dd3fc"></i><b>Cool tiles</b> ${vols.labelA}</span>
             <span><i class="fdbs-key" style="background:#fdba74"></i><b>Warm tiles</b> ${vols.labelB}</span>
             <span>Aligned scans show continuous anatomy across tiles</span>`;
    } else if (st.visMode === "edges") {
      leg = `<span><i class="fdbs-key" style="background:#22d3ee"></i><b>Cyan edges</b> ${vols.labelA}</span>
             <span><i class="fdbs-key" style="background:#fb923c"></i><b>Orange edges</b> ${vols.labelB}</span>
             <span><i class="fdbs-key" style="background:#ffffff"></i><b>White overlap</b> aligned boundary</span>`;
    } else if (st.visMode === "redcyan") {
      leg = `<span><i class="fdbs-key" style="background:#22d3ee"></i><b>Cyan</b> ${vols.labelA}</span>
             <span><i class="fdbs-key" style="background:#f87171"></i><b>Red</b> ${vols.labelB}</span>
             <span><i class="fdbs-key" style="background:#e2e8f0"></i><b>Neutral gray/white</b> aligned</span>`;
    } else {
      leg = `<span><b>Blend</b> ${100 - st.alphaPct}% ${vols.labelA} + ${st.alphaPct}% ${vols.labelB}</span>
             ${st.flickerOn ? `<span>Flicker on, showing (${st.flickerPhase % 2 === 0 ? vols.labelA : vols.labelB})</span>` : ""}`;
    }
    if (st.domain === "norm" && st.showAtlas) {
      leg += `<span style="margin-left:auto;">Outlines show the visible atlas structures</span>`;
    }
    if (st.domain === "norm" && st.showWarp) {
      const maxW = (patient.normRes?.synthStats?.maxDispMm || 6.0).toFixed(1);
      leg += `<span class="qc-colorbar"><span>0</span><i class="qc-cbar-grad"></i><span>${maxW} mm</span></span>`;
    }
    els.legendBar.innerHTML = leg;
  }

  function renderAll() {
    if (!st.open) return;
    const vols = getVolumes();
    const { nx, ny, nz, orig, sp } = vols;
    st.ix = clamp(st.ix, 0, nx - 1);
    st.iy = clamp(st.iy, 0, ny - 1);
    st.iz = clamp(st.iz, 0, nz - 1);

    els.sAx.max = nz - 1; els.sAx.value = st.iz;
    els.sCor.max = ny - 1; els.sCor.value = st.iy;
    els.sSag.max = nx - 1; els.sSag.value = st.ix;

    const xMm = orig[0] + st.ix * sp[0];
    const yMm = orig[1] + st.iy * sp[1];
    const zMm = orig[2] + st.iz * sp[2];
    els.coordAx.textContent = `z = ${zMm.toFixed(1)} mm`;
    els.coordCor.textContent = `y = ${yMm.toFixed(1)} mm`;
    els.coordSag.textContent = `x = ${xMm.toFixed(1)} mm`;

    renderPlane(els.cAx, "ax", vols);
    renderPlane(els.cCor, "cor", vols);
    renderPlane(els.cSag, "sag", vols);
    updateScorecardAndLegend(vols);
  }

  function syncToolbarVisibility() {
    els.wipeWrap.classList.toggle("hidden", st.visMode !== "wipe");
    els.wipeOrient.classList.toggle("hidden", st.visMode !== "wipe");
    els.gridWrap.classList.toggle("hidden", st.visMode !== "checker");
    els.edgeWrap.classList.toggle("hidden", st.visMode !== "edges");
    els.alphaWrap.classList.toggle("hidden", st.visMode !== "blend");
    els.flickerBtn.classList.toggle("hidden", st.visMode !== "blend");
    els.normSrcBtn.classList.toggle("hidden", st.domain !== "norm");
    els.warpBtn.classList.toggle("hidden", st.domain !== "norm");
  }

  function stopFlicker() {
    st.flickerOn = false;
    if (st.flickerTimer) { clearInterval(st.flickerTimer); st.flickerTimer = null; }
    els.flickerBtn.textContent = "Flicker: Off";
    els.flickerBtn.classList.remove("active");
  }

  function open(domain = "coreg") {
    st.open = true;
    st.domain = domain;
    st.caliper = { plane: null, p1: null, p2: null };
    els.caliperReadout.textContent = "";

    const { mriMeta, slicePos } = getState();
    const [nx, ny, nz] = mriMeta.shape || [146, 113, 98];
    const orig = mriMeta.origin || [-58, -92, -60];
    const sp = mriMeta.spacing || [0.8, 0.8, 0.8];
    if (slicePos) {
      st.ix = clamp(Math.round((slicePos.x - orig[0]) / sp[0]), 0, nx - 1);
      st.iy = clamp(Math.round((slicePos.y - orig[1]) / sp[1]), 0, ny - 1);
      st.iz = clamp(Math.round((slicePos.z - orig[2]) / sp[2]), 0, nz - 1);
    }

    modal.querySelectorAll("#qc-domain-switch .qc-seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.domain === st.domain);
    });
    syncToolbarVisibility();
    modal.classList.remove("hidden");
    renderAll();
  }

  function close() {
    st.open = false;
    stopFlicker();
    modal.classList.add("hidden");
  }

  // ---- Wire Controls ----
  modal.querySelector("#qc-close").addEventListener("click", close);
  modal.addEventListener("pointerdown", (e) => { if (e.target === modal) close(); });
  window.addEventListener("keydown", (e) => { if (e.key === "Escape" && st.open) close(); });

  modal.querySelectorAll("#qc-domain-switch .qc-seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      st.domain = btn.dataset.domain;
      st.caliper = { plane: null, p1: null, p2: null };
      els.caliperReadout.textContent = "";
      modal.querySelectorAll("#qc-domain-switch .qc-seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      syncToolbarVisibility();
      renderAll();
    });
  });

  modal.querySelectorAll("#qc-vis-modes .qc-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      st.visMode = btn.dataset.vis;
      if (st.visMode !== "blend") stopFlicker();
      modal.querySelectorAll("#qc-vis-modes .qc-pill").forEach((b) => b.classList.toggle("active", b === btn));
      syncToolbarVisibility();
      renderAll();
    });
  });

  modal.querySelector("#qc-wipe").addEventListener("input", (e) => {
    st.wipePct = parseInt(e.target.value, 10);
    modal.querySelector("#qc-wipe-v").textContent = `${st.wipePct}%`;
    renderAll();
  });
  els.wipeOrient.addEventListener("click", () => {
    st.wipeHorizontal = !st.wipeHorizontal;
    els.wipeOrient.textContent = st.wipeHorizontal ? "Horiz" : "Vert";
    renderAll();
  });
  modal.querySelector("#qc-grid").addEventListener("input", (e) => {
    st.gridN = parseInt(e.target.value, 10);
    modal.querySelector("#qc-grid-v").textContent = `${st.gridN}×${st.gridN}`;
    renderAll();
  });
  modal.querySelector("#qc-edge-thr").addEventListener("input", (e) => {
    st.edgeThresh = parseInt(e.target.value, 10);
    modal.querySelector("#qc-edge-v").textContent = `${st.edgeThresh}`;
    renderAll();
  });
  modal.querySelector("#qc-alpha").addEventListener("input", (e) => {
    stopFlicker();
    st.alphaPct = parseInt(e.target.value, 10);
    modal.querySelector("#qc-alpha-v").textContent = `${st.alphaPct}%`;
    renderAll();
  });
  els.flickerBtn.addEventListener("click", () => {
    if (st.flickerOn) {
      stopFlicker();
      renderAll();
    } else {
      st.flickerOn = true;
      els.flickerBtn.textContent = "Flicker: On";
      els.flickerBtn.classList.add("active");
      st.flickerTimer = setInterval(() => {
        st.flickerPhase++;
        renderAll();
      }, 480);
    }
  });
  modal.querySelector("#qc-zoom").addEventListener("input", (e) => {
    st.zoom = parseInt(e.target.value, 10) / 100;
    modal.querySelector("#qc-zoom-v").textContent = `${st.zoom.toFixed(1)}×`;
    renderAll();
  });
  modal.querySelector("#qc-contrast").addEventListener("input", (e) => {
    st.contrast = parseInt(e.target.value, 10) / 100;
    modal.querySelector("#qc-contrast-v").textContent = st.contrast.toFixed(1);
    renderAll();
  });

  const bindToggle = (id, key) => {
    const b = modal.querySelector(id);
    b.addEventListener("click", () => {
      st[key] = !st[key];
      b.classList.toggle("active", st[key]);
      if (key === "caliperMode" && !st.caliperMode) {
        st.caliper = { plane: null, p1: null, p2: null };
        els.caliperReadout.textContent = "";
      }
      renderAll();
    });
  };
  bindToggle("#qc-tog-crosshair", "showCrosshair");
  bindToggle("#qc-tog-atlas", "showAtlas");
  bindToggle("#qc-tog-leads", "showLeads");
  bindToggle("#qc-tog-warp", "showWarp");
  bindToggle("#qc-tog-caliper", "caliperMode");

  els.normSrcBtn.addEventListener("click", () => {
    st.normMovingSrc = st.normMovingSrc === "mri" ? "ct" : "mri";
    els.normSrcBtn.textContent = st.normMovingSrc === "mri" ? "Src: MRI" : "Src: CT/Post";
    renderAll();
  });

  // Expand / Restore single slice plane
  modal.querySelectorAll(".qc-pane-exp").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = btn.dataset.exp;
      st.expandedPlane = st.expandedPlane === p ? null : p;
      modal.querySelectorAll(".qc-pane").forEach((pane) => {
        const isTarget = pane.dataset.plane === st.expandedPlane;
        pane.classList.toggle("qc-pane-hidden", Boolean(st.expandedPlane) && !isTarget);
        pane.classList.toggle("qc-pane-max", isTarget);
      });
      els.gridViews.classList.toggle("qc-grid-single", Boolean(st.expandedPlane));
      renderAll();
    });
  });

  // Slice scrubbers (live sync back to main 3D/2D views)
  const notifyMainSlice = () => {
    if (!onSliceChange) return;
    const { mriMeta } = getState();
    const orig = mriMeta.origin || [-58, -92, -60];
    const sp = mriMeta.spacing || [0.8, 0.8, 0.8];
    onSliceChange({
      x: orig[0] + st.ix * sp[0],
      y: orig[1] + st.iy * sp[1],
      z: orig[2] + st.iz * sp[2],
    });
  };
  els.sAx.addEventListener("input", (e) => { st.iz = parseInt(e.target.value, 10); renderAll(); notifyMainSlice(); });
  els.sCor.addEventListener("input", (e) => { st.iy = parseInt(e.target.value, 10); renderAll(); notifyMainSlice(); });
  els.sSag.addEventListener("input", (e) => { st.ix = parseInt(e.target.value, 10); renderAll(); notifyMainSlice(); });

  // Interactive pointer / wheel on each slice canvas
  function canvasEventToVoxel(canvas, e) {
    const m = canvas._qcMeta;
    if (!m) return null;
    const rect = canvas.getBoundingClientRect();
    const sx = ((e.clientX - rect.left) / rect.width) * m.cw;
    const sy = ((e.clientY - rect.top) / rect.height) * m.ch;
    const tx = clamp(m.cxPx, m.cw / (2 * m.z), m.cw - m.cw / (2 * m.z));
    const ty = clamp(m.cyPx, m.ch / (2 * m.z), m.ch - m.ch / (2 * m.z));
    const vx = ((sx - m.cw / 2) / m.z + tx) / m.scale;
    const vy = ((sy - m.ch / 2) / m.z + ty) / m.scale;
    return { u: clamp(vx, 0, m.w - 1), v: clamp(vy, 0, m.h - 1), m };
  }

  function bindCanvasInteraction(canvas, planeType) {
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const delta = e.deltaY > 0 ? -1 : 1;
      if (planeType === "ax") st.iz += delta;
      else if (planeType === "cor") st.iy += delta;
      else st.ix += delta;
      renderAll();
      notifyMainSlice();
    }, { passive: false });

    const applyCrosshair = (pt) => {
      if (planeType === "ax") { st.ix = Math.round(pt.u); st.iy = Math.round(pt.m.h - 1 - pt.v); }
      else if (planeType === "cor") { st.ix = Math.round(pt.u); st.iz = Math.round(pt.m.h - 1 - pt.v); }
      else { st.iy = Math.round(pt.u); st.iz = Math.round(pt.m.h - 1 - pt.v); }
      renderAll();
      notifyMainSlice();
    };

    canvas.addEventListener("pointerdown", (e) => {
      const pt = canvasEventToVoxel(canvas, e);
      if (!pt) return;

      if (st.caliperMode) {
        if (st.caliper.plane !== planeType || !st.caliper.p1 || st.caliper.p2) {
          st.caliper = { plane: planeType, p1: { u: pt.u, v: pt.v }, p2: null };
          els.caliperReadout.textContent = "Click a second landmark to measure";
        } else {
          st.caliper.p2 = { u: pt.u, v: pt.v };
          const du = (st.caliper.p2.u - st.caliper.p1.u) * pt.m.spU;
          const dv = (st.caliper.p1.v - st.caliper.p2.v) * pt.m.spV;
          const dist = Math.hypot(du, dv);
          els.caliperReadout.textContent = `Deviation ${dist.toFixed(2)} mm (Δu=${du.toFixed(2)} mm, Δv=${dv.toFixed(2)} mm)`;
        }
        renderAll();
        return;
      }

      // If in Split Wipe mode and clicking near the divider line, drag the curtain!
      if (st.visMode === "wipe") {
        const curPos = st.wipeHorizontal ? (st.wipePct / 100) * pt.m.h : (st.wipePct / 100) * pt.m.w;
        const clickPos = st.wipeHorizontal ? pt.v : pt.u;
        if (Math.abs(clickPos - curPos) < 12) {
          st.draggingWipe = true;
          canvas.setPointerCapture(e.pointerId);
          return;
        }
      }

      st.draggingCrosshair = true;
      canvas.setPointerCapture(e.pointerId);
      applyCrosshair(pt);
    });

    canvas.addEventListener("pointermove", (e) => {
      const pt = canvasEventToVoxel(canvas, e);
      if (!pt) return;
      if (st.draggingWipe) {
        const pct = st.wipeHorizontal
          ? Math.round((pt.v / pt.m.h) * 100)
          : Math.round((pt.u / pt.m.w) * 100);
        st.wipePct = clamp(pct, 0, 100);
        modal.querySelector("#qc-wipe").value = st.wipePct;
        modal.querySelector("#qc-wipe-v").textContent = `${st.wipePct}%`;
        renderAll();
      } else if (st.draggingCrosshair) {
        applyCrosshair(pt);
      } else if (st.visMode === "wipe" && !st.caliperMode) {
        const curPos = st.wipeHorizontal ? (st.wipePct / 100) * pt.m.h : (st.wipePct / 100) * pt.m.w;
        const hoverPos = st.wipeHorizontal ? pt.v : pt.u;
        canvas.style.cursor = Math.abs(hoverPos - curPos) < 12
          ? (st.wipeHorizontal ? "ns-resize" : "ew-resize")
          : "crosshair";
      } else {
        canvas.style.cursor = "crosshair";
      }
    });

    canvas.addEventListener("pointerup", () => {
      st.draggingWipe = false;
      st.draggingCrosshair = false;
    });
  }

  bindCanvasInteraction(els.cAx, "ax");
  bindCanvasInteraction(els.cCor, "cor");
  bindCanvasInteraction(els.cSag, "sag");

  function syncSliceFromMain() {
    const { mriMeta, slicePos } = getState();
    if (!slicePos) return;
    const [nx, ny, nz] = mriMeta.shape || [146, 113, 98];
    const orig = mriMeta.origin || [-58, -92, -60];
    const sp = mriMeta.spacing || [0.8, 0.8, 0.8];
    st.ix = clamp(Math.round((slicePos.x - orig[0]) / sp[0]), 0, nx - 1);
    st.iy = clamp(Math.round((slicePos.y - orig[1]) / sp[1]), 0, ny - 1);
    st.iz = clamp(Math.round((slicePos.z - orig[2]) / sp[2]), 0, nz - 1);
  }

  function refreshIfOpen() {
    if (!st.open) return;
    syncSliceFromMain();
    renderAll();
  }

  function evaluateDomainSnapshot(domainKey, visOverride = "edges") {
    const prev = {
      domain: st.domain,
      visMode: st.visMode,
      zoom: st.zoom,
      showAtlas: st.showAtlas,
      showLeads: st.showLeads,
      showWarp: st.showWarp,
      ix: st.ix, iy: st.iy, iz: st.iz,
    };
    syncSliceFromMain();
    st.domain = domainKey;
    st.visMode = visOverride;
    st.zoom = 1.0;
    st.showAtlas = domainKey === "norm";
    st.showLeads = true;
    const vols = getVolumes();
    const { nx, ny, nz, orig, sp } = vols;
    st.ix = clamp(st.ix, 0, nx - 1);
    st.iy = clamp(st.iy, 0, ny - 1);
    st.iz = clamp(st.iz, 0, nz - 1);

    const hasData = Boolean(vols.volA && vols.volB);
    let images = null;
    if (hasData) {
      const cA = document.createElement("canvas");
      const cC = document.createElement("canvas");
      const cS = document.createElement("canvas");
      renderPlane(cA, "ax", vols);
      renderPlane(cC, "cor", vols);
      renderPlane(cS, "sag", vols);
      images = {
        ax: cA.toDataURL("image/png"),
        cor: cC.toDataURL("image/png"),
        sag: cS.toDataURL("image/png"),
        wAx: cA.width, hAx: cA.height,
        wCor: cC.width, hCor: cC.height,
        wSag: cS.width, hSag: cS.height,
      };
    }

    const mArr = hasData ? [st.lastMetrics.ax, st.lastMetrics.cor, st.lastMetrics.sag].filter((m) => m && m.valid) : [];
    const meanEdgeDevMm = mArr.length ? Number((mArr.reduce((s, m) => s + m.meanDevMm, 0) / mArr.length).toFixed(2)) : null;
    const hd95Mm = mArr.length ? Number(Math.max(...mArr.map((m) => m.hd95Mm)).toFixed(2)) : null;
    const edgeOverlapPct = mArr.length ? Number((mArr.reduce((s, m) => s + m.edgeOverlapPct, 0) / mArr.length).toFixed(1)) : null;
    const ncc = mArr.length ? Number((mArr.reduce((s, m) => s + m.ncc, 0) / mArr.length).toFixed(3)) : null;
    const { patient } = getState();
    const resObj = domainKey === "coreg" ? patient.coregRes : patient.normRes;
    const tre3dMm = resObj?.tre?.meanMm ?? null;
    const effErr = tre3dMm != null ? tre3dMm : meanEdgeDevMm;
    const status = (effErr == null) ? "NO_DATA" : effErr <= 0.5 ? "PASS_SUB05MM" : effErr <= 1.5 ? "PASS" : effErr <= 2.5 ? "REVIEW" : "CHECK";
    const metrics = {
      domain: domainKey,
      available: hasData,
      status,
      labelA: vols.labelA,
      labelB: vols.labelB,
      posMm: [
        Number((orig[0] + st.ix * sp[0]).toFixed(1)),
        Number((orig[1] + st.iy * sp[1]).toFixed(1)),
        Number((orig[2] + st.iz * sp[2]).toFixed(1)),
      ],
      tre3dMm,
      meanEdgeDevMm,
      hd95Mm,
      edgeOverlapPct,
      ncc,
      pipelineEngine: resObj?.engine || null,
      nmiBefore: resObj?.nmiBefore ?? null,
      nmiAfter: resObj?.nmiAfter ?? null,
      warpMeanDispMm: domainKey === "norm" ? (resObj?.synthStats?.meanSubcortexDispMm ?? null) : null,
      warpMaxDispMm: domainKey === "norm" ? (resObj?.synthStats?.maxDispMm ?? null) : null,
    };

    // Restore live UI state
    Object.assign(st, prev);
    if (st.open) renderAll();
    return { metrics, images };
  }

  function getQCMetrics() {
    const coreg = evaluateDomainSnapshot("coreg", "edges").metrics;
    const norm = evaluateDomainSnapshot("norm", "edges").metrics;
    return { coreg, norm };
  }

  function captureQCFigures() {
    const coreg = evaluateDomainSnapshot("coreg", "edges");
    const norm = evaluateDomainSnapshot("norm", "edges");
    return { coreg, norm };
  }

  function buildQCSvg() {
    const { coreg, norm } = captureQCFigures();
    const isLight = root.dataset.theme === "light";
    const bg = isLight ? "#f4f7fc" : "#040b1d";
    const cardBg = isLight ? "#ffffff" : "#0b1633";
    const stroke = isLight ? "#cbd5e1" : "#253a6b";
    const txt = isLight ? "#0f172a" : "#f1f5f9";
    const muted = isLight ? "#475569" : "#93c5fd";
    const esc = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

    const renderSection = (title, snap, y0) => {
      const m = snap.metrics;
      const badgeCol = m.status === "PASS" ? "#16a34a" : m.status === "REVIEW" ? "#d97706" : "#dc2626";
      const kpi = m.available
        ? `Status: ${m.status}  |  Mean Edge Dev: ${m.meanEdgeDevMm} mm  |  HD95: ${m.hd95Mm} mm  |  <=2mm: ${m.edgeOverlapPct}%  |  NCC: ${m.ncc}  |  NMI: ${m.nmiBefore ?? "-"} -> ${m.nmiAfter ?? "-"}`
        : "No paired patient volume loaded for this QC stage.";
      let body = `
        <rect x="24" y="${y0}" width="1152" height="310" rx="14" fill="${cardBg}" stroke="${stroke}" stroke-width="1.2"/>
        <text x="44" y="${y0 + 30}" fill="${txt}" font-size="16" font-weight="700">${esc(title)}</text>
        <rect x="990" y="${y0 + 12}" width="164" height="24" rx="12" fill="${badgeCol}" opacity="0.2" stroke="${badgeCol}"/>
        <text x="1072" y="${y0 + 28}" fill="${badgeCol}" font-size="12" font-weight="700" text-anchor="middle">${esc(m.status)}</text>
        <text x="44" y="${y0 + 52}" fill="${muted}" font-size="12">${esc(kpi)}</text>
      `;
      if (snap.images) {
        const imgs = [
          { lbl: `Axial z = ${m.posMm[2]} mm`, url: snap.images.ax, x: 44 },
          { lbl: `Coronal y = ${m.posMm[1]} mm`, url: snap.images.cor, x: 418 },
          { lbl: `Sagittal x = ${m.posMm[0]} mm`, url: snap.images.sag, x: 792 },
        ];
        for (const im of imgs) {
          body += `
            <rect x="${im.x}" y="${y0 + 66}" width="356" height="214" rx="8" fill="#020611" stroke="${stroke}"/>
            <image href="${im.url}" x="${im.x + 2}" y="${y0 + 68}" width="352" height="210" preserveAspectRatio="xMidYMid meet"/>
            <text x="${im.x + 178}" y="${y0 + 298}" fill="${muted}" font-size="11.5" font-weight="600" text-anchor="middle">${esc(im.lbl)}</text>
          `;
        }
      }
      return body;
    };

    return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="750" viewBox="0 0 1200 750" font-family="Helvetica Neue, Helvetica, Arial, sans-serif">
  <rect width="1200" height="750" fill="${bg}"/>
  <rect width="1200" height="64" fill="#0021A5"/>
  <rect y="64" width="1200" height="4" fill="#FA4616"/>
  <text x="28" y="40" fill="#ffffff" font-family="Newsreader, Georgia, serif" font-size="26" font-weight="700">Fixelead Registration QC</text>
  <text x="1172" y="40" fill="#dbeafe" font-size="12" text-anchor="end">Cyan = Reference Edges  |  Orange = Moving Edges  |  White = Aligned</text>
  ${renderSection("1. Co-Registration QC (Post-op CT/MRI vs Pre-op MRI)", coreg, 88)}
  ${renderSection("2. Normalization QC (Warped Native MRI/CT vs MNI152 7T & Atlases)", norm, 418)}
</svg>`;
  }

  return { open, close, renderAll, refreshIfOpen, getQCMetrics, captureQCFigures, buildQCSvg };
}
