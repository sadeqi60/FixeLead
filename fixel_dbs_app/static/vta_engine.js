// Volume of tissue activated (VTA) for DBS leads. Pure numerics: no DOM, no three.js, runs in a page,
// a worker or Node.
//
// Everything works in the lead's own frame: Y runs up the shaft from the tip, X and Z are radial, and the
// azimuth is atan2(x, z), so segment "a" faces +Z exactly as getLeadContacts() draws it. Lengths are mm,
// potentials V, fields V/mm, currents mA.
//
// Field: finite-volume solution of div(sigma grad phi) = 0 around the lead on a cylindrical grid. The shaft
// insulates, each contact is an equipotential, and idle contacts float. Tissue is homogeneous.
// Reference: a multi-compartment cable model of a myelinated axon (Astrom et al. 2015, IEEE TBME 62:664-672,
// doi:10.1109/TBME.2014.2363494) placed in that field. The error of every other method is measured against it.

export const SIGMA_DEFAULT = 0.1; // S/m, the value used by Astrom 2015 and Duffley 2019

// ---------------------------------------------------------------------------------------------------------
// Published electric-field thresholds
// ---------------------------------------------------------------------------------------------------------

// Astrom et al. 2015, Table 3: median |E| (V/mm) at activation, over 1-5 V.
export const ASTROM_TABLE3 = {
  pwUs: [30, 60, 90, 120],
  diamUm: [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
  median: [
    [0.765, 0.457, 0.376, 0.323],
    [0.504, 0.323, 0.240, 0.210],
    [0.376, 0.240, 0.185, 0.157],
    [0.300, 0.185, 0.142, 0.121],
    [0.240, 0.150, 0.115, 0.096],
    [0.225, 0.142, 0.107, 0.090],
    [0.177, 0.110, 0.087, 0.074],
  ],
};

function bracket(arr, v) {
  let i = 0;
  while (i < arr.length - 2 && v > arr[i + 1]) i++;
  return i;
}

/** |E| threshold (V/mm) for a pulse width and fiber diameter, interpolated log-log in Astrom's Table 3. */
export function eFieldThreshold(pwUs, diamUm) {
  const { pwUs: P, diamUm: D, median: M } = ASTROM_TABLE3;
  const pw = Math.min(P[P.length - 1], Math.max(P[0], pwUs));
  const d = Math.min(D[D.length - 1], Math.max(D[0], diamUm));
  const i = bracket(D, d), j = bracket(P, pw);
  const u = Math.log(d / D[i]) / Math.log(D[i + 1] / D[i]);
  const v = Math.log(pw / P[j]) / Math.log(P[j + 1] / P[j]);
  const L = (a, b) => Math.log(M[a][b]);
  return Math.exp(
    (1 - u) * ((1 - v) * L(i, j) + v * L(i, j + 1)) + u * ((1 - v) * L(i + 1, j) + v * L(i + 1, j + 1))
  );
}

// ---------------------------------------------------------------------------------------------------------
// Published sphere formulas (radius in mm, one sphere per cathode)
// ---------------------------------------------------------------------------------------------------------

/** Kuncel, Cooper & Grill 2008: V = 0.1 + 0.22 r^2 (90 us, Medtronic 3387, thalamus). */
export function radiusKuncel(volts) {
  return volts > 0.1 ? Math.sqrt((volts - 0.1) / 0.22) : 0;
}

/** Maedler & Coenen 2012, model 10: V = k1 r + k3 r^2 + k4 r Z (90 us; 500-2000 ohm, up to 10 V). */
export function radiusMaedler(volts, ohm) {
  if (volts <= 0) return 0;
  const k1 = -1.0473, k3 = 0.2786, k4 = 0.0009856;
  const b = k1 + k4 * ohm;
  return (-b + Math.sqrt(b * b + 4 * k3 * volts)) / (2 * k3);
}

/** Dembek et al. 2017: r = (pw/90)^0.3 sqrt(0.72 I / 165 V/m), I in A, r in m. */
export function radiusDembek(mA, pwUs) {
  return mA > 0 ? 1000 * Math.pow(pwUs / 90, 0.3) * Math.sqrt((0.72 * mA * 1e-3) / 165) : 0;
}

// ---------------------------------------------------------------------------------------------------------
// Lead geometry
// ---------------------------------------------------------------------------------------------------------

export const SEG_ARC_DEG = 105;

/** Contacts of a LEAD_MODELS entry in the lead frame. */
export function leadContacts(spec) {
  const out = [];
  spec.levels.forEach((kind, lvl) => {
    const yc = spec.tipOffset + lvl * spec.spacing;
    const y0 = yc - spec.contactLen / 2, y1 = yc + spec.contactLen / 2;
    if (kind === "ring") out.push({ id: `C${lvl}`, level: lvl, seg: -1, yc, y0, y1 });
    else ["a", "b", "c"].forEach((s, k) => out.push({ id: `C${lvl}${s}`, level: lvl, seg: k, yc, y0, y1 }));
  });
  return out;
}

export function leadKey(spec) {
  return [spec.radius, spec.contactLen, spec.spacing, spec.tipOffset, spec.levels.join("")].join("|");
}

// ---------------------------------------------------------------------------------------------------------
// Field solver
// ---------------------------------------------------------------------------------------------------------

function buildGrid(spec, opts) {
  const { dr0 = 0.06, growR = 1.09, dy = 0.125, growY = 1.15, far = 100 } = opts;
  const directional = spec.levels.includes("seg");
  const nt = directional ? (opts.nTheta || 24) : 1;
  const a = spec.radius;
  const rf = [0, a * 0.3, a * 0.55, a * 0.8, a];
  const ia = rf.length - 1; // first cell outside the shaft radius
  let d = dr0;
  while (rf[rf.length - 1] < far) { rf.push(rf[rf.length - 1] + d); d *= growR; }
  const top = spec.tipOffset + (spec.levels.length - 1) * spec.spacing + spec.contactLen / 2;
  const mid = [];
  const lo = -0.5, nMid = Math.round((top + 0.5 - lo) / dy);
  for (let i = 0; i <= nMid; i++) mid.push(lo + i * dy);
  const down = [], up = [];
  let p = lo; d = dy * growY;
  while (p > -far) { p -= d; d *= growY; down.unshift(p); }
  p = mid[mid.length - 1]; d = dy * growY;
  while (p < far) { p += d; d *= growY; up.push(p); }
  const yf = [...down, ...mid, ...up];
  const nr = rf.length - 1, ny = yf.length - 1;
  const rc = new Float64Array(nr), yc = new Float64Array(ny);
  for (let i = 0; i < nr; i++) rc[i] = 0.5 * (rf[i] + rf[i + 1]);
  for (let i = 0; i < ny; i++) yc[i] = 0.5 * (yf[i] + yf[i + 1]);
  let iy0 = 0;
  while (yc[iy0] < 0) iy0++; // first row beside the shaft
  return { spec, nt, nr, ny, rf, yf, rc, yc, ia, iy0, a, dt: (2 * Math.PI) / nt };
}

/** Index of the contact that covers a shaft-surface cell, or -1 for insulation. */
function contactAt(contacts, y, it, nt) {
  const theta = (it * 360) / nt; // cells are centred on the segments: 7 cells of 15 degrees give the 105 degree arc
  for (let c = 0; c < contacts.length; c++) {
    const k = contacts[c];
    if (y < k.y0 || y > k.y1) continue;
    if (k.seg < 0) return c;
    let da = Math.abs(theta - 120 * k.seg);
    if (da > 180) da = 360 - da;
    if (da < SEG_ARC_DEG / 2) return c;
  }
  return -1;
}

/**
 * Solve the field once per contact (that contact at 1 V, the rest at 0 V). Any stimulation setting is then a
 * weighted sum of these solutions, so changing amplitude or contacts needs no new solve.
 */
export function solveLeadField(spec, opts = {}) {
  const g = buildGrid(spec, opts);
  const { nt, nr, ny, rf, yf, rc, yc, ia, iy0, a, dt } = g;
  const sigma = SIGMA_DEFAULT * 1e-3; // S/mm
  const contacts = leadContacts(spec);
  const N = nt * nr * ny;
  const plane = nt * nr;
  const id = (it, ir, iy) => iy * plane + ir * nt + it;
  const live = (ir, iy) => !(ir < ia && iy >= iy0);

  const diag = new Float64Array(N);
  const gR = new Float64Array(N); // to ir + 1
  const gY = new Float64Array(N); // to iy + 1
  const gT = new Float64Array(N); // to it + 1 (periodic)
  const surf = []; // shaft faces covered by a contact
  for (let iy = 0; iy < ny; iy++) {
    const h = yf[iy + 1] - yf[iy];
    for (let ir = 0; ir < nr; ir++) {
      if (!live(ir, iy)) continue;
      const area = (dt * (rf[ir + 1] ** 2 - rf[ir] ** 2)) / 2;
      const condR = (sigma * dt * h) / (ir + 1 < nr ? Math.log(rc[ir + 1] / rc[ir]) : Math.log(rf[nr] / rc[ir]));
      const condT = nt > 1 ? (sigma * h * (rf[ir + 1] - rf[ir])) / (rc[ir] * dt) : 0;
      for (let it = 0; it < nt; it++) {
        const n = id(it, ir, iy);
        diag[n] += condR;
        if (ir + 1 < nr) { gR[n] = condR; diag[id(it, ir + 1, iy)] += condR; }
        if (iy + 1 < ny) {
          if (live(ir, iy + 1)) {
            const c = (sigma * area) / (yc[iy + 1] - yc[iy]);
            gY[n] = c; diag[n] += c; diag[id(it, ir, iy + 1)] += c;
          }
        } else diag[n] += (sigma * area) / (yf[ny] - yc[iy]);
        if (iy === 0) diag[n] += (sigma * area) / (yc[0] - yf[0]);
        if (nt > 1) { gT[n] = condT; diag[n] += condT; diag[id((it + 1) % nt, ir, iy)] += condT; }
        if (ir === ia && iy >= iy0) {
          const c = contactAt(contacts, yc[iy], it, nt);
          if (c >= 0) {
            const k = (sigma * dt * h) / Math.log(rc[ia] / a);
            surf.push({ n, c, k });
            diag[n] += k;
          }
        }
      }
    }
  }
  const lastT = nt - 1;
  const apply = (x, y) => {
    for (let n = 0; n < N; n++) y[n] = diag[n] * x[n];
    for (let n = 0; n < N; n++) {
      if (diag[n] === 0) continue;
      const xn = x[n];
      let acc = 0, c = gR[n];
      if (c) { acc += c * x[n + nt]; y[n + nt] -= c * xn; }
      c = gY[n];
      if (c) { acc += c * x[n + plane]; y[n + plane] -= c * xn; }
      c = gT[n];
      if (c) { const m = n % nt === lastT ? n - lastT : n + 1; acc += c * x[m]; y[m] -= c * xn; }
      y[n] -= acc;
    }
  };
  // Incomplete Cholesky with zero fill. The periodic azimuth link is left out of the preconditioner only.
  const dInv = new Float64Array(N);
  {
    const D = Float64Array.from(diag);
    for (let n = 0; n < N; n++) {
      if (diag[n] === 0) continue;
      dInv[n] = 1 / D[n];
      if (gR[n]) D[n + nt] -= gR[n] * gR[n] * dInv[n];
      if (gY[n]) D[n + plane] -= gY[n] * gY[n] * dInv[n];
      if (gT[n] && n % nt !== lastT) D[n + 1] -= gT[n] * gT[n] * dInv[n];
    }
  }
  const precond = (r, z) => {
    z.set(r);
    for (let n = 0; n < N; n++) {
      if (!dInv[n]) continue;
      const q = z[n] * dInv[n];
      if (gR[n]) z[n + nt] += gR[n] * q;
      if (gY[n]) z[n + plane] += gY[n] * q;
      if (gT[n] && n % nt !== lastT) z[n + 1] += gT[n] * q;
    }
    for (let n = N - 1; n >= 0; n--) {
      if (!dInv[n]) continue;
      let s = z[n];
      if (gR[n]) s += gR[n] * z[n + nt];
      if (gY[n]) s += gY[n] * z[n + plane];
      if (gT[n] && n % nt !== lastT) s += gT[n] * z[n + 1];
      z[n] = s * dInv[n];
    }
  };
  let maxIter = 0;
  const solve = (ci) => {
    const x = new Float64Array(N), r = new Float64Array(N), z = new Float64Array(N), q = new Float64Array(N);
    for (const s of surf) if (s.c === ci) r[s.n] += s.k;
    precond(r, z);
    const p = Float64Array.from(z);
    let rz = 0, b2 = 0;
    for (let n = 0; n < N; n++) { rz += r[n] * z[n]; b2 += r[n] * r[n]; }
    const tol = (opts.tol || 1e-8) ** 2 * b2;
    for (let k = 1; k <= 2000; k++) {
      apply(p, q);
      let pq = 0;
      for (let n = 0; n < N; n++) pq += p[n] * q[n];
      const al = rz / pq;
      let r2 = 0;
      for (let n = 0; n < N; n++) { x[n] += al * p[n]; r[n] -= al * q[n]; r2 += r[n] * r[n]; }
      if (k > maxIter) maxIter = k;
      if (r2 < tol) break;
      precond(r, z);
      let rzN = 0;
      for (let n = 0; n < N; n++) rzN += r[n] * z[n];
      const be = rzN / rz;
      rz = rzN;
      for (let n = 0; n < N; n++) p[n] = z[n] + be * p[n];
    }
    return x;
  };

  const basis = [];
  contacts.forEach((c, i) => {
    if (c.seg > 0) {
      // Segments b and c are segment a turned by 120 and 240 degrees.
      const src = basis[i - c.seg], out = new Float64Array(N), sh = (nt / 3) * c.seg;
      for (let n = 0; n < N; n += nt) for (let it = 0; it < nt; it++) out[n + ((it + sh) % nt)] = src[n + it];
      basis.push(out);
    } else basis.push(solve(i));
  });
  // Conductance matrix: current (A) leaving contact j when contact i sits at 1 V.
  const nc = contacts.length;
  const cond = Array.from({ length: nc }, () => new Float64Array(nc));
  for (const s of surf) for (let i = 0; i < nc; i++) cond[s.c][i] += s.k * ((s.c === i ? 1 : 0) - basis[i][s.n]);
  return { ...g, contacts, basis, cond, iterations: maxIter, unknowns: N };
}

function solveDense(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((row, i) => row[n] / row[i]);
}

/**
 * Contact potentials (V) for a stimulation setting. Cathodes share the current equally and so do anodes;
 * with no anode the current returns through the distant case. Idle contacts carry no net current and float.
 */
export function contactPotentials(field, stim) {
  const { contacts, cond } = field;
  const I = new Float64Array(contacts.length);
  const cat = contacts.filter((c) => stim.cathodes.includes(c.id));
  const an = contacts.filter((c) => (stim.anodes || []).includes(c.id));
  contacts.forEach((c, i) => {
    if (cat.includes(c)) I[i] -= (stim.mA * 1e-3) / cat.length;
    else if (an.includes(c)) I[i] += (stim.mA * 1e-3) / an.length;
  });
  const scale = SIGMA_DEFAULT / (stim.sigma || SIGMA_DEFAULT);
  return solveDense(cond, I).map((v) => v * scale);
}

/** Potential on the solver grid for one setting. */
export function composePotential(field, stim) {
  const V = contactPotentials(field, stim);
  const phi = new Float64Array(field.unknowns);
  V.forEach((v, i) => { const b = field.basis[i]; for (let n = 0; n < phi.length; n++) phi[n] += v * b[n]; });
  return phi;
}

/** Tissue-only impedance (ohm) of one contact against the distant return. */
export function modelImpedance(field, contactId, sigma = SIGMA_DEFAULT) {
  const V = contactPotentials(field, { cathodes: [contactId], mA: 1, sigma });
  return -V[field.contacts.findIndex((c) => c.id === contactId)] / 1e-3;
}

/** Cubic interpolator over the cylindrical grid. Stencils never reach into the shaft. */
export function makeSampler(field) {
  const { nt, nr, ny, rc, yc, ia, iy0, a, dt } = field;
  const plane = nt * nr;
  const wr = new Float64Array(4), wy = new Float64Array(4), wt = new Float64Array(4);
  const find = (arr, v) => { let lo = 0, hi = arr.length - 1; while (hi - lo > 1) { const m = (lo + hi) >> 1; if (arr[m] > v) hi = m; else lo = m; } return lo; };
  const lag = (arr, s, v, w) => {
    for (let i = 0; i < 4; i++) {
      let p = 1;
      for (let j = 0; j < 4; j++) if (j !== i) p *= (v - arr[s + j]) / (arr[s + i] - arr[s + j]);
      w[i] = p;
    }
  };
  const st = { r: 0, y: 0, t: [0, 0, 0, 0] };
  const locate = (x, y, z) => {
    let r = Math.hypot(x, z);
    if (r < a && y >= 0) r = a;
    let sr = find(rc, r) - 1, sy = find(yc, y) - 1;
    sr = Math.max(r >= a ? ia : 0, Math.min(nr - 4, sr));
    sy = Math.max(0, Math.min(ny - 4, sy));
    if (r < a) sy = Math.min(sy, iy0 - 4);
    lag(rc, sr, r, wr); lag(yc, sy, y, wy);
    st.r = sr; st.y = sy;
    if (nt > 1) {
      let u = Math.atan2(x, z) / dt;
      const f = Math.floor(u); u -= f;
      wt[0] = (-u * (u - 1) * (u - 2)) / 6; wt[1] = ((u + 1) * (u - 1) * (u - 2)) / 2;
      wt[2] = (-(u + 1) * u * (u - 2)) / 2; wt[3] = ((u + 1) * u * (u - 1)) / 6;
      for (let k = 0; k < 4; k++) st.t[k] = (((f - 1 + k) % nt) + nt) % nt;
    }
  };
  return (phi, x, y, z) => {
    locate(x, y, z);
    let s = 0;
    for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) {
      const n = (st.y + j) * plane + (st.r + i) * nt, w = wy[j] * wr[i];
      if (nt === 1) s += w * phi[n];
      else s += w * (wt[0] * phi[n + st.t[0]] + wt[1] * phi[n + st.t[1]] + wt[2] * phi[n + st.t[2]] + wt[3] * phi[n + st.t[3]]);
    }
    return s;
  };
}

// ---------------------------------------------------------------------------------------------------------
// Regular grid in the lead frame, shared by every method
// ---------------------------------------------------------------------------------------------------------

export function makeBox(spec, h = 0.4, pad = 10) {
  const top = spec.tipOffset + (spec.levels.length - 1) * spec.spacing;
  const n = 2 * Math.ceil(pad / h) + 1;
  const ny = Math.ceil((top + 2 * pad) / h) + 1;
  return { h, nx: n, ny, nz: n, ox: -((n - 1) / 2) * h, oy: -pad, oz: -((n - 1) / 2) * h, a: spec.radius };
}

/**
 * Field strength ("E", V/mm) or peak activating function ("AF", V/mm^2) on the box at 1 mA. Both scale with
 * current, so one map serves every amplitude. The activating function is the second derivative of the potential
 * along a tangential axon, and the map holds its largest value anywhere on that axon (AF-Max of Duffley 2019).
 */
export function unitMap(field, box, kind, stim) {
  const { nx, ny, nz, h, ox, oy, oz } = box;
  const phi = composePotential(field, { cathodes: stim.cathodes, anodes: stim.anodes, sigma: stim.sigma, mA: 1 });
  const sample = makeSampler(field);
  const e = kind === "E" ? 0.1 : 0.4; // 0.4 mm is close to the internode length of a 3.5 um fiber
  const half = 10, line = new Float64Array(2 * half + 1);
  const value = (x, y, z) => {
    // Points in the shaft take the value beside it, so contours close across the lead.
    let r = Math.hypot(x, z);
    let ux = r > 1e-6 ? x / r : 0, uz = r > 1e-6 ? z / r : 1;
    const rMin = field.a + 0.15;
    if (y > -0.15 && r < rMin) r = rMin;
    x = r * ux; z = r * uz;
    if (kind === "E") {
      const a = sample(phi, x + e, y, z) - sample(phi, x - e, y, z);
      const b = sample(phi, x, y + e, z) - sample(phi, x, y - e, z);
      const c = sample(phi, x, y, z + e) - sample(phi, x, y, z - e);
      return Math.sqrt(a * a + b * b + c * c) / (2 * e);
    }
    let best = 1e-9;
    for (let i = -half; i <= half; i++) line[i + half] = sample(phi, x + i * e * uz, y, z - i * e * ux);
    for (let i = 1; i < 2 * half; i++) {
      const v = (line[i - 1] - 2 * line[i] + line[i + 1]) / (e * e);
      if (v > best) best = v;
    }
    return best;
  };
  const out = new Float32Array(nx * ny * nz);
  if (field.nt === 1) {
    // Rotationally symmetric lead: evaluate one radial profile per height.
    const dr = h / 4, nr = Math.ceil((Math.hypot(ox, oz) + h) / dr) + 1, prof = new Float64Array(nr);
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nr; i++) prof[i] = value(0, oy + j * h, i * dr);
      for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
        const f = Math.hypot(ox + i * h, oz + k * h) / dr, q = f | 0, u = f - q;
        out[(k * ny + j) * nx + i] = (1 - u) * prof[q] + u * prof[q + 1];
      }
    }
    return out;
  }
  let o = 0;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) out[o++] = value(ox + i * h, oy + j * h, oz + k * h);
  return out;
}

/** ln(map * mA / threshold): positive where the threshold is exceeded. */
export function thresholdScalar(map, mA, threshold) {
  const out = new Float32Array(map.length), k = mA / threshold;
  for (let i = 0; i < out.length; i++) out[i] = Math.log(Math.max(1e-9, map[i] * k));
  return out;
}

/** Distance inside a union of spheres (mm), positive inside. */
export function sphereScalar(box, spheres) {
  const { nx, ny, nz, h, ox, oy, oz } = box;
  const out = new Float32Array(nx * ny * nz).fill(-99);
  for (const s of spheres) {
    if (!(s.r > 0)) continue;
    let o = 0;
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++, o++) {
      const d = s.r - Math.hypot(ox + i * h - s.c[0], oy + j * h - s.c[1], oz + k * h - s.c[2]);
      if (d > out[o]) out[o] = d;
    }
  }
  return out;
}

/** Trilinear lookup of a box scalar at lead-frame coordinates; -99 outside the box. */
export function sampleBox(box, s, x, y, z) {
  const { nx, ny, nz, h, ox, oy, oz } = box;
  const fx = (x - ox) / h, fy = (y - oy) / h, fz = (z - oz) / h;
  if (!(fx >= 0 && fy >= 0 && fz >= 0 && fx < nx - 1 && fy < ny - 1 && fz < nz - 1)) return -99;
  const i = fx | 0, j = fy | 0, k = fz | 0, u = fx - i, v = fy - j, w = fz - k;
  const o = (k * ny + j) * nx + i, p = o + nx, q = o + nx * ny, t = q + nx;
  return (1 - w) * ((1 - v) * ((1 - u) * s[o] + u * s[o + 1]) + v * ((1 - u) * s[p] + u * s[p + 1])) +
    w * ((1 - v) * ((1 - u) * s[q] + u * s[q + 1]) + v * ((1 - u) * s[t] + u * s[t + 1]));
}

// ---------------------------------------------------------------------------------------------------------
// Axon cable model
// ---------------------------------------------------------------------------------------------------------

// Astrom 2015 cites a linear node/internode diameter relation (Rydmark 1981) but prints no value for it.
// This ratio is the only number fitted here, on the 3.5 um row of Table 3; tools/vta_benchmark.mjs --validate checks
// the other rows.
export const NODE_DIAMETER_RATIO = 0.625;

const N_NODES = 21, N_COMP = 2 * N_NODES - 1;
const V_REST = -0.084;
const vtrap = (x, y) => (Math.abs(x / y) < 1e-6 ? y : x / (1 - Math.exp(-x / y)));

/** Voltage-dependent gate tables: rate constants at 37 C on a 0.1 mV grid. */
const GATES = (() => {
  const n = 4001, v0 = -0.2, dv = 1e-4;
  const t = {};
  for (const k of ["am", "bm", "ah", "bh", "an", "bn", "as", "bs", "ghk"]) t[k] = new Float64Array(n);
  const F_RT = 96485 / (8.314 * 310.15), F = 96485;
  for (let i = 0; i < n; i++) {
    const v = v0 + i * dv;
    t.am[i] = 6.81e6 * vtrap(v + 0.0184, 0.0103);
    t.bm[i] = 3.15e5 * vtrap(-0.0227 - v, 0.00916);
    t.ah[i] = 2.17e5 * vtrap(-0.111 - v, 0.011);
    t.bh[i] = 1.48e4 / (1 + Math.exp((-0.0288 - v) / 0.0134));
    t.an[i] = 5.46e4 * vtrap(v + 0.0932, 0.0011);
    t.bn[i] = 9.71e4 * vtrap(-0.076 - v, 0.0105);
    t.as[i] = 8.34e3 * vtrap(v + 0.0125, 0.0236);
    t.bs[i] = 5.05e3 * vtrap(-0.0801 - v, 0.0218);
    // Goldman-Hodgkin-Katz sodium current per unit m^3 h (A/m^2); concentrations in mol/m^3
    const u = v * F_RT, e = Math.exp(u);
    const g = Math.abs(u) < 1e-6 ? 1 : u / (e - 1);
    t.ghk[i] = 7.04e-5 * F * g * (20 * e - 154);
  }
  return { ...t, v0, dv, n };
})();

export function axonGeometry(diamUm, nodeRatio = NODE_DIAMETER_RATIO) {
  const gRatio = 0.74 * (1 - Math.exp(-diamUm / 1.15));
  const d = diamUm * gRatio;
  const L = 146 * Math.pow(d, 1.12); // um
  return { D: diamUm, d, dn: nodeRatio * d, L, gRatio };
}

export function makeAxon(diamUm, { dtUs = 5, nodeRatio = NODE_DIAMETER_RATIO } = {}) {
  const geo = axonGeometry(diamUm, nodeRatio);
  const um = 1e-6;
  const nodeArea = Math.PI * geo.dn * um * 1 * um;
  const nl = (geo.D * (1 - geo.gRatio)) / (2 * 0.024);
  const myArea = (Math.PI * geo.D * um * geo.L * um * (1 + geo.gRatio)) / (2 * nl);
  const gMy = myArea * 5, cMy = myArea * 0.0005;
  const cNode = nodeArea * 0.028;
  const gA = (Math.PI * (geo.d * um) ** 2) / (2 * geo.L * um * 0.4);
  const dt = dtUs * 1e-6;
  const G = GATES;
  // Resting gate values, and the constant current that holds the node at rest
  const i0 = Math.round((V_REST - G.v0) / G.dv);
  const inf = (al, be) => al[i0] / (al[i0] + be[i0]);
  const m0 = inf(G.am, G.bm), h0 = inf(G.ah, G.bh), n0 = inf(G.an, G.bn), s0 = inf(G.as, G.bs);
  const iHold = m0 ** 3 * h0 * G.ghk[i0];
  const m = new Float64Array(N_NODES), h = new Float64Array(N_NODES), nn = new Float64Array(N_NODES), s = new Float64Array(N_NODES);
  const V = new Float64Array(N_COMP), cp = new Float64Array(N_COMP), dp = new Float64Array(N_COMP);
  const drive = new Float64Array(N_COMP);
  // Exact gate update over dt, tabulated
  const tab = (al, be) => {
    const x = new Float64Array(G.n), k = new Float64Array(G.n);
    for (let i = 0; i < G.n; i++) { const r = al[i] + be[i]; x[i] = al[i] / r; k[i] = Math.exp(-dt * r); }
    return [x, k];
  };
  const [mi, mk] = tab(G.am, G.bm), [hi, hk] = tab(G.ah, G.bh), [ni, nk] = tab(G.an, G.bn), [si, sk] = tab(G.as, G.bs);
  const detA = 2 * 2, detB = 2 * (N_NODES - 3);

  /** True when the pulse launches an action potential that reaches the second node from either end. */
  const fires = (ve, pwUs) => {
    for (let i = 0; i < N_COMP; i++) {
      drive[i] = gA * ((i > 0 ? ve[i - 1] - ve[i] : 0) + (i < N_COMP - 1 ? ve[i + 1] - ve[i] : 0));
      V[i] = V_REST;
    }
    m.fill(m0); h.fill(h0); nn.fill(n0); s.fill(s0);
    const pw = pwUs * 1e-6, tEnd = pw + 1.4e-3;
    const steps = Math.ceil(tEnd / dt);
    for (let k = 0; k < steps; k++) {
      const t0 = k * dt, t1 = t0 + dt;
      // Charge-balanced pulse: cathodic phase, 0.4 ms gap, 10x longer phase at a tenth of the amplitude.
      const on = Math.max(0, Math.min(t1, pw) - t0) / dt;
      const back = Math.max(0, t1 - Math.max(t0, pw + 0.4e-3)) / dt;
      const amp = on - 0.1 * back;
      let peak = -1;
      for (let i = 0; i < N_COMP; i++) {
        let b, rhs;
        if (i & 1) {
          b = cMy / dt + gMy;
          rhs = (cMy / dt) * V[i] + gMy * V_REST;
        } else {
          const q = i >> 1;
          let f = (V[i] - G.v0) / G.dv;
          f = f < 0 ? 0 : f > G.n - 2 ? G.n - 2 : f;
          const j = f | 0, u = f - j;
          const lut = (T) => T[j] + u * (T[j + 1] - T[j]);
          const mI = lut(mi), hI = lut(hi), nI = lut(ni), sI = lut(si);
          m[q] = mI + (m[q] - mI) * lut(mk);
          h[q] = hI + (h[q] - hI) * lut(hk);
          nn[q] = nI + (nn[q] - nI) * lut(nk);
          s[q] = sI + (s[q] - sI) * lut(sk);
          const na = m[q] ** 3 * h[q];
          const iNa = na * lut(G.ghk);
          const dNa = (na * (G.ghk[j + 1] - G.ghk[j])) / G.dv;
          const gK = 300 * nn[q] ** 4 + 600 * s[q] + 400;
          const gLin = Math.max(0, dNa);
          b = cNode / dt + nodeArea * (gK + gLin);
          rhs = (cNode / dt) * V[i] + nodeArea * (gK * V_REST + gLin * V[i] - iNa + iHold);
        }
        const left = i > 0 ? gA : 0, right = i < N_COMP - 1 ? gA : 0;
        b += left + right;
        rhs += amp * drive[i];
        const w = i > 0 ? b - left * cp[i - 1] : b;
        cp[i] = right / w;
        dp[i] = (rhs + (i > 0 ? left * dp[i - 1] : 0)) / w;
      }
      V[N_COMP - 1] = dp[N_COMP - 1];
      for (let i = N_COMP - 2; i >= 0; i--) V[i] = dp[i] + cp[i] * V[i + 1];
      for (let i = 0; i < N_COMP; i += 2) if (V[i] > peak) peak = V[i];
      if (V[detA] > -0.02 || V[detB] > -0.02) return true;
      if (t0 > pw + 0.1e-3 && peak < -0.065) return false;
    }
    return false;
  };
  return { geo, fires, nComp: N_COMP };
}

/**
 * Axon-model VTA: for each height and azimuth, the farthest radius at which a tangential axon fires.
 * This is the placement used by Astrom 2015 and Duffley 2019.
 */
export function axonBoundary(field, stim, opts = {}) {
  const { dyMm = 0.5, nTheta = 12, padMm = 10, rMax = 10, tolMm = 0.03, onProgress = null } = opts;
  const phi = composePotential(field, stim);
  const sample = makeSampler(field);
  const axon = opts.axon || makeAxon(stim.diamUm);
  const nt = field.nt === 1 ? 1 : nTheta;
  const spec = field.spec;
  const y0 = -padMm, top = spec.tipOffset + (spec.levels.length - 1) * spec.spacing + padMm;
  const ny = Math.round((top - y0) / dyMm) + 1;
  const half = (axon.geo.L * 1e-3) / 2, mid = (axon.nComp - 1) / 2;
  const ve = new Float64Array(axon.nComp);
  let runs = 0;
  const test = (r, y, st, ct) => {
    for (let i = 0; i < axon.nComp; i++) {
      const s = (i - mid) * half;
      ve[i] = sample(phi, r * st + s * ct, y, r * ct - s * st);
    }
    runs++;
    return axon.fires(ve, stim.pwUs);
  };
  const R = new Float32Array(nt * ny);
  for (let it = 0; it < nt; it++) {
    const th = (2 * Math.PI * it) / nt, st = Math.sin(th), ct = Math.cos(th);
    for (let j = 0; j < ny; j++) {
      const y = y0 + j * dyMm;
      const rMin = y >= -0.05 ? field.a + 0.1 : 0.1;
      // Search from outside inward: right next to a strong cathode axons can be blocked, and those
      // non-firing sites sit inside the activated region.
      let lo = rMax, hi = rMax;
      while (lo > rMin && !test(lo, y, st, ct)) { hi = lo; lo -= 0.5; }
      if (lo <= rMin) {
        lo = rMin;
        if (!test(lo, y, st, ct)) continue;
      }
      while (hi - lo > tolMm) { const c = 0.5 * (lo + hi); if (test(c, y, st, ct)) lo = c; else hi = c; }
      R[it * ny + j] = 0.5 * (lo + hi);
    }
    if (onProgress) onProgress((it + 1) / nt);
  }
  return { R, nt, ny, y0, dyMm, runs };
}

/** Reference VTA as a box scalar: boundary radius minus radius (mm). */
export function boundaryScalar(box, bd) {
  const { nx, ny, nz, h, ox, oy, oz } = box;
  const out = new Float32Array(nx * ny * nz);
  const at = (it, j) => (j < 0 || j >= bd.ny ? 0 : bd.R[it * bd.ny + j]);
  let o = 0;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const x = ox + i * h, z = oz + k * h;
    const fy = (oy + j * h - bd.y0) / bd.dyMm, j0 = Math.floor(fy), v = fy - j0;
    let rb;
    const row = (it) => (1 - v) * at(it, j0) + v * at(it, j0 + 1);
    if (bd.nt === 1) rb = row(0);
    else {
      let f = (Math.atan2(x, z) / (2 * Math.PI)) * bd.nt;
      if (f < 0) f += bd.nt;
      const t0 = Math.floor(f), u = f - t0, w = (t) => row(((t % bd.nt) + bd.nt) % bd.nt);
      const p0 = w(t0 - 1), p1 = w(t0), p2 = w(t0 + 1), p3 = w(t0 + 2);
      rb = Math.max(0, p1 + 0.5 * u * (p2 - p0 + u * (2 * p0 - 5 * p1 + 4 * p2 - p3 + u * (3 * (p1 - p2) + p3 - p0))));
    }
    out[o++] = rb > 0.02 ? rb - Math.hypot(x, z) : -99;
  }
  return out;
}

// ---------------------------------------------------------------------------------------------------------
// Comparing two VTAs
// ---------------------------------------------------------------------------------------------------------

/** Tissue volume (mm^3, shaft excluded) and whether the VTA runs into the edge of the box. */
export function vtaVolume(box, s) {
  const c = compareVta(box, s, s);
  return { volume: c.volume, clipped: c.clipped };
}

/** Overlap and volume error of VTA `s` against reference `ref`, counted on half-size voxels outside the shaft. */
export function compareVta(box, s, ref) {
  const { nx, ny, nz, h, ox, oy, oz, a } = box;
  let A = 0, B = 0, AB = 0, clipped = false;
  const sub = [0.25, 0.75];
  for (let k = 0; k < nz - 1; k++) for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
    const o = (k * ny + j) * nx + i;
    const idx = [o, o + 1, o + nx, o + nx + 1, o + nx * ny, o + nx * ny + 1, o + nx * ny + nx, o + nx * ny + nx + 1];
    let any = false;
    for (const q of idx) if (s[q] > 0 || ref[q] > 0) { any = true; break; }
    if (!any) continue;
    if (i === 0 || j === 0 || k === 0 || i === nx - 2 || j === ny - 2 || k === nz - 2) clipped = true;
    for (const w of sub) for (const v of sub) for (const u of sub) {
      const x = ox + (i + u) * h, y = oy + (j + v) * h, z = oz + (k + w) * h;
      if (y > 0 && x * x + z * z < a * a) continue;
      const p = sampleBox(box, s, x, y, z) > 0, q = sampleBox(box, ref, x, y, z) > 0;
      if (p) A++;
      if (q) B++;
      if (p && q) AB++;
    }
  }
  const dv = (h / 2) ** 3;
  return {
    volume: A * dv, refVolume: B * dv,
    dice: A + B > 0 ? (2 * AB) / (A + B) : 1,
    volErrPct: B > 0 ? (100 * (A - B)) / B : null,
    missedMm3: (B - AB) * dv, extraMm3: (A - AB) * dv, clipped,
  };
}

// ---------------------------------------------------------------------------------------------------------
// Methods
// ---------------------------------------------------------------------------------------------------------

// Thresholds on the peak activating function along a tangential axon (V/mm^2). Duffley et al. 2019 (doi:10.1088/
// 1741-2552/ab3c95) found it the best match to axon models for bipolar settings, but print no thresholds in the
// article, so these were calibrated here: median value at the axon-model boundary, Medtronic 3389, contact C1 alone,
// 1-5 mA (tools/vta_benchmark.mjs --calibrate). That setting is excluded from the benchmark.
// Rows are fiber diameters and columns pulse widths, as in ASTROM_TABLE3.
export const AF_THRESHOLDS = [
  [0.329, 0.175, 0.126, 0.103],
  [0.198, 0.103, 0.073, 0.059],
  [0.135, 0.069, 0.049, 0.039],
  [0.099, 0.050, 0.035, 0.028],
  [0.077, 0.039, 0.027, 0.021],
  [0.062, 0.031, 0.021, 0.017],
  [0.051, 0.025, 0.018, 0.014],
];

export function afThreshold(pwUs, diamUm, table = AF_THRESHOLDS) {
  const { pwUs: P, diamUm: D } = ASTROM_TABLE3;
  const pw = Math.min(P[P.length - 1], Math.max(P[0], pwUs)), d = Math.min(D[D.length - 1], Math.max(D[0], diamUm));
  const i = bracket(D, d), j = bracket(P, pw);
  const u = Math.log(d / D[i]) / Math.log(D[i + 1] / D[i]), v = Math.log(pw / P[j]) / Math.log(P[j + 1] / P[j]);
  const L = (a, b) => Math.log(table[a][b]);
  return Math.exp((1 - u) * ((1 - v) * L(i, j) + v * L(i, j + 1)) + u * ((1 - v) * L(i + 1, j) + v * L(i + 1, j + 1)));
}

export const VTA_METHODS = [
  { id: "efield_pw", label: "Matched E-field" },
  { id: "af_max", label: "Activating function" },
  { id: "efield_fixed", label: "E-field 0.2 V/mm" },
  { id: "dembek", label: "Dembek sphere" },
  { id: "maedler", label: "Mädler-Coenen" },
  { id: "kuncel", label: "Kuncel sphere" },
  { id: "original", label: "Manual radius" },
];

/** Radius the app has always used for a current when none is set by hand. */
export function radiusOriginal(mA) {
  return Math.round(Math.max(0.8, Math.min(6.0, 1.65 * Math.sqrt(Math.max(0.2, mA)))) * 10) / 10;
}

/**
 * Spheres (lead frame) for the closed-form methods. The published formulas describe one contact, so segments
 * that are on at the same level count as one contact at their mean position, with their summed current.
 */
export function methodSpheres(id, spec, stim) {
  const cat = leadContacts(spec).filter((c) => stim.cathodes.includes(c.id));
  const n = cat.length || 1;
  const dir = (c) => (c.seg < 0 ? [0, 0] : [Math.sin((2 * Math.PI * c.seg) / 3), Math.cos((2 * Math.PI * c.seg) / 3)]);
  if (id === "original") {
    const k = n === 1 ? 1 : Math.max(0.72, 1 / Math.pow(n, 0.22));
    return cat.map((c) => {
      const [dx, dz] = dir(c), r = (stim.manualRadius ?? radiusOriginal(stim.mA)) * (c.seg < 0 ? 1 : 0.82) * k;
      return { c: [dx * r * 0.42, c.yc, dz * r * 0.42], r };
    });
  }
  return [...new Set(cat.map((c) => c.level))].map((lvl) => {
    const on = cat.filter((c) => c.level === lvl), share = on.length / n;
    const m = on.reduce((s, c) => { const d = dir(c); return [s[0] + d[0] / on.length, s[1] + d[1] / on.length]; }, [0, 0]);
    // Levels sit at the same voltage and split the current, so a level's own impedance is the total over its share.
    const r = id === "dembek" ? radiusDembek(stim.mA * share, stim.pwUs)
      : id === "maedler" ? radiusMaedler(stim.volts, stim.ohm / share)
        : radiusKuncel(stim.volts);
    return { c: [m[0] * spec.radius, on[0].yc, m[1] * spec.radius], r };
  });
}

/** Method context for one lead: solved field, box, and a small cache of unit maps. */
export function makeContext(spec) {
  const field = solveLeadField(spec), box = makeBox(spec), maps = new Map();
  const unit = (kind, stim) => {
    const key = [kind, [...stim.cathodes].sort(), "/", [...(stim.anodes || [])].sort(), stim.sigma || SIGMA_DEFAULT].join(",");
    let m = maps.get(key);
    if (!m) {
      m = unitMap(field, box, kind, stim);
      if (maps.size > 11) maps.delete(maps.keys().next().value);
      maps.set(key, m);
    }
    return m;
  };
  return { spec, field, box, unit };
}

/** Box scalar (positive inside) for one method. */
export function methodScalar(id, ctx, stim) {
  if (id === "efield_pw") return thresholdScalar(ctx.unit("E", stim), stim.mA, eFieldThreshold(stim.pwUs, stim.diamUm));
  if (id === "efield_fixed") return thresholdScalar(ctx.unit("E", stim), stim.mA, 0.2);
  if (id === "af_max") return thresholdScalar(ctx.unit("AF", stim), stim.mA, afThreshold(stim.pwUs, stim.diamUm));
  return sphereScalar(ctx.box, methodSpheres(id, ctx.spec, stim));
}

/** Coarse class of a setting, used to look up benchmark results. */
export function settingClass(stim) {
  const seg = [...stim.cathodes, ...(stim.anodes || [])].some((c) => /[abc]$/.test(c));
  if ((stim.anodes || []).length) return seg ? "bipolar_seg" : "bipolar_ring";
  if (seg) return "mono_seg";
  return stim.cathodes.length > 1 ? "multi_ring" : "mono_ring";
}

/** Radius of the ball with the same volume. */
export const equivRadius = (vol) => Math.cbrt((3 * vol) / (4 * Math.PI));

// ---------------------------------------------------------------------------------------------------------
// Closed surface of a box scalar (naive surface nets), in lead-frame coordinates
// ---------------------------------------------------------------------------------------------------------

export function surfaceMesh(box, s) {
  const { nx, ny, nz, h, ox, oy, oz } = box;
  const vert = new Int32Array(nx * ny * nz).fill(-1);
  const pos = [], tri = [];
  const at = (i, j, k) => (k * ny + j) * nx + i;
  const corner = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
  const v = new Float64Array(8);
  const edges = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
  for (let k = 0; k < nz - 1; k++) for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
    let sum = 0;
    for (let c = 0; c < 8; c++) { v[c] = Math.max(-3, s[at(i + corner[c][0], j + corner[c][1], k + corner[c][2])]); if (v[c] > 0) sum++; }
    if (sum === 0 || sum === 8) continue;
    let x = 0, y = 0, z = 0, n = 0;
    for (const [p, q] of edges) {
      if ((v[p] > 0) === (v[q] > 0)) continue;
      const t = v[p] / (v[p] - v[q]), P = corner[p], Q = corner[q];
      x += P[0] + t * (Q[0] - P[0]); y += P[1] + t * (Q[1] - P[1]); z += P[2] + t * (Q[2] - P[2]); n++;
    }
    if (!n) continue;
    vert[at(i, j, k)] = pos.length / 3;
    pos.push(ox + (i + x / n) * h, oy + (j + y / n) * h, oz + (k + z / n) * h);
  }
  const quad = (a, b, c, d, flip) => {
    if (a < 0 || b < 0 || c < 0 || d < 0) return;
    if (flip) tri.push(a, c, b, a, d, c); else tri.push(a, b, c, a, c, d);
  };
  for (let k = 1; k < nz - 1; k++) for (let j = 1; j < ny - 1; j++) for (let i = 1; i < nx - 1; i++) {
    const p = s[at(i, j, k)] > 0;
    if (p !== s[at(i + 1, j, k)] > 0) quad(vert[at(i, j - 1, k - 1)], vert[at(i, j, k - 1)], vert[at(i, j, k)], vert[at(i, j - 1, k)], !p);
    if (p !== s[at(i, j + 1, k)] > 0) quad(vert[at(i - 1, j, k - 1)], vert[at(i - 1, j, k)], vert[at(i, j, k)], vert[at(i, j, k - 1)], !p);
    if (p !== s[at(i, j, k + 1)] > 0) quad(vert[at(i - 1, j - 1, k)], vert[at(i, j - 1, k)], vert[at(i, j, k)], vert[at(i - 1, j, k)], !p);
  }
  return { positions: new Float32Array(pos), indices: new Uint32Array(tri) };
}
