// Volume of tissue activated (VTA) for DBS leads. The field solver, maps, axon model, comparisons and surfaces run in
// Rust (rust-engine/src/vta.rs); this file holds the published formulas and passes arrays across. No DOM and no
// three.js: it runs in a page, a worker or Node. Await initVta() before calling anything that computes.
//
// Everything works in the lead's own frame: Y runs up the shaft from the tip, X and Z are radial, and the
// azimuth is atan2(x, z), so segment "a" faces +Z exactly as getLeadContacts() draws it. Lengths are mm,
// potentials V, fields V/mm, currents mA.
//
// Field: finite-volume solution of div(sigma grad phi) = 0 around the lead on a cylindrical grid. The shaft
// insulates, each contact is an equipotential, and idle contacts float. Tissue is homogeneous.
// Reference: a multi-compartment cable model of a myelinated axon (Astrom et al. 2015, IEEE TBME 62:664-672,
// doi:10.1109/TBME.2014.2363494) placed in that field. The error of every other method is measured against it.

import { initRustWasm } from "./wasm/fixelead_wasm.js";

let ex = null;
export async function initVta() { ex = await initRustWasm(); }

/** Copy arrays into the engine for the length of one call. */
function withArrays(arrays, fn) {
  const at = arrays.map((a) => {
    const p = ex.wasm_alloc(a.byteLength);
    new a.constructor(ex.memory.buffer, p, a.length).set(a);
    return p;
  });
  try { return fn(...at); } finally { at.forEach((p, i) => ex.wasm_free(p, arrays[i].byteLength)); }
}
const outF32 = () => new Float32Array(ex.memory.buffer, ex.vta_out_f32(), ex.vta_out_f32_len()).slice();
const outU32 = () => new Uint32Array(ex.memory.buffer, ex.vta_out_u32(), ex.vta_out_u32_len()).slice();
const useBox = (b) => ex.vta_box(b.nx, b.ny, b.nz, b.h, b.ox, b.oy, b.oz, b.a);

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

/**
 * Solve the field once per contact (that contact at 1 V, the rest at 0 V). Any stimulation setting is then a
 * weighted sum of these solutions, so changing amplitude or contacts needs no new solve. The solutions stay in the
 * engine: call freeField() when the lead is no longer needed.
 */
export function solveLeadField(spec, { nTheta = 24, tol = 1e-8 } = {}) {
  const segMask = spec.levels.reduce((m, k, i) => m | (k === "ring" ? 0 : 1 << i), 0);
  const id = ex.vta_field_new(spec.radius, spec.contactLen, spec.spacing, spec.tipOffset, spec.levels.length, segMask, nTheta, tol);
  const contacts = leadContacts(spec), nc = contacts.length;
  const flat = new Float64Array(ex.memory.buffer, ex.vta_field_cond(id), nc * nc);
  const cond = contacts.map((_, j) => flat.slice(j * nc, (j + 1) * nc));
  return { id, spec, a: spec.radius, nt: ex.vta_field_nt(id), contacts, cond, iterations: ex.vta_field_iterations(id), unknowns: ex.vta_field_unknowns(id) };
}

export function freeField(field) { ex.vta_field_free(field.id); }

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

/** Run `fn` with the potential of one setting, which stays in the engine. */
export function withPotential(field, stim, fn) {
  const id = withArrays([Float64Array.from(contactPotentials(field, stim))], (p) => ex.vta_phi_new(field.id, p, field.contacts.length));
  try { return fn(id); } finally { ex.vta_phi_free(id); }
}

/** Potential (V) at points given as x, y, z triples. Fastest when points at the same height follow each other. */
export function samplePotential(field, phi, xyz) {
  const n = xyz.length / 3;
  return withArrays([xyz, new Float64Array(n)], (p, q) => {
    ex.vta_sample(field.id, phi, p, n, q);
    return new Float64Array(ex.memory.buffer, q, n).slice();
  });
}

/** Tissue-only impedance (ohm) of one contact against the distant return. */
export function modelImpedance(field, contactId, sigma = SIGMA_DEFAULT) {
  const V = contactPotentials(field, { cathodes: [contactId], mA: 1, sigma });
  return -V[field.contacts.findIndex((c) => c.id === contactId)] / 1e-3;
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
  return withPotential(field, { cathodes: stim.cathodes, anodes: stim.anodes, sigma: stim.sigma, mA: 1 }, (phi) => {
    useBox(box);
    ex.vta_unit_map(field.id, phi, kind === "E" ? 0 : 1);
    return outF32();
  });
}

/** ln(map * mA / threshold): positive where the threshold is exceeded. */
export function thresholdScalar(map, mA, threshold) {
  return withArrays([map], (p) => { ex.vta_threshold(p, map.length, mA / threshold); return outF32(); });
}

/** Distance inside a union of spheres (mm), positive inside. */
export function sphereScalar(box, spheres) {
  useBox(box);
  return withArrays([Float64Array.from(spheres.flatMap((s) => [...s.c, s.r || 0]))], (p) => { ex.vta_spheres(p, spheres.length); return outF32(); });
}

// ---------------------------------------------------------------------------------------------------------
// Axon cable model
// ---------------------------------------------------------------------------------------------------------

// Astrom 2015 cites a linear node/internode diameter relation (Rydmark 1981) but prints no value for it.
// This ratio is the only number fitted here, on the 3.5 um row of Table 3; tools/vta_benchmark.mjs --validate checks
// the other rows.
export const NODE_DIAMETER_RATIO = 0.625;

const N_COMP = 41; // 21 nodes and the 20 internodes between them

export function axonGeometry(diamUm, nodeRatio = NODE_DIAMETER_RATIO) {
  const gRatio = 0.74 * (1 - Math.exp(-diamUm / 1.15));
  const d = diamUm * gRatio;
  const L = 146 * Math.pow(d, 1.12); // um
  return { D: diamUm, d, dn: nodeRatio * d, L, gRatio };
}

export function makeAxon(diamUm, { dtUs = 5, nodeRatio = NODE_DIAMETER_RATIO } = {}) {
  const id = ex.vta_axon_new(diamUm, dtUs, nodeRatio);
  return {
    id, geo: axonGeometry(diamUm, nodeRatio), nComp: N_COMP,
    /** True when the pulse launches an action potential that reaches the second node from either end. */
    fires: (ve, pwUs) => withArrays([ve], (p) => ex.vta_axon_fires(id, p, pwUs) === 1),
    free: () => ex.vta_axon_free(id),
  };
}

/**
 * Axon-model VTA: for each height and azimuth, the farthest radius at which a tangential axon fires.
 * This is the placement used by Astrom 2015 and Duffley 2019.
 */
export function axonBoundary(field, stim, opts = {}) {
  const { dyMm = 0.5, nTheta = 12, padMm = 10, rMax = 10, tolMm = 0.03, onProgress = null } = opts;
  const axon = opts.axon || makeAxon(stim.diamUm);
  const nt = field.nt === 1 ? 1 : nTheta;
  try {
    return withPotential(field, stim, (phi) => {
      const rows = [];
      let runs = 0;
      for (let it = 0; it < nt; it++) {
        ex.vta_axon_boundary(field.id, phi, axon.id, stim.pwUs, dyMm, nTheta, padMm, rMax, tolMm, it);
        rows.push(outF32());
        runs += ex.vta_axon_runs();
        if (onProgress) onProgress((it + 1) / nt);
      }
      const ny = rows[0].length, R = new Float32Array(nt * ny);
      rows.forEach((r, it) => R.set(r, it * ny));
      return { R, nt, ny, y0: -padMm, dyMm, runs };
    });
  } finally {
    if (!opts.axon) axon.free();
  }
}

/** Reference VTA as a box scalar: boundary radius minus radius (mm). */
export function boundaryScalar(box, bd) {
  useBox(box);
  return withArrays([bd.R], (p) => { ex.vta_boundary_scalar(p, bd.R.length, bd.nt, bd.y0, bd.dyMm); return outF32(); });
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
  useBox(box);
  const clipped = withArrays(s === ref ? [s] : [s, ref], (p, q = p) => ex.vta_compare(p, q) === 1);
  const [A, B, AB] = outU32(), dv = (box.h / 2) ** 3;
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
  return { spec, field, box, unit, free: () => freeField(field) };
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
  useBox(box);
  return withArrays([s], (p) => { ex.vta_surface(p); return { positions: outF32(), indices: outU32() }; });
}

// ---------------------------------------------------------------------------------------------------------
// Overlap of placed VTAs with atlas points and streamlines
// ---------------------------------------------------------------------------------------------------------

const SLOTS = 16;
let slot = 0;

/**
 * Hand a VTA to the overlap tests. `axes` are the lead's x, y and z axes in MNI space, one after the other. The engine
 * keeps the latest 16 shapes, so use the result before placing more than that.
 */
export function placeShape(box, scalar, axes, tip, min, max) {
  useBox(box);
  const at = slot;
  slot = (slot + 1) % SLOTS;
  withArrays([scalar, Float64Array.of(...axes, ...tip, ...min, ...max)], (p, q) => ex.overlap_shape_set(at, p, q));
  return at;
}

/** Whether an MNI point lies inside a placed shape. */
export const shapeContains = (at, x, y, z) => ex.overlap_contains(at, x, y, z) === 1;

/** Keep atlas points (x, y, z triples) in the engine; returns the handle that overlapHits() takes. */
export const storePoints = (xyz) => withArrays([xyz], (p) => ex.overlap_points_new(p, xyz.length / 3));

/** Indices of the groups of `per` points that have a point inside any of the placed shapes. */
export function overlapHits(points, per, slots) {
  return ex.overlap_hits(points, per, slots.reduce((m, i) => m | (1 << i), 0)) ? outU32() : new Uint32Array(0);
}
