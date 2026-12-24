// Loads the Rust engine once and wraps its calls. Scans stay loaded in the engine between calls, so each one is
// copied from JavaScript only once.

let engine = null;
let loading = null;

export const METHOD_IDS = {
  rigid_6dof: 0,
  affine12: 0,
  ants_syn: 1,
  fireants: 2,
  elastix: 3,
  cerebnet: 4,
  unigradicon: 5,
  acapulco: 6,
};

export const ORIENT_METHOD_IDS = {
  diode_v3_rust: 0,
  template_ncc_rust: 1,
  diode_v2: 2,
  com: 3,
  gantry_forward_rust: 4,
};

export async function initRustWasm() {
  if (engine) return engine;
  loading ||= (async () => {
    const resp = await fetch(new URL("./fixelead_engine.wasm?v=29", import.meta.url));
    if (!resp.ok) throw new Error(`Failed to fetch Rust WASM engine (${resp.status})`);
    const { instance } = await WebAssembly.instantiate(await resp.arrayBuffer(), {});
    engine = instance.exports;
    return engine;
  })();
  try {
    return await loading;
  } catch (err) {
    loading = null;
    throw err;
  }
}

export function isRustWasmReady() {
  return Boolean(engine);
}

function ready() {
  if (!engine) throw new Error("The calculation engine is still loading. Try again in a moment.");
  return engine;
}

const f32 = (ptr, n) => new Float32Array(engine.memory.buffer, ptr, n);
const f64 = (ptr, n) => new Float64Array(engine.memory.buffer, ptr, n);
const outF32 = () => f32(engine.res_f32_ptr(), engine.res_f32_len()).slice();
const outF64 = () => f64(engine.res_f64_ptr(), engine.res_f64_len()).slice();
const round3 = (v) => Math.round(v * 1000) / 1000;

/** Calls `fn` with pointers to copies of the arrays (0 for a missing one), then frees them. */
function withArrays(arrays, fn) {
  const bufs = arrays.map((a) => {
    if (!a?.length) return null;
    const ptr = engine.wasm_alloc(a.byteLength);
    new a.constructor(engine.memory.buffer, ptr, a.length).set(a);
    return { ptr, bytes: a.byteLength };
  });
  try {
    return fn(...bufs.map((b) => b?.ptr ?? 0));
  } finally {
    for (const b of bufs) if (b) engine.wasm_free(b.ptr, b.bytes);
  }
}
const mat = (m) => Float64Array.from(m);

// Loaded scans, most recently used last: post-op, pre-op and template
const MAX_LOADED = 3;
const loaded = [];

function volumeHandle(vol) {
  const i = loaded.findIndex((v) => v.ref.deref() === vol);
  if (i >= 0) {
    const [hit] = loaded.splice(i, 1);
    loaded.push(hit);
    return hit.h;
  }
  if (loaded.length >= MAX_LOADED) engine.volume_free(loaded.shift().h);
  const h = withArrays([mat(vol.affine)], (a) =>
    engine.volume_new(...vol.shape, ...vol.spacing, a, vol.order === "C" ? 1 : 0, vol.p2, vol.p98, vol.min, vol.max));
  f32(engine.volume_data(h), vol.data.length).set(vol.data);
  if (vol.isTemplate) engine.volume_mark_template(h);
  loaded.push({ ref: new WeakRef(vol), h });
  return h;
}

/** Hands the warp field and manual nudge (either may be null) to the next engine call. */
function setWarp(warp, nudge = null) {
  engine.warp_set(warp?.N ?? 0, warp?.spacing ?? 1, ...(warp?.center ?? [0, 0, 0]));
  if (warp) [warp.dx, warp.dy, warp.dz].forEach((d, k) => f32(engine.warp_data(k), d.length).set(d));
  const n = nudge ?? {};
  engine.nudge_set(nudge ? 1 : 0, n.cx ?? 0, n.cy ?? 0, n.cz ?? 0, n.dx ?? 0, n.dy ?? 0, n.dz ?? 0, n.sigma ?? 12);
}

function readWarpField() {
  const N = engine.res_warp_n();
  if (!N) return null;
  const axis = (ptr) => f32(ptr, N ** 3).slice();
  return {
    dx: axis(engine.res_warp_dx_ptr()), dy: axis(engine.res_warp_dy_ptr()), dz: axis(engine.res_warp_dz_ptr()),
    N, center: [...f64(engine.res_warp_center_ptr(), 3)], spacing: engine.res_warp_spacing(),
  };
}

function registrationResult() {
  return {
    matrix: f64(engine.res_matrix_ptr(), 16).slice(),
    warpField: readWarpField(),
    nmiBefore: engine.res_nmi_before(),
    nmiAfter: engine.res_nmi_after(),
    maxDispMm: engine.res_max_disp_mm(),
    meanSubcortexDispMm: engine.res_mean_sub_disp_mm(),
    metricBefore: round3(engine.res_metric_before()),
    metricAfter: round3(engine.res_metric_after()),
    auxMetric: round3(engine.res_aux_metric()),
  };
}

/** Engine calls on a pair of scans that are slow enough to run in a worker. See `registration.js`. */
export const pairCalls = {
  /** Post-op scan to pre-op MRI. */
  coregister(post, mri, { brainShiftPass, isCT, method, gridN }) {
    engine.coregister_rust(
      volumeHandle(post), volumeHandle(mri), brainShiftPass ? 1 : 0, isCT ? 1 : 0, METHOD_IDS[method] ?? 0, gridN);
    return registrationResult();
  },
  /** Pre-op MRI to the template. */
  normalize(mri, template, { method, gridN, auxMov = null, auxFix = null }) {
    withArrays([auxMov, auxFix], (m, f) => engine.normalize_rust(
      volumeHandle(mri), volumeHandle(template), METHOD_IDS[method] ?? 0, gridN, m, auxMov?.length ?? 0, f, auxFix?.length ?? 0));
    return registrationResult();
  },
  /** Residual offset in mm of a registration: [whole brain, deep brain]. */
  residual(fixed, moving, { matrix, warpField, isCT = false }) {
    setWarp(warpField);
    withArrays([mat(matrix)], (m) => engine.residual_rust(volumeHandle(fixed), volumeHandle(moving), m, isCT ? 1 : 0));
    return [...outF64()];
  },
  /** Mutual information over the box `roi` = [x0, x1, y0, y1, z0, z1], without and with the warp. */
  warpGain(fixed, moving, { matrix, warpField, roi, stepMm, seed, keepBackground, isCT = false }) {
    return [null, warpField].map((w) => {
      setWarp(w);
      return withArrays([mat(matrix), mat(roi)], (m, r) => engine.nmi_rust(
        volumeHandle(fixed), volumeHandle(moving), m, r, stepMm, seed, keepBackground, isCT ? 1 : 0));
    });
  },
  /** Mutual information and correlation around the deep nuclei and cerebellum, to rank engines. */
  deepScores(fixed, moving, { matrix, warpField }) {
    const [, nmi] = pairCalls.warpGain(fixed, moving, {
      matrix, warpField, roi: [-44, 44, -72, 22, -46, 24], stepMm: 3.5, seed: 88, keepBackground: 0.25,
    });
    setWarp(warpField);
    const ncc = withArrays([mat(matrix)], (m) => engine.deep_ncc_rust(volumeHandle(fixed), volumeHandle(moving), m));
    return { nmi, ncc };
  },
  /** Both images on an N^3 grid scaled to 0..1, for the WebGPU and ONNX engines. */
  gridPair(fixed, moving, { matrix, N, center, spacing, isCT = false, lia = false }) {
    const call = lia ? engine.synthmorph_inputs : engine.roi_pair_rust;
    withArrays([mat(matrix)], (m) =>
      call(volumeHandle(fixed), volumeHandle(moving), m, N, ...center, spacing, isCT ? 1 : 0));
    const both = outF32();
    return { fixArr: both.slice(0, N ** 3), movArr: both.slice(N ** 3) };
  },
  /** Surfaces of `scan` in scene coordinates. `labels` is the labelled MRI; the skull leaves out what is inside it. */
  surfaces(scan, labels, { sceneToScan, sceneToLabels, parts }) {
    return parts.map(({ kind, mask = 0, threshold = 0, bounds, h, sigma }) => {
      withArrays([mat(sceneToScan), mat(sceneToLabels), mat(bounds)], (m, l, b) => engine.native_surface(
        volumeHandle(scan), m, { labels: 0, filled: 1, bone: 2 }[kind], mask, threshold, volumeHandle(labels), l, b, h, sigma));
      const out = outF32();
      const end = 1 + 3 * out[0];
      return { positions: out.slice(1, end), indices: new Uint32Array(out.buffer.slice(4 * end)) };
    });
  },
  /** Volumes in mm³ (patient, mapped template, shared) and center offset in mm for each label. */
  agreement(labels, template, { sceneToLabels, mniToScene, warpField, warpNudge, count }) {
    setWarp(warpField, warpNudge);
    withArrays([mat(sceneToLabels), mat(mniToScene)], (l, m) =>
      engine.native_agreement(volumeHandle(labels), volumeHandle(template), l, m, count));
    const r = outF64();
    return Array.from({ length: count }, (_, i) => ({ patient: r[4 * i], template: r[4 * i + 1], shared: r[4 * i + 2], offsetMm: r[4 * i + 3] }));
  },
};

/** Atlas points (xyz triples) taken through the warp and nudge, then `matrix`. */
export function mapPoints(points, matrix, warpField = null, warpNudge = null) {
  ready();
  setWarp(warpField, warpNudge);
  withArrays([points, mat(matrix)], (p, m) => engine.map_points(p, points.length / 3, m));
  return outF32();
}

/** Warp from SynthMorph's forward and swapped velocity fields. */
export function synthMorphWarp(forward, backward, N, spacing, center) {
  ready();
  withArrays([forward, backward], (f, b) => engine.synthmorph_warp(f, b, N, spacing, ...center));
  return {
    warpField: readWarpField(), maxDispMm: engine.res_max_disp_mm(), meanSubcortexDispMm: engine.res_mean_sub_disp_mm(),
  };
}

export function resampleSubcortex(vol, mniToVol, grid, warpNudge, isCT, warpField) {
  ready();
  const h = volumeHandle(vol);
  setWarp(warpField, warpNudge);
  const n = withArrays([mat(mniToVol)], (m) =>
    engine.resample_subcortex_rust(h, m, ...grid.shape, ...grid.spacing, ...grid.origin, isCT ? 1 : 0));
  return new Uint8Array(engine.memory.buffer, engine.res_resampled_ptr(), n).slice();
}

/** Finds the leads. `preVol` (with its matrix) is used for a post-op MRI only and may be null. */
export function reconstructLeads(postVol, preVol, mniToPost, mniToPre, { isCT, threshold, warpNudge, warpField, refineTip }) {
  ready();
  const post = volumeHandle(postVol);
  const pre = preVol && mniToPre ? volumeHandle(preVol) : 0xffffffff;
  setWarp(warpField, warpNudge);
  withArrays([mat(mniToPost), mat(mniToPre ?? mniToPost)], (a, b) =>
    engine.reconstruct_leads_rust(post, pre, a, b, isCT ? 1 : 0, threshold, refineTip ? 1 : 0));
  const r = outF64();
  const side = (o) => {
    if (!r[o]) return null;
    const fit = { tip: [...r.slice(o + 1, o + 4)], ringDeg: r[o + 4], arcDeg: r[o + 5], nVoxels: r[o + 6], robust: r[o + 7] === 1 };
    if (!Number.isNaN(r[o + 8])) fit.tipShiftMm = r[o + 8];
    return fit;
  };
  return {
    left: side(2), right: side(11), artifactPoints: outF32(),
    leftCount: r[0], rightCount: r[1], modality: isCT ? "ct" : "mri",
  };
}

/** Lead models the CT is compared with, in the order of the Rust table. */
const LEAD_LAYOUTS = [
  "Medtronic SenSight B33005 (1-3-3-1)", "Medtronic SenSight B33015 (1-3-3-1)", "Boston Vercise Cartesia (1-3-3-1)",
  "Boston Vercise Cartesia X (3-3-3-3-3-1)", "Boston Vercise Cartesia HX (3-3-3-3-1-1-1-1)", "Abbott Infinity 6172 (1-3-3-1)",
  "Abbott Infinity 6173 (1-3-3-1)", "Boston Vercise (8 rings)", "Medtronic 3389 (Ring 1-1-1-1)", "Medtronic 3387 (Ring 1-1-1-1)",
  "Abbott ActiveTip 6146-6149 (Ring 1-1-1-1)", "Abbott ActiveTip 6142-6145 (Ring 1-1-1-1)",
];

/** Reads the lead model from the metal pattern along the lead on a CT; null when there is no lead to read. */
export function identifyLead(ctVol, mniToCt, lead, warpField, warpNudge) {
  ready();
  const h = volumeHandle(ctVol);
  setWarp(warpField, warpNudge);
  if (!withArrays([mat(mniToCt)], (m) => engine.identify_lead_rust(h, m, ...lead.tip, lead.ringDeg, lead.arcDeg))) return null;
  const [best, r2, shiftMm, pitchMm, clipped, ...prob] = outF64();
  const ranked = LEAD_LAYOUTS.map((model, i) => ({ model, prob: prob[i] })).sort((a, b) => b.prob - a.prob);
  const brands = {};
  for (const m of ranked) {
    const brand = m.model.split(" ")[0];
    brands[brand] = (brands[brand] || 0) + m.prob;
  }
  return { model: LEAD_LAYOUTS[best], prob: prob[best], ranked, brands, r2, shiftMm, pitchMm, clipped: clipped === 1, profile: outF32() };
}

function leadTypeOf(model) {
  if (model.includes("SenSight")) return 2;
  return model.includes("Cartesia") || model.includes("Infinity") ? 1 : 0;
}

export function estimateOrientation(ctVol, mniToCt, lead, markerDist, method, warpField, warpNudge, options = {}) {
  ready();
  const type = (Number.isInteger(options.leadTypeId) ? options.leadTypeId : leadTypeOf(String(lead.model ?? ""))) | ((options.beyondMm || 0) << 4);
  const id = (ORIENT_METHOD_IDS[method] ?? 4) | ((type & 0xff) << 8) | (options.lockMarkerDist ? 1 << 16 : 0);
  const h = volumeHandle(ctVol);
  setWarp(warpField, warpNudge);
  withArrays([mat(mniToCt)], (m) =>
    engine.estimate_orientation_rust(h, m, ...lead.tip, lead.ringDeg, lead.arcDeg, markerDist, id));
  return {
    method,
    angleDeg: engine.res_orient_angle(),
    comAngleDeg: engine.res_orient_com_angle(),
    diodeAngleDeg: engine.res_orient_diode_angle(),
    altAngleDeg: engine.res_orient_alt_angle(),
    polarAngleDeg: engine.res_orient_polar_angle(),
    polarQuality: ["optimal", "moderate", "low"][engine.res_orient_polar_quality_id()],
    confidence: engine.res_orient_confidence(),
    uncertaintyDeg: engine.res_orient_uncertainty(),
    markerDistMm: engine.res_orient_marker_dist(),
    markerSnrSigma: engine.res_orient_marker_snr(),
    antipodalProb: engine.res_orient_antipodal_prob(),
    trifoilAngleDeg: engine.res_orient_trifoil_angle(),
    trifoilSnr: engine.res_orient_trifoil_snr(),
    modelR2: engine.res_orient_model_r2(),
    isExtendedHu: Boolean(engine.res_orient_is_extended_hu()),
    isDualMarker: Boolean(engine.res_orient_is_dual_marker()),
    markerDisagreementDeg: engine.res_orient_marker_disagreement(),
    layoutProb: engine.res_orient_layout_prob(),
    sliceSize: 64,
    sliceFovMm: 12.0,
    sliceU8: new Uint8Array(engine.memory.buffer, engine.res_orient_slice_ptr(), engine.res_orient_slice_len()).slice(),
    polarProfile: f32(engine.res_orient_polar_ptr(), engine.res_orient_polar_len()).slice(),
    engine: "Rust-WASM",
  };
}
