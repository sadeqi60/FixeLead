/**
 * CerebelFixel Zero-Copy Rust WebAssembly Bridge
 * Loads `cerebelfocus_engine.wasm` once and provides high-level JS wrappers for:
 *   - 6-DOF Rigid, ANTs SyN, FireANTs, Elastix B-Spline ASGD, CerebNet, uniGradICON (Masked), ACAPULCO
 *   - Scaling-and-Squaring SVF Integration (for SynthMorph ONNX)
 *   - Rust DiODe v3 (3D Radon/Sinogram + Auto-Axial Peak) & 3D Template-NCC Orientation Solvers
 *   - Full-Resolution 3D Warped Subcortical Volume Resampling
 */

let _wasmInstance = null;
let _wasmLoadPromise = null;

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
  if (_wasmInstance) return _wasmInstance;
  if (_wasmLoadPromise) return _wasmLoadPromise;

  _wasmLoadPromise = (async () => {
    const wasmUrl = new URL("./fixelead_engine.wasm?v=19", import.meta.url);
    const resp = await fetch(wasmUrl);
    if (!resp.ok) throw new Error(`Failed to fetch Rust WASM engine (${resp.status})`);
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, {});
    _wasmInstance = instance.exports;
    return _wasmInstance;
  })();

  try {
    return await _wasmLoadPromise;
  } catch (err) {
    _wasmLoadPromise = null;
    throw err;
  }
}

export function isRustWasmReady() {
  return Boolean(_wasmInstance);
}

function allocAndCopyF32(ex, arr) {
  if (!arr || !arr.length) return { ptr: 0, bytes: 0 };
  const bytes = arr.length * 4;
  const ptr = ex.wasm_alloc(bytes);
  new Float32Array(ex.memory.buffer, ptr, arr.length).set(arr);
  return { ptr, bytes };
}

function allocAndCopyF64(ex, arr) {
  if (!arr || !arr.length) return { ptr: 0, bytes: 0 };
  const bytes = arr.length * 8;
  const ptr = ex.wasm_alloc(bytes);
  new Float64Array(ex.memory.buffer, ptr, arr.length).set(arr);
  return { ptr, bytes };
}

function freeBuf(ex, buf) {
  if (buf && buf.ptr && buf.bytes) ex.wasm_free(buf.ptr, buf.bytes);
}

function readWarpField(ex) {
  const n = ex.res_warp_n();
  if (!n) return null;
  const nv = n * n * n;
  const spacing = ex.res_warp_spacing();
  const cPtr = ex.res_warp_center_ptr();
  const center = Array.from(new Float64Array(ex.memory.buffer, cPtr, 3));
  const dx = new Float32Array(ex.memory.buffer, ex.res_warp_dx_ptr(), nv).slice();
  const dy = new Float32Array(ex.memory.buffer, ex.res_warp_dy_ptr(), nv).slice();
  const dz = new Float32Array(ex.memory.buffer, ex.res_warp_dz_ptr(), nv).slice();
  return { dx, dy, dz, N: n, center, spacing };
}

export async function runCoregisterRust(ctVol, mriVol, brainShiftPass, isCT, method = "rigid_6dof", gridN = 40) {
  const ex = await initRustWasm();
  const ctBuf = allocAndCopyF32(ex, ctVol.data);
  const ctAff = allocAndCopyF64(ex, ctVol.affine);
  const mriBuf = allocAndCopyF32(ex, mriVol.data);
  const mriAff = allocAndCopyF64(ex, mriVol.affine);

  try {
    const mid = METHOD_IDS[method] ?? 0;
    ex.coregister_rust(
      ctBuf.ptr, ctVol.shape[0], ctVol.shape[1], ctVol.shape[2],
      ctVol.spacing[0], ctVol.spacing[1], ctVol.spacing[2],
      ctAff.ptr, ctVol.order === "C" ? 1 : 0,
      ctVol.p2, ctVol.p98, ctVol.min, ctVol.max,
      mriBuf.ptr, mriVol.shape[0], mriVol.shape[1], mriVol.shape[2],
      mriVol.spacing[0], mriVol.spacing[1], mriVol.spacing[2],
      mriAff.ptr, mriVol.order === "C" ? 1 : 0,
      mriVol.p2, mriVol.p98, mriVol.min, mriVol.max,
      brainShiftPass ? 1 : 0,
      isCT ? 1 : 0,
      mid,
      gridN
    );

    const matrix = new Float64Array(ex.memory.buffer, ex.res_matrix_ptr(), 16).slice();
    const warpField = readWarpField(ex);
    return {
      mriToCtMat: matrix,
      warpField,
      nmiBefore: ex.res_nmi_before(),
      nmiAfter: ex.res_nmi_after(),
      maxDispMm: ex.res_max_disp_mm(),
      meanSubcortexDispMm: ex.res_mean_sub_disp_mm(),
      metricBefore: Math.round(ex.res_metric_before() * 1000) / 1000,
      metricAfter: Math.round(ex.res_metric_after() * 1000) / 1000,
      auxMetric: Math.round(ex.res_aux_metric() * 1000) / 1000,
    };
  } finally {
    freeBuf(ex, ctBuf);
    freeBuf(ex, ctAff);
    freeBuf(ex, mriBuf);
    freeBuf(ex, mriAff);
  }
}

export async function runNormalizeRust(mriVol, mniRefVol, method = "affine12", gridN = 48, auxMov = null, auxFix = null) {
  const ex = await initRustWasm();
  const mriBuf = allocAndCopyF32(ex, mriVol.data);
  const mriAff = allocAndCopyF64(ex, mriVol.affine);
  const mniBuf = allocAndCopyF32(ex, mniRefVol.data);
  const mniAff = allocAndCopyF64(ex, mniRefVol.affine);
  const auxMBuf = allocAndCopyF32(ex, auxMov);
  const auxFBuf = allocAndCopyF32(ex, auxFix);

  try {
    const mid = METHOD_IDS[method] ?? 0;
    ex.normalize_rust(
      mriBuf.ptr, mriVol.shape[0], mriVol.shape[1], mriVol.shape[2],
      mriVol.spacing[0], mriVol.spacing[1], mriVol.spacing[2],
      mriAff.ptr, mriVol.order === "C" ? 1 : 0,
      mriVol.p2, mriVol.p98, mriVol.min, mriVol.max,
      mniBuf.ptr, mniRefVol.shape[0], mniRefVol.shape[1], mniRefVol.shape[2],
      mniRefVol.spacing[0], mniRefVol.spacing[1], mniRefVol.spacing[2],
      mniAff.ptr, mniRefVol.order === "C" ? 1 : 0,
      mniRefVol.p2, mniRefVol.p98, mniRefVol.min, mniRefVol.max,
      mid,
      gridN,
      auxMBuf.ptr, auxMov ? auxMov.length : 0,
      auxFBuf.ptr, auxFix ? auxFix.length : 0
    );

    const matrix = new Float64Array(ex.memory.buffer, ex.res_matrix_ptr(), 16).slice();
    const warpField = readWarpField(ex);
    return {
      mniToNativeMriMat: matrix,
      warpField,
      nmiBefore: ex.res_nmi_before(),
      nmiAfter: ex.res_nmi_after(),
      maxDispMm: ex.res_max_disp_mm(),
      meanSubcortexDispMm: ex.res_mean_sub_disp_mm(),
      metricBefore: Math.round(ex.res_metric_before() * 1000) / 1000,
      metricAfter: Math.round(ex.res_metric_after() * 1000) / 1000,
      auxMetric: Math.round(ex.res_aux_metric() * 1000) / 1000,
    };
  } finally {
    freeBuf(ex, mriBuf);
    freeBuf(ex, mriAff);
    freeBuf(ex, mniBuf);
    freeBuf(ex, mniAff);
    freeBuf(ex, auxMBuf);
    freeBuf(ex, auxFBuf);
  }
}

export function integrateSvfRustSync(v0, v1, v2, N, steps = 5) {
  if (!_wasmInstance) return null;
  const ex = _wasmInstance;
  const b0 = allocAndCopyF32(ex, v0);
  const b1 = allocAndCopyF32(ex, v1);
  const b2 = allocAndCopyF32(ex, v2);
  try {
    const totalLen = ex.integrate_svf_rust(b0.ptr, b1.ptr, b2.ptr, N, steps);
    const nv = N * N * N;
    if (totalLen !== nv * 3) return null;
    const all = new Float32Array(ex.memory.buffer, ex.res_svf_ptr(), totalLen);
    return [all.slice(0, nv), all.slice(nv, 2 * nv), all.slice(2 * nv, 3 * nv)];
  } finally {
    freeBuf(ex, b0);
    freeBuf(ex, b1);
    freeBuf(ex, b2);
  }
}

export function estimateOrientationRustSync(ctVol, mniToCtMat, lead, markerDist, method, warpField, warpNudge, options = {}) {
  if (!_wasmInstance) return null;
  const ex = _wasmInstance;
  const ctBuf = allocAndCopyF32(ex, ctVol.data);
  const ctAff = allocAndCopyF64(ex, ctVol.affine);
  const m2cBuf = allocAndCopyF64(ex, mniToCtMat);
  const wdx = warpField ? allocAndCopyF32(ex, warpField.dx) : { ptr: 0, bytes: 0 };
  const wdy = warpField ? allocAndCopyF32(ex, warpField.dy) : { ptr: 0, bytes: 0 };
  const wdz = warpField ? allocAndCopyF32(ex, warpField.dz) : { ptr: 0, bytes: 0 };

  try {
    const baseMid = ORIENT_METHOD_IDS[method] ?? 4;
    const modelStr = String(lead?.model || "");
    const leadTypeId = Number.isInteger(options.leadTypeId)
      ? options.leadTypeId
      : modelStr.includes("SenSight")
        ? 2
        : (modelStr.includes("Cartesia") || modelStr.includes("Infinity"))
          ? 1
          : 0;
    const lockBit = options.lockMarkerDist ? (1 << 16) : 0;
    const mid = (baseMid & 0xff) | ((leadTypeId & 0xff) << 8) | lockBit;
    const hasNudge = warpNudge ? 1 : 0;
    ex.estimate_orientation_rust(
      ctBuf.ptr, ctVol.shape[0], ctVol.shape[1], ctVol.shape[2],
      ctVol.spacing[0], ctVol.spacing[1], ctVol.spacing[2],
      ctAff.ptr, ctVol.order === "C" ? 1 : 0,
      ctVol.p2, ctVol.p98, ctVol.min, ctVol.max,
      m2cBuf.ptr,
      lead.tip[0], lead.tip[1], lead.tip[2],
      lead.ringDeg, lead.arcDeg, markerDist,
      mid,
      warpField ? warpField.N : 0,
      warpField ? warpField.spacing : 2.0,
      warpField ? warpField.center[0] : 0,
      warpField ? warpField.center[1] : 0,
      warpField ? warpField.center[2] : 0,
      wdx.ptr, wdy.ptr, wdz.ptr,
      hasNudge,
      hasNudge ? warpNudge.cx : 0,
      hasNudge ? warpNudge.cy : 0,
      hasNudge ? warpNudge.cz : 0,
      hasNudge ? warpNudge.dx : 0,
      hasNudge ? warpNudge.dy : 0,
      hasNudge ? warpNudge.dz : 0,
      hasNudge ? warpNudge.sigma : 12
    );

    const polarAngleDeg = ex.res_orient_polar_angle();
    const pqId = ex.res_orient_polar_quality_id ? ex.res_orient_polar_quality_id() : -1;
    const polarQuality = pqId === 0 ? "optimal" : pqId === 1 ? "moderate" : pqId === 2 ? "low"
      : (polarAngleDeg <= 35 ? "optimal" : polarAngleDeg <= 55 ? "moderate" : "low");
    const sLen = ex.res_orient_slice_len();
    const pLen = ex.res_orient_polar_len();
    const sliceU8 = new Uint8Array(ex.memory.buffer, ex.res_orient_slice_ptr(), sLen).slice();
    const polarProfile = new Float32Array(ex.memory.buffer, ex.res_orient_polar_ptr(), pLen).slice();

    return {
      method,
      angleDeg: ex.res_orient_angle(),
      comAngleDeg: ex.res_orient_com_angle(),
      diodeAngleDeg: ex.res_orient_diode_angle(),
      altAngleDeg: ex.res_orient_alt_angle(),
      polarAngleDeg,
      polarQuality,
      confidence: ex.res_orient_confidence(),
      uncertaintyDeg: ex.res_orient_uncertainty(),
      markerDistMm: ex.res_orient_marker_dist(),
      markerSnrSigma: ex.res_orient_marker_snr ? ex.res_orient_marker_snr() : null,
      antipodalProb: ex.res_orient_antipodal_prob ? ex.res_orient_antipodal_prob() : null,
      trifoilAngleDeg: ex.res_orient_trifoil_angle ? ex.res_orient_trifoil_angle() : null,
      trifoilSnr: ex.res_orient_trifoil_snr ? ex.res_orient_trifoil_snr() : null,
      modelR2: ex.res_orient_model_r2 ? ex.res_orient_model_r2() : null,
      isExtendedHu: ex.res_orient_is_extended_hu ? Boolean(ex.res_orient_is_extended_hu()) : false,
      isDualMarker: ex.res_orient_is_dual_marker ? Boolean(ex.res_orient_is_dual_marker()) : false,
      sliceSize: 64,
      sliceFovMm: 12.0,
      sliceU8,
      polarProfile,
      engine: "Rust-WASM",
    };
  } finally {
    freeBuf(ex, ctBuf);
    freeBuf(ex, ctAff);
    freeBuf(ex, m2cBuf);
    freeBuf(ex, wdx);
    freeBuf(ex, wdy);
    freeBuf(ex, wdz);
  }
}

export function resampleSubcortexRustSync(srcVol, mniToSrcMat, gridMeta, warpNudge, isCT, warpField) {
  if (!_wasmInstance) return null;
  const ex = _wasmInstance;
  const srcBuf = allocAndCopyF32(ex, srcVol.data);
  const srcAff = allocAndCopyF64(ex, srcVol.affine);
  const m2sBuf = allocAndCopyF64(ex, mniToSrcMat);
  const wdx = warpField ? allocAndCopyF32(ex, warpField.dx) : { ptr: 0, bytes: 0 };
  const wdy = warpField ? allocAndCopyF32(ex, warpField.dy) : { ptr: 0, bytes: 0 };
  const wdz = warpField ? allocAndCopyF32(ex, warpField.dz) : { ptr: 0, bytes: 0 };

  try {
    const hasNudge = warpNudge ? 1 : 0;
    const len = ex.resample_subcortex_rust(
      srcBuf.ptr, srcVol.shape[0], srcVol.shape[1], srcVol.shape[2],
      srcVol.spacing[0], srcVol.spacing[1], srcVol.spacing[2],
      srcAff.ptr, srcVol.order === "C" ? 1 : 0,
      srcVol.p2, srcVol.p98, srcVol.min, srcVol.max,
      m2sBuf.ptr,
      gridMeta.shape[0], gridMeta.shape[1], gridMeta.shape[2],
      gridMeta.spacing[0], gridMeta.spacing[1], gridMeta.spacing[2],
      gridMeta.origin[0], gridMeta.origin[1], gridMeta.origin[2],
      isCT ? 1 : 0,
      warpField ? warpField.N : 0,
      warpField ? warpField.spacing : 2.0,
      warpField ? warpField.center[0] : 0,
      warpField ? warpField.center[1] : 0,
      warpField ? warpField.center[2] : 0,
      wdx.ptr, wdy.ptr, wdz.ptr,
      hasNudge,
      hasNudge ? warpNudge.cx : 0,
      hasNudge ? warpNudge.cy : 0,
      hasNudge ? warpNudge.cz : 0,
      hasNudge ? warpNudge.dx : 0,
      hasNudge ? warpNudge.dy : 0,
      hasNudge ? warpNudge.dz : 0,
      hasNudge ? warpNudge.sigma : 12
    );
    return new Uint8Array(ex.memory.buffer, ex.res_resampled_ptr(), len).slice();
  } finally {
    freeBuf(ex, srcBuf);
    freeBuf(ex, srcAff);
    freeBuf(ex, m2sBuf);
    freeBuf(ex, wdx);
    freeBuf(ex, wdy);
    freeBuf(ex, wdz);
  }
}
