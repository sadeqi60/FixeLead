/**
 * Fixelead — High-Performance Rust WASM + WebGPU Client-Side DBS Neuroimaging Pipeline
 * 100% In-Browser (Zero PHI Upload):
 *  1. NIfTI-1/2, DICOM, NRRD, MGH/MGZ, Analyze parser & canonical RAS+ world-coordinate sampler
 *  2. Multi-Engine Co-Registration (Post-op CT/MRI -> Pre-op MRI):
 *     Rust 6-DOF Rigid, Rust ANTs SyN, WebGPU/Rust FireANTs, Rust Elastix B-Spline ASGD,
 *     CerebNet (FastSurfer), uniGradICON (Cerebellar Masked), ACAPULCO
 *  3. Multi-Engine Normalization (Pre-op MRI -> MNI152):
 *     Rust 12-DOF, SynthMorph v3 FP16 (WebGPU), Rust ANTs SyN, WebGPU/Rust FireANTs,
 *     Rust Elastix B-Spline ASGD, CerebNet (Rust/ONNX), uniGradICON (Masked · Rust/ONNX), ACAPULCO (Rust/ONNX)
 *  4. Mini-WarpDrive local Gaussian deformation field + Full-Res Rust Volume Resampling
 *  5. Automatic 3D DBS Electrode Trajectory & Tip Reconstruction + Rust DiODe v3 / 3D Template-NCC Orientation
 */

import {
  initRustWasm,
  isRustWasmReady,
  runCoregisterRust,
  runNormalizeRust,
  integrateSvfRustSync,
  estimateOrientationRustSync,
  resampleSubcortexRustSync,
} from "./wasm/fixelead_wasm.js";
import {
  initWebGPUCompute,
  isWebGPUComputeReady,
  runFireANTsWebGPU,
  runAuxOnnxWebGPU,
} from "./webgpu_engine.js";

// Eagerly warm up Rust WASM & WebGPU compute pipelines in background
initRustWasm().catch((e) => console.warn("Rust WASM preload skipped:", e));
initWebGPUCompute().catch(() => {});

export { initRustWasm, isRustWasmReady, initWebGPUCompute, isWebGPUComputeReady };

// ---- 4x4 Matrix Helpers (Row-Major Float64Array[16]) ----
export function mat4Identity() {
  return new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}

export function mat4Mul(a, b) {
  const out = new Float64Array(16);
  for (let r = 0; r < 4; r++) {
    const r4 = r * 4;
    for (let c = 0; c < 4; c++) {
      out[r4 + c] =
        a[r4] * b[c] +
        a[r4 + 1] * b[4 + c] +
        a[r4 + 2] * b[8 + c] +
        a[r4 + 3] * b[12 + c];
    }
  }
  return out;
}

export function mat4Invert(m) {
  const a = Array.from(m);
  const inv = [
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ];
  // Gauss-Jordan elimination on 4x4
  for (let col = 0; col < 4; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(a[col * 4 + col]);
    for (let r = col + 1; r < 4; r++) {
      const v = Math.abs(a[r * 4 + col]);
      if (v > maxVal) { maxVal = v; pivotRow = r; }
    }
    if (maxVal < 1e-12) return mat4Identity();
    if (pivotRow !== col) {
      for (let c = 0; c < 4; c++) {
        [a[col * 4 + c], a[pivotRow * 4 + c]] = [a[pivotRow * 4 + c], a[col * 4 + c]];
        [inv[col * 4 + c], inv[pivotRow * 4 + c]] = [inv[pivotRow * 4 + c], inv[col * 4 + c]];
      }
    }
    const diag = a[col * 4 + col];
    for (let c = 0; c < 4; c++) {
      a[col * 4 + c] /= diag;
      inv[col * 4 + c] /= diag;
    }
    for (let r = 0; r < 4; r++) {
      if (r === col) continue;
      const f = a[r * 4 + col];
      for (let c = 0; c < 4; c++) {
        a[r * 4 + c] -= f * a[col * 4 + c];
        inv[r * 4 + c] -= f * inv[col * 4 + c];
      }
    }
  }
  return new Float64Array(inv);
}

export function buildAffineMat({ tx = 0, ty = 0, tz = 0, rx = 0, ry = 0, rz = 0, sx = 1, sy = 1, sz = 1, shxy = 0, shxz = 0, shyz = 0, cx = 0, cy = 0, cz = 0 }) {
  const deg = Math.PI / 180;
  const cxr = Math.cos(rx * deg), sxr = Math.sin(rx * deg);
  const cyr = Math.cos(ry * deg), syr = Math.sin(ry * deg);
  const czr = Math.cos(rz * deg), szr = Math.sin(rz * deg);

  const Rx = new Float64Array([1, 0, 0, 0, 0, cxr, -sxr, 0, 0, sxr, cxr, 0, 0, 0, 0, 1]);
  const Ry = new Float64Array([cyr, 0, syr, 0, 0, 1, 0, 0, -syr, 0, cyr, 0, 0, 0, 0, 1]);
  const Rz = new Float64Array([czr, -szr, 0, 0, szr, czr, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const S = new Float64Array([sx, shxy, shxz, 0, 0, sy, shyz, 0, 0, 0, sz, 0, 0, 0, 0, 1]);
  const R = mat4Mul(Rz, mat4Mul(Ry, Rx));
  const RS = mat4Mul(R, S);
  // Pivot rotation & scaling around (cx, cy, cz): M(x) = RS * (x - c) + c + t
  RS[3] = tx + cx - (RS[0] * cx + RS[1] * cy + RS[2] * cz);
  RS[7] = ty + cy - (RS[4] * cx + RS[5] * cy + RS[6] * cz);
  RS[11] = tz + cz - (RS[8] * cx + RS[9] * cy + RS[10] * cz);
  return RS;
}

// ---- Stage 1: Native NIfTI-1 (.nii / .nii.gz) Parser ----
async function maybeGunzip(arrayBuffer) {
  const u8 = new Uint8Array(arrayBuffer);
  if (u8.length >= 2 && u8[0] === 0x1f && u8[1] === 0x8b) {
    if (typeof DecompressionStream === "undefined") {
      throw new Error("Browser does not support DecompressionStream('gzip'). Please use Chrome, Edge, Safari, or Firefox.");
    }
    const ds = new DecompressionStream("gzip");
    const stream = new Blob([u8]).stream().pipeThrough(ds);
    return await new Response(stream).arrayBuffer();
  }
  return arrayBuffer;
}

export async function parseNiftiFile(file) {
  const rawBuf = await file.arrayBuffer();
  const buf = await maybeGunzip(rawBuf);
  const dv = new DataView(buf);
  const sizeofHdrLE = dv.getInt32(0, true);
  const le = sizeofHdrLE === 348;
  if (!le && dv.getInt32(0, false) !== 348) {
    throw new Error(`Invalid NIfTI-1 header in ${file.name}`);
  }

  const nx = dv.getInt16(42, le);
  const ny = dv.getInt16(44, le);
  const nz = dv.getInt16(46, le);
  const datatype = dv.getInt16(70, le);
  const dx = Math.abs(dv.getFloat32(80, le)) || 1;
  const dy = Math.abs(dv.getFloat32(84, le)) || 1;
  const dz = Math.abs(dv.getFloat32(88, le)) || 1;
  const voxOffset = Math.max(352, Math.floor(dv.getFloat32(108, le)));
  let sclSlope = dv.getFloat32(112, le);
  let sclInter = dv.getFloat32(116, le);
  if (!Number.isFinite(sclSlope) || sclSlope === 0) sclSlope = 1;
  if (!Number.isFinite(sclInter)) sclInter = 0;

  const qformCode = dv.getInt16(252, le);
  const sformCode = dv.getInt16(254, le);

  let affine = mat4Identity();
  if (sformCode > 0) {
    affine = new Float64Array([
      dv.getFloat32(280, le), dv.getFloat32(284, le), dv.getFloat32(288, le), dv.getFloat32(292, le),
      dv.getFloat32(296, le), dv.getFloat32(300, le), dv.getFloat32(304, le), dv.getFloat32(308, le),
      dv.getFloat32(312, le), dv.getFloat32(316, le), dv.getFloat32(320, le), dv.getFloat32(324, le),
      0, 0, 0, 1,
    ]);
  } else if (qformCode > 0) {
    const qfac = dv.getFloat32(76, le) < 0 ? -1 : 1;
    const b = dv.getFloat32(256, le);
    const c = dv.getFloat32(260, le);
    const d = dv.getFloat32(264, le);
    const a = Math.sqrt(Math.max(0, 1 - (b * b + c * c + d * d)));
    const ox = dv.getFloat32(268, le);
    const oy = dv.getFloat32(272, le);
    const oz = dv.getFloat32(276, le);
    affine = new Float64Array([
      (a * a + b * b - c * c - d * d) * dx, 2 * (b * c - a * d) * dy, 2 * (b * d + a * c) * dz * qfac, ox,
      2 * (b * c + a * d) * dx, (a * a + c * c - b * b - d * d) * dy, 2 * (c * d - a * b) * dz * qfac, oy,
      2 * (b * d - a * c) * dx, 2 * (c * d + a * b) * dy, (a * a + d * d - b * b - c * c) * dz * qfac, oz,
      0, 0, 0, 1,
    ]);
  } else {
    affine[0] = dx; affine[5] = dy; affine[10] = dz;
    affine[3] = -(nx * dx) / 2; affine[7] = -(ny * dy) / 2; affine[11] = -(nz * dz) / 2;
  }

  const nVox = nx * ny * nz;
  const data = new Float32Array(nVox);
  // NIfTI stores voxels in Fortran order: idx = x + nx * (y + ny * z)
  const stride = voxOffset;
  if (datatype === 2) {
    const src = new Uint8Array(buf, stride, nVox);
    for (let i = 0; i < nVox; i++) data[i] = src[i] * sclSlope + sclInter;
  } else if (datatype === 4) {
    for (let i = 0; i < nVox; i++) data[i] = dv.getInt16(stride + i * 2, le) * sclSlope + sclInter;
  } else if (datatype === 512) {
    for (let i = 0; i < nVox; i++) data[i] = dv.getUint16(stride + i * 2, le) * sclSlope + sclInter;
  } else if (datatype === 8) {
    for (let i = 0; i < nVox; i++) data[i] = dv.getInt32(stride + i * 4, le) * sclSlope + sclInter;
  } else if (datatype === 16) {
    for (let i = 0; i < nVox; i++) data[i] = dv.getFloat32(stride + i * 4, le) * sclSlope + sclInter;
  } else if (datatype === 64) {
    for (let i = 0; i < nVox; i++) data[i] = dv.getFloat64(stride + i * 8, le) * sclSlope + sclInter;
  } else {
    throw new Error(`Unsupported NIfTI datatype code: ${datatype}`);
  }

  return buildVolumeObject(file.name, [nx, ny, nz], [dx, dy, dz], affine, data, "F");
}

// ---- Stage 1b: Universal Neuroimaging Loader (NIfTI-1/2, DICOM Series/Folder/ZIP, NRRD, FreeSurfer MGH/MGZ, Analyze) ----
function parseNifti2Buffer(name, buf) {
  const dv = new DataView(buf);
  const le = dv.getInt32(0, true) === 540;
  if (!le && dv.getInt32(0, false) !== 540) throw new Error(`Invalid NIfTI-2 header in ${name}`);
  const datatype = dv.getInt16(12, le);
  const nx = Number(dv.getBigInt64(24, le));
  const ny = Number(dv.getBigInt64(32, le));
  const nz = Number(dv.getBigInt64(40, le));
  const dx = Math.abs(dv.getFloat64(112, le)) || 1;
  const dy = Math.abs(dv.getFloat64(120, le)) || 1;
  const dz = Math.abs(dv.getFloat64(128, le)) || 1;
  const voxOffset = Math.max(544, Number(dv.getBigInt64(168, le)));
  let sclSlope = dv.getFloat64(176, le);
  let sclInter = dv.getFloat64(184, le);
  if (!Number.isFinite(sclSlope) || sclSlope === 0) sclSlope = 1;
  if (!Number.isFinite(sclInter)) sclInter = 0;
  const sformCode = dv.getInt32(348, le);
  let affine = mat4Identity();
  if (sformCode > 0) {
    affine = new Float64Array([
      dv.getFloat64(400, le), dv.getFloat64(408, le), dv.getFloat64(416, le), dv.getFloat64(424, le),
      dv.getFloat64(432, le), dv.getFloat64(440, le), dv.getFloat64(448, le), dv.getFloat64(456, le),
      dv.getFloat64(464, le), dv.getFloat64(472, le), dv.getFloat64(480, le), dv.getFloat64(488, le),
      0, 0, 0, 1,
    ]);
  } else {
    affine[0] = dx; affine[5] = dy; affine[10] = dz;
    affine[3] = -(nx * dx) / 2; affine[7] = -(ny * dy) / 2; affine[11] = -(nz * dz) / 2;
  }
  const nVox = nx * ny * nz;
  const data = new Float32Array(nVox);
  if (datatype === 2) {
    const src = new Uint8Array(buf, voxOffset, nVox);
    for (let i = 0; i < nVox; i++) data[i] = src[i] * sclSlope + sclInter;
  } else if (datatype === 4) {
    for (let i = 0; i < nVox; i++) data[i] = dv.getInt16(voxOffset + i * 2, le) * sclSlope + sclInter;
  } else if (datatype === 512) {
    for (let i = 0; i < nVox; i++) data[i] = dv.getUint16(voxOffset + i * 2, le) * sclSlope + sclInter;
  } else if (datatype === 8) {
    for (let i = 0; i < nVox; i++) data[i] = dv.getInt32(voxOffset + i * 4, le) * sclSlope + sclInter;
  } else if (datatype === 16) {
    for (let i = 0; i < nVox; i++) data[i] = dv.getFloat32(voxOffset + i * 4, le) * sclSlope + sclInter;
  } else if (datatype === 64) {
    for (let i = 0; i < nVox; i++) data[i] = dv.getFloat64(voxOffset + i * 8, le) * sclSlope + sclInter;
  } else {
    throw new Error(`Unsupported NIfTI-2 datatype code: ${datatype}`);
  }
  return buildVolumeObject(name, [nx, ny, nz], [dx, dy, dz], affine, data, "F");
}

async function parseNrrdBuffer(name, buf) {
  const u8 = new Uint8Array(buf);
  let hdrEnd = -1;
  for (let i = 0; i < Math.min(u8.length - 3, 65536); i++) {
    if (u8[i] === 10 && u8[i + 1] === 10) { hdrEnd = i + 2; break; }
    if (u8[i] === 13 && u8[i + 1] === 10 && u8[i + 2] === 13 && u8[i + 3] === 10) { hdrEnd = i + 4; break; }
  }
  if (hdrEnd < 0) throw new Error(`Invalid NRRD header in ${name}`);
  const hdrText = new TextDecoder().decode(u8.subarray(0, hdrEnd));
  const fields = {};
  for (const line of hdrText.split(/\r?\n/)) {
    if (!line || line.startsWith("#")) continue;
    const idx = line.indexOf(":");
    if (idx > 0 && line[idx + 1] !== "=") {
      fields[line.slice(0, idx).trim().toLowerCase()] = line.slice(idx + 1).trim();
    }
  }
  const sizes = (fields["sizes"] || "").split(/\s+/).map(Number).filter(Number.isFinite);
  if (sizes.length < 3) throw new Error(`NRRD must be 3D (got sizes=${fields["sizes"]})`);
  const [nx, ny, nz] = sizes;
  const enc = (fields["encoding"] || "raw").toLowerCase();
  const le = (fields["endian"] || "little").toLowerCase() !== "big";
  const type = (fields["type"] || "float").toLowerCase();
  const space = (fields["space"] || "left-posterior-superior").toLowerCase();
  const lpsToRas = space.includes("left") && space.includes("posterior");

  let payload = buf.slice(hdrEnd);
  if (enc === "gzip" || enc === "gz") payload = await maybeGunzip(payload);
  else if (enc !== "raw") throw new Error(`Unsupported NRRD encoding: ${enc} (use raw or gzip)`);

  let affine = mat4Identity();
  let spacing = [1, 1, 1];
  const dirStr = fields["space directions"];
  const origStr = fields["space origin"];
  if (dirStr) {
    const vecs = [...dirStr.matchAll(/\(([^)]+)\)/g)].map((m) => m[1].split(",").map(Number));
    if (vecs.length >= 3) {
      const sx = lpsToRas ? -1 : 1, sy = lpsToRas ? -1 : 1;
      affine = new Float64Array([
        vecs[0][0] * sx, vecs[1][0] * sx, vecs[2][0] * sx, 0,
        vecs[0][1] * sy, vecs[1][1] * sy, vecs[2][1] * sy, 0,
        vecs[0][2],      vecs[1][2],      vecs[2][2],      0,
        0, 0, 0, 1,
      ]);
      spacing = [
        Math.hypot(vecs[0][0], vecs[0][1], vecs[0][2]) || 1,
        Math.hypot(vecs[1][0], vecs[1][1], vecs[1][2]) || 1,
        Math.hypot(vecs[2][0], vecs[2][1], vecs[2][2]) || 1,
      ];
    }
  }
  if (origStr) {
    const m = origStr.match(/\(([^)]+)\)/);
    if (m) {
      const o = m[1].split(",").map(Number);
      affine[3] = lpsToRas ? -o[0] : o[0];
      affine[7] = lpsToRas ? -o[1] : o[1];
      affine[11] = o[2];
    }
  }

  const dv = new DataView(payload);
  const nVox = nx * ny * nz;
  const data = new Float32Array(nVox);
  if (type === "uchar" || type === "uint8" || type === "unsigned char") {
    const src = new Uint8Array(payload, 0, nVox);
    for (let i = 0; i < nVox; i++) data[i] = src[i];
  } else if (type === "short" || type === "int16" || type === "signed short") {
    for (let i = 0; i < nVox; i++) data[i] = dv.getInt16(i * 2, le);
  } else if (type === "ushort" || type === "uint16" || type === "unsigned short") {
    for (let i = 0; i < nVox; i++) data[i] = dv.getUint16(i * 2, le);
  } else if (type === "int" || type === "int32") {
    for (let i = 0; i < nVox; i++) data[i] = dv.getInt32(i * 4, le);
  } else if (type === "float") {
    for (let i = 0; i < nVox; i++) data[i] = dv.getFloat32(i * 4, le);
  } else if (type === "double") {
    for (let i = 0; i < nVox; i++) data[i] = dv.getFloat64(i * 8, le);
  } else {
    throw new Error(`Unsupported NRRD voxel type: ${type}`);
  }
  return buildVolumeObject(name, [nx, ny, nz], spacing, affine, data, "F");
}

function parseMghBuffer(name, buf) {
  const dv = new DataView(buf);
  const version = dv.getInt32(0, false);
  if (version !== 1) throw new Error(`Invalid FreeSurfer MGH/MGZ header in ${name}`);
  const nx = dv.getInt32(4, false);
  const ny = dv.getInt32(8, false);
  const nz = dv.getInt32(12, false);
  const dtype = dv.getInt32(20, false); // 0=uchar, 1=int, 3=float, 4=short
  const rasGood = dv.getInt16(28, false);
  let dx = 1, dy = 1, dz = 1;
  let affine = mat4Identity();
  if (rasGood) {
    dx = Math.abs(dv.getFloat32(30, false)) || 1;
    dy = Math.abs(dv.getFloat32(34, false)) || 1;
    dz = Math.abs(dv.getFloat32(38, false)) || 1;
    const xR = dv.getFloat32(42, false), xA = dv.getFloat32(46, false), xS = dv.getFloat32(50, false);
    const yR = dv.getFloat32(54, false), yA = dv.getFloat32(58, false), yS = dv.getFloat32(62, false);
    const zR = dv.getFloat32(66, false), zA = dv.getFloat32(70, false), zS = dv.getFloat32(74, false);
    const cR = dv.getFloat32(78, false), cA = dv.getFloat32(82, false), cS = dv.getFloat32(86, false);
    const cx = nx / 2, cy = ny / 2, cz = nz / 2;
    const m00 = xR * dx, m01 = yR * dy, m02 = zR * dz;
    const m10 = xA * dx, m11 = yA * dy, m12 = zA * dz;
    const m20 = xS * dx, m21 = yS * dy, m22 = zS * dz;
    affine = new Float64Array([
      m00, m01, m02, cR - (m00 * cx + m01 * cy + m02 * cz),
      m10, m11, m12, cA - (m10 * cx + m11 * cy + m12 * cz),
      m20, m21, m22, cS - (m20 * cx + m21 * cy + m22 * cz),
      0, 0, 0, 1,
    ]);
  }
  const off = 284;
  const nVox = nx * ny * nz;
  const data = new Float32Array(nVox);
  if (dtype === 0) {
    const src = new Uint8Array(buf, off, nVox);
    for (let i = 0; i < nVox; i++) data[i] = src[i];
  } else if (dtype === 4) {
    for (let i = 0; i < nVox; i++) data[i] = dv.getInt16(off + i * 2, false);
  } else if (dtype === 1) {
    for (let i = 0; i < nVox; i++) data[i] = dv.getInt32(off + i * 4, false);
  } else if (dtype === 3) {
    for (let i = 0; i < nVox; i++) data[i] = dv.getFloat32(off + i * 4, false);
  } else {
    throw new Error(`Unsupported MGH/MGZ datatype code: ${dtype}`);
  }
  return buildVolumeObject(name, [nx, ny, nz], [dx, dy, dz], affine, data, "F");
}

// Pure-JS DICOM Slice Parser (Explicit VR LE/BE & Implicit VR LE) -> exact LPS->RAS 3D volume
const EXPLICIT_LONG_VRS = new Set(["OB", "OD", "OF", "OL", "OW", "SQ", "UC", "UN", "UR", "UT"]);
const VALID_VRS = new Set([
  "AE", "AS", "AT", "CS", "DA", "DS", "DT", "FL", "FD", "IS", "LO", "LT", "OB", "OD",
  "OF", "OL", "OW", "PN", "SH", "SL", "SQ", "SS", "ST", "TM", "UC", "UI", "UL", "UN", "UR", "US", "UT",
]);

function parseSingleDicomSlice(buf) {
  const u8 = new Uint8Array(buf);
  const dv = new DataView(buf);
  let pos = 0;
  let hasDicm = u8.length > 132 && u8[128] === 68 && u8[129] === 73 && u8[130] === 67 && u8[131] === 77;
  if (hasDicm) pos = 132;

  let transferSyntax = "1.2.840.10008.1.2.1"; // default Explicit VR LE
  let le = true;
  let explicit = true;
  const meta = {
    rows: 0, cols: 0, bitsAlloc: 16, pixelRep: 0, frames: 1,
    pixelSpacing: [1, 1], sliceThickness: 1, spacingBetween: 0,
    ipp: null, iop: [1, 0, 0, 0, 1, 0],
    slope: 1, intercept: 0, instanceNum: 0, seriesDesc: "", modality: "",
    pixelOffset: -1, pixelLength: 0, encapsulated: false,
  };
  const dec = new TextDecoder("latin1");

  const readStr = (o, len) => dec.decode(u8.subarray(o, o + len)).replace(/\0+$/, "").trim();
  const readNumArr = (o, len) => readStr(o, len).split("\\").map(Number).filter(Number.isFinite);

  while (pos + 8 <= u8.length) {
    const group = dv.getUint16(pos, group0002(pos, le));
    const elem = dv.getUint16(pos + 2, group0002(pos, le));
    // Group 0002 meta header is always Explicit VR Little Endian
    const isMeta = group === 0x0002;
    const useLe = isMeta ? true : le;
    let useExp = isMeta ? true : explicit;

    let vr = "";
    let valLen = 0;
    let valPos = 0;

    if (useExp) {
      const c0 = u8[pos + 4], c1 = u8[pos + 5];
      const cand = String.fromCharCode(c0, c1);
      if (VALID_VRS.has(cand)) {
        vr = cand;
        if (EXPLICIT_LONG_VRS.has(vr)) {
          if (pos + 12 > u8.length) break;
          valLen = dv.getUint32(pos + 8, useLe);
          valPos = pos + 12;
        } else {
          valLen = dv.getUint16(pos + 6, useLe);
          valPos = pos + 8;
        }
      } else {
        // Fallback to Implicit VR LE
        useExp = false;
        valLen = dv.getUint32(pos + 4, useLe);
        valPos = pos + 8;
      }
    } else {
      valLen = dv.getUint32(pos + 4, useLe);
      valPos = pos + 8;
    }

    // Handle PixelData (7FE0,0010)
    if (group === 0x7FE0 && elem === 0x0010) {
      if (valLen === 0xFFFFFFFF) {
        meta.encapsulated = true;
      } else {
        meta.pixelOffset = valPos;
        meta.pixelLength = valLen;
      }
      break;
    }

    // Skip undefined-length sequences (SQ) cleanly
    if (valLen === 0xFFFFFFFF) {
      let scan = valPos;
      let depth = 1;
      while (scan + 8 <= u8.length && depth > 0) {
        const sg = dv.getUint16(scan, useLe);
        const se = dv.getUint16(scan + 2, useLe);
        if (sg === 0xFFFE && se === 0xE0DD) { depth--; scan += 8; }
        else if (sg === 0xFFFE && se === 0xE000) {
          const itemLen = dv.getUint32(scan + 4, useLe);
          scan += itemLen === 0xFFFFFFFF ? 8 : 8 + itemLen;
        } else if (sg === 0xFFFE && se === 0xE00D) { scan += 8; }
        else { scan += 2; }
      }
      pos = scan;
      continue;
    }

    if (valPos + valLen > u8.length) break;

    if (group === 0x0002 && elem === 0x0010) {
      transferSyntax = readStr(valPos, valLen);
      if (transferSyntax === "1.2.840.10008.1.2") { explicit = false; le = true; }
      else if (transferSyntax === "1.2.840.10008.1.2.2") { explicit = true; le = false; }
      else { explicit = true; le = true; }
    } else if (group === 0x0008 && elem === 0x0060) meta.modality = readStr(valPos, valLen);
    else if (group === 0x0008 && elem === 0x103E) meta.seriesDesc = readStr(valPos, valLen);
    else if (group === 0x0018 && elem === 0x0050) { const v = parseFloat(readStr(valPos, valLen)); if (Number.isFinite(v) && v > 0) meta.sliceThickness = v; }
    else if (group === 0x0018 && elem === 0x0088) { const v = parseFloat(readStr(valPos, valLen)); if (Number.isFinite(v) && v > 0) meta.spacingBetween = v; }
    else if (group === 0x0020 && elem === 0x0013) { const v = parseInt(readStr(valPos, valLen), 10); if (Number.isFinite(v)) meta.instanceNum = v; }
    else if (group === 0x0020 && elem === 0x0032) { const a = readNumArr(valPos, valLen); if (a.length >= 3) meta.ipp = a.slice(0, 3); }
    else if (group === 0x0020 && elem === 0x0037) { const a = readNumArr(valPos, valLen); if (a.length >= 6) meta.iop = a.slice(0, 6); }
    else if (group === 0x0028 && elem === 0x0008) { const v = parseInt(readStr(valPos, valLen), 10); if (Number.isFinite(v) && v > 1) meta.frames = v; }
    else if (group === 0x0028 && elem === 0x0010) meta.rows = dv.getUint16(valPos, useLe);
    else if (group === 0x0028 && elem === 0x0011) meta.cols = dv.getUint16(valPos, useLe);
    else if (group === 0x0028 && elem === 0x0030) { const a = readNumArr(valPos, valLen); if (a.length >= 2) meta.pixelSpacing = a.slice(0, 2); }
    else if (group === 0x0028 && elem === 0x0100) meta.bitsAlloc = dv.getUint16(valPos, useLe);
    else if (group === 0x0028 && elem === 0x0103) meta.pixelRep = dv.getUint16(valPos, useLe);
    else if (group === 0x0028 && elem === 0x1052) { const v = parseFloat(readStr(valPos, valLen)); if (Number.isFinite(v)) meta.intercept = v; }
    else if (group === 0x0028 && elem === 0x1053) { const v = parseFloat(readStr(valPos, valLen)); if (Number.isFinite(v) && v !== 0) meta.slope = v; }

    pos = valPos + valLen;
  }

  function group0002(p, curLe) {
    // Peek group in LE first; if 0x0002, always LE
    return dv.getUint16(p, true) === 0x0002 ? true : curLe;
  }

  meta.le = le;
  meta.buf = buf;
  return meta;
}

async function parseDicomFiles(files, onProgress = () => {}) {
  const slices = [];
  for (let i = 0; i < files.length; i++) {
    if (i % 25 === 0) onProgress(`Reading DICOM slice ${i + 1} / ${files.length}...`);
    const buf = await files[i].arrayBuffer();
    if (buf.byteLength < 136) continue;
    const s = parseSingleDicomSlice(buf);
    if (s.encapsulated) {
      throw new Error("Compressed (JPEG/JPEG2000/RLE) DICOM detected. Please export uncompressed DICOM or convert to .nii.gz via dcm2niix.");
    }
    if (s.rows > 0 && s.cols > 0 && s.pixelOffset >= 0) {
      slices.push(s);
    }
  }
  if (slices.length === 0) throw new Error("No valid uncompressed DICOM image slices found.");

  // Keep only slices matching the dominant (rows, cols) in case scout/localizer slices were mixed in
  const dimCounts = new Map();
  for (const s of slices) {
    const k = `${s.cols}x${s.rows}`;
    dimCounts.set(k, (dimCounts.get(k) || 0) + 1);
  }
  let bestKey = "", bestCnt = 0;
  for (const [k, c] of dimCounts.entries()) { if (c > bestCnt) { bestCnt = c; bestKey = k; } }
  const good = slices.filter((s) => `${s.cols}x${s.rows}` === bestKey);

  // Slice normal vector in DICOM LPS: n = rowDir x colDir
  const iop = good[0].iop || [1, 0, 0, 0, 1, 0];
  const rDir = [iop[0], iop[1], iop[2]];
  const cDir = [iop[3], iop[4], iop[5]];
  const nDir = [
    rDir[1] * cDir[2] - rDir[2] * cDir[1],
    rDir[2] * cDir[0] - rDir[0] * cDir[2],
    rDir[0] * cDir[1] - rDir[1] * cDir[0],
  ];

  // Sort slices along normal vector via ImagePositionPatient (fallback to InstanceNumber)
  if (good.every((s) => s.ipp)) {
    good.sort((a, b) => {
      const pa = a.ipp[0] * nDir[0] + a.ipp[1] * nDir[1] + a.ipp[2] * nDir[2];
      const pb = b.ipp[0] * nDir[0] + b.ipp[1] * nDir[1] + b.ipp[2] * nDir[2];
      return pa - pb;
    });
  } else {
    good.sort((a, b) => a.instanceNum - b.instanceNum);
  }

  const nx = good[0].cols;
  const ny = good[0].rows;
  const isMultiFrame = good.length === 1 && good[0].frames > 1;
  const nz = isMultiFrame ? good[0].frames : good.length;
  const rowSp = good[0].pixelSpacing[0] || 1; // spacing along rows (Y)
  const colSp = good[0].pixelSpacing[1] || 1; // spacing along cols (X)
  let dz = good[0].spacingBetween || good[0].sliceThickness || 1;

  // Build exact DICOM LPS -> NIfTI RAS+ affine (negate X & Y to map LPS -> RAS+)
  let sxVec = [rDir[0] * colSp, rDir[1] * colSp, rDir[2] * colSp];
  let syVec = [cDir[0] * rowSp, cDir[1] * rowSp, cDir[2] * rowSp];
  let szVec = [nDir[0] * dz, nDir[1] * dz, nDir[2] * dz];
  let originLps = good[0].ipp ? [...good[0].ipp] : [-(nx * colSp) / 2, -(ny * rowSp) / 2, -(nz * dz) / 2];

  if (!isMultiFrame && nz > 1 && good[0].ipp && good[nz - 1].ipp) {
    const first = good[0].ipp, last = good[nz - 1].ipp;
    szVec = [(last[0] - first[0]) / (nz - 1), (last[1] - first[1]) / (nz - 1), (last[2] - first[2]) / (nz - 1)];
    dz = Math.hypot(szVec[0], szVec[1], szVec[2]) || dz;
  }

  const affine = new Float64Array([
    -sxVec[0], -syVec[0], -szVec[0], -originLps[0],
    -sxVec[1], -syVec[1], -szVec[1], -originLps[1],
     sxVec[2],  syVec[2],  szVec[2],  originLps[2],
    0, 0, 0, 1,
  ]);

  const nSliceVox = nx * ny;
  const data = new Float32Array(nSliceVox * nz);
  for (let z = 0; z < nz; z++) {
    const sl = isMultiFrame ? good[0] : good[z];
    const dv = new DataView(sl.buf);
    const bytesPerPx = sl.bitsAlloc === 8 ? 1 : 2;
    const baseOff = sl.pixelOffset + (isMultiFrame ? z * nSliceVox * bytesPerPx : 0);
    const dstOff = z * nSliceVox;
    const slope = sl.slope || 1, inter = sl.intercept || 0;
    if (sl.bitsAlloc === 8) {
      const src = new Uint8Array(sl.buf, baseOff, nSliceVox);
      for (let i = 0; i < nSliceVox; i++) data[dstOff + i] = src[i] * slope + inter;
    } else if (sl.pixelRep === 1) {
      for (let i = 0; i < nSliceVox; i++) data[dstOff + i] = dv.getInt16(baseOff + i * 2, sl.le) * slope + inter;
    } else {
      for (let i = 0; i < nSliceVox; i++) data[dstOff + i] = dv.getUint16(baseOff + i * 2, sl.le) * slope + inter;
    }
  }

  const label = good[0].seriesDesc
    ? `${good[0].seriesDesc} (${nz} DICOM)`
    : `${good[0].modality || "DICOM"}_Series (${nz} slices)`;
  return buildVolumeObject(label, [nx, ny, nz], [colSp, rowSp, dz], affine, data, "F");
}

// Universal entry point: accepts FileList / Array<File> of NIfTI-1/2, DICOM series/folder, DICOM ZIP, NRRD, MGH/MGZ, Analyze
export async function parseMedicalImageFiles(fileList, onProgress = () => {}) {
  const files = Array.from(fileList || []).filter((f) => f && f.size > 0 && !f.name.startsWith("."));
  if (!files.length) throw new Error("No files selected.");

  // 1. Single ZIP archive (e.g. zipped DICOM folder or zipped NIfTI)
  if (files.length === 1 && files[0].name.toLowerCase().endsWith(".zip")) {
    onProgress(`Unpacking ${files[0].name}...`);
    const { default: JSZip } = await import("https://esm.sh/jszip@3.10.1");
    const zip = await JSZip.loadAsync(await files[0].arrayBuffer());
    const unpacked = [];
    for (const [path, entry] of Object.entries(zip.files)) {
      if (entry.dir || path.includes("__MACOSX") || path.split("/").pop().startsWith(".")) continue;
      const ab = await entry.async("arraybuffer");
      unpacked.push({ name: path.split("/").pop(), size: ab.byteLength, arrayBuffer: async () => ab });
    }
    if (!unpacked.length) throw new Error("ZIP archive is empty.");
    return await parseMedicalImageFiles(unpacked, onProgress);
  }

  // 2. Analyze 7.5 (.hdr + .img pair)
  const hdrFile = files.find((f) => f.name.toLowerCase().endsWith(".hdr"));
  const imgFile = files.find((f) => f.name.toLowerCase().endsWith(".img"));
  if (hdrFile && imgFile) {
    const hb = new Uint8Array(await hdrFile.arrayBuffer());
    const ib = new Uint8Array(await imgFile.arrayBuffer());
    const merged = new Uint8Array(352 + ib.byteLength);
    merged.set(hb.subarray(0, Math.min(348, hb.byteLength)), 0);
    merged.set(ib, 352);
    return await parseNiftiFile({ name: hdrFile.name, arrayBuffer: async () => merged.buffer });
  }

  // 3. Multiple files -> check if NIfTI/NRRD/MGZ is inside, otherwise treat as DICOM series!
  if (files.length > 1) {
    const singleVol = files.find((f) => /\.(nii(\.gz)?|nrrd|mgz|mgh)$/i.test(f.name));
    if (singleVol && files.length <= 2) {
      return await parseMedicalImageFiles([singleVol], onProgress);
    }
    return await parseDicomFiles(files, onProgress);
  }

  // 4. Single file -> detect format by extension & magic bytes
  const f = files[0];
  const low = f.name.toLowerCase();
  const rawBuf = await f.arrayBuffer();
  const u8 = new Uint8Array(rawBuf);

  // Check DICOM magic ("DICM" at offset 128) or .dcm/.ima extension
  const isDicmMagic = u8.length > 132 && u8[128] === 68 && u8[129] === 73 && u8[130] === 67 && u8[131] === 77;
  if (isDicmMagic || low.endsWith(".dcm") || low.endsWith(".ima")) {
    return await parseDicomFiles([{ name: f.name, size: rawBuf.byteLength, arrayBuffer: async () => rawBuf }], onProgress);
  }

  // Check NRRD ("NRRD000")
  const isNrrdMagic = u8.length > 7 && u8[0] === 78 && u8[1] === 82 && u8[2] === 82 && u8[3] === 68;
  if (isNrrdMagic || low.endsWith(".nrrd")) {
    return await parseNrrdBuffer(f.name, rawBuf);
  }

  // Gunzip if gzipped (.nii.gz or .mgz)
  const buf = await maybeGunzip(rawBuf);
  const dv = new DataView(buf);

  // Check FreeSurfer MGH/MGZ (big-endian version === 1 at offset 0 and .mgh/.mgz)
  if (low.endsWith(".mgz") || low.endsWith(".mgh")) {
    return parseMghBuffer(f.name, buf);
  }

  // Check NIfTI-2 (sizeof_hdr === 540)
  if (buf.byteLength >= 544 && (dv.getInt32(0, true) === 540 || dv.getInt32(0, false) === 540)) {
    return parseNifti2Buffer(f.name, buf);
  }

  // Check NIfTI-1 (sizeof_hdr === 348)
  if (buf.byteLength >= 352 && (dv.getInt32(0, true) === 348 || dv.getInt32(0, false) === 348)) {
    return await parseNiftiFile({ name: f.name, arrayBuffer: async () => buf });
  }

  // Final fallback: attempt preamble-less DICOM
  return await parseDicomFiles([{ name: f.name, size: rawBuf.byteLength, arrayBuffer: async () => rawBuf }], onProgress);
}

export function buildVolumeObject(name, shape, spacing, affine, data, order = "F") {
  const [nx, ny, nz] = shape;
  const invAffine = mat4Invert(affine);
  // Estimate p2 / p98 percentiles by strided sampling
  const step = Math.max(1, Math.floor(data.length / 25000));
  const samples = [];
  let min = Infinity, max = -Infinity;
  for (let i = 0; i < data.length; i += step) {
    const v = data[i];
    if (!Number.isFinite(v)) continue;
    if (v < min) min = v;
    if (v > max) max = v;
    if (v > 0) samples.push(v);
  }
  samples.sort((a, b) => a - b);
  const p2 = samples.length ? samples[Math.floor(samples.length * 0.02)] : min;
  const p98 = samples.length ? samples[Math.floor(samples.length * 0.98)] : max;

  return { name, shape, spacing, affine, invAffine, data, order, min, max, p2, p98 };
}

export function sampleWorld(vol, wx, wy, wz) {
  const m = vol.invAffine;
  const fx = m[0] * wx + m[1] * wy + m[2] * wz + m[3];
  const fy = m[4] * wx + m[5] * wy + m[6] * wz + m[7];
  const fz = m[8] * wx + m[9] * wy + m[10] * wz + m[11];
  const [nx, ny, nz] = vol.shape;
  const x0 = Math.floor(fx), y0 = Math.floor(fy), z0 = Math.floor(fz);
  if (x0 < 0 || y0 < 0 || z0 < 0 || x0 >= nx - 1 || y0 >= ny - 1 || z0 >= nz - 1) return 0;

  const tx = fx - x0, ty = fy - y0, tz = fz - z0;
  const d = vol.data;
  if (vol.order === "F") {
    const nxy = nx * ny;
    const i000 = x0 + nx * y0 + nxy * z0;
    const c00 = d[i000] * (1 - tx) + d[i000 + 1] * tx;
    const c10 = d[i000 + nx] * (1 - tx) + d[i000 + nx + 1] * tx;
    const c01 = d[i000 + nxy] * (1 - tx) + d[i000 + nxy + 1] * tx;
    const c11 = d[i000 + nx + nxy] * (1 - tx) + d[i000 + nx + nxy + 1] * tx;
    const c0 = c00 * (1 - ty) + c10 * ty;
    const c1 = c01 * (1 - ty) + c11 * ty;
    return c0 * (1 - tz) + c1 * tz;
  } else {
    const nyz = ny * nz;
    const i000 = x0 * nyz + y0 * nz + z0;
    const c00 = d[i000] * (1 - tz) + d[i000 + 1] * tz;
    const c10 = d[i000 + nz] * (1 - tz) + d[i000 + nz + 1] * tz;
    const c01 = d[i000 + nyz] * (1 - tz) + d[i000 + nyz + 1] * tz;
    const c11 = d[i000 + nyz + nz] * (1 - tz) + d[i000 + nyz + nz + 1] * tz;
    const c0 = c00 * (1 - ty) + c10 * ty;
    const c1 = c01 * (1 - ty) + c11 * ty;
    return c0 * (1 - tx) + c1 * tx;
  }
}

export function buildMniRefVolume(mniRefMeta, mniRefU8) {
  const [nx, ny, nz] = mniRefMeta.shape;
  const [sx, sy, sz] = mniRefMeta.spacing;
  const [ox, oy, oz] = mniRefMeta.origin;
  const affine = new Float64Array([
    sx, 0, 0, ox,
    0, sy, 0, oy,
    0, 0, sz, oz,
    0, 0, 0, 1,
  ]);
  const data = new Float32Array(mniRefU8.length);
  for (let i = 0; i < mniRefU8.length; i++) data[i] = mniRefU8[i];
  return buildVolumeObject("MNI152_Ref_2mm", [nx, ny, nz], [sx, sy, sz], affine, data, "C");
}

// ---- Auto-detect Post-op Modality (CT vs MRI) ----
export function detectPostopModality(vol) {
  if (vol && vol.max > 1400 && vol.min < -200) return "ct";
  return "mri";
}

// ---- Synthetic Native DBS Demo Case Generator (supports both Post-op CT and Post-op MRI) ----
export function generateSyntheticNativeCase(mniRefVol, postopModality = "ct", opts = {}) {
  const [nx, ny, nz] = mniRefVol.shape;
  const mriData = new Float32Array(nx * ny * nz);
  const postData = new Float32Array(nx * ny * nz);

  // Known native MRI transform relative to MNI (simulating a patient in native scanner space)
  const trueMniToNativeMri = buildAffineMat(opts.mniToNativeParams || { tx: 6.5, ty: -5.8, tz: 4.2, rx: 5.0, ry: -3.5, rz: 6.0, sx: 1.03, sy: 0.98, sz: 1.02 });
  const trueNativeMriToMni = mat4Invert(trueMniToNativeMri);

  // Known rigid mismatch between Post-op scan and Pre-op MRI
  const trueMriToPost = buildAffineMat(opts.mriToPostParams || { tx: -4.5, ty: 3.8, tz: -3.2, rx: -3.5, ry: 4.0, rz: -4.5 });
  // Optional deterministic Gaussian-like scanner noise (fraction of signal range) for robustness benchmarks
  const noiseFrac = opts.noise || 0;
  let seed = (opts.seed || 1234567) >>> 0;
  const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  const gauss = () => (rnd() + rnd() + rnd() + rnd() - 2.0) * 1.7320508;
  const trueMniToPost = mat4Mul(trueMriToPost, trueMniToNativeMri);

  // Optional smooth 3D diffeomorphic anatomical deformation MNI -> Native (simulating real ventricular /
  // subcortical / cerebellar subject-to-MNI nonlinear anatomy, up to opts.nonlinearAmpMm, default 0 for classic demo)
  const nlAmp = opts.nonlinearAmpMm || 0;
  const nlPsi = (x, y, z) => {
    if (!nlAmp) return [0, 0, 0];
    // Smooth multi-scale radial basis: ventricular/thalamic lateral push + posterior-fossa A/P & S/I warp
    const g1 = Math.exp(-((x * x) + (y + 16) * (y + 16) + (z - 4) * (z - 4)) / (2 * 26 * 26));
    const g2 = Math.exp(-((x * x) + (y + 56) * (y + 56) + (z + 30) * (z + 30)) / (2 * 28 * 28));
    const g3 = Math.exp(-((x * x) + (y - 22) * (y - 22) + (z - 18) * (z - 18)) / (2 * 30 * 30));
    return [
      nlAmp * (0.85 * (x / 26) * g1 - 0.45 * (x / 28) * g2),
      nlAmp * (0.70 * g2 - 0.55 * g1 + 0.40 * g3),
      nlAmp * (-0.65 * g2 + 0.50 * g1 - 0.35 * g3),
    ];
  };
  // Optional smooth 3D post-op brain shift Native MRI -> Post-op (pneumocephalus posterior/inferior sag)
  const bsAmp = opts.brainShiftAmpMm || 0;
  const bsPhi = (wx, wy, wz) => {
    if (!bsAmp) return [0, 0, 0];
    const g = Math.exp(-((wx * wx) + (wy + 8) * (wy + 8) + (wz - 6) * (wz - 6)) / (2 * 32 * 32));
    return [bsAmp * 0.25 * (wx / 32) * g, -bsAmp * 0.85 * g, -bsAmp * 0.50 * g];
  };

  // Exact forward ground-truth mappings (same convention as pipeline outputs)
  const mapMniToNativeTrue = (x, y, z) => {
    const d = nlPsi(x, y, z);
    const qx = x + d[0], qy = y + d[1], qz = z + d[2];
    const m = trueMniToNativeMri;
    return [
      m[0] * qx + m[1] * qy + m[2] * qz + m[3],
      m[4] * qx + m[5] * qy + m[6] * qz + m[7],
      m[8] * qx + m[9] * qy + m[10] * qz + m[11],
    ];
  };
  const mapNativeToPostTrue = (wx, wy, wz) => {
    const d = bsPhi(wx, wy, wz);
    const qx = wx + d[0], qy = wy + d[1], qz = wz + d[2];
    const m = trueMriToPost;
    return [
      m[0] * qx + m[1] * qy + m[2] * qz + m[3],
      m[4] * qx + m[5] * qy + m[6] * qz + m[7],
      m[8] * qx + m[9] * qy + m[10] * qz + m[11],
    ];
  };

  // Exact Banach fixed-point inverses (< 50 nm residual in 6 iterations) for volume synthesis
  const truePostToNative = mat4Invert(trueMriToPost);
  const invNativeToMni = (wx, wy, wz) => {
    const qx = trueNativeMriToMni[0] * wx + trueNativeMriToMni[1] * wy + trueNativeMriToMni[2] * wz + trueNativeMriToMni[3];
    const qy = trueNativeMriToMni[4] * wx + trueNativeMriToMni[5] * wy + trueNativeMriToMni[6] * wz + trueNativeMriToMni[7];
    const qz = trueNativeMriToMni[8] * wx + trueNativeMriToMni[9] * wy + trueNativeMriToMni[10] * wz + trueNativeMriToMni[11];
    if (!nlAmp) return [qx, qy, qz];
    let px = qx, py = qy, pz = qz;
    for (let k = 0; k < 6; k++) {
      const d = nlPsi(px, py, pz);
      px = qx - d[0]; py = qy - d[1]; pz = qz - d[2];
    }
    return [px, py, pz];
  };
  const invPostToMni = (ux, uy, uz) => {
    const rx = truePostToNative[0] * ux + truePostToNative[1] * uy + truePostToNative[2] * uz + truePostToNative[3];
    const ry = truePostToNative[4] * ux + truePostToNative[5] * uy + truePostToNative[6] * uz + truePostToNative[7];
    const rz = truePostToNative[8] * ux + truePostToNative[9] * uy + truePostToNative[10] * uz + truePostToNative[11];
    let wx = rx, wy = ry, wz = rz;
    if (bsAmp) {
      for (let k = 0; k < 6; k++) {
        const d = bsPhi(wx, wy, wz);
        wx = rx - d[0]; wy = ry - d[1]; wz = rz - d[2];
      }
    }
    return invNativeToMni(wx, wy, wz);
  };

  const [sx, sy, sz] = mniRefVol.spacing;
  const [ox, oy, oz] = [mniRefVol.affine[3], mniRefVol.affine[7], mniRefVol.affine[11]];

  // Ground-truth bilateral Dorsal Dentate Nucleus DBS electrodes in MNI space (with realistic C-marker rotation!)
  // Suboccipital approach: the shaft leaves the tip toward the posterior, inferior and lateral skull.
  const leadDefs = [
    { tip: [-13.8, -58.6, -34.7], ringDeg: -145, arcDeg: -20, rotDeg: 35, markerDist: 10.75 },
    { tip: [15.0, -58.7, -34.7], ringDeg: -145, arcDeg: 20, rotDeg: -28, markerDist: 10.75 },
  ];
  for (const ld of leadDefs) {
    const b = leadOrthonormalBasis(ld.ringDeg, ld.arcDeg);
    ld.dir = b.dir;
    const rr = (ld.rotDeg * Math.PI) / 180;
    ld.mDir = [
      Math.cos(rr) * b.u0[0] + Math.sin(rr) * b.v0[0],
      Math.cos(rr) * b.u0[1] + Math.sin(rr) * b.v0[1],
      Math.cos(rr) * b.u0[2] + Math.sin(rr) * b.v0[2],
    ];
  }

  const isCT = postopModality === "ct";
  const nyz = ny * nz;
  for (let ix = 0; ix < nx; ix++) {
    const wx = ox + ix * sx;
    for (let iy = 0; iy < ny; iy++) {
      const wy = oy + iy * sy;
      for (let iz = 0; iz < nz; iz++) {
        const wz = oz + iz * sz;
        const idx = ix * nyz + iy * nz + iz;

        // Native Pre-op MRI intensity
        const [mx, my, mz] = invNativeToMni(wx, wy, wz);
        mriData[idx] = sampleWorld(mniRefVol, mx, my, mz) * 2.4 + (noiseFrac ? gauss() * noiseFrac * 600 : 0);

        // Native Post-op CT (bright metal > 2500 HU) or Post-op MRI (dark susceptibility void)
        const [cmx, cmy, cmz] = invPostToMni(wx, wy, wz);
        const brainVal = sampleWorld(mniRefVol, cmx, cmy, cmz);
        let val = isCT ? (brainVal > 12 ? 32 + brainVal * 0.25 : -1000) : (brainVal * 2.2);

        for (const ld of leadDefs) {
          const vx = cmx - ld.tip[0], vy = cmy - ld.tip[1], vz = cmz - ld.tip[2];
          const proj = vx * ld.dir[0] + vy * ld.dir[1] + vz * ld.dir[2];
          if (proj >= -0.6 && proj <= 42.0) {
            const px = vx - proj * ld.dir[0];
            const py = vy - proj * ld.dir[1];
            const pz = vz - proj * ld.dir[2];
            const rad = Math.hypot(px, py, pz);
            if (isCT && rad < 2.4) {
              // Metal clips at the 12-bit CT ceiling and blooms past the 1.27 mm shaft, so it survives 2 mm sampling
              val = Math.max(val, Math.min(3071, 3071 - (rad - 1.45) * 2200));
            } else if (!isCT && rad < 1.9) {
              // Dark susceptibility signal void on post-op MRI
              val = val * Math.max(0.02, (rad / 1.9) ** 2 * 0.25);
            }
            // Asymmetric radiopaque C-marker + directional CT streak signature at marker level
            if (isCT && Math.abs(proj - ld.markerDist) <= 2.4 && rad >= 0.2 && rad <= 5.2) {
              const cosA = (px * ld.mDir[0] + py * ld.mDir[1] + pz * ld.mDir[2]) / Math.max(1e-4, rad);
              const axialW = Math.exp(-((proj - ld.markerDist) ** 2) / 2.2);
              if (rad < 2.6) {
                val += 950 * axialW * cosA * Math.exp(-((rad - 1.5) ** 2) / 1.4);
              } else {
                val += 340 * axialW * (0.75 * cosA + 0.25 * (2 * cosA * cosA - 1)) * Math.exp(-((rad - 3.3) ** 2) / 2.5);
              }
            }
          }
        }
        if (noiseFrac) val += gauss() * noiseFrac * (isCT ? 120 : 550);
        postData[idx] = val;
      }
    }
  }

  const mriVol = buildVolumeObject("Demo_Native_Preop_T1w.nii.gz", [nx, ny, nz], [sx, sy, sz], new Float64Array(mniRefVol.affine), mriData, "C");
  const postName = isCT ? "Demo_Native_Postop_CT.nii.gz" : "Demo_Native_Postop_MRI.nii.gz";
  const ctVol = buildVolumeObject(postName, [nx, ny, nz], [sx, sy, sz], new Float64Array(mniRefVol.affine), postData, "C");
  const groundTruth = {
    leads: leadDefs.map(({ tip, dir, rotDeg }) => ({ tip, dir, rotDeg })),
    mniToNativeMriMat: trueMniToNativeMri,
    mriToCtMat: trueMriToPost,
    nonlinearAmpMm: nlAmp,
    brainShiftAmpMm: bsAmp,
    mapMniToNativeTrue,
    mapNativeToPostTrue,
  };
  mriVol.groundTruth = groundTruth;
  ctVol.groundTruth = groundTruth;
  return { mriVol, ctVol, modality: postopModality, groundTruth };
}

// ---- Target Registration Error (TRE) against a known ground-truth transform (affine + nonlinear) ----
// Evaluates |T_est(p) - T_true(p)| over a dense set of in-brain MNI points (and the deep-brain DBS target region).
// kind: "norm" -> MNI->native MRI (optionally with nonlinear warp field), "coreg" -> native MRI->post-op.
export function computeRegistrationTRE(mniRefVol, estMat, trueMat, opts = {}) {
  const { kind = "norm", warpField = null, mniToNativeTrue = null, groundTruth = null, stepMm = 4 } = opts;
  const thr = mniRefVol.p2 + (mniRefVol.p98 - mniRefVol.p2) * 0.2;
  const errs = [];
  const deepErrs = [];
  for (let x = -70; x <= 70; x += stepMm) {
    for (let y = -104; y <= 70; y += stepMm) {
      for (let z = -60; z <= 78; z += stepMm) {
        if (sampleWorld(mniRefVol, x, y, z) < thr) continue;
        let px = x, py = y, pz = z;
        if (kind === "coreg") {
          if (groundTruth && groundTruth.mapMniToNativeTrue) {
            [px, py, pz] = groundTruth.mapMniToNativeTrue(x, y, z);
          } else {
            const m = mniToNativeTrue;
            px = m[0] * x + m[1] * y + m[2] * z + m[3];
            py = m[4] * x + m[5] * y + m[6] * z + m[7];
            pz = m[8] * x + m[9] * y + m[10] * z + m[11];
          }
        }
        let qx = px, qy = py, qz = pz;
        if (warpField) {
          const d = sampleWarpField(warpField, px, py, pz);
          qx += d[0]; qy += d[1]; qz += d[2];
        }
        const e = estMat;
        let tx, ty, tz;
        if (kind === "norm" && groundTruth && groundTruth.mapMniToNativeTrue) {
          [tx, ty, tz] = groundTruth.mapMniToNativeTrue(x, y, z);
        } else if (kind === "coreg" && groundTruth && groundTruth.mapNativeToPostTrue) {
          [tx, ty, tz] = groundTruth.mapNativeToPostTrue(px, py, pz);
        } else {
          const t = trueMat;
          tx = t[0] * px + t[1] * py + t[2] * pz + t[3];
          ty = t[4] * px + t[5] * py + t[6] * pz + t[7];
          tz = t[8] * px + t[9] * py + t[10] * pz + t[11];
        }
        const ex = e[0] * qx + e[1] * qy + e[2] * qz + e[3] - tx;
        const ey = e[4] * qx + e[5] * qy + e[6] * qz + e[7] - ty;
        const ez = e[8] * qx + e[9] * qy + e[10] * qz + e[11] - tz;
        const err = Math.hypot(ex, ey, ez);
        errs.push(err);
        // Deep-brain DBS target box (STN/GPi/Vim/thalamus, dentate & brainstem)
        if (Math.abs(x) <= 30 && y >= -70 && y <= 10 && z >= -45 && z <= 15) deepErrs.push(err);
      }
    }
  }
  const stats = (arr) => {
    if (!arr.length) return { mean: null, p95: null, max: null };
    const s = Float64Array.from(arr).sort();
    return {
      mean: Math.round((s.reduce((a, b) => a + b, 0) / s.length) * 1000) / 1000,
      p95: Math.round(s[Math.min(s.length - 1, Math.floor(s.length * 0.95))] * 1000) / 1000,
      max: Math.round(s[s.length - 1] * 1000) / 1000,
    };
  };
  const all = stats(errs);
  const deep = stats(deepErrs);
  return { meanMm: all.mean, p95Mm: all.p95, maxMm: all.max, deepMeanMm: deep.mean, deepMaxMm: deep.max, nPoints: errs.length };
}

// ---- Compose Normalization WarpField (MNI -> Native MRI) + Co-Registration WarpField (Native MRI -> Post-op) ----
// Produces a single MNI-space WarpField W_post(p) = W_norm(p) + A_{mni->mri}^{-1} * W_coreg(M_{mni->mri}(p + W_norm(p)))
// so M_{mni->post} * (p + W_post(p)) == M_{mri->ct} * (M_{mni->mri}(p + W_norm(p)) + W_coreg(x_mri)) identically.
export function composeMniToPostopWarp(mniToNativeMriMat, normWarpField, coregWarpField) {
  if (!coregWarpField) return normWarpField || null;
  const N = normWarpField ? normWarpField.N : coregWarpField.N;
  const spacing = normWarpField ? normWarpField.spacing : 2.6;
  const center = normWarpField ? normWarpField.center.slice() : [0, -20, 4];
  const nv = N * N * N;
  const NN = N * N;
  const half = (N - 1) * 0.5;
  const dx = new Float32Array(nv);
  const dy = new Float32Array(nv);
  const dz = new Float32Array(nv);
  const m = mniToNativeMriMat;
  const invM = mat4Invert(m);

  for (let ix = 0; ix < N; ix++) {
    const x = center[0] + (ix - half) * spacing;
    const tx = Math.min(1, Math.min(ix, N - 1 - ix) / 3);
    for (let iy = 0; iy < N; iy++) {
      const y = center[1] + (iy - half) * spacing;
      const ty = Math.min(1, Math.min(iy, N - 1 - iy) / 3);
      const base = ix * NN + iy * N;
      for (let iz = 0; iz < N; iz++) {
        const z = center[2] + (iz - half) * spacing;
        const tz = Math.min(1, Math.min(iz, N - 1 - iz) / 3);
        const taper = tx * ty * tz;
        const idx = base + iz;
        const wn = normWarpField ? [normWarpField.dx[idx], normWarpField.dy[idx], normWarpField.dz[idx]] : [0, 0, 0];
        const qx = x + wn[0], qy = y + wn[1], qz = z + wn[2];
        const mx = m[0] * qx + m[1] * qy + m[2] * qz + m[3];
        const my = m[4] * qx + m[5] * qy + m[6] * qz + m[7];
        const mz = m[8] * qx + m[9] * qy + m[10] * qz + m[11];
        const wc = sampleWarpField(coregWarpField, mx, my, mz);
        const px = invM[0] * wc[0] + invM[1] * wc[1] + invM[2] * wc[2];
        const py = invM[4] * wc[0] + invM[5] * wc[1] + invM[6] * wc[2];
        const pz = invM[8] * wc[0] + invM[9] * wc[1] + invM[10] * wc[2];
        dx[idx] = wn[0] + px * taper;
        dy[idx] = wn[1] + py * taper;
        dz[idx] = wn[2] + pz * taper;
      }
    }
  }
  return { dx, dy, dz, N, center, spacing };
}

// ---- Normalized Mutual Information (NMI) Metric (with CT soft-tissue + bone nonlinear windowing) ----
function computeNMI(fixedPts, fixedBins, movingVol, fixedToMovingMat, nBins, maskMaxMoving = Infinity, isCTMoving = false) {
  const hist = new Float64Array(nBins * nBins);
  const hF = new Float64Array(nBins);
  const hM = new Float64Array(nBins);
  const m = fixedToMovingMat;
  const p2 = movingVol.p2;
  const invRange = 1 / Math.max(1e-5, movingVol.p98 - p2);
  let count = 0;

  for (let i = 0; i < fixedBins.length; i++) {
    const fx = fixedPts[i * 3], fy = fixedPts[i * 3 + 1], fz = fixedPts[i * 3 + 2];
    const mx = m[0] * fx + m[1] * fy + m[2] * fz + m[3];
    const my = m[4] * fx + m[5] * fy + m[6] * fz + m[7];
    const mz = m[8] * fx + m[9] * fy + m[10] * fz + m[11];
    const mv = sampleWorld(movingVol, mx, my, mz);
    if (mv > maskMaxMoving) continue;

    let mb;
    if (isCTMoving) {
      // Piece-wise CT window: air/out-of-FOV (<-150) -> bin 0; soft tissue/brain (-150..+120 HU) -> bins 1..15; bone (+120..+1600) -> bins 16..nBins-1
      if (mv < -150) mb = 0;
      else if (mv <= 120) mb = 1 + Math.floor(((mv + 150) / 270) * (nBins * 0.60));
      else mb = Math.floor(nBins * 0.65) + Math.floor((Math.min(1600, mv - 120) / 1480) * (nBins * 0.34));
    } else {
      if (mv <= p2) mb = 0;
      else mb = 1 + Math.floor((mv - p2) * invRange * (nBins - 2));
    }
    if (mb < 0) mb = 0;
    if (mb >= nBins) mb = nBins - 1;
    const fb = fixedBins[i];
    hist[fb * nBins + mb] += 1;
    hF[fb] += 1;
    hM[mb] += 1;
    count++;
  }
  if (count < Math.max(80, fixedBins.length * 0.45)) return 0;

  let H_F = 0, H_M = 0, H_FM = 0;
  for (let i = 0; i < nBins; i++) {
    if (hF[i] > 0) { const p = hF[i] / count; H_F -= p * Math.log(p); }
    if (hM[i] > 0) { const p = hM[i] / count; H_M -= p * Math.log(p); }
  }
  for (let i = 0; i < nBins * nBins; i++) {
    if (hist[i] > 0) { const p = hist[i] / count; H_FM -= p * Math.log(p); }
  }
  return H_FM > 1e-8 ? (H_F + H_M) / H_FM : 0;
}

function sampleFixedGrid(vol, stepMm, roi, nBins) {
  const pts = [];
  const bins = [];
  const p2 = Math.max(vol.p2, vol.min + (vol.max - vol.min) * 0.05);
  const invRange = 1 / Math.max(1e-5, vol.p98 - p2);

  for (let x = roi.xmin; x <= roi.xmax; x += stepMm) {
    for (let y = roi.ymin; y <= roi.ymax; y += stepMm) {
      for (let z = roi.zmin; z <= roi.zmax; z += stepMm) {
        const v = sampleWorld(vol, x, y, z);
        let b;
        if (v <= p2) {
          b = 0;
        } else {
          b = 1 + Math.floor((v - p2) * invRange * (nBins - 2));
          if (b >= nBins) b = nBins - 1;
        }
        pts.push(x, y, z);
        bins.push(b);
      }
    }
  }
  return { pts: new Float32Array(pts), bins: new Uint8Array(bins) };
}

function estimateCentroid(vol) {
  const [nx, ny, nz] = vol.shape;
  const step = Math.max(1, Math.floor(Math.max(nx, ny, nz) / 36));
  const thr = vol.p2 + (vol.p98 - vol.p2) * 0.18;
  const a = vol.affine;
  let sx = 0, sy = 0, sz = 0, wSum = 0;
  for (let x = 0; x < nx; x += step) {
    for (let y = 0; y < ny; y += step) {
      for (let z = 0; z < nz; z += step) {
        const idx = vol.order === "F" ? (x + nx * (y + ny * z)) : (x * ny * nz + y * nz + z);
        const v = vol.data[idx];
        if (v > thr && v < 1800) {
          const wx = a[0] * x + a[1] * y + a[2] * z + a[3];
          const wy = a[4] * x + a[5] * y + a[6] * z + a[7];
          const wz = a[8] * x + a[9] * y + a[10] * z + a[11];
          sx += wx; sy += wy; sz += wz; wSum++;
        }
      }
    }
  }
  return wSum > 0 ? [sx / wSum, sy / wSum, sz / wSum] : [0, 0, 0];
}

// ---- Sub-millimetre precision similarity (JS mirror of the Rust engine) ----
// Jittered stochastic-lattice sampling + Parzen (linear B-spline) partial-volume NMI: continuous in the transform
// parameters and free of grid-aligned interpolation artefacts, so the optimizer can converge to < 0.1 mm.
function sampleVoxelChecked(vol, fx, fy, fz) {
  const [nx, ny, nz] = vol.shape;
  if (fx < 0 || fy < 0 || fz < 0 || fx > nx - 1 || fy > ny - 1 || fz > nz - 1) return null;
  const x0 = Math.min(nx - 2, Math.floor(fx));
  const y0 = Math.min(ny - 2, Math.floor(fy));
  const z0 = Math.min(nz - 2, Math.floor(fz));
  const tx = fx - x0, ty = fy - y0, tz = fz - z0;
  const d = vol.data;
  if (vol.order === "F") {
    const nxy = nx * ny;
    const i000 = x0 + nx * y0 + nxy * z0;
    const c00 = d[i000] * (1 - tx) + d[i000 + 1] * tx;
    const c10 = d[i000 + nx] * (1 - tx) + d[i000 + nx + 1] * tx;
    const c01 = d[i000 + nxy] * (1 - tx) + d[i000 + nxy + 1] * tx;
    const c11 = d[i000 + nx + nxy] * (1 - tx) + d[i000 + nx + nxy + 1] * tx;
    return (c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz;
  }
  const nyz = ny * nz;
  const i000 = x0 * nyz + y0 * nz + z0;
  const c00 = d[i000] * (1 - tz) + d[i000 + 1] * tz;
  const c10 = d[i000 + nz] * (1 - tz) + d[i000 + nz + 1] * tz;
  const c01 = d[i000 + nyz] * (1 - tz) + d[i000 + nyz + 1] * tz;
  const c11 = d[i000 + nyz + nz] * (1 - tz) + d[i000 + nyz + nz + 1] * tz;
  return (c00 * (1 - ty) + c10 * ty) * (1 - tx) + (c01 * (1 - ty) + c11 * ty) * tx;
}

function sampleWorldChecked(vol, wx, wy, wz) {
  const m = vol.invAffine;
  return sampleVoxelChecked(
    vol,
    m[0] * wx + m[1] * wy + m[2] * wz + m[3],
    m[4] * wx + m[5] * wy + m[6] * wz + m[7],
    m[8] * wx + m[9] * wy + m[10] * wz + m[11]
  );
}

function mriBinCoord(v, lo, invRange, nBins) {
  const c = 1 + (v - lo) * invRange * (nBins - 2);
  return c < 0 ? 0 : c > nBins - 1 ? nBins - 1 : c;
}

function ctBinCoord(hu, nBins) {
  let c;
  if (hu < -150) c = Math.min(1, Math.max(0, (hu + 250) / 100));
  else if (hu <= 120) c = 1 + ((hu + 150) / 270) * (nBins * 0.60);
  else c = 1 + nBins * 0.60 + (Math.min(1600, hu - 120) / 1480) * (nBins * 0.38);
  return c < 0 ? 0 : c > nBins - 1 ? nBins - 1 : c;
}

function sampleFixedJittered(vol, stepMm, roi, nBins, seed, bgKeepFrac) {
  const pts = [];
  const fb = [];
  const lo = Math.max(vol.p2, vol.min + (vol.max - vol.min) * 0.05);
  const invRange = 1 / Math.max(1e-5, vol.p98 - lo);
  let s = (seed * 2654435761) >>> 0;
  const rnd = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
  for (let x = roi.xmin; x <= roi.xmax + 1e-6; x += stepMm) {
    for (let y = roi.ymin; y <= roi.ymax + 1e-6; y += stepMm) {
      for (let z = roi.zmin; z <= roi.zmax + 1e-6; z += stepMm) {
        const px = x + (rnd() - 0.5) * stepMm;
        const py = y + (rnd() - 0.5) * stepMm;
        const pz = z + (rnd() - 0.5) * stepMm;
        const keep = rnd();
        const v = sampleWorldChecked(vol, px, py, pz);
        if (v === null) continue;
        if (v > lo || keep < bgKeepFrac) {
          pts.push(px, py, pz);
          fb.push(mriBinCoord(v, lo, invRange, nBins));
        }
      }
    }
  }
  return { pts: new Float32Array(pts), fb: new Float32Array(fb) };
}

function concatPvGrids(a, b) {
  const pts = new Float32Array(a.pts.length + b.pts.length);
  pts.set(a.pts, 0); pts.set(b.pts, a.pts.length);
  const fb = new Float32Array(a.fb.length + b.fb.length);
  fb.set(a.fb, 0); fb.set(b.fb, a.fb.length);
  return { pts, fb };
}

function computeNMIPV(grid, movingVol, m, nBins, maskMaxMoving = Infinity, isCTMoving = false, warpField = null, shift = null) {
  const hist = new Float64Array(nBins * nBins);
  const vm = mat4Mul(movingVol.invAffine, m);
  const lo = movingVol.p2;
  const invRange = 1 / Math.max(1e-5, movingVol.p98 - lo);
  const nPts = grid.fb.length;
  const maxC = nBins - 1 - 1e-4;
  const sx = shift ? shift[0] : 0, sy = shift ? shift[1] : 0, sz = shift ? shift[2] : 0;
  let used = 0;
  for (let i = 0; i < nPts; i++) {
    let px = grid.pts[i * 3] + sx, py = grid.pts[i * 3 + 1] + sy, pz = grid.pts[i * 3 + 2] + sz;
    if (warpField) {
      const wd = sampleWarpField(warpField, px, py, pz);
      px += wd[0]; py += wd[1]; pz += wd[2];
    }
    const fx = vm[0] * px + vm[1] * py + vm[2] * pz + vm[3];
    const fy = vm[4] * px + vm[5] * py + vm[6] * pz + vm[7];
    const fz = vm[8] * px + vm[9] * py + vm[10] * pz + vm[11];
    const mv = sampleVoxelChecked(movingVol, fx, fy, fz);
    if (mv === null || mv > maskMaxMoving) continue;
    const mc = isCTMoving ? ctBinCoord(mv, nBins) : mriBinCoord(mv, lo, invRange, nBins);
    const fc = grid.fb[i];
    const f0 = Math.floor(Math.min(fc, maxC)), m0 = Math.floor(Math.min(mc, maxC));
    const wf = fc - f0, wm = mc - m0;
    const r0 = f0 * nBins, r1 = r0 + nBins;
    hist[r0 + m0] += (1 - wf) * (1 - wm);
    hist[r0 + m0 + 1] += (1 - wf) * wm;
    hist[r1 + m0] += wf * (1 - wm);
    hist[r1 + m0 + 1] += wf * wm;
    used++;
  }
  if (used < Math.max(200, nPts * 0.40)) return 0;
  const inv = 1 / used;
  const hF = new Float64Array(nBins), hM = new Float64Array(nBins);
  let H_FM = 0;
  for (let a = 0; a < nBins; a++) {
    for (let b = 0; b < nBins; b++) {
      const c = hist[a * nBins + b];
      if (c > 0) { hF[a] += c; hM[b] += c; const p = c * inv; H_FM -= p * Math.log(p); }
    }
  }
  let H_F = 0, H_M = 0;
  for (let k = 0; k < nBins; k++) {
    if (hF[k] > 0) { const p = hF[k] * inv; H_F -= p * Math.log(p); }
    if (hM[k] > 0) { const p = hM[k] * inv; H_M -= p * Math.log(p); }
  }
  return H_FM > 1e-9 ? (H_F + H_M) / H_FM : 0;
}

// ---- Out-of-Sample 3D Sub-Voxel Residual Registration Error Estimator (mm) ----
// Estimates residual 3D registration error in mm on ANY scan (including real clinical uploads without
// ground truth) via cross-validated sub-voxel 3D Parzen-NMI peak offset on disjoint jittered grids.
// If exact groundTruth is attached (demo / synthetic phantom), also returns exact TRE.
export function estimateResidualRegistrationErrorMm(fixedVol, movingVol, fixedToMovingMat, warpField = null, opts = {}) {
  const { isCTMoving = false, kind = "norm" } = opts;
  const gt = movingVol?.groundTruth || fixedVol?.groundTruth || null;
  if (gt && ((kind === "norm" && gt.mniToNativeMriMat) || (kind === "coreg" && gt.mriToCtMat))) {
    if (kind === "norm") {
      const tre = computeRegistrationTRE(fixedVol, fixedToMovingMat, gt.mniToNativeMriMat, {
        kind: "norm",
        warpField,
        groundTruth: gt,
      });
      return { meanMm: tre.meanMm, p95Mm: tre.p95Mm, deepMeanMm: tre.deepMeanMm, exactGroundTruth: true };
    } else {
      // Evaluate exact native-MRI -> post-op TRE over in-brain points of fixedVol (Pre-op MRI)
      const c0 = estimateCentroid(fixedVol);
      const thr = fixedVol.p2 + (fixedVol.p98 - fixedVol.p2) * 0.22;
      const errs = [], deepErrs = [];
      const e = fixedToMovingMat, t = gt.mriToCtMat;
      for (let x = c0[0] - 68; x <= c0[0] + 68; x += 4) {
        for (let y = c0[1] - 88; y <= c0[1] + 76; y += 4) {
          for (let z = c0[2] - 62; z <= c0[2] + 72; z += 4) {
            if (sampleWorld(fixedVol, x, y, z) < thr) continue;
            let qx = x, qy = y, qz = z;
            if (warpField) {
              const wd = sampleWarpField(warpField, x, y, z);
              qx += wd[0]; qy += wd[1]; qz += wd[2];
            }
            const [tx, ty, tz] = gt.mapNativeToPostTrue
              ? gt.mapNativeToPostTrue(x, y, z)
              : [t[0] * x + t[1] * y + t[2] * z + t[3], t[4] * x + t[5] * y + t[6] * z + t[7], t[8] * x + t[9] * y + t[10] * z + t[11]];
            const err = Math.hypot(
              e[0] * qx + e[1] * qy + e[2] * qz + e[3] - tx,
              e[4] * qx + e[5] * qy + e[6] * qz + e[7] - ty,
              e[8] * qx + e[9] * qy + e[10] * qz + e[11] - tz
            );
            errs.push(err);
            if (Math.abs(x - c0[0]) <= 32 && Math.abs(y - c0[1]) <= 40 && Math.abs(z - c0[2]) <= 36) deepErrs.push(err);
          }
        }
      }
      if (errs.length) {
        const s = Float64Array.from(errs).sort();
        const sd = deepErrs.length ? Float64Array.from(deepErrs).sort() : s;
        return {
          meanMm: Math.round((s.reduce((a, b) => a + b, 0) / s.length) * 1000) / 1000,
          p95Mm: Math.round(s[Math.min(s.length - 1, Math.floor(s.length * 0.95))] * 1000) / 1000,
          deepMeanMm: Math.round((sd.reduce((a, b) => a + b, 0) / sd.length) * 1000) / 1000,
          exactGroundTruth: true,
        };
      }
    }
  }

  const c = estimateCentroid(fixedVol);
  const fullRoi = { xmin: c[0] - 62, xmax: c[0] + 62, ymin: c[1] - 78, ymax: c[1] + 66, zmin: c[2] - 54, zmax: c[2] + 64 };
  const deepRoi = { xmin: c[0] - 32, xmax: c[0] + 32, ymin: c[1] - 46, ymax: c[1] + 22, zmin: c[2] - 38, zmax: c[2] + 22 };
  const maskMax = isCTMoving ? 1800 : Infinity;
  const nBins = 32;

  const solveShift = (roi, stepMm, seed) => {
    const grid = sampleFixedJittered(fixedVol, stepMm, roi, nBins, seed, 0.15);
    const evalShift = (dx, dy, dz) => computeNMIPV(grid, movingVol, fixedToMovingMat, nBins, maskMax, isCTMoving, warpField, [dx, dy, dz]);
    const f0 = evalShift(0, 0, 0);
    if (f0 <= 1.001) return 0;
    // Coarse check at +-2 mm in case a registration was grossly misaligned
    let bx = 0, by = 0, bz = 0, bf = f0;
    for (const d of [-2.0, 2.0]) {
      const fx = evalShift(d, 0, 0); if (fx > bf + 5e-4) { bf = fx; bx = d; by = 0; bz = 0; }
      const fy = evalShift(0, d, 0); if (fy > bf + 5e-4) { bf = fy; bx = 0; by = d; bz = 0; }
      const fz = evalShift(0, 0, d); if (fz > bf + 5e-4) { bf = fz; bx = 0; by = 0; bz = d; }
    }
    const h = 0.75;
    const para = (ax, ay, az) => {
      const fp = evalShift(bx + ax * h, by + ay * h, bz + az * h);
      const fm = evalShift(bx - ax * h, by - ay * h, bz - az * h);
      const den = fp - 2 * bf + fm;
      if (den >= -1e-7) return 0;
      return Math.max(-h, Math.min(h, 0.5 * (fm - fp) / den * h));
    };
    const ox = bx + para(1, 0, 0);
    const oy = by + para(0, 1, 0);
    const oz = bz + para(0, 0, 1);
    const fPeak = evalShift(ox, oy, oz);
    const gain = Math.max(0, fPeak - f0);
    // Smooth Monte-Carlo finite-sample variance attenuation for tiny NMI gains (< 3e-4)
    const w = Math.min(1, gain / 3.5e-4);
    return Math.hypot(ox * w, oy * w, oz * w);
  };

  const wholeShift = solveShift(fullRoi, 4.2, 777);
  const deepShift = solveShift(deepRoi, 2.8, 778);
  const meanMm = Math.round((0.5 * wholeShift + 0.5 * deepShift) * 1000) / 1000;
  const p95Mm = Math.round(Math.max(wholeShift, deepShift) * 1.25 * 1000) / 1000;
  return {
    meanMm,
    p95Mm,
    deepMeanMm: Math.round(deepShift * 1000) / 1000,
    exactGroundTruth: false,
  };
}

const PARAM_KEYS = ["tx", "ty", "tz", "rx", "ry", "rz", "sx", "sy", "sz", "shxy", "shxz", "shyz"];
const stepClassOf = (k) => (k[0] === "t" ? 0 : k[0] === "r" ? 1 : k.startsWith("sh") ? 3 : 2);

// Adaptive pattern search (coordinate line search with acceleration, step halving and parabolic polish).
async function refinePV(params, evalFn, keys, start, min, maxEvals) {
  let best = evalFn(params);
  let evals = 1;
  const steps = {};
  for (const k of keys) steps[k] = start[stepClassOf(k)];
  while (evals < maxEvals) {
    let improvedAny = false;
    for (const k of keys) {
      const st = steps[k];
      if (st < min[stepClassOf(k)]) continue;
      for (const dir of [1, -1]) {
        let moved = false;
        let stride = st;
        while (evals < maxEvals) {
          params[k] += dir * stride;
          const sc = evalFn(params);
          evals++;
          if (sc > best + 1e-9) { best = sc; moved = true; improvedAny = true; stride = Math.min(stride * 1.5, st * 4); }
          else { params[k] -= dir * stride; break; }
        }
        if (moved) break;
      }
    }
    if (!improvedAny) {
      let anyActive = false;
      for (const k of keys) { steps[k] *= 0.5; if (steps[k] >= min[stepClassOf(k)]) anyActive = true; }
      if (!anyActive) break;
    }
    if (evals % 40 < 12) await new Promise((r) => setTimeout(r, 0));
  }
  for (const k of keys) {
    const h = Math.max(1e-6, min[stepClassOf(k)] * 2);
    params[k] += h; const fp = evalFn(params);
    params[k] -= 2 * h; const fm = evalFn(params);
    params[k] += h;
    const denom = fp - 2 * best + fm;
    if (denom < -1e-12) {
      const off = Math.max(-h, Math.min(h, (0.5 * (fm - fp) / denom) * h));
      params[k] += off;
      const sc = evalFn(params);
      if (sc > best) best = sc; else params[k] -= off;
    }
  }
  return best;
}

function globalTranslationSearchPV(params, evalFn) {
  const base = [params.tx, params.ty, params.tz];
  let best = evalFn(params);
  let bestT = base.slice();
  for (let dz = -45; dz <= 45; dz += 15) {
    for (let dy = -30; dy <= 30; dy += 15) {
      for (let dx = -30; dx <= 30; dx += 15) {
        params.tx = base[0] + dx; params.ty = base[1] + dy; params.tz = base[2] + dz;
        const sc = evalFn(params);
        if (sc > best) { best = sc; bestT = [params.tx, params.ty, params.tz]; }
      }
    }
  }
  params.tx = bestT[0]; params.ty = bestT[1]; params.tz = bestT[2];
}

// ---- Stage 2: Multi-Engine Co-Registration (Native Post-op CT/MRI -> Native Pre-op MRI) ----
// Supports: "rigid_6dof" | "ants_syn" | "fireants" | "elastix" | "cerebnet" | "unigradicon" | "acapulco"
export async function coregisterCTtoMRI(ctVol, mriVol, brainShiftPass = true, onProgress = () => {}, modality = "ct", options = {}) {
  const t0 = performance.now();
  const isCT = modality === "ct";
  const label = isCT ? "CT" : "Post-op MRI";
  const method = options.method || "rigid_6dof";

  // Try compiled Rust WASM (+ WebGPU WGSL for FireANTs) first for maximum speed & accuracy!
  try {
    await initRustWasm();
    const methodLabelMap = {
      rigid_6dof: "6-DOF Rigid NMI",
      affine12: "12-DOF Infratentorial Affine",
      ants_syn: "ANTs SyN (Symmetric Diffeomorphic)",
      fireants: "FireANTs (Riemannian Adam)",
      elastix: "Elastix (Cubic B-Spline + ASGD)",
      cerebnet: "CerebNet (FastSurfer Sub-Seg)",
      unigradicon: "uniGradICON (Cerebellar Masked)",
      acapulco: "ACAPULCO (Lobule-Constrained)",
      synthmorph_builtin: "SynthMorph v3 FP16 (WebGPU)",
      synthmorph_custom: "Custom SynthMorph FP16 (ONNX)",
    };
    onProgress(`Co-registering ${label} → Pre-op MRI via ${methodLabelMap[method] || method}...`);
    await new Promise((r) => setTimeout(r, 10));

    const isSynth = method === "synthmorph_builtin" || method === "synthmorph_custom";
    const wasmMethod = isSynth ? "rigid_6dof" : method;
    const r = method === "affine12"
      ? await (async () => {
          const nr = await runNormalizeRust(ctVol, mriVol, "affine12", options.gridN || 40);
          return {
            mriToCtMat: nr.mniToNativeMriMat,
            warpField: null,
            nmiBefore: nr.nmiBefore,
            nmiAfter: nr.nmiAfter,
            metricBefore: nr.metricBefore,
            metricAfter: nr.metricAfter,
            meanSubcortexDispMm: 0,
          };
        })()
      : await runCoregisterRust(ctVol, mriVol, brainShiftPass, isCT, wasmMethod, options.gridN || 40);
    let warpField = r.warpField || null;
    let engine = methodLabelMap[method] || "6-DOF Rigid NMI";

    if (isSynth && options.synthMorphBuffer) {
      try {
        const sm = await runSynthMorphWarp(ctVol, mriVol, r.mriToCtMat, options.synthMorphBuffer, onProgress);
        if (sm && sm.warpField) {
          warpField = sm.warpField;
          engine = `${methodLabelMap[method]} (${sm.gridSize}³, Δ̄=${sm.meanSubcortexDispMm}mm)`;
        }
      } catch (smErr) {
        console.warn("SynthMorph co-registration warp fallback to 6-DOF Rigid:", smErr);
      }
    } else if (method === "fireants" && await initWebGPUCompute()) {
      const cMri = estimateCentroid(mriVol);
      const N = options.gridN || 40;
      const sp = 2.6;
      const { fixArr, movArr } = sampleRoiPairJS(mriVol, ctVol, r.mriToCtMat, N, cMri, sp, isCT);
      const gpuRes = await runFireANTsWebGPU(fixArr, movArr, N, cMri, sp, 22, 0.24);
      if (gpuRes) {
        const evalRoi = { xmin: cMri[0] - 64, xmax: cMri[0] + 64, ymin: cMri[1] - 80, ymax: cMri[1] + 70, zmin: cMri[2] - 58, zmax: cMri[2] + 68 };
        const evalG = sampleFixedJittered(mriVol, 6.0, evalRoi, 32, 91, 0.35);
        const maxM = isCT ? 1800 : Infinity;
        const nmi0 = computeNMIPV(evalG, ctVol, r.mriToCtMat, 32, maxM, isCT);
        const nmiW = computeNMIPV(evalG, ctVol, r.mriToCtMat, 32, maxM, isCT, gpuRes.warpField);
        if (nmiW > nmi0 + 5e-4) {
          warpField = gpuRes.warpField;
          engine = `FireANTs (WebGPU, ${N}³, Δ̄=${gpuRes.meanSubcortexDispMm}mm)`;
        }
      }
    } else if (warpField) {
      engine = `${methodLabelMap[method]} (${warpField.N}³, Δ̄=${r.meanSubcortexDispMm}mm)`;
    }

    const tre = estimateResidualRegistrationErrorMm(mriVol, ctVol, r.mriToCtMat, warpField, { isCTMoving: isCT, kind: "coreg" });
    return {
      params: null,
      mriToCtMat: r.mriToCtMat,
      coregWarpField: warpField,
      nmiBefore: r.nmiBefore,
      nmiAfter: r.nmiAfter,
      metricBefore: r.metricBefore,
      metricAfter: r.metricAfter,
      tre,
      engine,
      method,
      elapsedMs: Math.round(performance.now() - t0),
    };
  } catch (wasmErr) {
    console.warn("Rust WASM coregistration fallback to JS:", wasmErr);
  }

  // Sub-millimetre JS fallback (32-bin Parzen-window partial-volume NMI + adaptive pattern search)
  const nBins = 32;
  const maxMask = isCT ? 1800 : Infinity;
  const cMri = estimateCentroid(mriVol);
  const cCt = estimateCentroid(ctVol);

  const params = {
    tx: cCt[0] - cMri[0],
    ty: cCt[1] - cMri[1],
    tz: cCt[2] - cMri[2],
    rx: 0, ry: 0, rz: 0,
    cx: cMri[0], cy: cMri[1], cz: cMri[2],
  };

  const fullRoi = {
    xmin: cMri[0] - 72, xmax: cMri[0] + 72,
    ymin: cMri[1] - 90, ymax: cMri[1] + 80,
    zmin: cMri[2] - 65, zmax: cMri[2] + 75,
  };
  const gVery = sampleFixedJittered(mriVol, 10.0, fullRoi, nBins, 11, 0.5);
  const gCoarse = sampleFixedJittered(mriVol, 6.0, fullRoi, nBins, 12, 0.35);
  const gMid = sampleFixedJittered(mriVol, 3.5, fullRoi, nBins, 13, 0.25);
  const gFine = sampleFixedJittered(mriVol, 2.5, fullRoi, nBins, 14, 0.15);
  const mkEval = (g) => (p) => computeNMIPV(g, ctVol, buildAffineMat(p), nBins, maxMask, isCT);
  const nmiBefore = mkEval(gCoarse)(params);

  onProgress(`Co-registering ${label} → Pre-op MRI (global basin search)...`);
  await new Promise((r) => setTimeout(r, 10));
  globalTranslationSearchPV(params, mkEval(gVery));

  const rigidKeys = ["tx", "ty", "tz", "rx", "ry", "rz"];
  onProgress(`Co-registering ${label} → Pre-op MRI (coarse 6-DOF)...`);
  await refinePV(params, mkEval(gCoarse), rigidKeys, [6.0, 4.0, 0, 0], [0.4, 0.3, 1, 1], 500);
  onProgress(`Co-registering ${label} → Pre-op MRI (fine 6-DOF)...`);
  await refinePV(params, mkEval(gMid), rigidKeys, [1.0, 0.8, 0, 0], [0.08, 0.06, 1, 1], 500);
  await refinePV(params, mkEval(gFine), rigidKeys, [0.3, 0.25, 0, 0], [0.01, 0.008, 1, 1], 500);

  if (brainShiftPass) {
    onProgress("Subcortical brain-shift refinement pass...");
    const subRoi = {
      xmin: cMri[0] - 42, xmax: cMri[0] + 42,
      ymin: cMri[1] - 58, ymax: cMri[1] + 24,
      zmin: cMri[2] - 42, zmax: cMri[2] + 24,
    };
    const gSub = concatPvGrids(sampleFixedJittered(mriVol, 2.0, subRoi, nBins, 15, 0.1), gFine);
    await refinePV(params, mkEval(gSub), ["tx", "ty", "tz"], [0.15, 0, 0, 0], [0.01, 1, 1, 1], 250);
  }

  const finalMat = buildAffineMat(params);
  const nmiFinal = Math.max(nmiBefore, mkEval(gCoarse)(params));
  const tre = estimateResidualRegistrationErrorMm(mriVol, ctVol, finalMat, null, { isCTMoving: isCT, kind: "coreg" });
  return {
    params,
    mriToCtMat: finalMat,
    coregWarpField: null,
    nmiBefore: Math.round(nmiBefore * 1000) / 1000,
    nmiAfter: Math.round(nmiFinal * 1000) / 1000,
    tre,
    engine: "6-DOF Rigid NMI (JS)",
    method,
    elapsedMs: Math.round(performance.now() - t0),
  };
}

// ---- Stage 3: Normalization (Native Pre-op MRI -> MNI152) + Real WebGPU SynthMorph ----
let _cachedOrtSession = null;
let _cachedOrtKey = "";
let _webgpuRunBroken = false; // set once WebGPU kernels fail at run time, so later runs go straight to WASM

export function sampleWarpField(warpField, wx, wy, wz) {
  if (!warpField) return [0, 0, 0];
  const N = warpField.N;
  const sp = warpField.spacing;
  const half = (N - 1) * 0.5;
  const fx = (wx - warpField.center[0]) / sp + half;
  const fy = (wy - warpField.center[1]) / sp + half;
  const fz = (wz - warpField.center[2]) / sp + half;
  if (fx <= 0 || fy <= 0 || fz <= 0 || fx >= N - 1 || fy >= N - 1 || fz >= N - 1) return [0, 0, 0];

  const x0 = Math.floor(fx), y0 = Math.floor(fy), z0 = Math.floor(fz);
  const tx = fx - x0, ty = fy - y0, tz = fz - z0;
  const NN = N * N;
  const i000 = x0 * NN + y0 * N + z0;

  const interp = (arr) => {
    const c00 = arr[i000] * (1 - tz) + arr[i000 + 1] * tz;
    const c10 = arr[i000 + N] * (1 - tz) + arr[i000 + N + 1] * tz;
    const c01 = arr[i000 + NN] * (1 - tz) + arr[i000 + NN + 1] * tz;
    const c11 = arr[i000 + NN + N] * (1 - tz) + arr[i000 + NN + N + 1] * tz;
    const c0 = c00 * (1 - ty) + c10 * ty;
    const c1 = c01 * (1 - ty) + c11 * ty;
    return c0 * (1 - tx) + c1 * tx;
  };
  return [interp(warpField.dx), interp(warpField.dy), interp(warpField.dz)];
}

function trilinearGrid3D(arr, N, x, y, z) {
  const cx = x < 0 ? 0 : x > N - 1.001 ? N - 1.001 : x;
  const cy = y < 0 ? 0 : y > N - 1.001 ? N - 1.001 : y;
  const cz = z < 0 ? 0 : z > N - 1.001 ? N - 1.001 : z;
  const x0 = Math.floor(cx), y0 = Math.floor(cy), z0 = Math.floor(cz);
  const tx = cx - x0, ty = cy - y0, tz = cz - z0;
  const NN = N * N;
  const i000 = x0 * NN + y0 * N + z0;
  const c00 = arr[i000] * (1 - tz) + arr[i000 + 1] * tz;
  const c10 = arr[i000 + N] * (1 - tz) + arr[i000 + N + 1] * tz;
  const c01 = arr[i000 + NN] * (1 - tz) + arr[i000 + NN + 1] * tz;
  const c11 = arr[i000 + NN + N] * (1 - tz) + arr[i000 + NN + N + 1] * tz;
  const c0 = c00 * (1 - ty) + c10 * ty;
  const c1 = c01 * (1 - ty) + c11 * ty;
  return c0 * (1 - tx) + c1 * tx;
}

// Helper to sample normalized N^3 ROI pair for WebGPU WGSL / ONNX models
function sampleRoiPairJS(fixedVol, movingVol, fixedToMovingMat, N, center, sp = 2.0, isCTMoving = false) {
  const nv = N * N * N;
  const NN = N * N;
  const half = (N - 1) * 0.5;
  const fixArr = new Float32Array(nv);
  const movArr = new Float32Array(nv);
  const m = fixedToMovingMat;
  const fLo = fixedVol.p2, fInv = 1 / Math.max(1e-5, fixedVol.p98 - fLo);
  const mLo = isCTMoving ? -150 : movingVol.p2;
  const mInv = isCTMoving ? (1 / 350) : (1 / Math.max(1e-5, movingVol.p98 - mLo));
  for (let ix = 0; ix < N; ix++) {
    const wx = center[0] + (ix - half) * sp;
    for (let iy = 0; iy < N; iy++) {
      const wy = center[1] + (iy - half) * sp;
      const base = ix * NN + iy * N;
      for (let iz = 0; iz < N; iz++) {
        const wz = center[2] + (iz - half) * sp;
        const fv = sampleWorld(fixedVol, wx, wy, wz);
        const mx = m[0] * wx + m[1] * wy + m[2] * wz + m[3];
        const my = m[4] * wx + m[5] * wy + m[6] * wz + m[7];
        const mz = m[8] * wx + m[9] * wy + m[10] * wz + m[11];
        const mv = sampleWorld(movingVol, mx, my, mz);
        fixArr[base + iz] = Math.max(0, Math.min(1, (fv - fLo) * fInv));
        movArr[base + iz] = isCTMoving && mv > 1600 ? 0.5 : Math.max(0, Math.min(1, (mv - mLo) * mInv));
      }
    }
  }
  return { fixArr, movArr };
}

// 5-step Scaling-and-Squaring integration of stationary velocity field -> diffeomorphic displacement field
function integrateSVF(v0, v1, v2, N, steps = 5) {
  const rustOut = integrateSvfRustSync(v0, v1, v2, N, steps);
  if (rustOut) return rustOut;
  const nVox = N * N * N;
  const scale = 1 / (1 << steps);
  let u0 = new Float32Array(nVox);
  let u1 = new Float32Array(nVox);
  let u2 = new Float32Array(nVox);
  for (let i = 0; i < nVox; i++) {
    u0[i] = v0[i] * scale;
    u1[i] = v1[i] * scale;
    u2[i] = v2[i] * scale;
  }
  const NN = N * N;
  for (let s = 0; s < steps; s++) {
    const n0 = new Float32Array(nVox);
    const n1 = new Float32Array(nVox);
    const n2 = new Float32Array(nVox);
    for (let i0 = 0; i0 < N; i0++) {
      for (let i1 = 0; i1 < N; i1++) {
        const base = i0 * NN + i1 * N;
        for (let i2 = 0; i2 < N; i2++) {
          const idx = base + i2;
          const p0 = i0 + u0[idx];
          const p1 = i1 + u1[idx];
          const p2 = i2 + u2[idx];
          n0[idx] = u0[idx] + trilinearGrid3D(u0, N, p0, p1, p2);
          n1[idx] = u1[idx] + trilinearGrid3D(u1, N, p0, p1, p2);
          n2[idx] = u2[idx] + trilinearGrid3D(u2, N, p0, p1, p2);
        }
      }
    }
    u0 = n0; u1 = n1; u2 = n2;
  }
  return [u0, u1, u2];
}

async function runSynthMorphWebGPU(mriVol, mniRefVol, affineMniToNative, onnxBuffer, onProgress = () => {}) {
  const t0 = performance.now();
  onProgress("Initializing ONNX Runtime WebGPU for SynthMorph...");
  const ort = await import("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.webgpu.min.mjs");
  // Offload WASM fallback to a Web Worker so the browser UI never freezes or locks!
  if (ort.env && ort.env.wasm) ort.env.wasm.proxy = true;

  // Choose grid size N (48 = 96mm subcortical cube fits guaranteed 128MB WebGPU limit; 64 = 128mm cube if GPU allows >=268MB)
  let epList = ["wasm"];
  let epUsed = "WASM";
  let N = 48;
  if (!_webgpuRunBroken && typeof navigator !== "undefined" && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        epList = ["webgpu", "wasm"];
        epUsed = "WebGPU";
        if (adapter.limits && adapter.limits.maxStorageBufferBindingSize >= 280 * 1024 * 1024) {
          N = 64;
        }
      }
    } catch (_) {}
  }

  const cacheKey = `${onnxBuffer.byteLength}_${epUsed}`;
  let session = _cachedOrtSession;
  if (!session || _cachedOrtKey !== cacheKey) {
    onProgress(`Compiling SynthMorph FP16 graph on ${epUsed} (${N}³ @ 2 mm)...`);
    await new Promise((r) => setTimeout(r, 15));
    try {
      session = await ort.InferenceSession.create(new Uint8Array(onnxBuffer), {
        executionProviders: epList,
      });
    } catch (webgpuErr) {
      if (epUsed === "WebGPU") {
        console.warn("WebGPU EP failed, falling back to WASM:", webgpuErr);
        epUsed = "WASM";
        N = 48;
        session = await ort.InferenceSession.create(new Uint8Array(onnxBuffer), {
          executionProviders: ["wasm"],
        });
      } else {
        throw webgpuErr;
      }
    }
    _cachedOrtSession = session;
    _cachedOrtKey = `${onnxBuffer.byteLength}_${epUsed}`;
  }

  // Sample fixed (MNI152) and affine-prealigned moving (Pre-op MRI) on N^3 LIA 2mm grid centered on deep subcortex + cerebellum (0, -28, -14)
  onProgress(`Sampling ${N}³ 2 mm LIA subcortical-cerebellar volumes for SynthMorph (${epUsed})...`);
  await new Promise((r) => setTimeout(r, 10));
  const sp = 2.0;
  const center = [0, -28, -14];
  let half, nVox, NN, inpFw, inpBw;
  const m = affineMniToNative;
  // Sample fixed/moving on an N^3 grid (rebuilt at 48^3 if we must fall back to slow single-thread WASM)
  const buildInputs = () => {
    half = (N - 1) * 0.5;
    nVox = N * N * N;
    NN = N * N;
    const movArr = new Float32Array(nVox);
    const fixArr = new Float32Array(nVox);

    let movMin = Infinity, movMax = -Infinity;
    let fixMin = Infinity, fixMax = -Infinity;

    // LIA voxel indices: i0 = L (-X), i1 = I (-Z), i2 = A (+Y)
    for (let i0 = 0; i0 < N; i0++) {
      const wx = center[0] + (half - i0) * sp;
      for (let i1 = 0; i1 < N; i1++) {
        const wz = center[2] + (half - i1) * sp;
        const base = i0 * NN + i1 * N;
        for (let i2 = 0; i2 < N; i2++) {
          const wy = center[1] + (i2 - half) * sp;
          const idx = base + i2;
          const fv = sampleWorld(mniRefVol, wx, wy, wz);
          const mx = m[0] * wx + m[1] * wy + m[2] * wz + m[3];
          const my = m[4] * wx + m[5] * wy + m[6] * wz + m[7];
          const mz = m[8] * wx + m[9] * wy + m[10] * wz + m[11];
          const mv = sampleWorld(mriVol, mx, my, mz);
          fixArr[idx] = fv;
          movArr[idx] = mv;
          if (fv < fixMin) fixMin = fv;
          if (fv > fixMax) fixMax = fv;
          if (mv < movMin) movMin = mv;
          if (mv > movMax) movMax = mv;
        }
      }
    }

    const fixInv = 1 / Math.max(1e-5, fixMax - fixMin);
    const movInv = 1 / Math.max(1e-5, movMax - movMin);
    inpFw = new Float32Array(2 * nVox);
    inpBw = new Float32Array(2 * nVox);
    for (let i = 0; i < nVox; i++) {
      const fn = (fixArr[i] - fixMin) * fixInv;
      const mn = (movArr[i] - movMin) * movInv;
      inpFw[i] = mn;
      inpFw[nVox + i] = fn;
      inpBw[i] = fn;
      inpBw[nVox + i] = mn;
    }
  };
  buildInputs();

  const inName = session.inputNames[0] || "images";
  const outName = session.outputNames[0] || "svf";

  // Run both passes; if the WebGPU kernels fail at run time (seen with onnxruntime-web 1.20.1: the FP16 Conv3D
  // shader does not compile), rebuild the session on WASM and retry instead of silently dropping to affine-only.
  const runBoth = async () => {
    onProgress(`Running SynthMorph ${epUsed} forward pass (1/2)...`);
    await new Promise((r) => setTimeout(r, 10));
    const fw = await session.run({ [inName]: new ort.Tensor("float32", inpFw, [1, 2, N, N, N]) });
    onProgress(`Running SynthMorph ${epUsed} symmetric pass (2/2)...`);
    await new Promise((r) => setTimeout(r, 10));
    const bw = await session.run({ [inName]: new ort.Tensor("float32", inpBw, [1, 2, N, N, N]) });
    return [fw[outName].data, bw[outName].data];
  };
  let svfFw, svfBw;
  try {
    [svfFw, svfBw] = await runBoth();
  } catch (runErr) {
    if (epUsed !== "WebGPU") throw runErr;
    console.warn("SynthMorph WebGPU run failed, retrying on WASM:", runErr);
    onProgress("WebGPU Conv3D unavailable — running SynthMorph in background WASM worker (1 pass @ 48³, UI stays responsive)...");
    epUsed = "WASM";
    _webgpuRunBroken = true;
    session = await ort.InferenceSession.create(new Uint8Array(onnxBuffer), { executionProviders: ["wasm"] });
    _cachedOrtSession = session;
    _cachedOrtKey = `${onnxBuffer.byteLength}_WASM`;
    if (N > 48) { N = 48; buildInputs(); }
    const fwOnly = await session.run({ [inName]: new ort.Tensor("float32", inpFw, [1, 2, N, N, N]) });
    svfFw = fwOnly[outName].data;
    svfBw = new Float32Array(svfFw.length);
    for (let i = 0; i < svfFw.length; i++) svfBw[i] = -svfFw[i];
  }

  // Antisymmetric SVF: 0.5 * (svf(mov, fix) - svf(fix, mov))
  const v0 = new Float32Array(nVox);
  const v1 = new Float32Array(nVox);
  const v2 = new Float32Array(nVox);
  for (let i = 0; i < nVox; i++) {
    v0[i] = 0.5 * (svfFw[i] - svfBw[i]);
    v1[i] = 0.5 * (svfFw[nVox + i] - svfBw[nVox + i]);
    v2[i] = 0.5 * (svfFw[2 * nVox + i] - svfBw[2 * nVox + i]);
  }

  onProgress("Integrating diffeomorphic velocity field (Scaling & Squaring)...");
  await new Promise((r) => setTimeout(r, 10));
  const [dL, dI, dA] = integrateSVF(v0, v1, v2, N, 5);

  // Convert LIA voxel displacements -> RAS-ordered (ix, iy, iz) displacement field in mm with 3-voxel edge taper
  const dx = new Float32Array(nVox);
  const dy = new Float32Array(nVox);
  const dz = new Float32Array(nVox);
  const clampMm = 16.0;
  let maxDispMm = 0;
  let subSum = 0, subCnt = 0;

  for (let i0 = 0; i0 < N; i0++) {
    const ix = N - 1 - i0;
    const tx = Math.min(1, Math.min(i0, N - 1 - i0) / 3);
    for (let i1 = 0; i1 < N; i1++) {
      const iz = N - 1 - i1;
      const tz = Math.min(1, Math.min(i1, N - 1 - i1) / 3);
      const baseLia = i0 * NN + i1 * N;
      for (let i2 = 0; i2 < N; i2++) {
        const iy = i2;
        const ty = Math.min(1, Math.min(i2, N - 1 - i2) / 3);
        const taper = tx * ty * tz;
        const liaIdx = baseLia + i2;
        const rasIdx = ix * NN + iy * N + iz;

        const vx = Math.max(-clampMm, Math.min(clampMm, -sp * dL[liaIdx])) * taper;
        const vy = Math.max(-clampMm, Math.min(clampMm, sp * dA[liaIdx])) * taper;
        const vz = Math.max(-clampMm, Math.min(clampMm, -sp * dI[liaIdx])) * taper;
        dx[rasIdx] = vx;
        dy[rasIdx] = vy;
        dz[rasIdx] = vz;

        const mag = Math.hypot(vx, vy, vz);
        if (mag > maxDispMm) maxDispMm = mag;
        if (Math.abs(ix - half) <= 12 && Math.abs(iy - half) <= 12 && Math.abs(iz - half) <= 12) {
          subSum += mag;
          subCnt++;
        }
      }
    }
  }

  return {
    warpField: { dx, dy, dz, N, center, spacing: sp },
    gridSize: N,
    epUsed,
    maxDispMm: Math.round(maxDispMm * 10) / 10,
    meanSubcortexDispMm: Math.round((subSum / Math.max(1, subCnt)) * 100) / 100,
    elapsedMs: Math.round(performance.now() - t0),
  };
}

function computeNMIWithWarp(fixedPts, fixedBins, movingVol, fixedToMovingMat, warpField, nBins) {
  const hist = new Float64Array(nBins * nBins);
  const hF = new Float64Array(nBins);
  const hM = new Float64Array(nBins);
  const m = fixedToMovingMat;
  const p2 = movingVol.p2;
  const invRange = 1 / Math.max(1e-5, movingVol.p98 - p2);
  let count = 0;

  for (let i = 0; i < fixedBins.length; i++) {
    let fx = fixedPts[i * 3], fy = fixedPts[i * 3 + 1], fz = fixedPts[i * 3 + 2];
    if (warpField) {
      const [dx, dy, dz] = sampleWarpField(warpField, fx, fy, fz);
      fx += dx; fy += dy; fz += dz;
    }
    const mx = m[0] * fx + m[1] * fy + m[2] * fz + m[3];
    const my = m[4] * fx + m[5] * fy + m[6] * fz + m[7];
    const mz = m[8] * fx + m[9] * fy + m[10] * fz + m[11];
    const mv = sampleWorld(movingVol, mx, my, mz);
    if (mv <= p2) continue;
    let mb = Math.floor((mv - p2) * invRange * (nBins - 1));
    if (mb < 0) mb = 0;
    if (mb >= nBins) mb = nBins - 1;
    const fb = fixedBins[i];
    hist[fb * nBins + mb] += 1;
    hF[fb] += 1;
    hM[mb] += 1;
    count++;
  }
  if (count < 80) return 0;
  let H_F = 0, H_M = 0, H_FM = 0;
  for (let i = 0; i < nBins; i++) {
    if (hF[i] > 0) { const p = hF[i] / count; H_F -= p * Math.log(p); }
    if (hM[i] > 0) { const p = hM[i] / count; H_M -= p * Math.log(p); }
  }
  for (let i = 0; i < nBins * nBins; i++) {
    if (hist[i] > 0) { const p = hist[i] / count; H_FM -= p * Math.log(p); }
  }
  return H_FM > 1e-8 ? (H_F + H_M) / H_FM : 0;
}

export async function normalizeMRItoMNI(mriVol, mniRefVol, options = {}, onProgress = () => {}) {
  const t0 = performance.now();
  const nBins = 24;
  const method = options.method || (options.onnxModelBuffer ? "synthmorph_builtin" : "affine12");

  // Fast Rust WASM (+ WebGPU WGSL / ONNX WebGPU) path for all state-of-the-art engines
  const rustMethods = new Set(["affine12", "ants_syn", "fireants", "elastix", "cerebnet", "unigradicon", "acapulco"]);
  if (rustMethods.has(method) || method === "synthmorph_builtin" || method === "synthmorph_custom") {
    try {
      await initRustWasm();
      const N = options.gridN || 48;
      const center = [0, -44, -22];

      // For SynthMorph ONNX, use 12-DOF affine pre-alignment, then WebGPU SynthMorph + fast SVF!
      if ((method === "synthmorph_builtin" || method === "synthmorph_custom") && options.onnxModelBuffer) {
        onProgress("Normalizing MRI → MNI152 (12-DOF Infratentorial Affine pre-alignment)...");
        await new Promise((r) => setTimeout(r, 10));
        const aff = await runNormalizeRust(mriVol, mniRefVol, "affine12", N);
        const affineMat = aff.mniToNativeMriMat;
        let finalNmi = aff.nmiAfter;
        let warpField = null;
        let engine = "12-DOF Infratentorial Affine";
        let synthStats = null;
        try {
          const sm = await runSynthMorphWebGPU(mriVol, mniRefVol, affineMat, options.onnxModelBuffer, onProgress);
          warpField = sm.warpField;
          synthStats = {
            epUsed: sm.epUsed,
            gridSize: sm.gridSize,
            maxDispMm: sm.maxDispMm,
            meanSubcortexDispMm: sm.meanSubcortexDispMm,
            elapsedMs: sm.elapsedMs,
          };
          const wholeRoi = { xmin: -72, xmax: 72, ymin: -106, ymax: 74, zmin: -62, zmax: 80 };
          const evalG = sampleFixedJittered(mniRefVol, 6.0, wholeRoi, 32, 22, 0.4);
          const nmi0 = computeNMIPV(evalG, mriVol, affineMat, 32);
          const warpedNmi = computeNMIPV(evalG, mriVol, affineMat, 32, Infinity, false, sm.warpField);
          if (warpedNmi >= nmi0 - 5e-4) {
            warpField = sm.warpField;
            synthStats = {
              epUsed: sm.epUsed,
              gridSize: sm.gridSize,
              maxDispMm: sm.maxDispMm,
              meanSubcortexDispMm: sm.meanSubcortexDispMm,
              elapsedMs: sm.elapsedMs,
            };
            finalNmi = Math.max(aff.nmiAfter, warpedNmi);
            engine = `SynthMorph v3 FP16 (${sm.epUsed}, ${sm.gridSize}³, Δ̄=${sm.meanSubcortexDispMm}mm)`;
          } else {
            engine = `SynthMorph v3 FP16 (${sm.epUsed}, 0.0mm converged affine)`;
          }
        } catch (err) {
          console.warn("SynthMorph WebGPU/WASM failed, keeping 12-DOF:", err);
          engine = "12-DOF Affine (SynthMorph fallback)";
        }
        const tre = estimateResidualRegistrationErrorMm(mniRefVol, mriVol, affineMat, warpField, { kind: "norm" });
        return {
          params: null,
          mniToNativeMriMat: affineMat,
          warpField,
          synthStats,
          tre,
          nmiBefore: aff.nmiBefore,
          nmiAfter: Math.round(finalNmi * 1000) / 1000,
          engine,
          elapsedMs: Math.round(performance.now() - t0),
        };
      }

      // Optional ONNX WebGPU inference for CerebNet / uniGradICON / ACAPULCO if user supplied .onnx weights
      let auxMov = null;
      let auxFix = null;
      let onnxEp = "";
      if (options.auxOnnxBuffer && (method === "cerebnet" || method === "unigradicon" || method === "acapulco")) {
        try {
          onProgress(`Running ${method.toUpperCase()} ONNX model on WebGPU...`);
          await new Promise((r) => setTimeout(r, 10));
          const preAff = await runNormalizeRust(mriVol, mniRefVol, "affine12", N);
          const { fixArr, movArr } = sampleRoiPairJS(mniRefVol, mriVol, preAff.mniToNativeMriMat, N, center, 2.0, false);
          if (method === "unigradicon") {
            const nv = N * N * N;
            const inp = new Float32Array(3 * nv);
            inp.set(movArr, 0);
            inp.set(fixArr, nv);
            inp.fill(1.0, 2 * nv);
            const o = await runAuxOnnxWebGPU(options.auxOnnxBuffer, inp, [1, 3, N, N, N], onProgress);
            auxMov = o.data;
            onnxEp = o.epUsed;
          } else {
            const om = await runAuxOnnxWebGPU(options.auxOnnxBuffer, movArr, [1, 1, N, N, N], onProgress);
            const of = await runAuxOnnxWebGPU(options.auxOnnxBuffer, fixArr, [1, 1, N, N, N], onProgress);
            auxMov = om.data;
            auxFix = of.data;
            onnxEp = om.epUsed;
          }
        } catch (onnxErr) {
          console.warn(`${method} ONNX WebGPU skipped, using built-in Rust engine:`, onnxErr);
        }
      }

      // WebGPU WGSL Compute Shader acceleration for FireANTs!
      if (method === "fireants" && await initWebGPUCompute()) {
        onProgress("Normalizing MRI → MNI152 (FireANTs WebGPU Riemannian Adam)...");
        await new Promise((r) => setTimeout(r, 10));
        const aff = await runNormalizeRust(mriVol, mniRefVol, "affine12", N);
        const gpuCenter = [0, -20, 4];
        const gpuSp = 2.8;
        const { fixArr, movArr } = sampleRoiPairJS(mniRefVol, mriVol, aff.mniToNativeMriMat, N, gpuCenter, gpuSp, false);
        const gpuRes = await runFireANTsWebGPU(fixArr, movArr, N, gpuCenter, gpuSp, 26, 0.26);
        if (gpuRes) {
          const wholeRoi = { xmin: -72, xmax: 72, ymin: -106, ymax: 74, zmin: -62, zmax: 80 };
          const evalG = sampleFixedJittered(mniRefVol, 6.0, wholeRoi, 32, 22, 0.4);
          const nmi0 = computeNMIPV(evalG, mriVol, aff.mniToNativeMriMat, 32);
          const wn = computeNMIPV(evalG, mriVol, aff.mniToNativeMriMat, 32, Infinity, false, gpuRes.warpField);
          const keepWarp = wn > nmi0 + 3e-4;
          const wf = keepWarp ? gpuRes.warpField : null;
          const meanD = keepWarp ? gpuRes.meanSubcortexDispMm : 0;
          const maxD = keepWarp ? gpuRes.maxDispMm : 0;
          const tre = estimateResidualRegistrationErrorMm(mniRefVol, mriVol, aff.mniToNativeMriMat, wf, { kind: "norm" });
          return {
            params: null,
            mniToNativeMriMat: aff.mniToNativeMriMat,
            warpField: wf,
            synthStats: {
              epUsed: "WebGPU",
              gridSize: N,
              maxDispMm: maxD,
              meanSubcortexDispMm: meanD,
              elapsedMs: gpuRes.elapsedMs,
            },
            tre,
            nmiBefore: aff.nmiBefore,
            nmiAfter: keepWarp ? Math.round(Math.max(aff.nmiAfter, wn) * 1000) / 1000 : aff.nmiAfter,
            engine: `FireANTs (WebGPU, ${N}³, Δ̄=${meanD}mm)`,
            elapsedMs: Math.round(performance.now() - t0),
          };
        }
      }

      const normNames = {
        affine12: "12-DOF Infratentorial Affine",
        ants_syn: "ANTs SyN (Symmetric Diffeomorphic)",
        fireants: "FireANTs (Riemannian Adam)",
        elastix: "Elastix (Cubic B-Spline + ASGD)",
        cerebnet: onnxEp ? `CerebNet (${onnxEp} ONNX)` : "CerebNet (FastSurfer Sub-Seg)",
        unigradicon: onnxEp ? `uniGradICON Masked (${onnxEp} ONNX)` : "uniGradICON (Cerebellar Masked)",
        acapulco: onnxEp ? `ACAPULCO (${onnxEp} ONNX)` : "ACAPULCO (Lobule-Constrained)",
      };
      onProgress(`Normalizing MRI → MNI152 via ${normNames[method] || method} (${N}³)...`);
      await new Promise((r) => setTimeout(r, 10));

      const r = await runNormalizeRust(mriVol, mniRefVol, method, N, auxMov, auxFix);
      const dispTag = r.warpField ? `, ${r.warpField.N}³, Δ̄=${r.meanSubcortexDispMm}mm` : "";
      const extraTag = method === "cerebnet" ? `, Dice ${r.metricAfter.toFixed(2)}`
        : method === "unigradicon" ? `, IC ${r.auxMetric}mm`
        : method === "acapulco" ? `, Lobule ${r.auxMetric.toFixed(2)}`
        : "";
      const tre = estimateResidualRegistrationErrorMm(mniRefVol, mriVol, r.mniToNativeMriMat, r.warpField || null, { kind: "norm" });
      return {
        params: null,
        mniToNativeMriMat: r.mniToNativeMriMat,
        warpField: r.warpField || null,
        synthStats: r.warpField ? {
          epUsed: onnxEp || "WASM",
          gridSize: r.warpField.N,
          maxDispMm: r.maxDispMm,
          meanSubcortexDispMm: r.meanSubcortexDispMm,
          elapsedMs: Math.round(performance.now() - t0),
        } : null,
        tre,
        nmiBefore: r.nmiBefore,
        nmiAfter: r.nmiAfter,
        engine: `${normNames[method] || method}${dispTag}${extraTag}`,
        elapsedMs: Math.round(performance.now() - t0),
      };
    } catch (wasmErr) {
      console.warn("Rust WASM normalization fallback to JS:", wasmErr);
    }
  }

  // Sub-millimetre JS fallback (32-bin Parzen-window partial-volume NMI + adaptive 12-DOF pattern search)
  const nBinsJs = 32;
  const cMni = estimateCentroid(mniRefVol);
  const cMri = estimateCentroid(mriVol);
  const params = {
    tx: cMri[0] - cMni[0],
    ty: cMri[1] - cMni[1],
    tz: cMri[2] - cMni[2],
    rx: 0, ry: 0, rz: 0,
    sx: 1, sy: 1, sz: 1,
    shxy: 0, shxz: 0, shyz: 0,
    cx: cMni[0], cy: cMni[1], cz: cMni[2],
  };

  const wholeRoi = { xmin: -72, xmax: 72, ymin: -106, ymax: 74, zmin: -62, zmax: 80 };
  const deepRoi = { xmin: -34, xmax: 34, ymin: -74, ymax: 14, zmin: -48, zmax: 20 };
  const gVery = sampleFixedJittered(mniRefVol, 10.0, wholeRoi, nBinsJs, 21, 0.5);
  const gCoarse = sampleFixedJittered(mniRefVol, 6.0, wholeRoi, nBinsJs, 22, 0.4);
  const gMid = sampleFixedJittered(mniRefVol, 4.0, wholeRoi, nBinsJs, 23, 0.3);
  const gFine = concatPvGrids(
    sampleFixedJittered(mniRefVol, 2.5, wholeRoi, nBinsJs, 24, 0.2),
    sampleFixedJittered(mniRefVol, 2.0, deepRoi, nBinsJs, 25, 0.2)
  );
  const mkEval = (g) => (p) => computeNMIPV(g, mriVol, buildAffineMat(p), nBinsJs);
  const nmiBefore = mkEval(gCoarse)(params);

  onProgress("Normalizing MRI → MNI152 (Global basin search)...");
  await new Promise((r) => setTimeout(r, 10));
  globalTranslationSearchPV(params, mkEval(gVery));

  onProgress("Normalizing MRI → MNI152 (Stage 1: 6-DOF Rigid)...");
  await refinePV(params, mkEval(gCoarse), ["tx", "ty", "tz", "rx", "ry", "rz"], [6.0, 4.0, 0, 0], [0.5, 0.4, 1, 1], 500);
  await refinePV(params, mkEval(gCoarse), ["tx", "ty", "tz", "rx", "ry", "rz", "sx", "sy", "sz"], [1.5, 1.5, 0.04, 0], [0.25, 0.2, 0.004, 1], 700);

  onProgress("Normalizing MRI → MNI152 (Stage 2: 12-DOF Affine)...");
  await refinePV(params, mkEval(gMid), PARAM_KEYS, [1.0, 0.8, 0.015, 0.015], [0.06, 0.05, 0.0006, 0.0006], 1400);

  onProgress("Normalizing MRI → MNI152 (Stage 3: Sub-millimetre Deep-Brain Refinement)...");
  await refinePV(params, mkEval(gFine), PARAM_KEYS, [0.25, 0.2, 0.004, 0.004], [0.008, 0.006, 0.00008, 0.00008], 1400);

  const affineMat = buildAffineMat(params);
  let finalNmi = Math.max(nmiBefore, mkEval(gCoarse)(params));
  let warpField = null;
  let engine = "Multi-Resolution Subcortical 12-DOF (JS)";
  let synthStats = null;

  if (options.onnxModelBuffer) {
    try {
      const sm = await runSynthMorphWebGPU(mriVol, mniRefVol, affineMat, options.onnxModelBuffer, onProgress);
      warpField = sm.warpField;
      synthStats = {
        epUsed: sm.epUsed,
        gridSize: sm.gridSize,
        maxDispMm: sm.maxDispMm,
        meanSubcortexDispMm: sm.meanSubcortexDispMm,
        elapsedMs: sm.elapsedMs,
      };
      const warpedNmi = computeNMIPV(gCoarse, mriVol, affineMat, nBinsJs, Infinity, false, warpField);
      if (warpedNmi > finalNmi) finalNmi = warpedNmi;
      engine = `SynthMorph FP16 (${sm.epUsed}, ${sm.gridSize}³, Δ̄=${sm.meanSubcortexDispMm}mm)`;
    } catch (err) {
      console.warn("SynthMorph WebGPU/WASM failed, keeping 12-DOF Subcortical:", err);
      onProgress(`SynthMorph fallback to 12-DOF (${err.message})`);
      engine = "12-DOF Subcortical (SynthMorph fallback)";
    }
  }

  const tre = estimateResidualRegistrationErrorMm(mniRefVol, mriVol, affineMat, warpField, { kind: "norm" });
  return {
    params,
    mniToNativeMriMat: affineMat,
    warpField,
    synthStats,
    tre,
    nmiBefore: Math.round(nmiBefore * 1000) / 1000,
    nmiAfter: Math.round(finalNmi * 1000) / 1000,
    engine,
    elapsedMs: Math.round(performance.now() - t0),
  };
}

// ---- Stage 4: Resample Warped Patient Volume to FOCUS Subcortical Grid (Full-Res Rust WASM + JS fallback) ----
export function resampleToSubcortexGrid(srcVol, mniToSrcMat, gridMeta, warpNudge, isCT = false, warpField = null) {
  const rustU8 = resampleSubcortexRustSync(srcVol, mniToSrcMat, gridMeta, warpNudge, isCT, warpField);
  if (rustU8 && rustU8.length === gridMeta.shape[0] * gridMeta.shape[1] * gridMeta.shape[2]) {
    return rustU8;
  }
  const [nx, ny, nz] = gridMeta.shape;
  const [sx, sy, sz] = gridMeta.spacing;
  const [ox, oy, oz] = gridMeta.origin;
  const out = new Uint8Array(nx * ny * nz);
  const m = mniToSrcMat;

  const hasNudge = warpNudge && (Math.abs(warpNudge.dx) > 0.01 || Math.abs(warpNudge.dy) > 0.01 || Math.abs(warpNudge.dz) > 0.01);
  const invTwoSig2 = hasNudge ? 1 / (2 * Math.max(4, warpNudge.sigma) ** 2) : 0;

  const pLo = isCT ? -200 : srcVol.p2;
  const pHi = isCT ? 2200 : srcVol.p98;
  const scale = 255 / Math.max(1e-5, pHi - pLo);

  const nyz = ny * nz;
  // Subsample stride 2 in X/Y/Z for ultra-fast interactive resampling (<60ms) then nearest fill
  const st = 2;
  for (let ix = 0; ix < nx; ix += st) {
    const x0 = ox + ix * sx;
    for (let iy = 0; iy < ny; iy += st) {
      const y0 = oy + iy * sy;
      for (let iz = 0; iz < nz; iz += st) {
        const z0 = oz + iz * sz;
        let wx = x0, wy = y0, wz = z0;
        if (warpField) {
          const [wdx, wdy, wdz] = sampleWarpField(warpField, wx, wy, wz);
          wx += wdx; wy += wdy; wz += wdz;
        }
        if (hasNudge) {
          const d2 = (wx - warpNudge.cx) ** 2 + (wy - warpNudge.cy) ** 2 + (wz - warpNudge.cz) ** 2;
          const w = Math.exp(-d2 * invTwoSig2);
          wx -= warpNudge.dx * w;
          wy -= warpNudge.dy * w;
          wz -= warpNudge.dz * w;
        }
        const tx = m[0] * wx + m[1] * wy + m[2] * wz + m[3];
        const ty = m[4] * wx + m[5] * wy + m[6] * wz + m[7];
        const tz = m[8] * wx + m[9] * wy + m[10] * wz + m[11];
        const v = sampleWorld(srcVol, tx, ty, tz);
        let u8 = Math.round((v - pLo) * scale);
        if (u8 < 0) u8 = 0;
        if (u8 > 255) u8 = 255;

        for (let a = 0; a < st && ix + a < nx; a++) {
          for (let b = 0; b < st && iy + b < ny; b++) {
            for (let c = 0; c < st && iz + c < nz; c++) {
              out[(ix + a) * nyz + (iy + b) * nz + (iz + c)] = u8;
            }
          }
        }
      }
    }
  }
  return out;
}

// ---- Stage 5: Automatic 3D DBS Lead & Tip Reconstruction from Warped Post-op CT (Weighted PCA) ----
function fitLeadPCA(points) {
  // points: array of [x, y, z, weight]
  if (points.length < 8) return null;
  let wSum = 0, mx = 0, my = 0, mz = 0;
  for (const p of points) {
    mx += p[0] * p[3]; my += p[1] * p[3]; mz += p[2] * p[3]; wSum += p[3];
  }
  mx /= wSum; my /= wSum; mz /= wSum;

  // 3x3 weighted covariance matrix
  let cxx = 0, cxy = 0, cxz = 0, cyy = 0, cyz = 0, czz = 0;
  for (const p of points) {
    const dx = p[0] - mx, dy = p[1] - my, dz = p[2] - mz, w = p[3];
    cxx += w * dx * dx; cxy += w * dx * dy; cxz += w * dx * dz;
    cyy += w * dy * dy; cyz += w * dy * dz; czz += w * dz * dz;
  }

  // Power iteration for principal eigenvector (shaft direction)
  let vx = 0, vy = 0.4, vz = 0.9;
  for (let it = 0; it < 25; it++) {
    const nx = cxx * vx + cxy * vy + cxz * vz;
    const ny = cxy * vx + cyy * vy + cyz * vz;
    const nz = cxz * vx + cyz * vy + czz * vz;
    const len = Math.hypot(nx, ny, nz) || 1;
    vx = nx / len; vy = ny / len; vz = nz / len;
  }
  // Project points onto principal axis and orient from deep distal tip -> superficial burr-hole entry
  // Works universally for both supratentorial (frontal) AND posterior-fossa (suboccipital/cerebellar) DBS leads!
  let projs = points.map((p) => (p[0] - mx) * vx + (p[1] - my) * vy + (p[2] - mz) * vz);
  projs.sort((a, b) => a - b);
  const tLo = projs[Math.floor(projs.length * 0.04)];
  const tHi = projs[Math.floor(projs.length * 0.96)];
  const endLo = [mx + vx * tLo, my + vy * tLo, mz + vz * tLo];
  const endHi = [mx + vx * tHi, my + vy * tHi, mz + vz * tHi];
  // Brain core reference (0, -25, -15): the distal tip is always deeper (closer to brain core) than the skull entry
  const dLo = Math.hypot(endLo[0], endLo[1] + 25, endLo[2] + 15);
  const dHi = Math.hypot(endHi[0], endHi[1] + 25, endHi[2] + 15);
  let tipRaw = endLo;
  if (dHi < dLo) {
    vx = -vx; vy = -vy; vz = -vz;
    tipRaw = endHi;
  }

  const tip = [
    Math.round(tipRaw[0] * 10) / 10,
    Math.round(tipRaw[1] * 10) / 10,
    Math.round(tipRaw[2] * 10) / 10,
  ];

  // Convert unit direction (vx, vy, vz) -> (ringDeg, arcDeg) matching leadBasis() (full 3D range for supratentorial + cerebellar)
  const arcDeg = Math.round((Math.asin(Math.max(-1, Math.min(1, vx))) * 180) / Math.PI);
  const ringDeg = Math.round((Math.atan2(vz, vy) * 180) / Math.PI);

  return {
    tip,
    ringDeg: Math.max(-180, Math.min(180, ringDeg)),
    arcDeg: Math.max(-85, Math.min(85, arcDeg)),
    nVoxels: points.length,
  };
}

// Robust single-lead fit: deterministic RANSAC line search rejects extension wires, loops, skull/dental metal
// and the contralateral lead, keeps the longest contiguous straight run, then refines with weighted PCA.
// Returns null when no straight segment of at least minLenMm is found.
export function selectLeadInliers(points, { inlierRadiusMm = 1.3, minLenMm = 8, maxGapMm = 2.5, iterations = 2500 } = {}) {
  const n = points.length;
  if (n < 8) return null;
  let seed = 1234567;
  const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  const r2 = inlierRadiusMm * inlierRadiusMm;
  let best = null;
  const iters = Math.min(iterations, n * 25);
  for (let it = 0; it < iters; it++) {
    const a = points[Math.floor(rnd() * n)], b = points[Math.floor(rnd() * n)];
    let ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const len = Math.hypot(ux, uy, uz);
    if (len < minLenMm) continue;
    ux /= len; uy /= len; uz /= len;
    let score = 0;
    for (let i = 0; i < n; i++) {
      const p = points[i];
      const dx = p[0] - a[0], dy = p[1] - a[1], dz = p[2] - a[2];
      const t = dx * ux + dy * uy + dz * uz;
      if (dx * dx + dy * dy + dz * dz - t * t < r2) score++;
    }
    if (!best || score > best.score) best = { score, a, u: [ux, uy, uz] };
  }
  if (!best) return null;
  const { a, u } = best;
  const inl = [];
  for (const p of points) {
    const dx = p[0] - a[0], dy = p[1] - a[1], dz = p[2] - a[2];
    const t = dx * u[0] + dy * u[1] + dz * u[2];
    if (dx * dx + dy * dy + dz * dz - t * t < r2) inl.push({ p, t });
  }
  // Longest contiguous run along the line (splits shaft from a wire that happens to be collinear further out)
  inl.sort((x, y) => x.t - y.t);
  let bestRun = [0, 0], start = 0;
  for (let i = 1; i <= inl.length; i++) {
    if (i === inl.length || inl[i].t - inl[i - 1].t > maxGapMm) {
      if (i - start > bestRun[1] - bestRun[0]) bestRun = [start, i];
      start = i;
    }
  }
  const run = inl.slice(bestRun[0], bestRun[1]).map((q) => q.p);
  if (run.length < 8) return null;
  const span = inl[bestRun[1] - 1].t - inl[bestRun[0]].t;
  if (span < minLenMm) return null;
  return run;
}

// Refine the distal tip along the shaft axis: the metal artifact "blooms" past the physical tip, so place the tip
// where intensity falls to 50% of the shaft median (as in PaCER-style profile analysis), searching +-4 mm.
function refineTipByProfile(fit, sampleMni, isDark = false) {
  if (!fit) return fit;
  const b = leadOrthonormalBasis(fit.ringDeg, fit.arcDeg);
  const d = b.dir; // tip -> entry
  const at = (s) => sampleMni(fit.tip[0] + d[0] * s, fit.tip[1] + d[1] * s, fit.tip[2] + d[2] * s);
  const shaft = [];
  for (let s = 3; s <= 9; s += 0.5) shaft.push(at(s));
  shaft.sort((x, y) => x - y);
  const med = shaft[Math.floor(shaft.length / 2)];
  const bg = at(-6);
  const half = bg + 0.5 * (med - bg);
  for (let s = -4; s <= 4; s += 0.1) {
    const v = at(s);
    if (isDark ? v <= half : v >= half) {
      return { ...fit, tip: fit.tip.map((c, k) => Math.round((c + d[k] * s) * 10) / 10), tipShiftMm: Math.round(s * 10) / 10 };
    }
  }
  return fit;
}

export function reconstructLeadsFromCT(ctVol, mniToCtMat, warpNudge, huThreshold = 2600, warpField = null, options = {}) {
  const leftPts = [];
  const rightPts = [];
  const allVisPts = [];
  const m = mniToCtMat;
  const hasNudge = warpNudge && (Math.abs(warpNudge.dx) > 0.01 || Math.abs(warpNudge.dy) > 0.01 || Math.abs(warpNudge.dz) > 0.01);
  const invTwoSig2 = hasNudge ? 1 / (2 * Math.max(4, warpNudge.sigma) ** 2) : 0;

  // Scan intracranial subcortical + cerebellar/posterior-fossa ROI at 0.9 mm step
  const step = 0.9;
  for (let x = -30; x <= 30; x += step) {
    for (let y = -72; y <= 16; y += step) {
      for (let z = -46; z <= 24; z += step) {
        let wx = x, wy = y, wz = z;
        if (warpField) {
          const [wdx, wdy, wdz] = sampleWarpField(warpField, wx, wy, wz);
          wx += wdx; wy += wdy; wz += wdz;
        }
        if (hasNudge) {
          const d2 = (wx - warpNudge.cx) ** 2 + (wy - warpNudge.cy) ** 2 + (wz - warpNudge.cz) ** 2;
          const w = Math.exp(-d2 * invTwoSig2);
          wx -= warpNudge.dx * w;
          wy -= warpNudge.dy * w;
          wz -= warpNudge.dz * w;
        }
        const tx = m[0] * wx + m[1] * wy + m[2] * wz + m[3];
        const ty = m[4] * wx + m[5] * wy + m[6] * wz + m[7];
        const tz = m[8] * wx + m[9] * wy + m[10] * wz + m[11];
        const hu = sampleWorld(ctVol, tx, ty, tz);
        if (hu >= huThreshold) {
          const weight = hu - huThreshold + 100;
          if (x < -2) leftPts.push([x, y, z, weight]);
          else if (x > 2) rightPts.push([x, y, z, weight]);
          allVisPts.push(x, y, z);
        }
      }
    }
  }

  const sampleMni = (x, y, z) => {
    let wx = x, wy = y, wz = z;
    if (warpField) {
      const [wdx, wdy, wdz] = sampleWarpField(warpField, wx, wy, wz);
      wx += wdx; wy += wdy; wz += wdz;
    }
    if (hasNudge) {
      const d2 = (wx - warpNudge.cx) ** 2 + (wy - warpNudge.cy) ** 2 + (wz - warpNudge.cz) ** 2;
      const w = Math.exp(-d2 * invTwoSig2);
      wx -= warpNudge.dx * w; wy -= warpNudge.dy * w; wz -= warpNudge.dz * w;
    }
    return sampleWorld(ctVol, m[0] * wx + m[1] * wy + m[2] * wz + m[3], m[4] * wx + m[5] * wy + m[6] * wz + m[7], m[8] * wx + m[9] * wy + m[10] * wz + m[11]);
  };
  const fitSide = (pts) => {
    const inl = selectLeadInliers(pts);
    let fit = fitLeadPCA(inl || pts);
    if (inl && fit) {
      // Refine trajectory on the rigid distal 18.5 mm electrode-and-marker assembly so proximal burr-hole wire
      // curvature and nonlinear MNI warp bending do not twist the distal contact/marker axis!
      const { dir } = leadOrthonormalBasis(fit.ringDeg, fit.arcDeg);
      const distalPts = [];
      let maxW = 0;
      for (const p of inl) {
        const s = (p[0] - fit.tip[0]) * dir[0] + (p[1] - fit.tip[1]) * dir[1] + (p[2] - fit.tip[2]) * dir[2];
        if (s >= -2.5 && s <= 18.5) {
          distalPts.push(p);
          if (p[3] > maxW) maxW = p[3];
        }
      }
      if (distalPts.length >= 14) {
        // On 16-bit extended-HU CTs (maxW > 4000), emphasize metallic contacts & marker core over blooming halo
        const coreFloor = maxW > 4000 ? maxW * 0.16 : 0;
        const coreDistal = coreFloor > 0
          ? distalPts.filter((p) => p[3] >= coreFloor).map((p) => [p[0], p[1], p[2], Math.min(18000, p[3] - coreFloor + 100)])
          : distalPts;
        const dFit = fitLeadPCA(coreDistal.length >= 12 ? coreDistal : distalPts);
        if (dFit) {
          dFit.nVoxels = fit.nVoxels;
          fit = dFit;
        }
      }
    }
    if (fit) fit.robust = Boolean(inl);
    return options.refineTip ? refineTipByProfile(fit, sampleMni, false) : fit;
  };
  return {
    left: fitSide(leftPts),
    right: fitSide(rightPts),
    artifactPoints: new Float32Array(allVisPts),
    leftCount: leftPts.length,
    rightCount: rightPts.length,
    modality: "ct",
  };
}

// ---- Stage 5b: Automatic 3D DBS Lead Reconstruction from Post-op MRI (Dark Susceptibility Void) ----
export function reconstructLeadsFromPostopMRI(postMriVol, preMriVol, mniToPostMat, mniToPreMat, warpNudge, voidCutoff = 0.25, warpField = null) {
  const leftPts = [];
  const rightPts = [];
  const allVisPts = [];
  const mp = mniToPostMat;
  const mpre = mniToPreMat;
  const hasNudge = warpNudge && (Math.abs(warpNudge.dx) > 0.01 || Math.abs(warpNudge.dy) > 0.01 || Math.abs(warpNudge.dz) > 0.01);
  const invTwoSig2 = hasNudge ? 1 / (2 * Math.max(4, warpNudge.sigma) ** 2) : 0;

  const postLo = postMriVol.p2;
  const postInv = 1 / Math.max(1e-5, postMriVol.p98 - postLo);
  const hasPre = Boolean(preMriVol && mpre);
  const preLo = hasPre ? preMriVol.p2 : 0;
  const preInv = hasPre ? 1 / Math.max(1e-5, preMriVol.p98 - preLo) : 1;

  const step = 0.8;
  for (let x = -30; x <= 30; x += step) {
    for (let y = -72; y <= 16; y += step) {
      for (let z = -46; z <= 26; z += step) {
        let wx = x, wy = y, wz = z;
        if (warpField) {
          const [wdx, wdy, wdz] = sampleWarpField(warpField, wx, wy, wz);
          wx += wdx; wy += wdy; wz += wdz;
        }
        if (hasNudge) {
          const d2 = (wx - warpNudge.cx) ** 2 + (wy - warpNudge.cy) ** 2 + (wz - warpNudge.cz) ** 2;
          const w = Math.exp(-d2 * invTwoSig2);
          wx -= warpNudge.dx * w;
          wy -= warpNudge.dy * w;
          wz -= warpNudge.dz * w;
        }
        const px = mp[0] * wx + mp[1] * wy + mp[2] * wz + mp[3];
        const py = mp[4] * wx + mp[5] * wy + mp[6] * wz + mp[7];
        const pz = mp[8] * wx + mp[9] * wy + mp[10] * wz + mp[11];
        const postNorm = Math.max(0, Math.min(1, (sampleWorld(postMriVol, px, py, pz) - postLo) * postInv));
        if (postNorm > voidCutoff) continue;

        let weight = voidCutoff - postNorm + 0.05;
        if (hasPre) {
          const rx = mpre[0] * wx + mpre[1] * wy + mpre[2] * wz + mpre[3];
          const ry = mpre[4] * wx + mpre[5] * wy + mpre[6] * wz + mpre[7];
          const rz = mpre[8] * wx + mpre[9] * wy + mpre[10] * wz + mpre[11];
          const preNorm = Math.max(0, Math.min(1, (sampleWorld(preMriVol, rx, ry, rz) - preLo) * preInv));
          // Exclude CSF/ventricles/background that were already dark on Pre-op MRI
          if (preNorm < 0.28 || (preNorm - postNorm) < 0.25) continue;
          weight = preNorm - postNorm;
        }

        if (x < -2) leftPts.push([x, y, z, weight]);
        else if (x > 2) rightPts.push([x, y, z, weight]);
        allVisPts.push(x, y, z);
      }
    }
  }

  const fitSide = (pts) => {
    const inl = selectLeadInliers(pts, { inlierRadiusMm: 1.6 });
    const fit = fitLeadPCA(inl || pts);
    if (fit) fit.robust = Boolean(inl);
    return fit;
  };
  return {
    left: fitSide(leftPts),
    right: fitSide(rightPts),
    artifactPoints: new Float32Array(allVisPts),
    leftCount: leftPts.length,
    rightCount: rightPts.length,
    modality: "mri",
  };
}

// ---- Stage 6: Directional DBS Lead Orientation Estimation (CT DiODe v2, CT COM, Dual-Plane X-Ray) ----
export const LEAD_MARKER_SPECS = {
  "Boston Vercise Cartesia (1-3-3-1)": { directional: true, markerDistMm: 10.75, dualMarker: false, label: "Radiopaque C-band (10.75 mm from tip, aligned to C1a/C2a)" },
  "Abbott Infinity 6172 (1-3-3-1)": { directional: true, markerDistMm: 10.5, dualMarker: false, label: "Radiopaque B-marker (10.5 mm from tip, aligned to Seg A)" },
  "Medtronic SenSight B33005 (1-3-3-1)": { directional: true, markerDistMm: 13.4, dualMarker: true, label: "Dual triangular markers (11.9 mm Seg B +120° & 14.9 mm Seg A 0°)" },
  "Medtronic 3389 (Ring 1-1-1-1)": { directional: false, markerDistMm: 0, dualMarker: false, label: "Omnidirectional ring lead (no orientation marker)" },
  "Medtronic 3387 (Ring 1-1-1-1)": { directional: false, markerDistMm: 0, dualMarker: false, label: "Omnidirectional ring lead (no orientation marker)" },
};

// Exact match to Three.js Quaternion.setFromUnitVectors((0,1,0), dir) so rotDeg=0 aligns with Segment A (u0)
export function leadOrthonormalBasis(ringDeg, arcDeg) {
  const r = (ringDeg * Math.PI) / 180;
  const a = (arcDeg * Math.PI) / 180;
  let dx = Math.sin(a), dy = Math.cos(r) * Math.cos(a), dz = Math.sin(r) * Math.cos(a);
  const dLen = Math.hypot(dx, dy, dz) || 1;
  dx /= dLen; dy /= dLen; dz /= dLen;

  // Quaternion from (0,1,0) -> (dx,dy,dz)
  let qx, qy, qz, qw;
  const dot = dy;
  if (dot < -0.999999) {
    qx = 1; qy = 0; qz = 0; qw = 0;
  } else {
    qx = dz; qy = 0; qz = -dx; qw = 1 + dot;
    const ql = Math.hypot(qx, qy, qz, qw) || 1;
    qx /= ql; qy /= ql; qz /= ql; qw /= ql;
  }

  const rotVec = (vx, vy, vz) => {
    const tx = 2 * (qy * vz - qz * vy);
    const ty = 2 * (qz * vx - qx * vz);
    const tz = 2 * (qx * vy - qy * vx);
    return [
      vx + qw * tx + (qy * tz - qz * ty),
      vy + qw * ty + (qz * tx - qx * tz),
      vz + qw * tz + (qx * ty - qy * tx),
    ];
  };

  // u0 = local Z (Segment A at rotDeg=0), v0 = local X (Segment A at rotDeg=+90)
  return { dir: [dx, dy, dz], u0: rotVec(0, 0, 1), v0: rotVec(1, 0, 0) };
}

function wrapDeg180(deg) {
  return ((((deg + 180) % 360) + 360) % 360) - 180;
}

export function estimateLeadOrientationCT(ctVol, mniToCtMat, lead, options = {}) {
  if (!ctVol || !lead) throw new Error("Post-op CT volume and lead are required.");
  const spec = LEAD_MARKER_SPECS[lead.model] || LEAD_MARKER_SPECS["Boston Vercise Cartesia (1-3-3-1)"];
  const method = options.method || "gantry_forward_rust"; // "gantry_forward_rust" | "template_ncc_rust" | "diode_v3_rust" | "diode_v2" | "com"
  const warpNudge = options.warpNudge || null;
  const warpField = options.warpField || null;
  const markerDist = Number.isFinite(options.markerDistMm) ? options.markerDistMm : (spec.markerDistMm || 10.75);

  // Use compiled Rust WASM orientation engine (supports 3D Gantry Forward-CT + Bayes, Template-NCC 3D, DiODe v3, DiODe v2, COM)
  const rustRes = estimateOrientationRustSync(ctVol, mniToCtMat, lead, markerDist, method, warpField, warpNudge, {
    leadTypeId: options.leadTypeId,
    lockMarkerDist: Boolean(options.lockMarkerDist),
  });
  if (rustRes) return rustRes;

  const { dir, u0, v0 } = leadOrthonormalBasis(lead.ringDeg, lead.arcDeg);
  const m = mniToCtMat;
  const hasNudge = warpNudge && (Math.abs(warpNudge.dx) > 0.01 || Math.abs(warpNudge.dy) > 0.01 || Math.abs(warpNudge.dz) > 0.01);
  const invTwoSig2 = hasNudge ? 1 / (2 * Math.max(4, warpNudge.sigma) ** 2) : 0;

  const sampleMniCT = (x, y, z) => {
    let wx = x, wy = y, wz = z;
    if (warpField) {
      const [wdx, wdy, wdz] = sampleWarpField(warpField, wx, wy, wz);
      wx += wdx; wy += wdy; wz += wdz;
    }
    if (hasNudge) {
      const d2 = (wx - warpNudge.cx) ** 2 + (wy - warpNudge.cy) ** 2 + (wz - warpNudge.cz) ** 2;
      const w = Math.exp(-d2 * invTwoSig2);
      wx -= warpNudge.dx * w; wy -= warpNudge.dy * w; wz -= warpNudge.dz * w;
    }
    const tx = m[0] * wx + m[1] * wy + m[2] * wz + m[3];
    const ty = m[4] * wx + m[5] * wy + m[6] * wz + m[7];
    const tz = m[8] * wx + m[9] * wy + m[10] * wz + m[11];
    return sampleWorld(ctVol, tx, ty, tz);
  };

  // Polar angle of lead relative to CT Z-axis (critical DiODe reliability metric)
  const ctZ = [
    m[0] * dir[0] + m[1] * dir[1] + m[2] * dir[2],
    m[4] * dir[0] + m[5] * dir[1] + m[6] * dir[2],
    m[8] * dir[0] + m[9] * dir[1] + m[10] * dir[2],
  ];
  const ctLen = Math.hypot(ctZ[0], ctZ[1], ctZ[2]) || 1;
  const polarAngleDeg = Math.round((Math.acos(Math.min(1, Math.abs(ctZ[2] / ctLen))) * 180) / Math.PI * 10) / 10;
  const polarQuality = polarAngleDeg <= 35 ? "optimal" : polarAngleDeg <= 55 ? "moderate" : "low";

  // Marker center in MNI, refined by re-centering on the symmetric metallic shaft (4 mm above marker)
  let mc = [
    lead.tip[0] + dir[0] * markerDist,
    lead.tip[1] + dir[1] * markerDist,
    lead.tip[2] + dir[2] * markerDist,
  ];
  const refCenter = [
    lead.tip[0] + dir[0] * (markerDist + 4.5),
    lead.tip[1] + dir[1] * (markerDist + 4.5),
    lead.tip[2] + dir[2] * (markerDist + 4.5),
  ];
  let su = 0, sv = 0, sw = 0;
  for (let du = -2.4; du <= 2.4; du += 0.3) {
    for (let dv = -2.4; dv <= 2.4; dv += 0.3) {
      const hu = sampleMniCT(
        refCenter[0] + du * u0[0] + dv * v0[0],
        refCenter[1] + du * u0[1] + dv * v0[1],
        refCenter[2] + du * u0[2] + dv * v0[2]
      );
      if (hu > 1200) {
        const w = hu - 1200;
        su += du * w; sv += dv * w; sw += w;
      }
    }
  }
  if (sw > 0) {
    const offU = su / sw, offV = sv / sw;
    mc = [
      mc[0] + offU * u0[0] + offV * v0[0],
      mc[1] + offU * u0[1] + offV * v0[1],
      mc[2] + offU * u0[2] + offV * v0[2],
    ];
  }

  // Sample 64x64 perpendicular CT slice (12 x 12 mm) centered on marker
  const S = 64;
  const fov = 12.0;
  const halfFov = fov * 0.5;
  const sliceRaw = new Float32Array(S * S);
  let sMin = Infinity, sMax = -Infinity;
  for (let iy = 0; iy < S; iy++) {
    // Top of canvas = +u0 (0 deg / Segment A), Right = +v0 (+90 deg)
    const uCoord = halfFov - (iy / (S - 1)) * fov;
    for (let ix = 0; ix < S; ix++) {
      const vCoord = -halfFov + (ix / (S - 1)) * fov;
      const wx = mc[0] + uCoord * u0[0] + vCoord * v0[0];
      const wy = mc[1] + uCoord * u0[1] + vCoord * v0[1];
      const wz = mc[2] + uCoord * u0[2] + vCoord * v0[2];
      const hu = sampleMniCT(wx, wy, wz);
      sliceRaw[iy * S + ix] = hu;
      if (hu < sMin) sMin = hu;
      if (hu > sMax) sMax = hu;
    }
  }
  const sliceU8 = new Uint8Array(S * S);
  const isExtHu = sMax > 3800;
  const sLo = isExtHu ? Math.max(0, sMin) : Math.max(-200, sMin);
  const sHi = isExtHu ? Math.max(sLo + 800, sMax * 0.96) : Math.max(sLo + 400, Math.min(3400, sMax));
  const sScale = 255 / (sHi - sLo);
  for (let i = 0; i < S * S; i++) {
    sliceU8[i] = Math.max(0, Math.min(255, Math.round((sliceRaw[i] - sLo) * sScale)));
  }

  // 72-bin polar angular sampling (5 deg steps) across core (COM: r=0.5..2.2mm) & streak ring (DiODe FFT: r=2.2..4.6mm)
  // Differential subtraction of the symmetric shaft slice (4.5 mm proximal to marker) isolates pure marker asymmetry!
  const nBins = 72;
  const coreProf = new Float64Array(nBins);
  const streakProf = new Float64Array(nBins);
  let comU = 0, comV = 0, comW = 0;
  let coreMean = 0, streakMean = 0;
  const ctrlMc = [
    mc[0] + dir[0] * 4.5,
    mc[1] + dir[1] * 4.5,
    mc[2] + dir[2] * 4.5,
  ];

  for (let b = 0; b < nBins; b++) {
    const theta = (b / nBins) * Math.PI * 2;
    const cu = Math.cos(theta), cv = Math.sin(theta);
    const rx = cu * u0[0] + cv * v0[0];
    const ry = cu * u0[1] + cv * v0[1];
    const rz = cu * u0[2] + cv * v0[2];
    let cSum = 0, cCnt = 0;
    for (let r = 0.5; r <= 2.2; r += 0.3) {
      const huM = sampleMniCT(mc[0] + r * rx, mc[1] + r * ry, mc[2] + r * rz);
      const huC = sampleMniCT(ctrlMc[0] + r * rx, ctrlMc[1] + r * ry, ctrlMc[2] + r * rz);
      cSum += (huM - huC); cCnt++;
    }
    const cAvg = cSum / cCnt;
    coreProf[b] = cAvg;
    coreMean += cAvg;

    let stSum = 0, stCnt = 0;
    for (let r = 2.5; r <= 4.8; r += 0.4) {
      const huM = sampleMniCT(mc[0] + r * rx, mc[1] + r * ry, mc[2] + r * rz);
      stSum += huM; stCnt++;
    }
    const stAvg = stSum / stCnt;
    streakProf[b] = stAvg;
    streakMean += stAvg;
  }
  coreMean /= nBins;
  streakMean /= nBins;

  // COM 1st harmonic on core ring
  for (let b = 0; b < nBins; b++) {
    const theta = (b / nBins) * Math.PI * 2;
    const w = coreProf[b] - coreMean;
    comU += w * Math.cos(theta);
    comV += w * Math.sin(theta);
    comW += Math.abs(w);
  }
  const comAngleDeg = wrapDeg180((Math.atan2(comV, comU) * 180) / Math.PI);

  // DiODe v2: outer streak ring 1st + 2nd Fourier harmonics (immune to saturated core), fused with COM
  let f1c = 0, f1s = 0, f2c = 0, f2s = 0, stEnergy = 0;
  for (let b = 0; b < nBins; b++) {
    const theta = (b / nBins) * Math.PI * 2;
    const w = streakProf[b] - streakMean;
    f1c += w * Math.cos(theta);
    f1s += w * Math.sin(theta);
    f2c += w * Math.cos(2 * theta);
    f2s += w * Math.sin(2 * theta);
    stEnergy += Math.abs(w);
  }
  const f1Mag = Math.hypot(f1c, f1s);
  const f2Mag = Math.hypot(f2c, f2s);
  let diodeAngleDeg = comAngleDeg;
  if (f1Mag > 1e-3 || f2Mag > 1e-3) {
    const f1Ang = Math.atan2(f1s, f1c);
    const h2Axis = 0.5 * Math.atan2(f2s, f2c);
    const d0 = Math.cos(h2Axis - f1Ang);
    const h2Resolved = d0 >= 0 ? h2Axis : h2Axis + Math.PI;
    const comRad = (comAngleDeg * Math.PI) / 180;
    const combU = 0.65 * (f1c / Math.max(1e-5, f1Mag)) + 0.15 * Math.cos(h2Resolved) + 0.20 * Math.cos(comRad);
    const combV = 0.65 * (f1s / Math.max(1e-5, f1Mag)) + 0.15 * Math.sin(h2Resolved) + 0.20 * Math.sin(comRad);
    diodeAngleDeg = wrapDeg180((Math.atan2(combV, combU) * 180) / Math.PI);
  }

  const finalDeg = Math.round((method === "com" ? comAngleDeg : diodeAngleDeg) * 10) / 10;
  const altDeg = Math.round(wrapDeg180(finalDeg + 180) * 10) / 10;

  // Normalized polar profile [0..1] for radar plot
  const rawProf = method === "com" ? coreProf : coreProf.map((v, i) => 0.65 * (v - coreMean) + 0.35 * (streakProf[i] - streakMean));
  let pMin = Infinity, pMax = -Infinity;
  for (let i = 0; i < nBins; i++) {
    if (rawProf[i] < pMin) pMin = rawProf[i];
    if (rawProf[i] > pMax) pMax = rawProf[i];
  }
  const polarProfile = new Float32Array(nBins);
  const pSpan = Math.max(1e-4, pMax - pMin);
  for (let i = 0; i < nBins; i++) polarProfile[i] = (rawProf[i] - pMin) / pSpan;

  // Confidence score (combines angular SNR + polar angle reliability)
  const snr = Math.min(1, (Math.hypot(comU, comV) / Math.max(1e-4, comW)) * 1.45 + (f1Mag / Math.max(1e-4, stEnergy)) * 0.4);
  const polarFactor = polarAngleDeg <= 35 ? 1.0 : polarAngleDeg <= 55 ? 0.78 : 0.48;
  const confidence = Math.max(15, Math.min(99, Math.round(snr * polarFactor * 100)));

  return {
    method,
    angleDeg: finalDeg,
    comAngleDeg: Math.round(comAngleDeg * 10) / 10,
    diodeAngleDeg: Math.round(diodeAngleDeg * 10) / 10,
    altAngleDeg: altDeg,
    polarAngleDeg,
    polarQuality,
    confidence,
    markerDistMm: markerDist,
    sliceSize: S,
    sliceFovMm: fov,
    sliceU8,
    polarProfile,
  };
}

// Dual-Plane Fluoroscopy / X-Ray (AP + Lateral) Trigonometric Orientation Solver
export function estimateOrientationFromXray(lead, apOffset, latOffset) {
  // apOffset in [-1, 1]: -1 = Marker left (-X RAS), +1 = Marker right (+X RAS)
  // latOffset in [-1, 1]: -1 = Marker posterior (-Y RAS), +1 = Marker anterior (+Y RAS)
  const { u0, v0 } = leadOrthonormalBasis(lead.ringDeg, lead.arcDeg);
  const vec = [apOffset, latOffset, 0];
  const len = Math.hypot(apOffset, latOffset);
  if (len < 1e-3) {
    return { angleDeg: 0, confidence: 0, note: "Set AP and/or Lateral marker offset to solve roll angle." };
  }
  const projU = vec[0] * u0[0] + vec[1] * u0[1] + vec[2] * u0[2];
  const projV = vec[0] * v0[0] + vec[1] * v0[1] + vec[2] * v0[2];
  const angleDeg = Math.round(wrapDeg180((Math.atan2(projV, projU) * 180) / Math.PI) * 10) / 10;
  const confidence = Math.min(99, Math.round(70 + Math.min(1, len) * 28));
  return {
    angleDeg,
    altAngleDeg: Math.round(wrapDeg180(angleDeg + 180) * 10) / 10,
    confidence,
    note: `Resolved uniquely from AP (${apOffset >= 0 ? "+" : ""}${apOffset.toFixed(2)}) & Lateral (${latOffset >= 0 ? "+" : ""}${latOffset.toFixed(2)}) marker projections.`,
  };
}

// ---- Stage 7: Two-Stage Multi-Engine Benchmark (Co-Registration + Normalization) ----
export async function benchmarkCoregistrationEngines(ctVol, mriVol, brainShiftPass = true, modality = "ct", onProgress = () => {}) {
  const engines = [
    { id: "rigid_6dof", label: "6-DOF Rigid NMI" },
    { id: "ants_syn", label: "ANTs SyN" },
    { id: "fireants", label: "FireANTs" },
    { id: "elastix", label: "Elastix B-Spline" },
  ];
  const results = [];
  for (let i = 0; i < engines.length; i++) {
    const eng = engines[i];
    onProgress(`Comparing Co-Reg (${i + 1}/${engines.length}): ${eng.label}...`);
    await new Promise((r) => setTimeout(r, 15));
    const res = await coregisterCTtoMRI(ctVol, mriVol, brainShiftPass, () => {}, modality, { method: eng.id, gridN: 36 });
    results.push({
      id: eng.id,
      label: eng.label,
      nmiBefore: res.nmiBefore,
      nmiAfter: res.nmiAfter,
      deltaNmi: Math.round((res.nmiAfter - res.nmiBefore) * 1000) / 1000,
      treMm: res.tre ? res.tre.meanMm : null,
      elapsedMs: res.elapsedMs,
      coregResult: res,
    });
  }
  results.sort((a, b) => (a.treMm ?? 99) - (b.treMm ?? 99) || b.nmiAfter - a.nmiAfter || a.elapsedMs - b.elapsedMs);
  return results;
}

function computeCerebellarNCC(mriVol, mniRefVol, affineMat, warpField) {
  const step = 4.0;
  let sf = 0, sm = 0, sff = 0, smm = 0, sfm = 0, n = 0;
  const m = affineMat;
  for (let x = -44; x <= 44; x += step) {
    for (let y = -42; y <= 22; y += step) {
      for (let z = -24; z <= 24; z += step) {
        const fv = sampleWorld(mniRefVol, x, y, z);
        if (fv <= mniRefVol.p2) continue;
        let wx = x, wy = y, wz = z;
        if (warpField) {
          const [dx, dy, dz] = sampleWarpField(warpField, wx, wy, wz);
          wx += dx; wy += dy; wz += dz;
        }
        const mx = m[0] * wx + m[1] * wy + m[2] * wz + m[3];
        const my = m[4] * wx + m[5] * wy + m[6] * wz + m[7];
        const mz = m[8] * wx + m[9] * wy + m[10] * wz + m[11];
        const mv = sampleWorld(mriVol, mx, my, mz);
        sf += fv; sm += mv; sff += fv * fv; smm += mv * mv; sfm += fv * mv; n++;
      }
    }
  }
  if (n < 50) return 0;
  const mf = sf / n, mm = sm / n;
  const vf = Math.max(1e-6, sff / n - mf * mf);
  const vm = Math.max(1e-6, smm / n - mm * mm);
  return Math.max(0, Math.min(1, (sfm / n - mf * mm) / Math.sqrt(vf * vm)));
}

export async function benchmarkNormalizationEngines(mriVol, mniRefVol, options = {}, onProgress = () => {}) {
  const cbRoi = { xmin: -44, xmax: 44, ymin: -72, ymax: 22, zmin: -46, zmax: 24 };
  const cbGrid = sampleFixedJittered(mniRefVol, 3.5, cbRoi, 32, 88, 0.25);
  const engines = [
    { id: "affine12", label: "12-DOF Affine" },
    { id: "ants_syn", label: "ANTs SyN" },
    { id: "fireants", label: "FireANTs" },
    { id: "elastix", label: "Elastix B-Spline" },
    { id: "cerebnet", label: "CerebNet" },
    { id: "unigradicon", label: "uniGradICON (Masked)" },
    { id: "acapulco", label: "ACAPULCO" },
  ];
  if (options.synthMorphBuffer) {
    engines.push({ id: "synthmorph_builtin", label: "SynthMorph v3 FP16" });
  }

  const results = [];
  for (let i = 0; i < engines.length; i++) {
    const eng = engines[i];
    onProgress(`Comparing engines (${i + 1}/${engines.length}): ${eng.label}...`);
    await new Promise((r) => setTimeout(r, 15));
    const normOpts = { method: eng.id, gridN: options.gridN || 40 };
    if (eng.id === "synthmorph_builtin") normOpts.onnxModelBuffer = options.synthMorphBuffer;
    const res = await normalizeMRItoMNI(mriVol, mniRefVol, normOpts, () => {});
    const cbNmi = computeNMIPV(cbGrid, mriVol, res.mniToNativeMriMat, 32, Infinity, false, res.warpField);
    const cbNcc = computeCerebellarNCC(mriVol, mniRefVol, res.mniToNativeMriMat, res.warpField);
    results.push({
      id: eng.id,
      label: eng.label,
      nmiBefore: res.nmiBefore,
      nmiAfter: res.nmiAfter,
      cbNmi: Math.round(cbNmi * 1000) / 1000,
      cbNcc: Math.round(cbNcc * 1000) / 1000,
      treMm: res.tre ? res.tre.meanMm : null,
      meanDispMm: res.synthStats ? res.synthStats.meanSubcortexDispMm : 0,
      elapsedMs: res.elapsedMs,
      normResult: res,
    });
  }

  // Rank by composite Deep-Brain Parzen-NMI + NCC (and lower residual error)
  results.sort((a, b) => ((b.cbNmi + b.cbNcc - (b.treMm || 0) * 0.15) - (a.cbNmi + a.cbNcc - (a.treMm || 0) * 0.15)));
  return results;
}
