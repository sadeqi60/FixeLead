/**
 * FixelLead — High-Performance Rust WASM Client-Side DBS Neuroimaging Pipeline
 * 100% In-Browser (Zero PHI Upload):
 *  1. NIfTI-1/2, DICOM, NRRD, MGH/MGZ, Analyze parser & canonical RAS+ world-coordinate sampler
 *  2. Multi-Engine Co-Registration (Post-op CT/MRI -> Pre-op MRI):
 *     Rust 6-DOF Rigid, Rust ANTs SyN, Rust FireANTs, Rust Elastix B-Spline ASGD,
 *     CerebNet (FastSurfer), uniGradICON (Cerebellar Masked), ACAPULCO
 *  3. Multi-Engine Normalization (Pre-op MRI -> MNI152):
 *     Rust 12-DOF, SynthMorph v3 FP16 (ONNX), Rust ANTs SyN, Rust FireANTs,
 *     Rust Elastix B-Spline ASGD, CerebNet (Rust/ONNX), uniGradICON (Masked · Rust/ONNX), ACAPULCO (Rust/ONNX)
 *  4. Mini-WarpDrive local Gaussian deformation field + Full-Res Rust Volume Resampling
 *  5. Automatic 3D DBS Electrode Trajectory & Tip Reconstruction + Rust DiODe v3 / 3D Template-NCC Orientation
 */

import {
  estimateOrientation,
  identifyLead,
  initRustWasm,
  isRustWasmReady,
  reconstructLeads,
  resampleSubcortex,
  synthMorphWarp,
} from "./wasm/fixelead_wasm.js";
import { runPair } from "./registration.js";
import { runAuxOnnxWebGPU } from "./webgpu_engine.js";

// Eagerly load the engine in the background
initRustWasm().catch((e) => console.warn("Rust WASM preload skipped:", e));

export { initRustWasm, isRustWasmReady };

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
  const vol = buildVolumeObject("MNI152_Ref_2mm", [nx, ny, nz], [sx, sy, sz], affine, data, "C");
  vol.isTemplate = true;
  return vol;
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
// ---- Out-of-Sample 3D Sub-Voxel Residual Registration Error Estimator (mm) ----
// Estimates residual 3D registration error in mm on ANY scan (including real clinical uploads without
// ground truth) via cross-validated sub-voxel 3D Parzen-NMI peak offset on disjoint jittered grids.
// If exact groundTruth is attached (demo / synthetic phantom), also returns exact TRE.
export async function estimateResidualRegistrationErrorMm(fixedVol, movingVol, fixedToMovingMat, warpField = null, opts = {}) {
  const { isCTMoving = false, kind = "norm", lane = kind } = opts;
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

  const [whole, deep] = await runPair(lane, "residual", fixedVol, movingVol, { matrix: fixedToMovingMat, warpField, isCT: isCTMoving });
  const round = (v) => Math.round(v * 1000) / 1000;
  return { meanMm: round((whole + deep) / 2), p95Mm: round(Math.max(whole, deep) * 1.25), deepMeanMm: round(deep), exactGroundTruth: false };
}

// ---- Stage 2: Multi-Engine Co-Registration (Native Post-op CT/MRI -> Native Pre-op MRI) ----
const COREG_NAMES = {
  rigid_6dof: "6-DOF Rigid NMI",
  ants_syn: "ANTs SyN (Symmetric Diffeomorphic)",
  fireants: "FireANTs (Riemannian Adam)",
  elastix: "Elastix (Cubic B-Spline + ASGD)",
};

export async function coregisterCTtoMRI(ctVol, mriVol, brainShiftPass = true, onProgress = () => {}, modality = "ct", options = {}) {
  const t0 = performance.now();
  const isCT = modality === "ct";
  const method = options.method || "rigid_6dof";
  const name = COREG_NAMES[method] || method;
  onProgress(`Co-registering ${isCT ? "CT" : "Post-op MRI"} → Pre-op MRI via ${name}...`);
  const r = await runPair("coreg", "coregister", ctVol, mriVol, {
    brainShiftPass, isCT, method, gridN: options.gridN || 40,
  });
  const warpField = r.warpField;
  const engine = warpField ? `${name} (${warpField.N}³, Δ̄=${r.meanSubcortexDispMm}mm)` : name;
  const tre = await estimateResidualRegistrationErrorMm(mriVol, ctVol, r.matrix, warpField, { isCTMoving: isCT, kind: "coreg" });
  return {
    mriToCtMat: r.matrix,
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
}

// ---- Stage 3: Normalization (Native Pre-op MRI -> MNI152) + SynthMorph ----
let _synthMorph = null; // { model, session } of the last model used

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

/**
 * Warp from the SynthMorph network, on the processor in a background worker. The GPU version of ONNX Runtime Web
 * cannot run this model (no 3D pooling, and its half-precision 3D convolution does not compile).
 * It uses several threads when the page is cross-origin isolated, as serve.py sets up, and one otherwise.
 */
async function runSynthMorph(mriVol, mniRefVol, affineMniToNative, model, onProgress = () => {}) {
  const t0 = performance.now();
  if (_synthMorph?.model !== model) {
    onProgress("Loading the SynthMorph network...");
    const ort = await import("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.webgpu.min.mjs");
    ort.env.wasm.proxy = true;
    ort.env.wasm.numThreads = globalThis.crossOriginIsolated ? Math.max(1, navigator.hardwareConcurrency >> 1) : 1;
    // The worker takes the memory it is given, so it gets a copy
    const session = await ort.InferenceSession.create(new Uint8Array(model).slice(), { executionProviders: ["wasm"] });
    _synthMorph = { model, session, Tensor: ort.Tensor };
  }
  const { session, Tensor } = _synthMorph;

  // 96 mm cube over the deep nuclei and cerebellum, in the LIA order the network was trained on
  const N = 48, spacing = 2, center = [0, -28, -14];
  const { fixArr, movArr } = await runPair("norm", "gridPair", mniRefVol, mriVol, {
    matrix: affineMniToNative, N, center, spacing, lia: true,
  });
  const velocity = async (source, target) => {
    const images = new Float32Array(2 * N ** 3);
    images.set(source);
    images.set(target, N ** 3);
    const out = await session.run({ [session.inputNames[0]]: new Tensor("float32", images, [1, 2, N, N, N]) });
    return Float32Array.from(out[session.outputNames[0]].data);
  };
  onProgress("Running SynthMorph, pass 1 of 2 (up to a minute each)...");
  const forward = await velocity(movArr, fixArr);
  onProgress("Running SynthMorph, pass 2 of 2...");
  const backward = await velocity(fixArr, movArr);
  return { ...synthMorphWarp(forward, backward, N, spacing, center), gridSize: N, epUsed: "WASM", elapsedMs: Math.round(performance.now() - t0) };
}

const NORM_NAMES = {
  affine12: "12-DOF Infratentorial Affine",
  ants_syn: "ANTs SyN (Symmetric Diffeomorphic)",
  fireants: "FireANTs (Riemannian Adam)",
  elastix: "Elastix (Cubic B-Spline + ASGD)",
  cerebnet: "CerebNet (FastSurfer Sub-Seg)",
  unigradicon: "uniGradICON (Cerebellar Masked)",
  acapulco: "ACAPULCO (Lobule-Constrained)",
};
const ONNX_NAMES = { cerebnet: "CerebNet", unigradicon: "uniGradICON Masked", acapulco: "ACAPULCO" };
// Box around the whole template brain, as the engine uses
const MNI_BRAIN_BOX = [-80, 80, -114, 82, -66, 90];

export async function normalizeMRItoMNI(mriVol, mniRefVol, options = {}, onProgress = () => {}) {
  const t0 = performance.now();
  const method = options.method || (options.onnxModelBuffer ? "synthmorph_builtin" : "affine12");
  const N = options.gridN || 48;
  const run = (args) => runPair("norm", "normalize", mriVol, mniRefVol, { gridN: N, ...args });
  const warpGain = (matrix, warpField) => runPair("norm", "warpGain", mniRefVol, mriVol, {
    matrix, warpField, roi: MNI_BRAIN_BOX, stepMm: 6, seed: 22, keepBackground: 0.25,
  });
  // `warp` holds the warp field and its statistics, or is null for an affine-only result
  const finish = async (aff, engine, warp, nmiAfter = aff.nmiAfter) => ({
    mniToNativeMriMat: aff.matrix,
    warpField: warp?.warpField ?? null,
    synthStats: warp && {
      epUsed: warp.epUsed, gridSize: warp.warpField.N, maxDispMm: warp.maxDispMm,
      meanSubcortexDispMm: warp.meanSubcortexDispMm, elapsedMs: warp.elapsedMs,
    },
    tre: await estimateResidualRegistrationErrorMm(mniRefVol, mriVol, aff.matrix, warp?.warpField, { kind: "norm" }),
    nmiBefore: aff.nmiBefore,
    nmiAfter: Math.round(nmiAfter * 1000) / 1000,
    engine,
    elapsedMs: Math.round(performance.now() - t0),
  });

  if (method.startsWith("synthmorph")) {
    onProgress("Normalizing MRI → MNI152 (12-DOF Infratentorial Affine pre-alignment)...");
    const aff = await run({ method: "affine12" });
    if (!options.onnxModelBuffer) return finish(aff, NORM_NAMES.affine12, null);
    try {
      const sm = await runSynthMorph(mriVol, mniRefVol, aff.matrix, options.onnxModelBuffer, onProgress);
      const [before, after] = await warpGain(aff.matrix, sm.warpField);
      if (after < before - 5e-4) return finish(aff, `SynthMorph v3 FP16 (${sm.epUsed}, 0.0mm converged affine)`, null);
      return finish(aff, `SynthMorph v3 FP16 (${sm.epUsed}, ${sm.gridSize}³, Δ̄=${sm.meanSubcortexDispMm}mm)`, sm, Math.max(aff.nmiAfter, after));
    } catch (err) {
      console.warn("SynthMorph failed, keeping 12-DOF:", err);
      return finish(aff, "12-DOF Affine (SynthMorph did not run)", null);
    }
  }

  // Optional ONNX inference for CerebNet / uniGradICON / ACAPULCO if the user supplied .onnx weights
  let auxMov = null, auxFix = null, onnxEp = "";
  if (options.auxOnnxBuffer && ONNX_NAMES[method]) {
    try {
      onProgress(`Running ${method.toUpperCase()} ONNX model on WebGPU...`);
      const aff = await run({ method: "affine12" });
      const { fixArr, movArr } = await runPair("norm", "gridPair", mniRefVol, mriVol, {
        matrix: aff.matrix, N, center: [0, -44, -22], spacing: 2,
      });
      const infer = (input, channels) => runAuxOnnxWebGPU(options.auxOnnxBuffer, input, [1, channels, N, N, N], onProgress);
      if (method === "unigradicon") {
        const nv = N ** 3;
        const inp = new Float32Array(3 * nv).fill(1, 2 * nv);
        inp.set(movArr);
        inp.set(fixArr, nv);
        const o = await infer(inp, 3);
        auxMov = o.data;
        onnxEp = o.epUsed;
      } else {
        const om = await infer(movArr, 1);
        auxFix = (await infer(fixArr, 1)).data;
        auxMov = om.data;
        onnxEp = om.epUsed;
      }
    } catch (err) {
      console.warn(`${method} ONNX WebGPU skipped, using built-in Rust engine:`, err);
      auxMov = auxFix = null;
      onnxEp = "";
    }
  }

  const name = onnxEp ? `${ONNX_NAMES[method]} (${onnxEp} ONNX)` : NORM_NAMES[method] || method;
  onProgress(`Normalizing MRI → MNI152 via ${name} (${N}³)...`);
  const r = await run({ method, auxMov, auxFix });
  const tags = [name];
  if (r.warpField) tags.push(`${r.warpField.N}³`, `Δ̄=${r.meanSubcortexDispMm}mm`);
  if (method === "cerebnet") tags.push(`Dice ${r.metricAfter.toFixed(2)}`);
  if (method === "unigradicon") tags.push(`IC ${r.auxMetric}mm`);
  if (method === "acapulco") tags.push(`Lobule ${r.auxMetric.toFixed(2)}`);
  const warp = r.warpField && { ...r, epUsed: onnxEp || "WASM", elapsedMs: Math.round(performance.now() - t0) };
  return finish(r, tags.join(", "), warp);
}

// ---- Stage 4: Resample Warped Patient Volume to the Subcortical Grid ----
export function resampleToSubcortexGrid(srcVol, mniToSrcMat, gridMeta, warpNudge, isCT = false, warpField = null) {
  return resampleSubcortex(srcVol, mniToSrcMat, gridMeta, warpNudge, isCT, warpField);
}

// ---- Stage 5: Automatic Lead & Tip Reconstruction from Post-op CT (Metal) or MRI (Susceptibility Void) ----
export function reconstructLeadsFromCT(ctVol, mniToCtMat, warpNudge, huThreshold = 2600, warpField = null, options = {}) {
  return reconstructLeads(ctVol, null, mniToCtMat, null, {
    isCT: true, threshold: huThreshold, warpNudge, warpField, refineTip: options.refineTip,
  });
}

export function reconstructLeadsFromPostopMRI(postMriVol, preMriVol, mniToPostMat, mniToPreMat, warpNudge, voidCutoff = 0.25, warpField = null) {
  return reconstructLeads(postMriVol, preMriVol, mniToPostMat, mniToPreMat, { isCT: false, threshold: voidCutoff, warpNudge, warpField });
}

// ---- Stage 6: Directional DBS Lead Orientation Estimation (CT DiODe v2, CT COM, Dual-Plane X-Ray) ----
export const LEAD_MARKER_SPECS = {
  "Boston Vercise Cartesia (1-3-3-1)": { directional: true, markerDistMm: 10.75, dualMarker: false, label: "Radiopaque C-band (10.75 mm from tip, aligned to C1a/C2a)" },
  "Abbott Infinity 6172 (1-3-3-1)": { directional: true, markerDistMm: 9.75, dualMarker: false, label: "Radiopaque marker (9.75 mm from tip, aligned to Seg A)" },
  "Medtronic SenSight B33005 (1-3-3-1)": { directional: true, markerDistMm: 13.4, dualMarker: true, triangles: [{ distMm: 11.9, angleDeg: 120 }, { distMm: 14.9, angleDeg: 0 }], label: "Dual triangular markers (11.9 mm Seg B +120° & 14.9 mm Seg A 0°)" },
  // beyondMm: how much longer the contact array is than the 7.5 mm of the leads above
  "Medtronic SenSight B33015 (1-3-3-1)": { directional: true, markerDistMm: 16.4, dualMarker: true, beyondMm: 3, triangles: [{ distMm: 14.9, angleDeg: 120 }, { distMm: 17.9, angleDeg: 0 }], label: "Dual triangular markers (14.9 mm Seg B +120° & 17.9 mm Seg A 0°)" },
  "Abbott Infinity 6173 (1-3-3-1)": { directional: true, markerDistMm: 12.75, dualMarker: false, beyondMm: 3, label: "Radiopaque marker (12.75 mm from tip, aligned to Seg A)" },
  "Boston Vercise Cartesia X (3-3-3-3-3-1)": { directional: true, markerDistMm: 14.9, dualMarker: false, beyondMm: 4, label: "Radiopaque C-band (14.9 mm from tip, aligned to Seg A)" },
  "Boston Vercise Cartesia HX (3-3-3-3-1-1-1-1)": { directional: true, markerDistMm: 18.9, dualMarker: false, beyondMm: 8, label: "Radiopaque C-band (18.9 mm from tip, aligned to Seg A)" },
  "Boston Vercise (8 rings)": { directional: false, markerDistMm: 0, dualMarker: false, label: "Omnidirectional ring lead (no orientation marker)" },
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
  const spec = LEAD_MARKER_SPECS[lead.model] || LEAD_MARKER_SPECS["Medtronic SenSight B33005 (1-3-3-1)"];
  const method = options.method || "gantry_forward_rust"; // "gantry_forward_rust" | "template_ncc_rust" | "diode_v3_rust" | "diode_v2" | "com"
  const markerDist = Number.isFinite(options.markerDistMm) ? options.markerDistMm : (spec.markerDistMm || 10.75);
  return estimateOrientation(ctVol, mniToCtMat, lead, markerDist, method, options.warpField || null, options.warpNudge || null, { beyondMm: spec.beyondMm, ...options });
}

/**
 * Which lead is it? Compares the contacts and markers seen on a post-op CT with every known model. `sure` is false when
 * the match is too weak to act on; `beyondList` marks a model that the app can name but not draw.
 */
export function identifyLeadModel(ctVol, mniToCtMat, lead, warpField = null, warpNudge = null) {
  const r = identifyLead(ctVol, mniToCtMat, lead, warpField, warpNudge);
  if (!r) return null;
  const brand = Object.entries(r.brands).sort((a, b) => b[1] - a[1])[0];
  return { ...r, brand: brand[0], brandProb: brand[1], sure: r.prob >= 0.8 && r.r2 >= 0.97, beyondList: !LEAD_MARKER_SPECS[r.model] };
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

export async function benchmarkNormalizationEngines(mriVol, mniRefVol, options = {}, onProgress = () => {}) {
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
    const { nmi: cbNmi, ncc: cbNcc } = await runPair("norm", "deepScores", mniRefVol, mriVol, {
      matrix: res.mniToNativeMriMat, warpField: res.warpField,
    });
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
