// Rigorous Ground-Truth Steep-Angle (theta_CT = 20..75 deg) & Real Clinical Cerebellar CT
// Orientation Benchmark for FixelLead's 3D Gantry Forward-CT + Bayesian Multi-Level Solver.
//
// Usage:
//   node tools/orientation_gantry_benchmark.mjs
//   node tools/orientation_gantry_benchmark.mjs --ataxia-dir f:/ataxia

import { readFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";
import path from "node:path";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const STATIC = path.join(ROOT, "fixel_dbs_app", "static");
const CACHE = path.join(ROOT, "fixel_dbs_app", "cache");

// Enable file:// fetch for FixelLead's browser WASM loader under Node
const nativeFetch = globalThis.fetch;
globalThis.fetch = async (url, init) => {
  const u = String(url);
  if (u.startsWith("file:")) {
    const cleanUrl = u.split("?")[0];
    const buf = await readFile(fileURLToPath(cleanUrl));
    return new Response(buf, { status: 200 });
  }
  return nativeFetch(url, init);
};

const P = await import(pathToFileURL(path.join(STATIC, "pipeline.js")).href);
const W = await import(pathToFileURL(path.join(STATIC, "wasm", "fixelead_wasm.js")).href);
await W.initRustWasm();

function wrap180(deg) {
  return ((((deg + 180) % 360) + 360) % 360) - 180;
}

// Separable 3D Gaussian blur on C-ordered [nx, ny, nz] Float32Array
function blur3D(src, nx, ny, nz, sx, sy, sz) {
  const mk = (sig) => {
    if (sig <= 0.15) return [1];
    const r = Math.min(8, Math.max(1, Math.ceil(sig * 3)));
    const k = [];
    let s = 0;
    for (let i = -r; i <= r; i++) {
      const w = Math.exp(-(i * i) / (2 * sig * sig));
      k.push(w);
      s += w;
    }
    return k.map((v) => v / s);
  };
  const kx = mk(sx), ky = mk(sy), kz = mk(sz);
  const rx = (kx.length - 1) >> 1, ry = (ky.length - 1) >> 1, rz = (kz.length - 1) >> 1;
  const nyz = ny * nz;
  const t1 = new Float32Array(src.length);
  const t2 = new Float32Array(src.length);
  const out = new Float32Array(src.length);

  for (let ix = 0; ix < nx; ix++) {
    for (let iy = 0; iy < ny; iy++) {
      const row = ix * nyz + iy * nz;
      for (let iz = 0; iz < nz; iz++) {
        let acc = 0;
        for (let k = 0; k < kz.length; k++) {
          const zz = Math.max(0, Math.min(nz - 1, iz + k - rz));
          acc += src[row + zz] * kz[k];
        }
        t1[row + iz] = acc;
      }
    }
  }
  for (let ix = 0; ix < nx; ix++) {
    const pl = ix * nyz;
    for (let iy = 0; iy < ny; iy++) {
      for (let iz = 0; iz < nz; iz++) {
        let acc = 0;
        for (let k = 0; k < ky.length; k++) {
          const yy = Math.max(0, Math.min(ny - 1, iy + k - ry));
          acc += t1[pl + yy * nz + iz] * ky[k];
        }
        t2[pl + iy * nz + iz] = acc;
      }
    }
  }
  for (let ix = 0; ix < nx; ix++) {
    for (let iy = 0; iy < ny; iy++) {
      const yz = iy * nz;
      for (let iz = 0; iz < nz; iz++) {
        let acc = 0;
        for (let k = 0; k < kx.length; k++) {
          const xx = Math.max(0, Math.min(nx - 1, ix + k - rx));
          acc += t2[xx * nyz + yz + iz] * kx[k];
        }
        out[ix * nyz + yz + iz] = acc;
      }
    }
  }
  return out;
}

/**
 * Synthesizes a realistic physical 3D Post-op CT sub-volume around an implanted directional lead:
 *   - Exact 3D CAD micro-geometry (4 contacts with m=3 directional gaps on levels 1 & 2, wire bundle,
 *     and either Single 3.0 mm Cartesia C-Marker or Dual 120-deg SenSight Triangular Markers)
 *   - Native axial gantry (`z_CT = const`) 1/cos(theta_CT) oblique-shaft tilt streak + asymmetric marker Radon streak
 *   - Anisotropic 3D scanner PSF (`sigma_xy`, `sigma_z`) on 2x supersampled lattice -> native voxel grid
 *   - Optional 12-bit hardware HU saturation (`clipHu = 3071`) + realistic scanner noise
 */
function synthesizePhysicalLeadCT({
  thetaCtDeg = 67,
  trueRotDeg = 38,
  spacing = [0.488, 0.488, 1.0],
  isExtendedHu = true,
  isDualSenSight = false,
  noiseStdHu = 55,
  bendMm = 0, // sideways drift 16 mm above the contacts
  seed = 1,
}) {
  // Choose (ringDeg, arcDeg) producing the requested polar angle theta_CT to the CT Z-axis
  // dir = (sin(arc), cos(ring)*cos(arc), sin(ring)*cos(arc)) => |dir_z| = |sin(ring)*cos(arc)| = cos(theta_CT)
  const arcDeg = 18;
  const cosArc = Math.cos((arcDeg * Math.PI) / 180);
  const sinRingMag = Math.min(1, Math.cos((thetaCtDeg * Math.PI) / 180) / cosArc);
  const ringDeg = -(180 - (Math.asin(sinRingMag) * 180) / Math.PI); // Posterior-fossa / cerebellar style angle
  const { dir, u0, v0 } = P.leadOrthonormalBasis(ringDeg, arcDeg);
  const tip = [-12.0, -52.0, -34.0];

  const [sx, sy, sz] = spacing;
  const nx = Math.round(28 / sx);
  const ny = Math.round(28 / sy);
  const nz = Math.round(28 / sz);
  const midMni = [tip[0] + dir[0] * 10.5, tip[1] + dir[1] * 10.5, tip[2] + dir[2] * 10.5];
  const ox = midMni[0] - (nx * sx) / 2;
  const oy = midMni[1] - (ny * sy) / 2;
  const oz = midMni[2] - (nz * sz) / 2;

  const hnx = nx * 2, hny = ny * 2, hnz = nz * 2;
  const hi = new Float32Array(hnx * hny * hnz);
  const phiA = (trueRotDeg * Math.PI) / 180;
  const phiB = ((trueRotDeg + 120) * Math.PI) / 180;

  // In-gantry tilt azimuth (creates false m=2 oblique-ellipse streak proportional to tan(theta_CT)!)
  const tiltGantryAngle = Math.atan2(dir[1], dir[0]);
  const tiltStreakAmp = Math.min(520, 145 * Math.tan((Math.min(76, thetaCtDeg) * Math.PI) / 180));

  for (let ix = 0; ix < hnx; ix++) {
    const x = ox + ix * 0.5 * sx;
    for (let iy = 0; iy < hny; iy++) {
      const y = oy + iy * 0.5 * sy;
      const base = (ix * hny + iy) * hnz;
      for (let iz = 0; iz < hnz; iz++) {
        const z = oz + iz * 0.5 * sz;
        const vx = x - tip[0], vy = y - tip[1], vz = z - tip[2];
        const s = vx * dir[0] + vy * dir[1] + vz * dir[2];
        const bend = s > 5 ? bendMm * ((s - 5) / 16) ** 2 : 0;
        const u = vx * u0[0] + vy * u0[1] + vz * u0[2] - bend;
        const v = vx * v0[0] + vy * v0[1] + vz * v0[2];
        const r = Math.hypot(u, v);
        const th = Math.atan2(v, u);

        let hu = 38.0;
        if (s >= -0.4 && s <= 24.0) {
          // Central conductor wire bundle
          if (r <= 0.36) hu = 5100.0;

          // 4 platinum-iridium contacts (C0 ring, C1 seg, C2 seg, C3 ring)
          for (let lvl = 0; lvl < 4; lvl++) {
            const sc = 1.5 + lvl * 2.0;
            if (Math.abs(s - sc) <= 0.75 && r <= 0.65) {
              if (lvl === 1 || lvl === 2) {
                if (Math.cos(3 * (th - phiA)) > -0.82) hu = 20000.0;
              } else {
                hu = 20000.0;
              }
            }
          }

          // Oblique-shaft 1/cos(theta_CT) gantry-plane streak artifact along all metallic shaft levels!
          if (r >= 0.7 && r <= 5.0) {
            const gAng = Math.atan2(vy - (vz / (dir[2] || 1e-3)) * dir[1], vx - (vz / (dir[2] || 1e-3)) * dir[0]);
            hu += tiltStreakAmp * Math.cos(2 * (gAng - tiltGantryAngle)) * Math.exp(-((r - 2.2) ** 2) / 3.2);
          }

          // Orientation Marker(s) + Gantry Radon Beam-Hardening Streaks
          if (isDualSenSight) {
            if (s >= 11.1 && s <= 13.0) {
              const ca = Math.cos(th - phiB);
              if (r >= 0.30 && r <= 0.68 && ca > -0.15) hu = Math.max(hu, 4700 + 7200 * Math.max(0, ca));
              if (r > 0.7 && r <= 4.8) {
                hu += 260 * (0.76 * ca + 0.24 * Math.cos(2 * (th - phiB))) * Math.exp(-((r - 2.7) ** 2) / 2.8);
              }
            }
            if (s >= 13.7 && s <= 15.6) {
              const ca = Math.cos(th - phiA);
              if (r >= 0.30 && r <= 0.68 && ca > -0.15) hu = Math.max(hu, 4700 + 8600 * Math.max(0, ca));
              if (r > 0.7 && r <= 4.8) {
                hu += 310 * (0.76 * ca + 0.24 * Math.cos(2 * (th - phiA))) * Math.exp(-((r - 2.7) ** 2) / 2.8);
              }
            }
          } else {
            // Single 2.9 mm C-marker centered at 10.75 mm
            if (Math.abs(s - 10.75) <= 1.45) {
              const ca = Math.cos(th - phiA);
              if (r >= 0.30 && r <= 0.68 && ca > -0.25) hu = Math.max(hu, 4600 + 8800 * Math.max(0, ca));
              if (r > 0.7 && r <= 4.9) {
                hu += 340 * (0.76 * ca + 0.24 * Math.cos(2 * (th - phiA))) * Math.exp(-((r - 2.8) ** 2) / 3.0);
              }
            }
          }
        }
        hi[base + iz] = hu;
      }
    }
  }

  // Two-component scanner PSF (core + beam-hardening scatter skirt) in native CT voxel axes
  const core = blur3D(hi, hnx, hny, hnz, (0.92 * sx) / (0.5 * sx), (0.92 * sy) / (0.5 * sy), (0.58 * sz) / (0.5 * sz));
  const halo = blur3D(hi, hnx, hny, hnz, (1.85 * sx) / (0.5 * sx), (1.85 * sy) / (0.5 * sy), (0.92 * sz) / (0.5 * sz));

  // Deterministic PRNG (Box-Muller)
  let rng = (seed * 2654435761) >>> 0 || 123456789;
  const randU = () => {
    rng ^= rng << 13; rng >>>= 0;
    rng ^= rng >> 17; rng >>>= 0;
    rng ^= rng << 5; rng >>>= 0;
    return (rng + 0.5) / 4294967296;
  };
  const randN = () => Math.sqrt(-2 * Math.log(randU())) * Math.cos(2 * Math.PI * randU());

  const data = new Float32Array(nx * ny * nz);
  let min = Infinity, max = -Infinity;
  for (let ix = 0; ix < nx; ix++) {
    for (let iy = 0; iy < ny; iy++) {
      for (let iz = 0; iz < nz; iz++) {
        const hIdx = (ix * 2 * hny + iy * 2) * hnz + iz * 2;
        let v = 0.62 * core[hIdx] + 0.38 * halo[hIdx] + randN() * noiseStdHu;
        if (!isExtendedHu) v = Math.min(3071.0, v);
        v = Math.max(-1000.0, v);
        data[(ix * ny + iy) * nz + iz] = v;
        if (v < min) min = v;
        if (v > max) max = v;
      }
    }
  }

  const affine = new Float64Array([
    sx, 0, 0, ox,
    0, sy, 0, oy,
    0, 0, sz, oz,
    0, 0, 0, 1,
  ]);

  const ctVol = {
    name: "synthetic_gantry_ct.nii",
    shape: [nx, ny, nz],
    spacing: [sx, sy, sz],
    affine,
    invAffine: P.mat4Invert(affine),
    data,
    order: "C",
    min,
    max,
    p2: -50,
    p98: isExtendedHu ? 4500 : 2800,
  };
  const lead = {
    id: "left",
    label: "Left Lead",
    model: isDualSenSight ? "Medtronic SenSight B33005 (1-3-3-1)" : "Boston Vercise Cartesia (1-3-3-1)",
    tip,
    ringDeg,
    arcDeg,
  };
  return { ctVol, lead, mniToCtMat: P.mat4Identity() };
}

console.log("==========================================================================================");
console.log(" PART 1: GROUND-TRUTH STEEP-ANGLE ORIENTATION BENCHMARK (theta_CT = 20° -> 75°)");
console.log("==========================================================================================");

const testAngles = [-135, -63, -18, 42, 95, 158];
const methods = ["com", "diode_v2", "diode_v3_rust", "template_ncc_rust", "gantry_forward_rust"];

for (const scenario of [
  { label: "A. 16-bit Extended-HU Thin-Slice (0.49×0.49×1.0mm) — Single C-Marker (Cartesia)", isExtendedHu: true, isDualSenSight: false, spacing: [0.488, 0.488, 1.0], noiseStdHu: 55 },
  { label: "B. 16-bit Extended-HU Thin-Slice (0.49×0.49×1.0mm) — Dual 120° Marker (SenSight, Auto-Detect)", isExtendedHu: true, isDualSenSight: true, spacing: [0.488, 0.488, 1.0], noiseStdHu: 55, forceCartesiaModel: true },
  { label: "C. 12-bit Clipped-HU (3,071 HU max, 0.50×0.50×1.0mm) — Single C-Marker + Oblique Tilt Streak", isExtendedHu: false, isDualSenSight: false, spacing: [0.5, 0.5, 1.0], noiseStdHu: 32 },
  { label: "B2. 16-bit Extended-HU (0.49×0.49×1.0mm) — Dual 120° Marker (SenSight) on a lead bent by 1.5 mm", isExtendedHu: true, isDualSenSight: true, spacing: [0.488, 0.488, 1.0], noiseStdHu: 55, bendMm: 1.5 },
  { label: "C2. 12-bit Clipped-HU (0.50×0.50×1.0mm) — Dual 120° Marker (SenSight)", isExtendedHu: false, isDualSenSight: true, spacing: [0.5, 0.5, 1.0], noiseStdHu: 32 },
]) {
  console.log(`\n--- ${scenario.label} ---`);
  console.log("theta_CT |   COM err | DiODe2 err | DiODe3 err | TmplNCC err (conf) | GantryFwd err (conf, +-sig, flip180)");
  console.log("---------+-----------+------------+------------+--------------------+-------------------------------------");

  for (const theta of [20, 45, 62, 67, 75]) {
    const errs = Object.fromEntries(methods.map((m) => [m, []]));
    const confs = Object.fromEntries(methods.map((m) => [m, []]));
    const sigs = [];
    let flipsNew = 0;

    const failures = [];
    for (let ai = 0; ai < testAngles.length; ai++) {
      const truePhi = testAngles[ai];
      const { ctVol, lead, mniToCtMat } = synthesizePhysicalLeadCT({
        thetaCtDeg: theta,
        trueRotDeg: truePhi,
        spacing: scenario.spacing,
        isExtendedHu: scenario.isExtendedHu,
        isDualSenSight: scenario.isDualSenSight,
        noiseStdHu: scenario.noiseStdHu,
        bendMm: scenario.bendMm,
        seed: theta * 31 + ai * 7 + 1,
      });
      if (scenario.forceCartesiaModel) {
        lead.model = "Boston Vercise Cartesia (1-3-3-1)";
      }
      for (const m of methods) {
        const res = P.estimateLeadOrientationCT(ctVol, mniToCtMat, lead, { method: m });
        const e = Math.abs(wrap180(res.angleDeg - truePhi));
        errs[m].push(e);
        confs[m].push(res.confidence);
        if (m === "gantry_forward_rust") {
          sigs.push(res.uncertaintyDeg);
          if (e > 90) flipsNew++;
          if (e > 15 && process.argv.includes("--diag")) {
            failures.push(`      [diag true=${truePhi}°] got=${res.angleDeg}° com=${res.comAngleDeg}° str=${res.diodeAngleDeg}° dist=${res.markerDistMm}mm dual=${res.isDualMarker} snr=${res.markerSnrSigma}σ r2=${res.modelR2}`);
          }
        }
      }
    }
    const avg = (arr) => arr.reduce((a, b) => a + b, 0) / arr.length;
    console.log(
      `  ${String(theta).padStart(3)}°   |` +
      `  ${avg(errs.com).toFixed(1).padStart(6)}°  |` +
      `   ${avg(errs.diode_v2).toFixed(1).padStart(6)}°  |` +
      `   ${avg(errs.diode_v3_rust).toFixed(1).padStart(6)}°  |` +
      `    ${avg(errs.template_ncc_rust).toFixed(1).padStart(5)}° (${Math.round(avg(confs.template_ncc_rust)).toString().padStart(2)}%)    |` +
      `   ${avg(errs.gantry_forward_rust).toFixed(1).padStart(5)}°  (${Math.round(avg(confs.gantry_forward_rust)).toString().padStart(2)}%, ±${avg(sigs).toFixed(1)}°, ${flipsNew}/${testAngles.length} flips)`
    );
    for (const f of failures) console.log(f);
    if (process.argv.includes("--strict") && theta === 67 && scenario.isExtendedHu) {
      if (avg(errs.gantry_forward_rust) > 10.0) {
        throw new Error(`Expected mean error <= 10 deg at 67 deg extended-HU, got ${avg(errs.gantry_forward_rust).toFixed(2)} deg`);
      }
      if (avg(confs.gantry_forward_rust) < 90) {
        throw new Error(`Expected mean confidence >= 90% at 67 deg extended-HU, got ${avg(confs.gantry_forward_rust).toFixed(1)}%`);
      }
    }
  }
}

// Scenario D: Honest Low-SNR / Thick-Slice Calibration Check (must NOT overclaim >90% when degraded!)
{
  const { ctVol, lead, mniToCtMat } = synthesizePhysicalLeadCT({
    thetaCtDeg: 67,
    trueRotDeg: 42,
    spacing: [0.9, 0.9, 2.5],
    isExtendedHu: false,
    isDualSenSight: false,
    noiseStdHu: 190,
    seed: 999,
  });
  const degradedRes = P.estimateLeadOrientationCT(ctVol, mniToCtMat, lead, { method: "gantry_forward_rust" });
  console.log(`\n--- D. Scientific Honesty Stress-Test (Thick-Slice 0.9×0.9×2.5mm, 12-bit Noisy CT @ θ_CT=67°) ---`);
  console.log(`  Reported Confidence: ${degradedRes.confidence}% (±${degradedRes.uncertaintyDeg}°, polarQuality="${degradedRes.polarQuality}", SNR=${degradedRes.markerSnrSigma}σ) -> Honest Warning=${degradedRes.confidence < 65 ? "PASS" : "FAIL"}`);
  if (degradedRes.confidence >= 70) {
    throw new Error(`Calibration honesty check failed: degraded thick-slice CT reported ${degradedRes.confidence}% confidence`);
  }
}

// PART 2: Real Clinical Cerebellar Dataset Test (f:/ataxia/preop_t1.nii + f:/ataxia/postop_ct.nii)
const dirIdx = process.argv.indexOf("--ataxia-dir");
const ataxiaDir = dirIdx >= 0 ? process.argv[dirIdx + 1] : "f:/ataxia";
const ctPath = path.join(ataxiaDir, "postop_ct.nii");
const t1Path = path.join(ataxiaDir, "preop_t1.nii");

if (existsSync(ctPath) && existsSync(t1Path)) {
  console.log("\n==========================================================================================");
  console.log(` PART 2: REAL CLINICAL CEREBELLAR / ATAXIA DATASET (${ctPath})`);
  console.log("==========================================================================================");

  const mniMeta = JSON.parse(await readFile(path.join(CACHE, "mni_ref_2mm.json"), "utf8"));
  const mniBin = new Uint8Array(await readFile(path.join(CACHE, "mni_ref_2mm.bin")));
  const mniRefVol = P.buildMniRefVolume(mniMeta, mniBin);

  const loadLocalNii = async (p) => {
    const buf = await readFile(p);
    return P.parseNiftiFile({
      name: path.basename(p),
      arrayBuffer: async () => buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
    });
  };

  const t0 = performance.now();
  const mriVol = await loadLocalNii(t1Path);
  const ctVol = await loadLocalNii(ctPath);
  console.log(`Loaded T1 (${mriVol.shape.join("×")}, ${mriVol.spacing.map((v) => v.toFixed(2)).join("×")} mm) & Post-op CT (${ctVol.shape.join("×")}, ${ctVol.spacing.map((v) => v.toFixed(3)).join("×")} mm, HU=[${ctVol.min}, +${ctVol.max}]) in ${Math.round(performance.now() - t0)} ms`);

  const coreg = await P.coregisterCTtoMRI(ctVol, mriVol, true, () => {}, "ct", { method: "rigid_6dof" });
  console.log(`1. Co-Registration (CT -> T1): NMI ${coreg.nmiBefore} -> ${coreg.nmiAfter}, est TRE = ${coreg.tre?.meanMm?.toFixed(3)} mm (${coreg.elapsedMs} ms)`);

  const norm = await P.normalizeMRItoMNI(mriVol, mniRefVol, { method: "fireants" }, () => {});
  console.log(`2. Normalization (T1 -> MNI, ${norm.engine}): NMI ${norm.nmiBefore} -> ${norm.nmiAfter}, est TRE = ${norm.tre?.meanMm?.toFixed(3)} mm (${norm.elapsedMs} ms)`);

  const postWarp = P.composeMniToPostopWarp(norm.mniToNativeMriMat, norm.warpField, coreg.coregWarpField);
  const mniToCt = P.mat4Mul(coreg.mriToCtMat, norm.mniToNativeMriMat);
  const leadFit = P.reconstructLeadsFromCT(ctVol, mniToCt, null, 2600, postWarp);
  console.log(`3. Auto-Fit Cerebellar Leads:`);
  console.log(`   Left : tip=(${leadFit.left?.tip.join(", ")}) mm, ring=${leadFit.left?.ringDeg}°, arc=${leadFit.left?.arcDeg}°, robust=${leadFit.left?.robust}`);
  console.log(`   Right: tip=(${leadFit.right?.tip.join(", ")}) mm, ring=${leadFit.right?.ringDeg}°, arc=${leadFit.right?.arcDeg}°, robust=${leadFit.right?.robust}`);

  for (const [side, fit] of [["Left Dentate Lead", leadFit.left], ["Right Dentate Lead", leadFit.right]]) {
    if (!fit) continue;
    console.log(`\n--- ${side} Orientation Comparison (across all methods) ---`);
    for (const modelName of ["Boston Vercise Cartesia (1-3-3-1)", "Medtronic SenSight B33005 (1-3-3-1)"]) {
      const ld = { id: side.startsWith("Left") ? "left" : "right", model: modelName, ...fit };
      console.log(`  [Preset Lead Model: ${modelName}]`);
      for (const m of ["com", "diode_v2", "diode_v3_rust", "template_ncc_rust", "gantry_forward_rust"]) {
        const ts = performance.now();
        const r = P.estimateLeadOrientationCT(ctVol, mniToCt, ld, { method: m, warpField: postWarp });
        const dt = (performance.now() - ts).toFixed(1);
        const diag = m === "gantry_forward_rust"
          ? ` | SNR=${r.markerSnrSigma}σ, R²=${r.modelR2?.toFixed(3)}, dual=${r.isDualMarker}, extHU=${r.isExtendedHu}, tri=${r.trifoilAngleDeg}° (${r.trifoilSnr}σ)`
          : "";
        console.log(
          `    ${m.padEnd(20)} : phi = ${(r.angleDeg >= 0 ? "+" : "") + r.angleDeg.toFixed(1).padStart(5)}° ±${String(r.uncertaintyDeg).padStart(4)}° | ` +
          `Conf = ${String(r.confidence).padStart(2)}% | θ_CT = ${r.polarAngleDeg}° (${r.polarQuality}) | dist=${r.markerDistMm}mm (${dt} ms)${diag}`
        );
      }
    }
  }
}
