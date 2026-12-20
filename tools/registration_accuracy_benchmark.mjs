// Ground-truth registration accuracy benchmark for Fixelead (Node >= 20).
//
// Generates synthetic native Pre-op MRI + Post-op CT/MRI cases from the bundled 2 mm MNI152 reference with KNOWN
// affine AND 3D nonlinear diffeomorphic transforms (including post-op brain shift and scanner noise), runs the exact
// Rust-WASM co-registration and normalization engines used by the web app, and verifies Target Registration Error
// (TRE, mm) < 0.50 mm over in-brain points and the deep-brain DBS target region.
//
// Usage:
//   node tools/registration_accuracy_benchmark.mjs
//   node tools/registration_accuracy_benchmark.mjs --all-engines
//   node tools/registration_accuracy_benchmark.mjs --quick --norm-methods affine12,fireants,ants_syn
import { readFile } from "node:fs/promises";
import { fileURLToPath, pathToFileURL } from "node:url";
import path from "node:path";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const STATIC = path.join(ROOT, "fixel_dbs_app", "static");

const args = process.argv.slice(2);
const forceJsFallback = args.includes("--js-fallback");

// Allow the browser-oriented WASM loader to fetch file:// URLs under Node
const nativeFetch = globalThis.fetch;
globalThis.fetch = async (url, init) => {
  const u = String(url);
  if (u.startsWith("file:")) {
    if (forceJsFallback && u.includes(".wasm")) return new Response("disabled", { status: 404 });
    const cleanUrl = u.split("?")[0];
    const buf = await readFile(fileURLToPath(cleanUrl));
    return new Response(buf, { status: 200 });
  }
  return nativeFetch(url, init);
};
const _warn = console.warn;
console.warn = (...a) => {
  const msg = String(a[0]);
  if (!msg.includes("WebGPU") && !(forceJsFallback && msg.includes("fallback to JS"))) _warn(...a);
};

const P = await import(pathToFileURL(path.join(STATIC, "pipeline.js")).href);

const quick = args.includes("--quick");
const allEngines = args.includes("--all-engines");
const normIdx = args.indexOf("--norm-methods");
const defaultNormMethods = allEngines
  ? ["affine12", "fireants", "ants_syn", "elastix", "cerebnet", "unigradicon", "acapulco"]
  : ["affine12", "fireants", "ants_syn", "elastix"];
const normMethods = normIdx >= 0 ? args[normIdx + 1].split(",") : defaultNormMethods;
const TARGET_MM = 0.5;

const meta = JSON.parse(await readFile(path.join(ROOT, "fixel_dbs_app", "cache", "mni_ref_2mm.json"), "utf8"));
const u8 = new Uint8Array(await readFile(path.join(ROOT, "fixel_dbs_app", "cache", "mni_ref_2mm.bin")));
const mni = P.buildMniRefVolume(meta, u8);

const cases = [
  { name: "demo-default", mod: "ct", coregMethod: "rigid_6dof", opts: {} },
  { name: "demo-default", mod: "mri", coregMethod: "rigid_6dof", opts: {} },
  {
    name: "large-pose+noise", mod: "ct", coregMethod: "rigid_6dof",
    opts: {
      mniToNativeParams: { tx: -11, ty: 9, tz: -7, rx: -9, ry: 6, rz: -8, sx: 0.95, sy: 1.06, sz: 0.97 },
      mriToPostParams: { tx: 7.5, ty: -6, tz: 9, rx: 8, ry: -5, rz: 6 },
      noise: 0.02, seed: 42,
    },
  },
  {
    name: "shear+noise", mod: "mri", coregMethod: "rigid_6dof",
    opts: {
      mniToNativeParams: { tx: 3, ty: -12, tz: 10, rx: 12, ry: 2, rz: -4, sx: 1.08, sy: 1.01, sz: 0.93, shxy: 0.03, shxz: -0.02, shyz: 0.025 },
      mriToPostParams: { tx: -2, ty: 5, tz: -6, rx: -6, ry: -7, rz: 3 },
      noise: 0.03, seed: 7,
    },
  },
  {
    name: "nonlinear+brainshift", mod: "mri", coregMethod: "fireants", nonlinear: true,
    opts: {
      mniToNativeParams: { tx: 5, ty: -6, tz: 4, rx: 4, ry: -3, rz: 5, sx: 1.03, sy: 0.98, sz: 1.02 },
      mriToPostParams: { tx: -3.5, ty: 4.0, tz: -2.5, rx: -3, ry: 2.5, rz: -3.5 },
      nonlinearAmpMm: 3.2,
      brainShiftAmpMm: 1.8,
      noise: 0.015, seed: 99,
    },
  },
];
const runCases = quick ? cases.slice(0, 2) : cases;

const fmt = (t) => `mean ${t.meanMm.toFixed(3)} | p95 ${t.p95Mm.toFixed(3)} | max ${t.maxMm.toFixed(3)} | deep mean ${t.deepMeanMm.toFixed(3)} / max ${t.deepMaxMm.toFixed(3)} mm`;
let worstMean = 0;
let worstDeepMean = 0;
let worstP95 = 0;
const rows = [];

for (const c of runCases) {
  const demo = P.generateSyntheticNativeCase(mni, c.mod, c.opts);
  const gt = demo.groundTruth;

  const cr = await P.coregisterCTtoMRI(demo.ctVol, demo.mriVol, true, () => {}, c.mod, { method: c.coregMethod });
  const coregTre = P.computeRegistrationTRE(mni, cr.mriToCtMat, gt.mriToCtMat, {
    kind: "coreg",
    warpField: cr.coregWarpField,
    mniToNativeTrue: gt.mniToNativeMriMat,
    groundTruth: gt,
  });
  console.log(`[${c.name} / ${c.mod.toUpperCase()}] Co-reg  (${cr.engine}, ${cr.elapsedMs} ms): ${fmt(coregTre)}`);
  rows.push({ case: `${c.name}/${c.mod}`, stage: `coreg:${c.coregMethod}`, mean: coregTre.meanMm, p95: coregTre.p95Mm, max: coregTre.maxMm, deepMean: coregTre.deepMeanMm, ms: cr.elapsedMs });
  worstMean = Math.max(worstMean, coregTre.meanMm);
  worstDeepMean = Math.max(worstDeepMean, coregTre.deepMeanMm);
  worstP95 = Math.max(worstP95, coregTre.p95Mm);

  const activeNormMethods = c.nonlinear
    ? normMethods.filter((m) => m !== "affine12")
    : normMethods;
  if (c.nonlinear && normMethods.includes("affine12")) {
    const affOnly = await P.normalizeMRItoMNI(demo.mriVol, mni, { method: "affine12" }, () => {});
    const affTre = P.computeRegistrationTRE(mni, affOnly.mniToNativeMriMat, gt.mniToNativeMriMat, { kind: "norm", groundTruth: gt });
    console.log(`[${c.name} / ${c.mod.toUpperCase()}] (Baseline affine12 before warp, ${affOnly.elapsedMs} ms): ${fmt(affTre)}`);
  }

  for (const m of activeNormMethods) {
    const nr = await P.normalizeMRItoMNI(demo.mriVol, mni, { method: m }, () => {});
    const normTre = P.computeRegistrationTRE(mni, nr.mniToNativeMriMat, gt.mniToNativeMriMat, {
      kind: "norm",
      warpField: nr.warpField,
      groundTruth: gt,
    });
    console.log(`[${c.name} / ${c.mod.toUpperCase()}] Norm    (${nr.engine}, ${nr.elapsedMs} ms): ${fmt(normTre)}`);
    rows.push({ case: `${c.name}/${c.mod}`, stage: `norm:${m}`, mean: normTre.meanMm, p95: normTre.p95Mm, max: normTre.maxMm, deepMean: normTre.deepMeanMm, ms: nr.elapsedMs });
    worstMean = Math.max(worstMean, normTre.meanMm);
    worstDeepMean = Math.max(worstDeepMean, normTre.deepMeanMm);
    worstP95 = Math.max(worstP95, normTre.p95Mm);
  }
}

console.log("\nSummary (TRE in mm):");
console.table(rows);
const pass = worstMean < TARGET_MM && worstDeepMean < TARGET_MM;
console.log(`Worst Whole-Brain Mean TRE: ${worstMean.toFixed(3)} mm | Worst Deep-Brain Mean TRE: ${worstDeepMean.toFixed(3)} mm | Worst p95 TRE: ${worstP95.toFixed(3)} mm -> ${pass ? "PASS (< 0.50 mm)" : "FAIL"}`);
process.exitCode = pass ? 0 : 1;
