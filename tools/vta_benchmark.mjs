// VTA method checks. Usage:
//   node tools/vta_benchmark.mjs --validate    axon model against Astrom et al. 2015, Table 3
//   node tools/vta_benchmark.mjs --calibrate   print the activating-function thresholds used by the app
//   node tools/vta_benchmark.mjs               compare every method with the axon model and write
//                                              fixel_dbs_app/cache/vta_benchmark.json
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { readFileSync, writeFileSync } from "node:fs";
import { availableParallelism } from "node:os";
import { fileURLToPath } from "node:url";
import * as E from "../fixel_dbs_app/static/vta_engine.js";

// Let the browser loader read the engine from disk under Node.
globalThis.fetch = async (url) => new Response(readFileSync(fileURLToPath(String(url).split("?")[0])));
await E.initVta();

const RINGS = ["ring", "ring", "ring", "ring"], DIR = ["ring", "seg", "seg", "ring"];
const SPECS = {
  "Medtronic 3389": { radius: 0.635, contactLen: 1.5, spacing: 2, tipOffset: 0.75, levels: RINGS },
  "Medtronic 3387": { radius: 0.635, contactLen: 1.5, spacing: 3, tipOffset: 0.75, levels: RINGS },
  "Boston Cartesia": { radius: 0.65, contactLen: 1.5, spacing: 2, tipOffset: 0.75, levels: DIR },
};
const { pwUs: PWS, diamUm: DIAMS, median: PUB } = E.ASTROM_TABLE3;
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const median = (a) => {
  const s = [...a].sort((x, y) => x - y), m = s.length >> 1;
  return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
};

/** Outermost firing radius beside contact C1 of a 3389, with the field and curvature found there. */
function boundaryProbe(field, axon, mA, pwUs) {
  return E.withPotential(field, { cathodes: ["C1"], mA }, (phi) => {
    const half = axon.geo.L * 5e-4, y = 2.75;
    const along = (r, n, step) => E.samplePotential(field, phi, Float64Array.from({ length: 3 * n }, (_, i) => [r, y, ((i / 3 | 0) - (n - 1) / 2) * step][i % 3]));
    const fires = (r) => axon.fires(along(r, axon.nComp, half), pwUs);
    let r = 10;
    while (r > 0.8 && !fires(r)) r -= 0.1;
    let lo = r, hi = r + 0.1;
    while (hi - lo > 0.005) { const c = 0.5 * (lo + hi); if (fires(c)) lo = c; else hi = c; }
    r = lo;
    const e = 0.05, h = 0.4; // h matches the step used by unitMap
    const v = along(r, 21, h);
    let af = 0;
    for (let i = 1; i < 20; i++) af = Math.max(af, (v[i - 1] - 2 * v[i] + v[i + 1]) / (h * h));
    const [a, b] = E.samplePotential(field, phi, Float64Array.of(r + e, y, 0, r - e, y, 0));
    return { r, E: Math.abs(a - b) / (2 * e), af };
  });
}

const AMPS9 = [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5]; // volts in the paper, whose model is 1 kohm, so also mA
function thresholdTable(ratio, diams, key) {
  const field = E.solveLeadField(SPECS["Medtronic 3389"]);
  return diams.map((D) => {
    const axon = E.makeAxon(D, { nodeRatio: ratio });
    return PWS.map((pw) => median(AMPS9.map((A) => boundaryProbe(field, axon, A, pw)[key])));
  });
}

function validate(sweep) {
  const errs = (T, rows) => rows.flatMap((i, k) => T[k].map((v, j) => v / PUB[i][j] - 1));
  if (sweep) {
    // One free number, the node/internode diameter ratio, is chosen on the 3.5 um row only.
    for (let q = 0.4; q <= 1.001; q += 0.05) {
      const e = errs(thresholdTable(q, [3.5], "E"), [3]);
      console.log(`node ratio ${q.toFixed(2)}: rms error on the 3.5 um row ${(100 * Math.sqrt(mean(e.map((x) => x * x)))).toFixed(1)}%`);
    }
  }
  const rows = [0, 1, 2, 4, 5, 6], T = thresholdTable(E.NODE_DIAMETER_RATIO, DIAMS, "E");
  console.log(`node ratio in use ${E.NODE_DIAMETER_RATIO}; thresholds in V/mm, published value in brackets, columns ${PWS} us`);
  T.forEach((r, i) => console.log(`D ${DIAMS[i]} um`, r.map((v, j) => `${v.toFixed(3)} (${PUB[i][j].toFixed(3)})`).join("  ")));
  const held = errs(rows.map((i) => T[i]), rows);
  const out = {
    heldOut: held.length,
    meanAbsPct: +(100 * mean(held.map(Math.abs))).toFixed(1),
    maxAbsPct: +(100 * Math.max(...held.map(Math.abs))).toFixed(1),
    biasPct: +(100 * mean(held)).toFixed(1),
  };
  console.log("rows not used for fitting, model vs published:", out);
  return out;
}

// The activating-function calibration setting (3389, C1 alone) is deliberately absent.
const CONFIGS = [
  ["Medtronic 3389", ["C0"], []], ["Medtronic 3387", ["C1"], []], ["Boston Cartesia", ["C3"], []],
  ["Medtronic 3389", ["C1", "C2"], []], ["Medtronic 3387", ["C1", "C2"], []],
  ["Boston Cartesia", ["C1a"], []], ["Boston Cartesia", ["C1a", "C1b"], []], ["Boston Cartesia", ["C1a", "C2a"], []],
  ["Medtronic 3389", ["C1"], ["C2"]], ["Medtronic 3389", ["C1"], ["C3"]], ["Medtronic 3387", ["C1"], ["C2"]],
  ["Boston Cartesia", ["C1a"], ["C2a"]], ["Boston Cartesia", ["C1a"], ["C1b", "C1c"]],
];

function runJobs(jobs) {
  const cache = {}, rows = [];
  for (const { lead, cathodes, anodes, diamUm } of jobs) {
    const spec = SPECS[lead];
    cache[lead] ||= E.makeContext(spec);
    const ctx = cache[lead], axon = E.makeAxon(diamUm);
    for (const pwUs of PWS) for (const mA of [1, 2, 3.5, 5]) {
      const base = { cathodes, anodes, mA, pwUs, diamUm };
      const ref = E.boundaryScalar(ctx.box, E.axonBoundary(ctx.field, base, { axon }));
      const ohms = E.settingClass(base) === "mono_ring" ? [1000, 600, 1600] : [1000];
      for (const ohm of ohms) {
        const stim = { ...base, ohm, volts: mA * ohm * 1e-3 };
        for (const m of E.VTA_METHODS) {
          if (ohm !== 1000 && m.id !== "kuncel" && m.id !== "maedler") continue;
          const c = E.compareVta(ctx.box, E.methodScalar(m.id, ctx, stim), ref);
          rows.push({
            lead, cls: E.settingClass(stim), cathodes: cathodes.join("+"), anodes: anodes.join("+"), mA, pwUs, diamUm, ohm, m: m.id,
            dice: c.dice, vol: c.volume, ref: c.refVolume, volErr: c.volErrPct,
            dr: E.equivRadius(c.volume) - E.equivRadius(c.refVolume), clipped: c.clipped,
          });
        }
      }
    }
  }
  return rows;
}

function summarize(rows) {
  const out = {};
  for (const m of E.VTA_METHODS) {
    const r = rows.filter((x) => x.m === m.id);
    if (!r.length) continue;
    const d = r.map((x) => x.dice).sort((a, b) => a - b);
    out[m.id] = {
      n: r.length, dice: +mean(d).toFixed(3), diceP10: +d[Math.floor(0.1 * (d.length - 1))].toFixed(3),
      absVolErrPct: +mean(r.map((x) => Math.abs(x.volErr))).toFixed(1), volBiasPct: +mean(r.map((x) => x.volErr)).toFixed(1),
      absRadErrMm: +mean(r.map((x) => Math.abs(x.dr))).toFixed(2),
    };
  }
  return out;
}

if (!isMainThread) {
  parentPort.postMessage(runJobs(workerData));
} else if (process.argv.includes("--validate")) {
  validate(true);
} else if (process.argv.includes("--calibrate")) {
  const T = thresholdTable(E.NODE_DIAMETER_RATIO, DIAMS, "af");
  console.log(T.map((r) => `  [${r.map((v) => v.toFixed(3)).join(", ")}],`).join("\n"));
} else {
  const t0 = performance.now();
  const jobs = [2.5, 3.5, 5].flatMap((diamUm) => CONFIGS.map(([lead, cathodes, anodes]) => ({ lead, cathodes, anodes, diamUm })));
  const nW = Math.max(2, Math.min(8, availableParallelism() - 3)), nR = Math.max(1, Math.round(nW / 4));
  const isDir = (j) => j.lead === "Boston Cartesia";
  const bins = Array.from({ length: nW }, () => []);
  jobs.filter((j) => !isDir(j)).forEach((j, i) => bins[i % nR].push(j));
  jobs.filter(isDir).forEach((j, i) => bins[nR + (i % (nW - nR))].push(j));
  const rows = (await Promise.all(bins.filter((b) => b.length).map((b) => new Promise((ok, bad) => {
    const w = new Worker(fileURLToPath(import.meta.url), { workerData: b });
    w.on("message", ok);
    w.on("error", bad);
  })))).flat();
  const empty = rows.filter((r) => r.ref < 1);
  const used = rows.filter((r) => r.ref >= 1); // below 1 mm3 the reference is too small to score against
  const main = used.filter((r) => r.ohm === 1000);
  const by = (key, vals) => Object.fromEntries(vals.map((v) => [v, summarize(main.filter((r) => r[key] === v))]));
  const report = {
    generated: new Date().toISOString().slice(0, 10),
    reference: "Axon cable model (Astrom 2015) in the solved field, tangential axons, homogeneous 0.1 S/m",
    settings: { mA: [1, 2, 3.5, 5], pwUs: PWS, diamUm: [2.5, 3.5, 5], ohm: 1000, configs: CONFIGS.length },
    nSettings: main.length / E.VTA_METHODS.length,
    nSkippedTiny: empty.filter((r) => r.ohm === 1000).length / E.VTA_METHODS.length,
    nClipped: rows.filter((r) => r.clipped).length,
    validation: validate(false),
    overall: summarize(main),
    byClass: by("cls", ["mono_ring", "multi_ring", "mono_seg", "bipolar_ring", "bipolar_seg"]),
    byPw: by("pwUs", PWS),
    byDiam: by("diamUm", [2.5, 3.5, 5]),
    byOhm: Object.fromEntries([600, 1000, 1600].map((z) => [z, summarize(
      used.filter((r) => r.ohm === z && r.cls === "mono_ring" && (r.m === "kuncel" || r.m === "maedler")))])),
  };
  writeFileSync(new URL("../fixel_dbs_app/cache/vta_benchmark.json", import.meta.url), JSON.stringify(report, null, 1) + "\n");
  const ri = process.argv.indexOf("--rows");
  if (ri > 0) writeFileSync(process.argv[ri + 1], JSON.stringify(rows));
  for (const k of ["overall", "byClass", "byPw", "byDiam", "byOhm"]) { console.log(k); console.dir(report[k], { depth: 4, breakLength: 170 }); }
  console.log(`${report.nSettings} settings, ${report.nSkippedTiny} skipped, ${report.nClipped} clipped, ${((performance.now() - t0) / 1000).toFixed(0)} s`);
}
