// Checks lead model identification, and the rotation that follows from it, on simulated post-operative CTs.
//
// Every lead model is drawn with its published layout (Lead-DBS specifications) at random tilt, bend, rotation, blur,
// noise and slice thickness, with an imperfect starting tip. Marker brightness and shape, contact brightness and all
// dimensions are varied, because the detector must not depend on them being exact.
//
// Usage: node tools/lead_model_benchmark.mjs [cases per model = 10] [seed = 1] [--clip] [--no-rotation] [--quiet] [--only=text in the model name]

import { readFile } from "node:fs/promises";
import { fileURLToPath, pathToFileURL } from "node:url";
import path from "node:path";

const STATIC = path.join(path.resolve(path.dirname(fileURLToPath(import.meta.url)), ".."), "fixel_dbs_app", "static");
const nativeFetch = globalThis.fetch;
globalThis.fetch = async (url, init) => {
  const u = String(url);
  return u.startsWith("file:") ? new Response(await readFile(fileURLToPath(u.split("?")[0])), { status: 200 }) : nativeFetch(url, init);
};
const P = await import(pathToFileURL(path.join(STATIC, "pipeline.js")).href);
const W = await import(pathToFileURL(path.join(STATIC, "wasm", "fixelead_wasm.js")).href);
await W.initRustWasm();

const args = process.argv.slice(2), flags = args.filter((a) => a.startsWith("--")), nums = args.filter((a) => !a.startsWith("--")).map(Number);
const perModel = nums[0] || 10, seed = nums[1] || 1;
const clip = flags.includes("--clip"), quiet = flags.includes("--quiet"), rotation = !flags.includes("--no-rotation");

// levels: number, pitch, split levels, length of the lowest contact, markers [centre, length, turn from segment a]
const MODELS = {
  "Medtronic SenSight B33005 (1-3-3-1)": [4, 2, [1, 2], 1.5, [[11.9, 2.3, 120], [14.9, 2.3, 0]]],
  "Medtronic SenSight B33015 (1-3-3-1)": [4, 3, [1, 2], 1.5, [[14.9, 2.3, 120], [17.9, 2.3, 0]]],
  "Boston Vercise Cartesia (1-3-3-1)": [4, 2, [1, 2], 1.5, [[11, 3, 0]]],
  "Boston Vercise Cartesia X (3-3-3-3-3-1)": [6, 2, [0, 1, 2, 3, 4], 1.5, [[14.9, 3, 0]]],
  "Boston Vercise Cartesia HX (3-3-3-3-1-1-1-1)": [8, 2, [0, 1, 2, 3], 1.5, [[18.9, 3, 0]]],
  "Abbott Infinity 6172 (1-3-3-1)": [4, 2, [1, 2], 1.5, [[9.75, 1.5, 0]]],
  "Abbott Infinity 6173 (1-3-3-1)": [4, 3, [1, 2], 1.5, [[12.75, 1.5, 0]]],
  "Boston Vercise (8 rings)": [8, 2, [], 1.5, []],
  "Medtronic 3389 (Ring 1-1-1-1)": [4, 2, [], 1.5, []],
  "Medtronic 3387 (Ring 1-1-1-1)": [4, 3, [], 1.5, []],
  "Abbott ActiveTip 6146-6149 (Ring 1-1-1-1)": [4, 2, [], 3, []],
  "Abbott ActiveTip 6142-6145 (Ring 1-1-1-1)": [4, 3, [], 3, []],
};

function random(seed) {
  let h = (seed * 2654435761) >>> 0 || 1;
  const u = () => { h ^= h << 13; h >>>= 0; h ^= h >>> 17; h ^= h << 5; h >>>= 0; return (h + 0.5) / 4294967296; };
  for (let i = 0; i < 9; i++) u();
  const between = (a, b) => a + (b - a) * u();
  return { u, between, gauss: () => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u()) };
}

function simulate([levels, pitch, split, tipLen, markers], rnd) {
  const { between } = rnd;
  const sp = [between(0.4, 0.6), 0, [0.6, 0.8, 1, 1.25][Math.floor(between(0, 4))]];
  sp[1] = sp[0];
  const tilt = between(5, 62) * Math.PI / 180, az = between(-Math.PI, Math.PI);
  const d = [Math.sin(tilt) * Math.cos(az), Math.sin(tilt) * Math.sin(az), Math.cos(tilt)];
  const arcDeg = Math.asin(d[0]) * 180 / Math.PI, ringDeg = Math.atan2(d[2], d[1]) * 180 / Math.PI;
  const { dir, u0, v0 } = P.leadOrthonormalBasis(ringDeg, arcDeg);
  const phi = between(-180, 180), bend = between(0, 1.6), bendDir = between(-Math.PI, Math.PI);
  const at = (s, r, a) => {
    const b = bend * (Math.max(0, s - 5) / 16) ** 2;
    const u = b * Math.cos(bendDir) + r * Math.cos(a), v = b * Math.sin(bendDir) + r * Math.sin(a);
    return [0, 1, 2].map((k) => s * dir[k] + u * u0[k] + v * v0[k]);
  };
  const src = [];
  const add = (s, r, a, w) => src.push([...at(s, r, a), w]);
  const scale = between(0.99, 1.01), rad = Math.PI / 180;
  const metal = between(30000, 60000), wire = metal * between(0.12, 0.3);
  for (let s = 0.1; s < 34; s += 0.25) for (let k = 0; k < 3; k++) add(s, 0.28, k * 2.094, wire * 0.25 / 3);
  for (let l = 0; l < levels; l++) {
    const lo = (l ? l * pitch + tipLen - 1.5 : 0) * scale, len = l ? 1.5 : tipLen, n = Math.round(len / 0.3), own = between(0.92, 1.08);
    for (let i = 0; i < n; i++) for (let k = 0; k < 18; k++) {
      const a = k * 20 * rad;
      if (split.includes(l) && Math.cos(3 * (a - phi * rad)) < -0.9) continue;
      add(lo + (i + 0.5) * len / n, 0.6, a, metal * own * len / n / 18);
    }
  }
  const strength = metal * between(0.09, 0.28);
  for (const [c, len, turn] of markers) {
    const half = (markers.length > 1 ? between(45, 70) : between(70, 110)) * rad, taper = markers.length > 1 ? Math.floor(between(0, 3)) : 0;
    const q = [];
    for (let i = 0; i < 9; i++) {
      const z = (i + 0.5) / 9, f = Math.max(0.08, taper === 1 ? 1 - z : taper === 2 ? z : 1);
      for (let k = 0; k < 11; k++) q.push([c * scale + (z - 0.5) * len, ((k + 0.5) / 5.5 - 1) * half * f, f]);
    }
    const sum = q.reduce((s, x) => s + x[2], 0);
    for (const [s, a, w] of q) add(s, 0.62, a + (phi + turn) * rad, strength * len * w / sum);
  }

  // Volume around the lead, with room for the tip error and the full upper marker
  const ends = [at(-6, 0, 0), at(30, 0, 0)], pad = 6;
  const lo = [0, 1, 2].map((k) => Math.min(ends[0][k], ends[1][k]) - pad - between(0, sp[k]));
  const n = [0, 1, 2].map((k) => Math.ceil((Math.max(ends[0][k], ends[1][k]) + pad - lo[k]) / sp[k]));
  const noise = between(25, 90), data = new Float32Array(n[0] * n[1] * n[2]);
  for (let i = 0; i < data.length; i++) data[i] = 38 + noise * rnd.gauss();
  const sx = between(0.45, 0.75), sz = Math.max(0.35, sp[2] * between(0.38, 0.6)), halo = between(0.05, 0.3), hw = between(1.8, 2.6);
  const a1 = (1 - halo) / (sx * sx * sz * 15.75), a2 = halo / (hw * hw * sx * sx * 1.3 * sz * 15.75);
  const reach = [3 * hw * sx, 3 * hw * sx, 3.9 * sz];
  for (const [x, y, z, w] of src) {
    const c = [x, y, z].map((v, k) => (v - lo[k]) / sp[k]);
    const r = c.map((v, k) => [Math.max(0, Math.ceil(v - reach[k] / sp[k])), Math.min(n[k] - 1, Math.floor(v + reach[k] / sp[k]))]);
    const table = r.map(([p, q], k) => {
      const t = [];
      for (let i = p; i <= q; i++) {
        const e = ((i - c[k]) * sp[k]) ** 2;
        t.push(k < 2 ? [Math.exp(-e / 2 / sx / sx), Math.exp(-e / 2 / (hw * sx) ** 2)] : [Math.exp(-e / 2 / sz / sz), Math.exp(-e / 2 / (1.3 * sz) ** 2)]);
      }
      return t;
    });
    for (let i = r[0][0]; i <= r[0][1]; i++) for (let j = r[1][0]; j <= r[1][1]; j++) {
      const tx = table[0][i - r[0][0]], ty = table[1][j - r[1][0]], p = w * a1 * tx[0] * ty[0], q = w * a2 * tx[1] * ty[1];
      const base = (i * n[1] + j) * n[2];
      for (let k = r[2][0]; k <= r[2][1]; k++) { const t = table[2][k - r[2][0]]; data[base + k] += p * t[0] + q * t[1]; }
    }
  }
  let max = 0;
  for (let i = 0; i < data.length; i++) { if (clip && data[i] > 3071) data[i] = 3071; if (data[i] > max) max = data[i]; }
  const affine = new Float64Array([sp[0], 0, 0, lo[0], 0, sp[1], 0, lo[1], 0, 0, sp[2], lo[2], 0, 0, 0, 1]);
  const ct = { name: "sim", shape: n, spacing: sp, affine, invAffine: P.mat4Invert(affine), data, order: "C", min: -300, max, p2: -50, p98: clip ? 2800 : 4500 };
  const slip = between(-1, 1);
  const lead = {
    id: "left", tip: at(slip, between(0, 0.4), between(-3, 3)),
    ringDeg: ringDeg + between(-1, 1), arcDeg: arcDeg + between(-1, 1),
  };
  // The rotation is measured in the frame of the lead as given, which the tilt error turns very slightly
  return { ct, lead, phi, max, tilt: tilt / rad, sz: sp[2] };
}

const wrap = (x) => ((x + 180) % 360 + 360) % 360 - 180;
const rows = [], id = P.mat4Identity();
const only = flags.find((f) => f.startsWith("--only="))?.slice(7) ?? "";
for (const [name, spec] of Object.entries(MODELS)) {
  if (!name.includes(only)) continue;
  for (let i = 0; i < perModel; i++) {
    const rnd = random(seed * 100003 + i * 131 + Object.keys(MODELS).indexOf(name) * 7919);
    const { ct, lead, phi, tilt, sz, max } = simulate(spec, rnd);
    const r = W.identifyLead(ct, id, lead, null, null);
    const row = { name, got: r?.model, prob: r?.prob ?? 0, brandProb: r ? Math.max(...Object.values(r.brands)) : 0 };
    row.ok = r?.model === name;
    row.brandOk = Boolean(r) && r.model.split(" ")[0] === name.split(" ")[0];
    if (rotation && row.ok && spec[4].length) {
      const o = P.estimateLeadOrientationCT(ct, id, { ...lead, model: name }, { method: "gantry_forward_rust" });
      row.err = Math.abs(wrap(o.angleDeg - phi));
      row.conf = o.confidence;
    }
    row.ranked = r?.ranked.slice(0, 3);
    rows.push(row);
    if (!quiet) console.log([name.slice(0, 32).padEnd(32), row.ok ? "ok   " : `WRONG ${r?.ranked.slice(0, 3).map((m) => `${m.model.slice(0, 25)} ${m.prob.toFixed(2)}`).join(" / ")}`, `p ${row.prob.toFixed(3)}`, `r2 ${r?.r2.toFixed(4)}`, `pitch ${r?.pitchMm.toFixed(2)}`, `tilt ${tilt.toFixed(0)}`, `dz ${sz}`, `max ${max.toFixed(0)}`, row.err === undefined ? "" : `rotation error ${row.err.toFixed(1)} conf ${row.conf}`].join("  "));
  }
}
const pct = (a, b) => `${a}/${b}`;
console.log(`\n${clip ? "Clipped at 3071 HU" : "Full brightness range"}, ${perModel} cases per model, seed ${seed}`);
for (const name of new Set(rows.map((x) => x.name))) {
  const r = rows.filter((x) => x.name === name), e = r.filter((x) => x.err !== undefined).map((x) => x.err).sort((a, b) => a - b);
  console.log(`${name.padEnd(46)} model ${pct(r.filter((x) => x.ok).length, r.length)}  brand ${pct(r.filter((x) => x.brandOk).length, r.length)}${e.length ? `  rotation within 20 deg ${pct(e.filter((x) => x <= 20).length, e.length)}, median ${e[e.length >> 1].toFixed(1)}, mean conf ${(r.reduce((s, x) => s + (x.conf ?? 0), 0) / e.length).toFixed(0)}` : ""}`);
}
console.log(`All: model ${pct(rows.filter((x) => x.ok).length, rows.length)}, brand ${pct(rows.filter((x) => x.brandOk).length, rows.length)}`);
for (const [a, b] of [[0, 0.6], [0.6, 0.8], [0.8, 0.95], [0.95, 0.99], [0.99, 1.01]]) {
  const r = rows.filter((x) => x.prob >= a && x.prob < b);
  if (r.length) console.log(`  stated ${(a * 100).toFixed(0)}-${Math.min(100, b * 100).toFixed(0)}%: right ${pct(r.filter((x) => x.ok).length, r.length)}`);
}
