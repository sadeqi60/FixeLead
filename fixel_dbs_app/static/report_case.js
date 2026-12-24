// Reads the open case for the reports: what was run, the numbers, slices through the scans and 3D pictures.
// `app` is the widget's own state and functions; nothing here changes the case.
import { composeMniToPostopWarp, mat4Mul, sampleWorld } from "./pipeline.js";
import { mapPoints } from "./wasm/fixelead_wasm.js";
import { OVERLAP_METHODS } from "./overlap_panel.js";
import { engineStim } from "./vta_panel.js";
import { settingClass } from "./vta_engine.js";

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => { const n = Math.hypot(...a) || 1; return a.map((v) => v / n); };

// The interface colors are chosen for a dark screen; these are the same colors for white paper
const PRINT = { "#38bdf8": "#1B7FC4", "#fbbf24": "#b7791f", "#ededed": "#66666b" };
export const printColor = (c) => PRINT[String(c).toLowerCase()] || c;

/** Where a triangle mesh meets a plane, as lines in the plane's own mm coordinates. */
export function cutMesh(P, I, plane) {
  const { center, u, v } = plane, n = cross(u, v), off = dot(center, n);
  const dist = new Float32Array(P.length / 3);
  for (let i = 0; i < dist.length; i++) dist[i] = P[3 * i] * n[0] + P[3 * i + 1] * n[1] + P[3 * i + 2] * n[2] - off || 1e-7;
  const next = new Map(), pts = new Map(); // each crossed edge is a node; triangles connect two of them
  const node = (a, b) => {
    const key = a < b ? a * 4194304 + b : b * 4194304 + a;
    if (!pts.has(key)) {
      const f = dist[a] / (dist[a] - dist[b]);
      const q = [0, 1, 2].map((k) => P[3 * a + k] + f * (P[3 * b + k] - P[3 * a + k]) - center[k]);
      pts.set(key, [dot(q, u), dot(q, v)]);
      next.set(key, []);
    }
    return key;
  };
  for (let t = 0; t < I.length; t += 3) {
    const e = [];
    for (let k = 0; k < 3; k++) {
      const a = I[t + k], b = I[t + ((k + 1) % 3)];
      if (dist[a] > 0 !== dist[b] > 0) e.push(node(a, b));
    }
    if (e.length === 2) { next.get(e[0]).push(e[1]); next.get(e[1]).push(e[0]); }
  }
  const lines = [], seen = new Set();
  const walk = (from) => {
    const line = [];
    for (let k = from; k != null;) {
      seen.add(k);
      line.push(pts.get(k));
      k = next.get(k).find((j) => !seen.has(j));
    }
    return line;
  };
  for (const [k, nb] of next) if (!seen.has(k) && nb.length < 2) lines.push(walk(k));
  for (const k of next.keys()) if (!seen.has(k)) { const l = walk(k); l.push(l[0]); lines.push(l); }
  return lines.filter((l) => l.length > 2);
}

export const axialAt = (c) => ({ center: c, u: [1, 0, 0], v: [0, 1, 0], name: "Axial", at: `z ${c[2].toFixed(1)}`, ends: ["L", "R"] });
export const coronalAt = (c) => ({ center: c, u: [1, 0, 0], v: [0, 0, 1], name: "Coronal", at: `y ${c[1].toFixed(1)}`, ends: ["L", "R"] });
export const sagittalAt = (c) => ({ center: c, u: [0, 1, 0], v: [0, 0, 1], name: "Sagittal", at: `x ${c[0].toFixed(1)}`, ends: ["P", "A"] });

export function createCaseReader(app) {
  const { THREE, patient } = app;
  const light = new Map(); // results computed for the reports, by settings
  let worker = null;
  const run = (msg) => (worker ||= app.makeVtaWorker()).run(msg);

  const keep = async (key, make) => {
    if (!light.has(key)) {
      if (light.size > 120) light.delete(light.keys().next().value);
      light.set(key, await make());
    }
    return light.get(key);
  };
  const estimate = (lead, stim, method) =>
    keep(JSON.stringify(["vta", lead.model, method, stim]), () => run({ type: "estimate", spec: app.vtaSpec(lead), stim, method }));

  // ---- Slices ----
  const toPost = () => mat4Mul(patient.mriToCtMat, patient.mniToNativeMriMat);
  const isCT = () => patient.postopModality === "ct";
  const sources = {
    t7: { ok: () => Boolean(app.mriMeta.shape), window: [0, 255] },
    template: { ok: () => Boolean(app.mniRefVol), window: () => [app.mniRefVol.p2, app.mniRefVol.p98] },
    pre: { ok: () => Boolean(patient.mriVol && patient.normRes), window: () => [patient.mriVol.p2, patient.mriVol.p98] },
    post: { ok: () => Boolean(patient.ctVol && patient.normRes && patient.coregRes), window: () => (isCT() ? [-50, 130] : [patient.ctVol.p2, patient.ctVol.p98]) },
  };

  /** Raw values of a scan on a plane through atlas space. */
  function samplePlane(src, plane, w, h, step) {
    const nu = Math.round(w / step), nv = Math.round(h / step), P = new Float32Array(nu * nv * 3);
    for (let j = 0, o = 0; j < nv; j++) for (let i = 0; i < nu; i++) {
      const a = (i + 0.5) * step - w / 2, b = h / 2 - (j + 0.5) * step;
      for (let k = 0; k < 3; k++) P[o++] = plane.center[k] + a * plane.u[k] + b * plane.v[k];
    }
    const out = new Float32Array(nu * nv);
    if (src === "t7") {
      const { shape: [, ny, nz], shape, origin, spacing } = app.mriMeta, d = app.mriU8;
      for (let i = 0; i < out.length; i++) {
        const f = [0, 1, 2].map((k) => (P[3 * i + k] - origin[k]) / spacing[k]), b = f.map(Math.floor);
        if (b.some((q, k) => q < 0 || q >= shape[k] - 1)) continue;
        let s = 0;
        for (let c = 0; c < 8; c++) {
          const g = [c & 1, (c >> 1) & 1, c >> 2];
          s += d[((b[0] + g[0]) * ny + b[1] + g[1]) * nz + b[2] + g[2]] * g.reduce((m, q, k) => m * (q ? f[k] - b[k] : 1 - f[k] + b[k]), 1);
        }
        out[i] = s;
      }
      return { nu, nv, data: out };
    }
    const vol = src === "template" ? app.mniRefVol : src === "pre" ? patient.mriVol : patient.ctVol;
    const Q = src === "template" ? P
      : src === "pre" ? mapPoints(P, patient.mniToNativeMriMat, patient.warpField, patient.warpNudge)
        : mapPoints(P, toPost(), patient.postopWarpField || composeMniToPostopWarp(patient.mniToNativeMriMat, patient.warpField, patient.coregWarpField), patient.warpNudge);
    const low = src === "post" && isCT() ? -1000 : 0;
    for (let i = 0; i < out.length; i++) out[i] = sampleWorld(vol, Q[3 * i], Q[3 * i + 1], Q[3 * i + 2]) || low;
    return { nu, nv, data: out };
  }

  /** Picture of a scan on a plane. `tint` adds a second scan in orange where it is brighter than `tint.above`. */
  function sliceImage(src, plane, w, h, { step = Math.max(w, h) / 420, window = null, tint = null } = {}) {
    if (!sources[src].ok()) return null;
    const { nu, nv, data } = samplePlane(src, plane, w, h, step);
    const win = window || (typeof sources[src].window === "function" ? sources[src].window() : sources[src].window);
    const over = tint && samplePlane(tint.src, plane, w, h, step).data;
    const c = document.createElement("canvas"), g = c.getContext("2d");
    c.width = nu;
    c.height = nv;
    const img = g.createImageData(nu, nv);
    for (let i = 0; i < data.length; i++) {
      let v = Math.max(0, Math.min(1, (data[i] - win[0]) / (win[1] - win[0]))) * 255, r = v, gr = v, b = v;
      if (over) {
        const a = Math.max(0, Math.min(1, (over[i] - tint.above) / (tint.full - tint.above))) * 0.9;
        r += (250 - r) * a; gr += (90 - gr) * a; b += (40 - b) * a;
      }
      img.data.set([r, gr, b, 255], 4 * i);
    }
    g.putImageData(img, 0, 0);
    return c.toDataURL("image/jpeg", 0.92);
  }

  // ---- 3D pictures ----
  function shoot(scene, { w, h, pos, target, up = [0, 0, 1], fov = 40, background = "#141415" }) {
    const { renderer } = app, size = renderer.getSize(new THREE.Vector2()), ratio = renderer.getPixelRatio();
    const cam = new THREE.PerspectiveCamera(fov, w / h, 1, 2000);
    cam.position.set(...pos);
    cam.up.set(...up);
    cam.lookAt(...target);
    cam.updateMatrixWorld();
    renderer.setPixelRatio(1);
    renderer.setSize(w, h, false);
    renderer.setClearColor(0x000000, 0);
    renderer.render(scene, cam);
    const c = document.createElement("canvas"), g = c.getContext("2d");
    c.width = w;
    c.height = h;
    g.fillStyle = background;
    g.fillRect(0, 0, w, h);
    g.drawImage(renderer.domElement, 0, 0, w, h);
    renderer.setPixelRatio(ratio);
    renderer.setSize(size.x, size.y, false);
    return c.toDataURL("image/jpeg", 0.93);
  }

  /** Direction square to the lead shafts, from behind and above, as in the contacts view. */
  function facing(leads) {
    const mean = leads.reduce((a, l) => add(a, l.dir), [0, 0, 0]);
    let n = unit(cross([1, 0, 0], mean));
    if (Math.hypot(...n) < 0.5) n = [0, -1, 0];
    return n[2] - 0.6 * n[1] < 0 ? n.map((v) => -v) : n;
  }

  /**
   * Pictures of the case. Shapes are shown and hidden for the picture only; everything is put back at once, so
   * nothing changes on screen.
   */
  function pictures(k) {
    const { groups, brain } = app, on = k.leads, out = {};
    if (!on.length) return out;
    const hitTracts = app.tractEntries.filter((t) => t.activatedCount > 0), hitIds = new Set(app.overlaps.map((o) => o.id));
    const saved = {
      groups: Object.values(groups).map((g) => [g, g.visible]),
      brain: brain && [brain.visible, brain.material.opacity, brain.material.specular.getHex(), brain.material.color.getHex()], structs: app.structEntries.map((e) => [e.mesh.visible, e.mat.opacity]),
      tracts: app.tractEntries.map((t) => [t.lines.visible, t.geo.index, t.lines.material.opacity]), cortex: app.cortexMap?.mesh.visible,
    };
    const extra = new THREE.Group();
    app.scene.add(extra);
    const show = ({ tracts = false, structs = "hit", shell = 0.13, labels = false, vta = true, structOpacity = 0.4, cortex = false, leadsOn = true }) => {
      for (const g of Object.values(groups)) g.visible = false;
      groups.brain.visible = groups.atlas.visible = groups.tracts.visible = true;
      groups.vta.visible = vta;
      groups.leads.visible = false;
      if (brain) { brain.visible = shell > 0; brain.material.opacity = shell; }
      if (app.cortexMap) app.cortexMap.mesh.visible = cortex;
      app.structEntries.forEach((e, i) => {
        e.mesh.visible = structs === "none" ? false : hitIds.has(e.meta.id) || (structs === "all" && saved.structs[i][0]);
        e.mat.opacity = structOpacity;
      });
      app.tractEntries.forEach((t) => { t.lines.visible = tracts && t.activatedCount > 0; });
      app.disposeGroup(extra);
      if (leadsOn) on.forEach((l) => app.drawLead(extra, l.lead, app.leads.indexOf(l.lead), { labelSide: !labels ? 0 : l.lead.tip[0] < 0 ? -1 : 1 }));
    };
    try {
      if (brain) { // plain gray, so that colored lights on the shell are not taken for data
        brain.material.specular.set("#000000");
        brain.material.color.set("#dcdce2");
      }
      for (const t of hitTracts) { // only the streamlines that are reached
        const per = (t.meta.nPts - 1) * 2, idx = new Uint32Array(t.activatedCount * per);
        t.activatedLineIndices.forEach((l, a) => { for (let i = 0; i < per; i++) idx[a * per + i] = l * per + i; });
        t.geo.setIndex(new THREE.BufferAttribute(idx, 1));
        t.lines.material.opacity = 0.95;
      }
      const mid = on.reduce((a, l) => add(a, l.centroid, 1 / on.length), [0, 0, 0]);
      show({ tracts: true, structs: "all", shell: 0.2 });
      out.hero = shoot(app.scene, { w: 1600, h: 1200, pos: [-215, -300, 130], target: [0, -18, 8], fov: 36 });
      show({ tracts: true, structs: "hit", shell: 0.12, structOpacity: 0.55 });
      out.tracts = shoot(app.scene, { w: 1740, h: 960, pos: [-150, -330, 90], target: [0, -16, 10], fov: 30 });

      const n = facing(on), pts = on.flatMap((l) => l.contacts.map((c) => c.center));
      const center = pts.reduce((a, p) => add(a, p, 1 / pts.length), [0, 0, 0]);
      const reach = Math.max(9, ...pts.map((p) => Math.hypot(...add(p, center, -1)))) + 5;
      const near = (wide) => add(center, n, Math.max(reach / Math.tan((13 * Math.PI) / 180) / wide, 22));
      show({ labels: true, structs: "all", shell: 0.02, structOpacity: 0.16, vta: false });
      out.leads = shoot(app.scene, { w: 1740, h: 900, pos: near(1.25), target: center, fov: 26 });
      show({ labels: true, structs: "hit", shell: 0.02, structOpacity: 0.2 });
      out.vta = shoot(app.scene, { w: 1740, h: 900, pos: near(1.25), target: center, fov: 26 });
      show({ structs: "hit", shell: 0.02, structOpacity: 0.62 });
      out.overlap = shoot(app.scene, { w: 1740, h: 900, pos: add(mid, unit([-0.5, -1, 0.65]), Math.max(70, reach * 4.2)), target: mid, fov: 26 });

      const map = app.ensureCortexMap();
      if (map) out.cortexPeak = map.update(() => true);
      if (out.cortexPeak > 0) {
        show({ structs: "none", shell: 0.06, cortex: true, vta: false, leadsOn: false });
        out.cortexLeft = shoot(app.scene, { w: 1100, h: 860, pos: [-400, -40, 90], target: [0, -18, 12], fov: 26 });
        out.cortexRight = shoot(app.scene, { w: 1100, h: 860, pos: [400, -40, 90], target: [0, -18, 12], fov: 26 });
        out.cortexTop = shoot(app.scene, { w: 1100, h: 860, pos: [0, -60, 430], target: [0, -18, 0], up: [0, 1, 0], fov: 26 });
      }
    } finally {
      app.disposeGroup(extra);
      app.scene.remove(extra);
      saved.groups.forEach(([g, v]) => { g.visible = v; });
      if (brain) {
        [brain.visible, brain.material.opacity] = saved.brain;
        brain.material.specular.setHex(saved.brain[2]);
        brain.material.color.setHex(saved.brain[3]);
      }
      app.structEntries.forEach((e, i) => { [e.mesh.visible, e.mat.opacity] = saved.structs[i]; });
      app.tractEntries.forEach((t, i) => { t.lines.visible = saved.tracts[i][0]; t.geo.setIndex(saved.tracts[i][1]); t.lines.material.opacity = saved.tracts[i][2]; });
      if (app.cortexMap) app.cortexMap.mesh.visible = saved.cortex ?? false;
      app.restoreView();
    }
    if (k.native) {
      app.withNativeLeads(() => {
        const look = ["head", "skull", "brain", "cerebellum", "deep"].filter((id) => app.nativeScene.layer(id)).map((id) => [id, { ...app.nativeScene.layer(id) }]);
        const set = (o) => look.forEach(([id]) => app.nativeScene.setLayer(id, { on: id in o, opacity: o[id] ?? 0.1 }));
        const tags = [];
        app.nativeScene.scene.traverse((o) => { if (o.isSprite && o.visible) { tags.push(o); o.visible = false; } });
        set({ head: 0.12, skull: 0.1, brain: 0.12, cerebellum: 0.2, deep: 0.9 });
        out.nativeWide = shoot(app.nativeScene.scene, { w: 1100, h: 1000, pos: [-330, -430, 130], target: [0, -18, -8], fov: 30 });
        set({ brain: 0.05, cerebellum: 0.12, deep: 0.95 });
        out.nativeDeep = shoot(app.nativeScene.scene, { w: 1100, h: 1000, pos: [-130, -190, 90], target: [0, -22, -8], fov: 30 });
        tags.forEach((o) => { o.visible = true; });
        look.forEach(([id, l]) => app.nativeScene.setLayer(id, l));
      });
    }
    return out;
  }

  // ---- The case ----
  /** Collects everything the reports need. `step(text)` tells how far it is. */
  async function read(step = () => {}) {
    step("Waiting for the VTA");
    await app.vtaReady();
    const enabled = app.leads.filter((l) => l.enabled), shapes = app.vtaShapes();
    const leads = enabled.map((lead) => {
      const c = app.getLeadContacts(lead), dir = c.dir.toArray(), active = new Set(lead.activeContacts);
      const side = new THREE.Vector3(0, 0, 1).applyQuaternion(c.quat).toArray();
      return {
        lead, id: lead.id, label: lead.label.replace(/ Lead$/, " lead"), color: printColor(lead.color), raw: lead.color, model: lead.model, spec: c.spec, dir, side, tip: lead.tip,
        contacts: c.list.map((x) => ({ id: x.id, level: x.level, seg: x.isSegment ? "abc".indexOf(x.id.at(-1)) : -1, center: x.center, active: active.has(x.id) })),
        centroid: app.getActiveLeadCentroid(lead), stim: engineStim(lead, app.vtaModel), result: app.vtaResults.get(lead.id) || null,
        shape: shapes.find((s) => s.lead === lead) || null,
        orientation: app.orientState.results[lead.id] || null, match: app.leadMatch[lead.id] || null, matchText: app.leadMatchText(lead),
        fit: patient.leadRes?.[lead.id] || null,
      };
    });
    const hasVta = leads.some((l) => l.shape);

    for (const l of leads) {
      if (!l.result) continue;
      step(`Checking the VTA methods against the axon model, ${l.label.toLowerCase()}`);
      l.check = await keep(JSON.stringify(["check", l.model, l.stim]), () => run({ type: "compare", spec: app.vtaSpec(l.lead), stim: l.stim })).catch((err) => ({ error: err.message }));
      l.settingClass = settingClass(l.stim);
    }

    const methods = [];
    if (hasVta) for (const m of OVERLAP_METHODS) {
      step(`Overlap with the VTA method ${m.label}`);
      try {
        for (const l of leads) await estimate(l.lead, l.stim, m.id);
        const set = app.vtaShapes((lead) => light.get(JSON.stringify(["vta", lead.model, m.id, leads.find((l) => l.lead === lead)?.stim])));
        methods.push({ ...m, current: m.id === app.vtaModel.method, volume: set.reduce((a, v) => a + v.result.volume, 0), ...app.overlapOf(set) });
      } catch (err) {
        methods.push({ ...m, error: err.message });
      }
    }

    const { connections } = app.connections(), profile = [];
    const conns = connections.map((c) => ({ ...c, hits: c.tracts.reduce((s, t) => s + t.te.activatedCount, 0) }));
    if (hasVta) for (const l of leads) {
      step(`Comparing the contacts, ${l.label.toLowerCase()}`);
      const rows = [];
      for (const c of l.contacts) {
        const res = await estimate(l.lead, { ...l.stim, cathodes: [c.id], anodes: [] }, app.vtaModel.method);
        const hits = app.tractsOf(app.vtaShapes((lead) => (lead === l.lead ? res : null)));
        rows.push({ contact: c, share: conns.map((q) => q.tracts.reduce((s, t) => s + (hits.get(t.id) || 0), 0) / q.total) });
      }
      profile.push({ lead: l, rows });
    }

    if (app.native && !app.native.stale()) app.withNativeLeads(() => {}); // brings the contact shifts up to date
    const atlasOfTract = new Map(app.tractEntries.map((t) => [t.meta.id, app.atlasOf(t.meta)]));
    const k = {
      atlasOfTract: (id) => atlasOfTract.get(id), leads, shapes, methods, conns, profile, hasVta, vtaModel: { ...app.vtaModel }, benchmark: app.vtaBenchmark,
      isDemo: Boolean((patient.isDemo && patient.mriVol) || patient.coregRes?.tre?.exactGroundTruth || patient.normRes?.tre?.exactGroundTruth), hasScans: Boolean(patient.mriVol),
      fromSession: !patient.mriVol && Boolean(patient.coregRes || patient.normRes || patient.leadRes), // results without their scans preset: app.preset,
      mri: patient.mriVol, post: patient.ctVol, modality: patient.postopModality, isCT: isCT(),
      coreg: patient.coregRes, norm: patient.normRes, coregCompare: patient.compareCoregResults, normCompare: patient.compareResults,
      coregEngine: patient.coregEngine, normEngine: patient.normEngine, brainShift: patient.brainShiftPass, nudge: patient.warpNudge,
      nudged: ["dx", "dy", "dz"].some((d) => Math.abs(patient.warpNudge[d]) > 0.01), leadFit: patient.leadRes, huThreshold: patient.huThreshold,
      mriVoidCutoff: patient.mriVoidCutoff, mriToCt: patient.mriToCtMat, mniToMri: patient.mniToNativeMriMat, warp: patient.warpField,
      orientMethod: app.orientState.method, overlaps: app.overlaps, tracts: app.tractHits, atlases: app.atlasSources().map((a) => ({ ...a, name: a.name.replace(/ \[Default\]$/, "") })),
      atlasOf: app.atlasOf, structs: app.structEntries, native: app.native && !app.native.stale() ? app.native : null, nativeShift: app.nativeShift,
      canShow: (src) => sources[src].ok(), samplePlane, sliceImage,
      visibleStructs: app.structEntries.filter((e) => e.mesh.visible || app.overlaps.some((o) => o.id === e.meta.id)),
    };
    step("Drawing the 3D pictures");
    await new Promise((r) => setTimeout(r, 20));
    k.pictures = pictures(k);
    return k;
  }

  return { read };
}
