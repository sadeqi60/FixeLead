// Connectome view: which named pathways of the default (FOCUS) atlas the VTA reaches, as a circular
// connectome, as a map on the brain surface and per contact. Everything here is geometry: a streamline
// counts when it has a point inside the VTA. Nothing here predicts activation.

const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

// Each hemisphere runs from the top of the circle to the bottom in this order.
const GROUPS = [
  ["Cortex", [
    ["BA910", "BA9/10", "Prefrontal cortex, BA9 and BA10"], ["BA11", "BA11", "Orbitofrontal cortex, BA11"], ["BA47", "BA47", "Inferior frontal cortex, BA47"],
    ["BA46", "BA46", "Dorsolateral prefrontal cortex, BA46"], ["BA2432", "BA24/32", "Anterior cingulate cortex, BA24 and BA32"], ["BA8", "BA8", "Frontal eye field area, BA8"],
    ["BA6", "BA6", "Premotor and supplementary motor cortex, BA6"], ["BA4", "BA4", "Primary motor cortex, BA4"], ["BA123", "BA1-3", "Primary sensory cortex, BA1 to BA3"],
  ]],
  ["Basal ganglia", [
    ["Cd", "Cd", "Caudate"], ["Put", "Put", "Putamen"], ["VS", "VS", "Ventral striatum"], ["GPe", "GPe", "Globus pallidus externus"],
    ["GPi", "GPi", "Globus pallidus internus"], ["Pal", "Pal", "Pallidum, segment not specified by the atlas"], ["STN", "STN", "Subthalamic nucleus"], ["SN", "SN", "Substantia nigra"],
  ]],
  ["Thalamus", [
    ["AN", "AN", "Anterior thalamic nuclei"], ["VA", "VA", "Ventral anterior nucleus"], ["VL", "VL", "Ventral lateral nucleus, including Vim"], ["VP", "VP", "Ventral posterior nuclei"],
    ["MD", "MD", "Mediodorsal nucleus"], ["CMPf", "CM/Pf", "Centromedian and parafascicular nuclei"], ["Hb", "Hb", "Habenula"],
  ]],
  ["Limbic", [
    ["Amy", "Amy", "Amygdala"], ["Hip", "Hip", "Hippocampal formation"], ["Sep", "Sep", "Septal and preoptic area"], ["BNST", "BNST", "Bed nucleus of the stria terminalis"],
    ["Hyp", "Hyp", "Hypothalamus"], ["MB", "MB", "Mammillary body"],
  ]],
  ["Brainstem and cerebellum", [
    ["VTg", "VTg", "Ventral tegmental area"], ["IPN", "IPN", "Interpeduncular nucleus"], ["RN", "RN", "Red nucleus"], ["III", "III", "Oculomotor nucleus"], ["N3", "CN III", "Oculomotor nerve"],
    ["SC", "SC", "Superior colliculus"], ["PPN", "PPN", "Pedunculopontine nucleus"], ["Bst", "Bst", "Lower brainstem and corticofugal fibers"], ["DN", "DN", "Dentate nucleus"],
  ]],
];
const NODE = new Map(GROUPS.flatMap(([group, list]) => list.map(([id, label, name]) => [id, { id, label, name, group }])));
const CORTEX = new Set(GROUPS[0][1].map(([id]) => id));

// Tract -> regions at the first and last point of its stored streamlines.
// BA45_ic is left out: the atlas file holds the same streamlines for it as for BA46_ic.
export const PATHWAYS = {
  al_to_cmpf: "GPi CMPf", al_to_va: "GPi VA", fl_to_cmpf: "GPi CMPf", fl_to_va: "GPi VA", as: "STN GPi", palhy: "GPi Hyp",
  BA04_ic: "BA4 Bst", BA06_ic: "Bst BA6", BA08_ic: "BA8 Bst", BA0910_ic: "Bst BA910", BA11L_ic: "Bst BA11", BA11m_ic: "Bst BA11",
  BA123_ic: "BA123 Bst", BA2432_ic: "Bst BA2432", BA46_ic: "Bst BA46", BA47_ic: "Bst BA47",
  BA04_stn: "BA4 STN", BA06_stn: "STN BA6", BA08_stn: "BA8 STN", BA0910_stn: "STN BA910", BA11_stn: "STN BA11", BA2432_stn: "STN BA2432", BA46_stn: "STN BA46",
  BA123_vpl: "BA123 VP", BA123_vpm: "BA123 VP",
  cd_to_gpi_cau: "Cd GPi", cd_to_gpi_ros: "Cd GPi", cd_to_sn_cau: "Cd SN", cd_to_sn_ros: "Cd SN",
  put_to_gpi_cau: "Put GPi", put_to_gpi_ros: "Put GPi", put_to_sn_cau: "Put SN", put_to_sn_ros: "Put SN",
  venStr_to_snvta_overAC: "VS SN", venStr_to_snvta_underAC: "VS SN",
  gpe_stn_cau: "GPe STN", gpe_stn_ros: "GPe STN", gpi_stn_cau: "GPi STN", gpi_stn_ros: "GPi STN", gpi_md: "GPi MD", gpi_to_ppn: "GPi PPN",
  stn_to_ppn: "PPN STN", stn_to_sn: "STN SN", snr_to_mdmc: "SN MD", snr_to_mdpc: "SN MD", snr_to_VAmc: "SN VA",
  cm_to_put: "CMPf Put", cm_to_stn: "CMPf STN", pf_to_cau_bodytail: "Cd CMPf", pf_to_cau_ic: "Cd CMPf", pf_to_pall: "Pal CMPf", pf_to_put_ic: "Put CMPf",
  pf_to_stn: "STN CMPf", pf_to_venStr: "CMPf VS", pf_to_vta: "CMPf VTg",
  dDRTT_ven: "DN VL", dDRTT_VL_cau: "DN VL", dDRTT_VL_ros: "DN VL", medl: "VP Bst", tril: "VP Bst", rst: "Bst RN", CNIII: "III N3", scc: "SC SC",
  frf_to_cm: "IPN CMPf", frf_to_Hb: "IPN Hb", sm: "Hb Sep", Mtt: "MB AN", fx_postcomm: "Hip MB", fx_precomm: "Hip Sep", mfb_vta_to_nac: "VS VTg",
  st_cmAmyg_to_bnst: "Amy BNST", st_cmAmyg_to_hypothal: "Amy Hyp", st_cmAmyg_to_NAc: "Amy VS",
  vafp_blAmyg_to_hypothal: "Amy Hyp", vafp_blAmyg_to_mdmc: "Amy MD", vafp_blAmyg_to_septal: "Amy Sep",
};

/** Group tract entries into connections between two regions, with a side for each end. */
export function buildConnections(entries) {
  const byKey = new Map(), skipped = [];
  for (const te of entries) {
    const t = te.meta, ends = PATHWAYS[t.base]?.split(" ");
    if (!ends) { skipped.push(t.id); continue; }
    const own = t.hemi === "lh" ? "L" : "R";
    const nodes = ends.map((id, e) => {
      let x = 0;
      for (let l = 0; l < t.nLines; l++) x += te.raw[(l * t.nPts + (e ? t.nPts - 1 : 0)) * 3] / t.nLines;
      return `${id}.${Math.abs(x) < 3 ? own : x < 0 ? "L" : "R"}`; // near the midline the tract's own side decides
    });
    const cortex = ends.findIndex((id) => CORTEX.has(id));
    const key = [...nodes].sort().join("|");
    if (!byKey.has(key)) byKey.set(key, { key, a: nodes[0], b: nodes[1], color: t.color, tracts: [], total: 0 });
    const c = byKey.get(key);
    c.tracts.push({ te, id: t.id, cortexEnd: cortex });
    c.total += t.nLines;
  }
  return { connections: [...byKey.values()], skipped };
}

export const nodeOf = (k) => NODE.get(k.slice(0, -2));
export const sideOf = (k) => (k.endsWith("L") ? "left" : "right");
export function connectionName(c) {
  const [a, b] = [c.a, c.b].map(nodeOf), sa = sideOf(c.a), sb = sideOf(c.b);
  return sa === sb ? `${a.label} and ${b.label}, ${sa}` : `${a.label} ${sa} and ${b.label} ${sb}`;
}

/**
 * Brain surface coloured by the share of nearby cortical streamline ends whose streamline passes the VTA.
 * `mesh` shares the brain surface geometry. Ends lie in white matter, so each is moved to the closest surface point.
 */
export function createCortexMap(THREE, brainMesh, connections) {
  const SIGMA = 5, REACH = 12.5; // mm
  const src = brainMesh.geometry, P = src.attributes.position.array, nV = P.length / 3;
  // The largest connected piece is the cortex; the ventricles and small islands are separate pieces.
  const F = src.index.array, root = new Uint32Array(nV).map((_, i) => i);
  const find = (i) => { while (root[i] !== i) { root[i] = root[root[i]]; i = root[i]; } return i; };
  let volume = 0;
  for (let i = 0; i < F.length; i += 3) {
    const [a, b, c] = [F[i], F[i + 1], F[i + 2]], ra = find(a);
    root[find(b)] = ra; root[find(c)] = ra;
    const [ax, ay, az, bx, by, bz, cx, cy, cz] = [a, b, c].flatMap((v) => [P[v * 3], P[v * 3 + 1], P[v * 3 + 2]]);
    volume += ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx);
  }
  const size = new Map();
  for (let i = 0; i < nV; i++) size.set(find(i), (size.get(find(i)) || 0) + 1);
  const cortex = [...size].reduce((a, b) => (b[1] > a[1] ? b : a))[0];
  const grid = new Map(), cell = REACH, id = (x, y, z) => (Math.floor(x / cell) + 50) * 10000 + (Math.floor(y / cell) + 50) * 100 + Math.floor(z / cell) + 50;
  for (let i = 0; i < nV; i++) {
    if (find(i) !== cortex) continue;
    const k = id(P[i * 3], P[i * 3 + 1], P[i * 3 + 2]);
    if (!grid.has(k)) grid.set(k, []);
    grid.get(k).push(i);
  }
  const around = (x, y, z, r, fn) => {
    const n = Math.ceil(r / cell);
    for (let a = -n; a <= n; a++) for (let b = -n; b <= n; b++) for (let c = -n; c <= n; c++) {
      for (const i of grid.get(id(x + a * cell, y + b * cell, z + c * cell)) || []) {
        const d2 = (P[i * 3] - x) ** 2 + (P[i * 3 + 1] - y) ** 2 + (P[i * 3 + 2] - z) ** 2;
        if (d2 <= r * r) fn(i, d2);
      }
    }
  };
  const all = new Float32Array(nV), ends = [];
  for (const c of connections) for (const t of c.tracts) {
    if (t.cortexEnd < 0) continue;
    const { raw, meta } = t.te, lines = [];
    for (let l = 0; l < meta.nLines; l++) {
      const o = (l * meta.nPts + (t.cortexEnd ? meta.nPts - 1 : 0)) * 3;
      let best = -1, bd = Infinity;
      around(raw[o], raw[o + 1], raw[o + 2], 25, (i, d2) => { if (d2 < bd) { bd = d2; best = i; } });
      const at = [], w = [];
      if (best >= 0) around(P[best * 3], P[best * 3 + 1], P[best * 3 + 2], REACH, (i, d2) => { at.push(i); w.push(Math.exp(-d2 / (2 * SIGMA * SIGMA))); all[i] += w[w.length - 1]; });
      lines.push({ at, w });
    }
    ends.push({ te: t.te, lines });
  }
  const color = new Float32Array(nV * 4);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", src.attributes.position);
  geo.setAttribute("color", new THREE.BufferAttribute(color, 4));
  geo.setIndex(src.index);
  const mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false,
    side: volume < 0 ? THREE.BackSide : THREE.FrontSide, // the file may store its faces pointing inward
  }));
  mesh.renderOrder = 4;
  const lo = new THREE.Color("#8a8a90"), hi = new THREE.Color("#FA4616");
  const hit = new Float32Array(nV);
  // Fixed soft shading keeps the folds visible while the scale stays readable from every side
  const N = src.attributes.normal.array, shade = new Float32Array(nV);
  let out = 0;
  for (let i = 0; i < N.length; i++) out += N[i] * P[i];
  const s = out < 0 ? -0.22 : 0.22;
  for (let i = 0; i < nV; i++) shade[i] = 0.78 + s * (0.8 * N[i * 3 + 2] - 0.4 * N[i * 3 + 1]);
  return {
    mesh,
    /** Recolour for the current hits. Returns the highest share on the surface, 0 to 1. */
    update(keep = () => true) {
      hit.fill(0);
      for (const e of ends) if (keep(e.te)) for (const l of e.te.activatedLineIndices) {
        const { at, w } = e.lines[l];
        for (let k = 0; k < at.length; k++) hit[at[k]] += w[k];
      }
      let peak = 0;
      for (let i = 0; i < nV; i++) {
        const cover = Math.min(1, all[i] / 1.5), f = all[i] > 0.05 ? hit[i] / all[i] : 0;
        if (cover >= 1 && f > peak) peak = f;
        color[i * 4] = (lo.r + (hi.r - lo.r) * f) * shade[i];
        color[i * 4 + 1] = (lo.g + (hi.g - lo.g) * f) * shade[i];
        color[i * 4 + 2] = (lo.b + (hi.b - lo.b) * f) * shade[i];
        color[i * 4 + 3] = cover * (0.3 + 0.62 * f);
      }
      geo.attributes.color.needsUpdate = true;
      return peak;
    },
    dispose() { geo.dispose(); mesh.material.dispose(); },
  };
}

// ---- Circle geometry ----
export const R = 172, SIZE = 480, MID = SIZE / 2;
const at = (deg, r) => [MID + r * Math.sin((deg * Math.PI) / 180), MID - r * Math.cos((deg * Math.PI) / 180)];
export const LAYOUT = (() => {
  const nodes = new Map(), arcs = [], gap = 3.2, top = 5;
  const count = NODE.size, step = (180 - 2 * top - gap * (GROUPS.length - 1)) / count;
  for (const side of ["R", "L"]) {
    const s = side === "R" ? 1 : -1;
    let deg = top;
    for (const [group, list] of GROUPS) {
      const from = deg;
      for (const [id] of list) { nodes.set(`${id}.${side}`, { deg: s * (deg + step / 2), half: step / 2 - 0.45 }); deg += step; }
      arcs.push({ group, side, from: s * from, to: s * deg });
      deg += gap;
    }
  }
  return { nodes, arcs };
})();
const arcPath = (d0, d1, r0, r1) => {
  const [a, b] = d0 < d1 ? [d0, d1] : [d1, d0], p = [at(a, r0), at(b, r0), at(b, r1), at(a, r1)].map((q) => q.map((v) => v.toFixed(2)).join(" "));
  return `M${p[0]}A${r0} ${r0} 0 0 1 ${p[1]}L${p[2]}A${r1} ${r1} 0 0 0 ${p[3]}Z`;
};
const chord = (a, b) => {
  const da = LAYOUT.nodes.get(a).deg, db = LAYOUT.nodes.get(b).deg, p = at(da, R - 3), q = at(db, R - 3);
  // Neighbours bend less towards the centre than opposite regions
  let sep = Math.abs(da - db); if (sep > 180) sep = 360 - sep;
  const pull = 1 - Math.min(1, sep / 70) * 0.85, m = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2];
  const c = [MID + (m[0] - MID) * pull * 0.8, MID + (m[1] - MID) * pull * 0.8];
  return `M${p.map((v) => v.toFixed(1)).join(" ")}Q${c.map((v) => v.toFixed(1)).join(" ")} ${q.map((v) => v.toFixed(1)).join(" ")}`;
};

/**
 * Build the panel. `api` supplies the app state and actions:
 *   entries() -> tract entries, connections, status(), onFocus(ids|null), onCortex(on), cortexPeak(), onWholeBrain(),
 *   lead(), profile() -> {contacts, rows: [{id, hits: Map(tract id -> streamlines)}], progress, error}, onClose(), onReferences()
 * Returns { refresh, clearFocus }.
 */
export function createConnectomePanel(host, api) {
  const { connections } = api;
  const state = { focus: null, all: false };
  const total = connections.reduce((s, c) => s + c.total, 0);
  host.innerHTML = `
    <div class="fdbs-drawer-head"><span>Connectome</span><button class="fdbs-btn fdbs-btn-sm" id="cn-close">Close</button></div>
    <div class="fdbs-cn-body">
      <svg class="fdbs-cn-svg" id="cn-svg" viewBox="0 0 ${SIZE} ${SIZE}" role="group" aria-label="Pathways the VTA reaches, by region"></svg>
      <div class="fdbs-cn-read" id="cn-read" aria-live="polite"></div>
      <div class="fdbs-row" style="gap:8px;flex-wrap:wrap;">
        <label class="fdbs-item-check"><input type="checkbox" id="cn-all"/> Show pathways it misses</label>
        <button class="fdbs-btn fdbs-btn-sm" id="cn-save">Save as SVG</button>
      </div>
      <div class="fdbs-card">
        <div class="fdbs-card-title"><span>Cortical reach</span><button class="fdbs-btn fdbs-btn-sm" id="cn-brain">Show whole brain</button></div>
        <label class="fdbs-item-check"><input type="checkbox" id="cn-cortex" checked/> Color the brain surface</label>
        <div class="fdbs-cn-scale"><span>0%</span><i aria-hidden="true"></i><span>100%</span></div>
        <div class="fdbs-note" id="cn-cortex-note"></div>
      </div>
      <div class="fdbs-card">
        <div class="fdbs-card-title"><span>By contact</span><span id="cn-p-state"></span></div>
        <div id="cn-profile"></div>
        <div class="fdbs-note" id="cn-p-note"></div>
      </div>
      <div class="fdbs-note">Percentages are the share of a pathway's displayed streamlines that pass through the VTA. This is geometry in a template atlas, not the patient's own tractography, and it does not show that a pathway was activated. The circle covers the FOCUS atlas pathways only.</div>
      <div id="cn-src"></div>
    </div>`;
  const $ = (id) => host.querySelector(`#${id}`);
  $("cn-src").appendChild(api.sources());

  const nodeMarks = [...LAYOUT.nodes].map(([key, n]) => {
    const d = nodeOf(key), [x, y] = at(n.deg, R + 11), right = n.deg > 0;
    return `<g class="fdbs-cn-node" data-node="${key}" tabindex="0" role="button" aria-label="${esc(`${d.name}, ${sideOf(key)}`)}"><title>${esc(`${d.name}, ${sideOf(key)}`)}</title>
      <path class="fdbs-cn-arc" d="${arcPath(n.deg - n.half, n.deg + n.half, R, R + 7)}"/>
      <text x="${x.toFixed(1)}" y="${y.toFixed(1)}" text-anchor="${right ? "start" : "end"}" dominant-baseline="central" transform="rotate(${(right ? n.deg - 90 : n.deg + 90).toFixed(1)} ${x.toFixed(1)} ${y.toFixed(1)})">${esc(d.label)}</text></g>`;
  }).join("");
  $("cn-svg").innerHTML = `<g>${connections.map((c) => `<path class="fdbs-cn-link" data-conn="${esc(c.key)}" d="${c.a === c.b ? "" : chord(c.a, c.b)}" stroke="${esc(c.color)}"/>`).join("")}</g>${nodeMarks}
    <text class="fdbs-cn-side" x="8" y="14">Left</text><text class="fdbs-cn-side" x="${SIZE - 8}" y="14" text-anchor="end">Right</text>`;
  const links = new Map([...host.querySelectorAll("[data-conn]")].map((el) => [el.dataset.conn, el]));
  const nodes = new Map([...host.querySelectorAll("[data-node]")].map((el) => [el.dataset.node, el]));

  const hits = (c) => c.tracts.reduce((s, t) => s + t.te.activatedCount, 0);
  const matching = (sel) => (!sel ? [] : connections.filter((c) => (sel.conn ? c.key === sel.conn : c.a === sel.node || c.b === sel.node)));
  const same = (a, b) => a && b && a.conn === b.conn && a.node === b.node;

  function describe(sel) {
    if (!sel) {
      const reached = connections.filter((c) => hits(c) > 0), n = reached.reduce((s, c) => s + hits(c), 0);
      const status = api.status();
      if (status) return `<b>${esc(status)}</b>`;
      return `<b>${reached.length} of ${connections.length} connections reached</b><span>${n} of ${total} streamlines pass through the VTA. Click a region or a line to see only its pathways in 3D.</span>`;
    }
    const list = matching(sel).map((c) => ({ c, h: hits(c) }));
    if (sel.conn) {
      const { c, h } = list[0];
      return `<b>${esc(connectionName(c))}: ${((100 * h) / c.total).toFixed(0)}%</b><span>${h} of ${c.total} streamlines. ${esc(c.tracts.map((t) => t.te.meta.name).join(", "))}</span>`;
    }
    const d = nodeOf(sel.node), reached = list.filter((x) => x.h > 0).sort((a, b) => b.h / b.c.total - a.h / a.c.total);
    const parts = reached.slice(0, 5).map(({ c, h }) => {
      const other = c.a === sel.node ? c.b : c.a;
      return `${nodeOf(other).label}${sideOf(other) === sideOf(sel.node) ? "" : ` ${sideOf(other)}`} ${((100 * h) / c.total).toFixed(0)}%`;
    });
    return `<b>${esc(d.name)}, ${sideOf(sel.node)}</b><span>${reached.length ? `Reached pathways to ${esc(parts.join(", "))}${reached.length > 5 ? ` and ${reached.length - 5} more` : ""}` : "None of its pathways pass through the VTA"}.</span>`;
  }

  let hover = null;
  function paint() {
    const sel = hover || state.focus, lit = new Set(matching(sel).map((c) => c.key)), on = new Set();
    for (const c of connections) {
      const h = hits(c), f = h / c.total, el = links.get(c.key), picked = lit.has(c.key);
      el.style.strokeWidth = h ? (1 + 5 * f).toFixed(2) : "0.8";
      el.style.strokeOpacity = sel ? (picked ? (h ? 0.95 : 0.35) : h ? 0.07 : 0) : h ? (0.35 + 0.5 * f).toFixed(2) : 0.14;
      el.style.display = h || state.all || (picked && sel.node) ? "" : "none";
      el.classList.toggle("missed", !h);
      if (h && (!sel || picked)) { on.add(c.a); on.add(c.b); }
    }
    for (const [k, el] of nodes) {
      el.classList.toggle("on", on.has(k));
      el.classList.toggle("picked", sel?.node === k);
      el.setAttribute("aria-pressed", String(state.focus?.node === k));
    }
    $("cn-read").innerHTML = describe(sel) + (state.focus && !hover ? `<button class="fdbs-btn fdbs-btn-sm" id="cn-clear">Show all pathways</button>` : "");
  }
  function setFocus(sel) {
    state.focus = same(sel, state.focus) ? null : sel;
    api.onFocus(state.focus ? new Set(matching(state.focus).flatMap((c) => c.tracts.map((t) => t.id))) : null);
    paint();
  }
  const target = (e) => {
    const el = e.target.closest?.("[data-conn],[data-node]");
    return el ? (el.dataset.conn ? { conn: el.dataset.conn } : { node: el.dataset.node }) : null;
  };
  const svg = $("cn-svg");
  svg.addEventListener("pointerover", (e) => { const t = target(e); if (!same(t, hover) && (t || hover)) { hover = t; paint(); } });
  svg.addEventListener("pointerleave", () => { hover = null; paint(); });
  svg.addEventListener("click", (e) => { const t = target(e); hover = null; if (t) setFocus(t); else if (state.focus) setFocus(state.focus); });
  svg.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { const t = target(e); if (t) { e.preventDefault(); setFocus(t); } } });
  $("cn-read").addEventListener("click", (e) => { if (e.target.id === "cn-clear") setFocus(state.focus); });
  $("cn-all").addEventListener("change", (e) => { state.all = e.target.checked; paint(); });
  $("cn-cortex").addEventListener("change", (e) => { api.onCortex(e.target.checked); refresh(); });
  $("cn-brain").addEventListener("click", api.onWholeBrain);
  $("cn-close").addEventListener("click", api.onClose);
  $("cn-save").addEventListener("click", () => {
    const copy = svg.cloneNode(true), from = svg.querySelectorAll("*"), to = copy.querySelectorAll("*");
    from.forEach((el, i) => {
      const cs = getComputedStyle(el), out = to[i];
      out.removeAttribute("class"); out.removeAttribute("style"); out.removeAttribute("tabindex");
      if (cs.display === "none") { out.setAttribute("display", "none"); return; }
      for (const p of ["fill", "stroke", "stroke-width", "stroke-opacity", "font-size", "font-family", "font-weight"]) out.setAttribute(p, cs.getPropertyValue(p));
    });
    copy.querySelectorAll('[display="none"]').forEach((el) => el.remove());
    copy.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    copy.removeAttribute("class"); copy.setAttribute("width", SIZE); copy.setAttribute("height", SIZE);
    const back = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    back.setAttribute("width", SIZE); back.setAttribute("height", SIZE); back.setAttribute("fill", getComputedStyle(host).backgroundColor);
    copy.insertBefore(back, copy.firstChild);
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(copy)], { type: "image/svg+xml" }));
    a.download = "FixelLead_Connectome.svg";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  });

  function paintProfile() {
    const p = api.profile(), lead = api.lead();
    $("cn-p-state").textContent = !lead ? "" : p.error ? "Failed" : p.rows.length < p.contacts.length ? `${p.rows.length} of ${p.contacts.length} ready` : lead.label;
    if (!lead) { $("cn-profile").innerHTML = `<div class="fdbs-note">Turn on a lead to compare its contacts.</div>`; $("cn-p-note").textContent = ""; return; }
    const share = (c, row) => (100 * c.tracts.reduce((s, t) => s + (row.hits.get(t.id) || 0), 0)) / c.total;
    const best = connections.map((c) => ({ c, v: p.contacts.map((k) => { const r = p.rows.find((x) => x.id === k.id); return r ? share(c, r) : null; }) }))
      .map((x) => ({ ...x, max: Math.max(...x.v.map((v) => v ?? 0)), spread: Math.max(...x.v.map((v) => v ?? 0)) - Math.min(...x.v.map((v) => v ?? 0)) }))
      .filter((x) => x.max >= 5).sort((a, b) => b.spread - a.spread || b.max - a.max);
    const shown = best.slice(0, 14);
    $("cn-profile").innerHTML = `<table class="fdbs-cn-heat"><thead><tr><th>Pathway</th>${p.contacts.map((k) => `<th ${k.active ? 'class="on" title="Active now"' : ""}>${esc(k.id)}</th>`).join("")}</tr></thead><tbody>${shown.map(({ c, v }) => {
      const cross = sideOf(c.a) !== sideOf(c.b);
      return `<tr><th title="${esc(connectionName(c))}">${esc(nodeOf(c.a).label)}–${esc(nodeOf(c.b).label)}${cross ? " (crossed)" : ""}</th>${v.map((x) => (x == null ? "<td>…</td>" : `<td style="--f:${x.toFixed(0)}%">${x.toFixed(0)}</td>`)).join("")}</tr>`;
    }).join("")}</tbody></table>`;
    $("cn-p-note").textContent = p.error || (!p.rows.length ? "" : `Percent of each pathway reached if one contact alone were the cathode on the ${lead.label.toLowerCase()}, with the other settings unchanged. ${best.length > shown.length ? `Shows the ${shown.length} pathways that differ most between contacts, of ${best.length} reached.` : "Pathways that differ most between contacts come first."}`);
  }

  function refresh() {
    if (state.focus && !matching(state.focus).length) state.focus = null;
    paint();
    const peak = api.cortexPeak();
    $("cn-cortex-note").textContent = peak == null ? "The surface map is off."
      : `Share of the cortical pathways ending nearby that pass through the VTA. The highest share now is ${(100 * peak).toFixed(0)}%. Gray areas have pathways that the VTA misses, and uncolored areas have none in this atlas.`;
    paintProfile();
  }
  refresh();
  return { refresh, clearFocus: () => { if (state.focus) { state.focus = null; api.onFocus(null); paint(); } } };
}
