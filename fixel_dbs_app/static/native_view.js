// The patient's own head in 3D: scalp from the MRI, skull from the CT, brain and deep structures labelled by brainchop.
// Everything is placed in a "scene" that is the patient's MRI space turned and shifted, never stretched, to line up
// with the atlas. Distances are therefore the patient's true ones, and one camera fits both the native and atlas views.
import { buildVolumeObject, composeMniToPostopWarp, mat4Invert, mat4Mul, parseNiftiFile, reconstructLeadsFromCT } from "./pipeline.js";
import { runPair } from "./registration.js";
import { mapPoints } from "./wasm/fixelead_wasm.js";

export const LABELS = [
  "Unknown", "White matter", "Cortex", "Lateral ventricle", "Inferior lateral ventricle", "Cerebellar white matter",
  "Cerebellar cortex", "Thalamus", "Caudate", "Putamen", "Pallidum", "Third ventricle", "Fourth ventricle",
  "Brainstem", "Hippocampus", "Amygdala", "Accumbens", "Ventral diencephalon",
];
const bits = (...ids) => ids.reduce((m, i) => m | (1 << i), 0);

/** Layers in the order they are drawn, from the inside out. */
export const LAYERS = [
  { id: "deep", name: "Deep structures", opacity: 0.55, on: true, parts: [
    { label: 7, color: "#00a878" }, { label: 8, color: "#7abadc" }, { label: 9, color: "#ec4d86" }, { label: 10, color: "#4f7bff" },
    { label: 13, color: "#a98f78" }, { label: 14, color: "#dcd814" }, { label: 15, color: "#67d3c4" }, { label: 16, color: "#ffa500" },
    { label: 17, color: "#c98a3a" },
  ].map((p) => ({ ...p, mask: bits(p.label) })) },
  { id: "ventricles", name: "Ventricles", opacity: 0.35, on: false, parts: [{ mask: bits(3, 4, 11, 12), color: "#6d5bd0" }] },
  { id: "cerebellum", name: "Cerebellum", opacity: 0.16, on: true, parts: [{ mask: bits(5, 6, 12), color: "#e6946a" }] },
  { id: "brain", name: "Brain", opacity: 0.12, on: true, parts: [{ mask: bits(1, 2, 3, 4, 7, 8, 9, 10, 11, 14, 15, 16, 17), color: "#d9a7a0" }] },
  { id: "skull", name: "Skull", opacity: 0.16, on: true, parts: [{ color: "#efe6cf" }] },
  { id: "head", name: "Head", opacity: 0.1, on: true, parts: [{ color: "#e0b094" }] },
];

/** The rotation nearest to the 3x3 part of `m`, by Newton's iteration for the polar decomposition. */
function nearestRotation(m) {
  let a = [0, 1, 2].map((r) => [m[4 * r], m[4 * r + 1], m[4 * r + 2]]);
  const cross = (u, v) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  for (let k = 0; k < 30; k++) {
    const c = [cross(a[1], a[2]), cross(a[2], a[0]), cross(a[0], a[1])];
    const det = a[0][0] * c[0][0] + a[0][1] * c[0][1] + a[0][2] * c[0][2];
    a = a.map((row, i) => row.map((v, j) => 0.5 * (v + c[i][j] / det)));
  }
  return a;
}

const apply = (m, p) => [0, 1, 2].map((r) => m[4 * r] * p[0] + m[4 * r + 1] * p[1] + m[4 * r + 2] * p[2] + m[4 * r + 3]);

/** Scene to MRI: the rigid part of the MNI to MRI matrix, exact at the deep brain. */
function sceneToMri(mniToMri) {
  const R = nearestRotation(mniToMri), c = [0, -20, -15], at = apply(mniToMri, c);
  const t = at.map((v, r) => v - (R[r][0] * c[0] + R[r][1] * c[1] + R[r][2] * c[2]));
  return new Float64Array([...R[0], t[0], ...R[1], t[1], ...R[2], t[2], 0, 0, 0, 1]);
}

/** The volume as a NIfTI file, first axis fastest. */
function toNifti(vol) {
  const [nx, ny, nz] = vol.shape, n = nx * ny * nz;
  const buf = new ArrayBuffer(352 + 4 * n), dv = new DataView(buf);
  dv.setInt32(0, 348, true);
  [3, nx, ny, nz, 1, 1, 1, 1].forEach((v, i) => dv.setInt16(40 + 2 * i, v, true));
  dv.setInt16(70, 16, true); // float32
  dv.setInt16(72, 32, true);
  [1, ...vol.spacing, 1, 1, 1, 1].forEach((v, i) => dv.setFloat32(76 + 4 * i, v, true));
  dv.setFloat32(108, 352, true);
  dv.setFloat32(112, 1, true);
  dv.setUint8(123, 2); // mm
  dv.setInt16(254, 1, true);
  for (let i = 0; i < 12; i++) dv.setFloat32(280 + 4 * i, vol.affine[i], true);
  [0x6e, 0x2b, 0x31, 0].forEach((v, i) => dv.setUint8(344 + i, v));
  const out = new Float32Array(buf, 352);
  if (vol.order === "C") {
    for (let z = 0, i = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++, i++) out[i] = vol.data[(x * ny + y) * nz + z];
  } else out.set(vol.data);
  return buf;
}

/** Labels every MRI voxel with brainchop, on this computer. `quality`: "fast" or "full". */
async function labelMri(mri, quality, onProgress) {
  const name = quality === "full" ? "mindmap" : "mindmap-fast";
  const { segment } = await import(`./vendor/brainchop/${name}.js`);
  const { image, backend, elapsedMs } = await segment(toNifti(mri), { model: name, worker: true, onProgress: (p) => onProgress(p.progress ?? 0) });
  const vol = await parseNiftiFile({ name: "labels", arrayBuffer: async () => image });
  if (vol.shape.some((n, i) => n !== mri.shape[i])) throw new Error("The labelled brain does not match the MRI grid.");
  return { vol: { ...vol, affine: mri.affine, invAffine: mri.invAffine }, backend, elapsedMs };
}

function boxOf(positions, pad = 4) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < positions.length; i++) {
    const d = i % 3;
    if (positions[i] < lo[d]) lo[d] = positions[i];
    if (positions[i] > hi[d]) hi[d] = positions[i];
  }
  return [...lo.map((v) => v - pad), ...hi.map((v) => v + pad)];
}

/** Scene box around the whole scan. */
function scanBox(vol, sceneToScan) {
  const back = mat4Mul(mat4Invert(sceneToScan), vol.affine), pts = [];
  for (let i = 0; i < 8; i++) pts.push(...apply(back, vol.shape.map((n, d) => (i >> d & 1) * (n - 1))));
  return boxOf(pts, 0);
}

let templateLabels = null;
/** Brainchop's labels of the MNI template, made once with the full model and shipped with the app. */
async function loadTemplateLabels(mniRef) {
  if (templateLabels) return templateLabels;
  const res = await fetch(new URL("../cache/mni_labels_2mm.gzip.bin?raw", import.meta.url));
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  let bytes = new Uint8Array(await res.arrayBuffer());
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
    bytes = new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
  }
  templateLabels = buildVolumeObject("mni_labels", mniRef.shape, mniRef.spacing, mniRef.affine, Float32Array.from(bytes), "F");
  return templateLabels;
}

/**
 * Everything of the native view that depends only on the scans and their alignment.
 * `labels` may hold an earlier result for the same MRI, so that a new mapping does not label it again.
 */
export async function buildNative(patient, mniRef, { quality = "fast", labels = null, onProgress = () => {} } = {}) {
  const mri = patient.mriVol, isCT = patient.ctVol && patient.postopModality === "ct";
  if (!labels) {
    onProgress("Labelling the brain on the MRI", 0);
    labels = await labelMri(mri, quality, (p) => onProgress("Labelling the brain on the MRI", 0.9 * p));
  }
  onProgress("Building the surfaces", 0.92);
  const D = sceneToMri(patient.mniToNativeMriMat);
  const mniToScene = mat4Mul(mat4Invert(D), patient.mniToNativeMriMat);
  const common = { sceneToLabels: D };
  const box = scanBox(mri, D);
  const run = (scan, sceneToScan, parts) => runPair("native", "surfaces", scan, labels.vol, { ...common, sceneToScan, parts });
  const coarse = { bounds: box, h: 3, sigma: 1 };

  // A quick pass finds each part's box, then the fine grid covers only that
  const labelLayers = LAYERS.filter((l) => l.parts[0].mask);
  const flat = labelLayers.flatMap((l) => l.parts.map((p) => ({ ...p, layer: l.id })));
  const rough = await run(labels.vol, D, flat.map(({ mask }) => ({ kind: "labels", mask, ...coarse, sigma: 0 })));
  const present = flat.map((p, i) => ({ ...p, box: rough[i].positions.length ? boxOf(rough[i].positions) : null })).filter((p) => p.box);
  const fine = await run(labels.vol, D, present.map((p) => ({
    kind: "labels", mask: p.mask, bounds: p.box, ...(p.layer === "deep" ? { h: 1, sigma: 0.7 } : { h: 1.6, sigma: 1 }),
  })));
  const surfaces = present.map((p, i) => ({ layer: p.layer, name: p.label ? LABELS[p.label] : null, color: p.color, mesh: fine[i] }));

  const [head] = await run(mri, D, [{ kind: "filled", threshold: mri.p2 + 0.12 * (mri.p98 - mri.p2), bounds: box, h: 2, sigma: 1.6 }]);
  surfaces.push({ layer: "head", color: LAYERS.find((l) => l.id === "head").parts[0].color, mesh: head });
  let refit = () => null;
  if (isCT) {
    const sceneToPost = mat4Mul(patient.mriToCtMat, D);
    const [skull] = await run(patient.ctVol, sceneToPost, [{ kind: "bone", threshold: 300, bounds: box, h: 1.8, sigma: 1 }]);
    if (skull.indices.length > 3000) surfaces.push({ layer: "skull", color: LAYERS.find((l) => l.id === "skull").parts[0].color, mesh: skull });
    const ct = patient.ctVol, postWarp = composeMniToPostopWarp(D, null, patient.coregWarpField);
    refit = () => reconstructLeadsFromCT(ct, sceneToPost, null, patient.huThreshold, postWarp);
  }
  onProgress("Comparing with the atlas", 0.97);
  const { mniToNativeMriMat: normMat, warpField, mriToCtMat, ctVol } = patient;
  const checkMapping = async () => {
    try {
      const rows = await runPair("native", "agreement", labels.vol, await loadTemplateLabels(mniRef), {
        sceneToLabels: D, mniToScene, warpField, warpNudge: { ...patient.warpNudge }, count: LABELS.length,
      });
      return rows.map((r, i) => ({ ...r, name: LABELS[i], dice: 2 * r.shared / (r.patient + r.template) }));
    } catch (err) {
      console.warn("[FixelLead] Mapping check unavailable", err);
      return null;
    }
  };
  return {
    labels, surfaces, refit, checkMapping, quality, mniToScene, agreement: await checkMapping(),
    /** Whether the scans or their alignment changed since. */
    stale: () => patient.mriVol !== mri || patient.ctVol !== ctVol || patient.mniToNativeMriMat !== normMat ||
      patient.warpField !== warpField || patient.mriToCtMat !== mriToCtMat,
    toScene: (points) => mapPoints(points, mniToScene, warpField, patient.warpNudge),
  };
}

const unit = (v) => { const n = Math.hypot(...v); return v.map((c) => c / n); };
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/**
 * The lead in the native scene. An automatic fit that was not edited is replaced by the fit made directly on the CT in
 * this space; anything else is carried over from atlas space. `basis(ring, arc, rot)` gives the lead's axes.
 */
export function nativeLead(lead, native, atlasFit, basis) {
  const own = native.fit?.[lead.id], was = atlasFit?.[lead.id];
  const kept = own && was && was.ringDeg === lead.ringDeg && was.arcDeg === lead.arcDeg && was.tip.every((v, i) => v === lead.tip[i]);
  const { dir, side } = basis(lead.ringDeg, lead.arcDeg, lead.rotDeg || 0);
  const along = (v, s) => lead.tip.map((t, i) => t + v[i] * s);
  const moved = native.toScene(Float32Array.from([...lead.tip, ...along(dir, 12)]));
  const out = { ...lead, fromCt: Boolean(kept) };
  if (kept) Object.assign(out, { tip: own.tip, ringDeg: own.ringDeg, arcDeg: own.arcDeg });
  else {
    const d = unit([0, 1, 2].map((i) => moved[3 + i] - moved[i]));
    out.tip = [...moved.slice(0, 3)];
    out.arcDeg = Math.asin(Math.max(-1, Math.min(1, d[0]))) * 180 / Math.PI;
    out.ringDeg = Math.atan2(d[2], d[1]) * 180 / Math.PI;
  }
  // The direction segment A faces, carried over and taken around the native shaft
  const m = native.mniToScene, s = [0, 1, 2].map((r) => dot([m[4 * r], m[4 * r + 1], m[4 * r + 2]], side));
  const at0 = basis(out.ringDeg, out.arcDeg, 0), at90 = basis(out.ringDeg, out.arcDeg, 90);
  out.rotDeg = Math.atan2(dot(s, at90.side), dot(s, at0.side)) * 180 / Math.PI;
  return out;
}

/** The 3D scene of the native view. `drawLead(group, lead, index)` is the app's own lead drawing. */
export function createNativeScene(THREE, { drawLead, disposeGroup }) {
  const scene = new THREE.Scene();
  scene.add(new THREE.AmbientLight(0xffffff, 0.75));
  for (const [x, y, z, power] of [[60, -60, 90, 1.1], [-70, 50, 20, 0.7], [0, -80, -60, 0.35]]) {
    const light = new THREE.DirectionalLight(0xffffff, power);
    light.position.set(x, y, z);
    scene.add(light);
  }
  const anatomy = new THREE.Group(), atlas = new THREE.Group(), leadGroup = new THREE.Group();
  scene.add(anatomy, atlas, leadGroup);
  // Each view keeps its own settings. Close to the contacts the outer layers start off, because they would cover them.
  const looks = {
    full: Object.fromEntries(LAYERS.map((l) => [l.id, { on: l.on, opacity: l.opacity }])),
    close: Object.fromEntries(LAYERS.map((l) => [l.id, {
      on: ["deep", "cerebellum"].includes(l.id), opacity: { deep: 0.14, cerebellum: 0.04 }[l.id] ?? l.opacity,
    }])),
  };
  let look = looks.full;

  function material(color, opacity, order) {
    const solid = opacity > 0.98;
    return Object.assign(new THREE.MeshPhongMaterial({
      color, shininess: 35, specular: 0x444444, transparent: !solid, opacity, depthWrite: solid, side: THREE.FrontSide,
    }), { userData: { order } });
  }
  function addMesh(group, positions, indices, color, opacity, order, data) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    g.setIndex(new THREE.BufferAttribute(indices, 1));
    g.computeVertexNormals();
    const mesh = new THREE.Mesh(g, material(color, opacity, order));
    mesh.renderOrder = order;
    mesh.userData = data;
    group.add(mesh);
    return mesh;
  }
  function setOpacity(m, opacity) {
    const solid = opacity >= 0.98;
    if (m.material.transparent === solid) m.material.needsUpdate = true;
    Object.assign(m.material, { opacity, transparent: !solid, depthWrite: solid });
  }
  function applyLayers() {
    for (const m of anatomy.children) {
      const l = look[m.userData.layer];
      m.visible = l.on && l.opacity > 0.005;
      setOpacity(m, l.opacity);
    }
  }
  return {
    scene,
    /** Whether a layer is on and its opacity, in the current view. */
    layer: (id) => look[id],
    setLayer(id, change) { Object.assign(look[id], change); applyLayers(); },
    setCloseUp(on) { look = on ? looks.close : looks.full; applyLayers(); },
    setAtlasOpacity(opacity) { atlas.children.forEach((m) => setOpacity(m, opacity)); },
    has: (layer) => anatomy.children.some((m) => m.userData.layer === layer),
    meshes: () => anatomy.children,
    setAnatomy(surfaces) {
      disposeGroup(anatomy);
      for (const s of surfaces) {
        const order = 1 + LAYERS.findIndex((l) => l.id === s.layer);
        addMesh(anatomy, s.mesh.positions, s.mesh.indices, s.color, look[s.layer].opacity, order, { layer: s.layer, name: s.name });
      }
      applyLayers();
    },
    /** `entries`: the atlas shapes shown in the atlas view, with positions already in the scene. */
    setAtlas(entries, opacity) {
      disposeGroup(atlas);
      for (const e of entries) addMesh(atlas, e.positions, e.indices, e.color, opacity, 1, { atlas: true });
    },
    setLeads(leads) {
      disposeGroup(leadGroup);
      leads.forEach((l, i) => { if (l) drawLead(leadGroup, l, i); });
    },
    clear() { [anatomy, atlas, leadGroup].forEach(disposeGroup); },
  };
}
