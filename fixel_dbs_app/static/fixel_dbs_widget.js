import * as THREE from "https://esm.sh/three@0.170.0";
import { OrbitControls } from "https://esm.sh/three@0.170.0/examples/jsm/controls/OrbitControls.js";
import {
  benchmarkCoregistrationEngines,
  benchmarkNormalizationEngines,
  buildMniRefVolume,
  composeMniToPostopWarp,
  coregisterCTtoMRI,
  detectPostopModality,
  estimateLeadOrientationCT,
  estimateOrientationFromXray,
  generateSyntheticNativeCase,
  identifyLeadModel,
  LEAD_MARKER_SPECS,
  mat4Identity,
  mat4Mul,
  normalizeMRItoMNI,
  parseMedicalImageFiles,
  parseNiftiFile,
  reconstructLeadsFromCT,
  reconstructLeadsFromPostopMRI,
  resampleToSubcortexGrid,
} from "./pipeline.js";
import { createQCInspector } from "./qc_inspector.js";
import { atlasEntry, atlasRefs, citeLinks, createReferencesView, sourcesCard } from "./references.js";
import { OVERLAP_METHODS, defaultOverlapView, renderOverlapPanel } from "./overlap_panel.js";
import { buildConnections, createConnectomePanel, createCortexMap } from "./connectome.js?v=3";
import { initVta, overlapHits, placeShape, shapeContains, storePoints } from "./vta_engine.js";
import { DEFAULT_VTA_MODEL, engineStim, ensureStim, renderVtaPanel } from "./vta_panel.js";
import { LAYERS, buildNative, createNativeScene, nativeLead } from "./native_view.js?v=3";

const DEFAULT_LEAD = "Medtronic SenSight B33005 (1-3-3-1)";

const LEAD_MODELS = {
  "Boston Vercise Cartesia (1-3-3-1)": { radius: 0.65, contactLen: 1.5, spacing: 2.0, tipOffset: 0.75, levels: ["ring", "seg", "seg", "ring"] },
  "Abbott Infinity 6172 (1-3-3-1)": { radius: 0.645, contactLen: 1.5, spacing: 2.0, tipOffset: 0.75, levels: ["ring", "seg", "seg", "ring"] },
  "Medtronic SenSight B33005 (1-3-3-1)": { radius: 0.68, contactLen: 1.5, spacing: 2.0, tipOffset: 0.75, levels: ["ring", "seg", "seg", "ring"] },
  "Medtronic SenSight B33015 (1-3-3-1)": { radius: 0.68, contactLen: 1.5, spacing: 3.0, tipOffset: 0.75, levels: ["ring", "seg", "seg", "ring"] },
  "Abbott Infinity 6173 (1-3-3-1)": { radius: 0.645, contactLen: 1.5, spacing: 3.0, tipOffset: 0.75, levels: ["ring", "seg", "seg", "ring"] },
  "Boston Vercise Cartesia X (3-3-3-3-3-1)": { radius: 0.65, contactLen: 1.5, spacing: 2.0, tipOffset: 0.75, levels: ["seg", "seg", "seg", "seg", "seg", "ring"] },
  "Boston Vercise Cartesia HX (3-3-3-3-1-1-1-1)": { radius: 0.65, contactLen: 1.5, spacing: 2.0, tipOffset: 0.75, levels: ["seg", "seg", "seg", "seg", "ring", "ring", "ring", "ring"] },
  "Boston Vercise (8 rings)": { radius: 0.65, contactLen: 1.5, spacing: 2.0, tipOffset: 0.75, levels: ["ring", "ring", "ring", "ring", "ring", "ring", "ring", "ring"] },
  "Medtronic 3389 (Ring 1-1-1-1)": { radius: 0.635, contactLen: 1.5, spacing: 2.0, tipOffset: 0.75, levels: ["ring", "ring", "ring", "ring"] },
  "Medtronic 3387 (Ring 1-1-1-1)": { radius: 0.635, contactLen: 1.5, spacing: 3.0, tipOffset: 0.75, levels: ["ring", "ring", "ring", "ring"] },
};

const SEG_ANGLES = [
  { suffix: "a", angleDeg: 0 },
  { suffix: "b", angleDeg: 120 },
  { suffix: "c", angleDeg: 240 },
];

const CLINICAL_PRESETS = {
  "PD — STN (Bilateral)": {
    structures: ["STN", "GPi", "GPe", "RN", "SN", "ZI", "h1", "h2", "h"],
    leads: [
      { id: "left", label: "Left Lead", enabled: true, model: "Medtronic SenSight B33005 (1-3-3-1)", tip: [-12.2, -13.6, -8.2], ringDeg: 62, arcDeg: 16, rotDeg: 0, activeContacts: ["C1a", "C1b"], amplitudeMa: 2.5, vtaRadiusMm: 2.6, color: "#FA4616" },
      { id: "right", label: "Right Lead", enabled: true, model: "Medtronic SenSight B33005 (1-3-3-1)", tip: [12.4, -13.4, -8.1], ringDeg: 62, arcDeg: -16, rotDeg: 0, activeContacts: ["C1a", "C1b"], amplitudeMa: 2.5, vtaRadiusMm: 2.6, color: "#38bdf8" },
    ],
    cam: [0, -52, 12],
    target: [0, -13, -6],
  },
  "PD — GPi (Bilateral)": {
    structures: ["GPi", "GPe", "STN", "lml", "mml", "icml", "al", "ac"],
    leads: [
      { id: "left", label: "Left Lead", enabled: true, model: "Medtronic SenSight B33005 (1-3-3-1)", tip: [-20.4, -6.5, -5.8], ringDeg: 65, arcDeg: 12, rotDeg: 30, activeContacts: ["C1a", "C2a"], amplitudeMa: 3.0, vtaRadiusMm: 2.9, color: "#FA4616" },
      { id: "right", label: "Right Lead", enabled: true, model: "Medtronic SenSight B33005 (1-3-3-1)", tip: [20.6, -6.4, -5.8], ringDeg: 65, arcDeg: -12, rotDeg: -30, activeContacts: ["C1a", "C2a"], amplitudeMa: 3.0, vtaRadiusMm: 2.9, color: "#38bdf8" },
    ],
    cam: [0, -58, 14],
    target: [0, -7, -4],
  },
  "Essential Tremor — Vim / PSA": {
    structures: ["VLP", "VLa", "VPL", "ZI", "STN", "RN", "h1", "h2", "DN"],
    leads: [
      { id: "left", label: "Left Lead", enabled: true, model: "Abbott Infinity 6172 (1-3-3-1)", tip: [-13.2, -17.4, -2.5], ringDeg: 58, arcDeg: 18, rotDeg: 0, activeContacts: ["C1a", "C1b", "C1c"], amplitudeMa: 2.4, vtaRadiusMm: 2.5, color: "#FA4616" },
      { id: "right", label: "Right Lead", enabled: true, model: "Abbott Infinity 6172 (1-3-3-1)", tip: [13.5, -17.2, -2.4], ringDeg: 58, arcDeg: -18, rotDeg: 0, activeContacts: ["C1a", "C1b", "C1c"], amplitudeMa: 2.4, vtaRadiusMm: 2.5, color: "#38bdf8" },
    ],
    cam: [-44, -36, 16],
    target: [0, -17, -2],
  },
  "Dystonia — Forel's Field H1": {
    structures: ["h1", "h2", "h", "ZI", "STN", "RN", "GPi", "VLa", "VM", "mmt"],
    leads: [
      { id: "left", label: "Left Lead", enabled: true, model: "Medtronic 3389 (Ring 1-1-1-1)", tip: [-10.2, -12.8, -4.4], ringDeg: 60, arcDeg: 14, rotDeg: 0, activeContacts: ["C0", "C1"], amplitudeMa: 2.0, vtaRadiusMm: 2.2, color: "#FA4616" },
      { id: "right", label: "Right Lead", enabled: false, model: "Medtronic 3389 (Ring 1-1-1-1)", tip: [10.4, -12.8, -4.4], ringDeg: 60, arcDeg: -14, rotDeg: 0, activeContacts: ["C0"], amplitudeMa: 2.0, vtaRadiusMm: 2.2, color: "#38bdf8" },
    ],
    cam: [-28, -32, 8],
    target: [-9, -13, -4],
  },
  "OCD — BNST / Ventral Striatum": {
    structures: ["Nac", "VP", "Si", "ac", "GPi", "GPe", "mdmc"],
    leads: [
      { id: "left", label: "Left Lead", enabled: true, model: "Medtronic 3387 (Ring 1-1-1-1)", tip: [-8.0, 5.5, -4.5], ringDeg: 68, arcDeg: 14, rotDeg: 0, activeContacts: ["C1", "C2"], amplitudeMa: 3.5, vtaRadiusMm: 3.2, color: "#FA4616" },
      { id: "right", label: "Right Lead", enabled: true, model: "Medtronic 3387 (Ring 1-1-1-1)", tip: [8.2, 5.5, -4.5], ringDeg: 68, arcDeg: -14, rotDeg: 0, activeContacts: ["C1", "C2"], amplitudeMa: 3.5, vtaRadiusMm: 3.2, color: "#38bdf8" },
    ],
    cam: [0, 52, 14],
    target: [0, 3, -3],
  },
  "Cerebellar Ataxia — Dentate Nucleus": {
    structures: ["DN", "FN", "InPn", "RN"],
    autoAtlas: "suit_lobules",
    leads: [
      { id: "left", label: "Left Lead", enabled: true, model: "Medtronic SenSight B33005 (1-3-3-1)", tip: [-13.8, -58.6, -34.7], ringDeg: 75, arcDeg: 8, rotDeg: 35, activeContacts: ["C1a", "C2a"], amplitudeMa: 2.5, vtaRadiusMm: 2.6, color: "#FA4616" },
      { id: "right", label: "Right Lead", enabled: true, model: "Medtronic SenSight B33005 (1-3-3-1)", tip: [15.0, -58.7, -34.7], ringDeg: 75, arcDeg: -8, rotDeg: -28, activeContacts: ["C1a", "C2a"], amplitudeMa: 2.5, vtaRadiusMm: 2.6, color: "#38bdf8" },
    ],
    cam: [0, -108, -18],
    target: [0, -56, -32],
  },
  "Freezing of Gait — PPN (Brainstem)": {
    structures: ["PPN", "RN", "SN", "STN", "DN"],
    autoAtlas: "harvard_aan_atlas_v2_edlow_2023",
    leads: [
      { id: "left", label: "Left Lead", enabled: true, model: "Medtronic 3389 (Ring 1-1-1-1)", tip: [-6.8, -28.0, -24.5], ringDeg: 64, arcDeg: 10, rotDeg: 0, activeContacts: ["C0", "C1"], amplitudeMa: 2.0, vtaRadiusMm: 2.2, color: "#FA4616" },
      { id: "right", label: "Right Lead", enabled: true, model: "Medtronic 3389 (Ring 1-1-1-1)", tip: [7.0, -28.0, -24.5], ringDeg: 64, arcDeg: -10, rotDeg: 0, activeContacts: ["C0", "C1"], amplitudeMa: 2.0, vtaRadiusMm: 2.2, color: "#38bdf8" },
    ],
    cam: [0, -72, -14],
    target: [0, -27, -22],
  },
  "Epilepsy — CM / Pf Thalamus": {
    structures: ["CM", "Pf", "Spf", "VLP", "RN", "fr", "h1"],
    leads: [
      { id: "left", label: "Left Lead", enabled: true, model: "Medtronic 3389 (Ring 1-1-1-1)", tip: [-9.2, -18.8, 0.2], ringDeg: 58, arcDeg: 15, rotDeg: 0, activeContacts: ["C1"], amplitudeMa: 2.8, vtaRadiusMm: 2.8, color: "#FA4616" },
      { id: "right", label: "Right Lead", enabled: true, model: "Medtronic 3389 (Ring 1-1-1-1)", tip: [9.4, -18.8, 0.2], ringDeg: 58, arcDeg: -15, rotDeg: 0, activeContacts: ["C1"], amplitudeMa: 2.8, vtaRadiusMm: 2.8, color: "#38bdf8" },
    ],
    cam: [0, -52, 18],
    target: [0, -18, 0],
  },
};

function toUint8View(val) {
  if (!val) return new Uint8Array(0);
  if (val instanceof DataView) return new Uint8Array(val.buffer, val.byteOffset, val.byteLength);
  if (val instanceof ArrayBuffer) return new Uint8Array(val);
  if (ArrayBuffer.isView(val)) return new Uint8Array(val.buffer, val.byteOffset, val.byteLength);
  return new Uint8Array(0);
}

function leadBasis(ringDeg, arcDeg, rotDeg = 0) {
  // Shaft unit vector (local Y), plus orthonormal radial basis (local X, local Z) rotated by rotDeg
  const r = (ringDeg * Math.PI) / 180;
  const a = (arcDeg * Math.PI) / 180;
  const dir = new THREE.Vector3(Math.sin(a), Math.cos(r) * Math.cos(a), Math.sin(r) * Math.cos(a)).normalize();
  const up = new THREE.Vector3(0, 1, 0);
  const quat = new THREE.Quaternion().setFromUnitVectors(up, dir);
  const rotQ = new THREE.Quaternion().setFromAxisAngle(dir, (rotDeg * Math.PI) / 180);
  quat.premultiply(rotQ);
  return { dir, quat };
}

function getLeadContacts(lead) {
  const spec = LEAD_MODELS[lead.model] || LEAD_MODELS[DEFAULT_LEAD];
  const { dir, quat } = leadBasis(lead.ringDeg, lead.arcDeg, lead.rotDeg || 0);
  const tipV = new THREE.Vector3(...lead.tip);
  const list = [];

  spec.levels.forEach((kind, lvl) => {
    const dist = spec.tipOffset + lvl * spec.spacing;
    const center = tipV.clone().addScaledVector(dir, dist);
    if (kind === "ring") {
      list.push({
        id: `C${lvl}`,
        level: lvl,
        isSegment: false,
        center: [center.x, center.y, center.z],
        steerDir: [0, 0, 0],
        angleStart: 0,
        angleLen: Math.PI * 2,
      });
    } else {
      SEG_ANGLES.forEach((seg) => {
        const thetaMid = (seg.angleDeg * Math.PI) / 180;
        const localRadial = new THREE.Vector3(Math.sin(thetaMid), 0, Math.cos(thetaMid)).applyQuaternion(quat).normalize();
        const arcSpan = (106 * Math.PI) / 180; // 106 deg conductive arc + 14 deg insulating gap
        list.push({
          id: `C${lvl}${seg.suffix}`,
          level: lvl,
          isSegment: true,
          center: [center.x, center.y, center.z],
          steerDir: [localRadial.x, localRadial.y, localRadial.z],
          angleStart: thetaMid - arcSpan / 2,
          angleLen: arcSpan,
        });
      });
    }
  });
  return { list, dir, quat, spec };
}

function normalizeActiveContacts(lead) {
  const { list } = getLeadContacts(lead);
  const validIds = new Set(list.map((c) => c.id));
  let act = Array.isArray(lead.activeContacts) ? lead.activeContacts.filter((id) => validIds.has(id)) : [];
  if (act.length === 0) {
    // Default to level 1
    act = list.filter((c) => c.level === 1).slice(0, 2).map((c) => c.id);
    if (act.length === 0 && list.length > 0) act = [list[0].id];
  }
  lead.activeContacts = act;
  if (Array.isArray(lead.stim?.anodes)) lead.stim.anodes = lead.stim.anodes.filter((id) => validIds.has(id) && !act.includes(id));
  return act;
}

function ampToVtaRadius(ma) {
  return Math.round(Math.max(0.8, Math.min(6.0, 1.65 * Math.sqrt(Math.max(0.2, ma)))) * 10) / 10;
}

function hexToRgba(hex, alpha = 0.22) {
  const h = (hex || "#38bdf8").replace("#", "");
  const full = h.length === 3 ? h.split("").map((c) => c + c).join("") : h;
  const num = parseInt(full, 16);
  const r = (num >> 16) & 255;
  const g = (num >> 8) & 255;
  const b = num & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function makeGlowSpriteTexture() {
  const c = document.createElement("canvas");
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext("2d");
  const g = ctx.createRadialGradient(32, 32, 2, 32, 32, 30);
  g.addColorStop(0, "rgba(255,255,255,1)");
  g.addColorStop(0.3, "rgba(255,180,120,0.85)");
  g.addColorStop(0.65, "rgba(250,70,22,0.35)");
  g.addColorStop(1, "rgba(0,33,165,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

function render({ model, el }) {
  const tStart = performance.now();

  const meshesMeta = [...(model.get("meshes_meta")?.structures || [])];
  const tractsMeta = [...(model.get("tracts_meta")?.tracts || [])];
  const atlasCatalog = model.get("atlas_catalog")?.atlases || [];
  const loadedAtlases = new Set(["focus_2026"]);
  const loadingAtlases = new Set();
  let atlasCatFilter = "All";
  let atlasLibSearch = "";
  let contactRoisOnlyOnLoad = true;
  let atlasFilterStatus = "";
  const mriMeta = model.get("mri_meta") || {};
  const brainMeta = model.get("brain_meta") || {};
  const mniRefMeta = model.get("mni_ref_meta") || {};
  const meshesU8 = toUint8View(model.get("meshes_bin"));
  const tractsU8 = toUint8View(model.get("tracts_bin"));
  const mriU8 = toUint8View(model.get("mri_bin"));
  const brainU8 = toUint8View(model.get("brain_bin"));
  const mniRefU8 = toUint8View(model.get("mni_ref_bin"));
  const mniRefVol = mniRefMeta.shape && mniRefU8.byteLength > 0 ? buildMniRefVolume(mniRefMeta, mniRefU8) : null;

  // Patient Native-to-MNI Pipeline State (100% client-side, zero PHI upload)
  const patient = {
    mriVol: null,
    ctVol: null,
    onnxModelBuffer: null,
    onnxModelName: "",
    builtinOnnxBuffer: null,
    coregEngine: "rigid_6dof",
    normEngine: "fireants",
    warpField: null,
    coregWarpField: null,
    postopWarpField: null,
    mriToCtMat: mat4Identity(),
    mniToNativeMriMat: mat4Identity(),
    warpedMriU8: null,
    warpedCtU8: null,
    sliceSource: "7t", // "7t" | "patient_mri" | "patient_ct" | "blend"
    postopModality: "ct", // "ct" | "mri"
    brainShiftPass: true,
    huThreshold: 2600,
    mriVoidCutoff: 0.25,
    showCtArtifact3D: false,
    warpNudge: { cx: 0, cy: -13, cz: -6, dx: 0, dy: 0, dz: 0, sigma: 14 },
    statusLog: "Upload native Pre-op MRI & Post-op CT/MRI (.nii/.nii.gz) to run Co-Registration, Normalization & Lead Fit.",
    busy: false,
    coregRes: null,
    normRes: null,
    leadRes: null,
    compareCoregResults: null,
    compareResults: null,
  };

  // Directional Lead Orientation State (3D Gantry Forward-CT + Bayes, 3D Template-NCC, CT DiODe v3, CT DiODe v2, CT COM, Dual-Plane X-Ray, Manual)
  const orientState = {
    method: "gantry_forward_rust",
    markerDistOverride: { left: null, right: null },
    apOffset: { left: 0.5, right: -0.4 },
    latOffset: { left: 0.85, right: 0.85 },
    xrayApUrl: null,
    xrayLatUrl: null,
    results: { left: null, right: null },
    status: "Load a thin-slice Post-op CT for 3D Gantry Forward-CT + Bayesian detection, or choose Dual-Plane X-Ray / Manual.",
  };

  // Lead model read from the post-op CT, per side
  const leadMatch = { left: null, right: null };
  const pct = (p) => (p > 0.995 ? "over 99%" : `${Math.round(p * 100)}%`);
  const shortModel = (m) => m.replace(/ \((?!8).*\)$/, "");

  /** Reads the model of one lead from the CT and uses it, unless the match is weak or the user chose a model. */
  function matchLeadModel(ld) {
    const mniToPost = mat4Mul(patient.mriToCtMat, patient.mniToNativeMriMat);
    const m = identifyLeadModel(patient.ctVol, mniToPost, ld, patient.postopWarpField || patient.warpField, patient.warpNudge);
    leadMatch[ld.id] = m || { failed: true };
    if (m?.sure && !m.beyondList && !ld.modelManual && ld.model !== m.model) {
      ld.model = m.model;
      normalizeActiveContacts(ld);
    }
    return m;
  }

  /** One plain sentence on what the CT says about this lead's model, or "" before it was read. */
  function leadMatchText(ld) {
    const m = leadMatch[ld.id];
    if (!m) return "";
    if (m.failed) return "The lead model could not be read from this CT.";
    const second = m.ranked[1];
    if (!m.sure) {
      return m.r2 < 0.97
        ? "The metal on the CT matches no known lead well. Check the lead position and choose the model yourself."
        : `Not certain from the CT: ${shortModel(m.model)} (${pct(m.prob)}) or ${shortModel(second.model)} (${pct(second.prob)}). Choose the model in the Leads tab.`;
    }
    const read = `CT matches ${shortModel(m.model)} (${pct(m.prob)})`;
    if (m.beyondList) return `${read}. The app cannot draw this lead yet, so ${shortModel(ld.model)} is shown.`;
    return ld.model === m.model ? `${read}.` : `${read}, but ${shortModel(ld.model)} is chosen.`;
  }

  /** Metal along the lead as measured, over the pattern expected for the matched model. */
  function leadMatchPlot(ld) {
    const m = leadMatch[ld.id];
    if (!m?.profile) return "";
    const w = 300, h = 72, pts = [];
    for (let i = 0; i < m.profile.length; i += 3) pts.push([m.profile[i] - m.shiftMm, m.profile[i + 1], m.profile[i + 2]]);
    const top = Math.max(...pts.map((p) => Math.max(p[1], p[2]))) || 1;
    const line = (k) => pts.map((p, i) => `${i ? "L" : "M"}${(((p[0] + 5) / 32) * w).toFixed(1)} ${(h - 4 - (p[k] / top) * (h - 8)).toFixed(1)}`).join("");
    return `<svg class="fdbs-lead-match" viewBox="0 0 ${w} ${h}" role="img" aria-label="Metal along the lead, measured and expected">
      <path d="${line(1)}" fill="none" stroke="currentColor" stroke-width="2.5" opacity="0.45"/>
      <path d="${line(2)}" fill="none" stroke="#f59e0b" stroke-width="1.3"/>
    </svg>
    <div class="fdbs-legend"><span><i class="fdbs-key" style="background:currentColor;opacity:.45"></i>Metal on the CT, tip to shaft</span><span><i class="fdbs-key" style="background:#f59e0b"></i>${shortModel(m.model)}</span></div>`;
  }

  let leads = JSON.parse(JSON.stringify(model.get("leads") || CLINICAL_PRESETS["PD — STN (Bilateral)"].leads));
  leads.forEach(normalizeActiveContacts);

  let vtaModel = { ...DEFAULT_VTA_MODEL };
  let vtaBenchmark = null;
  let onVtaUpdated = null; // refreshes the open tab when a new VTA or accuracy check arrives

  let activeLeadIdx = 0;
  let selectedContactId = null;
  let activeTab = "patient";
  let showSlices2D = false;
  let showSlices3D = { axial: false, coronal: false, sagittal: false };
  let signalFxOn = true;
  let dragLeadMode = false;
  let annotateMode = false;
  let gizmoLeadIdx = -1;
  let gizmoMode = "translate"; // "translate" | "rotate"
  let drawerPinned = false;
  let hudPinned = false;
  let annotations = []; // { id, pos3D:[x,y,z], ox, oy, color, text, fontSize }
  let annIdSeq = 1;
  let brainOpacity = 0.14;
  let slicePos = { x: -12.2, y: -13.6, z: -6.5 };
  let mriContrast = { brightness: 1.0, contrast: 1.35 };
  let atlasOpacity = 0.52;
  let contactsView = false; // close-up of the contacts, with the anatomy around them faded
  const closeLook = { brain: 0.04, atlas: 0.16 }; // opacities in the contacts view, apart from the ones above
  let viewMode = "atlas"; // "atlas" | "native" | "compare"
  let tractsMode = "activated";
  let overlapView = defaultOverlapView(); // show only the ROIs and tracts the VTA reaches
  let activeGroups = new Set([
    "Hyperdirect (Cortico-STN)",
    "Pallidothalamic & Forel",
    "Cerebellothalamic (dDRTT)",
    "Basal Ganglia & Indirect",
    "Intralaminar (CM/Pf)",
  ]);
  let visibleStructCodes = new Set(CLINICAL_PRESETS["PD — STN (Bilateral)"].structures);
  let visibleHemi = { lh: true, rh: true, midline: true };

  // ---- DOM Shell ----
  const root = document.createElement("div");
  root.className = "fdbs-root";
  root.dataset.theme = "dark";
  root.innerHTML = `
    <div class="fdbs-header">
      <div class="fdbs-brand">
        <svg class="fdbs-icon-svg" viewBox="0 0 34 34" fill="none" stroke-linecap="round" aria-hidden="true">
          <path d="M10.5 25.5C6.8 24.5 4.8 21.1 5.3 17.2C5.6 14.5 7.2 12.6 8.2 10.6C9.5 8 12.6 6.2 16.5 6.2C20.9 6.2 24.4 8.2 26 11.4C28.4 13.1 29.3 16.4 28.4 19.6C27.5 22.8 24.8 25.2 21.6 25.6" stroke="currentColor" stroke-width="2"/>
          <line x1="23.5" y1="3.5" x2="17" y2="18" stroke="currentColor" stroke-width="2.4"/>
          <circle cx="17" cy="18" r="3.4" fill="#FA4616"/>
        </svg>
        <div>
          <div class="fdbs-title">Fixelead</div>
        </div>
      </div>
      <div class="fdbs-toolbar">
        <div id="fdbs-preset-host"></div>
        <button class="fdbs-btn" id="fdbs-toggle-2d" title="Toggle 2D Tri-Planar 7T Ex Vivo MRI">7T slices</button>
        <button class="fdbs-btn fdbs-btn-qc" id="fdbs-open-qc" title="Open Fixelead Registration QC">Registration QC</button>
        <button class="fdbs-btn" id="fdbs-open-conn" title="Which pathways and cortical areas the VTA reaches" aria-pressed="false">Connectome</button>
        <button class="fdbs-btn" id="fdbs-open-refs" title="Papers, atlases and software behind Fixelead">References</button>
        <button class="fdbs-btn active" id="fdbs-toggle-fx" title="Show or hide moving signals along the tracts">Signal effects</button>
        <div class="fdbs-export-wrap" id="fdbs-export-wrap">
          <button class="fdbs-btn fdbs-caret" id="fdbs-export-trigger" title="Export Atlas SVG, Scene PNG, QC SVG, CSV, JSON, Full PDF, or ZIP">Export</button>
          <div class="fdbs-export-menu" id="fdbs-export-menu">
            <button class="fdbs-export-item" id="fdbs-export-svg"><span>Atlas SVG</span><span class="fdbs-export-tag">Vector</span></button>
            <button class="fdbs-export-item" id="fdbs-export-png"><span>Scene PNG</span><span class="fdbs-export-tag">Image</span></button>
            <button class="fdbs-export-item" id="fdbs-export-qc-svg"><span>QC SVG</span><span class="fdbs-export-tag">Vector</span></button>
            <button class="fdbs-export-item" id="fdbs-export-csv"><span>Data + QC CSV</span><span class="fdbs-export-tag">Table</span></button>
            <button class="fdbs-export-item" id="fdbs-export-json"><span>Data + QC JSON</span><span class="fdbs-export-tag">Raw</span></button>
            <button class="fdbs-export-item" id="fdbs-export-pdf"><span>Full PDF</span><span class="fdbs-export-tag">Report</span></button>
            <button class="fdbs-export-item" id="fdbs-export-zip"><span>ZIP of all files</span><span class="fdbs-export-tag">Bundle</span></button>
            <div class="fdbs-export-sep"></div>
            <button class="fdbs-export-item" id="fdbs-save-session"><span>Save session</span><span class="fdbs-export-tag">.json</span></button>
            <button class="fdbs-export-item" id="fdbs-load-session"><span>Load session</span><span class="fdbs-export-tag">Restore</span></button>
            <input type="file" id="fdbs-session-file" accept=".json,.fixelsession,.session,application/json" style="display:none;"/>
          </div>
        </div>
        <button class="fdbs-btn" id="fdbs-clear-app" title="Clear patient data, annotations & reset view">Clear</button>
        <button class="fdbs-btn" id="fdbs-theme" title="Switch between dark and light theme" aria-label="Switch between dark and light theme"><svg class="fdbs-i fdbs-i-sun" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg><svg class="fdbs-i fdbs-i-moon" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg></button>
      </div>
    </div>
    <div class="fdbs-main">
      <div class="fdbs-stage-col">
        <div class="fdbs-viewport" id="fdbs-viewport">
          <div class="fdbs-hud-dock" id="fdbs-hud-dock">
            <button class="fdbs-pill-trigger" id="fdbs-hud-trigger" title="Hover or click to show view and lead tools">
              View and tools
            </button>
            <div class="fdbs-hud-panel" id="fdbs-hud-panel">
              <button class="fdbs-hud-chip" data-cam="ant">Ant</button>
              <button class="fdbs-hud-chip" data-cam="post">Post</button>
              <button class="fdbs-hud-chip" data-cam="left">Left</button>
              <button class="fdbs-hud-chip" data-cam="right">Right</button>
              <button class="fdbs-hud-chip" data-cam="sup">Sup</button>
              <button class="fdbs-hud-chip" data-cam="focus">Focus lead</button>
              <span class="fdbs-hud-sep"></span>
              <button class="fdbs-hud-chip" id="fdbs-3d-ax">3D Ax</button>
              <button class="fdbs-hud-chip" id="fdbs-3d-cor">3D Cor</button>
              <button class="fdbs-hud-chip" id="fdbs-3d-sag">3D Sag</button>
              <span class="fdbs-hud-sep"></span>
              <button class="fdbs-hud-chip active" id="fdbs-brain-toggle" title="Toggle Translucent Whole-Brain Surface">Brain shell</button>
              <button class="fdbs-hud-chip" id="fdbs-annotate-mode" title="Click any nucleus or lead (or Alt+Click) to add an editable annotation">Annotate</button>
              <button class="fdbs-hud-chip" id="fdbs-drag-mode" title="Click a lead to show Tip & Entry trajectory handles">Adjust lead</button>
            </div>
          </div>

          <div class="fdbs-space-bar" id="fdbs-space-bar">
            <button class="fdbs-hud-chip active" data-space="atlas" title="Leads in standard atlas (MNI) space">Atlas</button>
            <button class="fdbs-hud-chip" data-space="native" title="Leads in the patient's own head, at true size">Native</button>
            <button class="fdbs-hud-chip" data-space="compare" title="Native on the left, atlas on the right, turning together">Side by side</button>
            <span class="fdbs-hud-sep"></span>
            <button class="fdbs-hud-chip" id="fdbs-contacts-view" title="Zoom in on the lead contacts and fade what is in front of them">Contacts</button>
          </div>
          <div class="fdbs-native-dock" id="fdbs-native-dock">
            <button class="fdbs-pill-trigger" id="fdbs-native-trigger" title="Hover or click to show the native space layers">Native space</button>
            <div class="fdbs-native-panel">
              <div class="fdbs-native-head"><span>Native space</span><button class="fdbs-btn fdbs-btn-sm" id="fdbs-native-pin">Pin</button></div>
              <div class="fdbs-native-body" id="fdbs-native-panel"></div>
            </div>
          </div>
          <span class="fdbs-space-tag" id="fdbs-tag-native">Native</span>
          <span class="fdbs-space-tag" id="fdbs-tag-atlas">Atlas (MNI)</span>

          <div class="fdbs-ann-layer" id="fdbs-ann-layer">
            <svg class="fdbs-ann-svg" id="fdbs-ann-svg"></svg>
          </div>

          <div class="fdbs-gizmo-bar" id="fdbs-gizmo-bar">
            <span id="fdbs-gizmo-label">Lead</span>
            <span class="fdbs-note"><i class="fdbs-dot" style="background:#FA4616"></i>Drag tip or shaft to move <i class="fdbs-dot" style="background:#38bdf8"></i>Drag top sphere to tilt</span>
            <span class="fdbs-hud-sep"></span>
            <button class="fdbs-hud-chip" id="fdbs-spin-ccw" title="Spin directional contacts -15°">−15°</button>
            <button class="fdbs-hud-chip" id="fdbs-spin-cw" title="Spin directional contacts +15°">+15°</button>
            <button class="fdbs-hud-chip" id="fdbs-gz-done" title="Shortcut: Esc">Done</button>
          </div>

          <div class="fdbs-hud-stats" id="fdbs-stats">Starting 3D view</div>
          <div class="fdbs-tooltip" id="fdbs-tooltip"></div>
          <div class="fdbs-tooltip" id="fdbs-contact-ctx" style="pointer-events:auto;z-index:65;min-width:250px;max-width:340px;"></div>

          <aside class="fdbs-connectome" id="fdbs-connectome" aria-label="Connectome" hidden></aside>

          <div class="fdbs-drawer-wrap" id="fdbs-drawer-wrap">
            <button class="fdbs-drawer-launcher" id="fdbs-drawer-launcher" title="Hover or click to open Controls">
              Controls
            </button>
            <div class="fdbs-sidebar" id="fdbs-sidebar">
              <div class="fdbs-drawer-head">
                <span>Inspector</span>
                <button class="fdbs-btn fdbs-btn-sm" id="fdbs-pin-drawer">Pin</button>
              </div>
              <div class="fdbs-tabs">
                <button class="fdbs-tab active" data-tab="patient">Patient</button>
                <button class="fdbs-tab" data-tab="localization">Leads</button>
                <button class="fdbs-tab" data-tab="orientation">Orient</button>
                <button class="fdbs-tab" data-tab="vta">VTA</button>
                <button class="fdbs-tab" data-tab="overlap">Overlap</button>
                <button class="fdbs-tab" data-tab="connectomics">Tracts</button>
                <button class="fdbs-tab" data-tab="atlas">Atlas</button>
              </div>
              <div class="fdbs-tab-body" id="fdbs-tab-body"></div>
            </div>
          </div>
        </div>

        <div class="fdbs-slices-strip hidden" id="fdbs-slices-strip">
          <div class="fdbs-slice-card"><canvas id="fdbs-c-ax"></canvas><div class="fdbs-slice-label" id="fdbs-l-ax">Axial z</div></div>
          <div class="fdbs-slice-card"><canvas id="fdbs-c-cor"></canvas><div class="fdbs-slice-label" id="fdbs-l-cor">Coronal y</div></div>
          <div class="fdbs-slice-card"><canvas id="fdbs-c-sag"></canvas><div class="fdbs-slice-label" id="fdbs-l-sag">Sagittal x</div></div>
        </div>
      </div>
    </div>
  `;
  el.appendChild(root);

  const viewport = root.querySelector("#fdbs-viewport");
  const tooltip = root.querySelector("#fdbs-tooltip");
  const contactCtx = root.querySelector("#fdbs-contact-ctx");
  let activeContactCtxData = null;
  const closeContactCtx = () => { contactCtx.style.display = "none"; activeContactCtxData = null; };
  contactCtx.addEventListener("pointerdown", (e) => e.stopPropagation());
  contactCtx.addEventListener("click", (e) => {
    e.stopPropagation();
    if (e.target.closest("[data-ctx-close]")) { closeContactCtx(); return; }
    if (!activeContactCtxData) return;
    const { lead, contactId, cPos, nearRois } = activeContactCtxData;
    selectedContactId = contactId;
    if (e.target.closest("[data-pin-summary]")) {
      toggleContactDistanceSummaryAnnotation(lead, contactId, cPos, nearRois);
      closeContactCtx();
      return;
    }
    const rowBtn = e.target.closest("[data-nr-idx]");
    if (!rowBtn) return;
    const idx = parseInt(rowBtn.dataset.nrIdx, 10);
    const nr = nearRois[idx];
    if (!nr) return;
    toggleContactDistanceAnnotation(lead, contactId, cPos, nr);
    closeContactCtx();
  });
  root.addEventListener("pointerdown", (e) => {
    if (contactCtx.style.display === "block" && !contactCtx.contains(e.target)) closeContactCtx();
  });

  function findClosestNonActivatedROIs(contactPos, topK = 3) {
    const activatedIds = new Set(lastOverlaps.map((o) => o.id));
    const cx = contactPos[0], cy = contactPos[1], cz = contactPos[2];
    const best = [];
    for (const entry of structEntries) {
      const s = entry.meta;
      if (activatedIds.has(s.id)) continue;
      // Fast AABB lower-bound pruning
      if (s.bbox && best.length >= topK) {
        const bx = Math.max(s.bbox[0][0] - cx, 0, cx - s.bbox[1][0]);
        const by = Math.max(s.bbox[0][1] - cy, 0, cy - s.bbox[1][1]);
        const bz = Math.max(s.bbox[0][2] - cz, 0, cz - s.bbox[1][2]);
        if (bx * bx + by * by + bz * bz >= best[best.length - 1].d2) continue;
      }
      const posAttr = entry.mesh && entry.mesh.geometry && entry.mesh.geometry.attributes && entry.mesh.geometry.attributes.position;
      const arr = posAttr ? posAttr.array : entry.pts;
      if (!arr || arr.length < 3) continue;
      let minD2 = Infinity, px = s.centroid[0], py = s.centroid[1], pz = s.centroid[2];
      const step = arr.length > 9000 ? 6 : 3;
      for (let i = 0; i < arr.length; i += step) {
        const dx = arr[i] - cx, dy = arr[i + 1] - cy, dz = arr[i + 2] - cz;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < minD2) { minD2 = d2; px = arr[i]; py = arr[i + 1]; pz = arr[i + 2]; }
      }
      if (best.length < topK || minD2 < best[best.length - 1].d2) {
        best.push({
          id: s.id, code: s.code, name: s.name, hemi: s.hemi, color: s.color || "#38bdf8",
          d2: minD2, distMm: Math.sqrt(minD2), closestPt: [px, py, pz], entry,
        });
        best.sort((a, b) => a.d2 - b.d2);
        if (best.length > topK) best.length = topK;
      }
    }
    return best;
  }
  const statsEl = root.querySelector("#fdbs-stats");
  const tabBody = root.querySelector("#fdbs-tab-body");
  const drawerWrap = root.querySelector("#fdbs-drawer-wrap");
  const pinBtn = root.querySelector("#fdbs-pin-drawer");
  const hudDock = root.querySelector("#fdbs-hud-dock");

  // ---- Reusable Glassy Dropdown (matches Export menu style everywhere) ----
  const allGlassyMenus = new Set();
  function closeAllGlassyMenus(exceptWrap = null) {
    for (const w of allGlassyMenus) {
      if (w !== exceptWrap) w.classList.remove("open");
    }
  }
  document.addEventListener("click", () => closeAllGlassyMenus());

  function createGlassySelect({ options, value, width = "auto", alignLeft = false, openUp = false, onChange }) {
    const wrap = document.createElement("div");
    wrap.className = "fdbs-export-wrap";
    if (width !== "auto") wrap.style.width = width;

    const curOpt = options.find((o) => o.value === value) || options[0];
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "fdbs-btn fdbs-gs-trigger fdbs-caret";
    btn.style.width = width !== "auto" ? "100%" : "auto";
    btn.innerHTML = `<span class="fdbs-gs-label">${curOpt ? curOpt.label : ""}</span>`;

    const menu = document.createElement("div");
    menu.className = "fdbs-export-menu";
    if (alignLeft) { menu.style.left = "0"; menu.style.right = "auto"; }
    if (openUp) { menu.style.top = "auto"; menu.style.bottom = "calc(100% + 6px)"; }

    let currentValue = curOpt ? curOpt.value : "";

    const renderItems = () => {
      menu.innerHTML = "";
      for (const opt of options) {
        const item = document.createElement("button");
        item.type = "button";
        item.className = `fdbs-export-item ${opt.value === currentValue ? "selected" : ""}`;
        item.innerHTML = `<span>${opt.label}</span>${opt.value === currentValue ? '<svg class="fdbs-i " viewBox="0 0 24 24" aria-hidden="true"><path d="M20 6 9 17l-5-5"/></svg>' : ""}`;
        item.addEventListener("click", (e) => {
          e.stopPropagation();
          currentValue = opt.value;
          btn.querySelector(".fdbs-gs-label").textContent = opt.label;
          wrap.classList.remove("open");
          renderItems();
          onChange(opt.value);
        });
        menu.appendChild(item);
      }
    };
    renderItems();

    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const willOpen = !wrap.classList.contains("open");
      closeAllGlassyMenus(wrap);
      wrap.classList.toggle("open", willOpen);
    });

    wrap.appendChild(btn);
    wrap.appendChild(menu);
    allGlassyMenus.add(wrap);

    return {
      el: wrap,
      get value() { return currentValue; },
      set value(v) {
        const found = options.find((o) => o.value === v);
        if (!found) return;
        currentValue = found.value;
        btn.querySelector(".fdbs-gs-label").textContent = found.label;
        renderItems();
      },
    };
  }

  let selectedPresetName = model.get("selected_preset") || "PD — STN (Bilateral)";
  const presetSel = createGlassySelect({
    options: Object.keys(CLINICAL_PRESETS).map((name) => ({ value: name, label: name })),
    value: selectedPresetName,
    alignLeft: true,
    onChange: (val) => applyClinicalPreset(val),
  });
  root.querySelector("#fdbs-preset-host").appendChild(presetSel.el);

  // ---- Three.js Scene (preserveDrawingBuffer: true for crisp PDF screenshots!) ----
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 1, 0.5, 600);
  camera.up.set(0, 0, 1);
  camera.position.set(0, -52, 12);

  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    alpha: true,
    preserveDrawingBuffer: true,
    powerPreference: "high-performance",
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  viewport.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.target.set(0, -13, -6);

  // ---- Intuitive Neurosurgical 2-Handle Stereotactic Lead Manipulator ----
  // Distal Tip Handle (orange): drag freely in 3D to shift lead tip/whole lead
  // Proximal Entry Handle (blue): drag freely in 3D to tilt/pivot trajectory around locked tip
  const gizmoGroup = new THREE.Group();
  scene.add(gizmoGroup);
  const gizmoBar = root.querySelector("#fdbs-gizmo-bar");
  const gizmoLabel = root.querySelector("#fdbs-gizmo-label");
  let handleMeshes = [];

  function rebuildStereotacticHandles() {
    while (gizmoGroup.children.length > 0) {
      const ch = gizmoGroup.children.pop();
      if (ch.geometry) ch.geometry.dispose();
      if (ch.material) ch.material.dispose();
    }
    handleMeshes = [];
    if (gizmoLeadIdx < 0 || !leads[gizmoLeadIdx] || !leads[gizmoLeadIdx].enabled) return;

    const lead = leads[gizmoLeadIdx];
    const { dir } = leadBasis(lead.ringDeg, lead.arcDeg, lead.rotDeg || 0);
    const tipP = new THREE.Vector3(...lead.tip);
    const entryP = tipP.clone().addScaledVector(dir, 28);

    // 1. Distal Target Tip Handle (glowing UF Orange sphere + halo ring)
    const tipGeo = new THREE.SphereGeometry(1.45, 22, 16);
    const tipMat = new THREE.MeshPhongMaterial({
      color: 0xfa4616, emissive: 0xfa4616, emissiveIntensity: 0.65,
      transparent: true, opacity: 0.82, shininess: 110,
    });
    const tipHandle = new THREE.Mesh(tipGeo, tipMat);
    tipHandle.position.copy(tipP);
    tipHandle.userData = { kind: "handle-tip", leadIdx: gizmoLeadIdx };
    gizmoGroup.add(tipHandle);
    handleMeshes.push(tipHandle);

    // 2. Proximal Entry Trajectory Handle (glowing UF Blue/Sky sphere — tilts around tip!)
    const entGeo = new THREE.SphereGeometry(1.6, 22, 16);
    const entMat = new THREE.MeshPhongMaterial({
      color: 0x38bdf8, emissive: 0x0021a5, emissiveIntensity: 0.75,
      transparent: true, opacity: 0.88, shininess: 110,
    });
    const entHandle = new THREE.Mesh(entGeo, entMat);
    entHandle.position.copy(entryP);
    entHandle.userData = { kind: "handle-entry", leadIdx: gizmoLeadIdx };
    gizmoGroup.add(entHandle);
    handleMeshes.push(entHandle);
  }

  function attachGizmoToLead(lIdx) {
    if (lIdx < 0 || !leads[lIdx] || !leads[lIdx].enabled) {
      detachGizmo();
      return;
    }
    gizmoLeadIdx = lIdx;
    activeLeadIdx = lIdx;
    dragLeadMode = true;
    rebuildStereotacticHandles();
    gizmoBar.classList.add("active");
    gizmoLabel.textContent = `${leads[lIdx].label}`;
    root.querySelector("#fdbs-drag-mode").classList.add("active");
  }

  function detachGizmo() {
    gizmoLeadIdx = -1;
    dragLeadMode = false;
    rebuildStereotacticHandles();
    gizmoBar.classList.remove("active");
    root.querySelector("#fdbs-drag-mode").classList.remove("active");
  }

  // ---- Interactive 3D Glassy Annotations Engine ----
  const annLayer = root.querySelector("#fdbs-ann-layer");
  const annSvg = root.querySelector("#fdbs-ann-svg");
  const annNodes = new Map(); // id -> { card, line, dot }

  function addAnnotation({ pos3D, pos3DEnd = null, color, text, ox = 56, oy = -48, fontSize = 13, meta = null }) {
    const id = `ann_${annIdSeq++}`;
    const ann = { id, pos3D: [...pos3D], pos3DEnd: pos3DEnd ? [...pos3DEnd] : null, ox, oy, color: color || "#FA4616", text, fontSize, meta };
    annotations.push(ann);

    const card = document.createElement("div");
    card.className = "fdbs-ann-card";
    card.style.border = `1px solid ${ann.color}`;
    card.innerHTML = `
      <div class="fdbs-ann-controls">
        <span style="display:inline-flex;align-items:center;gap:8px;">
          <span class="fdbs-dot" style="background:${ann.color};"></span> Drag or edit
        </span>
        <span style="display:inline-flex;gap:4px;">
          <button class="fdbs-ann-mini-btn" data-act="sm" title="Decrease font size">A−</button>
          <button class="fdbs-ann-mini-btn" data-act="lg" title="Increase font size">A+</button>
          <button class="fdbs-ann-mini-btn" data-act="del" title="Remove annotation">×</button>
        </span>
      </div>
      <div class="fdbs-ann-text" contenteditable="true" spellcheck="false" style="font-size:${ann.fontSize}px;">${ann.text}</div>
    `;
    annLayer.appendChild(card);

    const line = document.createElementNS("http://www.w3.org/2000/svg", "path");
    line.setAttribute("fill", "none");
    line.setAttribute("stroke", ann.color);
    line.setAttribute("stroke-width", "1.9");
    line.setAttribute("stroke-linecap", "round");
    line.setAttribute("opacity", "0.92");
    annSvg.appendChild(line);

    const ring = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    ring.setAttribute("r", "7");
    ring.setAttribute("fill", "none");
    ring.setAttribute("stroke", ann.color);
    ring.setAttribute("stroke-width", "1.4");
    ring.setAttribute("opacity", "0.55");
    annSvg.appendChild(ring);

    const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    dot.setAttribute("r", "3.8");
    dot.setAttribute("fill", ann.color);
    dot.setAttribute("stroke", "#ffffff");
    dot.setAttribute("stroke-width", "1.4");
    annSvg.appendChild(dot);

    let distLine = null, dotEnd = null, ringEnd = null;
    if (ann.pos3DEnd) {
      distLine = document.createElementNS("http://www.w3.org/2000/svg", "line");
      distLine.setAttribute("stroke", ann.color);
      distLine.setAttribute("stroke-width", "2.2");
      distLine.setAttribute("stroke-dasharray", "5 3");
      distLine.setAttribute("stroke-linecap", "round");
      distLine.setAttribute("opacity", "0.96");
      annSvg.appendChild(distLine);
      ringEnd = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      ringEnd.setAttribute("r", "6.5");
      ringEnd.setAttribute("fill", "none");
      ringEnd.setAttribute("stroke", ann.color);
      ringEnd.setAttribute("stroke-width", "1.4");
      ringEnd.setAttribute("opacity", "0.65");
      annSvg.appendChild(ringEnd);
      dotEnd = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      dotEnd.setAttribute("r", "3.6");
      dotEnd.setAttribute("fill", "#ffffff");
      dotEnd.setAttribute("stroke", ann.color);
      dotEnd.setAttribute("stroke-width", "1.8");
      annSvg.appendChild(dotEnd);
    }
    annNodes.set(id, { card, line, dot, ring, distLine, dotEnd, ringEnd });

    const txtEl = card.querySelector(".fdbs-ann-text");
    txtEl.addEventListener("input", () => { ann.text = txtEl.textContent || ""; });

    let pointerDown = false, dragging = false, startX = 0, startY = 0, baseOx = 0, baseOy = 0;
    card.addEventListener("pointerdown", (e) => {
      if (e.target.closest("button")) return;
      e.stopPropagation();
      pointerDown = true;
      dragging = false;
      startX = e.clientX; startY = e.clientY;
      baseOx = ann.ox; baseOy = ann.oy;
      if (e.target !== txtEl) {
        dragging = true;
        card.setPointerCapture(e.pointerId);
      }
    });
    card.addEventListener("pointermove", (e) => {
      if (!pointerDown) return;
      const dx = e.clientX - startX;
      const dy = e.clientY - startY;
      if (!dragging && Math.hypot(dx, dy) > 4) {
        dragging = true;
        if (document.activeElement === txtEl) txtEl.blur();
        try { card.setPointerCapture(e.pointerId); } catch (_) {}
      }
      if (!dragging) return;
      ann.ox = baseOx + dx;
      ann.oy = baseOy + dy;
      updateAnnotationsScreen();
    });
    card.addEventListener("pointerup", () => { pointerDown = false; dragging = false; });
    card.addEventListener("pointercancel", () => { pointerDown = false; dragging = false; });

    card.querySelector('[data-act="sm"]').addEventListener("click", (e) => {
      e.stopPropagation();
      ann.fontSize = Math.max(10, ann.fontSize - 2);
      txtEl.style.fontSize = `${ann.fontSize}px`;
    });
    card.querySelector('[data-act="lg"]').addEventListener("click", (e) => {
      e.stopPropagation();
      ann.fontSize = Math.min(26, ann.fontSize + 2);
      txtEl.style.fontSize = `${ann.fontSize}px`;
    });
    card.querySelector('[data-act="del"]').addEventListener("click", (e) => {
      e.stopPropagation();
      removeAnnotation(id);
    });
  }

  function removeAnnotation(id) {
    const node = annNodes.get(id);
    if (node) {
      node.card.remove();
      node.line.remove();
      node.dot.remove();
      if (node.ring) node.ring.remove();
      if (node.distLine) node.distLine.remove();
      if (node.dotEnd) node.dotEnd.remove();
      if (node.ringEnd) node.ringEnd.remove();
      annNodes.delete(id);
    }
    annotations = annotations.filter((a) => a.id !== id);
    if (activeTab === "localization") renderSidebar();
  }

  function findContactAnnotation(leadId, contactId, kind, roiId = null) {
    return annotations.find((a) =>
      a.meta &&
      a.meta.kind === kind &&
      a.meta.leadId === leadId &&
      a.meta.contactId === contactId &&
      (roiId === null || a.meta.roiId === roiId)
    );
  }

  function toggleContactDistanceAnnotation(lead, contactId, cPos, nr) {
    const existing = findContactAnnotation(lead.id, contactId, "contact_dist", nr.id);
    if (existing) {
      removeAnnotation(existing.id);
      return false;
    }
    if (nr.entry) {
      visibleStructCodes.add(structKey(nr.entry.meta));
      nr.entry.mesh.visible = true;
    }
    const offsetIdx = annotations.filter((a) => a.meta?.leadId === lead.id).length;
    addAnnotation({
      pos3D: cPos,
      pos3DEnd: nr.closestPt,
      color: nr.color,
      ox: 58 + (offsetIdx % 3) * 18,
      oy: -52 - (offsetIdx % 3) * 26,
      text: `${lead.label} ${contactId} ↔ ${nr.name} (${nr.hemi}): ${nr.distMm.toFixed(2)} mm`,
      meta: { kind: "contact_dist", leadId: lead.id, contactId, roiId: nr.id, roiCode: nr.code },
    });
    updateAnnotationsScreen();
    if (activeTab === "localization") renderSidebar();
    return true;
  }

  function toggleContactDistanceSummaryAnnotation(lead, contactId, cPos, nearRois) {
    const existing = findContactAnnotation(lead.id, contactId, "contact_dist_summary", null);
    if (existing) {
      removeAnnotation(existing.id);
      return false;
    }
    const top = (nearRois || findClosestNonActivatedROIs(cPos, 3)).slice(0, 3);
    const shortLead = lead.id === "left" ? "L" : "R";
    const summaryText = top.length
      ? `${shortLead} · ${contactId} Distances — ` + top.map((nr) => `${nr.code}(${nr.hemi}): ${nr.distMm.toFixed(2)} mm`).join(" | ")
      : `${shortLead} · ${contactId}: No nearby non-activated ROIs`;
    const offsetIdx = annotations.filter((a) => a.meta?.leadId === lead.id).length;
    addAnnotation({
      pos3D: cPos,
      color: lead.color,
      ox: 58 + (offsetIdx % 3) * 18,
      oy: -52 - (offsetIdx % 3) * 26,
      text: summaryText,
      meta: { kind: "contact_dist_summary", leadId: lead.id, contactId },
    });
    updateAnnotationsScreen();
    if (activeTab === "localization") renderSidebar();
    return true;
  }

  function clearAllAnnotations() {
    [...annotations.map((a) => a.id)].forEach(removeAnnotation);
  }

  const _annV = new THREE.Vector3();
  const _annV2 = new THREE.Vector3();
  function updateAnnotationsScreen() {
    if (annotations.length === 0) return;
    const w = viewport.clientWidth || 800;
    const h = viewport.clientHeight || 520;
    for (const ann of annotations) {
      const node = annNodes.get(ann.id);
      if (!node) continue;
      _annV.set(ann.pos3D[0], ann.pos3D[1], ann.pos3D[2]).project(camera);
      const visible = _annV.z >= -1 && _annV.z <= 1;
      node.card.style.display = visible ? "block" : "none";
      node.line.style.display = visible ? "block" : "none";
      node.dot.style.display = visible ? "block" : "none";
      if (node.ring) node.ring.style.display = visible ? "block" : "none";
      if (node.distLine) node.distLine.style.display = visible ? "block" : "none";
      if (node.dotEnd) node.dotEnd.style.display = visible ? "block" : "none";
      if (node.ringEnd) node.ringEnd.style.display = visible ? "block" : "none";
      if (!visible) continue;
      const ax = (_annV.x * 0.5 + 0.5) * w;
      const ay = (-_annV.y * 0.5 + 0.5) * h;
      let lx = ax, ly = ay;
      if (ann.pos3DEnd && node.distLine) {
        _annV2.set(ann.pos3DEnd[0], ann.pos3DEnd[1], ann.pos3DEnd[2]).project(camera);
        const bx = (_annV2.x * 0.5 + 0.5) * w;
        const by = (-_annV2.y * 0.5 + 0.5) * h;
        node.distLine.setAttribute("x1", ax.toFixed(1));
        node.distLine.setAttribute("y1", ay.toFixed(1));
        node.distLine.setAttribute("x2", bx.toFixed(1));
        node.distLine.setAttribute("y2", by.toFixed(1));
        if (node.dotEnd) { node.dotEnd.setAttribute("cx", bx.toFixed(1)); node.dotEnd.setAttribute("cy", by.toFixed(1)); }
        if (node.ringEnd) { node.ringEnd.setAttribute("cx", bx.toFixed(1)); node.ringEnd.setAttribute("cy", by.toFixed(1)); }
        lx = (ax + bx) * 0.5;
        ly = (ay + by) * 0.5;
      }
      const cardW = node.card.offsetWidth || 170;
      const cardH = node.card.offsetHeight || 44;
      const cx = Math.max(8, Math.min(w - cardW - 8, lx + ann.ox));
      const cy = Math.max(76, Math.min(h - cardH - 8, ly + ann.oy));
      node.card.style.left = `${cx}px`;
      node.card.style.top = `${cy}px`;
      node.dot.setAttribute("cx", ax.toFixed(1));
      node.dot.setAttribute("cy", ay.toFixed(1));
      if (node.ring) {
        node.ring.setAttribute("cx", ax.toFixed(1));
        node.ring.setAttribute("cy", ay.toFixed(1));
      }
      // Attach curved Bezier connector cleanly to nearest side of the annotation card
      const attachRight = lx > cx + cardW * 0.5;
      const ex = attachRight ? cx + cardW : cx;
      const ey = cy + cardH * 0.5;
      const midX = (lx + ex) * 0.5;
      node.line.setAttribute("d", `M ${lx.toFixed(1)} ${ly.toFixed(1)} C ${midX.toFixed(1)} ${ly.toFixed(1)}, ${midX.toFixed(1)} ${ey.toFixed(1)}, ${ex.toFixed(1)} ${ey.toFixed(1)}`);
    }
  }

  scene.add(new THREE.HemisphereLight(0xeef5ff, 0x162a58, 1.15));
  const keyLight = new THREE.DirectionalLight(0xffffff, 1.32);
  keyLight.position.set(45, -65, 78);
  scene.add(keyLight);
  const rimLight = new THREE.DirectionalLight(0xfa4616, 0.55);
  rimLight.position.set(-55, 50, -25);
  scene.add(rimLight);
  const fillLight = new THREE.DirectionalLight(0x60a5fa, 0.45);
  fillLight.position.set(0, 65, 25);
  scene.add(fillLight);

  const brainGroup = new THREE.Group();
  const atlasGroup = new THREE.Group();
  const tractsGroup = new THREE.Group();
  const leadsGroup = new THREE.Group();
  const slices3DGroup = new THREE.Group();
  const fxGroup = new THREE.Group();
  const ctArtifactGroup = new THREE.Group();
  scene.add(brainGroup, atlasGroup, tractsGroup, leadsGroup, slices3DGroup, fxGroup, ctArtifactGroup);

  // ---- Build Translucent Whole-Brain Surface ----
  let brainShellMesh = null;
  let brainShellMat = null;
  if (brainMeta && brainMeta.nVerts && brainU8.byteLength > 0) {
    const bVerts = new Float32Array(brainU8.buffer, brainU8.byteOffset + brainMeta.vOff, brainMeta.nVerts * 3);
    const bNorms = new Float32Array(brainU8.buffer, brainU8.byteOffset + brainMeta.nOff, brainMeta.nVerts * 3);
    const bFaces = new Uint32Array(brainU8.buffer, brainU8.byteOffset + brainMeta.fOff, brainMeta.nFaces * 3);
    const bGeo = new THREE.BufferGeometry();
    bGeo.setAttribute("position", new THREE.BufferAttribute(bVerts, 3));
    bGeo.setAttribute("normal", new THREE.BufferAttribute(bNorms, 3));
    bGeo.setIndex(new THREE.BufferAttribute(bFaces, 1));
    brainShellMat = new THREE.MeshPhongMaterial({
      color: new THREE.Color("#b8d4ff"),
      emissive: new THREE.Color("#0021A5"),
      emissiveIntensity: 0.14,
      specular: new THREE.Color("#ffffff"),
      shininess: 85,
      transparent: true,
      opacity: brainOpacity,
      depthWrite: false,
      side: THREE.FrontSide,
    });
    brainShellMesh = new THREE.Mesh(bGeo, brainShellMat);
    brainShellMesh.renderOrder = 2;
    brainShellMesh.visible = brainOpacity > 0.005;
    brainGroup.add(brainShellMesh);
  }

  // ---- Build Atlas Meshes ----
  const structKey = (s) => (s.atlas && s.atlas !== "focus_2026" ? (s.key || `${s.atlas}:${s.code}`) : s.code);
  const structEntries = [];
  const meshList = [];

  // Helper: test whether a structure entry contains or directly touches any contact of any enabled lead
  function getAllEnabledContactPts() {
    const pts = [];
    for (const lead of leads) {
      if (!lead.enabled) continue;
      const { list } = getLeadContacts(lead);
      const rPad = Math.max(2.2, lead.vtaRadiusMm || 2.5);
      for (const c of list) pts.push({ x: c.center[0], y: c.center[1], z: c.center[2], r: rPad });
    }
    return pts;
  }

  function structureContainsContacts(entry, contactPts) {
    if (!contactPts.length) return false;
    const bb = entry.meta.bbox;
    const pts = entry.pts;
    for (const cp of contactPts) {
      const r = cp.r;
      if (bb) {
        if (cp.x < bb[0][0] - r || cp.x > bb[1][0] + r ||
            cp.y < bb[0][1] - r || cp.y > bb[1][1] + r ||
            cp.z < bb[0][2] - r || cp.z > bb[1][2] + r) continue;
      }
      const r2 = r * r;
      for (let i = 0; i < pts.length; i += 3) {
        const dx = pts[i] - cp.x, dy = pts[i + 1] - cp.y, dz = pts[i + 2] - cp.z;
        if (dx * dx + dy * dy + dz * dz <= r2) return true;
      }
    }
    return false;
  }

  const atlasOf = (m) => m.atlas || "focus_2026";
  const overlapKey = (m) => `${atlasOf(m)}|${m.id}`;
  /** Whether the overlap view keeps this item: right atlas, right side, and the one picked if any. */
  const overlapKeeps = (m) => visibleHemi[m.hemi] && !overlapView.hidden.has(atlasOf(m)) && (!overlapView.solo || overlapView.solo === overlapKey(m));
  function applyStructVis() {
    for (const e of structEntries) {
      e.mesh.visible = overlapView.on
        ? Boolean(overlapView.rois && e.overlap && overlapKeeps(e.meta))
        : Boolean(visibleStructCodes.has(structKey(e.meta)) && visibleHemi[e.meta.hemi]);
    }
    if (viewMode !== "atlas") refreshNativeAtlas();
  }

  function filterVisibleToLeadContacts(onlySlug = null) {
    const cPts = getAllEnabledContactPts();
    if (!onlySlug) visibleStructCodes.clear();
    let hitCount = 0;
    for (const en of structEntries) {
      if (onlySlug && en.meta.atlas !== onlySlug) continue;
      const k = structKey(en.meta);
      const hit = structureContainsContacts(en, cPts);
      if (hit) {
        visibleStructCodes.add(k);
        hitCount++;
      } else {
        visibleStructCodes.delete(k);
      }
    }
    applyStructVis();
    return hitCount;
  }

  function addStructuresFromPack(structs, binU8, makeVisible = false) {
    const added = [];
    for (const s of structs) {
      const verts = new Float32Array(binU8.buffer, binU8.byteOffset + s.vOff, s.nVerts * 3);
      const norms = new Float32Array(binU8.buffer, binU8.byteOffset + s.nOff, s.nVerts * 3);
      const faces = new Uint32Array(binU8.buffer, binU8.byteOffset + s.fOff, s.nFaces * 3);
      const pts = new Float32Array(binU8.buffer, binU8.byteOffset + s.pOff, s.nPts * 3);

      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(verts, 3));
      geo.setAttribute("normal", new THREE.BufferAttribute(norms, 3));
      geo.setIndex(new THREE.BufferAttribute(faces, 1));

      const mat = new THREE.MeshPhongMaterial({
        color: new THREE.Color(s.color),
        transparent: true,
        opacity: atlasOpacity,
        shininess: 70,
        specular: new THREE.Color(0x64748b),
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.userData = { kind: "atlas", struct: s };
      const k = structKey(s);
      if (makeVisible) visibleStructCodes.add(k);
      mesh.visible = !overlapView.on && visibleStructCodes.has(k) && visibleHemi[s.hemi]; // the overlap view decides once overlaps are known
      atlasGroup.add(mesh);
      meshList.push(mesh);
      const entry = { meta: s, mesh, mat, pts };
      structEntries.push(entry);
      added.push(entry);
    }
    return added;
  }
  addStructuresFromPack(meshesMeta, meshesU8, false);

  // ---- Build Connectome Streamlines ----
  const tractEntries = [];
  function addTractsFromPack(tractsList, binU8, atlasSlug = "focus_2026") {
    for (const t of tractsList) {
      t.atlas = t.atlas || atlasSlug;
      const nLines = t.nLines;
      const nPts = t.nPts;
      const raw = new Float32Array(binU8.buffer, binU8.byteOffset + t.offset, nLines * nPts * 3);

      const nSegs = nLines * (nPts - 1);
      const segPos = new Float32Array(nSegs * 2 * 3);
      const segCol = new Float32Array(nSegs * 2 * 3);
      const baseColor = new THREE.Color(t.color);

      let w = 0;
      for (let l = 0; l < nLines; l++) {
        const baseOff = l * nPts * 3;
        for (let p = 0; p < nPts - 1; p++) {
          const i0 = baseOff + p * 3;
          const i1 = i0 + 3;
          segPos[w] = raw[i0]; segPos[w + 1] = raw[i0 + 1]; segPos[w + 2] = raw[i0 + 2];
          segCol[w] = baseColor.r; segCol[w + 1] = baseColor.g; segCol[w + 2] = baseColor.b;
          w += 3;
          segPos[w] = raw[i1]; segPos[w + 1] = raw[i1 + 1]; segPos[w + 2] = raw[i1 + 2];
          segCol[w] = baseColor.r; segCol[w + 1] = baseColor.g; segCol[w + 2] = baseColor.b;
          w += 3;
        }
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(segPos, 3));
      const colAttr = new THREE.BufferAttribute(segCol, 3);
      geo.setAttribute("color", colAttr);

      const mat = new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: 0.8,
        depthWrite: false,
      });
      const lines = new THREE.LineSegments(geo, mat);
      lines.visible = false;
      tractsGroup.add(lines);
      tractEntries.push({
        meta: t,
        raw,
        lines,
        geo,
        colAttr,
        baseColor,
        activatedLineIndices: [],
        activatedCount: 0,
        activatedPct: 0,
      });
    }
  }
  addTractsFromPack(tractsMeta, tractsU8, "focus_2026");

  // ---- Dynamic On-Demand Lazy Loader for all ~78 Atlases ----
  async function loadAtlasPack(slug) {
    if (loadedAtlases.has(slug) || loadingAtlases.has(slug)) return;
    const catItem = atlasCatalog.find((a) => a.slug === slug);
    if (!catItem) return;
    loadingAtlases.add(slug);
    renderSidebar();
    try {
      const base = new URL("../cache/atlases/", import.meta.url).href;
      if (catItem.nStructures > 0) {
        const [metaResp, binResp] = await Promise.all([
          fetch(`${base}${slug}.json`),
          fetch(`${base}${slug}.bin`),
        ]);
        if (!metaResp.ok || !binResp.ok) throw new Error(`HTTP error loading ${slug}`);
        const metaJson = await metaResp.json();
        const binU8 = new Uint8Array(await binResp.arrayBuffer());
        const structs = metaJson.structures || [];
        meshesMeta.push(...structs);
        addStructuresFromPack(structs, binU8, !contactRoisOnlyOnLoad);
        if (contactRoisOnlyOnLoad) {
          const hits = filterVisibleToLeadContacts(slug);
          atlasFilterStatus = `<b>${catItem.name}</b>: showing <b>${hits}</b> / ${structs.length} ROIs containing lead contacts.`;
        } else {
          atlasFilterStatus = `<b>${catItem.name}</b>: loaded all ${structs.length} ROIs.`;
        }
      }
      if (catItem.nTracts > 0) {
        const [tMetaR, tBinR] = await Promise.all([
          fetch(`${base}${slug}_tracts.json`),
          fetch(`${base}${slug}_tracts.bin`),
        ]);
        if (tMetaR.ok && tBinR.ok) {
          const tJson = await tMetaR.json();
          const tBin = new Uint8Array(await tBinR.arrayBuffer());
          const tList = tJson.tracts || [];
          tractsMeta.push(...tList);
          addTractsFromPack(tList, tBin, slug);
          for (const t of tList) activeGroups.add(t.group);
        }
      }
      loadedAtlases.add(slug);
      computeLocalizationAndConnectomics(true);
    } catch (err) {
      console.error("Failed to lazy-load atlas:", slug, err);
    } finally {
      loadingAtlases.delete(slug);
      renderSidebar();
    }
  }

  function unloadAtlasPack(slug) {
    if (slug === "focus_2026" || !loadedAtlases.has(slug)) return;
    for (let i = structEntries.length - 1; i >= 0; i--) {
      if (structEntries[i].meta.atlas === slug) {
        const en = structEntries[i];
        atlasGroup.remove(en.mesh);
        en.mesh.geometry.dispose();
        en.mat.dispose();
        const mlIdx = meshList.indexOf(en.mesh);
        if (mlIdx >= 0) meshList.splice(mlIdx, 1);
        visibleStructCodes.delete(structKey(en.meta));
        structEntries.splice(i, 1);
      }
    }
    for (let i = meshesMeta.length - 1; i >= 0; i--) {
      if (meshesMeta[i].atlas === slug) meshesMeta.splice(i, 1);
    }
    for (let i = tractEntries.length - 1; i >= 0; i--) {
      if (tractEntries[i].meta.atlas === slug) {
        const te = tractEntries[i];
        tractsGroup.remove(te.lines);
        te.geo.dispose();
        te.lines.material.dispose();
        tractEntries.splice(i, 1);
      }
    }
    for (let i = tractsMeta.length - 1; i >= 0; i--) {
      if (tractsMeta[i].atlas === slug) tractsMeta.splice(i, 1);
    }
    for (const g of [...activeGroups]) {
      if (!tractsMeta.some((t) => t.group === g)) activeGroups.delete(g);
    }
    loadedAtlases.delete(slug);
    computeLocalizationAndConnectomics(true);
    renderSidebar();
  }

  // ---- Dynamic Neural Signal FX (Traveling Action-Potential Pulses + E-Field Ripples) ----
  const MAX_PULSES = 340;
  const pulsePos = new Float32Array(MAX_PULSES * 3);
  const pulseCol = new Float32Array(MAX_PULSES * 3);
  const pulseGeo = new THREE.BufferGeometry();
  pulseGeo.setAttribute("position", new THREE.BufferAttribute(pulsePos, 3));
  pulseGeo.setAttribute("color", new THREE.BufferAttribute(pulseCol, 3));
  const pulseMat = new THREE.PointsMaterial({
    size: 2.3,
    map: makeGlowSpriteTexture(),
    vertexColors: true,
    transparent: true,
    opacity: 0.95,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const pulsePoints = new THREE.Points(pulseGeo, pulseMat);
  fxGroup.add(pulsePoints);

  let pulseBindings = []; // { tractEntry, lineIdx, phase, speed, dir, color }
  let rippleMeshes = [];  // { mesh, baseR, phase }

  function rebuildPulseFX() {
    // 1. Rebuild traveling action-potential particles on recruited streamlines
    pulseBindings = [];
    const recruitedPool = [];
    for (const te of tractEntries) {
      if (!te.lines.visible || te.activatedLineIndices.length === 0) continue;
      for (const li of te.activatedLineIndices) {
        recruitedPool.push({ te, li });
      }
    }
    const count = Math.min(MAX_PULSES, recruitedPool.length * 2);
    for (let i = 0; i < count; i++) {
      const pick = recruitedPool[Math.floor((i / count) * recruitedPool.length)];
      pulseBindings.push({
        te: pick.te,
        lineIdx: pick.li,
        phase: Math.random(),
        speed: 0.28 + Math.random() * 0.34,
        dir: i % 2 === 0 ? 1 : -1,
        color: i % 3 === 0 ? new THREE.Color("#FA4616") : new THREE.Color("#60a5fa"),
      });
    }
    pulseGeo.setDrawRange(0, pulseBindings.length);

    // 2. Rebuild concentric E-field ripple shells around each VTA
    for (const rm of rippleMeshes) {
      fxGroup.remove(rm.mesh);
      rm.mesh.geometry.dispose();
      rm.mesh.material.dispose();
    }
    rippleMeshes = [];
    for (const vta of vtaShapes()) {
      const c = vta.center;
      const src = vta.worldPositions;
      const rel = new Float32Array(src.length);
      for (let i = 0; i < src.length; i += 3) {
        rel[i] = src[i] - c[0]; rel[i + 1] = src[i + 1] - c[1]; rel[i + 2] = src[i + 2] - c[2];
      }
      for (let k = 0; k < 2; k++) {
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(rel, 3));
        g.setIndex(new THREE.BufferAttribute(vta.result.mesh.indices, 1));
        const m = new THREE.MeshBasicMaterial({
          color: new THREE.Color(vta.lead.color),
          transparent: true,
          opacity: 0.25,
          wireframe: false,
          side: THREE.BackSide,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        });
        const mesh = new THREE.Mesh(g, m);
        mesh.position.set(c[0], c[1], c[2]);
        fxGroup.add(mesh);
        rippleMeshes.push({ mesh, baseR: 1, phase: k * 0.5 });
      }
    }
  }

  function updatePulseFX(dtSec) {
    fxGroup.visible = signalFxOn && !vtaFocused() && !contactsView;
    if (!fxGroup.visible) return;

    // Advance action-potential particles along recruited streamlines
    const pArr = pulseGeo.attributes.position.array;
    const cArr = pulseGeo.attributes.color.array;
    for (let i = 0; i < pulseBindings.length; i++) {
      const pb = pulseBindings[i];
      pb.phase = (pb.phase + dtSec * pb.speed) % 1.0;
      const u = pb.dir > 0 ? pb.phase : 1.0 - pb.phase;
      const nPts = pb.te.meta.nPts;
      const fIdx = u * (nPts - 1);
      const idx0 = Math.min(nPts - 2, Math.floor(fIdx));
      const frac = fIdx - idx0;
      const baseOff = pb.lineIdx * nPts * 3;
      const o0 = baseOff + idx0 * 3;
      const o1 = o0 + 3;
      const raw = pb.te.raw;
      pArr[i * 3] = raw[o0] + (raw[o1] - raw[o0]) * frac;
      pArr[i * 3 + 1] = raw[o0 + 1] + (raw[o1 + 1] - raw[o0 + 1]) * frac;
      pArr[i * 3 + 2] = raw[o0 + 2] + (raw[o1 + 2] - raw[o0 + 2]) * frac;

      const env = Math.sin(u * Math.PI);
      cArr[i * 3] = pb.color.r * (0.65 + 0.5 * env);
      cArr[i * 3 + 1] = pb.color.g * (0.65 + 0.5 * env);
      cArr[i * 3 + 2] = pb.color.b * (0.65 + 0.5 * env);
    }
    if (pulseBindings.length > 0) {
      pulseGeo.attributes.position.needsUpdate = true;
      pulseGeo.attributes.color.needsUpdate = true;
    }

    // Animate expanding E-field pulse shells
    for (const rm of rippleMeshes) {
      rm.phase = (rm.phase + dtSec * 0.55) % 1.0;
      const sc = rm.baseR * (0.35 + rm.phase * 0.92);
      rm.mesh.scale.set(sc, sc, sc);
      rm.mesh.material.opacity = (1.0 - rm.phase) * 0.34;
    }
  }

  // ---- 7T Ex Vivo MRI Slices ----
  const [mriNx, mriNy, mriNz] = mriMeta.shape || [0, 0, 0];
  const mriOrig = mriMeta.origin || [0, 0, 0];
  const mriSp = mriMeta.spacing || [0.4, 0.4, 0.4];

  function mriSample(ix, iy, iz) {
    if (ix < 0 || ix >= mriNx || iy < 0 || iy >= mriNy || iz < 0 || iz >= mriNz) return 0;
    const idx = (ix * mriNy + iy) * mriNz + iz;
    let raw = mriU8[idx];
    if (patient.sliceSource === "patient_mri" && patient.warpedMriU8) {
      raw = patient.warpedMriU8[idx];
    } else if (patient.sliceSource === "patient_ct" && patient.warpedCtU8) {
      raw = patient.warpedCtU8[idx];
    } else if (patient.sliceSource === "blend" && patient.warpedMriU8) {
      const postVal = patient.warpedCtU8 ? patient.warpedCtU8[idx] : 0;
      if (patient.postopModality === "ct") {
        raw = postVal > 205 ? 255 : Math.round(patient.warpedMriU8[idx] * 0.72 + mriU8[idx] * 0.28);
      } else {
        raw = Math.round(patient.warpedMriU8[idx] * 0.5 + postVal * 0.5);
      }
    }
    const v = ((raw / 255 - 0.5) * mriContrast.contrast + 0.5) * mriContrast.brightness * 255;
    return v < 0 ? 0 : v > 255 ? 255 : v | 0;
  }

  function updateCtArtifactCloud(ptsFloat32) {
    while (ctArtifactGroup.children.length > 0) {
      const ch = ctArtifactGroup.children.pop();
      if (ch.geometry) ch.geometry.dispose();
      if (ch.material) ch.material.dispose();
    }
    if (!ptsFloat32 || ptsFloat32.length === 0) return;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(ptsFloat32, 3));
    const mat = new THREE.PointsMaterial({
      color: patient.postopModality === "ct" ? 0xfacc15 : 0x22d3ee,
      size: 1.45,
      transparent: true,
      opacity: 0.88,
      depthWrite: false,
    });
    const cloud = new THREE.Points(geo, mat);
    cloud.visible = patient.showCtArtifact3D;
    ctArtifactGroup.add(cloud);
  }

  /** Registration readout. Real scans have no known answer, so only the offset left between the images is shown. */
  function registrationErr(tre) {
    if (tre?.meanMm == null) return "";
    return ` · <span style="color:${tre.meanMm < 0.5 ? "var(--ok)" : "var(--warn)"}">${tre.exactGroundTruth ? "err" : "residual shift"} ${tre.meanMm.toFixed(2)} mm</span>`;
  }

  function refreshPatientWarpedVolumes(refitLeads = false) {
    if (patient.mriVol && mriMeta.shape) {
      patient.warpedMriU8 = resampleToSubcortexGrid(patient.mriVol, patient.mniToNativeMriMat, mriMeta, patient.warpNudge, false, patient.warpField);
    }
    patient.postopWarpField = composeMniToPostopWarp(patient.mniToNativeMriMat, patient.warpField, patient.coregWarpField);
    if (patient.ctVol && mriMeta.shape) {
      const mniToPost = mat4Mul(patient.mriToCtMat, patient.mniToNativeMriMat);
      const isCT = patient.postopModality === "ct";
      const postWarp = patient.postopWarpField;
      patient.warpedCtU8 = resampleToSubcortexGrid(patient.ctVol, mniToPost, mriMeta, patient.warpNudge, isCT, postWarp);
      if (refitLeads) {
        const res = isCT
          ? reconstructLeadsFromCT(patient.ctVol, mniToPost, patient.warpNudge, patient.huThreshold, postWarp)
          : reconstructLeadsFromPostopMRI(patient.ctVol, patient.mriVol, mniToPost, patient.mniToNativeMriMat, patient.warpNudge, patient.mriVoidCutoff, postWarp);
        patient.leadRes = res;
        updateCtArtifactCloud(res.artifactPoints);
        if (res.left && leads[0]) {
          leads[0].enabled = true;
          leads[0].tip = res.left.tip;
          leads[0].ringDeg = res.left.ringDeg;
          leads[0].arcDeg = res.left.arcDeg;
        }
        if (res.right && leads[1]) {
          leads[1].enabled = true;
          leads[1].tip = res.right.tip;
          leads[1].ringDeg = res.right.ringDeg;
          leads[1].arcDeg = res.right.arcDeg;
        }
        const c = getActiveLeadCentroid(leads[0]);
        slicePos = { x: c[0], y: c[1], z: c[2] };
        if (contactRoisOnlyOnLoad) {
          const hits = filterVisibleToLeadContacts(null);
          atlasFilterStatus = `Auto-filtered to <b>${hits}</b> ROIs containing reconstructed lead contacts.`;
        }
      }
    }
    updateAll(true);
  }

  function mniToMriIdx(x, y, z) {
    return [
      Math.max(0, Math.min(mriNx - 1, Math.round((x - mriOrig[0]) / mriSp[0]))),
      Math.max(0, Math.min(mriNy - 1, Math.round((y - mriOrig[1]) / mriSp[1]))),
      Math.max(0, Math.min(mriNz - 1, Math.round((z - mriOrig[2]) / mriSp[2]))),
    ];
  }

  function makeSlicePlane(w, h) {
    const buf = new Uint8Array(w * h * 4);
    const tex = new THREE.DataTexture(buf, w, h, THREE.RGBAFormat);
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearFilter;
    tex.needsUpdate = true;
    const mat = new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide, transparent: true, opacity: 0.88 });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), mat);
    slices3DGroup.add(mesh);
    return { buf, tex, mesh, w, h };
  }

  const planeAx = mriNx ? makeSlicePlane(mriNx, mriNy) : null;
  const planeCor = mriNx ? makeSlicePlane(mriNx, mriNz) : null;
  const planeSag = mriNx ? makeSlicePlane(mriNy, mriNz) : null;

  if (planeAx) {
    const wx = (mriNx - 1) * mriSp[0], wy = (mriNy - 1) * mriSp[1], wz = (mriNz - 1) * mriSp[2];
    const cx = mriOrig[0] + wx / 2, cy = mriOrig[1] + wy / 2, cz = mriOrig[2] + wz / 2;
    planeAx.mesh.scale.set(wx, wy, 1); planeAx.mesh.position.set(cx, cy, slicePos.z);
    planeCor.mesh.scale.set(wx, wz, 1); planeCor.mesh.rotation.x = Math.PI / 2; planeCor.mesh.position.set(cx, slicePos.y, cz);
    planeSag.mesh.scale.set(wy, wz, 1); planeSag.mesh.rotation.set(Math.PI / 2, Math.PI / 2, 0, "ZYX"); planeSag.mesh.position.set(slicePos.x, cy, cz);
  }

  const cAx = root.querySelector("#fdbs-c-ax");
  const cCor = root.querySelector("#fdbs-c-cor");
  const cSag = root.querySelector("#fdbs-c-sag");
  const lAx = root.querySelector("#fdbs-l-ax");
  const lCor = root.querySelector("#fdbs-l-cor");
  const lSag = root.querySelector("#fdbs-l-sag");

  function updateMRISlices() {
    if (!mriNx) return;
    const [ix, iy, iz] = mniToMriIdx(slicePos.x, slicePos.y, slicePos.z);

    if (planeAx) {
      planeAx.mesh.visible = showSlices3D.axial;
      planeAx.mesh.position.z = mriOrig[2] + iz * mriSp[2];
      if (showSlices3D.axial || showSlices2D) {
        const b = planeAx.buf;
        for (let y = 0; y < mriNy; y++) {
          for (let x = 0; x < mriNx; x++) {
            const v = mriSample(x, y, iz);
            const o = (y * mriNx + x) * 4;
            b[o] = v; b[o + 1] = v; b[o + 2] = v; b[o + 3] = 255;
          }
        }
        planeAx.tex.needsUpdate = true;
      }
    }

    if (planeCor) {
      planeCor.mesh.visible = showSlices3D.coronal;
      planeCor.mesh.position.y = mriOrig[1] + iy * mriSp[1];
      if (showSlices3D.coronal || showSlices2D) {
        const b = planeCor.buf;
        for (let z = 0; z < mriNz; z++) {
          for (let x = 0; x < mriNx; x++) {
            const v = mriSample(x, iy, z);
            const o = (z * mriNx + x) * 4;
            b[o] = v; b[o + 1] = v; b[o + 2] = v; b[o + 3] = 255;
          }
        }
        planeCor.tex.needsUpdate = true;
      }
    }

    if (planeSag) {
      planeSag.mesh.visible = showSlices3D.sagittal;
      planeSag.mesh.position.x = mriOrig[0] + ix * mriSp[0];
      if (showSlices3D.sagittal || showSlices2D) {
        const b = planeSag.buf;
        for (let z = 0; z < mriNz; z++) {
          for (let y = 0; y < mriNy; y++) {
            const v = mriSample(ix, y, z);
            const o = (z * mriNy + y) * 4;
            b[o] = v; b[o + 1] = v; b[o + 2] = v; b[o + 3] = 255;
          }
        }
        planeSag.tex.needsUpdate = true;
      }
    }

    if (!showSlices2D) return;
    const shapes = vtaShapes();

    const draw2D = (canvas, w, h, srcBuf, crossU, crossV, planeType) => {
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
        canvas.style.aspectRatio = `${w} / ${h}`;
      }
      const ctx = canvas.getContext("2d");
      const imgData = ctx.createImageData(w, h);
      const dst = imgData.data;
      for (let row = 0; row < h; row++) {
        const srcRow = h - 1 - row;
        dst.set(srcBuf.subarray(srcRow * w * 4, (srcRow + 1) * w * 4), row * w * 4);
      }
      // Shift slice so the active lead location (crossU, crossV) is always dead-center in the 7T slice
      const shiftU = Math.round(w * 0.5 - crossU);
      const shiftV = Math.round(h * 0.5 - (h - 1 - crossV));
      canvas._sliceShift = { shiftU, shiftV, w, h };

      ctx.fillStyle = "#020611";
      ctx.fillRect(0, 0, w, h);
      ctx.putImageData(imgData, shiftU, shiftV);

      // Outline of each VTA where its surface crosses this slice
      const [aU, aV, aN] = planeType === "ax" ? [0, 1, 2] : planeType === "cor" ? [0, 2, 1] : [1, 2, 0];
      const level = [slicePos.x, slicePos.y, slicePos.z][aN];
      const toU = (x) => (x - mriOrig[aU]) / mriSp[aU] + shiftU;
      const toV = (y) => h - 1 - (y - mriOrig[aV]) / mriSp[aV] + shiftV;
      for (const vta of shapes) {
        if (level <= vta.min[aN] || level >= vta.max[aN]) continue;
        const P = vta.worldPositions, I = vta.result.mesh.indices;
        ctx.fillStyle = vta.lead.color + "44";
        const u0 = Math.floor(toU(vta.min[aU])), u1 = Math.ceil(toU(vta.max[aU]));
        const v0 = Math.floor(toV(vta.max[aV])), v1 = Math.ceil(toV(vta.min[aV]));
        const q = [0, 0, 0];
        q[aN] = level;
        for (let v = v0; v < v1; v += 0.5) for (let u = u0; u < u1; u += 0.5) {
          q[aU] = mriOrig[aU] + (u + 0.25 - shiftU) * mriSp[aU];
          q[aV] = mriOrig[aV] + (h - 1 - (v + 0.25 - shiftV)) * mriSp[aV];
          if (vta.contains(q[0], q[1], q[2])) ctx.fillRect(u, v, 0.5, 0.5);
        }
        ctx.strokeStyle = vta.lead.color;
        ctx.lineWidth = 1.5;
        ctx.lineCap = "round";
        ctx.beginPath();
        for (let t = 0; t < I.length; t += 3) {
          const cut = [];
          for (let e = 0; e < 3; e++) {
            const a = 3 * I[t + e], b = 3 * I[t + ((e + 1) % 3)];
            const da = P[a + aN] - level, db = P[b + aN] - level;
            if (da > 0 === db > 0) continue;
            const f = da / (da - db);
            cut.push(toU(P[a + aU] + f * (P[b + aU] - P[a + aU])), toV(P[a + aV] + f * (P[b + aV] - P[a + aV])));
          }
          if (cut.length === 4) { ctx.moveTo(cut[0], cut[1]); ctx.lineTo(cut[2], cut[3]); }
        }
        ctx.stroke();
      }

      const cx = crossU + shiftU;
      const cy = (h - 1 - crossV) + shiftV;
      ctx.strokeStyle = "rgba(250, 70, 22, 0.78)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx, 0); ctx.lineTo(cx, h);
      ctx.moveTo(0, cy); ctx.lineTo(w, cy);
      ctx.stroke();
    };

    draw2D(cAx, mriNx, mriNy, planeAx.buf, ix, iy, "ax");
    draw2D(cCor, mriNx, mriNz, planeCor.buf, ix, iz, "cor");
    draw2D(cSag, mriNy, mriNz, planeSag.buf, iy, iz, "sag");

    lAx.innerHTML = `Axial <span class="fdbs-math">z = ${slicePos.z.toFixed(1)} mm</span>`;
    lCor.innerHTML = `Coronal <span class="fdbs-math">y = ${slicePos.y.toFixed(1)} mm</span>`;
    lSag.innerHTML = `Sagittal <span class="fdbs-math">x = ${slicePos.x.toFixed(1)} mm</span>`;
  }

  function getActiveLeadCentroid(lead) {
    const { list } = getLeadContacts(lead);
    const act = new Set(normalizeActiveContacts(lead));
    const sel = list.filter((c) => act.has(c.id));
    if (sel.length === 0) return [...lead.tip];
    const m = [0, 0, 0];
    for (const c of sel) { m[0] += c.center[0]; m[1] += c.center[1]; m[2] += c.center[2]; }
    return [m[0] / sel.length, m[1] / sel.length, m[2] / sel.length];
  }

  function bindSliceClick(canvas, planeType) {
    canvas.addEventListener("pointerdown", (e) => {
      const rect = canvas.getBoundingClientRect();
      const sh = canvas._sliceShift || { shiftU: 0, shiftV: 0, w: canvas.width || 1, h: canvas.height || 1 };
      const clickU = ((e.clientX - rect.left) / rect.width) * sh.w;
      const clickV = ((e.clientY - rect.top) / rect.height) * sh.h;
      const uVox = Math.max(0, Math.min(sh.w - 1, clickU - sh.shiftU));
      const vVox = Math.max(0, Math.min(sh.h - 1, (sh.h - 1) - (clickV - sh.shiftV)));
      const lead = leads[activeLeadIdx];
      if (!lead) return;
      const curC = getActiveLeadCentroid(lead);
      const target = [...curC];
      if (planeType === "ax") {
        target[0] = mriOrig[0] + uVox * mriSp[0];
        target[1] = mriOrig[1] + vVox * mriSp[1];
      } else if (planeType === "cor") {
        target[0] = mriOrig[0] + uVox * mriSp[0];
        target[2] = mriOrig[2] + vVox * mriSp[2];
      } else {
        target[1] = mriOrig[1] + uVox * mriSp[1];
        target[2] = mriOrig[2] + vVox * mriSp[2];
      }
      for (let d = 0; d < 3; d++) {
        lead.tip[d] = Math.round((lead.tip[d] + (target[d] - curC[d])) * 10) / 10;
      }
      slicePos = { x: target[0], y: target[1], z: target[2] };
      updateAll(true);
      renderSidebar();
    });
  }
  bindSliceClick(cAx, "ax");
  bindSliceClick(cCor, "cor");
  bindSliceClick(cSag, "sag");

  // ---- Build Accurate 3D Directional & Ring DBS Leads (Clickable Contacts + Draggable Shaft) ----
  let interactiveLeadMeshes = [];

  function disposeGroup(group) {
    for (const ch of [...group.children]) {
      ch.geometry?.dispose();
      ch.material?.map?.dispose();
      ch.material?.dispose();
    }
    group.clear();
  }

  /** Small text that keeps its size on screen and is never hidden by anatomy. */
  function textSprite(text, color) {
    const c = document.createElement("canvas"), ctx = c.getContext("2d");
    const font = "600 40px Inter, system-ui, sans-serif";
    ctx.font = font;
    c.width = Math.ceil(ctx.measureText(text).width) + 36;
    c.height = 60;
    ctx.font = font;
    ctx.fillStyle = "rgba(12, 14, 20, 0.82)";
    ctx.beginPath();
    ctx.roundRect(0, 0, c.width, c.height, 16);
    ctx.fill();
    ctx.fillStyle = color;
    ctx.textBaseline = "middle";
    ctx.fillText(text, 18, 32);
    const map = new THREE.CanvasTexture(c);
    map.colorSpace = THREE.SRGBColorSpace;
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map, depthTest: false, depthWrite: false, sizeAttenuation: false, transparent: true }));
    const h = 0.021;
    sprite.scale.set((h * c.width) / c.height, h, 1);
    sprite.renderOrder = 20;
    return sprite;
  }

  /** Draws one lead: shaft, contacts, orientation marker and, in the contacts view, a label per contact level. */
  function drawLead(group, lead, lIdx, { pick = null, labelSide = 0 } = {}) {
    const activeSet = new Set(normalizeActiveContacts(lead));
    const anodeSet = new Set(ensureStim(lead).anodes);
    const { list, dir, quat, spec } = getLeadContacts(lead);
    const at = (s) => new THREE.Vector3(...lead.tip).addScaledVector(dir, s);
    const add = (geo, mat, pos, data) => {
      const mesh = new THREE.Mesh(geo, mat);
      mesh.quaternion.copy(quat);
      mesh.position.copy(pos);
      group.add(mesh);
      if (data) { mesh.userData = data; pick?.push(mesh); }
      return mesh;
    };

    // Insulating shaft (44 mm) with a rounded end. It is darker than the contacts so that they stand out.
    const shaftLen = 44, shaftData = { kind: "lead-shaft", leadIdx: lIdx };
    const shaftMat = () => new THREE.MeshPhongMaterial({ color: lIdx === activeLeadIdx ? 0x8497b0 : 0x6b7c93, shininess: 60, specular: 0x8899aa });
    add(new THREE.CylinderGeometry(spec.radius * 0.94, spec.radius * 0.94, shaftLen, 24), shaftMat(), at(shaftLen / 2), shaftData);
    add(new THREE.SphereGeometry(spec.radius * 0.94, 16, 12), shaftMat(), at(0), shaftData);

    // Contacts: metal when off, in the lead's color when active, white for anodes
    for (const c of list) {
      const isActive = activeSet.has(c.id), isAnode = anodeSet.has(c.id);
      const rOut = spec.radius * (isActive ? 1.12 : 1.05);
      const color = isActive ? new THREE.Color(lead.color) : new THREE.Color(isAnode ? 0xffffff : 0xe3b04b);
      add(
        c.isSegment
          ? new THREE.CylinderGeometry(rOut, rOut, spec.contactLen, 16, 1, false, c.angleStart, c.angleLen)
          : new THREE.CylinderGeometry(rOut, rOut, spec.contactLen, 24),
        new THREE.MeshPhongMaterial({ color, emissive: color, emissiveIntensity: isActive ? 0.8 : isAnode ? 0.5 : 0.22, shininess: 130, side: THREE.DoubleSide }),
        new THREE.Vector3(...c.center),
        { kind: "contact", leadIdx: lIdx, contactId: c.id, isSegment: c.isSegment },
      );
    }

    // Orientation markers seen on CT: a C-shaped band, or SenSight's two triangles that face segments B and A
    const mSpec = LEAD_MARKER_SPECS[lead.model];
    if (mSpec?.directional) {
      const mat = () => new THREE.MeshPhongMaterial({ color: 0xfbbf24, emissive: 0xd97706, emissiveIntensity: 0.55, shininess: 140, side: THREE.DoubleSide });
      const rad = Math.PI / 180;
      if (mSpec.triangles) {
        for (const t of mSpec.triangles) {
          const n = 12, h = 2, r = spec.radius * 1.1, pos = [], idx = [];
          for (let i = 0; i <= n; i++) for (const row of [0, 1]) {
            const theta = t.angleDeg * rad + (row ? 0 : (i / n - 0.5) * 130 * rad);
            pos.push(r * Math.sin(theta), (row - 0.5) * h, r * Math.cos(theta));
          }
          for (let i = 0; i < n; i++) idx.push(2 * i, 2 * i + 2, 2 * i + 1);
          const geo = new THREE.BufferGeometry();
          geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
          geo.setIndex(idx);
          geo.computeVertexNormals();
          add(geo, mat(), at(t.distMm));
        }
      } else {
        add(new THREE.CylinderGeometry(spec.radius * 1.18, spec.radius * 1.18, 1, 20, 1, false, -75 * rad, 150 * rad), mat(), at(mSpec.markerDistMm));
      }
    }

    if (labelSide) {
      spec.levels.forEach((_, lvl) => {
        const here = list.filter((c) => c.level === lvl);
        const on = here.filter((c) => activeSet.has(c.id));
        const text = !on.length ? `C${lvl}` : on.length === here.length ? `C${lvl}` : on.map((c) => c.id).join(" ");
        const label = textSprite(text, on.length ? lead.color : "#f1f1f3");
        label.position.set(...here[0].center);
        label.center.set(labelSide < 0 ? 1.35 : -0.35, 0.5);
        group.add(label);
      });
      const name = textSprite(lead.id === "left" ? "Left" : "Right", lead.color);
      name.position.copy(at(spec.tipOffset + spec.levels.length * spec.spacing + 1.5));
      name.center.set(labelSide < 0 ? 1.35 : -0.35, 0.5);
      group.add(name);
    }
  }

  function rebuildLeads3D() {
    disposeGroup(leadsGroup);
    interactiveLeadMeshes = [];
    leads.forEach((lead, i) => {
      if (lead.enabled) drawLead(leadsGroup, lead, i, { pick: interactiveLeadMeshes, labelSide: contactLabelSide(lead) });
    });
    rebuildVtaMeshes();
  }

  /** Which way a lead's contact labels go on screen in the contacts view: away from the other lead. 0 for no labels. */
  function contactLabelSide(lead) {
    if (!contactsView) return 0;
    return lead.tip[0] * contactsSign < 0 ? -1 : 1;
  }
  let contactsSign = 1; // 1 when the patient's right is on the right of the screen

  // ---- Contacts view and native space ----
  const sceneLeads = () => (viewMode === "native" ? nativeLeads : leads).filter((l) => l?.enabled);

  /** Points the camera at the contacts of the leads in view, square to their shafts. */
  function frameContacts(only = null) {
    const list = sceneLeads().filter((l) => !only || l.id === only);
    if (!list.length) return;
    const pts = [], mean = new THREE.Vector3();
    for (const lead of list) {
      const c = getLeadContacts(lead);
      c.list.forEach((x) => pts.push(new THREE.Vector3(...x.center)));
      mean.add(c.dir);
    }
    const box = new THREE.Box3().setFromPoints(pts), mid = box.getCenter(new THREE.Vector3());
    const reach = Math.max(6, ...pts.map((p) => p.distanceTo(mid))) + 1.5;
    // Square to the shafts and to the left-right axis; from behind and above when there is a choice
    const n = new THREE.Vector3(1, 0, 0).cross(mean);
    if (n.lengthSq() < 1e-3) n.set(0, -1, 0);
    n.normalize();
    if (n.z - 0.6 * n.y < 0) n.negate();
    const w = viewport.clientWidth || 800, h = viewport.clientHeight || 520;
    const free = viewMode === "compare" ? 0.42 : Math.max(0.35, (w - 2 * Math.abs(curDrawerOffsetPx)) / w);
    const half = Math.tan((camera.fov * Math.PI) / 360) * Math.min(1, (free * w * 0.8) / h);
    camera.position.copy(mid).addScaledVector(n, reach / half + 2);
    controls.target.copy(mid);
    controls.update();
    camera.updateMatrixWorld();
    contactsSign = camera.matrixWorld.elements[0] < 0 ? -1 : 1;
  }

  function setContactsView(on, frame = on) {
    contactsView = on;
    root.querySelector("#fdbs-contacts-view").classList.toggle("active", on);
    if (frame) frameContacts();
    nativeScene.setCloseUp(on);
    if (on && brainOpacity <= 0.005) closeLook.brain = 0; // stays hidden when it was hidden
    rebuildLeads3D();
  }

  // Brain and atlas opacity are shared by the atlas view, the native view, the Controls panel and the native menu.
  const lookBrain = () => (contactsView ? closeLook.brain : brainOpacity);
  const lookAtlas = () => (contactsView ? closeLook.atlas : atlasOpacity);
  function setLook({ brain, atlas }) {
    if (brain != null) { if (contactsView) closeLook.brain = brain; else brainOpacity = brain; }
    if (atlas != null) { if (contactsView) closeLook.atlas = atlas; else atlasOpacity = atlas; }
    applyLook();
  }

  /** Shows the current opacities in both 3D scenes and in every control that sets them. */
  function applyLook() {
    const brain = lookBrain(), atlas = lookAtlas();
    if (brainShellMesh) {
      brainShellMat.opacity = brain;
      brainShellMesh.visible = brain > 0.005;
    }
    root.querySelector("#fdbs-brain-toggle").classList.toggle("active", brain > 0.005);
    const inAtlas = vtaFocused() && !contactsView ? Math.min(0.14, atlas) : atlas;
    for (const en of structEntries) en.mat.opacity = inAtlas;
    nativeScene.setLayer("brain", { on: brain > 0.005, opacity: brain });
    nativeScene.setAtlasOpacity(atlas);

    const put = (id, value, text) => {
      const input = root.querySelector(id[0]), out = root.querySelector(id[1]);
      if (input && Math.abs(input.value - value) > 1e-6) input.value = value;
      if (out) out.textContent = text;
    };
    put(["#s-brain", "#v-brain"], brain, brain.toFixed(2));
    put(["#s-op", "#v-op"], atlas, `${Math.round(atlas * 100)}%`);
    nativePanel.querySelectorAll("[data-layer]").forEach((el) => { el.checked = el.dataset.layer === "atlas" ? showMappedAtlas : nativeScene.layer(el.dataset.layer).on; });
    nativePanel.querySelectorAll("[data-opacity]").forEach((el) => {
      const v = el.dataset.opacity === "atlas" ? atlas : nativeScene.layer(el.dataset.opacity).opacity;
      if (Math.abs(el.value - v) > 1e-6) el.value = v;
    });
  }

  /** A change made in the native menu. Moving a slider also turns its layer on. */
  function changeLayer(id, { on, opacity }) {
    if (id === "atlas") {
      const show = on ?? true;
      if (show !== showMappedAtlas) { showMappedAtlas = show; refreshNativeAtlas(); }
      setLook({ atlas: opacity });
    } else if (id === "brain") {
      setLook({ brain: opacity ?? (on ? (contactsView ? 0.04 : 0.14) : 0) });
    } else {
      nativeScene.setLayer(id, opacity == null ? { on } : { on: true, opacity });
      applyLook();
    }
  }

  let native = null, nativeJob = null, nativeError = "", nativeProgress = null;
  let nativeLeads = [], nativeShift = {}, showMappedAtlas = true;
  let nativeFitOf = null, nativeNudge = "", nudgeTimer = null;
  const nativeScene = createNativeScene(THREE, {
    disposeGroup,
    drawLead: (group, lead, i) => {
      drawLead(group, lead, i, { labelSide: contactLabelSide(lead) });
      const vta = vtaResults.get(lead.id);
      if (!vta?.mesh.positions.length) return;
      const mesh = vtaSurface(vta.mesh.positions.slice(), vta.mesh.indices, new THREE.Color(lead.color), contactsView ? 0.14 : 0.36);
      mesh.quaternion.copy(leadBasis(lead.ringDeg, lead.arcDeg, lead.rotDeg || 0).quat);
      mesh.position.set(...lead.tip);
      mesh.renderOrder = 9;
      group.add(mesh);
    },
  });
  const nativePanel = root.querySelector("#fdbs-native-panel");
  const leadAxes = (ring, arc, rot) => {
    const { dir, quat } = leadBasis(ring, arc, rot);
    return { dir: dir.toArray(), side: new THREE.Vector3(0, 0, 1).applyQuaternion(quat).toArray() };
  };

  function refreshNativeLeads() {
    if (!native || viewMode === "atlas") return;
    if (nativeFitOf !== patient.leadRes) { native.fit = native.refit(); nativeFitOf = patient.leadRes; } // the leads were fitted again
    nativeLeads = leads.map((l) => (l.enabled ? nativeLead(l, native, patient.leadRes, leadAxes) : null));
    // How far each contact drawn in atlas space lands from its true place
    nativeShift = {};
    leads.forEach((l, i) => {
      if (!nativeLeads[i]) return;
      const a = getLeadContacts(l).list, b = getLeadContacts(nativeLeads[i]).list;
      const moved = native.toScene(Float32Array.from(a.flatMap((c) => c.center)));
      nativeShift[l.id] = b.map((c, k) => Math.hypot(...c.center.map((v, d) => v - moved[3 * k + d])));
    });
    nativeScene.setLeads(nativeLeads);
    const table = nativePanel.querySelector("#fdbs-native-shift");
    if (table) table.innerHTML = shiftTable();
  }

  const inMm = (v) => `${v.toFixed(1)} mm`;
  function shiftTable() {
    const rows = leads.filter((l) => nativeShift[l.id]).map((l) => {
      const v = nativeShift[l.id];
      return `<tr><td>${l.label}</td><td>${inMm(v[0])}</td><td>${inMm(v[v.length - 1])}</td></tr>`;
    }).join("");
    return rows && `<table><tr><th>Contacts drawn in atlas space are off by</th><th>lowest</th><th>top</th></tr>${rows}</table>`;
  }

  function agreementTable() {
    const rows = (native.agreement || []).filter((r, i) => [7, 8, 9, 10, 13, 5].includes(i) && Number.isFinite(r.offsetMm));
    return rows.length ? `<table><tr><th>Atlas mapping against this MRI</th><th>offset</th><th>overlap</th></tr>
      ${rows.map((r) => `<tr><td>${r.name}</td><td>${inMm(r.offsetMm)}</td><td>${Math.round(100 * r.dice)}%</td></tr>`).join("")}</table>` : "";
  }

  /** Follows changes to the scans, their alignment and the Mini-WarpDrive shift. */
  function followPatient() {
    if (viewMode === "atlas" || !native) return;
    if (native.stale()) { ensureNative(); return; }
    const nudge = JSON.stringify(patient.warpNudge);
    if (nudge === nativeNudge) return;
    nativeNudge = nudge;
    refreshNativeAtlas();
    clearTimeout(nudgeTimer);
    nudgeTimer = setTimeout(async () => {
      const now = native, rows = await now?.checkMapping();
      if (!rows || native !== now || nudge !== nativeNudge) return;
      native.agreement = rows;
      const table = nativePanel.querySelector("#fdbs-native-agreement");
      if (table) table.innerHTML = agreementTable();
    }, 300);
  }

  function refreshNativeAtlas() {
    if (!native || viewMode === "atlas") return;
    const nudge = JSON.stringify(patient.warpNudge);
    const shown = showMappedAtlas ? structEntries.filter((e) => e.mesh.visible) : [];
    nativeScene.setAtlas(shown.map((e) => {
      if (e.nativeOf !== native || e.nativeNudge !== nudge) {
        e.nativePos = native.toScene(e.mesh.geometry.attributes.position.array);
        e.nativeOf = native;
        e.nativeNudge = nudge;
      }
      return { positions: e.nativePos, indices: e.mesh.geometry.index.array, color: e.meta.color };
    }), lookAtlas());
  }

  /** Rebuilds the menu's content. Changes of value only go through `applyLook`, so a slider in use is never replaced. */
  function renderNativePanel() {
    nativeTrigger.textContent = nativeJob ? `Native space ${Math.round(100 * (nativeProgress?.p || 0))}%` : "Native space";
    if (viewMode === "atlas") return;
    const open = nativePanel.querySelector("details")?.open;
    let body = "";
    if (nativeJob) {
      body = `<div class="fdbs-busy-banner"><div class="fdbs-spinner"></div><span id="fdbs-native-step">${nativeProgress?.step || "Starting"} ${Math.round(100 * (nativeProgress?.p || 0))}%</span></div>
        <div class="fdbs-note">This takes about 20 seconds with the fast model. Your scans stay on this computer.</div>`;
    } else if (nativeError) {
      body = `<div class="fdbs-note">${nativeError}</div>`;
    } else if (native) {
      const rows = [...LAYERS.filter((l) => nativeScene.has(l.id)).reverse(), { id: "atlas", name: "Atlas nuclei" }];
      body = `
        ${rows.map((l) => `<div class="fdbs-layer-row"><label><input type="checkbox" data-layer="${l.id}"/>${l.name}</label>
          <input type="range" min="0.02" max="1" step="0.01" data-opacity="${l.id}" aria-label="${l.name} opacity"/></div>`).join("")}
        <details ${open ? "open" : ""}><summary>Accuracy</summary>
          <div id="fdbs-native-shift">${shiftTable()}</div>
          <div id="fdbs-native-agreement">${agreementTable()}</div>
          <div class="fdbs-note">Offset is the distance between the center brainchop finds on this MRI and the center the atlas mapping predicts, both sides together. A nearly perfect mapping (the demo case) still reads 0.3 to 1.9 mm and 75 to 90%. Brainchop does not label the STN or dentate nucleus, so those shapes come from the atlas, fitted to this brain. For research use.</div>
          ${native.quality === "fast" ? `<button class="fdbs-btn" id="fdbs-native-full">Use the full model (about a minute)</button>` : ""}
        </details>`;
    }
    nativePanel.innerHTML = body;
    nativePanel.querySelectorAll("[data-layer]").forEach((el) => el.addEventListener("change", () => changeLayer(el.dataset.layer, { on: el.checked })));
    nativePanel.querySelectorAll("[data-opacity]").forEach((el) => el.addEventListener("input", () => changeLayer(el.dataset.opacity, { opacity: parseFloat(el.value) })));
    nativePanel.querySelector("#fdbs-native-full")?.addEventListener("click", () => ensureNative("full"));
    applyLook();
  }

  // The native menu opens and closes like the Controls panel: on hover, or pinned by a click
  const nativeDock = root.querySelector("#fdbs-native-dock"), nativeTrigger = root.querySelector("#fdbs-native-trigger");
  const nativePin = root.querySelector("#fdbs-native-pin");
  let nativePinned = false, nativeCloseTimer = null, nativeDragging = false;
  function closeNativeSoon() {
    clearTimeout(nativeCloseTimer);
    nativeCloseTimer = setTimeout(() => {
      if (!nativePinned && !nativeDragging && !nativeDock.matches(":hover")) nativeDock.classList.remove("open");
    }, 240);
  }
  function pinNative(on) {
    nativePinned = on;
    clearTimeout(nativeCloseTimer);
    nativeDock.classList.toggle("open", on);
    nativePin.textContent = on ? "Unpin" : "Pin";
    nativePin.classList.toggle("active", on);
  }
  nativeDock.addEventListener("mouseenter", () => { clearTimeout(nativeCloseTimer); nativeDock.classList.add("open"); });
  nativeDock.addEventListener("mouseleave", closeNativeSoon);
  nativeDock.addEventListener("pointerdown", (e) => { e.stopPropagation(); nativeDragging = e.target.type === "range"; });
  const endNativeDrag = () => { if (nativeDragging) { nativeDragging = false; closeNativeSoon(); } };
  window.addEventListener("pointerup", endNativeDrag);
  window.addEventListener("pointercancel", endNativeDrag);
  // The menu can open between press and release; the click then lands on the dock itself
  nativeDock.addEventListener("click", (e) => { if (e.target === nativeTrigger || e.target === nativeDock) pinNative(true); });
  root.querySelector(".fdbs-native-head").addEventListener("click", () => pinNative(!nativePinned));

  /** Builds the native view for the current scans when it is missing or out of date. */
  async function ensureNative(quality = native?.quality || "fast") {
    if (nativeJob) return;
    nativeError = "";
    if (!patient.mriVol || !patient.normRes) {
      nativeError = "Load the pre-op MRI and post-op scan, then run the full pipeline. The native view needs both.";
      nativeDock.classList.add("open"); // so that the message is seen
      renderNativePanel();
      return;
    }
    if (native && !native.stale() && native.quality === quality) return;
    const mri = patient.mriVol;
    const labels = native && native.mri === mri && native.quality === quality ? native.labels : null;
    const job = buildNative(patient, mniRefVol, {
      quality, labels,
      onProgress: (step, p) => {
        nativeProgress = { step, p };
        const el = nativePanel.querySelector("#fdbs-native-step");
        if (el) el.textContent = `${step} ${Math.round(100 * p)}%`;
        nativeTrigger.textContent = `Native space ${Math.round(100 * p)}%`;
      },
    });
    nativeJob = job;
    renderNativePanel();
    try {
      const built = await job;
      if (patient.mriVol !== mri) return; // cleared or replaced meanwhile
      native = Object.assign(built, { mri });
      nativeFitOf = undefined;
      nativeNudge = JSON.stringify(patient.warpNudge);
      nativeScene.setAnatomy(native.surfaces);
      if (viewMode !== "atlas") {
        refreshNativeLeads();
        refreshNativeAtlas();
        if (contactsView) { frameContacts(); refreshNativeLeads(); }
      }
    } catch (err) {
      console.error("[Fixelead] Native view", err);
      nativeError = `The native view could not be built: ${err.message}`;
      nativeDock.classList.add("open");
    } finally {
      nativeJob = null;
      renderNativePanel();
    }
    if (native?.stale() && viewMode !== "atlas") ensureNative();
  }

  function setViewMode(mode) {
    viewMode = mode;
    root.querySelectorAll("[data-space]").forEach((b) => b.classList.toggle("active", b.dataset.space === mode));
    viewport.dataset.space = mode;
    tooltip.style.display = "none";
    if (mode !== "atlas") detachGizmo();
    onResize();
    renderNativePanel();
    if (mode === "atlas") return;
    ensureNative();
    refreshNativeLeads();
    refreshNativeAtlas();
    renderNativePanel();
  }

  function clearNative() {
    pinNative(false);
    native = null; nativeError = ""; nativeLeads = []; nativeShift = {};
    nativeScene.clear();
    for (const e of structEntries) { e.nativePos = null; e.nativeOf = null; }
  }

  root.querySelectorAll("[data-space]").forEach((b) => b.addEventListener("click", () => {
    setViewMode(b.dataset.space);
    if (contactsView) { frameContacts(); rebuildLeads3D(); }
    else if (b.dataset.space !== "atlas") { camera.position.set(-150, -330, 95); controls.target.set(0, -15, -5); controls.update(); }
  }));
  root.querySelector("#fdbs-contacts-view").addEventListener("click", () => setContactsView(!contactsView));

  /** Draws the current view. Side by side uses one camera for both halves, so they turn together. */
  function renderScene() {
    if (viewMode !== "compare") {
      renderer.render(viewMode === "native" ? nativeScene.scene : scene, camera);
      return;
    }
    const w = viewport.clientWidth || 800, h = viewport.clientHeight || 520;
    const x0 = Math.max(0, -2 * curDrawerOffsetPx), half = (w - Math.abs(2 * curDrawerOffsetPx)) / 2;
    const { aspect, zoom } = camera;
    camera.clearViewOffset();
    camera.aspect = half / h;
    camera.zoom = Math.min(1, half / (w / 2)); // keeps the same content when the controls take part of the width
    camera.updateProjectionMatrix();
    renderer.setScissorTest(true);
    [nativeScene.scene, scene].forEach((sc, i) => {
      renderer.setViewport(x0 + i * half, 0, half, h);
      renderer.setScissor(x0 + i * half, 0, half, h);
      renderer.render(sc, camera);
    });
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, w, h);
    Object.assign(camera, { aspect, zoom });
    applyCameraCentering(curDrawerOffsetPx);
    viewport.style.setProperty("--fdbs-split", `${x0 + half}px`);
    ["#fdbs-tag-native", "#fdbs-tag-atlas"].forEach((id, i) => { root.querySelector(id).style.left = `${x0 + (i + 0.5) * half}px`; });
  }

  // ---- Volume of tissue activated ----
  // Estimates arrive from a worker in the lead's own frame, so moving a lead only changes the transform and
  // needs no new solve. `vtaResults` holds the last estimate per lead with the settings it was made for.
  const vtaGroup = new THREE.Group();
  scene.add(vtaGroup);
  const vtaResults = new Map();
  const vtaWanted = new Map(); // lead id -> key of the estimate now needed
  const vtaErrors = new Map();
  let vtaBusy = false;
  let vtaCheck = { key: "", rows: null, progress: null, mesh: null, error: null };
  let vtaCheckTimer = null;
  let vtaCheckBusy = false;

  function makeVtaWorker() {
    const worker = new Worker(new URL("./vta_worker.js", import.meta.url), { type: "module" });
    let seq = 0;
    const waiting = new Map();
    worker.onmessage = ({ data }) => {
      const job = waiting.get(data.id);
      if (!job) return;
      if (data.progress != null) { job.onProgress?.(data.progress); return; }
      waiting.delete(data.id);
      if (data.ok) job.resolve(data.result); else job.reject(new Error(data.error));
    };
    worker.onerror = (e) => {
      for (const job of waiting.values()) job.reject(new Error(e.message || "the VTA worker did not start"));
      waiting.clear();
    };
    return {
      run: (msg, onProgress) => new Promise((resolve, reject) => {
        const id = ++seq;
        waiting.set(id, { resolve, reject, onProgress });
        worker.postMessage({ ...msg, id });
      }),
      stop: () => worker.terminate(),
    };
  }
  let vtaWorker = null, vtaCheckWorker = null;

  const vtaSpec = (lead) => LEAD_MODELS[lead.model] || LEAD_MODELS[DEFAULT_LEAD];
  const vtaKey = (lead) => JSON.stringify([lead.model, vtaModel.method, engineStim(lead, vtaModel)]);
  const vtaPending = (lead) => lead.enabled && !vtaErrors.has(lead.id) && vtaResults.get(lead.id)?.key !== vtaKey(lead);

  /** Current VTAs placed in MNI space. */
  function vtaShapes(resultOf = (lead) => vtaResults.get(lead.id)) {
    const out = [];
    for (const lead of leads) {
      const res = resultOf(lead);
      if (!lead.enabled || !res || !res.mesh.positions.length) continue;
      const { quat } = leadBasis(lead.ringDeg, lead.arcDeg, lead.rotDeg || 0);
      const m = new THREE.Matrix4().makeRotationFromQuaternion(quat).elements;
      const L = res.mesh.positions, W = new Float32Array(L.length);
      const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity], center = [0, 0, 0];
      for (let i = 0; i < L.length; i += 3) {
        const x = L[i], y = L[i + 1], z = L[i + 2];
        for (let a = 0; a < 3; a++) {
          const v = m[a] * x + m[4 + a] * y + m[8 + a] * z + lead.tip[a];
          W[i + a] = v;
          if (v < min[a]) min[a] = v;
          if (v > max[a]) max[a] = v;
          center[a] += (3 * v) / L.length;
        }
      }
      const slot = placeShape(res.box, res.scalar, [m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]], lead.tip, min, max);
      out.push({ lead, result: res, worldPositions: W, min, max, center, slot, contains: (x, y, z) => shapeContains(slot, x, y, z) });
    }
    return out;
  }

  function vtaSurface(positions, indices, color, opacity) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    g.setIndex(new THREE.BufferAttribute(indices, 1));
    g.computeVertexNormals();
    return new THREE.Mesh(g, new THREE.MeshPhongMaterial({
      color, emissive: color, emissiveIntensity: 0.32, transparent: true, opacity, depthWrite: false,
    }));
  }

  // With the VTA tab open the atlas and tracts step back so the VTA is readable.
  function vtaFocused() { return activeTab === "vta" && vtaModel.focus && !overlapView.on; }

  function rebuildVtaMeshes() {
    const focus = vtaFocused() || contactsView;
    tractsGroup.visible = !focus;
    applyLook();
    for (const m of vtaGroup.children) { m.geometry.dispose(); m.material.dispose(); }
    vtaGroup.clear();
    for (const v of vtaShapes()) {
      const surface = vtaSurface(v.worldPositions, v.result.mesh.indices, new THREE.Color(v.lead.color), contactsView ? 0.14 : 0.42);
      surface.renderOrder = 3; // over the brain shell
      vtaGroup.add(surface);
    }
    // Reference surface for the selected lead, in neutral wire so both shapes stay readable
    const lead = leads[activeLeadIdx];
    if (vtaModel.showReference && activeTab === "vta" && lead?.enabled && vtaCheck.mesh && vtaCheck.key === vtaCheckKey(lead)) {
      const { quat } = leadBasis(lead.ringDeg, lead.arcDeg, lead.rotDeg || 0);
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(vtaCheck.mesh.positions, 3));
      g.setIndex(new THREE.BufferAttribute(vtaCheck.mesh.indices, 1));
      const mesh = new THREE.Mesh(g, new THREE.MeshBasicMaterial({
        color: root.dataset.theme === "light" ? 0x3f3f46 : 0xededed, wireframe: true, transparent: true, opacity: 0.22, depthWrite: false,
      }));
      mesh.quaternion.copy(quat);
      mesh.position.set(...lead.tip);
      vtaGroup.add(mesh);
    }
    refreshNativeLeads();
  }

  /** Ask for any estimate that is out of date. One job runs at a time and only the newest settings are kept. */
  async function requestVta() {
    for (const lead of leads) {
      const key = vtaKey(lead);
      if (vtaWanted.get(lead.id) !== key) vtaErrors.delete(lead.id);
      vtaWanted.set(lead.id, key);
      const res = vtaResults.get(lead.id);
      if (res && res.model !== lead.model) vtaResults.delete(lead.id); // another lead's shape would mislead
    }
    if (vtaBusy) return;
    vtaBusy = true;
    try {
      for (;;) {
        const lead = leads.find(vtaPending);
        if (!lead) break;
        const key = vtaKey(lead), id = lead.id;
        const used = { method: vtaModel.method, ...engineStim(lead, vtaModel) };
        const leadModel = lead.model;
        try {
          await initVta(); // the overlap tests on this side use the engine too
          vtaWorker ||= makeVtaWorker();
          const result = await vtaWorker.run({ type: "estimate", spec: vtaSpec(lead), stim: used, method: used.method });
          if (leads.find((l) => l.id === id)?.model === leadModel) vtaResults.set(id, { ...result, key, model: leadModel, used });
        } catch (err) {
          console.error("[Fixelead] VTA estimate failed", err);
          vtaErrors.set(id, err.message);
          vtaResults.delete(id);
        }
        rebuildVtaMeshes();
        computeLocalizationAndConnectomics(true);
        updateMRISlices();
        onVtaUpdated?.();
      }
    } finally {
      vtaBusy = false;
    }
  }

  // The accuracy check ignores the chosen method: it scores all of them for one lead's settings.
  const vtaCheckKey = (lead) => JSON.stringify([lead.model, engineStim(lead, vtaModel)]);
  function scheduleVtaCheck() {
    const lead = leads[activeLeadIdx];
    clearTimeout(vtaCheckTimer);
    if (activeTab !== "vta" || !lead?.enabled) return;
    const key = vtaCheckKey(lead);
    if (vtaCheck.key === key && (vtaCheck.rows || vtaCheck.error || vtaCheck.progress != null)) return;
    vtaCheck = { key, rows: null, progress: null, mesh: null, error: null };
    vtaCheckTimer = setTimeout(async () => {
      if (vtaCheckBusy) return; // the running check starts the next one when it finishes
      vtaCheckBusy = true;
      try {
        vtaCheckWorker ||= makeVtaWorker();
        const r = await vtaCheckWorker.run({ type: "compare", spec: vtaSpec(lead), stim: engineStim(lead, vtaModel) }, (p) => {
          if (vtaCheck.key === key) { vtaCheck.progress = p; onVtaUpdated?.(); }
        });
        if (vtaCheck.key === key) vtaCheck = { key, ...r, progress: null, error: null };
      } catch (err) {
        console.error("[Fixelead] VTA accuracy check failed", err);
        if (vtaCheck.key === key) vtaCheck = { key, rows: null, progress: null, mesh: null, error: err.message };
      } finally {
        vtaCheckBusy = false;
      }
      rebuildVtaMeshes();
      onVtaUpdated?.();
      scheduleVtaCheck();
    }, 500);
  }

  /** One line on the VTA a lead's numbers came from, for reports. */
  function vtaSummary(lead) {
    const r = vtaResults.get(lead.id);
    if (!r) return "VTA not computed";
    const u = r.used;
    return `VTA ${r.volume.toFixed(0)} mm3 (method ${u.method}, ${u.mA} mA, ${u.pwUs} us, ${u.ohm} ohm` +
      `${u.anodes.length ? `, anode ${u.anodes.join("+")}` : ""}${/^(efield_pw|af_max|axon)$/.test(u.method) ? `, fiber ${u.diamUm} um` : ""})`;
  }

  // ---- Real-Time Localization & Connectomics Computation ----
  let lastOverlaps = [];
  let lastTractHits = [];
  let syncTimer = null;

  const boxesMeet = (bb, v) => [0, 1, 2].every((a) => bb[0][a] <= v.max[a] && bb[1][a] >= v.min[a]);

  const slotsOf = (near) => near.map((v) => v.slot);

  /** Number of sample points of a structure inside any of the given VTAs. */
  function pointsInside(entry, near) {
    entry.points ??= storePoints(entry.pts.subarray(0, entry.meta.nPts * 3));
    return overlapHits(entry.points, 1, slotsOf(near)).length;
  }

  /** Streamlines of a tract with a point inside any of the given VTAs. */
  function linesHit(te, near) {
    if (!near.length) return [];
    te.points ??= storePoints(te.raw.subarray(0, te.meta.nLines * te.meta.nPts * 3));
    return overlapHits(te.points, te.meta.nPts, slotsOf(near));
  }

  /** In the overlap view draw only the streamlines that are hit, unless the whole tract is wanted. */
  function setDrawnLines(te) {
    const only = (connectomeFocus || (overlapView.on && !overlapView.whole)) && te.activatedCount > 0;
    if (!only) { if (te.geo.index) te.geo.setIndex(null); return; }
    const per = (te.meta.nPts - 1) * 2, idx = new Uint32Array(te.activatedCount * per);
    te.activatedLineIndices.forEach((l, k) => { for (let i = 0; i < per; i++) idx[k * per + i] = l * per + i; });
    te.geo.setIndex(new THREE.BufferAttribute(idx, 1));
  }

  /** Apply the current view to the scene without recomputing any overlap. */
  function applyOverlapView() {
    if (overlapView.solo) {
      const hit = structEntries.some((e) => e.overlap && overlapKey(e.meta) === overlapView.solo) ||
        tractEntries.some((te) => te.activatedCount > 0 && overlapKey(te.meta) === overlapView.solo);
      if (!hit && !leads.some(vtaPending)) overlapView.solo = null; // it no longer overlaps
    }
    applyStructVis();
    for (const te of tractEntries) {
      const t = te.meta, inGroup = activeGroups.has(t.group) && visibleHemi[t.hemi];
      te.lines.visible = connectomeFocus
        ? atlasOf(t) === "focus_2026" && connectomeFocus.has(t.id) && te.activatedCount > 0
        : overlapView.on
        ? Boolean(overlapView.tracts && te.activatedCount > 0 && overlapKeeps(t))
        : tractsMode === "activated" ? (inGroup && te.activatedCount > 0) : inGroup;
      setDrawnLines(te);
    }
  }

  // ---- Connectome view ----
  const connectomeHost = root.querySelector("#fdbs-connectome");
  let connectomeOpen = false, connectomePanel = null, connectomeConns = null, connectomeFocus = null; // focus: tract ids shown alone
  let cortexMap = null, cortexOn = true, cortexPeak = null;
  let contactProfile = { key: "", contacts: [], rows: [], error: null };
  let contactTimer = null, contactBusy = false;

  const profileLead = () => { const l = leads[activeLeadIdx]; return l?.enabled ? l : null; };
  const profileKey = (l) => JSON.stringify([l.id, l.model, vtaModel.method, { ...engineStim(l, vtaModel), cathodes: 0, anodes: 0 }, l.tip, l.ringDeg, l.arcDeg, l.rotDeg || 0]);

  function paintCortex() {
    if (!cortexMap) return;
    cortexMap.mesh.visible = connectomeOpen && cortexOn;
    brainShellMat.specular.set(cortexMap.mesh.visible ? "#000000" : "#ffffff"); // colored reflections would read as part of the scale
    cortexPeak = cortexOn ? cortexMap.update((te) => !connectomeFocus || connectomeFocus.has(te.meta.id)) : null;
  }

  function updateConnectome() {
    if (!connectomeOpen) return;
    paintCortex();
    connectomePanel?.refresh();
    scheduleContactProfile();
  }

  /** Reach of each contact on the selected lead when it is the only cathode. */
  function scheduleContactProfile() {
    clearTimeout(contactTimer);
    const lead = profileLead();
    if (!connectomeOpen || !lead) return;
    const key = profileKey(lead), contacts = getLeadContacts(lead).list.map((c) => c.id);
    if (contactProfile.key !== key) { contactProfile = { key, contacts, rows: [], error: null }; connectomePanel?.refresh(); }
    if (contactProfile.error || contactProfile.rows.length === contacts.length) return;
    contactTimer = setTimeout(runContactProfile, 400);
  }

  async function runContactProfile() {
    if (contactBusy) return; // the running pass starts the next one when it finishes
    contactBusy = true;
    const job = contactProfile, lead = profileLead();
    const current = () => connectomeOpen && contactProfile === job && profileLead() === lead && profileKey(lead) === job.key;
    try {
      const method = vtaModel.method;
      const worker = method === "axon" ? (vtaCheckWorker ||= makeVtaWorker()) : (vtaWorker ||= makeVtaWorker());
      for (const id of job.contacts) {
        if (!lead || !current()) break;
        if (job.rows.some((r) => r.id === id)) continue;
        const res = await worker.run({ type: "estimate", spec: vtaSpec(lead), stim: { ...engineStim(lead, vtaModel), cathodes: [id], anodes: [] }, method });
        if (!current()) break;
        const shapes = vtaShapes((l) => (l === lead ? res : null)), hits = new Map();
        for (const c of connectomeConns) for (const { te, id: tract } of c.tracts) {
          const near = shapes.filter((v) => boxesMeet(te.meta.bbox, v));
          const n = linesHit(te, near).length;
          if (n) hits.set(tract, n);
        }
        job.rows.push({ id, hits });
        connectomePanel?.refresh();
      }
    } catch (err) {
      console.error("[Fixelead] Contact comparison failed", err);
      job.error = err.message;
      connectomePanel?.refresh();
    } finally {
      contactBusy = false;
    }
    scheduleContactProfile();
  }

  function setConnectomeOpen(open) {
    connectomeOpen = open;
    connectomeHost.hidden = !open;
    viewport.classList.toggle("conn-open", open);
    const btn = root.querySelector("#fdbs-open-conn");
    btn.classList.toggle("active", open);
    btn.setAttribute("aria-pressed", String(open));
    if (!open) {
      clearTimeout(contactTimer);
      connectomePanel?.clearFocus();
      paintCortex();
      return;
    }
    if (!connectomePanel) {
      connectomeConns = buildConnections(tractEntries.filter((te) => atlasOf(te.meta) === "focus_2026")).connections;
      if (brainShellMesh) { cortexMap = createCortexMap(THREE, brainShellMesh, connectomeConns); brainGroup.add(cortexMap.mesh); }
      connectomePanel = createConnectomePanel(connectomeHost, {
        connections: connectomeConns,
        status: () => !leads.some((l) => l.enabled) ? "No lead is on" : !vtaShapes().length ? (leads.some(vtaPending) ? "Solving the VTA" : "No VTA to show") : "",
        onFocus: (ids) => {
          connectomeFocus = ids;
          applyOverlapView();
          rebuildPulseFX();
          paintCortex();
        },
        onCortex: (on) => { cortexOn = on; paintCortex(); },
        cortexPeak: () => cortexPeak,
        onWholeBrain: () => { camera.position.set(-70, -190, 290); controls.target.set(0, -12, 10); controls.update(); },
        lead: profileLead,
        profile: () => {
          const active = new Set(profileLead() ? normalizeActiveContacts(profileLead()) : []);
          return { ...contactProfile, contacts: contactProfile.contacts.map((id) => ({ id, active: active.has(id) })) };
        },
        sources: () => sourcesCard([atlasEntry("focus_2026")], "atlases", openReferences),
        onClose: () => { setConnectomeOpen(false); btn.focus(); },
      });
    }
    updateConnectome();
  }
  root.querySelector("#fdbs-open-conn").addEventListener("click", () => setConnectomeOpen(!connectomeOpen));

  // ---- Overlap of every VTA method, for the Overlap tab ----
  let methodOverlap = { key: "", rows: [] };
  let methodOverlapTimer = null, methodOverlapBusy = false;
  const methodVtas = new Map(); // estimate per lead model, method and settings
  const methodVtaKey = (lead, method) => JSON.stringify([lead.model, method, engineStim(lead, vtaModel)]);
  const methodOverlapKey = () => JSON.stringify([
    leads.filter((l) => l.enabled).map((l) => [methodVtaKey(l, ""), l.tip, l.ringDeg, l.arcDeg, l.rotDeg || 0]), [...loadedAtlases],
  ]);

  function scheduleMethodOverlap() {
    clearTimeout(methodOverlapTimer);
    if (activeTab !== "overlap") return;
    const key = methodOverlapKey();
    if (methodOverlap.key !== key) methodOverlap = { key, rows: [] };
    if (methodOverlap.rows.length === OVERLAP_METHODS.length || !leads.some((l) => l.enabled)) return;
    methodOverlapTimer = setTimeout(runMethodOverlap, 350);
  }

  async function runMethodOverlap() {
    if (methodOverlapBusy) return; // the running pass starts the next one when it finishes
    methodOverlapBusy = true;
    const { key } = methodOverlap;
    const current = () => activeTab === "overlap" && methodOverlapKey() === key;
    const used = new Set();
    try {
      for (const { id } of OVERLAP_METHODS) {
        if (methodOverlap.rows.some((r) => r.id === id)) continue;
        let row;
        try {
          for (const lead of leads.filter((l) => l.enabled)) {
            const k = methodVtaKey(lead, id);
            used.add(k);
            if (methodVtas.has(k)) continue;
            // The axon model takes seconds, so it runs in the second worker and never holds up the displayed VTA.
            const worker = id === "axon" ? (vtaCheckWorker ||= makeVtaWorker()) : (vtaWorker ||= makeVtaWorker());
            methodVtas.set(k, await worker.run({ type: "estimate", spec: vtaSpec(lead), stim: engineStim(lead, vtaModel), method: id }));
            if (!current()) return;
          }
          const shapes = vtaShapes((lead) => methodVtas.get(methodVtaKey(lead, id)));
          const hits = [];
          for (const e of structEntries) {
            const near = shapes.filter((v) => boxesMeet(e.meta.bbox, v));
            if (near.length && pointsInside(e, near) > 0) hits.push({ m: e.meta, roi: true });
          }
          for (const te of tractEntries) {
            const near = shapes.filter((v) => boxesMeet(te.meta.bbox, v));
            if (linesHit(te, near).length) hits.push({ m: te.meta, roi: false });
          }
          row = { id, volume: shapes.reduce((a, v) => a + v.result.volume, 0), hits };
        } catch (err) {
          console.error("[Fixelead] Overlap for a VTA method failed", id, err);
          row = { id, volume: 0, hits: [], error: err.message };
        }
        if (!current()) return;
        methodOverlap.rows.push(row);
        onVtaUpdated?.();
        await new Promise((r) => setTimeout(r)); // keep the view responsive between methods
      }
      for (const k of methodVtas.keys()) if (!used.has(k)) methodVtas.delete(k);
    } finally {
      methodOverlapBusy = false;
      if (!current()) scheduleMethodOverlap();
    }
  }

  function computeLocalizationAndConnectomics(syncToPython = false) {
    const t0 = performance.now();
    const shapes = vtaShapes();

    // 1. Structure VTA Overlaps
    const overlaps = [];
    const totalVtaVol = shapes.reduce((acc, v) => acc + v.result.volume, 0) || 1;
    for (const entry of structEntries) {
      const s = entry.meta;
      entry.overlap = null;
      const near = shapes.filter((v) => boxesMeet(s.bbox, v));
      if (!near.length) continue;
      const minDist = Math.min(...near.map((v) => Math.hypot(s.centroid[0] - v.center[0], s.centroid[1] - v.center[1], s.centroid[2] - v.center[2])));

      const nPts = s.nPts;
      const inside = pointsInside(entry, near);
      if (inside > 0) {
        const structPct = (inside / nPts) * 100;
        const overlapMm3 = (inside / nPts) * s.volumeMm3;
        const vtaPct = Math.min(100, (overlapMm3 / totalVtaVol) * 100);
        entry.overlap = { mm3: overlapMm3, structPct, vtaPct };
        overlaps.push({
          id: s.id, code: s.code, name: s.name, hemi: s.hemi, color: s.color,
          overlapMm3: Math.round(overlapMm3 * 100) / 100,
          structPct: Math.round(structPct * 10) / 10,
          vtaPct: Math.round(vtaPct * 10) / 10,
          distMm: Math.round(minDist * 10) / 10,
        });
      }
    }
    overlaps.sort((a, b) => b.overlapMm3 - a.overlapMm3);
    lastOverlaps = overlaps;

    // 2. Connectomic Fiber Filtering
    const tractHits = [];
    for (const te of tractEntries) {
      const t = te.meta;
      const near = shapes.filter((v) => boxesMeet(t.bbox, v));
      const bboxHit = near.length > 0;

      const nLines = t.nLines;
      const nPts = t.nPts;
      const colArr = te.colAttr.array;
      const bc = te.baseColor;
      const actLines = Array.from(linesHit(te, near));

      if (bboxHit) {
        let w = 0, next = 0;
        for (let l = 0; l < nLines; l++) {
          const hit = actLines[next] === l;
          if (hit) next++;
          const r = hit ? Math.min(1, bc.r * 1.15 + 0.22) : bc.r * 0.25;
          const g = hit ? Math.min(1, bc.g * 1.15 + 0.22) : bc.g * 0.25;
          const b = hit ? Math.min(1, bc.b * 1.15 + 0.22) : bc.b * 0.25;
          for (let s = 0; s < (nPts - 1) * 2; s++) {
            colArr[w++] = r; colArr[w++] = g; colArr[w++] = b;
          }
        }
        te.colAttr.needsUpdate = true;
      } else if (te.activatedCount > 0) {
        let w = 0;
        for (let s = 0; s < nLines * (nPts - 1) * 2; s++) {
          colArr[w++] = bc.r * 0.45; colArr[w++] = bc.g * 0.45; colArr[w++] = bc.b * 0.45;
        }
        te.colAttr.needsUpdate = true;
      }

      te.activatedLineIndices = actLines;
      te.activatedCount = actLines.length;
      te.activatedPct = Math.round((actLines.length / nLines) * 1000) / 10;

      if (actLines.length > 0) {
        tractHits.push({
          id: t.id, base: t.base, name: t.name, hemi: t.hemi, group: t.group, color: t.color,
          activatedPct: te.activatedPct, activatedLines: actLines.length, totalLines: nLines,
        });
      }
    }
    tractHits.sort((a, b) => b.activatedPct - a.activatedPct);
    lastTractHits = tractHits;

    applyOverlapView();
    rebuildPulseFX();
    updateConnectome();

    const dt = (performance.now() - t0).toFixed(1);
    const activeLead = leads[activeLeadIdx];
    const ac = activeLead ? getActiveLeadCentroid(activeLead) : [0, 0, 0];
    statsEl.innerHTML =
      `<span><i>MNI</i> ${ac[0].toFixed(1)}, ${ac[1].toFixed(1)}, ${ac[2].toFixed(1)} mm</span>` +
      `<span>${overlaps.length} <i>nuclei</i></span><span>${tractHits.length} <i>tracts</i></span><span>${dt} <i>ms</i></span>` +
      (leads.some(vtaPending) ? `<span><i>${shapes.length ? "Updating VTA" : "Solving VTA field"}</i></span>` : "");

    if (syncToPython) {
      clearTimeout(syncTimer);
      syncTimer = setTimeout(() => {
        try {
          // Send lightweight JSON via custom comm message (never POSTs the 31 MB binary traits)
          if (typeof model.send === "function") {
            model.send({
              type: "state_update",
              selected_preset: presetSel.value,
              leads: JSON.parse(JSON.stringify(leads)),
              localization_summary: {
                activeContactMNI: ac.map((x) => Math.round(x * 100) / 100),
                overlappingStructures: overlaps.slice(0, 15),
                activatedTracts: tractHits.slice(0, 20),
                computeMs: parseFloat(dt),
              },
            });
          }
        } catch (_err) {
          // Safe no-op in static/offline web exports
        }
      }, 150);
    }
  }

  let qcInspector = null;
  let referencesView = null;
  const openReferences = (section) => referencesView?.open(section);
  const loadedAtlasSources = (keep = () => true) => atlasCatalog.filter((a) => (a.slug === "focus_2026" || loadedAtlases.has(a.slug)) && keep(a)).map((a) => atlasEntry(a.slug, a.name));

  function syncContactAnnotationsToLeads() {
    for (const ann of annotations) {
      if (!ann.meta || !ann.meta.leadId || !ann.meta.contactId) continue;
      const ld = leads.find((l) => l.id === ann.meta.leadId);
      if (!ld) continue;
      const { list } = getLeadContacts(ld);
      const cObj = list.find((c) => c.id === ann.meta.contactId);
      if (!cObj) continue;
      ann.pos3D = [...cObj.center];
      if (ann.meta.kind === "contact_dist" && ann.pos3DEnd) {
        const d = Math.hypot(
          ann.pos3D[0] - ann.pos3DEnd[0],
          ann.pos3D[1] - ann.pos3DEnd[1],
          ann.pos3D[2] - ann.pos3DEnd[2]
        );
        ann.text = ann.text.replace(/:\s*[\d.]+\s*mm$/, `: ${d.toFixed(2)} mm`);
        const node = annNodes.get(ann.id);
        if (node) {
          const txtEl = node.card.querySelector(".fdbs-ann-text");
          if (txtEl && document.activeElement !== txtEl) txtEl.textContent = ann.text;
        }
      } else if (ann.meta.kind === "contact_dist_summary") {
        const top = findClosestNonActivatedROIs(ann.pos3D, 3);
        const shortLead = ld.id === "left" ? "L" : "R";
        ann.text = top.length
          ? `${shortLead} · ${ann.meta.contactId} Distances — ` + top.map((nr) => `${nr.code}(${nr.hemi}): ${nr.distMm.toFixed(2)} mm`).join(" | ")
          : `${shortLead} · ${ann.meta.contactId}: No nearby non-activated ROIs`;
        const node = annNodes.get(ann.id);
        if (node) {
          const txtEl = node.card.querySelector(".fdbs-ann-text");
          if (txtEl && document.activeElement !== txtEl) txtEl.textContent = ann.text;
        }
      }
    }
  }

  function updateAll(syncToPython = false) {
    rebuildLeads3D();
    rebuildStereotacticHandles();
    syncContactAnnotationsToLeads();
    computeLocalizationAndConnectomics(syncToPython);
    updateMRISlices();
    followPatient();
    if (qcInspector) qcInspector.refreshIfOpen();
    requestVta();
    scheduleVtaCheck();
    scheduleMethodOverlap();
  }

  // ---- Sidebar Rendering ----
  function renderSidebar() {
    tabBody.innerHTML = "";
    onVtaUpdated = null;

    if (overlapView.on && ["atlas", "connectomics"].includes(activeTab)) {
      const note = document.createElement("div");
      note.className = "fdbs-card";
      note.innerHTML = `<div class="fdbs-note">The overlap view is on, so the scene shows only what the VTA reaches. The selections below apply again when it is off.</div><button class="fdbs-btn">Turn off overlap view</button>`;
      note.querySelector("button").addEventListener("click", () => {
        overlapView.on = false; overlapView.solo = null;
        applyOverlapView(); rebuildPulseFX(); rebuildVtaMeshes(); renderSidebar();
      });
      tabBody.appendChild(note);
    }

    if (activeTab === "patient") {
      const upCard = document.createElement("div");
      upCard.className = "fdbs-card";
      upCard.innerHTML = `
        <div class="fdbs-card-title">
          <span>Patient scans</span>
          <span class="fdbs-status-pill">Rust</span>
        </div>
        <div class="fdbs-note">Everything runs in this browser. Patient files never leave your computer.</div>
        <div class="fdbs-row" style="gap:8px;">
          <button class="fdbs-btn" id="p-demo-ct" style="flex:1;" ${patient.busy ? "disabled" : ""}>Demo: post-op CT</button>
          <button class="fdbs-btn" id="p-demo-mri" style="flex:1;" ${patient.busy ? "disabled" : ""}>Demo: post-op MRI</button>
        </div>
        <div class="fdbs-row" style="gap:8px;">
          <button class="fdbs-btn" id="p-save-session" style="flex:1;" title="Save full session (leads, registration, slices, orientation, annotations, view) to JSON">Save session</button>
          <button class="fdbs-btn" id="p-load-session" style="flex:1;" title="Restore a previously saved session file">Load session</button>
        </div>
        <div class="fdbs-file-box">
          <label><b>1. Pre-op MRI</b> <span class="fdbs-note">NIfTI, DICOM, ZIP, NRRD, MGZ</span><br/>${patient.mriVol ? `<span style="color:var(--ok);">${patient.mriVol.name}</span>` : (patient.savedMriName ? `<span style="color:var(--muted);">${patient.savedMriName} (session)</span>` : `<span class="fdbs-note">No scan loaded</span>`)}</label>
          <div class="fdbs-row" style="gap:8px;">
            <input type="file" id="p-mri-file" multiple style="flex:1;min-width:0;"/>
            <button class="fdbs-btn fdbs-btn-sm" id="p-mri-dir-btn" title="Select a folder of DICOM slices">DICOM folder</button>
            <input type="file" id="p-mri-dir" webkitdirectory directory multiple style="display:none;"/>
          </div>
        </div>
        <div class="fdbs-file-box">
          <label><b>2. Post-op CT or MRI</b> <span class="fdbs-note">NIfTI, DICOM, ZIP, NRRD, MGZ</span><br/>${patient.ctVol ? `<span style="color:var(--ok);">${patient.ctVol.name}</span>` : (patient.savedCtName ? `<span style="color:var(--muted);">${patient.savedCtName} (session)</span>` : `<span class="fdbs-note">No scan loaded</span>`)}</label>
          <div class="fdbs-row" style="gap:8px;">
            <input type="file" id="p-ct-file" multiple style="flex:1;min-width:0;"/>
            <button class="fdbs-btn fdbs-btn-sm" id="p-ct-dir-btn" title="Select a folder of DICOM slices">DICOM folder</button>
            <input type="file" id="p-ct-dir" webkitdirectory directory multiple style="display:none;"/>
          </div>
        </div>
        ${patient.normEngine === "synthmorph_custom" ? `
        <div class="fdbs-file-box">
          <label><b>Custom SynthMorph FP16</b> (.onnx): ${patient.onnxModelName ? `<span style="color:var(--ok);">${patient.onnxModelName}</span>` : `<span class="fdbs-note">Select an .onnx file</span>`}</label>
          <input type="file" id="p-onnx-file" accept=".onnx"/>
        </div>` : ""}
      `;
      tabBody.appendChild(upCard);

      const isCT = patient.postopModality === "ct";
      const runCard = document.createElement("div");
      runCard.className = "fdbs-card";
      runCard.innerHTML = `
        <div class="fdbs-card-title"><span>Registration and lead fit</span></div>
        <div class="fdbs-row" style="flex-wrap:nowrap;">
          <span style="white-space:nowrap;flex-shrink:0;">Post-op type</span>
          <div id="p-post-mod-host" style="flex:1;min-width:0;max-width:240px;"></div>
        </div>
        <div class="fdbs-row" style="flex-wrap:nowrap;">
          <span style="white-space:nowrap;flex-shrink:0;">Co-registration</span>
          <div id="p-coreg-eng-host" style="flex:1;min-width:0;max-width:240px;"></div>
        </div>
        <div class="fdbs-row" style="flex-wrap:nowrap;">
          <span style="white-space:nowrap;flex-shrink:0;">Normalization</span>
          <div id="p-norm-eng-host" style="flex:1;min-width:0;max-width:240px;"></div>
        </div>
        <div class="fdbs-note">
          ${patient.normEngine === "synthmorph_builtin"
            ? (patient.builtinOnnxBuffer
                ? `Built-in SynthMorph v3 FP16 cached in RAM (50.7 MB) — nonlinear diffeomorphic warp.`
                : `Built-in Harvard Martinos SynthMorph v3 FP16 (50.7 MB) lazy-loads once on Run &amp; caches locally.`)
            : patient.normEngine === "fireants"
              ? `FireANTs — Riemannian Adam optimization on Diff(Ω) in Rust.`
              : patient.normEngine === "ants_syn"
                ? `ANTs SyN — multi-resolution symmetric diffeomorphic LNCC registration.`
                : patient.normEngine === "elastix"
                  ? `Elastix — Cubic B-Spline FFD + Adaptive Stochastic Gradient Descent (ASGD).`
                  : patient.normEngine === "unigradicon"
                    ? `uniGradICON — bidirectional GradICON inverse-consistency optimization.`
                    : patient.normEngine === "cerebnet"
                      ? `CerebNet (FastSurfer Sub-Seg) — dual-channel intensity + Soft-Dice warp.`
                      : patient.normEngine === "acapulco"
                        ? `ACAPULCO — lobule-constrained diffeomorphic optimization.`
                        : patient.normEngine === "affine12"
                          ? `Fast 3-stage 12-DOF subcortical NMI affine (a few seconds, zero extra download).`
                          : `Upload any custom SynthMorph FP16 <code>.onnx</code> above to run it here.`}
        </div>
        <label class="fdbs-item-check"><input type="checkbox" id="p-bshift" ${patient.brainShiftPass ? "checked" : ""}/> Subcortical brain-shift rigid pass</label>
        ${isCT
          ? `<div class="fdbs-slider-row"><span>CT Metal HU</span><input type="range" id="p-hu" min="1000" max="${(patient.ctVol?.max || 0) > 4500 ? 12000 : 3000}" step="${(patient.ctVol?.max || 0) > 4500 ? 100 : 50}" value="${patient.huThreshold}"/><span class="fdbs-val" id="p-hu-v">${patient.huThreshold}</span></div>`
          : `<div class="fdbs-slider-row"><span>MRI Void</span><input type="range" id="p-void" min="0.08" max="0.50" step="0.02" value="${patient.mriVoidCutoff}"/><span class="fdbs-val" id="p-void-v">${patient.mriVoidCutoff.toFixed(2)}</span></div>`}
        <div class="fdbs-row" style="gap:8px;">
          <button class="fdbs-btn primary" id="p-run-all" style="flex:1;" ${patient.busy || !patient.mriVol ? "disabled" : ""}>${patient.busy ? `<span class="fdbs-spinner-sm"></span>Running…` : `Run full pipeline`}</button>
          <button class="fdbs-btn" id="p-fit-ct" ${patient.busy || !patient.ctVol ? "disabled" : ""}>Auto-fit leads</button>
        </div>
        <div class="fdbs-row" style="gap:8px;">
          <button class="fdbs-btn" id="p-compare-all" style="flex:1;" ${patient.busy || !patient.mriVol ? "disabled" : ""} title="Benchmark all Co-Registration &amp; Normalization engines">Compare all engines</button>
        </div>
        <div class="fdbs-row" style="gap:8px;">
          <button class="fdbs-btn fdbs-btn-qc" id="p-qc-coreg" style="flex:1;white-space:nowrap;" title="Interactive Co-Registration QC (Post-op CT/MRI vs Pre-op MRI)">Co-registration QC</button>
          <button class="fdbs-btn fdbs-btn-qc" id="p-qc-norm" style="flex:1;white-space:nowrap;" title="Interactive Normalization QC (Warped Native MRI/CT vs MNI 7T Template &amp; Atlases)">Normalization QC</button>
        </div>
        ${patient.busy ? `<div class="fdbs-busy-banner" id="p-busy-banner"><span class="fdbs-spinner"></span><span id="p-busy-text">${patient.statusLog}</span></div>` : ""}
        <div class="fdbs-log" id="p-log" ${patient.busy ? `style="display:none;"` : ""}>${patient.statusLog}</div>
        ${(patient.compareCoregResults?.length || patient.compareResults?.length) ? `
        <div style="margin-top:8px;display:flex;flex-direction:column;gap:8px;">
          ${patient.compareCoregResults?.length && patient.compareResults?.length ? `
            <button class="fdbs-btn" id="p-apply-best-pair" style="width:100%;height:auto;min-height:32px;white-space:normal;">Apply recommended pair (${patient.compareCoregResults[0].label} + ${patient.compareResults[0].label})</button>
          ` : ""}
          ${patient.compareCoregResults?.length ? `
          <div class="fdbs-cmp">
            <div class="fdbs-cmp-head">
              <span>1. Co-registration (${patient.postopModality.toUpperCase()} → MRI)</span>
              <span>Ranked by NMI</span>
            </div>
            <table>
              <thead><tr>
                <th>Engine</th>
                <th title="Error for the demo case. For real scans, the offset left between the images, not the true error.">Shift</th>
                <th>NMI</th>
                <th title="The linear step all engines share is computed once and counted for the engine that ran it.">ms</th>
              </tr></thead>
              <tbody>
                ${patient.compareCoregResults.map((row, idx) => `
                  <tr data-cmp-coreg="${row.id}" class="${idx === 0 ? "best" : ""}">
                    <td>${row.label}</td>
                    <td class="${(row.treMm ?? 1) < 0.5 ? "good" : "mid"}">${row.treMm != null ? `${row.treMm.toFixed(2)} mm` : "—"}</td>
                    <td>${row.nmiAfter.toFixed(3)}</td>
                    <td>${row.elapsedMs}</td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>` : ""}
          ${patient.compareResults?.length ? `
          <div class="fdbs-cmp">
            <div class="fdbs-cmp-head">
              <span>2. Normalization (MRI → MNI)</span>
              <span>Ranked by Sub ROI</span>
            </div>
            <table>
              <thead><tr>
                <th>Engine</th>
                <th title="Error for the demo case. For real scans, the offset left between the images, not the true error.">Shift</th>
                <th>NMI</th>
                <th title="The linear step all engines share is computed once and counted for the engine that ran it.">ms</th>
              </tr></thead>
              <tbody>
                ${patient.compareResults.map((row, idx) => `
                  <tr data-cmp-norm="${row.id}" class="${idx === 0 ? "best" : ""}">
                    <td>${row.label}</td>
                    <td class="${(row.treMm ?? 1) < 0.5 ? "good" : "mid"}">${row.treMm != null ? `${row.treMm.toFixed(2)} mm` : "—"}</td>
                    <td>${row.cbNmi.toFixed(3)}</td>
                    <td>${row.elapsedMs}</td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>` : ""}
        </div>` : ""}
      `;
      tabBody.appendChild(runCard);

      const qcCard = document.createElement("div");
      qcCard.className = "fdbs-card";
      qcCard.innerHTML = `
        <div class="fdbs-card-title"><span>Mini-WarpDrive and slice overlay</span></div>
        <div class="fdbs-row" style="flex-wrap:nowrap;">
          <span style="white-space:nowrap;flex-shrink:0;">Slice view</span>
          <div id="p-slice-src-host" style="flex:1;min-width:0;max-width:235px;"></div>
        </div>
        <label class="fdbs-item-check"><input type="checkbox" id="p-show-ct3d" ${patient.showCtArtifact3D ? "checked" : ""}/> Show 3D electrode artifact cloud</label>
        <div class="fdbs-slider-row"><span class="fdbs-math">Δx (mm)</span><input type="range" id="w-dx" min="-5" max="5" step="0.2" value="${patient.warpNudge.dx}"/><span class="fdbs-val" id="wv-dx">${patient.warpNudge.dx.toFixed(1)}</span></div>
        <div class="fdbs-slider-row"><span class="fdbs-math">Δy (mm)</span><input type="range" id="w-dy" min="-5" max="5" step="0.2" value="${patient.warpNudge.dy}"/><span class="fdbs-val" id="wv-dy">${patient.warpNudge.dy.toFixed(1)}</span></div>
        <div class="fdbs-slider-row"><span class="fdbs-math">Δz (mm)</span><input type="range" id="w-dz" min="-5" max="5" step="0.2" value="${patient.warpNudge.dz}"/><span class="fdbs-val" id="wv-dz">${patient.warpNudge.dz.toFixed(1)}</span></div>
        <div class="fdbs-slider-row"><span class="fdbs-math">σ<sub>warp</sub> (mm)</span><input type="range" id="w-sig" min="6" max="30" step="1" value="${patient.warpNudge.sigma}"/><span class="fdbs-val" id="wv-sig">${patient.warpNudge.sigma}</span></div>
        <button class="fdbs-btn" id="w-reset">Reset Mini-WarpDrive</button>
      `;
      tabBody.appendChild(qcCard);
      tabBody.appendChild(sourcesCard([...new Set([patient.coregEngine, patient.normEngine, "leadfit", "warpdrive", "mni"])], "registration", openReferences));

      const setLog = (msg) => {
        patient.statusLog = msg;
        const lEl = runCard.querySelector("#p-log");
        if (lEl) lEl.innerHTML = msg;
        const bEl = runCard.querySelector("#p-busy-text");
        if (bEl) bEl.innerHTML = msg;
      };

      const handlePreopUpload = async (fileList) => {
        if (!fileList || !fileList.length) return;
        patient.busy = true; renderSidebar();
        setLog(`Parsing Pre-op MRI (${fileList.length} file${fileList.length > 1 ? "s" : ""})...`);
        try {
          patient.mriVol = await parseMedicalImageFiles(fileList, (m) => setLog(m));
          setLog(`Loaded Pre-op MRI: <b>${patient.mriVol.name}</b> (${patient.mriVol.shape.join("×")}, ${patient.mriVol.spacing.map((v) => v.toFixed(2)).join("×")} mm). Ready to run pipeline.`);
        } catch (err) { setLog(`Error: ${err.message}`); }
        patient.busy = false; renderSidebar();
      };
      const handlePostopUpload = async (fileList) => {
        if (!fileList || !fileList.length) return;
        patient.busy = true; renderSidebar();
        setLog(`Parsing Post-op scan (${fileList.length} file${fileList.length > 1 ? "s" : ""})...`);
        try {
          patient.ctVol = await parseMedicalImageFiles(fileList, (m) => setLog(m));
          if (patient.isDemo) for (const ld of leads) setLeadModel(ld, DEFAULT_LEAD);
          for (const ld of leads) {
            leadMatch[ld.id] = orientState.results[ld.id] = null;
            ld.modelManual = false;
          }
          patient.isDemo = false;
          patient.postopModality = detectPostopModality(patient.ctVol);
          setLog(`Loaded Post-op (${patient.postopModality.toUpperCase()}): <b>${patient.ctVol.name}</b> (${patient.ctVol.shape.join("×")}, ${patient.ctVol.spacing.map((v) => v.toFixed(2)).join("×")} mm). Ready to run pipeline.`);
        } catch (err) { setLog(`Error: ${err.message}`); }
        patient.busy = false; renderSidebar();
      };
      upCard.querySelector("#p-mri-file").addEventListener("change", (e) => handlePreopUpload(e.target.files));
      upCard.querySelector("#p-save-session").addEventListener("click", () => saveSessionFile());
      upCard.querySelector("#p-load-session").addEventListener("click", () => root.querySelector("#fdbs-session-file").click());
      upCard.querySelector("#p-mri-dir-btn").addEventListener("click", () => upCard.querySelector("#p-mri-dir").click());
      upCard.querySelector("#p-mri-dir").addEventListener("change", (e) => handlePreopUpload(e.target.files));
      upCard.querySelector("#p-ct-file").addEventListener("change", (e) => handlePostopUpload(e.target.files));
      upCard.querySelector("#p-ct-dir-btn").addEventListener("click", () => upCard.querySelector("#p-ct-dir").click());
      upCard.querySelector("#p-ct-dir").addEventListener("change", (e) => handlePostopUpload(e.target.files));

      const onnxInput = upCard.querySelector("#p-onnx-file");
      if (onnxInput) {
        onnxInput.addEventListener("change", async (e) => {
          const f = e.target.files?.[0];
          if (!f) return;
          patient.onnxModelBuffer = await f.arrayBuffer();
          patient.onnxModelName = f.name;
          patient.normEngine = "synthmorph_custom";
          setLog(`Loaded custom ONNX model <b>${f.name}</b> (${(f.size / 1e6).toFixed(1)} MB) for SynthMorph.`);
          renderSidebar();
        });
      }

      const setLeadModel = (ld, model) => { ld.model = model; normalizeActiveContacts(ld); };
      const loadDemo = async (mod) => {
        if (!mniRefVol) { setLog("2mm MNI reference volume not loaded."); return; }
        patient.busy = true; setLog(`Generating synthetic native Pre-op MRI + shifted Post-op ${mod.toUpperCase()} with bilateral STN electrodes...`);
        await new Promise((r) => setTimeout(r, 20));
        const demo = generateSyntheticNativeCase(mniRefVol, mod);
        patient.mriVol = demo.mriVol;
        patient.ctVol = demo.ctVol;
        patient.postopModality = mod;
        patient.isDemo = true;
        for (const ld of leads) setLeadModel(ld, "Boston Vercise Cartesia (1-3-3-1)"); // the lead the demo CT is made with
        patient.busy = false;
        setLog(`Synthetic native <b>Post-op ${mod.toUpperCase()}</b> case loaded. Click <b>Run full pipeline</b> to co-register, normalize and fit the leads.`);
        renderSidebar();
      };
      upCard.querySelector("#p-demo-ct").addEventListener("click", () => loadDemo("ct"));
      upCard.querySelector("#p-demo-mri").addEventListener("click", () => loadDemo("mri"));

      const postModSel = createGlassySelect({
        options: [
          { value: "ct", label: "Post-op CT (Bright > HU)" },
          { value: "mri", label: "Post-op MRI (Dark Void)" },
        ],
        value: patient.postopModality,
        width: "100%",
        onChange: (val) => {
          patient.postopModality = val;
          renderSidebar();
        },
      });
      runCard.querySelector("#p-post-mod-host").appendChild(postModSel.el);

      const coregEngSel = createGlassySelect({
        options: [
          { value: "rigid_6dof", label: "6-DOF Rigid NMI (Recommended)" },
          { value: "ants_syn", label: "ANTs SyN (Rigid + Diffeomorphic)" },
          { value: "fireants", label: "FireANTs (Rigid + Riemannian Adam)" },
          { value: "elastix", label: "Elastix (Rigid + B-Spline ASGD)" },
        ],
        value: ["rigid_6dof", "ants_syn", "fireants", "elastix"].includes(patient.coregEngine) ? patient.coregEngine : "rigid_6dof",
        width: "100%",
        onChange: (val) => {
          patient.coregEngine = val;
          renderSidebar();
        },
      });
      runCard.querySelector("#p-coreg-eng-host").appendChild(coregEngSel.el);

      const normEngSel = createGlassySelect({
        options: [
          { value: "synthmorph_builtin", label: "Built-in SynthMorph FP16 (1 to 2 min)" },
          { value: "fireants", label: "FireANTs (Riemannian Adam)" },
          { value: "ants_syn", label: "ANTs SyN (Diffeomorphic)" },
          { value: "elastix", label: "Elastix (B-Spline ASGD)" },
          { value: "unigradicon", label: "uniGradICON (Inverse-Consistent)" },
          { value: "cerebnet", label: "CerebNet (FastSurfer)" },
          { value: "acapulco", label: "ACAPULCO (Lobule-Constrained)" },
          { value: "affine12", label: "12-DOF Subcortical Affine" },
          { value: "synthmorph_custom", label: "Custom Local .onnx Model" },
        ],
        value: patient.normEngine,
        width: "100%",
        onChange: (val) => {
          patient.normEngine = val;
          renderSidebar();
        },
      });
      runCard.querySelector("#p-norm-eng-host").appendChild(normEngSel.el);
      runCard.querySelector("#p-bshift").addEventListener("change", (e) => { patient.brainShiftPass = e.target.checked; });
      if (isCT) {
        runCard.querySelector("#p-hu").addEventListener("input", (e) => {
          patient.huThreshold = parseInt(e.target.value, 10);
          runCard.querySelector("#p-hu-v").textContent = patient.huThreshold;
        });
      } else {
        runCard.querySelector("#p-void").addEventListener("input", (e) => {
          patient.mriVoidCutoff = parseFloat(e.target.value);
          runCard.querySelector("#p-void-v").textContent = patient.mriVoidCutoff.toFixed(2);
        });
      }

      runCard.querySelector("#p-run-all").addEventListener("click", async () => {
        if (!patient.mriVol || !mniRefVol) return;
        patient.busy = true; renderSidebar();
        const lines = [];
        try {
          // Alignment and brain mapping run in background workers, so they can go at the same time
          const coregJob = patient.ctVol && coregisterCTtoMRI(
            patient.ctVol,
            patient.mriVol,
            patient.brainShiftPass,
            (m) => setLog(m),
            patient.postopModality,
            { method: patient.coregEngine }
          );
          if (coregJob) coregJob.catch(() => {}); // reported where it is awaited below
          let onnxBuf = null;
          if (patient.normEngine === "synthmorph_builtin") {
            if (!patient.builtinOnnxBuffer) {
              const modelUrl = new URL("../models/synthmorph_fp16.onnx", import.meta.url).href;
              setLog("Downloading built-in SynthMorph v3 FP16 (50.7 MB, cached after first load)...");
              const resp = await fetch(modelUrl);
              if (!resp.ok) throw new Error(`Failed to fetch built-in SynthMorph model (HTTP ${resp.status})`);
              const total = parseInt(resp.headers.get("content-length") || "53162000", 10);
              if (resp.body && resp.body.getReader) {
                const reader = resp.body.getReader();
                const chunks = [];
                let received = 0;
                while (true) {
                  const { done, value } = await reader.read();
                  if (done) break;
                  chunks.push(value);
                  received += value.byteLength;
                  const pct = Math.min(100, Math.round((received / Math.max(1, total)) * 100));
                  setLog(`Downloading built-in SynthMorph v3 FP16: ${(received / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB (${pct}%)...`);
                }
                const merged = new Uint8Array(received);
                let off = 0;
                for (const c of chunks) { merged.set(c, off); off += c.byteLength; }
                patient.builtinOnnxBuffer = merged.buffer;
              } else {
                patient.builtinOnnxBuffer = await resp.arrayBuffer();
              }
            }
            onnxBuf = patient.builtinOnnxBuffer;
          } else if (patient.normEngine === "synthmorph_custom" && patient.onnxModelBuffer) {
            onnxBuf = patient.onnxModelBuffer;
          }

          const normJob = normalizeMRItoMNI(
            patient.mriVol,
            mniRefVol,
            { method: patient.normEngine, onnxModelBuffer: onnxBuf },
            (m) => setLog(m)
          );
          const [cr, nr] = await Promise.all([coregJob, normJob]);
          if (cr) {
            patient.coregRes = cr;
            patient.mriToCtMat = cr.mriToCtMat;
            patient.coregWarpField = cr.coregWarpField || null;
            lines.push(`<b>1. Co-reg ${patient.postopModality.toUpperCase()}→MRI</b> (${cr.engine || "6-DOF Rigid NMI"}): NMI ${cr.nmiBefore}→${cr.nmiAfter}${registrationErr(cr.tre)} (${cr.elapsedMs} ms)`);
          }
          patient.normRes = nr;
          patient.mniToNativeMriMat = nr.mniToNativeMriMat;
          patient.warpField = nr.warpField || null;
          lines.push(`<b>2. Norm MRI→MNI</b> (${nr.engine}): NMI ${nr.nmiBefore}→${nr.nmiAfter}${registrationErr(nr.tre)} (${nr.elapsedMs} ms)`);

          patient.sliceSource = patient.ctVol ? "blend" : "patient_mri";
          showSlices2D = true;
          root.querySelector("#fdbs-toggle-2d").classList.add("active");
          root.querySelector("#fdbs-slices-strip").classList.remove("hidden");
          onResize();

          setLog(`Resampling warped volumes & reconstructing ${patient.postopModality.toUpperCase()} electrodes...`);
          await new Promise((r) => setTimeout(r, 15));
          refreshPatientWarpedVolumes(true);

          if (patient.leadRes) {
            const L = patient.leadRes.left, R = patient.leadRes.right;
            lines.push(`<b>3. ${patient.postopModality.toUpperCase()} Auto-Fit</b>: L=${L ? `(${L.tip.join(", ")})` : "none"}, R=${R ? `(${R.tip.join(", ")})` : "none"}`);
            // QC: flag fits where no clean straight shaft was found (fit fell back to all thresholded voxels)
            const weak = [["L", L], ["R", R]].filter(([, f]) => f && f.robust === false).map(([s]) => s);
            if (weak.length) {
              lines.push(`<span style="color:var(--warn)">QC: no clean straight shaft found for ${weak.join(" &amp; ")} — fit may include wires/bone. Check slices and adjust the HU threshold or place the lead manually.</span>`);
            }
          }
          // Auto-run DiODe v2 directional orientation if Post-op CT is present
          if (patient.ctVol && patient.postopModality === "ct") {
            const mniToPost = mat4Mul(patient.mriToCtMat, patient.mniToNativeMriMat);
            const oParts = [], mParts = [];
            for (const ld of leads) {
              const fitted = patient.leadRes?.[ld.id];
              if (!ld.enabled || !fitted) continue;
              matchLeadModel(ld);
              mParts.push(`${ld.id === "left" ? "L" : "R"}: ${leadMatchText(ld)}`);
            }
            if (mParts.length) lines.push(`<b>4. Lead model</b>: ${mParts.join(" ")}`);
            for (const ld of leads) {
              const ms = LEAD_MARKER_SPECS[ld.model];
              if (!ld.enabled) continue;
              if (!ms?.directional) {
                orientState.results[ld.id] = null;
                ld.rotDeg = 0;
                continue;
              }
              const ctOrientMethod = ["gantry_forward_rust", "template_ncc_rust", "diode_v3_rust", "diode_v2", "com"].includes(orientState.method)
                ? orientState.method
                : "gantry_forward_rust";
              const oRes = estimateLeadOrientationCT(patient.ctVol, mniToPost, ld, {
                method: ctOrientMethod,
                warpNudge: patient.warpNudge,
                warpField: patient.postopWarpField || patient.warpField,
              });
              orientState.results[ld.id] = oRes;
              ld.rotDeg = oRes.angleDeg;
              const uTag = oRes.uncertaintyDeg != null ? `±${oRes.uncertaintyDeg}°` : "";
              oParts.push(`${ld.id === "left" ? "L" : "R"}=${oRes.angleDeg > 0 ? "+" : ""}${oRes.angleDeg}° (${oRes.confidence}%${uTag ? `, ${uTag}` : ""})`);
            }
            updateAll(true);
            if (oParts.length) {
              lines.push(`<b>5. 3D Gantry Orientation</b>: ${oParts.join(", ")} — inspect in <b>Orient</b> tab`);
            }
          }
          patient.statusLog = lines.join("<br/>");
          if (patient.leadRes?.left || patient.leadRes?.right) setContactsView(true);
          if (viewMode !== "atlas") ensureNative();
        } catch (err) {
          patient.statusLog = `Pipeline error: ${err.message}`;
        }
        patient.busy = false;
        renderSidebar();
      });

      runCard.querySelector("#p-fit-ct").addEventListener("click", () => {
        if (!patient.ctVol) return;
        refreshPatientWarpedVolumes(true);
        const L = patient.leadRes?.left, R = patient.leadRes?.right;
        const crit = patient.postopModality === "ct" ? `>${patient.huThreshold} HU` : `void<${patient.mriVoidCutoff.toFixed(2)}`;
        setLog(`${patient.postopModality.toUpperCase()} Auto-Fit (${crit}): Left=${L ? `(${L.tip.join(", ")})` : "none"}, Right=${R ? `(${R.tip.join(", ")})` : "none"}`);
      });

      runCard.querySelector("#p-qc-coreg")?.addEventListener("click", () => qcInspector?.open("coreg"));
      runCard.querySelector("#p-qc-norm")?.addEventListener("click", () => qcInspector?.open("norm"));

      runCard.querySelector("#p-compare-all").addEventListener("click", async () => {
        if (!patient.mriVol || !mniRefVol) return;
        patient.busy = true;
        renderSidebar();
        try {
          const summaryParts = [];
          const [cCmp, nCmp] = await Promise.all([
            patient.ctVol && benchmarkCoregistrationEngines(
              patient.ctVol,
              patient.mriVol,
              patient.brainShiftPass,
              patient.postopModality,
              (m) => setLog(m)
            ),
            benchmarkNormalizationEngines(
              patient.mriVol,
              mniRefVol,
              { synthMorphBuffer: patient.builtinOnnxBuffer || null },
              (m) => setLog(m)
            ),
          ]);
          if (cCmp) {
            patient.compareCoregResults = cCmp;
            if (cCmp[0]) summaryParts.push(`Best Co-Reg: <b>${cCmp[0].label}</b> (NMI ${cCmp[0].nmiAfter.toFixed(3)}, ${cCmp[0].elapsedMs} ms)`);
          }
          patient.compareResults = nCmp;
          if (nCmp[0]) summaryParts.push(`Best Norm: <b>${nCmp[0].label}</b> (Sub NMI ${nCmp[0].cbNmi.toFixed(3)}, Sub NCC ${nCmp[0].cbNcc.toFixed(3)}, ${nCmp[0].elapsedMs} ms)`);
          patient.statusLog = summaryParts.join("<br/>") || "Comparison complete.";
        } catch (err) {
          patient.statusLog = `Comparison error: ${err.message}`;
        }
        patient.busy = false;
        renderSidebar();
      });

      runCard.querySelector("#p-apply-best-pair")?.addEventListener("click", () => {
        const bestC = patient.compareCoregResults?.[0];
        const bestN = patient.compareResults?.[0];
        if (bestC?.coregResult) {
          patient.coregEngine = bestC.id;
          patient.coregRes = bestC.coregResult;
          patient.mriToCtMat = bestC.coregResult.mriToCtMat;
          patient.coregWarpField = bestC.coregResult.coregWarpField || null;
        }
        if (bestN?.normResult) {
          patient.normEngine = bestN.id;
          patient.normRes = bestN.normResult;
          patient.mniToNativeMriMat = bestN.normResult.mniToNativeMriMat;
          patient.warpField = bestN.normResult.warpField || null;
        }
        refreshPatientWarpedVolumes(Boolean(patient.ctVol));
        patient.statusLog = `Applied recommended pair: <b>${bestC?.label || patient.coregEngine}</b> + <b>${bestN?.label || patient.normEngine}</b>.`;
        renderSidebar();
      });

      runCard.querySelectorAll("[data-cmp-coreg]").forEach((tr) => {
        tr.addEventListener("click", () => {
          const row = patient.compareCoregResults?.find((r) => r.id === tr.dataset.cmpCoreg);
          if (!row?.coregResult) return;
          patient.coregEngine = row.id;
          patient.coregRes = row.coregResult;
          patient.mriToCtMat = row.coregResult.mriToCtMat;
          patient.coregWarpField = row.coregResult.coregWarpField || null;
          refreshPatientWarpedVolumes(Boolean(patient.ctVol));
          renderSidebar();
        });
      });

      runCard.querySelectorAll("[data-cmp-norm]").forEach((tr) => {
        tr.addEventListener("click", () => {
          const row = patient.compareResults?.find((r) => r.id === tr.dataset.cmpNorm);
          if (!row?.normResult) return;
          patient.normEngine = row.id;
          patient.normRes = row.normResult;
          patient.mniToNativeMriMat = row.normResult.mniToNativeMriMat;
          patient.warpField = row.normResult.warpField || null;
          refreshPatientWarpedVolumes(Boolean(patient.ctVol));
          renderSidebar();
        });
      });

      const sliceSrcSel = createGlassySelect({
        options: [
          { value: "7t", label: "7T Ex Vivo MNI Template" },
          { value: "patient_mri", label: "Warped Patient MRI" },
          { value: "patient_ct", label: "Warped Post-op CT / MRI" },
          { value: "blend", label: "Pre-op + Post-op Blend" },
        ],
        value: patient.sliceSource,
        width: "100%",
        openUp: true,
        onChange: (val) => {
          patient.sliceSource = val;
          updateMRISlices();
        },
      });
      qcCard.querySelector("#p-slice-src-host").appendChild(sliceSrcSel.el);
      qcCard.querySelector("#p-show-ct3d").addEventListener("change", (e) => {
        patient.showCtArtifact3D = e.target.checked;
        ctArtifactGroup.children.forEach((c) => { c.visible = patient.showCtArtifact3D; });
      });

      const bindWarp = (id, vid, key) => {
        qcCard.querySelector(id).addEventListener("input", (e) => {
          const val = parseFloat(e.target.value);
          patient.warpNudge[key] = val;
          qcCard.querySelector(vid).textContent = key === "sigma" ? `${val}` : val.toFixed(1);
          refreshPatientWarpedVolumes(false);
        });
      };
      bindWarp("#w-dx", "#wv-dx", "dx");
      bindWarp("#w-dy", "#wv-dy", "dy");
      bindWarp("#w-dz", "#wv-dz", "dz");
      bindWarp("#w-sig", "#wv-sig", "sigma");
      qcCard.querySelector("#w-reset").addEventListener("click", () => {
        patient.warpNudge = { cx: 0, cy: -13, cz: -6, dx: 0, dy: 0, dz: 0, sigma: 14 };
        refreshPatientWarpedVolumes(false);
        renderSidebar();
      });
      return;
    }

    if (activeTab === "localization") {
      const lead = leads[activeLeadIdx];
      const activeSet = new Set(normalizeActiveContacts(lead));
      const { spec, list: contactList } = getLeadContacts(lead);
      if (!selectedContactId || !contactList.some((c) => c.id === selectedContactId)) {
        selectedContactId = lead.activeContacts[0] || (contactList[0] ? contactList[0].id : "C0");
      }
      const ac = getActiveLeadCentroid(lead);

      // Build visual electrode contact matrix (top contact first, C0 last)
      const matrixRows = [];
      for (let lvl = spec.levels.length - 1; lvl >= 0; lvl--) {
        if (spec.levels[lvl] === "ring") {
          const cid = `C${lvl}`;
          matrixRows.push(
            `<div class="fdbs-contact-level ring"><button class="fdbs-pill ${activeSet.has(cid) ? "active" : ""}" data-cid="${cid}">${cid} (Ring)</button></div>`
          );
        } else {
          matrixRows.push(
            `<div class="fdbs-contact-level seg">${SEG_ANGLES.map((s) => {
              const cid = `C${lvl}${s.suffix}`;
              return `<button class="fdbs-pill ${activeSet.has(cid) ? "active" : ""}" data-cid="${cid}">${cid}</button>`;
            }).join("")}</div>`
          );
        }
      }

      const ctrlCard = document.createElement("div");
      ctrlCard.className = "fdbs-card";
      ctrlCard.innerHTML = `
        <div class="fdbs-card-title">
          <span>Electrode and steering</span>
          <label class="fdbs-check-label">
            <input type="checkbox" id="fdbs-lead-en" ${lead.enabled ? "checked" : ""}/> Enabled
          </label>
        </div>
        <div class="fdbs-row">
          <div style="display:flex;gap:8px;flex:1;">
            ${leads.map((l, i) => `<button class="fdbs-btn ${i === activeLeadIdx ? "active" : ""}" data-lidx="${i}" style="flex:1;">${l.label}</button>`).join("")}
          </div>
        </div>
        <div class="fdbs-row" style="flex-wrap:nowrap;">
          <span style="white-space:nowrap;flex-shrink:0;">Model</span>
          <div id="fdbs-lead-model-host" style="flex:1;min-width:0;max-width:265px;"></div>
        </div>
        <div class="fdbs-note">
          Select contacts here or on the 3D lead<br/>
          <span class="fdbs-math"><b>p</b><sub>act</sub> = (${ac[0].toFixed(1)}, ${ac[1].toFixed(1)}, ${ac[2].toFixed(1)}) mm</span>
        </div>
        <div class="fdbs-contact-matrix">${matrixRows.join("")}</div>
        <div class="fdbs-slider-row"><span class="fdbs-math">x<sub>tip</sub> (mm)</span><input type="range" id="s-x" min="-32" max="32" step="0.2" value="${lead.tip[0]}"/><span class="fdbs-val" id="v-x">${lead.tip[0].toFixed(1)}</span></div>
        <div class="fdbs-slider-row"><span class="fdbs-math">y<sub>tip</sub> (mm)</span><input type="range" id="s-y" min="-35" max="18" step="0.2" value="${lead.tip[1]}"/><span class="fdbs-val" id="v-y">${lead.tip[1].toFixed(1)}</span></div>
        <div class="fdbs-slider-row"><span class="fdbs-math">z<sub>tip</sub> (mm)</span><input type="range" id="s-z" min="-22" max="14" step="0.2" value="${lead.tip[2]}"/><span class="fdbs-val" id="v-z">${lead.tip[2].toFixed(1)}</span></div>
        <div class="fdbs-slider-row"><span class="fdbs-math">θ<sub>ring</sub> (°)</span><input type="range" id="s-ring" min="25" max="90" step="1" value="${lead.ringDeg}"/><span class="fdbs-val" id="v-ring">${lead.ringDeg}°</span></div>
        <div class="fdbs-slider-row"><span class="fdbs-math">φ<sub>arc</sub> (°)</span><input type="range" id="s-arc" min="-40" max="40" step="1" value="${lead.arcDeg}"/><span class="fdbs-val" id="v-arc">${lead.arcDeg}°</span></div>
        <div class="fdbs-slider-row"><span class="fdbs-math">α<sub>rot</sub> (°)</span><input type="range" id="s-rot" min="-180" max="180" step="5" value="${lead.rotDeg || 0}"/><span class="fdbs-val" id="v-rot">${lead.rotDeg || 0}°</span></div>
        <div class="fdbs-slider-row"><span class="fdbs-math">I (mA)</span><input type="range" id="s-amp" min="0.5" max="6.0" step="0.1" value="${lead.amplitudeMa}"/><span class="fdbs-val" id="v-amp">${lead.amplitudeMa.toFixed(1)} mA</span></div>
      `;
      tabBody.appendChild(ctrlCard);

      // Interconnected Selected Contact Distance Annotations Card (matches CerebelFixel)
      const selCObj = contactList.find((c) => c.id === selectedContactId) || contactList[0];
      const selCPos = selCObj ? selCObj.center : ac;
      const selNearRois = findClosestNonActivatedROIs(selCPos, 4);
      const hasDistSummary = Boolean(findContactAnnotation(lead.id, selectedContactId, "contact_dist_summary", null));
      const leadAnnCount = annotations.filter((a) => a.meta?.leadId === lead.id && a.meta?.contactId === selectedContactId).length;

      const annCard = document.createElement("div");
      annCard.className = "fdbs-card";
      annCard.innerHTML = `
        <div class="fdbs-card-title">
          <span>Contact distances (${lead.id === "left" ? "L" : "R"} · ${selectedContactId})</span>
          ${leadAnnCount > 0 ? `<button class="fdbs-btn fdbs-btn-sm" id="fdbs-clear-c-anns">Clear (${leadAnnCount})</button>` : ""}
        </div>
        <div class="fdbs-row" style="gap:4px;flex-wrap:wrap;">
          ${contactList.map((c) => `<button class="fdbs-btn fdbs-btn-sm ${c.id === selectedContactId ? "active" : ""}" data-ann-cid="${c.id}" style="flex:1;padding:0 4px;">${c.id}</button>`).join("")}
        </div>
        <div class="fdbs-row" style="gap:8px;">
          <button class="fdbs-btn ${hasDistSummary ? "active" : ""}" id="fdbs-pin-contact-dist-sum" style="flex:1;">${hasDistSummary ? `Distance card pinned (${selectedContactId})` : `Pin ${selectedContactId} distance card`}</button>
        </div>
        <div class="fdbs-note">Distance to each nearby structure</div>
        <div style="display:flex;flex-direction:column;gap:4px;" id="fdbs-c-dist-list">
          ${selNearRois.length ? selNearRois.map((nr, i) => {
            const pinned = Boolean(findContactAnnotation(lead.id, selectedContactId, "contact_dist", nr.id));
            return `
              <div class="fdbs-row" style="gap:8px;">
                <span style="display:inline-flex;align-items:center;gap:8px;min-width:0;flex:1;overflow:hidden;">
                  <span class="fdbs-dot" style="background:${nr.color};flex-shrink:0;"></span>
                  <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:12px;">${nr.name} (${nr.hemi})</span>
                </span>
                <span class="fdbs-math" style="font-size:12px;white-space:nowrap;">${nr.distMm.toFixed(2)} mm</span>
                <button class="fdbs-btn fdbs-btn-sm ${pinned ? "active" : ""}" data-pin-dist-idx="${i}" style="width:56px;">${pinned ? "Pinned" : "Pin"}</button>
              </div>
            `;
          }).join("") : `<div style="font-size:12px;color:var(--muted);">No nearby non-activated structures</div>`}
        </div>
      `;
      tabBody.appendChild(annCard);

      annCard.querySelectorAll("[data-ann-cid]").forEach((btn) => {
        btn.addEventListener("click", () => {
          selectedContactId = btn.dataset.annCid;
          renderSidebar();
        });
      });
      annCard.querySelector("#fdbs-pin-contact-dist-sum")?.addEventListener("click", () => {
        toggleContactDistanceSummaryAnnotation(lead, selectedContactId, selCPos, selNearRois);
      });
      annCard.querySelectorAll("[data-pin-dist-idx]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const nr = selNearRois[parseInt(btn.dataset.pinDistIdx, 10)];
          if (nr) toggleContactDistanceAnnotation(lead, selectedContactId, selCPos, nr);
        });
      });
      annCard.querySelector("#fdbs-clear-c-anns")?.addEventListener("click", () => {
        const toDel = annotations.filter((a) => a.meta?.leadId === lead.id && a.meta?.contactId === selectedContactId).map((a) => a.id);
        toDel.forEach(removeAnnotation);
      });

      const ovCard = document.createElement("div");
      ovCard.className = "fdbs-card";
      ovCard.innerHTML = `<div class="fdbs-card-title"><span>Structures in the VTA</span><span id="fdbs-ov-n"></span></div><div id="fdbs-ov-list"></div>`;
      tabBody.appendChild(ovCard);
      tabBody.appendChild(sourcesCard([...loadedAtlasSources(), "o_leads"], "atlases", openReferences));
      const ovList = ovCard.querySelector("#fdbs-ov-list");

      const fillOverlapList = () => {
        ovCard.querySelector("#fdbs-ov-n").textContent = `${lastOverlaps.length} hits`;
        if (lastOverlaps.length === 0) {
          ovList.innerHTML = `<div style="font-size:12px;color:var(--muted);">No FOCUS nuclei in the active VTA</div>`;
          return;
        }
        ovList.innerHTML = lastOverlaps.slice(0, 10).map((o) => `
          <div class="fdbs-bar-item">
            <div class="fdbs-bar-head">
              <span style="display:flex;align-items:center;gap:8px;font-weight:500;">
                <span class="fdbs-dot" style="background:${o.color}"></span>
                ${o.code} <span style="color:var(--muted);font-weight:400;">(${o.hemi})</span>
              </span>
              <span class="fdbs-math">${o.vtaPct}% · ${o.overlapMm3} mm<sup>3</sup></span>
            </div>
            <div class="fdbs-bar-track"><div class="fdbs-bar-fill" style="width:${Math.min(100, o.vtaPct)}%;background:${o.color}"></div></div>
          </div>
        `).join("");
      };
      fillOverlapList();
      onVtaUpdated = fillOverlapList;

      ctrlCard.querySelectorAll("[data-lidx]").forEach((btn) => {
        btn.addEventListener("click", () => {
          activeLeadIdx = parseInt(btn.dataset.lidx, 10);
          const c = getActiveLeadCentroid(leads[activeLeadIdx]);
          slicePos = { x: c[0], y: c[1], z: c[2] };
          updateAll(false);
          renderSidebar();
        });
      });
      ctrlCard.querySelector("#fdbs-lead-en").addEventListener("change", (e) => {
        lead.enabled = e.target.checked;
        updateAll(true);
        fillOverlapList();
      });
      const leadModelSel = createGlassySelect({
        options: Object.keys(LEAD_MODELS).map((m) => ({ value: m, label: m })),
        value: lead.model,
        width: "100%",
        onChange: (val) => {
          lead.model = val;
          lead.modelManual = true;
          orientState.results[lead.id] = null; // read with the marker layout of the old model
          normalizeActiveContacts(lead);
          updateAll(true);
          renderSidebar();
        },
      });
      ctrlCard.querySelector("#fdbs-lead-model-host").appendChild(leadModelSel.el);
      ctrlCard.querySelectorAll("[data-cid]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const cid = btn.dataset.cid;
          const idx = lead.activeContacts.indexOf(cid);
          if (idx >= 0) {
            if (lead.activeContacts.length > 1) lead.activeContacts.splice(idx, 1);
          } else {
            lead.activeContacts.push(cid);
          }
          const c = getActiveLeadCentroid(lead);
          slicePos = { x: c[0], y: c[1], z: c[2] };
          updateAll(true);
          renderSidebar();
        });
      });

      const bindSlider = (id, vid, suffix, onChange) => {
        const sEl = ctrlCard.querySelector(id);
        const vEl = ctrlCard.querySelector(vid);
        sEl.addEventListener("input", () => {
          const val = parseFloat(sEl.value);
          vEl.textContent = suffix === "°" ? `${val}°` : `${val.toFixed(1)}${suffix}`;
          onChange(val);
          const c = getActiveLeadCentroid(lead);
          slicePos = { x: c[0], y: c[1], z: c[2] };
          updateAll(true);
          fillOverlapList();
        });
      };
      bindSlider("#s-x", "#v-x", "", (v) => { lead.tip[0] = v; });
      bindSlider("#s-y", "#v-y", "", (v) => { lead.tip[1] = v; });
      bindSlider("#s-z", "#v-z", "", (v) => { lead.tip[2] = v; });
      bindSlider("#s-ring", "#v-ring", "°", (v) => { lead.ringDeg = v; });
      bindSlider("#s-arc", "#v-arc", "°", (v) => { lead.arcDeg = v; });
      bindSlider("#s-rot", "#v-rot", "°", (v) => { lead.rotDeg = v; });
      bindSlider("#s-amp", "#v-amp", " mA", (v) => {
        lead.amplitudeMa = v;
        lead.vtaRadiusMm = ampToVtaRadius(v);
        const st = ensureStim(lead);
        st.volts = Math.round(v * st.ohm) / 1000;
      });

    } else if (activeTab === "vta") {
      const lead = leads[activeLeadIdx] || leads[0];
      onVtaUpdated = renderVtaPanel(tabBody, {
        lead, leads, activeLeadIdx, spec: vtaSpec(lead), model: vtaModel, benchmark: vtaBenchmark, overlapOn: overlapView.on,
        select: createGlassySelect,
        result: () => (lead.enabled ? vtaResults.get(lead.id) : null),
        pending: () => vtaPending(lead),
        error: () => vtaErrors.get(lead.id) || null,
        comparison: () => (vtaCheck.key === vtaCheckKey(lead) ? vtaCheck : { rows: null, progress: null }),
        onLead: (i) => {
          activeLeadIdx = i;
          const c = getActiveLeadCentroid(leads[i]);
          slicePos = { x: c[0], y: c[1], z: c[2] };
          updateAll(false);
          renderSidebar();
        },
        onStim: () => updateAll(true),
        onModel: () => updateAll(true),
        rerender: () => {
          const top = tabBody.scrollTop;
          renderSidebar();
          tabBody.scrollTop = top;
        },
      });
      scheduleVtaCheck();

    } else if (activeTab === "overlap") {
      const nameOf = (slug) => atlasCatalog.find((a) => a.slug === slug)?.name || slug;
      const shown = (m) => visibleHemi[m.hemi] && !overlapView.hidden.has(atlasOf(m));
      const base = (m) => ({ key: overlapKey(m), atlas: atlasOf(m), atlasName: nameOf(atlasOf(m)), name: m.name, hemi: { lh: "left", rh: "right" }[m.hemi] || "", color: m.color });
      const keepScroll = (fn) => { const top = tabBody.scrollTop; fn(); tabBody.scrollTop = top; };
      onVtaUpdated = renderOverlapPanel(tabBody, {
        view: overlapView,
        select: createGlassySelect,
        method: () => vtaModel.method,
        atlases: () => [...loadedAtlases].map((slug) => ({ slug, name: nameOf(slug) })),
        hasLead: () => leads.some((l) => l.enabled),
        pending: () => leads.some(vtaPending),
        error: () => leads.some((l) => l.enabled && vtaErrors.has(l.id)),
        rois: () => structEntries.filter((e) => e.overlap && visibleHemi[e.meta.hemi]).sort((a, b) => b.overlap.mm3 - a.overlap.mm3)
          .map((e) => ({ ...base(e.meta), name: e.meta.name || e.meta.code, pct: e.overlap.structPct, value: `${e.overlap.structPct.toFixed(1)}% · ${e.overlap.mm3.toFixed(1)} mm³` })),
        tracts: () => tractEntries.filter((te) => te.activatedCount > 0 && visibleHemi[te.meta.hemi]).sort((a, b) => b.activatedPct - a.activatedPct)
          .map((te) => ({ ...base(te.meta), pct: te.activatedPct, value: `${te.activatedPct}%` })),
        byMethod: () => (methodOverlap.key === methodOverlapKey() ? methodOverlap.rows : []).map((r) => {
          const hits = r.hits.filter((h) => shown(h.m));
          return { id: r.id, volume: r.volume, error: r.error, keys: new Set(hits.map((h) => overlapKey(h.m))), nRois: hits.filter((h) => h.roi).length, nTracts: hits.filter((h) => !h.roi).length };
        }),
        onMethod: (id) => { vtaModel.method = id; updateAll(true); keepScroll(renderSidebar); },
        onView: () => { applyOverlapView(); rebuildPulseFX(); },
        onMoreAtlases: () => root.querySelector('.fdbs-tab[data-tab="atlas"]').click(),
      });
      tabBody.appendChild(sourcesCard(loadedAtlasSources((a) => !overlapView.hidden.has(a.slug)), "atlases", openReferences));
      scheduleMethodOverlap();

    } else if (activeTab === "orientation") {
      const lead = leads[activeLeadIdx] || leads[0];
      const lid = lead.id;
      const mSpec = LEAD_MARKER_SPECS[lead.model] || { directional: false, markerDistMm: 10.75, label: "Unknown" };
      const hasManualDist = orientState.markerDistOverride[lid] != null;
      const curDist = orientState.markerDistOverride[lid] ?? (orientState.results[lid]?.markerDistMm || mSpec.markerDistMm || 10.75);
      const hasCT = Boolean(patient.ctVol && patient.postopModality === "ct");
      const hasPostMRI = Boolean(patient.ctVol && patient.postopModality === "mri");
      const ctRes = orientState.results[lid];

      const METHOD_INFO = {
        gantry_forward_rust: {
          title: "3D Gantry Forward-CT + Bayesian Multi-Level",
          needs: "Post-op CT (12-bit or 16-bit Extended-HU) + reconstructed lead trajectory; works at any lead tilt (tested from 5° to 88°).",
          accuracy: "usually within 5° on simulated scans; errors above 20° do occur with strong streaks",
          ambiguity: "resolved by one Bayesian fit of wire, contacts, marker and metal streaks.",
        },
        template_ncc_rust: {
          title: "3D Template-NCC (Marker + Streak Model)",
          needs: "Thin-slice Post-op CT (≤ 1.0 mm) + reconstructed lead trajectory.",
          accuracy: "±1.5–3° (sub-degree peak refinement)",
          ambiguity: "180° resolved jointly via C-marker COM + asymmetric streak template.",
        },
        diode_v3_rust: {
          title: "CT DiODe v3 (Multi-Slice Streak FFT + COM)",
          needs: "Thin-slice Post-op CT (≤ 1.0 mm) + reconstructed lead trajectory.",
          accuracy: "±3–6° across multiple perpendicular slices",
          ambiguity: "180° resolved via weighted multi-slice COM + harmonic phase.",
        },
        diode_v2: {
          title: "CT DiODe v2 (Streak FFT + COM)",
          needs: "Thin-slice Post-op CT (≤ 1.0 mm, non-MAR bone/head kernel) + reconstructed lead trajectory.",
          accuracy: "±5–10° (when CT polar angle θ < 35°)",
          ambiguity: "180° resolved via COM + asymmetric streak phase; verify with Flip 180°.",
        },
        com: {
          title: "CT Center-of-Mass (COM Core)",
          needs: "Standard Post-op CT (≤ 1.5 mm; works even when MAR suppresses outer streaks).",
          accuracy: "±8–15° (depends on marker SNR)",
          ambiguity: "Core centroid points directly toward solid side of C-marker (Seg A).",
        },
        xray: {
          title: "Dual-Plane X-Ray / Fluoroscopy",
          needs: "Post-op AP & Lateral stereotactic X-ray / fluoroscopy showing the radiopaque marker silhouette.",
          accuracy: "±3–6° (gold-standard 180° disambiguation)",
          ambiguity: "Zero 180° ambiguity when both AP and Lateral projections are observed.",
        },
        manual: {
          title: "Intraoperative / Manual Reference",
          needs: "Surgical implantation note (e.g., marker oriented 0° Anterior) or visual anatomical alignment.",
          accuracy: "Operator-defined",
          ambiguity: "Direct interactive dial or preset angle.",
        },
      };
      const CT_ORIENT_METHODS = ["gantry_forward_rust", "template_ncc_rust", "diode_v3_rust", "diode_v2", "com"];
      const isCTOrientMethod = CT_ORIENT_METHODS.includes(orientState.method);
      const mInfo = METHOD_INFO[orientState.method] || METHOD_INFO.gantry_forward_rust;

      // Card 1: Lead, Method & Required Data Matrix
      const cfgCard = document.createElement("div");
      cfgCard.className = "fdbs-card";
      cfgCard.innerHTML = `
        <div class="fdbs-card-title">
          <span>Lead orientation</span>
          <span class="fdbs-status-pill">${mSpec.directional ? "Directional lead" : "Ring lead"}</span>
        </div>
        <div class="fdbs-row" style="gap:8px;">
          ${leads.map((l, i) => {
            const shortLbl = l.label.replace(/\bLeft\b/g, "L").replace(/\bRight\b/g, "R");
            return `<button class="fdbs-btn ${i === activeLeadIdx ? "active" : ""}" data-ol="${i}" style="flex:1;white-space:nowrap;">${shortLbl} (${(l.rotDeg || 0) >= 0 ? "+" : ""}${Math.round(l.rotDeg || 0)}°)</button>`;
          }).join("")}
        </div>
        <div class="fdbs-note">
          <b>${lead.model}</b> — ${mSpec.label}
        </div>
        ${leadMatch[lid] ? `<div class="${leadMatch[lid].sure && leadMatch[lid].model === lead.model ? "fdbs-note" : "fdbs-orient-warn"}">${leadMatchText(lead)}</div>${leadMatchPlot(lead)}` : ""}
        ${hasCT && patient.mniToNativeMriMat ? `<button class="fdbs-btn" id="o-match" style="width:100%;">Detect lead model, then rotation</button>` : ""}
        ${!mSpec.directional ? `<div class="fdbs-orient-warn">This lead is omnidirectional (ring contacts). Switch to a directional lead in the <b>Leads</b> tab to steer segments.</div>` : ""}
        <div class="fdbs-row" style="flex-wrap:nowrap;">
          <span style="white-space:nowrap;flex-shrink:0;">Method</span>
          <div id="o-method-host" style="flex:1;min-width:0;max-width:255px;"></div>
        </div>
        <div class="fdbs-orient-req">
          <div><b>Data needed:</b> ${mInfo.needs}</div>
          <div><b>Precision:</b> ${mInfo.accuracy} · <b>180°:</b> ${mInfo.ambiguity}</div>
          <div class="fdbs-orient-pills">
            <span class="fdbs-pill-badge ${hasCT ? "ok" : "warn"}">Post-op CT: ${hasCT ? "loaded" : "not loaded"}</span>
            ${ctRes ? `<span class="fdbs-pill-badge ${ctRes.polarQuality === "optimal" ? "ok" : ctRes.polarQuality === "moderate" ? "mid" : "warn"}">θ<sub>CT</sub>: ${ctRes.polarAngleDeg}° (${ctRes.polarQuality})</span>` : ""}
            ${ctRes ? `<span class="fdbs-pill-badge ${ctRes.confidence >= 85 ? "ok" : ctRes.confidence >= 60 ? "mid" : "warn"}">Conf: ${ctRes.confidence}%${ctRes.uncertaintyDeg != null ? ` (±${ctRes.uncertaintyDeg}°)` : ""}</span>` : ""}
            ${ctRes?.markerSnrSigma != null ? `<span class="fdbs-pill-badge ${ctRes.markerSnrSigma >= 4.5 ? "ok" : ctRes.markerSnrSigma >= 2.5 ? "mid" : "warn"}">SNR: ${ctRes.markerSnrSigma}σ</span>` : ""}
            ${ctRes?.isExtendedHu ? `<span class="fdbs-pill-badge ok">16-bit Ext-HU</span>` : ""}
            ${ctRes?.isDualMarker ? `<span class="fdbs-pill-badge ok">Dual-Marker 120°</span>` : ""}
          </div>
          ${ctRes?.isDualMarker && ctRes.markerDisagreementDeg > 40 ? `<div class="fdbs-orient-warn" style="margin-top:4px;">The two markers give angles ${Math.round(ctRes.markerDisagreementDeg)}° apart, so treat this rotation as uncertain.${ctRes.polarAngleDeg > 45 ? " Marker reading is less reliable when the lead is tilted more than 45° from the scanner axis." : ""} To confirm it, use the Dual-Plane X-Ray method, or a CT with slices of 0.6 mm or less and the lead less than 45° from the scanner axis.</div>` : ""}
          ${ctRes?.isDualMarker && !mSpec.dualMarker ? `<div class="fdbs-orient-warn" style="margin-top:4px;">The CT shows two stacked markers, as on a Medtronic SenSight lead. Check the lead model in the <b>Leads</b> tab.</div>` : ""}
          ${ctRes?.layoutProb < 0.8 ? `<div class="fdbs-orient-warn" style="margin-top:4px;">It is unclear whether this lead has one marker or two (${Math.round(ctRes.layoutProb * 100)}% for the layout used).</div>` : ""}
          ${hasPostMRI ? `<div class="fdbs-orient-warn" style="margin-top:4px;">Post-op MRI susceptibility voids (~3–4 mm) obscure the sub-mm orientation marker. Use <b>Thin-Slice Post-op CT</b> or <b>Dual-Plane X-Ray</b> for true orientation.</div>` : ""}
        </div>
      `;
      tabBody.appendChild(cfgCard);

      // Card 2: Interactive Polar QC & Perpendicular CT Marker Canvas
      const vizCard = document.createElement("div");
      vizCard.className = "fdbs-card";
      vizCard.innerHTML = `
        <div class="fdbs-card-title">
          <span>${isCTOrientMethod && ctRes ? "CT marker slice" : "Directional compass"}</span>
          <span class="fdbs-val" id="o-deg-badge">${(lead.rotDeg || 0) >= 0 ? "+" : ""}${Math.round((lead.rotDeg || 0) * 10) / 10}°</span>
        </div>
        <div class="fdbs-orient-canvas-wrap">
          <canvas id="o-polar-canvas" width="224" height="224" title="Drag on the dial to rotate Segment A orientation"></canvas>
        </div>
        <div class="fdbs-legend">
          <span><i class="fdbs-key" style="background:#fbbf24"></i>Marker, segment A</span><span><i class="fdbs-key" style="background:#38bdf8"></i>B (+120°)</span><span><i class="fdbs-key" style="background:#a78bfa"></i>C (−120°)</span>
        </div>
        ${isCTOrientMethod ? `
          <div class="fdbs-slider-row">
            <span title="Double-click slider to restore automatic 3D axial marker search">Marker ${hasManualDist ? "(lock)" : "(auto)"}</span>
            <input type="range" id="o-mdist" min="7.5" max="21" step="0.25" value="${curDist}" title="Drag to lock manual marker distance (mm), or double-click to reset to Auto"/>
            <span class="fdbs-val" id="o-mdist-v">${curDist.toFixed(2)}</span>
          </div>
          <div class="fdbs-row" style="gap:8px;">
            <button class="fdbs-btn primary" id="o-detect-one" style="flex:1;white-space:nowrap;" ${!hasCT ? "disabled" : ""}>Detect ${lead.id === "left" ? "L" : "R"}</button>
            <button class="fdbs-btn" id="o-detect-both" style="flex:1;white-space:nowrap;" ${!hasCT ? "disabled" : ""}>Detect L &amp; R</button>
            <button class="fdbs-btn" id="o-flip180" style="white-space:nowrap;" title="Resolve 180° CT ambiguity">Flip 180°</button>
          </div>
          ${!hasCT ? `<button class="fdbs-btn" id="o-load-demo-ct" style="width:100%;">Load demo CT with orientation marker</button>` : ""}
        ` : orientState.method === "xray" ? `
          <div class="fdbs-slider-row"><span>AP offset, L–R</span><input type="range" id="o-x-ap" min="-1" max="1" step="0.05" value="${orientState.apOffset[lid]}"/><span class="fdbs-val" id="o-x-ap-v">${orientState.apOffset[lid].toFixed(2)}</span></div>
          <div class="fdbs-slider-row"><span>Lat offset, P–A</span><input type="range" id="o-x-lat" min="-1" max="1" step="0.05" value="${orientState.latOffset[lid]}"/><span class="fdbs-val" id="o-x-lat-v">${orientState.latOffset[lid].toFixed(2)}</span></div>
          <div class="fdbs-row" style="gap:8px;">
            <button class="fdbs-btn primary" id="o-solve-xray" style="flex:1;">Solve from AP and lateral</button>
            <button class="fdbs-btn" id="o-flip180">Flip 180°</button>
          </div>
          <div class="fdbs-row" style="gap:8px;">
            <div class="fdbs-file-box" style="flex:1;">
              <label><b>AP X-Ray</b> (.png/.jpg)</label>
              <input type="file" id="o-xray-ap-file" accept="image/*"/>
            </div>
            <div class="fdbs-file-box" style="flex:1;">
              <label><b>Lat X-Ray</b> (.png/.jpg)</label>
              <input type="file" id="o-xray-lat-file" accept="image/*"/>
            </div>
          </div>
          ${(orientState.xrayApUrl || orientState.xrayLatUrl) ? `
            <div class="fdbs-row" style="gap:8px;">
              ${orientState.xrayApUrl ? `<img src="${orientState.xrayApUrl}" class="fdbs-xray-thumb" alt="AP X-Ray"/>` : ""}
              ${orientState.xrayLatUrl ? `<img src="${orientState.xrayLatUrl}" class="fdbs-xray-thumb" alt="Lateral X-Ray"/>` : ""}
            </div>
          ` : ""}
        ` : `
          <div class="fdbs-row" style="gap:8px;">
            <button class="fdbs-btn" data-opreset="0" style="flex:1;">0° Ant</button>
            <button class="fdbs-btn" data-opreset="90" style="flex:1;">+90°</button>
            <button class="fdbs-btn" data-opreset="-90" style="flex:1;">−90°</button>
            <button class="fdbs-btn" data-opreset="180" style="flex:1;">180°</button>
          </div>
        `}
        <div class="fdbs-slider-row">
          <span class="fdbs-math">φ<sub>rot</sub> (°)</span>
          <input type="range" id="o-rot-fine" min="-180" max="180" step="1" value="${Math.round(lead.rotDeg || 0)}"/>
          <span class="fdbs-val" id="o-rot-fine-v">${Math.round(lead.rotDeg || 0)}°</span>
        </div>
        <div class="fdbs-log" id="o-log">${orientState.status}</div>
      `;
      tabBody.appendChild(vizCard);
      if (orientState.method !== "manual") tabBody.appendChild(sourcesCard([orientState.method], "orientation", openReferences));

      // Draw the interactive Polar QC / Perpendicular CT Marker Canvas
      const polarCanvas = vizCard.querySelector("#o-polar-canvas");
      const drawOrientPolar = () => {
        if (!polarCanvas) return;
        const ctx = polarCanvas.getContext("2d");
        const W = polarCanvas.width, H = polarCanvas.height;
        const cx = W / 2, cy = H / 2, R = W * 0.42;
        ctx.clearRect(0, 0, W, H);

        // Background: either live perpendicular CT marker slice or dark radar plate
        const res = orientState.results[lid];
        if (isCTOrientMethod && res && res.sliceU8) {
          const S = res.sliceSize;
          const tmp = document.createElement("canvas");
          tmp.width = S; tmp.height = S;
          const tctx = tmp.getContext("2d");
          const img = tctx.createImageData(S, S);
          for (let i = 0; i < S * S; i++) {
            const v = res.sliceU8[i];
            img.data[i * 4] = v;
            img.data[i * 4 + 1] = v;
            img.data[i * 4 + 2] = Math.min(255, Math.round(v * 1.06));
            img.data[i * 4 + 3] = 255;
          }
          tctx.putImageData(img, 0, 0);
          ctx.save();
          ctx.beginPath();
          ctx.arc(cx, cy, R + 8, 0, Math.PI * 2);
          ctx.clip();
          ctx.drawImage(tmp, cx - R - 8, cy - R - 8, (R + 8) * 2, (R + 8) * 2);
          ctx.restore();
        } else {
          ctx.fillStyle = "#19191b";
          ctx.beginPath();
          ctx.arc(cx, cy, R + 8, 0, Math.PI * 2);
          ctx.fill();
        }

        // Concentric scale rings (2 mm, 4 mm) & crosshairs
        ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
        ctx.lineWidth = 1;
        for (const frac of [0.33, 0.66, 1.0]) {
          ctx.beginPath();
          ctx.arc(cx, cy, R * frac, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.beginPath();
        ctx.moveTo(cx - R - 6, cy); ctx.lineTo(cx + R + 6, cy);
        ctx.moveTo(cx, cy - R - 6); ctx.lineTo(cx, cy + R + 6);
        ctx.stroke();

        // Plot 72-bin polar intensity/streak radar profile if CT result exists
        if (isCTOrientMethod && res && res.polarProfile) {
          const prof = res.polarProfile;
          ctx.beginPath();
          for (let i = 0; i <= prof.length; i++) {
            const idx = i % prof.length;
            const ang = (idx / prof.length) * Math.PI * 2;
            const rad = R * (0.28 + 0.66 * prof[idx]);
            // 0 deg = Top (-Y canvas), +90 deg = Right (+X canvas)
            const px = cx + Math.sin(ang) * rad;
            const py = cy - Math.cos(ang) * rad;
            if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
          }
          ctx.closePath();
          ctx.fillStyle = "rgba(250, 70, 22, 0.20)";
          ctx.fill();
          ctx.strokeStyle = "#FA4616";
          ctx.lineWidth = 1.8;
          ctx.stroke();
        }

        // Draw rotating 3-segment directional arcs (Seg A = gold, Seg B = sky, Seg C = violet)
        const rotRad = ((lead.rotDeg || 0) * Math.PI) / 180;
        const segDefs = [
          { off: 0, color: "#fbbf24", label: "A" },
          { off: (120 * Math.PI) / 180, color: "#38bdf8", label: "B" },
          { off: (-120 * Math.PI) / 180, color: "#a78bfa", label: "C" },
        ];
        for (const sd of segDefs) {
          const mid = rotRad + sd.off;
          // Canvas angle: 0 rad is +X, so top (-Y) is -PI/2
          const cMid = mid - Math.PI / 2;
          const halfArc = (52 * Math.PI) / 180;
          ctx.beginPath();
          ctx.arc(cx, cy, R * 0.88, cMid - halfArc, cMid + halfArc);
          ctx.strokeStyle = sd.color;
          ctx.lineWidth = 5;
          ctx.lineCap = "round";
          ctx.stroke();

          // Segment label
          const lx = cx + Math.sin(mid) * (R * 0.72);
          const ly = cy - Math.cos(mid) * (R * 0.72);
          ctx.fillStyle = sd.color;
          ctx.font = "500 12px 'IBM Plex Mono', Consolas, monospace";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(sd.label, lx, ly);
        }

        // 180-deg ambiguity dashed axis
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "rgba(248, 250, 252, 0.45)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx - Math.sin(rotRad) * (R * 0.85), cy + Math.cos(rotRad) * (R * 0.85));
        ctx.stroke();
        ctx.restore();

        // Main Marker / Segment A vector arrow
        const ax = cx + Math.sin(rotRad) * (R * 0.96);
        const ay = cy - Math.cos(rotRad) * (R * 0.96);
        ctx.strokeStyle = "#fbbf24";
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(ax, ay);
        ctx.stroke();
        ctx.fillStyle = "#fbbf24";
        ctx.beginPath();
        ctx.arc(ax, ay, 4.5, 0, Math.PI * 2);
        ctx.fill();

        // Cardinal labels
        ctx.fillStyle = "rgba(226, 232, 240, 0.85)";
        ctx.font = "400 11px 'IBM Plex Mono', Consolas, monospace";
        ctx.textAlign = "center";
        ctx.fillText("0° A", cx, 7);
        ctx.fillText("180°", cx, H - 7);
        ctx.fillText("+90", W - 11, cy - 8);
        ctx.fillText("−90", 11, cy - 8);
      };
      drawOrientPolar();

      // Interactive drag-to-rotate on Polar Canvas
      let draggingDial = false;
      const updateFromPointer = (ev) => {
        const rect = polarCanvas.getBoundingClientRect();
        const px = ev.clientX - rect.left - rect.width / 2;
        const py = ev.clientY - rect.top - rect.height / 2;
        const deg = Math.round((Math.atan2(px, -py) * 180) / Math.PI);
        lead.rotDeg = deg;
        vizCard.querySelector("#o-deg-badge").textContent = `${deg >= 0 ? "+" : ""}${deg}°`;
        vizCard.querySelector("#o-rot-fine").value = deg;
        vizCard.querySelector("#o-rot-fine-v").textContent = `${deg}°`;
        drawOrientPolar();
        updateAll(true);
      };
      polarCanvas.addEventListener("pointerdown", (e) => { draggingDial = true; polarCanvas.setPointerCapture(e.pointerId); updateFromPointer(e); });
      polarCanvas.addEventListener("pointermove", (e) => { if (draggingDial) updateFromPointer(e); });
      polarCanvas.addEventListener("pointerup", () => { draggingDial = false; });

      // Bind Lead switcher
      cfgCard.querySelectorAll("[data-ol]").forEach((btn) => {
        btn.addEventListener("click", () => { activeLeadIdx = parseInt(btn.dataset.ol, 10); renderSidebar(); });
      });

      // Bind Method glassy dropdown
      const methodSel = createGlassySelect({
        options: [
          { value: "gantry_forward_rust", label: "3D Gantry Forward-CT + Bayes (Recommended)" },
          { value: "template_ncc_rust", label: "3D Template-NCC (Marker + Streak)" },
          { value: "diode_v3_rust", label: "CT DiODe v3 (Multi-Slice)" },
          { value: "diode_v2", label: "CT DiODe v2 (Streak FFT + COM)" },
          { value: "com", label: "CT Center-of-Mass (COM Core)" },
          { value: "xray", label: "Dual-Plane X-Ray / Fluoro" },
          { value: "manual", label: "Intraoperative / Manual" },
        ],
        value: orientState.method,
        width: "100%",
        onChange: (val) => { orientState.method = val; renderSidebar(); },
      });
      cfgCard.querySelector("#o-method-host").appendChild(methodSel.el);

      cfgCard.querySelector("#o-match")?.addEventListener("click", () => {
        const msgs = [];
        for (const ld of leads) {
          if (!ld.enabled) continue;
          ld.modelManual = false;
          matchLeadModel(ld);
          const res = runCTOrient(ld);
          msgs.push(`<b>${ld.label}</b>: ${leadMatchText(ld)} ${res ? `Rotation ${res.angleDeg >= 0 ? "+" : ""}${res.angleDeg}° (${res.confidence}%).` : "This lead has no orientation marker, so there is no rotation to read."}`);
        }
        orientState.status = msgs.join("<br/>") || "No enabled leads.";
        updateAll(true);
        renderSidebar();
      });

      // Helper to run CT orientation on a lead
      const formatMethodShort = (m) =>
        m === "gantry_forward_rust" ? "3D Gantry Forward-CT"
        : m === "template_ncc_rust" ? "3D Template-NCC"
        : m === "diode_v3_rust" ? "CT DiODe v3"
        : m === "com" ? "CT COM"
        : "CT DiODe v2";

      const runCTOrient = (targetLead) => {
        if (!patient.ctVol || patient.postopModality !== "ct") return null;
        const mniToPost = mat4Mul(patient.mriToCtMat, patient.mniToNativeMriMat);
        const ms = LEAD_MARKER_SPECS[targetLead.model] || { markerDistMm: 10.75 };
        if (ms.directional === false) {
          orientState.results[targetLead.id] = null;
          targetLead.rotDeg = 0;
          return null;
        }
        const manualOverride = orientState.markerDistOverride[targetLead.id];
        const dist = manualOverride ?? (ms.markerDistMm || 10.75);
        const res = estimateLeadOrientationCT(patient.ctVol, mniToPost, targetLead, {
          method: CT_ORIENT_METHODS.includes(orientState.method) ? orientState.method : "gantry_forward_rust",
          markerDistMm: dist,
          lockMarkerDist: manualOverride != null,
          warpNudge: patient.warpNudge,
          warpField: patient.postopWarpField || patient.warpField,
        });
        orientState.results[targetLead.id] = res;
        targetLead.rotDeg = res.angleDeg;
        return res;
      };

      const mdistEl = vizCard.querySelector("#o-mdist");
      if (mdistEl) {
        mdistEl.addEventListener("dblclick", () => {
          orientState.markerDistOverride[lid] = null;
          if (hasCT) runCTOrient(lead);
          updateAll(true);
          renderSidebar();
        });
        mdistEl.addEventListener("input", (e) => {
          const val = parseFloat(e.target.value);
          orientState.markerDistOverride[lid] = val;
          vizCard.querySelector("#o-mdist-v").textContent = val.toFixed(2);
          if (hasCT) {
            const res = runCTOrient(lead);
            if (res) {
              orientState.status = `${lead.label} @ ${val.toFixed(2)} mm: <b>${res.angleDeg >= 0 ? "+" : ""}${res.angleDeg}°</b> (COM ${res.comAngleDeg}°, Streak ${res.diodeAngleDeg}°, conf ${res.confidence}% ±${res.uncertaintyDeg ?? "—"}°)`;
              vizCard.querySelector("#o-log").innerHTML = orientState.status;
              vizCard.querySelector("#o-deg-badge").textContent = `${res.angleDeg >= 0 ? "+" : ""}${res.angleDeg}°`;
              vizCard.querySelector("#o-rot-fine").value = Math.round(res.angleDeg);
              vizCard.querySelector("#o-rot-fine-v").textContent = `${Math.round(res.angleDeg)}°`;
              drawOrientPolar();
              updateAll(true);
            }
          }
        });
      }

      const detOne = vizCard.querySelector("#o-detect-one");
      if (detOne) {
        detOne.addEventListener("click", () => {
          const res = runCTOrient(lead);
          if (res) {
            const extra = res.markerSnrSigma != null
              ? ` · SNR ${res.markerSnrSigma}σ${res.modelR2 ? ` (R²=${res.modelR2.toFixed(2)})` : ""}`
              : "";
            orientState.status = `<b>${lead.label} (${formatMethodShort(res.method)})</b>: φ = <b>${res.angleDeg >= 0 ? "+" : ""}${res.angleDeg}° ±${res.uncertaintyDeg ?? "—"}°</b> @ ${res.markerDistMm} mm · θ<sub>CT</sub> = ${res.polarAngleDeg}° · Conf <b>${res.confidence}%</b>${extra}`;
            updateAll(true);
            renderSidebar();
          }
        });
      }

      const detBoth = vizCard.querySelector("#o-detect-both");
      if (detBoth) {
        detBoth.addEventListener("click", () => {
          const msgs = [];
          for (const ld of leads) {
            if (!ld.enabled) continue;
            const res = runCTOrient(ld);
            if (res) {
              const uStr = res.uncertaintyDeg != null ? ` ±${res.uncertaintyDeg}°` : "";
              msgs.push(`<b>${ld.label}</b>: ${res.angleDeg >= 0 ? "+" : ""}${res.angleDeg}°${uStr} (<b>${res.confidence}%</b>)`);
            }
          }
          orientState.status = msgs.length ? `Detected bilateral orientation — ${msgs.join(" | ")}` : "No enabled leads.";
          updateAll(true);
          renderSidebar();
        });
      }

      const flipBtn = vizCard.querySelector("#o-flip180");
      if (flipBtn) {
        flipBtn.addEventListener("click", () => {
          lead.rotDeg = (((lead.rotDeg || 0) + 180 + 180) % 360 + 360) % 360 - 180;
          orientState.status = `Flipped ${lead.label} by 180° → <b>${lead.rotDeg >= 0 ? "+" : ""}${Math.round(lead.rotDeg)}°</b>`;
          updateAll(true);
          renderSidebar();
        });
      }

      const demoCtBtn = vizCard.querySelector("#o-load-demo-ct");
      if (demoCtBtn) {
        demoCtBtn.addEventListener("click", async () => {
          if (!mniRefVol) return;
          orientState.status = "Generating synthetic Post-op CT with embedded radiopaque C-markers (L=+35°, R=−28°)...";
          renderSidebar();
          await new Promise((r) => setTimeout(r, 15));
          const demo = generateSyntheticNativeCase(mniRefVol, "ct");
          patient.mriVol = demo.mriVol;
          patient.ctVol = demo.ctVol;
          patient.postopModality = "ct";
          const cr = await coregisterCTtoMRI(patient.ctVol, patient.mriVol, true, () => {}, "ct");
          patient.coregRes = cr;
          patient.mriToCtMat = cr.mriToCtMat;
          patient.coregWarpField = cr.coregWarpField || null;
          const nr = await normalizeMRItoMNI(patient.mriVol, mniRefVol, {}, () => {});
          patient.normRes = nr;
          patient.mniToNativeMriMat = nr.mniToNativeMriMat;
          patient.warpField = nr.warpField || null;
          refreshPatientWarpedVolumes(true);
          const msgs = [];
          for (const ld of leads) {
            const res = runCTOrient(ld);
            if (res) msgs.push(`${ld.label}: <b>${res.angleDeg >= 0 ? "+" : ""}${res.angleDeg}°</b>`);
          }
          orientState.status = `Demo CT ready &amp; DiODe v2 detected — ${msgs.join(" · ")} (True: L=+35°, R=−28°)`;
          updateAll(true);
          renderSidebar();
        });
      }

      // Dual-plane X-Ray controls
      const xAp = vizCard.querySelector("#o-x-ap");
      const xLat = vizCard.querySelector("#o-x-lat");
      if (xAp && xLat) {
        xAp.addEventListener("input", (e) => { orientState.apOffset[lid] = parseFloat(e.target.value); vizCard.querySelector("#o-x-ap-v").textContent = orientState.apOffset[lid].toFixed(2); });
        xLat.addEventListener("input", (e) => { orientState.latOffset[lid] = parseFloat(e.target.value); vizCard.querySelector("#o-x-lat-v").textContent = orientState.latOffset[lid].toFixed(2); });
        vizCard.querySelector("#o-solve-xray").addEventListener("click", () => {
          const xr = estimateOrientationFromXray(lead, orientState.apOffset[lid], orientState.latOffset[lid]);
          lead.rotDeg = xr.angleDeg;
          orientState.status = `<b>Dual-Plane X-Ray</b>: φ = <b>${xr.angleDeg >= 0 ? "+" : ""}${xr.angleDeg}°</b> (Conf ${xr.confidence}%) — ${xr.note}`;
          updateAll(true);
          renderSidebar();
        });
        vizCard.querySelector("#o-xray-ap-file").addEventListener("change", (e) => {
          const f = e.target.files?.[0];
          if (f) { orientState.xrayApUrl = URL.createObjectURL(f); renderSidebar(); }
        });
        vizCard.querySelector("#o-xray-lat-file").addEventListener("change", (e) => {
          const f = e.target.files?.[0];
          if (f) { orientState.xrayLatUrl = URL.createObjectURL(f); renderSidebar(); }
        });
      }

      // Manual quick presets
      vizCard.querySelectorAll("[data-opreset]").forEach((btn) => {
        btn.addEventListener("click", () => {
          lead.rotDeg = parseFloat(btn.dataset.opreset);
          orientState.status = `Set ${lead.label} orientation to <b>${lead.rotDeg >= 0 ? "+" : ""}${lead.rotDeg}°</b>.`;
          updateAll(true);
          renderSidebar();
        });
      });

      // Fine rotation slider
      vizCard.querySelector("#o-rot-fine").addEventListener("input", (e) => {
        const deg = parseFloat(e.target.value);
        lead.rotDeg = deg;
        vizCard.querySelector("#o-rot-fine-v").textContent = `${deg}°`;
        vizCard.querySelector("#o-deg-badge").textContent = `${deg >= 0 ? "+" : ""}${deg}°`;
        drawOrientPolar();
        updateAll(true);
      });

    } else if (activeTab === "connectomics") {
      const allGroups = [...new Set(tractsMeta.map((t) => t.group))];
      const modeCard = document.createElement("div");
      modeCard.className = "fdbs-card";
      modeCard.innerHTML = `
        <div class="fdbs-card-title"><span>Fiber filtering</span><span>${tractsMeta.length} tracts</span></div>
        <div class="fdbs-row">
          <button class="fdbs-btn ${tractsMode === "activated" ? "active" : ""}" id="tm-act" style="flex:1;">Activated only</button>
          <button class="fdbs-btn ${tractsMode === "all" ? "active" : ""}" id="tm-all" style="flex:1;">All selected</button>
        </div>
        <div class="fdbs-list" style="max-height:175px;">
          ${allGroups.map((g) => {
            const sample = tractsMeta.find((t) => t.group === g);
            return `<label class="fdbs-item-check">
              <input type="checkbox" data-grp="${g}" ${activeGroups.has(g) ? "checked" : ""}/>
              <span class="fdbs-dot" style="background:${sample?.color || "#FA4616"}"></span>
              <span>${g}</span>
            </label>`;
          }).join("")}
        </div>
      `;
      tabBody.appendChild(modeCard);

      const hitsCard = document.createElement("div");
      hitsCard.className = "fdbs-card";
      hitsCard.innerHTML = `
        <div class="fdbs-card-title"><span>Recruited pathways</span><span>${lastTractHits.length} bundles</span></div>
        <div id="fdbs-tr-hits"></div>
      `;
      tabBody.appendChild(hitsCard);
      tabBody.appendChild(sourcesCard(loadedAtlasSources((a) => a.nTracts > 0), "tracts", openReferences));
      const hitsList = hitsCard.querySelector("#fdbs-tr-hits");

      const fillHits = () => {
        if (lastTractHits.length === 0) {
          hitsList.innerHTML = `<div style="font-size:12px;color:var(--muted);">No FOCUS fibers cross the active VTA</div>`;
          return;
        }
        hitsList.innerHTML = lastTractHits.slice(0, 16).map((h) => `
          <div class="fdbs-bar-item">
            <div class="fdbs-bar-head">
              <span style="display:flex;align-items:center;gap:8px;font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
                <span class="fdbs-dot" style="background:${h.color}"></span>
                ${h.name} <span style="color:var(--muted);font-weight:400;">(${h.hemi})</span>
              </span>
              <span class="fdbs-math" style="flex-shrink:0;">${h.activatedPct}%</span>
            </div>
            <div class="fdbs-bar-track"><div class="fdbs-bar-fill" style="width:${h.activatedPct}%;background:${h.color}"></div></div>
          </div>
        `).join("");
      };
      fillHits();
      onVtaUpdated = fillHits;

      modeCard.querySelector("#tm-act").addEventListener("click", () => { tractsMode = "activated"; computeLocalizationAndConnectomics(false); renderSidebar(); });
      modeCard.querySelector("#tm-all").addEventListener("click", () => { tractsMode = "all"; computeLocalizationAndConnectomics(false); renderSidebar(); });
      modeCard.querySelectorAll("[data-grp]").forEach((cb) => {
        cb.addEventListener("change", () => {
          if (cb.checked) activeGroups.add(cb.dataset.grp);
          else activeGroups.delete(cb.dataset.grp);
          computeLocalizationAndConnectomics(false);
          fillHits();
        });
      });

    } else if (activeTab === "atlas") {
      const optCard = document.createElement("div");
      optCard.className = "fdbs-card";
      optCard.innerHTML = `
        <div class="fdbs-card-title"><span>Atlas display</span><span class="fdbs-status-pill">${loadedAtlases.size} / ${atlasCatalog.length || 1} loaded</span></div>
        <div class="fdbs-slider-row"><span>Brain shell</span><input type="range" id="s-brain" min="0" max="1" step="0.01" value="${lookBrain()}"/><span class="fdbs-val" id="v-brain">${lookBrain().toFixed(2)}</span></div>
        <div class="fdbs-slider-row"><span>Atlas opacity</span><input type="range" id="s-op" min="0.02" max="1" step="0.01" value="${lookAtlas()}"/><span class="fdbs-val" id="v-op">${Math.round(lookAtlas() * 100)}%</span></div>
        <div class="fdbs-slider-row"><span>7T contrast</span><input type="range" id="s-con" min="0.5" max="2.5" step="0.1" value="${mriContrast.contrast}"/><span class="fdbs-val" id="v-con">${mriContrast.contrast.toFixed(1)}</span></div>
        <div class="fdbs-row" style="padding-top:2px;">
          <label class="fdbs-item-check"><input type="checkbox" id="h-lh" ${visibleHemi.lh ? "checked" : ""}/> Left</label>
          <label class="fdbs-item-check"><input type="checkbox" id="h-rh" ${visibleHemi.rh ? "checked" : ""}/> Right</label>
          <label class="fdbs-item-check"><input type="checkbox" id="h-mid" ${visibleHemi.midline ? "checked" : ""}/> Midline</label>
        </div>
        <label class="fdbs-item-check" title="When loading an atlas, automatically show only ROIs containing lead contacts and hide all others">
          <input type="checkbox" id="fdbs-contact-rois-only" ${contactRoisOnlyOnLoad ? "checked" : ""}/>
          <span>Show only ROIs with lead contacts on load</span>
        </label>
        <div class="fdbs-row" style="gap:8px;">
          <button class="fdbs-btn" id="fdbs-filter-contact-rois" style="flex:1;">Contact ROIs only</button>
          <button class="fdbs-btn" id="fdbs-show-all-rois">Show all</button>
        </div>
        ${atlasFilterStatus ? `<div class="fdbs-log">${atlasFilterStatus}</div>` : ""}
      `;
      tabBody.appendChild(optCard);

      // Card 2: Universal 78-Atlas Library Browser (On-Demand Lazy Loader)
      if (atlasCatalog.length > 0) {
        const libCard = document.createElement("div");
        libCard.className = "fdbs-card";
        const cats = ["All", "Subcortex & Basal Ganglia", "Thalamus", "Cerebellum & Ataxia", "Brainstem & Arousal", "Sweetspots & Networks", "Cortex, Limbic & Tracts"];
        const catShort = { "All": "All", "Subcortex & Basal Ganglia": "Subcortex", "Thalamus": "Thalamus", "Cerebellum & Ataxia": "Cerebellum", "Brainstem & Arousal": "Brainstem", "Sweetspots & Networks": "Sweetspots", "Cortex, Limbic & Tracts": "Cortex/Tracts" };
        libCard.innerHTML = `
          <div class="fdbs-card-title"><span>Atlas library</span><button class="fdbs-btn fdbs-btn-sm" id="fdbs-lib-refs">All references</button></div>
          <div style="display:flex;flex-wrap:wrap;gap:4px;">
            ${cats.map((c) => `<button class="fdbs-btn fdbs-btn-sm ${atlasCatFilter === c ? "active" : ""}" data-acat="${c}">${catShort[c]}</button>`).join("")}
          </div>
          <input type="text" class="fdbs-search" id="fdbs-lib-search" placeholder="Search ${atlasCatalog.length} atlases" value="${atlasLibSearch}"/>
          <div class="fdbs-list" id="fdbs-lib-list" style="max-height:210px;"></div>
        `;
        tabBody.appendChild(libCard);

        libCard.querySelector("#fdbs-lib-refs").addEventListener("click", () => openReferences("atlases"));
        const libListEl = libCard.querySelector("#fdbs-lib-list");
        const renderLib = (q = atlasLibSearch) => {
          const ql = q.trim().toLowerCase();
          const items = atlasCatalog.filter((a) => {
            if (atlasCatFilter !== "All" && a.category !== atlasCatFilter) return false;
            if (ql && !a.name.toLowerCase().includes(ql) && !a.category.toLowerCase().includes(ql)) return false;
            return true;
          });
          libListEl.innerHTML = items.map((a) => {
            const isLoaded = loadedAtlases.has(a.slug);
            const isBusy = loadingAtlases.has(a.slug);
            const szLabel = a.sizeKB >= 1024 ? `${(a.sizeKB / 1024).toFixed(1)} MB` : `${Math.round(a.sizeKB)} KB`;
            return `
              <div class="fdbs-lib-row">
                <div style="min-width:0;flex:1;">
                  <div style="font-size:13px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${a.name}">${a.name}</div>
                  <div class="fdbs-note">${a.nStructures} structures${a.nTracts ? ` · ${a.nTracts} tracts` : ""} · ${szLabel}</div>
                  <div class="fdbs-note">${citeLinks(atlasRefs(a.slug))}</div>
                </div>
                ${a.slug === "focus_2026"
                  ? `<span class="fdbs-note">Default</span>`
                  : isBusy
                    ? `<button class="fdbs-btn fdbs-btn-sm" disabled>Loading…</button>`
                    : isLoaded
                      ? `<button class="fdbs-btn fdbs-btn-sm active" data-unload-atlas="${a.slug}" title="Unload atlas">Unload</button>`
                      : `<button class="fdbs-btn fdbs-btn-sm" data-load-atlas="${a.slug}">Load</button>`}
              </div>
            `;
          }).join("");

          libListEl.querySelectorAll("[data-load-atlas]").forEach((btn) => {
            btn.addEventListener("click", () => loadAtlasPack(btn.dataset.loadAtlas));
          });
          libListEl.querySelectorAll("[data-unload-atlas]").forEach((btn) => {
            btn.addEventListener("click", () => unloadAtlasPack(btn.dataset.unloadAtlas));
          });
        };
        renderLib();

        libCard.querySelector("#fdbs-lib-search").addEventListener("input", (e) => {
          atlasLibSearch = e.target.value;
          renderLib(atlasLibSearch);
        });
        libCard.querySelectorAll("[data-acat]").forEach((btn) => {
          btn.addEventListener("click", () => {
            atlasCatFilter = btn.dataset.acat;
            renderSidebar();
          });
        });
      }

      const listCard = document.createElement("div");
      listCard.className = "fdbs-card";
      listCard.innerHTML = `
        <div class="fdbs-card-title"><span>Structures (${meshesMeta.length})</span><button class="fdbs-btn fdbs-btn-sm" id="fdbs-clear-all">Hide all</button></div>
        <input type="text" class="fdbs-search" id="fdbs-search" placeholder="Search structures"/>
        <div class="fdbs-list" id="fdbs-struct-list" style="max-height:240px;"></div>
      `;
      tabBody.appendChild(listCard);

      const uniqueMap = new Map();
      for (const s of meshesMeta) {
        const k = structKey(s);
        if (!uniqueMap.has(k)) uniqueMap.set(k, s);
      }
      const uniqueStructs = [...uniqueMap.values()].sort((a, b) => (a.atlas || "").localeCompare(b.atlas || "") || a.zone.localeCompare(b.zone) || a.code.localeCompare(b.code));
      const structListEl = listCard.querySelector("#fdbs-struct-list");

      const applyVis = applyStructVis;

      const renderList = (q = "") => {
        const ql = q.trim().toLowerCase();
        const filtered = ql
          ? uniqueStructs.filter((s) => s.code.toLowerCase().includes(ql) || s.name.toLowerCase().includes(ql) || s.zone.toLowerCase().includes(ql) || (s.atlasName || "").toLowerCase().includes(ql))
          : uniqueStructs;
        structListEl.innerHTML = filtered.map((s) => {
          const k = structKey(s);
          return `
          <label class="fdbs-item-check">
            <input type="checkbox" data-code="${k}" ${visibleStructCodes.has(k) ? "checked" : ""}/>
            <span class="fdbs-dot" style="background:${s.color}"></span>
            <span style="font-weight:500;min-width:44px;">${s.code}</span>
            <span style="color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${s.name}</span>
          </label>
        `;
        }).join("");
        structListEl.querySelectorAll("[data-code]").forEach((cb) => {
          cb.addEventListener("change", () => {
            if (cb.checked) visibleStructCodes.add(cb.dataset.code);
            else visibleStructCodes.delete(cb.dataset.code);
            applyVis();
          });
        });
      };
      renderList();

      listCard.querySelector("#fdbs-search").addEventListener("input", (e) => renderList(e.target.value));
      listCard.querySelector("#fdbs-clear-all").addEventListener("click", () => {
        visibleStructCodes.clear(); applyVis(); renderList(listCard.querySelector("#fdbs-search").value);
      });
      optCard.querySelector("#s-brain").addEventListener("input", (e) => setLook({ brain: parseFloat(e.target.value) }));
      optCard.querySelector("#s-op").addEventListener("input", (e) => setLook({ atlas: parseFloat(e.target.value) }));
      optCard.querySelector("#s-con").addEventListener("input", (e) => {
        mriContrast.contrast = parseFloat(e.target.value);
        optCard.querySelector("#v-con").textContent = mriContrast.contrast.toFixed(1);
        updateMRISlices();
      });
      optCard.querySelector("#fdbs-contact-rois-only").addEventListener("change", (e) => {
        contactRoisOnlyOnLoad = e.target.checked;
      });
      optCard.querySelector("#fdbs-filter-contact-rois").addEventListener("click", () => {
        const hits = filterVisibleToLeadContacts(null);
        atlasFilterStatus = `Filtered all loaded atlases: showing <b>${hits}</b> ROIs containing lead contacts.`;
        renderSidebar();
      });
      optCard.querySelector("#fdbs-show-all-rois").addEventListener("click", () => {
        for (const en of structEntries) {
          visibleStructCodes.add(structKey(en.meta));
        }
        applyStructVis();
        atlasFilterStatus = `Showing all <b>${structEntries.length}</b> loaded ROIs.`;
        renderSidebar();
      });
      ["lh", "rh", "midline"].forEach((h) => {
        optCard.querySelector(`#h-${h === "midline" ? "mid" : h}`).addEventListener("change", (e) => {
          visibleHemi[h] = e.target.checked;
          applyVis();
          computeLocalizationAndConnectomics(false);
        });
      });
    }
  }

  // ---- Export Builders (SVG Atlas-Only, CSV Tables, PDF Report, JSON, ZIP of All) ----
  function buildAtlasSVGString() {
    const w = renderer.domElement.clientWidth || renderer.domElement.width || 1280;
    const h = renderer.domElement.clientHeight || renderer.domElement.height || 720;

    // Hide tracts, FX & handles for clean transparent 3D atlas surface render
    const prevTractsVis = tractsGroup.visible;
    const prevFxVis = fxGroup.visible;
    const prevGizmoVis = gizmoGroup.visible;
    tractsGroup.visible = false;
    fxGroup.visible = false;
    gizmoGroup.visible = false;
    renderer.setClearColor(0x000000, 0);
    renderer.render(scene, camera);
    const atlasPng = renderer.domElement.toDataURL("image/png");
    tractsGroup.visible = prevTractsVis;
    fxGroup.visible = prevFxVis;
    gizmoGroup.visible = prevGizmoVis;
    renderer.render(scene, camera);

    const tmpV = new THREE.Vector3();
    const tractLayers = [];
    for (const te of tractEntries) {
      if (!te.lines.visible) continue;
      const t = te.meta;
      const nPts = t.nPts;
      const raw = te.raw;
      const lineIndices = tractsMode === "activated" || (overlapView.on && !overlapView.whole)
        ? te.activatedLineIndices
        : Array.from({ length: t.nLines }, (_, i) => i);
      if (lineIndices.length === 0) continue;

      const paths = [];
      for (const l of lineIndices) {
        const baseOff = l * nPts * 3;
        let d = "";
        for (let p = 0; p < nPts; p++) {
          tmpV.set(raw[baseOff + p * 3], raw[baseOff + p * 3 + 1], raw[baseOff + p * 3 + 2]).project(camera);
          if (tmpV.z < -1 || tmpV.z > 1) continue;
          const sx = ((tmpV.x * 0.5 + 0.5) * w).toFixed(1);
          const sy = ((-tmpV.y * 0.5 + 0.5) * h).toFixed(1);
          d += (d === "" ? `M${sx},${sy}` : `L${sx},${sy}`);
        }
        if (d) paths.push(`<path d="${d}" />`);
      }
      if (paths.length > 0) {
        const safeId = t.id.replace(/[^a-zA-Z0-9_-]/g, "_");
        tractLayers.push(
          `  <g id="tract_${safeId}" fill="none" stroke="${t.color}" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round" stroke-opacity="0.82">\n    ${paths.join("\n    ")}\n  </g>`
        );
      }
    }

    // 3. Project pinned 3D annotations into editable SVG vector callouts + curved Bezier connectors
    const escXml = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
    const annLayers = [];
    for (const ann of annotations) {
      const node = annNodes.get(ann.id);
      tmpV.set(ann.pos3D[0], ann.pos3D[1], ann.pos3D[2]).project(camera);
      if (tmpV.z < -1 || tmpV.z > 1) continue;
      const ax = (tmpV.x * 0.5 + 0.5) * w;
      const ay = (-tmpV.y * 0.5 + 0.5) * h;
      let lx = ax, ly = ay, rulerSvg = "";
      if (ann.pos3DEnd) {
        tmpV.set(ann.pos3DEnd[0], ann.pos3DEnd[1], ann.pos3DEnd[2]).project(camera);
        const bx = (tmpV.x * 0.5 + 0.5) * w;
        const by = (-tmpV.y * 0.5 + 0.5) * h;
        lx = (ax + bx) * 0.5; ly = (ay + by) * 0.5;
        rulerSvg =
          `    <line x1="${ax.toFixed(1)}" y1="${ay.toFixed(1)}" x2="${bx.toFixed(1)}" y2="${by.toFixed(1)}" stroke="${ann.color}" stroke-width="2.2" stroke-dasharray="5 3" stroke-linecap="round" opacity="0.96" />\n` +
          `    <circle cx="${bx.toFixed(1)}" cy="${by.toFixed(1)}" r="6.5" fill="none" stroke="${ann.color}" stroke-width="1.4" opacity="0.65" />\n` +
          `    <circle cx="${bx.toFixed(1)}" cy="${by.toFixed(1)}" r="3.6" fill="#ffffff" stroke="${ann.color}" stroke-width="1.8" />\n`;
      }
      const cardW = (node && node.card.offsetWidth) || Math.min(300, Math.max(140, ann.text.length * ann.fontSize * 0.58 + 24));
      const cardH = (node && node.card.offsetHeight) || (ann.fontSize * 1.9 + 14);
      const cx = Math.max(8, Math.min(w - cardW - 8, lx + ann.ox));
      const cy = Math.max(76, Math.min(h - cardH - 8, ly + ann.oy));
      const attachRight = lx > cx + cardW * 0.5;
      const ex = attachRight ? cx + cardW : cx;
      const ey = cy + cardH * 0.5;
      const midX = (lx + ex) * 0.5;
      const isLight = root.dataset.theme === "light";
      const textFill = isLight ? "#081536" : "#f8fafc";
      const frostBase = isLight ? "rgba(255, 255, 255, 0.58)" : "rgba(10, 22, 52, 0.38)";
      const tintFill = hexToRgba(ann.color, 0.24);
      annLayers.push(
        `  <g id="${ann.id}">\n` +
        rulerSvg +
        `    <path d="M ${lx.toFixed(1)} ${ly.toFixed(1)} C ${midX.toFixed(1)} ${ly.toFixed(1)}, ${midX.toFixed(1)} ${ey.toFixed(1)}, ${ex.toFixed(1)} ${ey.toFixed(1)}" fill="none" stroke="${ann.color}" stroke-width="1.9" stroke-linecap="round" opacity="0.92" />\n` +
        `    <circle cx="${ax.toFixed(1)}" cy="${ay.toFixed(1)}" r="7" fill="none" stroke="${ann.color}" stroke-width="1.4" opacity="0.55" />\n` +
        `    <circle cx="${ax.toFixed(1)}" cy="${ay.toFixed(1)}" r="3.8" fill="${ann.color}" stroke="#ffffff" stroke-width="1.4" />\n` +
        `    <rect x="${cx.toFixed(1)}" y="${cy.toFixed(1)}" width="${cardW.toFixed(1)}" height="${cardH.toFixed(1)}" rx="12" ry="12" fill="${frostBase}" />\n` +
        `    <rect x="${cx.toFixed(1)}" y="${cy.toFixed(1)}" width="${cardW.toFixed(1)}" height="${cardH.toFixed(1)}" rx="12" ry="12" fill="${tintFill}" stroke="${ann.color}" stroke-width="1.5" />\n` +
        `    <line x1="${(cx + 12).toFixed(1)}" y1="${(cy + 1).toFixed(1)}" x2="${(cx + cardW - 12).toFixed(1)}" y2="${(cy + 1).toFixed(1)}" stroke="rgba(255,255,255,0.28)" stroke-width="1" />\n` +
        `    <circle cx="${(cx + 14).toFixed(1)}" cy="${(cy + cardH * 0.5).toFixed(1)}" r="4" fill="${ann.color}" />\n` +
        `    <text x="${(cx + 24).toFixed(1)}" y="${(cy + cardH * 0.5 + ann.fontSize * 0.34).toFixed(1)}" fill="${textFill}" font-family="Helvetica Neue, Helvetica, Arial, sans-serif" font-size="${ann.fontSize}" font-weight="600">${escXml(ann.text)}</text>\n` +
        `  </g>`
      );
    }

    return [
      `<?xml version="1.0" encoding="UTF-8"?>`,
      `<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}">`,
      `  <g id="focus-atlas-3d">`,
      `    <image x="0" y="0" width="${w}" height="${h}" href="${atlasPng}" />`,
      `  </g>`,
      `  <g id="focus-connectome-vectors">`,
      ...tractLayers,
      `  </g>`,
      `  <g id="focus-annotations">`,
      ...annLayers,
      `  </g>`,
      `</svg>`,
    ].join("\n");
  }

  function exportAtlasSVG() {
    const svg = buildAtlasSVGString();
    const blob = new Blob([svg], { type: "image/svg+xml;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "FixelDBS_Atlas.svg";
    a.click();
    URL.revokeObjectURL(a.href);
  }

  function buildCSVString() {
    const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const rows = [
      ["SECTION", "ID_OR_CODE", "NAME_OR_MODEL", "HEMI_OR_CONTACTS", "METRIC_1", "METRIC_2", "METRIC_3", "METRIC_4"],
    ];
    // Patient Pipeline, Co-Registration, Normalization & Orientation QC Statistics
    if (patient.mriVol) {
      rows.push(["PIPELINE_INPUT", "PREOP_MRI", patient.mriVol.name, "native", `shape=${patient.mriVol.shape.join("x")}`, `spacing=${patient.mriVol.spacing.map((v) => v.toFixed(2)).join("x")}mm`, `range=[${Math.round(patient.mriVol.min)},${Math.round(patient.mriVol.max)}]`, ""]);
    }
    if (patient.ctVol) {
      rows.push(["PIPELINE_INPUT", `POSTOP_${patient.postopModality.toUpperCase()}`, patient.ctVol.name, "native", `shape=${patient.ctVol.shape.join("x")}`, `spacing=${patient.ctVol.spacing.map((v) => v.toFixed(2)).join("x")}mm`, `range=[${Math.round(patient.ctVol.min)},${Math.round(patient.ctVol.max)}]`, ""]);
    }
    if (patient.coregRes) {
      const cr = patient.coregRes, p = cr.params || {};
      rows.push([
        "PIPELINE_COREG", "6DOF_RIGID", `${patient.postopModality.toUpperCase()}->Preop_MRI`, patient.brainShiftPass ? "brain_shift_on" : "brain_shift_off",
        `NMI=${cr.nmiBefore}->${cr.nmiAfter}`, `elapsed=${cr.elapsedMs}ms`,
        `t=(${(p.tx || 0).toFixed(2)};${(p.ty || 0).toFixed(2)};${(p.tz || 0).toFixed(2)})mm`,
        `r=(${(p.rx || 0).toFixed(2)};${(p.ry || 0).toFixed(2)};${(p.rz || 0).toFixed(2)})deg`,
      ]);
    }
    if (patient.normRes) {
      const nr = patient.normRes, p = nr.params || {};
      rows.push([
        "PIPELINE_NORM", "MRI->MNI152", nr.engine || "12-DOF", `atlases=${loadedAtlases.size}`,
        `NMI=${nr.nmiBefore}->${nr.nmiAfter}`, `elapsed=${nr.elapsedMs}ms`,
        `t=(${(p.tx || 0).toFixed(2)};${(p.ty || 0).toFixed(2)};${(p.tz || 0).toFixed(2)})mm;r=(${(p.rx || 0).toFixed(2)};${(p.ry || 0).toFixed(2)};${(p.rz || 0).toFixed(2)})deg`,
        `s=(${(p.sx || 1).toFixed(3)};${(p.sy || 1).toFixed(3)};${(p.sz || 1).toFixed(3)})`,
      ]);
      if (nr.synthStats) {
        const sm = nr.synthStats;
        rows.push([
          "PIPELINE_SYNTHMORPH", "FP16_WARP", `EP=${sm.epUsed}`, `grid=${sm.gridSize}^3`,
          `meanDisp=${sm.meanSubcortexDispMm}mm`, `maxDisp=${sm.maxDispMm}mm`, `elapsed=${sm.elapsedMs}ms`, "",
        ]);
      }
    }
    const wn = patient.warpNudge;
    if (wn && (Math.abs(wn.dx) > 0.01 || Math.abs(wn.dy) > 0.01 || Math.abs(wn.dz) > 0.01)) {
      rows.push(["PIPELINE_WARPDRIVE", "GAUSSIAN_NUDGE", "Manual_Refinement", `sigma=${wn.sigma}mm`, `dx=${wn.dx}mm`, `dy=${wn.dy}mm`, `dz=${wn.dz}mm`, `center=(${wn.cx};${wn.cy};${wn.cz})`]);
    }
    if (patient.leadRes) {
      for (const side of ["left", "right"]) {
        const lf = patient.leadRes[side];
        if (!lf) continue;
        rows.push([
          "LEAD_FIT_QC", side.toUpperCase(), `${patient.postopModality.toUpperCase()}_RANSAC_PCA`, lf.robust === false ? "CHECK_QC" : "ROBUST_PASS",
          `tip=(${lf.tip.join(";")})`, `ring=${lf.ringDeg};arc=${lf.arcDeg}`, `inlierVoxels=${lf.nVoxels}`, "",
        ]);
      }
    }
    for (const side of ["left", "right"]) {
      const or = orientState.results?.[side];
      if (!or) continue;
      rows.push([
        "ORIENTATION_QC", side.toUpperCase(), or.method || "diode_v2", `polar=${or.polarAngleDeg}deg(${or.polarQuality})`,
        `angle=${or.angleDeg}deg`, `alt180=${or.altAngleDeg}deg`, `confidence=${or.confidence}%`, `markerDist=${or.markerDistMm}mm`,
      ]);
    }
    for (const l of leads) {
      if (!l.enabled) continue;
      const c = getActiveLeadCentroid(l);
      rows.push([
        "LEAD", l.label, l.model, l.activeContacts.join(";"),
        `tip=(${l.tip.join(";")})`, `centroid=(${c.map((v) => v.toFixed(2)).join(";")})`,
        `ring=${l.ringDeg};arc=${l.arcDeg};rot=${l.rotDeg || 0}`, `I=${l.amplitudeMa}mA`,
      ]);
      const vr = vtaResults.get(l.id);
      if (vr) {
        const u = vr.used;
        rows.push([
          "VTA", l.label, u.method, `cathode=${u.cathodes.join("+")};anode=${u.anodes.join("+") || "case"}`,
          `${vr.volume.toFixed(1)} mm3`, `r_eq=${vr.radius.toFixed(2)}mm`, `I=${u.mA}mA;U=${u.volts}V;Z=${u.ohm}ohm;PW=${u.pwUs}us`,
          `fiber=${u.diamUm}um${vr.clipped ? ";CLIPPED" : ""}`,
        ]);
      }
    }
    for (const o of lastOverlaps) {
      rows.push(["NUCLEUS_OVERLAP", o.code, o.name, o.hemi, `${o.vtaPct}% VTA`, `${o.overlapMm3} mm3`, `${o.structPct}% struct`, `${o.distMm} mm`]);
    }
    for (const h of lastTractHits) {
      rows.push(["TRACT_RECRUITED", h.id, h.name, h.hemi, `${h.activatedPct}%`, `${h.activatedLines}/${h.totalLines}`, h.group, ""]);
    }
    if (qcInspector) {
      const qcm = qcInspector.getQCMetrics();
      for (const [tag, m] of [["QC_COREGISTRATION", qcm.coreg], ["QC_NORMALIZATION", qcm.norm]]) {
        rows.push([
          tag,
          m.status,
          `${m.labelA} vs ${m.labelB}`,
          m.available ? `ResidualNmiShift=${m.meanEdgeDevMm}mm` : "N/A",
          m.available ? `PeakAxis=${m.hd95Mm}mm` : "",
          m.available ? `AlignScore=${m.edgeOverlapPct}%` : "",
          m.nmiAfter != null ? `NMI:${m.nmiBefore}->${m.nmiAfter}` : "",
          "",
        ]);
      }
    }
    return rows.map((r) => r.map(esc).join(",")).join("\n");
  }

  function exportCSV() {
    const blob = new Blob([buildCSVString()], { type: "text/csv;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "Fixelead_Data.csv";
    a.click();
    URL.revokeObjectURL(a.href);
  }

  function buildJSONString() {
    const fmtOrient = (o) => o ? {
      method: o.method, angleDeg: o.angleDeg, altAngleDeg: o.altAngleDeg,
      comAngleDeg: o.comAngleDeg, diodeAngleDeg: o.diodeAngleDeg,
      polarAngleDeg: o.polarAngleDeg, polarQuality: o.polarQuality,
      confidence: o.confidence, markerDistMm: o.markerDistMm,
    } : null;
    return JSON.stringify({
      app: "Fixelead",
      atlas: "FOCUS Atlas (Friedrich et al., Neuron 2027)",
      doi: "https://doi.org/10.1016/j.neuron.2026.11.003",
      generatedAt: new Date().toISOString(),
      preset: presetSel.value,
      registrationQC: qcInspector ? qcInspector.getQCMetrics() : null,
      loadedAtlases: [...loadedAtlases],
      pipeline: {
        preopMri: patient.mriVol ? { name: patient.mriVol.name, shape: patient.mriVol.shape, spacingMm: patient.mriVol.spacing } : null,
        postopScan: patient.ctVol ? { name: patient.ctVol.name, modality: patient.postopModality, shape: patient.ctVol.shape, spacingMm: patient.ctVol.spacing } : null,
        coregistration: patient.coregRes ? {
          nmiBefore: patient.coregRes.nmiBefore, nmiAfter: patient.coregRes.nmiAfter,
          elapsedMs: patient.coregRes.elapsedMs, brainShiftPass: patient.brainShiftPass,
          params: patient.coregRes.params,
        } : null,
        normalization: patient.normRes ? {
          engine: patient.normRes.engine,
          nmiBefore: patient.normRes.nmiBefore, nmiAfter: patient.normRes.nmiAfter,
          elapsedMs: patient.normRes.elapsedMs, params: patient.normRes.params,
          synthMorph: patient.normRes.synthStats || null,
        } : null,
        warpDriveNudge: patient.warpNudge,
        leadFitQC: patient.leadRes ? {
          modality: patient.leadRes.modality,
          left: patient.leadRes.left, right: patient.leadRes.right,
          leftCount: patient.leadRes.leftCount, rightCount: patient.leadRes.rightCount,
        } : null,
        orientationQC: {
          method: orientState.method,
          left: fmtOrient(orientState.results?.left),
          right: fmtOrient(orientState.results?.right),
        },
      },
      leads,
      vta: leads.filter((l) => l.enabled && vtaResults.has(l.id)).map((l) => {
        const r = vtaResults.get(l.id);
        return { lead: l.id, ...r.used, volumeMm3: +r.volume.toFixed(2), equivalentRadiusMm: +r.radius.toFixed(3), clipped: r.clipped };
      }),
      annotations: annotations.map(({ pos3D, color, text }) => ({ pos3D, color, text })),
      overlappingStructures: lastOverlaps,
      activatedTracts: lastTractHits,
    }, null, 2);
  }

  function captureAnnotated3DDataURL() {
    const savedOff = curDrawerOffsetPx;
    applyCameraCentering(0);
    const prevGizmoVis = gizmoGroup.visible;
    gizmoGroup.visible = false;
    renderer.render(scene, camera);
    const w = renderer.domElement.clientWidth || 1280;
    const h = renderer.domElement.clientHeight || 720;
    const scale = Math.min(2, renderer.domElement.width / Math.max(1, w));

    const off = document.createElement("canvas");
    off.width = Math.round(w * scale);
    off.height = Math.round(h * scale);
    const ctx = off.getContext("2d");
    // Background matching current theme
    const isLight = root.dataset.theme === "light";
    const bgGrad = ctx.createRadialGradient(off.width * 0.5, off.height * 0.46, 10, off.width * 0.5, off.height * 0.46, off.width * 0.7);
    if (isLight) { bgGrad.addColorStop(0, "#f6f9ff"); bgGrad.addColorStop(1, "#cbdcf5"); }
    else { bgGrad.addColorStop(0, "#112a60"); bgGrad.addColorStop(1, "#020714"); }
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, off.width, off.height);
    ctx.drawImage(renderer.domElement, 0, 0, off.width, off.height);

    // Draw pinned annotations + curved Bezier connectors on top
    ctx.save();
    ctx.scale(scale, scale);
    const tmpV = new THREE.Vector3();
    for (const ann of annotations) {
      const node = annNodes.get(ann.id);
      tmpV.set(ann.pos3D[0], ann.pos3D[1], ann.pos3D[2]).project(camera);
      if (tmpV.z < -1 || tmpV.z > 1) continue;
      const ax = (tmpV.x * 0.5 + 0.5) * w;
      const ay = (-tmpV.y * 0.5 + 0.5) * h;
      let lx = ax, ly = ay;
      if (ann.pos3DEnd) {
        tmpV.set(ann.pos3DEnd[0], ann.pos3DEnd[1], ann.pos3DEnd[2]).project(camera);
        const bx = (tmpV.x * 0.5 + 0.5) * w;
        const by = (-tmpV.y * 0.5 + 0.5) * h;
        lx = (ax + bx) * 0.5; ly = (ay + by) * 0.5;
        ctx.save();
        ctx.setLineDash([5, 3]);
        ctx.beginPath();
        ctx.moveTo(ax, ay); ctx.lineTo(bx, by);
        ctx.strokeStyle = ann.color; ctx.lineWidth = 2.2; ctx.stroke();
        ctx.restore();
        ctx.beginPath(); ctx.arc(bx, by, 6.5, 0, Math.PI * 2);
        ctx.strokeStyle = hexToRgba(ann.color, 0.65); ctx.lineWidth = 1.4; ctx.stroke();
        ctx.beginPath(); ctx.arc(bx, by, 3.6, 0, Math.PI * 2);
        ctx.fillStyle = "#ffffff"; ctx.fill(); ctx.strokeStyle = ann.color; ctx.lineWidth = 1.8; ctx.stroke();
      }
      const cardW = (node && node.card.offsetWidth) || Math.min(300, Math.max(140, ann.text.length * ann.fontSize * 0.58 + 24));
      const cardH = (node && node.card.offsetHeight) || (ann.fontSize * 1.9 + 14);
      const cx = Math.max(8, Math.min(w - cardW - 8, lx + ann.ox));
      const cy = Math.max(76, Math.min(h - cardH - 8, ly + ann.oy));
      const attachRight = lx > cx + cardW * 0.5;
      const ex = attachRight ? cx + cardW : cx;
      const ey = cy + cardH * 0.5;
      const midX = (lx + ex) * 0.5;

      // Curved Bezier connector
      ctx.beginPath();
      ctx.moveTo(lx, ly);
      ctx.bezierCurveTo(midX, ly, midX, ey, ex, ey);
      ctx.strokeStyle = ann.color;
      ctx.lineWidth = 2;
      ctx.stroke();

      // Anchor ring & dot
      ctx.beginPath();
      ctx.arc(ax, ay, 7, 0, Math.PI * 2);
      ctx.strokeStyle = hexToRgba(ann.color, 0.55);
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(ax, ay, 3.8, 0, Math.PI * 2);
      ctx.fillStyle = ann.color;
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.4;
      ctx.stroke();

      // Rounded glassy callout card matching exact main-panel region-tinted style
      ctx.beginPath();
      ctx.roundRect(cx, cy, cardW, cardH, 12);
      ctx.fillStyle = isLight ? "rgba(255, 255, 255, 0.58)" : "rgba(10, 22, 52, 0.38)";
      ctx.fill();
      ctx.fillStyle = hexToRgba(ann.color, 0.24);
      ctx.fill();
      ctx.strokeStyle = ann.color;
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // Top inner glass highlight + colored indicator dot
      ctx.beginPath();
      ctx.moveTo(cx + 12, cy + 1);
      ctx.lineTo(cx + cardW - 12, cy + 1);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(cx + 14, cy + cardH * 0.5, 4, 0, Math.PI * 2);
      ctx.fillStyle = ann.color;
      ctx.fill();

      // Label text (Nature figure house font: Helvetica Neue / Arial)
      ctx.font = `600 ${ann.fontSize}px "Helvetica Neue", Helvetica, Arial, sans-serif`;
      ctx.fillStyle = isLight ? "#081536" : "#f8fafc";
      ctx.textBaseline = "middle";
      ctx.fillText(ann.text, cx + 24, cy + cardH * 0.5, cardW - 32);
    }
    ctx.restore();

    gizmoGroup.visible = prevGizmoVis;
    applyCameraCentering(savedOff);
    renderer.render(scene, camera);
    return off.toDataURL("image/png");
  }

  async function buildPDFDoc() {
    const { jsPDF } = await import("https://esm.sh/jspdf@2.5.2");
    const doc = new jsPDF({ orientation: "portrait", unit: "mm", format: "a4" });
    const img3D = captureAnnotated3DDataURL();

    const prevShow2D = showSlices2D;
    const prevSlicePos = { ...slicePos };
    const prevSliceSrc = patient.sliceSource;
    showSlices2D = true;

    const enabledLeads = leads.filter((l) => l.enabled);
    const sliceTargets = enabledLeads.length
      ? enabledLeads.map((l) => ({ label: l.label, color: l.color || "#FA4616", pos: getActiveLeadCentroid(l) }))
      : [{ label: "Current View", color: "#FA4616", pos: [prevSlicePos.x, prevSlicePos.y, prevSlicePos.z] }];

    const captureTriplanarSet = (sourceKey) => {
      patient.sliceSource = sourceKey;
      return sliceTargets.map((t) => {
        slicePos = { x: t.pos[0], y: t.pos[1], z: t.pos[2] };
        updateMRISlices();
        return {
          label: t.label,
          pos: t.pos,
          ax: cAx.toDataURL("image/png"),
          cor: cCor.toDataURL("image/png"),
          sag: cSag.toDataURL("image/png"),
        };
      });
    };

    const slices7T = captureTriplanarSet("7t");
    const hasWarpedMri = !!(patient.warpedMriU8 && patient.warpedMriU8.byteLength > 0);
    const hasWarpedCt = !!(patient.warpedCtU8 && patient.warpedCtU8.byteLength > 0);
    const slicesWarpedMri = hasWarpedMri ? captureTriplanarSet("patient_mri") : null;
    const slicesWarpedCt = hasWarpedCt ? captureTriplanarSet("patient_ct") : null;
    const slicesWarpedBlend = (hasWarpedMri || hasWarpedCt) ? captureTriplanarSet("blend") : null;

    // Restore user state cleanly
    slicePos = prevSlicePos;
    patient.sliceSource = prevSliceSrc;
    showSlices2D = prevShow2D;
    if (showSlices2D || showSlices3D.axial || showSlices3D.coronal || showSlices3D.sagittal) updateMRISlices();

    doc.setFillColor(0, 33, 165);
    doc.rect(0, 0, 210, 24, "F");
    doc.setFillColor(250, 70, 22);
    doc.rect(0, 24, 210, 2.2, "F");
    doc.setTextColor(255, 255, 255);
    doc.setFont("helvetica", "bold");
    doc.setFontSize(18);
    doc.text("FixelDBS", 14, 12);
    doc.setFont("helvetica", "normal");
    doc.setFontSize(9.5);
    doc.text("Subcortical Localization & Connectomics  |  Friedrich et al., Neuron (2027)  |  doi:10.1016/j.neuron.2026.11.003", 14, 19);

    doc.setTextColor(20, 30, 55);
    doc.setFont("helvetica", "normal");
    doc.setFontSize(9);
    doc.text(`Target Preset: ${presetSel.value}     |     Generated: ${new Date().toLocaleString()}`, 14, 33);

    const aspect = (renderer.domElement.width || 16) / (renderer.domElement.height || 9);
    const w3d = 182;
    const h3d = Math.min(76, w3d / aspect);
    doc.setDrawColor(0, 33, 165);
    doc.setLineWidth(0.4);
    doc.addImage(img3D, "PNG", 14, 37, w3d, h3d);
    doc.rect(14, 37, w3d, h3d);

    const drawTriplanarRow = (row, yTop, shRow) => {
      const swRow = 58;
      doc.setFont("helvetica", "bold");
      doc.setFontSize(8.8);
      doc.setTextColor(15, 23, 42);
      doc.text(`${row.label}  —  MNI (${row.pos[0].toFixed(1)}, ${row.pos[1].toFixed(1)}, ${row.pos[2].toFixed(1)}) mm`, 14, yTop);
      const yImg = yTop + 2.2;
      doc.setDrawColor(0, 33, 165);
      doc.setLineWidth(0.25);
      doc.addImage(row.ax, "PNG", 14, yImg, swRow, shRow);
      doc.rect(14, yImg, swRow, shRow);
      doc.addImage(row.cor, "PNG", 76, yImg, swRow, shRow);
      doc.rect(76, yImg, swRow, shRow);
      doc.addImage(row.sag, "PNG", 138, yImg, swRow, shRow);
      doc.rect(138, yImg, swRow, shRow);
      doc.setFont("helvetica", "oblique");
      doc.setFontSize(8.0);
      doc.setTextColor(50, 65, 95);
      doc.text(`Axial z = ${row.pos[2].toFixed(1)} mm`, 14, yImg + shRow + 3.6);
      doc.text(`Coronal y = ${row.pos[1].toFixed(1)} mm`, 76, yImg + shRow + 3.6);
      doc.text(`Sagittal x = ${row.pos[0].toFixed(1)} mm`, 138, yImg + shRow + 3.6);
      return yImg + shRow + 7.5;
    };

    let y = 37 + h3d + 5.5;
    doc.setFont("helvetica", "bold");
    doc.setFontSize(10.5);
    doc.setTextColor(0, 33, 165);
    doc.text("7T Ex Vivo MNI Tri-Planar Slices (Bilateral)", 14, y);
    y += 4.5;
    const sh7t = slices7T.length > 1 ? 35 : 42;
    for (const row of slices7T) {
      y = drawTriplanarRow(row, y, sh7t);
    }
    y += 2;

    doc.setFont("helvetica", "bold");
    doc.setFontSize(10.5);
    doc.setTextColor(0, 33, 165);
    doc.text("1. DBS Electrode & Stimulation Parameters", 14, y);
    y += 5;
    doc.setFont("helvetica", "normal");
    doc.setFontSize(8.5);
    doc.setTextColor(15, 23, 42);
    for (const l of leads) {
      if (!l.enabled) continue;
      const c = getActiveLeadCentroid(l);
      const line = `${l.label} (${l.model}): Tip=(${l.tip.join(", ")}) mm | Active=[${l.activeContacts.join(", ")}] | ` +
        `Centroid=(${c.map((v) => v.toFixed(1)).join(", ")}) mm | I=${l.amplitudeMa.toFixed(1)} mA | ${vtaSummary(l)} | ` +
        `Ring=${l.ringDeg} deg, Arc=${l.arcDeg} deg, Rot=${l.rotDeg || 0} deg`;
      const split = doc.splitTextToSize(line, 182);
      doc.text(split, 14, y);
      y += split.length * 4.5 + 1.5;
    }

    const addSlicePageBanner = (subtitle) => {
      doc.addPage();
      doc.setFillColor(0, 33, 165);
      doc.rect(0, 0, 210, 12, "F");
      doc.setFillColor(250, 70, 22);
      doc.rect(0, 12, 210, 1.2, "F");
      doc.setTextColor(255, 255, 255);
      doc.setFont("helvetica", "bold");
      doc.setFontSize(10.5);
      doc.text(subtitle, 14, 8);
      return 20;
    };

    // Bilateral Warped Patient MNI Tri-Planar Slices (Pre-op MRI, Post-op CT/MRI, and Fusion Blend)
    const warpedModalities = [];
    if (slicesWarpedMri) warpedModalities.push({ title: "Warped Patient Pre-op MRI (MNI152 Space) — Both Hemispheres", rows: slicesWarpedMri });
    if (slicesWarpedCt) {
      const postLbl = patient.postopModality === "mri" ? "Warped Patient Post-op MRI (MNI152 Space)" : "Warped Patient Post-op CT (MNI152 Space)";
      warpedModalities.push({ title: `${postLbl} — Both Hemispheres`, rows: slicesWarpedCt });
    }
    if (slicesWarpedBlend) warpedModalities.push({ title: "Warped Patient Fusion Blend (Pre-op MRI + Post-op CT/MRI / 7T Overlay) — Both Hemispheres", rows: slicesWarpedBlend });

    if (warpedModalities.length > 0) {
      let yw = addSlicePageBanner("FixelDBS — Bilateral Warped Patient MNI152 Tri-Planar Slices");
      const shW = 34;
      for (const mod of warpedModalities) {
        const neededH = 8 + mod.rows.length * (shW + 10.5);
        if (yw + neededH > 286) {
          yw = addSlicePageBanner("FixelDBS — Bilateral Warped Patient MNI152 Tri-Planar Slices (cont.)");
        }
        doc.setFont("helvetica", "bold");
        doc.setFontSize(10.2);
        doc.setTextColor(0, 33, 165);
        doc.text(mod.title, 14, yw);
        yw += 4.5;
        for (const row of mod.rows) {
          yw = drawTriplanarRow(row, yw, shW);
        }
        yw += 3.5;
      }
    }

    const addPageHeader = (subtitle) => {
      doc.addPage();
      doc.setFillColor(0, 33, 165);
      doc.rect(0, 0, 210, 12, "F");
      doc.setFillColor(250, 70, 22);
      doc.rect(0, 12, 210, 1.2, "F");
      doc.setTextColor(255, 255, 255);
      doc.setFont("helvetica", "bold");
      doc.setFontSize(10.5);
      doc.text(subtitle, 14, 8);
      return 21;
    };

    let y2 = addPageHeader("FixelDBS — Quantitative Localization, Pipeline QC & Connectomics");
    let secNum = 2;

    // Include Patient Co-Registration, Normalization, Lead Fit & Orientation QC Statistics when present
    const hasPipelineData = Boolean(patient.coregRes || patient.normRes || patient.leadRes || orientState.results?.left || orientState.results?.right);
    if (hasPipelineData) {
      doc.setTextColor(0, 33, 165);
      doc.setFont("helvetica", "bold");
      doc.setFontSize(11.5);
      doc.text(`${secNum++}. Native-to-MNI Pipeline, Co-Registration & Orientation QC`, 14, y2);
      y2 += 5.5;

      const pdfAscii = (s) => String(s ?? "")
        .replace(/\u0394\u0304/g, "meanDisp")
        .replace(/\u0394/g, "d")
        .replace(/\u00B3/g, "^3")
        .replace(/\u00B2/g, "^2")
        .replace(/\u2192/g, "->")
        .replace(/\u2212/g, "-")
        .replace(/\u2014/g, "-")
        .replace(/\u2013/g, "-")
        .replace(/\u00B1/g, "+/-")
        .replace(/\u00D7/g, "x")
        .replace(/\u00B0/g, " deg")
        .replace(/\u00B7/g, "|")
        .replace(/\u03BC/g, "u")
        .replace(/[^\x20-\x7E]/g, "");

      // Subtle shaded QC summary box (WinAnsi-safe + multi-line wrapped)
      const qcLines = [];
      if (patient.mriVol) {
        qcLines.push(["Pre-op MRI", `${patient.mriVol.name}  |  Shape: ${patient.mriVol.shape.join("x")}  |  Voxel: ${patient.mriVol.spacing.map((v) => v.toFixed(2)).join("x")} mm`]);
      }
      if (patient.ctVol) {
        qcLines.push([`Post-op ${patient.postopModality.toUpperCase()}`, `${patient.ctVol.name}  |  Shape: ${patient.ctVol.shape.join("x")}  |  Voxel: ${patient.ctVol.spacing.map((v) => v.toFixed(2)).join("x")} mm`]);
      }
      if (patient.coregRes) {
        const cr = patient.coregRes, p = cr.params || {};
        const crEng = cr.engine ? `${cr.engine}  |  ` : "";
        qcLines.push([
          "Co-Registration",
          `${crEng}NMI: ${cr.nmiBefore} -> ${cr.nmiAfter} (${cr.elapsedMs} ms)  |  t=(${(p.tx || 0).toFixed(1)}, ${(p.ty || 0).toFixed(1)}, ${(p.tz || 0).toFixed(1)}) mm  |  r=(${(p.rx || 0).toFixed(1)}, ${(p.ry || 0).toFixed(1)}, ${(p.rz || 0).toFixed(1)}) deg`,
        ]);
      }
      if (patient.normRes) {
        const nr = patient.normRes, p = nr.params || {};
        qcLines.push([
          "MRI -> MNI Norm",
          `${nr.engine}  |  NMI: ${nr.nmiBefore} -> ${nr.nmiAfter} (${nr.elapsedMs} ms)`,
        ]);
        qcLines.push([
          "Affine Params",
          `t=(${(p.tx || 0).toFixed(1)}, ${(p.ty || 0).toFixed(1)}, ${(p.tz || 0).toFixed(1)}) mm  |  r=(${(p.rx || 0).toFixed(1)}, ${(p.ry || 0).toFixed(1)}, ${(p.rz || 0).toFixed(1)}) deg  |  s=(${(p.sx || 1).toFixed(3)}, ${(p.sy || 1).toFixed(3)}, ${(p.sz || 1).toFixed(3)})`,
        ]);
        if (nr.synthStats) {
          const sm = nr.synthStats;
          const warpLbl = String(nr.engine || "").includes("SynthMorph") ? "SynthMorph FP16" : "Nonlinear Warp";
          qcLines.push([
            warpLbl,
            `EP: ${sm.epUsed}  |  Grid: ${sm.gridSize}^3 @ 2 mm  |  Mean Subcort Disp: ${sm.meanSubcortexDispMm} mm  |  Max Disp: ${sm.maxDispMm} mm (${sm.elapsedMs} ms)`,
          ]);
        }
      }
      const wn = patient.warpNudge;
      if (wn && (Math.abs(wn.dx) > 0.01 || Math.abs(wn.dy) > 0.01 || Math.abs(wn.dz) > 0.01)) {
        qcLines.push(["Mini-WarpDrive", `dx=${wn.dx.toFixed(1)} mm, dy=${wn.dy.toFixed(1)} mm, dz=${wn.dz.toFixed(1)} mm, sigma=${wn.sigma} mm`]);
      }
      if (patient.leadRes) {
        for (const side of ["left", "right"]) {
          const lf = patient.leadRes[side];
          if (!lf) continue;
          qcLines.push([
            `Auto-Fit (${side === "left" ? "L" : "R"})`,
            `Tip=(${lf.tip.join(", ")}) mm  |  Ring=${lf.ringDeg} deg, Arc=${lf.arcDeg} deg  |  Inliers=${lf.nVoxels} vox  |  RANSAC QC: ${lf.robust === false ? "CHECK SLICE" : "PASS"}`,
          ]);
        }
      }
      for (const side of ["left", "right"]) {
        const or = orientState.results?.[side];
        if (!or) continue;
        const mLabel = or.method === "gantry_forward_rust" ? "3D Gantry Forward-CT"
          : or.method === "template_ncc_rust" ? "3D Template-NCC"
          : or.method === "diode_v3_rust" ? "CT DiODe v3"
          : or.method === "com" ? "CT COM"
          : "CT DiODe v2";
        const uPdf = or.uncertaintyDeg != null ? ` +- ${or.uncertaintyDeg} deg` : "";
        const snrPdf = or.markerSnrSigma != null ? `  |  SNR=${or.markerSnrSigma}sigma` : "";
        qcLines.push([
          `Orient (${side === "left" ? "L" : "R"})`,
          `${mLabel}: phi=${or.angleDeg >= 0 ? "+" : ""}${or.angleDeg}${uPdf} (alt180: ${or.altAngleDeg} deg)  |  CT Polar=${or.polarAngleDeg} deg (${or.polarQuality})  |  Conf=${or.confidence}%${snrPdf}`,
        ]);
      }

      doc.setFont("helvetica", "normal");
      doc.setFontSize(8.1);
      const wrappedQc = qcLines.map(([k, v]) => [pdfAscii(k), doc.splitTextToSize(pdfAscii(v), 142)]);
      const lineStep = 4.4;
      const rowGap = 1.2;
      const boxH = wrappedQc.reduce((acc, [, lns]) => acc + lns.length * lineStep + rowGap, 0) + 5.5;
      doc.setFillColor(243, 246, 253);
      doc.setDrawColor(196, 212, 240);
      doc.setLineWidth(0.3);
      doc.roundedRect(14, y2 - 1.5, 182, boxH, 2, 2, "FD");
      y2 += 3.2;
      doc.setFontSize(8.1);
      for (const [k, lns] of wrappedQc) {
        doc.setFont("helvetica", "bold");
        doc.setTextColor(0, 33, 165);
        doc.text(k, 17, y2);
        doc.setFont("helvetica", "normal");
        doc.setTextColor(15, 23, 42);
        for (let li = 0; li < lns.length; li++) {
          doc.text(lns[li], 48, y2 + li * lineStep);
        }
        y2 += lns.length * lineStep + rowGap;
      }
      y2 += 5.5;
    }

    if (y2 > 225) y2 = addPageHeader("FixelDBS — Multi-Atlas Quantitative Localization & Connectomics");
    doc.setTextColor(0, 33, 165);
    doc.setFont("helvetica", "bold");
    doc.setFontSize(11.5);
    doc.text(`${secNum++}. VTA Anatomical Localization (${loadedAtlases.size} Loaded Atlas${loadedAtlases.size > 1 ? "es" : ""})`, 14, y2);
    y2 += 6;
    doc.setFont("helvetica", "bold");
    doc.setFontSize(8.8);
    doc.setTextColor(15, 23, 42);
    doc.text("Code", 14, y2); doc.text("Structure Name", 34, y2); doc.text("Hemi", 112, y2);
    doc.text("% VTA", 130, y2); doc.text("Overlap (mm3)", 150, y2); doc.text("Dist (mm)", 180, y2);
    doc.setDrawColor(180, 195, 220);
    doc.line(14, y2 + 1.5, 196, y2 + 1.5);
    y2 += 5.8;
    doc.setFont("helvetica", "normal");
    for (const o of lastOverlaps.slice(0, 20)) {
      if (y2 > 282) {
        y2 = addPageHeader("FixelDBS — VTA Localization (Continued)");
        doc.setFont("helvetica", "normal");
        doc.setFontSize(8.8);
        doc.setTextColor(15, 23, 42);
      }
      doc.text(String(o.code).slice(0, 11), 14, y2); doc.text(o.name.slice(0, 42), 34, y2); doc.text(o.hemi, 112, y2);
      doc.text(`${o.vtaPct}%`, 130, y2); doc.text(`${o.overlapMm3}`, 150, y2); doc.text(`${o.distMm}`, 180, y2);
      y2 += 5.0;
    }

    y2 += 7;
    if (y2 > 245) y2 = addPageHeader("FixelDBS — Connectomic Fiber Filtering");
    doc.setFont("helvetica", "bold");
    doc.setFontSize(11.5);
    doc.setTextColor(250, 70, 22);
    doc.text(`${secNum++}. Connectomic Fiber Filtering (Recruited Pathways)`, 14, y2);
    y2 += 6;
    doc.setFontSize(8.8);
    doc.setTextColor(15, 23, 42);
    doc.text("Pathway", 14, y2); doc.text("Circuit Group", 95, y2); doc.text("Hemi", 150, y2); doc.text("% Recruited", 166, y2);
    doc.setDrawColor(235, 195, 180);
    doc.line(14, y2 + 1.5, 196, y2 + 1.5);
    y2 += 5.8;
    doc.setFont("helvetica", "normal");
    for (const h of lastTractHits.slice(0, 22)) {
      if (y2 > 282) {
        y2 = addPageHeader("FixelDBS — Connectomic Fiber Filtering (Continued)");
        doc.setFont("helvetica", "normal");
        doc.setFontSize(8.8);
        doc.setTextColor(15, 23, 42);
      }
      doc.text(h.name.slice(0, 44), 14, y2); doc.text(h.group.slice(0, 28), 95, y2);
      doc.text(h.hemi, 150, y2); doc.text(`${h.activatedPct}% (${h.activatedLines}/${h.totalLines})`, 166, y2);
      y2 += 5.0;
    }
    // Unified Registration QC Section (Co-Registration + Normalization Deviation Visuals & Scorecard)
    if (qcInspector) {
      const qcFigs = qcInspector.captureQCFigures();
      const blocks = [
        { title: "Co-Registration QC (Post-op CT/MRI vs Pre-op MRI) — Edge Contour Deviation", snap: qcFigs.coreg },
        { title: "Normalization QC (Warped Native MRI/CT vs MNI152 7T & Atlases) — Edge & Atlas Contours", snap: qcFigs.norm },
      ].filter((b) => b.snap && b.snap.metrics.available && b.snap.images);
      if (blocks.length > 0) {
        let yq = addPageHeader("Fixelead Registration QC — Co-Registration & Normalization Deviation");
        doc.setTextColor(0, 33, 165);
        doc.setFont("helvetica", "bold");
        doc.setFontSize(11.5);
        doc.text(`${secNum++}. Registration QC: Quantitative Deviation & Multi-Planar Visual Verification`, 14, yq);
        yq += 5.5;
        doc.setFont("helvetica", "normal");
        doc.setFontSize(8.0);
        doc.setTextColor(50, 65, 95);
        doc.text("Color Legend: Cyan = Reference Edges | Orange = Moving Edges | White = Exact Alignment | Colored Outlines = Active 3D Atlas ROIs", 14, yq);
        yq += 6.0;
        for (const blk of blocks) {
          const m = blk.snap.metrics, im = blk.snap.images;
          if (yq + 82 > 286) yq = addPageHeader("Fixelead Registration QC (cont.)");
          doc.setFont("helvetica", "bold");
          doc.setFontSize(9.5);
          doc.setTextColor(0, 33, 165);
          doc.text(blk.title, 14, yq);
          yq += 4.5;
          doc.setFont("helvetica", "normal");
          doc.setFontSize(8.0);
          doc.setTextColor(15, 23, 42);
          doc.text(`Status: ${m.status}  |  Residual NMI Shift: ${m.meanEdgeDevMm} mm  |  Peak Axis: ${m.hd95Mm} mm  |  Align Score: ${m.edgeOverlapPct}%  |  NMI: ${m.nmiBefore ?? "-"} -> ${m.nmiAfter ?? "-"}`, 14, yq);
          yq += 3.5;
          const swRow = 58, shRow = 44;
          doc.setDrawColor(0, 33, 165);
          doc.setLineWidth(0.25);
          doc.addImage(im.ax, "PNG", 14, yq, swRow, shRow); doc.rect(14, yq, swRow, shRow);
          doc.addImage(im.cor, "PNG", 76, yq, swRow, shRow); doc.rect(76, yq, swRow, shRow);
          doc.addImage(im.sag, "PNG", 138, yq, swRow, shRow); doc.rect(138, yq, swRow, shRow);
          doc.setFont("helvetica", "oblique");
          doc.setFontSize(7.8);
          doc.setTextColor(50, 65, 95);
          doc.text(`Axial z = ${m.posMm[2]} mm`, 14, yq + shRow + 3.6);
          doc.text(`Coronal y = ${m.posMm[1]} mm`, 76, yq + shRow + 3.6);
          doc.text(`Sagittal x = ${m.posMm[0]} mm`, 138, yq + shRow + 3.6);
          yq += shRow + 10.5;
        }
      }
    }
    return doc;
  }

  async function exportPDFReport() {
    const trig = root.querySelector("#fdbs-export-trigger");
    const oldText = trig.textContent;
    trig.textContent = "Building PDF...";
    try {
      const doc = await buildPDFDoc();
      doc.save("Fixelead_Report.pdf");
    } catch (err) {
      console.error("PDF export failed:", err);
      alert("PDF export failed: " + err.message);
    } finally {
      trig.textContent = oldText;
    }
  }

  async function exportZipBundle() {
    const trig = root.querySelector("#fdbs-export-trigger");
    const oldText = trig.textContent;
    trig.textContent = "Packing ZIP...";
    try {
      const { default: JSZip } = await import("https://esm.sh/jszip@3.10.1");
      const zip = new JSZip();
      zip.file("Fixelead_Atlas.svg", buildAtlasSVGString());
      const scenePngUrl = captureAnnotated3DDataURL();
      zip.file("Fixelead_Scene.png", scenePngUrl.split(",")[1], { base64: true });
      if (qcInspector) zip.file("Fixelead_Registration_QC.svg", qcInspector.buildQCSvg());
      zip.file("Fixelead_Data.csv", buildCSVString());
      zip.file("Fixelead_Report.json", buildJSONString());
      const pdfDoc = await buildPDFDoc();
      zip.file("Fixelead_Report.pdf", pdfDoc.output("arraybuffer"));
      const blob = await zip.generateAsync({ type: "blob" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "Fixelead_Bundle.zip";
      a.click();
      URL.revokeObjectURL(a.href);
    } catch (err) {
      console.error("ZIP export failed:", err);
      alert("ZIP export failed: " + err.message);
    } finally {
      trig.textContent = oldText;
    }
  }

  // ---- Interactive 3D Raycasting: Click Contacts, Drag Lead Shaft, Hover Tooltip ----
  const raycaster = new THREE.Raycaster();
  const mouse = new THREE.Vector2();
  const dragPlane = new THREE.Plane();
  const dragIntersect = new THREE.Vector3();
  const dragOffset = new THREE.Vector3();
  let draggingLeadIdx = -1;
  let draggingHandleKind = ""; // "handle-tip" | "handle-entry" | "lead-shaft"
  let pointerDownXY = [0, 0];

  function updateMouse(e) {
    const rect = renderer.domElement.getBoundingClientRect();
    mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    return rect;
  }

  renderer.domElement.addEventListener("pointerdown", (e) => {
    pointerDownXY = [e.clientX, e.clientY];
    if (viewMode !== "atlas") return;
    updateMouse(e);
    raycaster.setFromCamera(mouse, camera);

    // 1. Check stereotactic Tip / Entry handles first (highest priority!)
    const handleHits = raycaster.intersectObjects(handleMeshes, false);
    if (handleHits.length > 0) {
      const ud = handleHits[0].object.userData;
      draggingLeadIdx = ud.leadIdx;
      draggingHandleKind = ud.kind;
      activeLeadIdx = ud.leadIdx;
      controls.enabled = false;
      const camDir = new THREE.Vector3();
      camera.getWorldDirection(camDir);
      const anchor = handleHits[0].object.position.clone();
      dragPlane.setFromNormalAndCoplanarPoint(camDir, anchor);
      dragOffset.copy(anchor).sub(handleHits[0].point);
      renderer.domElement.style.cursor = "grabbing";
      return;
    }

    // 2. Direct drag on lead shaft when Adjust Lead handles are active (or Shift+Drag)
    const leadHits = raycaster.intersectObjects(interactiveLeadMeshes, false);
    if (leadHits.length > 0) {
      const ud = leadHits[0].object.userData;
      if (ud.kind === "lead-shaft" && (gizmoLeadIdx === ud.leadIdx || e.shiftKey)) {
        draggingLeadIdx = ud.leadIdx;
        draggingHandleKind = "lead-shaft";
        activeLeadIdx = ud.leadIdx;
        controls.enabled = false;
        const camDir = new THREE.Vector3();
        camera.getWorldDirection(camDir);
        const tipV = new THREE.Vector3(...leads[draggingLeadIdx].tip);
        dragPlane.setFromNormalAndCoplanarPoint(camDir, leadHits[0].point);
        dragOffset.copy(tipV).sub(leadHits[0].point);
        renderer.domElement.style.cursor = "grabbing";
      }
    }
  });

  renderer.domElement.addEventListener("pointermove", (e) => {
    const rect = updateMouse(e);
    raycaster.setFromCamera(mouse, camera);
    if (viewMode !== "atlas") {
      const hit = viewMode === "native" && !e.buttons &&
        raycaster.intersectObjects(nativeScene.meshes().filter((m) => m.visible && m.userData.name), false)[0];
      tooltip.style.display = hit ? "block" : "none";
      if (hit) {
        tooltip.style.left = `${e.clientX - rect.left + 12}px`;
        tooltip.style.top = `${e.clientY - rect.top + 12}px`;
        tooltip.innerHTML = `<div style="font-weight:500;">${hit.object.userData.name}</div><div style="font-size:12px;color:var(--muted);">Labelled on this MRI by brainchop</div>`;
      }
      return;
    }

    if (draggingLeadIdx >= 0) {
      if (raycaster.ray.intersectPlane(dragPlane, dragIntersect)) {
        const pt = dragIntersect.clone().add(dragOffset);
        const lead = leads[draggingLeadIdx];
        if (draggingHandleKind === "handle-entry") {
          // Pivot trajectory smoothly around locked distal tip!
          const tipV = new THREE.Vector3(...lead.tip);
          const dir = pt.clone().sub(tipV);
          if (dir.length() > 3) {
            dir.normalize();
            if (dir.z < 0.12) { dir.z = 0.12; dir.normalize(); }
            lead.arcDeg = Math.max(-45, Math.min(45, Math.round((Math.asin(Math.max(-1, Math.min(1, dir.x))) * 180) / Math.PI)));
            lead.ringDeg = Math.max(20, Math.min(90, Math.round((Math.atan2(dir.z, dir.y) * 180) / Math.PI)));
          }
        } else {
          // Translate tip/whole lead freely in 3D
          lead.tip = [
            Math.round(Math.max(-35, Math.min(35, pt.x)) * 10) / 10,
            Math.round(Math.max(-38, Math.min(20, pt.y)) * 10) / 10,
            Math.round(Math.max(-25, Math.min(18, pt.z)) * 10) / 10,
          ];
        }
        const c = getActiveLeadCentroid(lead);
        slicePos = { x: c[0], y: c[1], z: c[2] };
        updateAll(true);
      }
      return;
    }

    // Hover priority: Stereotactic handles -> Lead contacts/shaft -> Atlas nuclei
    const handleHits = raycaster.intersectObjects(handleMeshes, false);
    if (handleHits.length > 0) {
      const ud = handleHits[0].object.userData;
      renderer.domElement.style.cursor = "grab";
      tooltip.style.display = "block";
      tooltip.style.left = `${e.clientX - rect.left + 12}px`;
      tooltip.style.top = `${e.clientY - rect.top + 12}px`;
      tooltip.innerHTML = ud.kind === "handle-entry"
        ? `<div style="font-weight:500;color:#38bdf8;">Trajectory entry</div><div style="font-size:12px;">Drag to tilt lead angle around locked tip</div>`
        : `<div style="font-weight:500;color:#FA4616;">Target tip</div><div style="font-size:12px;">Drag in 3D to shift lead position</div>`;
      return;
    }

    // Hover priority: Lead contacts/shaft first, then Atlas structures
    const leadHits = raycaster.intersectObjects(interactiveLeadMeshes, false);
    if (leadHits.length > 0) {
      const ud = leadHits[0].object.userData;
      const lead = leads[ud.leadIdx];
      renderer.domElement.style.cursor = ud.kind === "contact" ? "pointer" : (dragLeadMode ? "grab" : "pointer");
      tooltip.style.display = "block";
      tooltip.style.left = `${e.clientX - rect.left + 12}px`;
      tooltip.style.top = `${e.clientY - rect.top + 12}px`;
      if (ud.kind === "contact") {
        const isAct = lead.activeContacts.includes(ud.contactId);
        const { list: cList } = getLeadContacts(lead);
        const cObj = cList.find((cc) => cc.id === ud.contactId);
        const cPos = cObj ? cObj.center : [leadHits[0].point.x, leadHits[0].point.y, leadHits[0].point.z];
        const nearRois = findClosestNonActivatedROIs(cPos, 3);
        const rowsHtml = nearRois.length
          ? nearRois.map((nr) => `
              <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;margin-top:2px;font-size:12px;">
                <span style="display:inline-flex;align-items:center;gap:8px;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
                  <span style="width:7px;height:7px;border-radius:50%;background:${nr.color};flex-shrink:0;"></span>
                  <span style="overflow:hidden;text-overflow:ellipsis;">${nr.name} (${nr.hemi})</span>
                </span>
                <span style="font-weight:500;color:var(--text);white-space:nowrap;">${nr.distMm.toFixed(2)} mm</span>
              </div>`).join("")
          : `<div style="font-size:12px;color:var(--muted);margin-top:2px;">No nearby non-activated structures</div>`;
        tooltip.innerHTML = `<div style="font-weight:500;color:${lead.color};">${lead.label} · ${ud.contactId}</div>
          <div style="font-size:12px;">${ud.isSegment ? "Directional segment (120°)" : "Full ring contact"} · <b>${isAct ? "Active" : "Inactive"}</b></div>
          <div style="font-size:12px;color:var(--muted);">MNI (${cPos[0].toFixed(1)}, ${cPos[1].toFixed(1)}, ${cPos[2].toFixed(1)}) mm</div>
          <div style="margin-top:8px;padding-top:8px;border-top:1px solid rgba(148,163,184,0.28);">
            <div style="font-size:12px;color:var(--muted);">Closest non-activated structures</div>
            ${rowsHtml}
          </div>
          <div style="font-size:12px;color:var(--muted);margin-top:4px;">Click to toggle, right-click to pin distances</div>`;
      } else {
        tooltip.innerHTML = `<div style="font-weight:500;color:${lead.color};">${lead.label}</div>
          <div style="font-size:12px;">${lead.model}</div>
          <div style="font-size:12px;color:var(--muted);">${dragLeadMode ? "Drag to reposition lead" : "Click to select · Shift+Drag (or Move Lead) to reposition"}</div>`;
      }
      return;
    }

    renderer.domElement.style.cursor = "default";
    const visMeshes = meshList.filter((m) => m.visible);
    const hits = raycaster.intersectObjects(visMeshes, false);
    if (hits.length > 0) {
      const s = hits[0].object.userData.struct;
      tooltip.style.display = "block";
      tooltip.style.left = `${e.clientX - rect.left + 12}px`;
      tooltip.style.top = `${e.clientY - rect.top + 12}px`;
      tooltip.innerHTML = `
        <div style="font-weight:500;color:${s.color};">${s.code} (${s.hemi})</div>
        <div style="font-size:12px;">${s.name}</div>
        <div style="font-size:12px;color:var(--muted);margin-top:2px;">
          ${s.zone} · <span class="fdbs-math">V = ${s.volumeMm3}</span> mm<sup>3</sup><br/>
          <span class="fdbs-math"><b>c</b> = (${s.centroid.join(", ")})</span> mm
        </div>
        <div style="font-size:12px;color:var(--text);margin-top:3px;">Click ROI to pin annotation</div>
      `;
    } else {
      tooltip.style.display = "none";
    }
  });

  renderer.domElement.addEventListener("pointerup", (e) => {
    if (draggingLeadIdx >= 0) {
      draggingLeadIdx = -1;
      draggingHandleKind = "";
      controls.enabled = true;
      renderer.domElement.style.cursor = "default";
      renderSidebar();
      return;
    }
    // Left-click only (e.button === 0) for contact activation, gizmo, and ROI click
    if (e.button !== 0 || viewMode !== "atlas") return;
    const moved = Math.hypot(e.clientX - pointerDownXY[0], e.clientY - pointerDownXY[1]);
    if (moved < 5) {
      updateMouse(e);
      raycaster.setFromCamera(mouse, camera);
      const leadHits = raycaster.intersectObjects(interactiveLeadMeshes, false);

      // Annotate mode (or Alt+Click anywhere on a nucleus or lead)
      if (annotateMode || e.altKey) {
        if (leadHits.length > 0) {
          const ud = leadHits[0].object.userData;
          const l = leads[ud.leadIdx];
          const pt = leadHits[0].point;
          const label = ud.kind === "contact"
            ? `${l.label} · ${ud.contactId} (${pt.x.toFixed(1)}, ${pt.y.toFixed(1)}, ${pt.z.toFixed(1)}) mm`
            : `${l.label} — ${l.model} · I = ${l.amplitudeMa} mA`;
          addAnnotation({ pos3D: [pt.x, pt.y, pt.z], color: l.color, text: label });
          return;
        }
        const visMeshes = meshList.filter((m) => m.visible);
        const hits = raycaster.intersectObjects(visMeshes, false);
        if (hits.length > 0) {
          const s = hits[0].object.userData.struct;
          const pt = hits[0].point;
          addAnnotation({
            pos3D: [pt.x, pt.y, pt.z],
            color: s.color,
            text: `${s.code} (${s.hemi}) — ${s.name} · ${s.volumeMm3} mm³`,
          });
          return;
        }
      }

      if (leadHits.length > 0) {
        const ud = leadHits[0].object.userData;
        activeLeadIdx = ud.leadIdx;
        const lead = leads[activeLeadIdx];
        if (ud.kind === "contact") {
          const idx = lead.activeContacts.indexOf(ud.contactId);
          if (idx >= 0) {
            if (lead.activeContacts.length > 1) lead.activeContacts.splice(idx, 1);
          } else {
            lead.activeContacts.push(ud.contactId);
          }
          const c = getActiveLeadCentroid(lead);
          slicePos = { x: c[0], y: c[1], z: c[2] };
          updateAll(true);
        } else if (ud.kind === "lead-shaft") {
          // Attach full 6-DOF 3D Translate/Rotate Gizmo directly to clicked lead!
          attachGizmoToLead(activeLeadIdx, gizmoMode);
        }
        renderSidebar();
      } else {
        // Direct click on any visible FOCUS ROI/nucleus pins a permanent glassy annotation!
        const visMeshes = meshList.filter((m) => m.visible);
        const hits = raycaster.intersectObjects(visMeshes, false);
        if (hits.length > 0) {
          const s = hits[0].object.userData.struct;
          const pt = hits[0].point;
          addAnnotation({
            pos3D: [pt.x, pt.y, pt.z],
            color: s.color,
            text: `${s.code} (${s.hemi}) — ${s.name}`,
          });
        }
      }
    }
  });

  renderer.domElement.addEventListener("pointerleave", () => { tooltip.style.display = "none"; });

  // Right-click on any DBS contact -> pinned glassy menu of closest non-activated neighbor ROIs to annotate
  renderer.domElement.addEventListener("contextmenu", (e) => {
    const rect = updateMouse(e);
    raycaster.setFromCamera(mouse, camera);
    const leadHits = raycaster.intersectObjects(interactiveLeadMeshes, false);
    const rMoved = Math.hypot(e.clientX - pointerDownXY[0], e.clientY - pointerDownXY[1]);
    if (rMoved < 6 && leadHits.length > 0 && leadHits[0].object.userData.kind === "contact") {
      e.preventDefault();
      e.stopPropagation();
      const ud = leadHits[0].object.userData;
      const lead = leads[ud.leadIdx];
      const { list: cList } = getLeadContacts(lead);
      const cObj = cList.find((cc) => cc.id === ud.contactId);
      const cPos = cObj ? cObj.center : [leadHits[0].point.x, leadHits[0].point.y, leadHits[0].point.z];
      const nearRois = findClosestNonActivatedROIs(cPos, 5);
      activeContactCtxData = { lead, contactId: ud.contactId, cPos, nearRois };
      tooltip.style.display = "none";
      contactCtx.style.display = "block";
      contactCtx.style.left = `${Math.min(rect.width - 300, Math.max(8, e.clientX - rect.left + 6))}px`;
      contactCtx.style.top = `${Math.min(rect.height - 220, Math.max(8, e.clientY - rect.top + 6))}px`;
      const hasSummaryPin = Boolean(findContactAnnotation(lead.id, ud.contactId, "contact_dist_summary", null));
      const rowsHtml = nearRois.length
        ? nearRois.map((nr, idx) => {
            const isPinned = Boolean(findContactAnnotation(lead.id, ud.contactId, "contact_dist", nr.id));
            return `
            <button type="button" data-nr-idx="${idx}" style="display:flex;align-items:center;justify-content:space-between;gap:12px;width:100%;margin-top:4px;padding:8px;border-radius:6px;border:1px solid ${isPinned ? "var(--border-strong)" : "var(--border)"};background:${isPinned ? "var(--raised)" : "transparent"};color:var(--text);cursor:pointer;font-size:12px;text-align:left;" title="Click to pin/unpin draggable 3D distance ruler annotation">
              <span style="display:inline-flex;align-items:center;gap:8px;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
                <span style="width:8px;height:8px;border-radius:50%;background:${nr.color};flex-shrink:0;"></span>
                <span style="overflow:hidden;text-overflow:ellipsis;">${nr.name} (${nr.hemi})</span>
              </span>
              <span style="font-weight:500;color:var(--text);white-space:nowrap;">${nr.distMm.toFixed(2)} mm · ${isPinned ? "Pinned" : "Pin"}</span>
            </button>`;
          }).join("")
        : `<div style="font-size:12px;color:var(--muted);margin-top:4px;">No nearby non-activated structures</div>`;
      contactCtx.innerHTML = `
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
          <div style="font-weight:500;color:${lead.color};font-size:13px;">${lead.label} · ${ud.contactId}</div>
          <button type="button" data-ctx-close="1" aria-label="Close" style="display:flex;border:none;background:transparent;color:var(--muted);cursor:pointer;padding:4px;"><svg class="fdbs-i " viewBox="0 0 24 24" aria-hidden="true"><path d="M18 6 6 18M6 6l12 12"/></svg></button>
        </div>
        <button type="button" data-pin-summary="1" class="fdbs-btn ${hasSummaryPin ? "active" : ""}" style="width:100%;margin-top:8px;">
          ${hasSummaryPin ? "Unpin distance card" : "Pin distance card to contact"}
        </button>
        <div style="font-size:12px;color:var(--muted);margin-top:5px;">Or pin the distance to one structure</div>
        <div style="margin-top:2px;">${rowsHtml}</div>
      `;
    }
  });

  // ---- Rock-Solid Floating Pill Drawers & Toolbar Events ----
  const sidebarEl = root.querySelector("#fdbs-sidebar");
  let drawerCloseTimer = null;
  let hudCloseTimer = null;

  drawerWrap.addEventListener("pointerdown", (e) => e.stopPropagation());
  hudDock.addEventListener("pointerdown", (e) => e.stopPropagation());

  drawerWrap.addEventListener("mouseenter", () => {
    clearTimeout(drawerCloseTimer);
    drawerWrap.classList.add("open");
  });
  drawerWrap.addEventListener("mouseleave", () => {
    if (drawerPinned) return;
    clearTimeout(drawerCloseTimer);
    drawerCloseTimer = setTimeout(() => {
      if (drawerPinned) return;
      const ae = document.activeElement;
      if (ae && sidebarEl.contains(ae) && (ae.tagName === "SELECT" || ae.tagName === "INPUT")) return;
      drawerWrap.classList.remove("open");
    }, 240);
  });
  root.querySelector("#fdbs-drawer-launcher").addEventListener("click", (e) => {
    e.stopPropagation();
    clearTimeout(drawerCloseTimer);
    drawerPinned = true;
    drawerWrap.classList.add("open");
    pinBtn.textContent = "Unpin";
    pinBtn.classList.add("active");
  });
  const togglePin = (e) => {
    e.stopPropagation();
    clearTimeout(drawerCloseTimer);
    drawerPinned = !drawerPinned;
    drawerWrap.classList.toggle("open", drawerPinned);
    pinBtn.textContent = drawerPinned ? "Unpin" : "Pin";
    pinBtn.classList.toggle("active", drawerPinned);
  };
  pinBtn.addEventListener("click", togglePin);
  root.querySelector(".fdbs-drawer-head").addEventListener("click", (e) => {
    if (e.target === pinBtn) return;
    togglePin(e);
  });

  hudDock.addEventListener("mouseenter", () => {
    clearTimeout(hudCloseTimer);
    hudDock.classList.add("open");
  });
  hudDock.addEventListener("mouseleave", () => {
    if (hudPinned) return;
    clearTimeout(hudCloseTimer);
    hudCloseTimer = setTimeout(() => {
      if (!hudPinned) hudDock.classList.remove("open");
    }, 180);
  });
  root.querySelector("#fdbs-hud-trigger").addEventListener("click", (e) => {
    e.stopPropagation();
    clearTimeout(hudCloseTimer);
    hudPinned = !hudPinned;
    hudDock.classList.toggle("open", hudPinned);
  });

  root.querySelector("#fdbs-brain-toggle").addEventListener("click", (e) => {
    e.stopPropagation();
    changeLayer("brain", { on: lookBrain() <= 0.005 });
  });

  root.querySelectorAll(".fdbs-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      root.querySelectorAll(".fdbs-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeTab = btn.dataset.tab;
      renderSidebar();
      rebuildVtaMeshes(); // the reference outline shows only with the VTA tab open
    });
  });

  function applyClinicalPreset(name) {
    const p = CLINICAL_PRESETS[name];
    if (!p) return;
    if (contactsView) setContactsView(false);
    leads = JSON.parse(JSON.stringify(p.leads));
    leads.forEach(normalizeActiveContacts);
    activeLeadIdx = 0;
    visibleStructCodes = new Set(p.structures);
    applyStructVis();
    const c = getActiveLeadCentroid(leads[0]);
    slicePos = { x: c[0], y: c[1], z: c[2] };
    camera.position.set(...p.cam);
    controls.target.set(...p.target);
    controls.update();
    updateAll(true);
    renderSidebar();
    if (p.autoAtlas) loadAtlasPack(p.autoAtlas);
  }

  qcInspector = createQCInspector({
    root,
    getState: () => ({ mriMeta, mriU8, patient, structEntries, leads, slicePos }),
    onSliceChange: (pos) => {
      slicePos = { x: pos.x, y: pos.y, z: pos.z };
      updateMRISlices();
    },
  });

  root.querySelector("#fdbs-open-qc")?.addEventListener("click", () => {
    qcInspector.open("coreg");
  });

  referencesView = createReferencesView({ root, getCatalog: () => atlasCatalog });
  root.querySelector("#fdbs-open-refs").addEventListener("click", () => openReferences());

  root.querySelector("#fdbs-toggle-2d").addEventListener("click", (e) => {
    showSlices2D = !showSlices2D;
    e.target.classList.toggle("active", showSlices2D);
    root.querySelector("#fdbs-slices-strip").classList.toggle("hidden", !showSlices2D);
    onResize();
    updateMRISlices();
  });

  root.querySelector("#fdbs-toggle-fx").addEventListener("click", (e) => {
    signalFxOn = !signalFxOn;
    e.target.classList.toggle("active", signalFxOn);
  });

  root.querySelector("#fdbs-annotate-mode").addEventListener("click", (e) => {
    e.stopPropagation();
    annotateMode = !annotateMode;
    e.target.classList.toggle("active", annotateMode);
  });

  root.querySelector("#fdbs-drag-mode").addEventListener("click", (e) => {
    e.stopPropagation();
    if (gizmoLeadIdx >= 0) detachGizmo();
    else attachGizmoToLead(activeLeadIdx);
  });

  const spinActiveLead = (deltaDeg) => {
    const idx = gizmoLeadIdx >= 0 ? gizmoLeadIdx : activeLeadIdx;
    const lead = leads[idx];
    if (!lead) return;
    lead.rotDeg = (((lead.rotDeg || 0) + deltaDeg + 180) % 360 + 360) % 360 - 180;
    updateAll(true);
    renderSidebar();
  };
  root.querySelector("#fdbs-spin-ccw").addEventListener("click", (e) => { e.stopPropagation(); spinActiveLead(-15); });
  root.querySelector("#fdbs-spin-cw").addEventListener("click", (e) => { e.stopPropagation(); spinActiveLead(15); });
  root.querySelector("#fdbs-gz-done").addEventListener("click", (e) => {
    e.stopPropagation();
    detachGizmo();
  });
  window.addEventListener("keydown", (e) => {
    if (e.target && (e.target.isContentEditable || e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
    if (e.key === "Escape" && gizmoLeadIdx >= 0) detachGizmo();
  });

  // ---- Export Dropdown Menu ----
  const exportWrap = root.querySelector("#fdbs-export-wrap");
  allGlassyMenus.add(exportWrap);
  root.querySelector("#fdbs-export-trigger").addEventListener("click", (e) => {
    e.stopPropagation();
    const willOpen = !exportWrap.classList.contains("open");
    closeAllGlassyMenus(exportWrap);
    exportWrap.classList.toggle("open", willOpen);
  });
  root.querySelector("#fdbs-export-svg").addEventListener("click", () => { exportWrap.classList.remove("open"); exportAtlasSVG(); });
  root.querySelector("#fdbs-export-png")?.addEventListener("click", () => {
    exportWrap.classList.remove("open");
    const a = document.createElement("a");
    a.href = viewMode === "atlas" ? captureAnnotated3DDataURL() : (renderScene(), renderer.domElement.toDataURL("image/png"));
    a.download = "Fixelead_Scene.png";
    a.click();
  });
  root.querySelector("#fdbs-export-qc-svg")?.addEventListener("click", () => {
    exportWrap.classList.remove("open");
    if (!qcInspector) return;
    const blob = new Blob([qcInspector.buildQCSvg()], { type: "image/svg+xml;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "Fixelead_Registration_QC.svg";
    a.click();
    URL.revokeObjectURL(a.href);
  });
  root.querySelector("#fdbs-export-csv").addEventListener("click", () => { exportWrap.classList.remove("open"); exportCSV(); });
  root.querySelector("#fdbs-export-pdf").addEventListener("click", () => { exportWrap.classList.remove("open"); exportPDFReport(); });
  root.querySelector("#fdbs-export-json").addEventListener("click", () => {
    exportWrap.classList.remove("open");
    const blob = new Blob([buildJSONString()], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "Fixelead_Report.json";
    a.click();
    URL.revokeObjectURL(a.href);
  });
  root.querySelector("#fdbs-export-zip").addEventListener("click", () => { exportWrap.classList.remove("open"); exportZipBundle(); });

  // ---- Session Save & Restore (100% client-side JSON + gzipped MNI slices) ----
  async function u8ToGzB64(u8) {
    if (!u8 || !u8.byteLength) return null;
    let bytes = u8 instanceof Uint8Array ? u8 : new Uint8Array(u8.buffer, u8.byteOffset, u8.byteLength);
    let gz = false;
    if (typeof CompressionStream !== "undefined") {
      const cs = new CompressionStream("gzip");
      const w = cs.writable.getWriter();
      w.write(bytes);
      w.close();
      bytes = new Uint8Array(await new Response(cs.readable).arrayBuffer());
      gz = true;
    }
    let bin = "";
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) {
      bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    }
    return { gz, b64: btoa(bin) };
  }

  async function gzB64ToU8(obj) {
    if (!obj || !obj.b64) return null;
    const bin = atob(obj.b64);
    const raw = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) raw[i] = bin.charCodeAt(i);
    if (obj.gz && typeof DecompressionStream !== "undefined") {
      const ds = new DecompressionStream("gzip");
      const w = ds.writable.getWriter();
      w.write(raw);
      w.close();
      return new Uint8Array(await new Response(ds.readable).arrayBuffer());
    }
    return raw;
  }

  async function buildSessionPayload() {
    const leadResClean = patient.leadRes ? { ...patient.leadRes, artifactPoints: undefined } : null;
    const artPtsU8 = patient.leadRes && patient.leadRes.artifactPoints && patient.leadRes.artifactPoints.byteLength
      ? new Uint8Array(patient.leadRes.artifactPoints.buffer, patient.leadRes.artifactPoints.byteOffset, patient.leadRes.artifactPoints.byteLength)
      : null;
    const [mriGz, ctGz, artGz] = await Promise.all([
      u8ToGzB64(patient.warpedMriU8),
      u8ToGzB64(patient.warpedCtU8),
      u8ToGzB64(artPtsU8),
    ]);
    return {
      format: "fixel-session-v1",
      app: "FixelDBS",
      savedAt: new Date().toISOString(),
      theme: root.dataset.theme || "dark",
      selectedPreset: presetSel.value,
      activeTab,
      activeLeadIdx,
      leads: JSON.parse(JSON.stringify(leads)),
      vta: { ...vtaModel },
      camera: {
        position: [camera.position.x, camera.position.y, camera.position.z],
        target: [controls.target.x, controls.target.y, controls.target.z],
      },
      view: {
        showSlices2D,
        showSlices3D: { ...showSlices3D },
        signalFxOn,
        brainOpacity,
        slicePos: { ...slicePos },
        mriContrast: { ...mriContrast },
        atlasOpacity,
        tractsMode,
        overlap: { ...overlapView, hidden: [...overlapView.hidden], solo: null },
        activeGroups: [...activeGroups],
        visibleStructCodes: [...visibleStructCodes],
        visibleHemi: { ...visibleHemi },
        
        loadedAtlases: [...loadedAtlases],
      },
      annotations: annotations.map((a) => ({
        pos3D: [...a.pos3D], pos3DEnd: a.pos3DEnd ? [...a.pos3DEnd] : null, ox: a.ox, oy: a.oy, color: a.color, text: a.text, fontSize: a.fontSize,
      })),
      orientState: {
        method: orientState.method,
        markerDistOverride: { ...orientState.markerDistOverride },
        apOffset: { ...orientState.apOffset },
        latOffset: { ...orientState.latOffset },
        results: JSON.parse(JSON.stringify(orientState.results)),
        status: orientState.status,
      },
      patientMeta: {
        normEngine: patient.normEngine,
        postopModality: patient.postopModality,
        brainShiftPass: patient.brainShiftPass,
        huThreshold: patient.huThreshold,
        mriVoidCutoff: patient.mriVoidCutoff,
        showCtArtifact3D: patient.showCtArtifact3D,
        sliceSource: patient.sliceSource,
        warpNudge: { ...patient.warpNudge },
        mriToCtMat: Array.from(patient.mriToCtMat || mat4Identity()),
        mniToNativeMriMat: Array.from(patient.mniToNativeMriMat || mat4Identity()),
        coregRes: patient.coregRes ? JSON.parse(JSON.stringify(patient.coregRes)) : null,
        normRes: patient.normRes ? JSON.parse(JSON.stringify(patient.normRes)) : null,
        leadRes: leadResClean ? JSON.parse(JSON.stringify(leadResClean)) : null,
        mriName: patient.mriVol ? patient.mriVol.name : (patient.savedMriName || ""),
        ctName: patient.ctVol ? patient.ctVol.name : (patient.savedCtName || ""),
        statusLog: patient.statusLog,
      },
      warpedSlices: {
        mri: mriGz,
        ct: ctGz,
        artifactPts: artGz,
      },
    };
  }

  async function saveSessionFile() {
    try {
      patient.statusLog = "Saving session (compressing state & warped MNI slices)…";
      if (activeTab === "patient") renderSidebar();
      const payload = await buildSessionPayload();
      const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
      const fname = `FixelDBS_Session_${stamp}.json`;
      const blob = new Blob([JSON.stringify(payload)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = fname;
      a.click();
      URL.revokeObjectURL(a.href);
      patient.statusLog = `Session saved -> ${fname} (${(blob.size / 1024).toFixed(1)} KB).`;
      if (activeTab === "patient") renderSidebar();
    } catch (err) {
      patient.statusLog = `Save session error: ${err.message}`;
      if (activeTab === "patient") renderSidebar();
    }
  }

  async function loadSessionFromFile(file) {
    if (!file) return;
    try {
      patient.busy = true;
      patient.statusLog = `Restoring session from ${file.name}…`;
      renderSidebar();
      const text = await file.text();
      const s = JSON.parse(text);
      if (!s || s.format !== "fixel-session-v1") {
        throw new Error("Unrecognized session file format (expected fixel-session-v1).");
      }

      detachGizmo();
      clearAllAnnotations();

      if (s.theme === "dark" || s.theme === "light") {
        root.dataset.theme = s.theme;
        if (brainShellMat) {
          brainShellMat.color.set(s.theme === "dark" ? "#b8d4ff" : "#3b69c4");
          brainShellMat.emissiveIntensity = s.theme === "dark" ? 0.14 : 0.04;
        }
      }

      if (s.selectedPreset && CLINICAL_PRESETS[s.selectedPreset]) {
        presetSel.value = s.selectedPreset;
      }
      if (Array.isArray(s.leads) && s.leads.length) {
        leads = JSON.parse(JSON.stringify(s.leads));
        leads.forEach(normalizeActiveContacts);
        activeLeadIdx = Math.min(s.activeLeadIdx || 0, leads.length - 1);
        // Sessions saved before the VTA section keep the spheres they were made with.
        vtaModel = { ...DEFAULT_VTA_MODEL, ...(s.vta || { method: "original" }) };
      }

      if (Array.isArray(s.view?.loadedAtlases)) {
          for (const slug of s.view.loadedAtlases) {
            if (slug && !loadedAtlases.has(slug)) {
              try { await loadAtlasPack(slug); } catch (e) { console.warn('Could not restore atlas', slug, e); }
            }
          }
        }
      
      if (s.view) {
        if (typeof s.view.showSlices2D === "boolean") {
          showSlices2D = s.view.showSlices2D;
          root.querySelector("#fdbs-toggle-2d").classList.toggle("active", showSlices2D);
          root.querySelector("#fdbs-slices-strip").classList.toggle("hidden", !showSlices2D);
        }
        if (s.view.showSlices3D) {
          showSlices3D = { axial: !!s.view.showSlices3D.axial, coronal: !!s.view.showSlices3D.coronal, sagittal: !!s.view.showSlices3D.sagittal };
          root.querySelector("#fdbs-3d-ax").classList.toggle("active", showSlices3D.axial);
          root.querySelector("#fdbs-3d-cor").classList.toggle("active", showSlices3D.coronal);
          root.querySelector("#fdbs-3d-sag").classList.toggle("active", showSlices3D.sagittal);
        }
        if (typeof s.view.signalFxOn === "boolean") {
          signalFxOn = s.view.signalFxOn;
          root.querySelector("#fdbs-toggle-fx").classList.toggle("active", signalFxOn);
        }
        if (typeof s.view.brainOpacity === "number") {
          brainOpacity = s.view.brainOpacity;
        }
        if (s.view.slicePos) slicePos = { ...s.view.slicePos };
        if (s.view.mriContrast) mriContrast = { ...s.view.mriContrast };
        if (typeof s.view.atlasOpacity === "number") atlasOpacity = s.view.atlasOpacity;
        overlapView = { ...defaultOverlapView(), ...(s.view.overlap || {}), hidden: new Set(s.view.overlap?.hidden || []) };
        if (s.view.tractsMode) tractsMode = s.view.tractsMode;
        if (Array.isArray(s.view.activeGroups)) activeGroups = new Set(s.view.activeGroups);
        if (s.view.visibleHemi) visibleHemi = { ...s.view.visibleHemi };
        if (Array.isArray(s.view.visibleStructCodes)) {
          visibleStructCodes = new Set(s.view.visibleStructCodes);
          applyStructVis();
        }
      }

      if (Array.isArray(s.annotations)) {
        for (const a of s.annotations) {
          if (Array.isArray(a.pos3D) && a.pos3D.length === 3) {
            addAnnotation({ pos3D: a.pos3D, pos3DEnd: a.pos3DEnd || null, color: a.color, text: a.text || "", ox: a.ox ?? 56, oy: a.oy ?? -48, fontSize: a.fontSize ?? 13 });
          }
        }
      }

      if (s.orientState) {
        if (s.orientState.method) orientState.method = s.orientState.method;
        if (s.orientState.markerDistOverride) orientState.markerDistOverride = { ...s.orientState.markerDistOverride };
        if (s.orientState.apOffset) orientState.apOffset = { ...s.orientState.apOffset };
        if (s.orientState.latOffset) orientState.latOffset = { ...s.orientState.latOffset };
        if (s.orientState.results) orientState.results = JSON.parse(JSON.stringify(s.orientState.results));
        if (s.orientState.status) orientState.status = s.orientState.status;
      }

      if (s.patientMeta) {
        const pm = s.patientMeta;
        if (pm.normEngine) patient.normEngine = pm.normEngine;
        if (pm.postopModality) patient.postopModality = pm.postopModality;
        if (typeof pm.brainShiftPass === "boolean") patient.brainShiftPass = pm.brainShiftPass;
        if (typeof pm.huThreshold === "number") patient.huThreshold = pm.huThreshold;
        if (typeof pm.mriVoidCutoff === "number") patient.mriVoidCutoff = pm.mriVoidCutoff;
        if (typeof pm.showCtArtifact3D === "boolean") patient.showCtArtifact3D = pm.showCtArtifact3D;
        if (pm.sliceSource) patient.sliceSource = pm.sliceSource;
        if (pm.warpNudge) patient.warpNudge = { ...pm.warpNudge };
        if (Array.isArray(pm.mriToCtMat) && pm.mriToCtMat.length === 16) patient.mriToCtMat = new Float64Array(pm.mriToCtMat);
        if (Array.isArray(pm.mniToNativeMriMat) && pm.mniToNativeMriMat.length === 16) patient.mniToNativeMriMat = new Float64Array(pm.mniToNativeMriMat);
        patient.coregRes = pm.coregRes || null;
        patient.normRes = pm.normRes || null;
        patient.leadRes = pm.leadRes || null;
        patient.savedMriName = pm.mriName || "";
        patient.savedCtName = pm.ctName || "";
      }

      if (s.warpedSlices) {
        patient.warpedMriU8 = await gzB64ToU8(s.warpedSlices.mri);
        patient.warpedCtU8 = await gzB64ToU8(s.warpedSlices.ct);
        const artU8 = await gzB64ToU8(s.warpedSlices.artifactPts);
        if (artU8 && artU8.byteLength >= 12) {
          const artF32 = new Float32Array(artU8.buffer, artU8.byteOffset, Math.floor(artU8.byteLength / 4));
          if (patient.leadRes) patient.leadRes.artifactPoints = artF32;
          updateCtArtifactCloud(artF32);
        } else {
          updateCtArtifactCloud(null);
        }
      } else {
        patient.warpedMriU8 = null;
        patient.warpedCtU8 = null;
        updateCtArtifactCloud(null);
      }

      if (s.camera && Array.isArray(s.camera.position) && Array.isArray(s.camera.target)) {
        camera.position.set(...s.camera.position);
        controls.target.set(...s.camera.target);
        controls.update();
      }

      if (s.activeTab) {
        activeTab = s.activeTab;
        root.querySelectorAll(".fdbs-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === activeTab));
      }

      const appNote = s.app && s.app !== "FixelDBS" ? ` (saved from ${s.app})` : "";
      patient.statusLog = `Session restored from ${file.name}${appNote} · saved ${s.savedAt ? s.savedAt.slice(0, 19).replace("T", " ") : ""}.`;
    } catch (err) {
      patient.statusLog = `Load session error: ${err.message}`;
    } finally {
      patient.busy = false;
      onResize();
      updateAll(true);
      renderSidebar();
    }
  }

  root.querySelector("#fdbs-save-session").addEventListener("click", () => { exportWrap.classList.remove("open"); saveSessionFile(); });
  root.querySelector("#fdbs-load-session").addEventListener("click", () => { exportWrap.classList.remove("open"); root.querySelector("#fdbs-session-file").click(); });
  root.querySelector("#fdbs-session-file").addEventListener("change", (e) => {
    const f = e.target.files && e.target.files[0];
    if (f) loadSessionFromFile(f);
    e.target.value = "";
  });


  // ---- Title Bar Clear / Reset Button ----
  root.querySelector("#fdbs-clear-app").addEventListener("click", () => {
    detachGizmo();
    clearAllAnnotations();
    annotateMode = false;
    root.querySelector("#fdbs-annotate-mode").classList.remove("active");
    patient.mriVol = null;
    patient.savedMriName = "";
    patient.savedCtName = "";
    patient.ctVol = null;
    patient.warpedMriU8 = null;
    patient.warpedCtU8 = null;
    patient.coregRes = null;
    patient.normRes = null;
    patient.warpField = null;
    patient.leadRes = null;
    patient.isDemo = false;
    clearNative();
    for (const ld of leads) {
      leadMatch[ld.id] = null;
      ld.modelManual = false;
    }
    setViewMode("atlas");
    setContactsView(false);
    patient.mriToCtMat = mat4Identity();
    patient.mniToNativeMriMat = mat4Identity();
    patient.sliceSource = "7t";
    patient.warpNudge = { cx: 0, cy: -13, cz: -6, dx: 0, dy: 0, dz: 0, sigma: 14 };
    patient.statusLog = "Cleared. Upload native Pre-op MRI & Post-op CT/MRI or click a Demo button.";
    updateCtArtifactCloud(null);

    showSlices2D = false;
    root.querySelector("#fdbs-toggle-2d").classList.remove("active");
    root.querySelector("#fdbs-slices-strip").classList.add("hidden");
    showSlices3D = { axial: false, coronal: false, sagittal: false };
    ["#fdbs-3d-ax", "#fdbs-3d-cor", "#fdbs-3d-sag"].forEach((id) => root.querySelector(id).classList.remove("active"));

    overlapView = defaultOverlapView();
    if (connectomeOpen) setConnectomeOpen(false);
    const defKey = "PD — STN (Bilateral)";
    presetSel.value = defKey;
    const p = CLINICAL_PRESETS[defKey];
    leads = JSON.parse(JSON.stringify(p.leads));
    leads.forEach(normalizeActiveContacts);
    activeLeadIdx = 0;
    visibleStructCodes = new Set(p.structures);
    applyStructVis();
    const c = getActiveLeadCentroid(leads[0]);
    slicePos = { x: c[0], y: c[1], z: c[2] };
    camera.position.set(...p.cam);
    controls.target.set(...p.target);
    controls.update();
    onResize();
    updateAll(true);
    renderSidebar();
  });

  root.querySelector("#fdbs-theme").addEventListener("click", () => {
    const next = root.dataset.theme === "dark" ? "light" : "dark";
    root.dataset.theme = next;
    if (brainShellMat) {
      brainShellMat.color.set(next === "dark" ? "#b8d4ff" : "#3b69c4");
      brainShellMat.emissiveIntensity = next === "dark" ? 0.14 : 0.04;
    }
    if (qcInspector) qcInspector.refreshIfOpen();
  });

  root.querySelectorAll("[data-cam]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const k = btn.dataset.cam;
      if (k === "ant") { camera.position.set(0, 56, 4); controls.target.set(0, -10, -6); }
      else if (k === "post") { camera.position.set(0, -62, 6); controls.target.set(0, -12, -6); }
      else if (k === "left") { camera.position.set(-56, -12, 4); controls.target.set(0, -12, -6); }
      else if (k === "right") { camera.position.set(56, -12, 4); controls.target.set(0, -12, -6); }
      else if (k === "sup") { camera.position.set(0, -14, 58); controls.target.set(0, -12, -6); }
      else if (k === "focus") {
        frameContacts(leads[activeLeadIdx].id);
      }
      controls.update();
    });
  });

  const bind3DSliceBtn = (id, key) => {
    const b = root.querySelector(id);
    b.classList.toggle("active", showSlices3D[key]);
    b.addEventListener("click", () => {
      showSlices3D[key] = !showSlices3D[key];
      b.classList.toggle("active", showSlices3D[key]);
      updateMRISlices();
    });
  };
  bind3DSliceBtn("#fdbs-3d-ax", "axial");
  bind3DSliceBtn("#fdbs-3d-cor", "coronal");
  bind3DSliceBtn("#fdbs-3d-sag", "sagittal");

  // ---- Dynamic 3D Camera Centering (centers brain in remaining space when Controls drawer is open) ----
  let curDrawerOffsetPx = 0;
  function applyCameraCentering(offsetPx) {
    const w = viewport.clientWidth || 800;
    const h = viewport.clientHeight || 520;
    if (Math.abs(offsetPx) > 0.5) {
      camera.setViewOffset(w, h, offsetPx, 0, w, h);
    } else {
      camera.clearViewOffset();
    }
    camera.updateProjectionMatrix();
  }

  // ---- Resize & 60 FPS Animation Loop ----
  function onResize() {
    const w = viewport.clientWidth || 800;
    const h = viewport.clientHeight || 520;
    camera.aspect = w / h;
    applyCameraCentering(curDrawerOffsetPx);
    renderer.setSize(w, h, false);
  }
  const ro = new ResizeObserver(onResize);
  ro.observe(viewport);
  onResize();

  let rafId = 0;
  let lastTime = performance.now();
  function animate(now) {
    rafId = requestAnimationFrame(animate);
    const dtSec = Math.min(0.05, (now - lastTime) / 1000);
    lastTime = now;

    // Smoothly glide 3D scene center to remaining open space when Controls drawer opens/closes
    const w = viewport.clientWidth || 800;
    const drawerOpen = drawerWrap.classList.contains("open");
    const targetOff = (drawerOpen ? Math.min(w * 0.25, (sidebarEl.offsetWidth || 382) * 0.5 + 8) : 0)
      - (connectomeOpen && w > 760 ? Math.min(w * 0.25, connectomeHost.offsetWidth * 0.5 + 8) : 0);
    if (Math.abs(targetOff - curDrawerOffsetPx) > 0.25) {
      curDrawerOffsetPx += (targetOff - curDrawerOffsetPx) * Math.min(1, dtSec * 12);
      applyCameraCentering(curDrawerOffsetPx);
    }

    controls.update();
    updatePulseFX(dtSec);
    if (viewMode === "atlas") updateAnnotationsScreen();
    renderScene();
  }

  fetch(new URL("../cache/vta_benchmark.json", import.meta.url))
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
    .then((b) => { vtaBenchmark = b; if (activeTab === "vta") renderSidebar(); })
    .catch((err) => console.warn("[Fixelead] VTA benchmark table unavailable", err));

  updateAll(true);
  renderSidebar();
  rafId = requestAnimationFrame(animate);
  console.log(`[Fixelead] Ready in ${(performance.now() - tStart).toFixed(0)} ms`);

  return () => {
    cancelAnimationFrame(rafId);
    clearTimeout(vtaCheckTimer);
    clearTimeout(contactTimer);
    vtaWorker?.stop();
    vtaCheckWorker?.stop();
    ro.disconnect();
    window.removeEventListener("pointerup", endNativeDrag);
    window.removeEventListener("pointercancel", endNativeDrag);
    renderer.dispose();
  };
}

export default { render };
