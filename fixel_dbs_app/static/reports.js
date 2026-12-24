// The reports: one for each analysis, written from what report_case.js read. A report exists only when its step was
// run on the open case. Each is a ReportDoc of its own, with its own figures, tables, limits and reference list.
import { C, ReportDoc } from "./report_doc.js";
import { axialAt, coronalAt, sagittalAt } from "./report_case.js";
import {
  bars, connectionName, connectomeCircle, crossing, dial, dots, grid, lines, matrix, minus, nodeOf, num, outline, picture, row, shaft, shaftPlane,
  sideOf, signed, slice, slopes, vtaSection, warpMap, withKey,
} from "./report_figures.js";
import { citation, refEntry, sectionEntries } from "./references.js";
import { mapPoints } from "./wasm/fixelead_wasm.js";
import { CLASS_LABEL, EVIDENCE, methodLabel, outOfRange } from "./vta_panel.js";
import { LEAD_MARKER_SPECS } from "./pipeline.js";

const HEMI = { lh: "left", rh: "right", midline: "midline" };
const xyz = (p, d = 1) => p.map((v) => num(v, d)).join(", ");
const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
const list = (a) => (a.length < 2 ? a.join("") : `${a.slice(0, -1).join(", ")} and ${a.at(-1)}`);
const pct = (v, d = 0) => `${num(v, d)}%`;
const sec = (ms) => (Number.isFinite(ms) ? `${num(ms / 1000, 1)} s` : "–");
const angleGap = (a, b) => Math.abs(((((a - b) % 360) + 540) % 360) - 180);

const ENGINES = {
  rigid_6dof: "Rigid, 6 parameters", affine12: "Affine, 12 parameters", ants_syn: "ANTs SyN", fireants: "FireANTs", elastix: "Elastix B-spline",
  cerebnet: "CerebNet", unigradicon: "uniGradICON", acapulco: "ACAPULCO", synthmorph_builtin: "SynthMorph", synthmorph_custom: "Your own ONNX model",
};
/** The engine that made a result. The setting in the app may have changed since. */
function engineOf(res, chosen) {
  if (res?.method && ENGINES[res.method]) return res.method;
  const t = `${res?.engine || ""}`.toLowerCase();
  const hit = [["synthmorph", "synthmorph_builtin"], ["fireants", "fireants"], ["ants", "ants_syn"], ["elastix", "elastix"], ["cerebnet", "cerebnet"], ["unigradicon", "unigradicon"], ["acapulco", "acapulco"], ["affine", "affine12"], ["12", "affine12"], ["rigid", "rigid_6dof"], ["6-dof", "rigid_6dof"]].find(([w]) => t.includes(w));
  return hit?.[1] || chosen;
}
const ORIENT = {
  gantry_forward_rust: "3D gantry forward-CT and Bayes", template_ncc_rust: "3D template matching", diode_v3_rust: "DiODe v3 (multi-slice)", diode_v2: "DiODe v2", com: "Center of mass",
};
const APPROX = new Set(["cerebnet", "unigradicon", "acapulco"]);

const scanRow = (o, what, v, name) => [what, ...(o.names ? [name || "–"] : []), v.shape.join(" × "), v.spacing.map((s) => num(s, 2)).join(" × "), `${num(v.min, 0)} to ${num(v.max, 0)}`];
const demoNote = (k) => (k.isDemo ? "This is a synthetic demo case. Its scans are computer-generated and are not patient data." : "");
const alignedNote = "The app's own error readings can look better than the mapping is. On real scans it read about 0.5 mm while deep structures were 1.5 to 3 mm off, so look at the images before trusting positions.";
const templateNote = "Tracts and nuclei come from published atlases in template space, not from this patient's own diffusion imaging.";
const geometryNote = "Overlap is geometry. A nucleus or pathway inside the VTA is not shown to be activated.";

/** Middle of the leads, for slices that show both. */
const middle = (k) => (k.leads.length ? k.leads.reduce((a, l) => a.map((v, i) => v + l.centroid[i] / k.leads.length), [0, 0, 0]) : [0, -20, -5]);

const REPORTS = [
  // ------------------------------------------------------------------------------------------------------------
  {
    id: "summary", title: "Case summary", subtitle: "What was run on this case, the main results, and where each one is reported in full",
    ready: () => true,
    build(d, k, o, all) {
      d.figure({ title: "The case in 3D", caption: `Leads${k.hasVta ? ", VTA" : ""}, the atlas structures shown in the app and the pathways that pass through the VTA, inside the template brain.`, h: 92, draw: k.pictures.hero ? picture(k.pictures.hero, 4 / 3).draw && ((s, w, h) => s.clip(0, 0, w, h, () => { s.rect(0, 0, w, h, { fill: C.night }); s.image(k.pictures.hero, 0, h / 2 - (w * 0.75) / 2, w, w * 0.75); }, 1.4)) : (s, w, h) => { s.rect(0, 0, w, h, { fill: C.panel }, 1.4); s.text("No lead is on", w / 2, h / 2, { size: 9, color: C.muted, align: "center" }); } });
      d.stats([
        { label: "Leads", value: String(k.leads.length), note: list([...new Set(k.leads.map((l) => l.model.replace(/ \(.*/, "")))]) || "None is on" },
        k.hasVta && { label: "Stimulated volume", value: num(k.shapes.reduce((a, v) => a + v.result.volume, 0), 0), unit: "mm³", note: methodLabel(k.vtaModel.method) },
        k.hasVta && { label: "Atlas structures reached", value: String(k.overlaps.length), note: k.overlaps[0] ? `Most: ${k.overlaps[0].name || k.overlaps[0].code}, ${HEMI[k.overlaps[0].hemi] || ""}` : "None" },
        k.hasVta && { label: "Tract bundles reached", value: String(k.tracts.length), note: k.tracts[0] ? `Most: ${k.tracts[0].name}` : "None" },
      ]);
      const note = demoNote(k);
      if (note) d.p(`**${note}**`);
      else if (k.fromSession) d.p("**This case was opened from a saved session.** The scans are not loaded, so the reports show the saved results without scan images.");
      else if (!k.hasScans) d.p(`**No scans are loaded.** The leads are placed in template space by hand or from the preset “${k.preset || "none"}”, so the results describe the template and not a patient.`);

      if (k.leads.length) d.table({ title: "Leads and settings", name: "leads", cols: [{ h: "Lead", w: 18 }, { h: "Model", w: 32 }, { h: "Cathode", w: 16 }, { h: "Anode", w: 12 }, { h: "Settings", w: 28 }, { h: "Active contact, MNI mm", w: 28, align: "right" }], rows: k.leads.map((l) => [{ t: l.label, dot: l.color, font: "medium" }, l.model, l.stim.cathodes.join(" "), l.stim.anodes.join(" ") || "Case", `${num(l.stim.mA, 1)} mA, ${l.stim.pwUs} µs, ${l.stim.ohm} Ω`, { t: xyz(l.centroid), font: "mono" }]) });

      d.table({ title: "What was run", name: "steps", cols: [{ h: "No.", w: 8 }, { h: "Analysis", w: 42 }, { h: "State", w: 24 }, { h: "Result", w: 82 }],
        rows: all.filter((r) => r.id !== "summary").map((r) => {
          const why = r.ready(k);
          return [{ t: r.no, font: "mono", color: C.muted }, { t: r.title, font: why === true ? "medium" : "sans", color: why === true ? C.ink : C.muted }, { t: why === true ? "Reported" : "Not reported", color: why === true ? C.ink : C.muted }, { t: why === true ? r.headline?.(k) || "" : why, color: why === true ? C.ink : C.muted }];
        }) });
      d.limits([
        k.isDemo && "The demo scans are simulated, so errors shown for them say little about real scans.",
        k.norm && alignedNote,
        k.leads.some((l) => l.orientation) && "Lead rotation read from CT is an estimate. No real scan with a known rotation was available to test it.",
        k.hasVta && `${templateNote} ${geometryNote}`,
        "FixelLead is research software. It is not a medical device and must not guide treatment.",
      ]);
      if (k.atlases.length) d.p(`Atlases loaded: ${k.atlases.map((a) => `${a.name}${a.refs.length ? ` {{${a.refs.join(" ")}}}` : ""}`).join(", ")}. The methods behind each step are cited in its own report.`);
    },
  },
  // ------------------------------------------------------------------------------------------------------------
  {
    id: "coregistration", title: "Scans and co-registration", subtitle: "How the post-operative scan was aligned with the MRI taken before surgery",
    ready: (k) => (k.coreg ? true : k.fromSession ? "Not part of the saved session." : k.hasScans ? "No post-operative scan was aligned." : "No scans are loaded."),
    headline: (k) => `${ENGINES[engineOf(k.coreg, k.coregEngine)]}, NMI ${num(k.coreg.nmiBefore, 3)} to ${num(k.coreg.nmiAfter, 3)}`,
    build(d, k, o) {
      const r = k.coreg, id = engineOf(r, k.coregEngine), what = k.isCT ? "CT" : "MRI", known = r.tre?.exactGroundTruth;
      d.stats([
        { label: "Mutual information after", value: num(r.nmiAfter, 3), note: `${num(r.nmiBefore, 3)} before alignment` },
        r.tre && { label: known ? "Mean error, known truth" : "Estimated residual", value: num(r.tre.meanMm, 2), unit: "mm", note: known ? `95% of points under ${num(r.tre.p95Mm, 2)} mm` : "The app's own estimate" },
        { label: "Engine", value: ENGINES[id], note: r.engine && r.engine !== ENGINES[id] ? r.engine : "" },
        { label: "Time", value: num(r.elapsedMs / 1000, 1), unit: "s", note: "On this computer" },
      ]);
      d.p(`The post-operative ${what} was aligned with the pre-operative MRI by maximizing normalized mutual information, a measure of how well one image predicts the other {{${(refEntry(id)?.refs || []).join(" ")}}}. ${k.brainShift ? "A second pass concentrated on the deep brain, to allow for brain shift after surgery." : "The extra pass for brain shift was off."}`);
      let pairs = null;
      if (k.canShow("pre") && k.canShow("post")) {
        const c = middle(k), F = [150, 110], tint = k.isCT ? { src: "post", above: 700, full: 2200 } : null;
        const planes = [axialAt(c), coronalAt(c), sagittalAt(c)], over = (p) => k.leads.forEach((l) => crossing(p, l));
        const show = (src, extra) => planes.map((p, i) => slice(k, src, p, i ? F : [150, 180], { ...extra, over: extra?.marks ? over : null }));
        if (tint) d.figure({ title: "CT metal and bone on the MRI", caption: "Pre-operative MRI in gray. Orange marks bone and metal on the CT, above 700 HU. The skull should follow the outline of the head. Slices are in MNI space at the level of the contacts.", ...grid([[...show("pre", { tint })]], 174) });
        pairs = () => d.figure({ title: "Both scans at the same place", caption: `Top, pre-operative MRI. Bottom, post-operative ${what}${k.isCT ? ", brain window" : ""}. Rings mark where each lead crosses the slice.`, ...grid([show("pre", { marks: true }), show("post", { marks: true })], 174) });
      } else d.p("The scans themselves are not in memory, because the case was opened from a saved session. The numbers below were saved with it.");
      d.figure({ title: "Mutual information before and after", caption: "Higher means the two images agree better. The value depends on the scans, so it cannot be compared between patients.", ...slopes([{ label: `${what} to MRI`, from: r.nmiBefore, to: r.nmiAfter }]) });
      if (pairs) pairs();
      if (k.coregCompare?.length) compareEngines(d, k.coregCompare, false);
      const p = r.params;
      if (p && Number.isFinite(p.tx)) d.table({ title: "Movement applied", name: "coregistration_parameters", cols: [{ h: "", w: 30 }, { h: "x", w: 20, align: "right" }, { h: "y", w: 20, align: "right" }, { h: "z", w: 20, align: "right" }], rows: [["Shift, mm", ...["tx", "ty", "tz"].map((q) => num(p[q], 2))], ["Rotation, degrees", ...["rx", "ry", "rz"].map((q) => num(p[q], 2))]] });
      const scans = [k.mri && scanRow(o, "Before surgery, MRI", k.mri, k.mri.name), k.post && scanRow(o, `After surgery, ${what}`, k.post, k.post.name)].filter(Boolean);
      if (scans.length) d.table({ title: "Scans", name: "scans", cols: [{ h: "Scan", w: 34 }, ...(o.names ? [{ h: "File", w: 44 }] : []), { h: "Voxels", w: 30, align: "right" }, { h: "Voxel size, mm", w: 32, align: "right" }, { h: "Intensity range", w: 30, align: "right" }], rows: scans });
      const m = k.mriToCt;
      if (m) d.table({ title: `Matrix, MRI to ${what} (mm)`, name: "coregistration_matrix", cols: [0, 1, 2, 3].map((i) => ({ h: `Column ${i + 1}`, w: 1, align: "right", font: "mono" })), rows: [0, 1, 2, 3].map((i) => [0, 1, 2, 3].map((j) => num(m[4 * i + j], 5))) });
      d.limits([
        known ? "The error is exact because the demo scans were made with a known position." : "The residual is the app's own estimate from the images. It is not a measured error.",
        !known && alignedNote,
        ENGINES[id] !== ENGINES.rigid_6dof && "This engine also bends the image, so check that metal artifacts did not distort the area around the leads.",
        id !== "rigid_6dof" && "The engine is a version written for the browser. Results can differ from the original software, so name both when reporting.",
      ]);
      d.sources([refEntry(id), refEntry("qc"), ...(k.coregCompare?.length ? [refEntry("bench_score")] : []), k.isDemo && refEntry("demo")]);
    },
  },
  // ------------------------------------------------------------------------------------------------------------
  {
    id: "normalization", title: "Mapping to MNI space", subtitle: "How the patient's MRI was matched to the template that the atlases are drawn in",
    ready: (k) => (k.norm ? true : k.fromSession ? "Not part of the saved session." : k.hasScans ? "The mapping was not run." : "No scans are loaded."),
    headline: (k) => `${ENGINES[engineOf(k.norm, k.normEngine)]}, NMI ${num(k.norm.nmiBefore, 3)} to ${num(k.norm.nmiAfter, 3)}`,
    build(d, k) {
      const r = k.norm, id = engineOf(r, k.normEngine), known = r.tre?.exactGroundTruth, st = r.synthStats;
      d.stats([
        { label: "Mutual information after", value: num(r.nmiAfter, 3), note: `${num(r.nmiBefore, 3)} before mapping` },
        r.tre && { label: known ? "Mean error, known truth" : "Estimated residual", value: num(r.tre.meanMm, 2), unit: "mm", note: known ? `${num(r.tre.deepMeanMm, 2)} mm in the deep brain` : "The app's own estimate" },
        { label: "Engine", value: ENGINES[id], note: r.engine && r.engine !== ENGINES[id] ? minus(r.engine) : "" },
        { label: "Time", value: num(r.elapsedMs / 1000, 1), unit: "s", note: "On this computer" },
      ]);
      d.p(`The pre-operative MRI was matched to the ICBM 2009a template {{fonov2011 fonov2009}} with ${ENGINES[id]} {{${(refEntry(id)?.refs || []).join(" ")}}}. Lead positions, VTA and atlas structures in the other reports are all in this space, so their accuracy depends on this step.${APPROX.has(id) ? " **The app runs its own simplified version of this method, not the published network.**" : ""}`);
      if (k.canShow("pre") && k.canShow("template")) {
        const c = middle(k), planes = [axialAt(c), coronalAt(c), sagittalAt(c)], F = [[150, 180], [150, 110], [150, 110]];
        const near = k.visibleStructs.filter((e) => k.overlaps.some((q) => q.id === e.meta.id) || k.visibleStructs.length < 12);
        const over = (p) => near.forEach((e) => outline(p, e.mesh.geometry.attributes.position.array, e.mesh.geometry.index.array, e.meta.color, 0.3));
        d.figure({ title: "Template and mapped MRI at the same place", caption: `Top, the MNI template. Bottom, the patient's MRI after mapping. Ventricles, brainstem and cortex should sit at the same place in both.${near.length ? " Colored outlines are atlas structures shown in the app." : ""}`, ...grid([planes.map((p, i) => slice(k, "template", p, F[i], { over })), planes.map((p, i) => slice(k, "pre", p, F[i], { over }))], 174) });
      } else d.p("The scans themselves are not in memory, because the case was opened from a saved session. The numbers below were saved with it.");
      d.figure({ title: "Mutual information before and after", caption: "Higher means that the MRI and the template agree better.", ...slopes([{ label: "MRI to template", from: r.nmiBefore, to: r.nmiAfter }]) });
      const wf = k.warp;
      if (wf && Math.max(...["dx", "dy", "dz"].map((q) => wf[q].reduce((a, v) => Math.max(a, Math.abs(v)), 0))) > 0.05) {
        const I = new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]), c = middle(k);
        let peak = 0;
        const maps = [axialAt(c), coronalAt(c), sagittalAt(c)].map((p) => { const m = warpMap(k, p, [120, 100], (P) => mapPoints(P, I, wf), () => peak); peak = Math.max(peak, m.max); return [p, m]; });
        const panels = maps.map(([p, m]) => ({ aspect: 1.2, draw: (s, w, h) => { s.clip(0, 0, w, h, () => s.image(m.url(), 0, 0, w, h), 1.2); s.text(`${p.name} ${minus(p.at)}`, 1.8, 4.2, { size: 7, font: "medium", halo: "#ffffff", haloWidth: 0.6 }); } }));
        d.figure({ title: "Size of the local warp", caption: `How far each place moved after the overall fit, from 0 mm (pale) to ${num(peak, 1)} mm (dark). Smooth patches are expected; sharp spots deserve a look at the images.`, ...row(panels, 174) });
      }
      if (k.normCompare?.length) compareEngines(d, k.normCompare, true);
      if (k.nudged) {
        const n = k.nudge;
        d.h3("Manual refinement").p(`The mapping was shifted by hand with Mini-WarpDrive by ${signed(n.dx)} mm in x, ${signed(n.dy)} mm in y and ${signed(n.dz)} mm in z around MNI ${xyz([n.cx, n.cy, n.cz], 0)}, fading out with a sigma of ${num(n.sigma, 0)} mm. The idea is borrowed from WarpDrive, which is a separate and fuller tool {{oxenford2024}}.`);
      }
      const p = r.params, rows = [];
      if (p && Number.isFinite(p.tx)) rows.push(["Shift, mm", ...["tx", "ty", "tz"].map((q) => num(p[q], 2))], ["Rotation, degrees", ...["rx", "ry", "rz"].map((q) => num(p[q], 2))]);
      if (p && Number.isFinite(p.sx)) rows.push(["Scale", ...["sx", "sy", "sz"].map((q) => num(p[q], 3))]);
      if (rows.length) d.table({ title: "Overall fit", name: "normalization_parameters", cols: [{ h: "", w: 30 }, { h: "x", w: 20, align: "right" }, { h: "y", w: 20, align: "right" }, { h: "z", w: 20, align: "right" }], rows });
      if (st && st.maxDispMm > 0) d.p(`The local warp moved the deep brain by ${num(st.meanSubcortexDispMm, 2)} mm on average and by at most ${num(st.maxDispMm, 2)} mm, on a grid of ${st.gridSize} points per side.`);
      const m = k.mniToMri;
      if (m) d.table({ title: "Matrix, MNI to MRI (mm)", name: "normalization_matrix", cols: [0, 1, 2, 3].map((i) => ({ h: `Column ${i + 1}`, w: 1, align: "right", font: "mono" })), rows: [0, 1, 2, 3].map((i) => [0, 1, 2, 3].map((j) => num(m[4 * i + j], 5))) });
      d.limits([
        known ? "The error is exact because the demo scans were made with a known position." : alignedNote,
        "Most atlases from Lead-DBS are drawn in the ICBM 2009b asymmetric space, while the registration target is the 2009a symmetric template. Small offsets between the two remain.",
        id !== "synthmorph_builtin" && id !== "synthmorph_custom" && "The engine is a version written for the browser. Results can differ from the original software, so name both when reporting.",
        k.native ? "The native-space report holds an independent check of this mapping." : "The native-space view was not opened for this case, so there is no independent check of this mapping.",
      ]);
      d.sources([refEntry(id), !["affine12", "rigid_6dof"].includes(id) && refEntry("diffeo"), refEntry("mni"), refEntry("qc"), k.nudged && refEntry("warpdrive"), k.normCompare?.length && refEntry("bench_score"), k.isDemo && refEntry("demo")]);
    },
  },
  // ------------------------------------------------------------------------------------------------------------
  {
    id: "native", title: "Native space and mapping check", subtitle: "The patient's own brain labelled by a neural network, and how well the atlas mapping agrees with it",
    ready: (k) => (k.native ? true : k.fromSession ? "Not part of the saved session." : k.hasScans ? "The native view was not opened for this case." : "No scans are loaded."),
    headline: (k) => { const r = agreement(k); return r.length ? `Deep structures ${num(Math.min(...r.map((q) => q.offsetMm)))} to ${num(Math.max(...r.map((q) => q.offsetMm)))} mm from the atlas mapping` : "Brain labelled; no mapping check"; },
    build(d, k) {
      const rows = agreement(k), deep = rows.filter((r) => r.name !== "Cerebellar white matter"), mean = (f) => deep.reduce((a, r) => a + f(r), 0) / deep.length;
      if (deep.length) d.stats([
        { label: "Mean offset, deep structures", value: num(mean((r) => r.offsetMm)), unit: "mm", note: "Between structure centers" },
        { label: "Mean overlap", value: num(100 * mean((r) => r.dice), 0), unit: "%", note: "Dice score, 100% is identical" },
        { label: "Largest offset", value: num(Math.max(...deep.map((r) => r.offsetMm))), unit: "mm", note: deep.reduce((a, r) => (r.offsetMm > a.offsetMm ? r : a)).name },
      ]);
      d.p(`Brainchop {{masoud2023 plis2024 fani2026}} labelled the pre-operative MRI in the browser, with its ${k.native.quality === "fast" ? "fast" : "full"} model. The head surface comes from the MRI${k.isCT ? " and the skull from the CT" : ""}. In this view the scan is turned and shifted but never stretched, so distances are the patient's own.`);
      d.figureRow([
        k.pictures.nativeWide && { title: "Head and brain", caption: "The patient's scans in native space.", h: 74, draw: picture(k.pictures.nativeWide, 1.1).draw },
        k.pictures.nativeDeep && { title: "Deep structures and leads", caption: "Colors match the table below.", h: 74, draw: picture(k.pictures.nativeDeep, 1.1).draw },
      ]);
      if (rows.length) {
        d.h2("Agreement with the atlas mapping").p("The same network labelled the MNI template. Those labels were carried to the patient with the mapping of this case and compared with the labels made directly on the patient's MRI. This check does not use the score that the mapping was fitted to.");
        d.figureRow([
          { title: "Distance between centers", caption: "Smaller is better.", ...dots(rows.map((r) => ({ label: r.name, points: [{ v: r.offsetMm }], text: num(r.offsetMm) })), { axis: "mm", labelW: 38 }) },
          { title: "Overlap", caption: "Larger is better {{dice1945}}.", ...bars(rows.map((r) => ({ label: r.name, value: 100 * r.dice, text: pct(100 * r.dice) })), { max: 100, axis: "Dice score, %", labelW: 38, rowH: 6.4 }) },
        ]);
        d.table({ title: "Structures compared", name: "mapping_agreement", cols: [{ h: "Structure", w: 40 }, { h: "Center offset, mm", w: 24, align: "right" }, { h: "Dice, %", w: 20, align: "right" }, { h: "Patient, cm³", w: 24, align: "right" }, { h: "Mapped template, cm³", w: 28, align: "right" }], rows: rows.map((r) => [{ t: r.name, dot: k.native.surfaces.find((q) => q.name === r.name)?.color }, num(r.offsetMm, 2), num(100 * r.dice, 1), num(r.patient / 1000, 2), num(r.template / 1000, 2)]) });
      }
      const shift = k.leads.filter((l) => k.nativeShift?.[l.id]);
      if (shift.length) d.table({ title: "Contacts in atlas space against native space", name: "contact_shift", cols: [{ h: "Lead", w: 40 }, { h: "Lowest contact, mm", w: 30, align: "right" }, { h: "Top contact, mm", w: 30, align: "right" }], rows: shift.map((l) => [{ t: l.label, dot: l.color }, num(k.nativeShift[l.id][0], 1), num(k.nativeShift[l.id].at(-1), 1)]) });
      d.limits([
        "Even a nearly perfect mapping reads 0.3 to 1.9 mm here, because the network does not label two scans in exactly the same way. Read smaller differences as noise.",
        "Brainchop has no label for the subthalamic nucleus or the dentate nucleus. Those are shown from the mapped atlas only and are not checked.",
        "The labels come from a neural network and were not corrected by hand. Brainchop is for research use only.",
      ]);
      d.sources([refEntry("native_view"), refEntry("vta_dice")]);
    },
  },
  // ------------------------------------------------------------------------------------------------------------
  {
    id: "leads", title: "Lead reconstruction", subtitle: "Trajectory, tip and contact positions of each lead",
    ready: (k) => (k.leads.length ? true : "No lead is on."),
    headline: (k) => k.leads.map((l) => `${l.label} tip ${xyz(l.tip)}`).join("; "),
    build(d, k) {
      const fitted = k.leads.filter((l) => l.fit);
      const edited = (l) => l.fit && (l.fit.tip.some((v, i) => Math.abs(v - l.tip[i]) > 0.01) || l.fit.ringDeg !== l.lead.ringDeg || l.fit.arcDeg !== l.lead.arcDeg);
      d.stats(k.leads.slice(0, 4).map((l) => ({ label: `${l.label}, tip in MNI mm`, value: xyz(l.tip), note: `Ring ${num(l.lead.ringDeg, 1)}°, arc ${num(l.lead.arcDeg, 1)}°, rotation ${num(l.lead.rotDeg || 0, 1)}°` })));
      if (fitted.length) d.p(`${fitted.length === k.leads.length ? "The leads were" : "Some leads were"} found automatically on the post-operative ${k.isCT ? `CT. Voxels brighter than ${num(k.huThreshold, 0)} HU were taken as metal` : "MRI, from the dark voids that metal leaves"}, a straight line was fitted by random sample consensus {{fischler1981}}, and the tip was searched for along that line in the style of PaCER {{husch2018}}. This is not the PaCER software.${fitted.some(edited) ? ` **${list(fitted.filter(edited).map((l) => l.label))} was moved by hand after the fit.**` : ""}`);
      else d.p("**These leads were not reconstructed from a scan.** Their position comes from a preset, a loaded session or a manual setting in the app.");
      if (k.pictures.leads) d.figure({ title: "Leads and contacts", caption: "Seen square to the lead shafts, with the atlas structures shown in the app.", h: 90, draw: picture(k.pictures.leads, 1).draw });
      for (const l of k.leads) {
        d.h2(l.label, 100);
        const P = shaftPlane(l), over = (p) => {
          k.visibleStructs.filter((e) => k.overlaps.some((q) => q.id === e.meta.id)).slice(0, 14).forEach((e) => outline(p, e.mesh.geometry.attributes.position.array, e.mesh.geometry.index.array, e.meta.color, 0.3));
          shaft(p, l);
        };
        const src = [["post", k.isCT ? "CT" : "Post-op MRI", k.isCT ? [-200, 3000] : null], ["pre", "Pre-op MRI"], ["t7", "7T template"]].filter(([q]) => k.canShow(q));
        const panels = src.map(([q, tag, window]) => slice(k, q, P, [30, 42], { over: q === "post" && k.isCT ? null : over, tag, window }));
        if (panels.length) d.figure({ title: `${l.label} in its own plane`, caption: `The slices run along the shaft, so the whole contact array is visible. Filled contacts are active.${k.canShow("post") && k.isCT ? " The CT is shown without drawings, so that the metal can be judged." : ""}`, ...(panels.length === 1 ? { w: 62 } : {}), ...row(panels, panels.length === 1 ? 62 : panels.length === 2 ? 124 : 174) });
        const c = l.centroid, S = k.canShow("post") && k.isCT ? "post" : k.canShow("pre") ? "pre" : k.canShow("t7") ? "t7" : null;
        if (S) d.figure({ title: `Slices through the active contact, ${l.label.toLowerCase()}`, caption: `${S === "post" ? "Post-operative CT, brain window" : S === "pre" ? "Pre-operative MRI in MNI space" : "7T template"}. The ring marks the lead.`, ...row([axialAt(c), coronalAt(c), sagittalAt(c)].map((p) => slice(k, S, p, [60, 50], { over: (q) => crossing(q, l) })), 174) });
        d.table({ title: `Contact positions, ${l.label.toLowerCase()}`, name: `contacts_${l.id}`, cols: [{ h: "Contact", w: 18 }, { h: "Type", w: 24 }, { h: "x, mm", w: 18, align: "right" }, { h: "y, mm", w: 18, align: "right" }, { h: "z, mm", w: 18, align: "right" }, { h: "From tip, mm", w: 22, align: "right" }, { h: "State", w: 22 }], rows: l.contacts.map((q) => [{ t: q.id, font: q.active ? "bold" : "sans", dot: q.active ? l.color : undefined }, q.seg < 0 ? "Ring" : "Segment", ...q.center.map((v) => num(v, 2)), num(l.spec.tipOffset + q.level * l.spec.spacing, 2), q.active ? "Cathode" : l.stim.anodes.includes(q.id) ? "Anode" : "Off"]) });
      }
      if (fitted.length) d.table({ title: "Automatic fit", name: "lead_fit", cols: [{ h: "Lead", w: 30 }, { h: "Tip, MNI mm", w: 36, align: "right" }, { h: "Ring", w: 16, align: "right" }, { h: "Arc", w: 16, align: "right" }, { h: k.isCT ? "Metal voxels used" : "Void voxels used", w: 26, align: "right" }, { h: "Check", w: 24 }], rows: fitted.map((l) => [{ t: l.label, dot: l.color }, xyz(l.fit.tip), `${num(l.fit.ringDeg, 1)}°`, `${num(l.fit.arcDeg, 1)}°`, String(l.fit.nVoxels ?? "–"), l.fit.robust === false ? "Look at it" : "Passed"]) });
      d.limits([
        k.norm && "Positions are in MNI space and inherit every error of the co-registration and the mapping.",
        "The shaft is drawn straight. Real leads often bend slightly, so positions far from the tip are less certain.",
        "Contact size and spacing come from the lead model chosen in the app. Its dimensions have no recorded source and should be checked against the manufacturer's manual.",
        "Segments of one level share a center here; they differ in the direction that they face.",
      ]);
      d.sources([fitted.length && refEntry("leadfit"), refEntry("leaddbs"), refEntry("o_leads"), k.canShow("t7") && refEntry("7t"), k.isDemo && refEntry("demo")]);
    },
  },
  // ------------------------------------------------------------------------------------------------------------
  {
    id: "lead-model", title: "Lead model from CT", subtitle: "Which lead the metal pattern on the CT fits best",
    ready: (k) => (k.leads.some((l) => l.match) ? true : k.fromSession ? "Not part of the saved session." : !k.hasScans ? "No scans are loaded." : k.isCT ? "The detection was not run." : "It needs a post-operative CT."),
    headline: (k) => k.leads.filter((l) => l.match).map((l) => `${l.label}: ${l.match.failed ? "not readable" : l.match.sure ? `${l.match.model.replace(/ \(.*/, "")}, ${pct(100 * l.match.prob)}` : "not certain"}`).join("; "),
    build(d, k) {
      const on = k.leads.filter((l) => l.match);
      d.stats(on.map((l) => ({ label: l.label, value: l.match.failed ? "Not readable" : l.match.sure ? l.match.model.replace(/ \(.*/, "") : "Not certain", note: l.match.failed ? "" : `Best match ${pct(100 * l.match.prob)}, brand ${l.match.brand} ${pct(100 * l.match.brandProb)}` })));
      d.p("The CT was sampled along each lead and the metal found there was compared with the contact and marker layout of 12 lead models. The method was written for FixelLead. It reads the spacing of contacts and markers, which is why leads with the same layout cannot be told apart.");
      for (const l of on) {
        const m = l.match;
        d.h2(l.label, 60).p(l.matchText.replace(/Choose the model in the Leads tab\./, "The model in use was chosen in the app."));
        if (m.failed) continue;
        const pts = [];
        let peak = 1e-6;
        for (let i = 0; i < m.profile.length; i += 3) peak = Math.max(peak, m.profile[i + 1], m.profile[i + 2]);
        for (let i = 0; i < m.profile.length; i += 3) pts.push([m.profile[i] - m.shiftMm, (100 * m.profile[i + 1]) / peak, (100 * m.profile[i + 2]) / peak]);
        d.figure({ title: `Metal along the shaft, ${l.label.toLowerCase()}`, caption: `Measured on the CT, and the pattern expected for the best match. The two curves explain each other to ${pct(100 * m.r2, 1)}. Zero is the tip.`, ...lines([{ name: "Measured on the CT", color: "#8f8f95", width: 1.1, pts: pts.map((p) => [p[0], p[1]]) }, { name: `Expected for ${m.model.replace(/ \(.*/, "")}`, color: l.color, width: 0.6, pts: pts.map((p) => [p[0], p[2]]) }], { x: [-4, 26], xLabel: "mm from the tip", y: [0, 100], yLabel: "Amount of metal, % of the peak", h: 56 }) });
        d.figureRow([
          { title: "Best matching models", caption: "The three highest probabilities. The rest is spread over the other models.", share: 1.5, ...bars(m.ranked.slice(0, 3).map((q) => ({ label: q.model.replace(/ \((Ring )?([^)]*)\)/, " ($2)"), value: 100 * q.prob, color: q.model === m.model ? l.color : C.faint, text: pct(100 * q.prob) })), { max: 100, labelW: 62, rowH: 7, axis: "Probability, %" }) },
          { title: "By brand", caption: "Summed over the models of each brand.", ...bars(Object.entries(m.brands).sort((a, b) => b[1] - a[1]).map(([n, v]) => ({ label: n, value: 100 * v, color: n === m.brand ? l.color : C.faint, text: pct(100 * v) })), { max: 100, labelW: 24, rowH: 7, axis: "Probability, %" }) },
        ]);
      }
      d.table({ title: "Match details", name: "lead_model", cols: [{ h: "Lead", w: 24 }, { h: "Best match", w: 50 }, { h: "Probability", w: 18, align: "right" }, { h: "Fit, R²", w: 16, align: "right" }, { h: "Spacing, mm", w: 18, align: "right" }, { h: "CT cut off", w: 18 }, { h: "Model in use", w: 46 }], rows: on.filter((l) => !l.match.failed).map((l) => [{ t: l.label, dot: l.color }, l.match.model, pct(100 * l.match.prob, 1), num(l.match.r2, 3), num(l.match.pitchMm, 1), l.match.clipped ? "Yes" : "No", l.model]) });
      d.limits([
        "This is an estimate from the CT, not a record of the implant. The implant card or the operation report decides.",
        on.some((l) => l.match.clipped) && "The CT cuts off bright metal at its highest value, which hides part of the pattern. A 16-bit (extended HU) reconstruction shows more.",
        "Tests used simulated scans built from the same published dimensions as the detector. They do not prove how well it works on real scans of every brand.",
        on.some((l) => l.match.beyondList) && "The best match is a lead that the app can name but not draw, so another model is shown in its place.",
        k.isDemo && "The demo leads are drawn crudely, so an uncertain result is expected here.",
      ]);
      d.p("**Reference.** The detector has no publication of its own. It builds on published work about reading DBS leads from CT {{husch2018 hellerbach2018 dembek2021}}.");
      d.sources([refEntry("o_leads"), k.isDemo && refEntry("demo")]);
    },
  },
  // ------------------------------------------------------------------------------------------------------------
  {
    id: "orientation", title: "Lead orientation", subtitle: "Which way the directional segments face, read from the marker on the CT",
    ready: (k) => (k.leads.some((l) => l.orientation) ? true : k.fromSession ? "Not part of the saved session." : !k.hasScans ? "No scans are loaded." : k.isCT ? "The rotation was not read." : "It needs a post-operative CT."),
    headline: (k) => k.leads.filter((l) => l.orientation).map((l) => `${l.label} ${signed(l.orientation.angleDeg)}° (${pct(l.orientation.confidence)})`).join("; "),
    build(d, k) {
      const on = k.leads.filter((l) => l.orientation), bayes = on.every((l) => l.orientation.method === "gantry_forward_rust");
      d.stats(on.flatMap((l) => [
        { label: `${l.label}, rotation`, value: `${signed(l.orientation.angleDeg)}°`, note: l.orientation.uncertaintyDeg != null ? `± ${num(l.orientation.uncertaintyDeg)}°` : "No uncertainty given" },
        { label: `${l.label}, confidence`, value: num(l.orientation.confidence, 0), unit: "%", note: l.orientation.method === "gantry_forward_rust" ? "Chance to be within 20°" : "The method's own score" },
      ]));
      const ids = [...new Set(on.map((l) => l.orientation.method))];
      d.p(`Method: ${list(ids.map((q) => `**${ORIENT[q] || q}** {{${(refEntry(q)?.refs || []).join(" ")}}}`))}. ${ids.map((q) => refEntry(q)?.note).filter(Boolean).join(" ")} An angle of 0° means that segment a faces the front of the lead's own frame; positive angles turn towards segment b.`);
      d.figureRow(on.slice(0, 2).map((l) => ({ title: `Marker on the CT, ${l.label.toLowerCase()}`, caption: `CT across the lead at the marker, 12 mm wide. The line points to segment a, the shaded sector is the uncertainty, and the white curve is the brightness around the lead.`, h: on.length > 1 ? 83 : 83, w: 83, draw: dial(l.orientation, l.lead.rotDeg || 0, l.color).draw })));
      const rows = on.flatMap((l) => {
        const q = l.orientation;
        return [["Angle used", q.angleDeg], ["Marker streaks alone", q.diodeAngleDeg], ["Marker center of mass", q.comAngleDeg], ["Opposite reading, 180° away", q.altAngleDeg]].filter(([, v]) => Number.isFinite(v)).map(([n, v], i) => [i ? "" : { t: l.label, dot: l.color }, n, `${signed(v)}°`, i ? `${num(angleGap(v, q.angleDeg), 1)}°` : "–"]);
      });
      d.table({ title: "Readings compared", name: "orientation_readings", cols: [{ h: "Lead", w: 30 }, { h: "Reading", w: 60 }, { h: "Angle", w: 24, align: "right" }, { h: "Difference from the angle used", w: 40, align: "right" }], rows });
      d.table({ title: "Quality", name: "orientation_quality", cols: [{ h: "", w: 60 }, ...on.map((l) => ({ h: l.label, w: 40, align: "right" }))], rows: [
        ["Confidence", ...on.map((l) => pct(l.orientation.confidence))],
        ["Uncertainty", ...on.map((l) => (l.orientation.uncertaintyDeg != null ? `± ${num(l.orientation.uncertaintyDeg)}°` : "–"))],
        ["Tilt of the lead against the CT slices' normal", ...on.map((l) => `${num(l.orientation.polarAngleDeg)}°`)],
        ["Marker distance from the tip", ...on.map((l) => `${num(l.orientation.markerDistMm, 2)} mm`)],
        ["Marker strength over noise", ...on.map((l) => (Number.isFinite(l.orientation.markerSnrSigma) ? `${num(l.orientation.markerSnrSigma)} σ` : "–"))],
        ["Two markers found", ...on.map((l) => (l.orientation.isDualMarker ? `Yes, ${num(l.orientation.markerDisagreementDeg, 0)}° apart` : "No"))],
        ["Rotation set in the app now", ...on.map((l) => `${signed(l.lead.rotDeg || 0)}°`)],
        ["Marker layout assumed", ...on.map((l) => (LEAD_MARKER_SPECS[l.model]?.directional ? l.model.replace(/ \(.*/, "") : "None, ring lead"))],
      ] });
      const moved = on.filter((l) => angleGap(l.orientation.angleDeg, l.lead.rotDeg || 0) > 0.6);
      d.limits([
        moved.length && `The rotation of ${list(moved.map((l) => l.label.toLowerCase()))} in the app differs from the angle read here, because it was changed afterwards.`,
        "No real scan with a known rotation was available. The confidence was set on simulated scans and on real leads turned by computer, so treat it as optimistic.",
        on.some((l) => l.orientation.confidence < 80) && "At least one lead reads below 80%. Confirm the angle on X-ray or with a thinner CT before using it for directional stimulation.",
        on.some((l) => l.orientation.polarAngleDeg > 45) && "A lead tilted by more than 45° against the slices is hard to read, and larger errors occur.",
        on.some((l) => l.orientation.isDualMarker && l.orientation.markerDisagreementDeg > 40) && "The two markers disagree by more than 40°, so this rotation is weak.",
        !bayes && "The confidence of this method is a quality score, not a probability.",
        "The angle depends on the lead model. A wrong model puts the marker in the wrong place and can turn the result.",
      ]);
      d.sources([...ids.map(refEntry), k.isDemo && refEntry("demo")]);
    },
  },
  // ------------------------------------------------------------------------------------------------------------
  {
    id: "vta", title: "Volume of tissue activated", subtitle: "Estimated extent of stimulation around each lead, and how far the method is from an axon model",
    ready: (k) => (k.hasVta ? true : k.leads.length ? "No VTA could be computed." : "No lead is on."),
    headline: (k) => k.leads.filter((l) => l.result).map((l) => `${l.label} ${num(l.result.volume, 0)} mm³`).join("; "),
    build(d, k) {
      const on = k.leads.filter((l) => l.result), id = k.vtaModel.method, name = methodLabel(id).replace(/ \(.*/, ""), ev = EVIDENCE.find((e) => e.name === name);
      const entry = { efield_pw: "vta_efield", efield_fixed: "vta_efield", af_max: "vta_af", dembek: "vta_dembek", maedler: "vta_maedler", kuncel: "vta_kuncel", axon: "vta_axon" }[id];
      d.stats(on.flatMap((l) => [
        { label: `${l.label}, volume`, value: num(l.result.volume, 0), unit: "mm³", note: `Same volume as a ball of ${num(l.result.radius, 2)} mm radius` },
        { label: `${l.label}, settings`, value: num(l.stim.mA, 1), unit: "mA", note: `${l.stim.cathodes.join(" ")} − / ${l.stim.anodes.join(" ") || "case"} +, ${l.stim.pwUs} µs, ${l.stim.ohm} Ω` },
      ]));
      d.p(`Method: **${name}**${entry ? ` {{${refEntry(entry).refs.join(" ")}}}` : ""}. ${id === "original" ? "The radius was set by hand and has no published basis." : ["dembek", "maedler", "kuncel"].includes(id) ? "This is a published formula that gives a sphere around the active contact." : `The electric field around the lead was solved on a fine grid for uniform tissue with a conductivity of 0.1 S/m, and the VTA is where it passes the threshold for ${id === "efield_fixed" ? "0.2 V/mm" : `fibers of ${num(k.vtaModel.diamUm, 1)} µm at the set pulse width`}.`}`);
      if (k.pictures.vta) d.figure({ title: "VTA around the active contacts", caption: "Seen square to the lead shafts. Atlas structures that overlap the VTA are drawn faintly.", h: 90, draw: picture(k.pictures.vta, 1).draw });
      for (const l of on) {
        const c = l.check, q = vtaSection(l, c?.mesh ? [{ mesh: c.mesh }] : []);
        d.h2(l.label, 100);
        d.figure({ title: `VTA through the ${l.label.toLowerCase()}`, caption: `Left, along the shaft in the direction of the active contacts. Right, across the shaft at the active level.${c?.mesh ? " The dashed line is the axon model with the same settings." : ""} Orange or blue contacts are cathodes${l.stim.anodes.length ? ", black contacts are anodes" : ""}. Grid lines are 1 mm apart.`, w: 150, ...withKey(row([q.along, q.across], 150, 6), [[name, l.color, "line"], ...(c?.mesh ? [["Axon model", C.ink, "dash"]] : [])]) });
        if (c?.rows) {
          const mine = c.rows.find((r) => r.id === id);
          d.h3("Accuracy check for these settings").p(`Every method in the app was compared with an axon cable model {{schwarz1995 wesselink1999 rydmark1981}} that ran with the same lead, contacts and settings. The model's volume is ${num(c.refVolume, 0)} mm³. ${mine ? `${name} overlaps it by ${pct(100 * mine.dice)} (Dice) and its volume is ${signed(mine.volErrPct, 0)}% off.` : ""} This check was computed for the report.`);
          d.figureRow([
            { title: "Overlap with the axon model", caption: "Larger is better {{dice1945}}.", ...bars(c.rows.map((r) => ({ label: methodLabel(r.id), value: 100 * r.dice, text: pct(100 * r.dice), color: r.id === id ? l.color : "#b9b9be", strong: r.id === id })), { max: 100, labelW: 34, axis: "Dice score, %" }) },
            { title: "Volume by method", caption: "The dashed line is the axon model.", ...dots(c.rows.map((r) => ({ label: methodLabel(r.id), strong: r.id === id, points: [{ v: r.volume, color: r.id === id ? l.color : C.faint }], text: num(r.volume, 0) })), { axis: "mm³", labelW: 34, rowH: 6.2, ref: c.refVolume }) },
          ]);
        } else if (c?.error) d.p(`The accuracy check failed: ${c.error}`);
        const why = outOfRange(id, l.stim);
        if (why) d.p(`**${why}**`);
        if (l.result.clipped) d.p("**The VTA reaches the edge of the computed region, so its true volume is larger.**");
      }
      d.table({ title: "Settings and results", name: "vta", cols: [{ h: "", w: 46 }, ...on.map((l) => ({ h: l.label, w: 42, align: "right" }))], rows: [
        ["Lead model", ...on.map((l) => l.model.replace(/ \(.*/, ""))], ["Cathode", ...on.map((l) => l.stim.cathodes.join(" "))], ["Anode", ...on.map((l) => l.stim.anodes.join(" ") || "Case")],
        ["Current, mA", ...on.map((l) => num(l.stim.mA, 2))], ["Voltage, V", ...on.map((l) => num(l.stim.volts, 2))], ["Impedance, Ω", ...on.map((l) => String(l.stim.ohm))], ["Pulse width, µs", ...on.map((l) => String(l.stim.pwUs))],
        ["Fiber diameter, µm", ...on.map((l) => num(l.stim.diamUm, 1))], ["Volume, mm³", ...on.map((l) => num(l.result.volume, 1))], ["Radius of the same volume, mm", ...on.map((l) => num(l.result.radius, 2))],
      ] });
      const chk = on.filter((l) => l.check?.rows);
      if (chk.length) d.table({ title: "All methods against the axon model", name: "vta_methods", cols: [{ h: "Lead", w: 24 }, { h: "Method", w: 44 }, { h: "Volume, mm³", w: 22, align: "right" }, { h: "Volume error", w: 22, align: "right" }, { h: "Radius error, mm", w: 24, align: "right" }, { h: "Dice", w: 16, align: "right" }], rows: chk.flatMap((l) => l.check.rows.map((r, i) => [i ? "" : { t: l.label, dot: l.color }, { t: methodLabel(r.id), font: r.id === id ? "bold" : "sans" }, num(r.volume, 1), `${signed(r.volErrPct, 0)}%`, signed(r.radErrMm, 2), num(r.dice, 3)])) });
      const b = k.benchmark?.overall;
      if (b) {
        d.h2("How the methods do in general", 70).p(`The same comparison over ${k.benchmark.nSettings} settings, made when the app was built. The settings of this case fall in the class${new Set(on.map((l) => l.settingClass)).size > 1 ? "es" : ""} ${list([...new Set(on.map((l) => `“${CLASS_LABEL[l.settingClass]}”`))])}.`);
        d.table({ name: "vta_benchmark", cols: [{ h: "Method", w: 44 }, { h: "Mean Dice", w: 20, align: "right" }, { h: "Dice, worst tenth", w: 26, align: "right" }, { h: "Mean volume error", w: 28, align: "right" }, { h: "Bias", w: 18, align: "right" }, { h: "Mean radius error, mm", w: 32, align: "right" }], rows: Object.entries(b).sort((x, y) => y[1].dice - x[1].dice).map(([q, v]) => [{ t: methodLabel(q), font: q === id ? "bold" : "sans" }, num(v.dice, 2), num(v.diceP10, 2), pct(v.absVolErrPct), `${signed(v.volBiasPct, 0)}%`, num(v.absRadErrMm, 2)]) });
      }
      if (ev?.source) d.h3("What the source reports").p(`${ev.text} {{${refEntry(entry)?.refs[0] || ""}}}`);
      d.limits([
        "The reference is itself a model, with uniform tissue and straight fibers running around the lead. Closeness to it is not proof of what happens in a brain.",
        "Encapsulation, tissue differences and fiber direction are not modelled for this patient.",
        "A VTA is an estimate of where fibers could be activated. It does not predict benefit or side effects.",
      ]);
      d.sources([entry && refEntry(entry), refEntry("vta_solver"), chk.length && entry !== "vta_axon" && refEntry("vta_axon"), refEntry("vta_dice"), refEntry("vta_surface"), id === "original" && { name: "Manual radius", refs: [], note: "The sphere the app used before it had published methods. It has no published basis.", terms: "" }]);
    },
  },
  // ------------------------------------------------------------------------------------------------------------
  {
    id: "overlap", title: "Atlas overlap", subtitle: "Nuclei and regions inside the VTA, by atlas and by VTA method",
    ready: (k) => (k.hasVta ? true : "It needs a VTA."),
    headline: (k) => (k.overlaps.length ? `${plural(k.overlaps.length, "structure")}, most by ${k.overlaps[0].name || k.overlaps[0].code} (${num(k.overlaps[0].overlapMm3, 1)} mm³)` : "No structure is reached"),
    build(d, k) {
      const O = k.overlaps, atlasName = (o) => k.structs.find((e) => e.meta.id === o.id)?.meta.atlasName || "", many = new Set(O.map(atlasName)).size > 1;
      const label = (o) => `${o.name || o.code}, ${HEMI[o.hemi] || o.hemi}`;
      d.stats([
        { label: "Structures reached", value: String(O.length), note: `In ${plural(k.atlases.length, "loaded atlas", "loaded atlases")}` },
        O[0] && { label: "Largest overlap", value: num(O[0].overlapMm3, 1), unit: "mm³", note: label(O[0]) },
        O[0] && { label: "Highest share inside", value: num(Math.max(...O.map((q) => q.structPct)), 0), unit: "%", note: label(O.reduce((a, q) => (q.structPct > a.structPct ? q : a))) },
      ]);
      d.p(`Each atlas structure is filled with sample points, and the share of points inside the VTA gives the overlap. The VTA is the one from the method ${methodLabel(k.vtaModel.method).replace(/ \(.*/, "")}, for all leads together. Atlases: ${k.atlases.map((a) => `${a.name}${a.refs.length ? ` {{${a.refs.join(" ")}}}` : ""}`).join(", ")}.`);
      if (!O.length) d.p("**The VTA does not reach any structure of the loaded atlases.**");
      if (k.pictures.overlap && O.length) d.figure({ title: "VTA and the structures it reaches", caption: "Only structures with some overlap are drawn, at their full size.", h: 90, draw: picture(k.pictures.overlap, 1).draw });
      if (O.length) {
        const top = O.slice(0, 16);
        d.figureRow([
          { title: "Volume inside the VTA", caption: `${top.length < O.length ? `The ${top.length} largest of ${O.length}. ` : ""}Colors are those of the atlas.`, share: 1.35, ...bars(top.map((q) => ({ label: label(q), value: q.overlapMm3, color: q.color, text: num(q.overlapMm3, 1) })), { axis: "mm³", labelW: 52 }) },
          { title: "Share of the structure", caption: "In the same order as on the left.", ...bars(top.map((q) => ({ label: "", value: q.structPct, color: q.color, text: pct(q.structPct, 0) })), { max: 100, axis: "% of its volume", labelW: 2 }) },
        ]);
      }
      for (const l of k.leads.filter((q) => q.shape)) {
        const src = k.canShow("t7") ? "t7" : k.canShow("pre") ? "pre" : k.canShow("template") ? "template" : null;
        if (!src) break;
        const hit = k.visibleStructs.filter((e) => O.some((q) => q.id === e.meta.id)), c = l.shape.center;
        const over = (p) => { hit.forEach((e) => outline(p, e.mesh.geometry.attributes.position.array, e.mesh.geometry.index.array, e.meta.color, 0.4)); outline(p, l.shape.worldPositions, l.result.mesh.indices, l.color, 0.7, 0.2); };
        d.figure({ title: `VTA on slices, ${l.label.toLowerCase()}`, caption: `${src === "t7" ? "7T template slices {{edlow2019}}" : src === "pre" ? "Pre-operative MRI in MNI space" : "MNI template"} through the middle of the VTA (filled), with the outlines of the structures it reaches.`, ...row([axialAt(c), coronalAt(c), sagittalAt(c)].map((p) => slice(k, src, p, [44, 36], { over })), 174) });
      }
      if (O.length) d.table({ title: "Structures inside the VTA", name: "overlap", cols: [{ h: "Structure", w: 56 }, { h: "Side", w: 14 }, ...(many ? [{ h: "Atlas", w: 42 }] : []), { h: "Overlap, mm³", w: 20, align: "right" }, { h: "Share of structure", w: 20, align: "right" }, { h: "Share of VTA", w: 18, align: "right" }, { h: "Center to VTA, mm", w: 22, align: "right" }], rows: O.map((q) => [{ t: q.name || q.code, dot: q.color }, HEMI[q.hemi] || q.hemi, ...(many ? [atlasName(q)] : []), num(q.overlapMm3, 2), pct(q.structPct, 1), pct(q.vtaPct, 1), num(q.distMm, 1)]) });
      const M = k.methods.filter((m) => !m.error);
      if (M.length > 1) {
        d.h2("Does the method matter?", 80).p("The overlap was computed again with every VTA method in the app, at the same settings. A structure that all methods reach is a safer finding than one that only some do. This comparison was computed for the report.");
        const seen = new Map();
        M.forEach((m) => m.rois.forEach((r) => { const q = seen.get(r.id) || { ...r, by: new Map() }; q.by.set(m.id, r.structPct); seen.set(r.id, q); }));
        const rows = [...seen.values()].map((q) => ({ ...q, label: label(q) })).sort((a, b) => b.by.size - a.by.size || Math.max(...b.by.values()) - Math.max(...a.by.values())).slice(0, 22);
        const short = { efield_pw: "Matched E", af_max: "Act. func.", efield_fixed: "0.2 V/mm", dembek: "Dembek", maedler: "Mädler", kuncel: "Kuncel", original: "Manual", axon: "Axon" };
        if (rows.length) d.figure({ title: "Structures by VTA method", caption: `Share of each structure inside the VTA, in percent.${rows.length < seen.size ? ` The first ${rows.length} of ${seen.size} are shown.` : ""} The method in use is in bold.`, ...matrix(rows, M.map((m) => ({ id: m.id, label: short[m.id] || m.label, on: m.current })), (r, c) => { const v = r.by.get(c.id); return v ? { value: v / 100, text: v < 1 ? "<1" : num(v, 0) } : { value: 0, text: "" }; }) });
        d.table({ title: "Totals by method", name: "overlap_by_method", cols: [{ h: "VTA method", w: 60 }, { h: "Volume, all leads, mm³", w: 34, align: "right" }, { h: "Structures reached", w: 28, align: "right" }, { h: "Bundles reached", w: 28, align: "right" }], rows: M.map((m) => [{ t: m.label, font: m.current ? "bold" : "sans" }, num(m.volume, 0), String(m.rois.length), String(m.tracts.length)]) });
      }
      const failed = k.methods.filter((m) => m.error);
      if (failed.length) d.p(`Not included because the calculation failed: ${list(failed.map((m) => m.label))}.`);
      d.limits([geometryNote, templateNote, k.norm ? alignedNote : "The leads were not placed from a scan, so the overlap describes the template only.", many && "Atlases overlap and use different borders for the same nucleus. Do not add their volumes."]);
      d.sources([...k.atlases, k.canShow("t7") && refEntry("7t"), M.length > 1 && { name: "VTA methods", refs: [...new Set(["vta_efield", "vta_af", "vta_dembek", "vta_maedler", "vta_kuncel", "vta_axon"].flatMap((q) => refEntry(q).refs))], note: "Used for the comparison by method.", terms: "" }], "Atlases and sources");
    },
  },
  // ------------------------------------------------------------------------------------------------------------
  {
    id: "tracts", title: "Pathways through the VTA", subtitle: "Tract bundles of the loaded atlases with streamlines inside the VTA",
    ready: (k) => (k.hasVta ? true : "It needs a VTA."),
    headline: (k) => (k.tracts.length ? `${plural(k.tracts.length, "bundle")}, most by ${k.tracts[0].name} (${pct(k.tracts[0].activatedPct)})` : "No bundle is reached"),
    build(d, k) {
      const T = k.tracts, groups = [...new Set(T.map((t) => t.group))], twin = ["BA45_ic", "BA46_ic"].every((b) => T.some((t) => t.base === b));
      const label = (t) => `${t.name}, ${HEMI[t.hemi] || t.hemi}`;
      d.stats([
        { label: "Bundles reached", value: String(T.length), note: groups.length ? `In ${plural(groups.length, "group")}` : "" },
        T[0] && { label: "Highest share", value: num(T[0].activatedPct, 0), unit: "%", note: label(T[0]) },
        T.length && { label: "Streamlines reached", value: String(T.reduce((a, t) => a + t.activatedLines, 0)), note: `Of ${T.reduce((a, t) => a + t.totalLines, 0)} in these bundles` },
      ]);
      d.p(`A streamline counts as reached when at least one of its points lies inside the VTA. The share is taken over the streamlines that the app displays for a bundle. The default bundles are from the FOCUS atlas {{friedrich2026}}.`);
      if (!T.length) d.p("**No bundle of the loaded atlases passes through the VTA.**");
      if (k.pictures.tracts && T.length) d.figure({ title: "Pathways that pass through the VTA", caption: "Only the streamlines that are reached are drawn, in the colors of the atlas.", h: 96, draw: picture(k.pictures.tracts, 1).draw });
      if (T.length) {
        const top = T.slice(0, 26);
        d.figure({ title: "Share of each bundle", caption: top.length < T.length ? `The ${top.length} highest of ${T.length}.` : "", ...bars(top.map((t) => ({ label: label(t), value: t.activatedPct, color: t.color, text: `${pct(t.activatedPct)}  (${t.activatedLines}/${t.totalLines})` })), { max: 100, axis: "% of its streamlines", labelW: 74, rowH: 5.5 }) });
        d.table({ title: "Bundles", name: "tracts", cols: [{ h: "Bundle", w: 74 }, { h: "Side", w: 16 }, { h: "Group", w: 44 }, { h: "Streamlines", w: 24, align: "right" }, { h: "Share", w: 16, align: "right" }], rows: T.map((t) => [{ t: t.name, dot: t.color }, HEMI[t.hemi] || t.hemi, t.group, `${t.activatedLines} of ${t.totalLines}`, pct(t.activatedPct, 1)]) });
      }
      d.limits([
        `${templateNote} ${geometryNote}`,
        "The number of streamlines in an atlas bundle is not the number of axons. Compare shares only within the same bundle.",
        twin && "The atlas file holds the same streamlines for the BA45 and BA46 corticofugal tracts, so these two rows are one result.",
        k.norm && alignedNote,
      ]);
      const slugs = new Set(k.tracts.map((t) => k.atlasOfTract?.(t.id)).filter(Boolean));
      d.sources([refEntry("focus_tracts"), ...k.atlases.filter((a) => slugs.has(a.id) && a.id !== "focus_2026")]);
    },
  },
  // ------------------------------------------------------------------------------------------------------------
  {
    id: "connectome", title: "Connectome", subtitle: "Which brain regions are joined by the pathways the VTA reaches, and what each contact alone would reach",
    ready: (k) => (k.hasVta ? true : "It needs a VTA."),
    headline: (k) => `${k.conns.filter((c) => c.hits).length} of ${k.conns.length} region pairs reached`,
    build(d, k) {
      const on = k.conns.filter((c) => c.hits).sort((a, b) => b.hits / b.total - a.hits / a.total), regions = new Map();
      on.forEach((c) => [c.a, c.b].forEach((r) => regions.set(r, (regions.get(r) || 0) + 1)));
      const hub = [...regions].sort((a, b) => b[1] - a[1])[0];
      d.stats([
        { label: "Region pairs reached", value: `${on.length} of ${k.conns.length}`, note: `${on.reduce((a, c) => a + c.hits, 0)} streamlines` },
        on[0] && { label: "Highest share", value: num((100 * on[0].hits) / on[0].total, 0), unit: "%", note: connectionName(on[0]) },
        hub && { label: "Region in most pairs", value: nodeOf(hub[0]).label, note: `${nodeOf(hub[0]).name}, ${sideOf(hub[0])}: ${plural(hub[1], "pair")}` },
      ]);
      d.p(`The FOCUS bundles {{friedrich2026}} were grouped by the two regions they join. This table of regions was made for FixelLead from the names and ends of the bundles. A line in the circle is a pair of regions; its width is the share of its streamlines inside the VTA.`);
      d.figure({ title: "Circle of regions", caption: "Colored lines are pairs that the VTA reaches, in the colors of the atlas. Pale lines are pairs that it misses. Regions with a reached pathway are marked in orange.", w: 128, ...connectomeCircle(k.conns, 128) });
      if (k.pictures.cortexPeak === 0) d.p("No pathway to the cortex in this atlas passes through the VTA, so there is no cortical map.");
      if (k.pictures.cortexLeft) {
        const half = (u, t) => ({ aspect: 1100 / 860, draw: picture(u, 1, { tags: [[t, 0.03]] }).draw });
        d.figure({ title: "Cortical reach", caption: `Share of the cortical pathways ending nearby that pass through the VTA. The highest share is ${pct(100 * (k.pictures.cortexPeak || 0))}. Gray areas have pathways that the VTA misses; plain areas have none in this atlas.`, ...row([half(k.pictures.cortexLeft, "From the left"), half(k.pictures.cortexTop, "From above"), half(k.pictures.cortexRight, "From the right")], 174) });
      }
      if (on.length) {
        d.table({ title: "Region pairs", name: "connectome", cols: [{ h: "Pair", w: 62 }, { h: "Bundles", w: 82 }, { h: "Streamlines", w: 24, align: "right" }, { h: "Share", w: 14, align: "right" }], rows: on.map((c) => [{ t: connectionName(c), dot: c.color }, [...new Set(c.tracts.map((t) => t.te.meta.name))].join(", "), `${c.hits} of ${c.total}`, pct((100 * c.hits) / c.total)]) });
      } else d.p("**The VTA does not reach any of these pathways.**");
      for (const { lead: l, rows } of k.profile) {
        const best = k.conns.map((c, i) => ({ c, v: rows.map((r) => r.share[i]) })).map((x) => ({ ...x, max: Math.max(...x.v), spread: Math.max(...x.v) - Math.min(...x.v) })).filter((x) => x.max >= 0.05).sort((a, b) => b.spread - a.spread || b.max - a.max);
        if (!best.length) continue;
        const shown = best.slice(0, 20);
        d.h2(`Contacts compared, ${l.label.toLowerCase()}`, 56 + 6.4 * shown.length).p(`What the VTA would reach if one contact alone were the cathode, with the case as anode and the other settings unchanged. Only pathways where some contact reaches 5% are listed, those with the largest differences first. This was computed for the report.`);
        d.figure({ title: `Pathways by contact, ${l.label.toLowerCase()}`, caption: `Percent of each region pair's streamlines.${shown.length < best.length ? ` The first ${shown.length} of ${best.length}.` : ""} Contacts in use are in bold.`, ...matrix(shown.map((x) => ({ ...x, label: connectionName(x.c) })), rows.map((r) => ({ label: r.contact.id, on: r.contact.active })), (r, c, j, i) => ({ value: r.v[i], text: r.v[i] ? num(100 * r.v[i], 0) : "" }), { labelW: 56 }) });
        d.tables.push({ name: `contacts_reach_${l.id}`, cols: ["Region pair", ...rows.map((r) => `${r.contact.id}, %`)], rows: best.map((x) => [connectionName(x.c), ...x.v.map((v) => num(100 * v, 1))]) });
      }
      d.limits([
        `${templateNote} ${geometryNote}`,
        "The BA45 corticofugal tract is left out, because the atlas file holds the same streamlines for it as for BA46.",
        "The comparison of contacts is geometry as well. It cannot replace testing the contacts in the clinic.",
      ]);
      d.sources([refEntry("focus_tracts"), { name: "Region table and cortical map", refs: [], own: true, note: "", terms: "" }], "Data and sources");
    },
  },
  // ------------------------------------------------------------------------------------------------------------
  {
    id: "methods", title: "Methods and references", subtitle: "Everything used on this case, with its citation, its terms and what has no confirmed source",
    ready: () => true,
    headline: () => "Citations, terms of use and open questions about sources",
    build(d, k, o, all) {
      const ids = new Set(), use = (...a) => a.flat().filter(Boolean).forEach((x) => ids.add(x));
      const coreg = k.coreg && engineOf(k.coreg, k.coregEngine), norm = k.norm && engineOf(k.norm, k.normEngine);
      d.p("This report lists only what was used on this case. Except for SynthMorph and brainchop, the published methods run here as versions written for the browser, so name both the original method and FixelLead when you report results.");
      const block = (title, entries) => d.sources(entries.filter(Boolean), title);
      use(coreg, norm);
      if (k.coreg || k.norm) block("Registration", [coreg && refEntry(coreg), norm && norm !== coreg && refEntry(norm), norm && !["affine12", "rigid_6dof"].includes(norm) && refEntry("diffeo"), refEntry("qc"), refEntry("mni"), k.nudged && refEntry("warpdrive"), k.native && refEntry("native_view")]);
      if (k.leads.length) block("Leads", [k.leads.some((l) => l.fit) && refEntry("leadfit"), ...new Set(k.leads.map((l) => l.orientation?.method).filter(Boolean).map(refEntry)), k.leads.some((l) => l.match) && { name: "Lead model from CT", refs: [], own: true, note: "Compares the metal along the lead with 12 known layouts.", terms: "" }, refEntry("leaddbs")]);
      if (k.hasVta) block("Volume of tissue activated", ["vta_efield", "vta_af", "vta_dembek", "vta_maedler", "vta_kuncel", "vta_axon", "vta_dice", "vta_surface"].map(refEntry));
      block("Atlases and images", [...k.atlases, k.hasVta && refEntry("focus_tracts"), k.canShow("t7") && refEntry("7t")]);
      const own = sectionEntries("own").filter((e) => ({ bench_score: k.coregCompare?.length || k.normCompare?.length, builtin_cereb: APPROX.has(norm), nudge: k.nudged, leadfit_own: k.leads.some((l) => l.fit), qc_own: k.coreg || k.norm, vta_solver: k.hasVta, demo: k.isDemo, slice_merge: k.canShow("t7") })[e.id]);
      if (own.length) block("Developed in FixelLead", own);
      block("Source not confirmed", [k.canShow("t7") && refEntry("o_7t"), refEntry("o_shell"), refEntry("o_leads"), !k.hasScans && refEntry("o_presets"), norm === "synthmorph_builtin" && refEntry("o_sm")]);
      d.sources(sectionEntries("software").filter((e) => ["three", "jspdf", "jszip", "fonts", "display_font", ...(norm === "synthmorph_builtin" ? ["ort"] : [])].includes(e.id)), "Software");
      const missing = all.filter((r) => r.ready(k) !== true);
      if (missing.length) d.h3("Not reported for this case").list(missing.map((r) => `**${r.title}.** ${r.ready(k)}`));
      d.limits([
        "The list “Developed in FixelLead” and the items under “Source not confirmed” come from the app's own reference list and have not been checked independently.",
        "Before publishing, check the terms of every atlas with its authors. Terms are given only where they were found.",
      ], "Before you cite this");
    },
  },
].map((r, i) => ({ ...r, no: String(i + 1).padStart(2, "0") }));

const agreement = (k) => (k.native?.agreement || []).filter((r, i) => [7, 8, 9, 10, 13, 5].includes(i) && Number.isFinite(r.offsetMm) && Number.isFinite(r.dice));

function compareEngines(d, rows, norm) {
  d.h2("Engines compared on this case", 60).p(`Every engine was run on the same scans. ${norm ? "The scores cover the cerebellum and the deep brain." : ""} The ranking was written for FixelLead and rests on image similarity, which is not the same as anatomical accuracy {{studholme1999}}.`);
  const score = (r) => (norm ? r.cbNmi : r.nmiAfter);
  d.figure({ title: "Mutual information by engine", caption: "Higher means better agreement between the images.", ...dots([...rows].sort((a, b) => score(b) - score(a)).map((r) => ({ label: r.label, points: [{ v: score(r) }], text: num(score(r), 3) })), { min: Math.floor(Math.min(...rows.map(score)) * 20) / 20 - 0.05, max: Math.ceil(Math.max(...rows.map(score)) * 20) / 20, labelW: 48 }) });
  d.table({ title: "Scores", name: norm ? "normalization_engines" : "coregistration_engines", cols: [{ h: "Engine", w: 48 }, { h: "NMI before", w: 20, align: "right" }, { h: "NMI after", w: 20, align: "right" }, ...(norm ? [{ h: "Deep NMI", w: 20, align: "right" }, { h: "Deep correlation", w: 22, align: "right" }, { h: "Mean warp, mm", w: 22, align: "right" }] : []), { h: "Residual, mm", w: 20, align: "right" }, { h: "Time", w: 16, align: "right" }],
    rows: rows.map((r) => [r.label, num(r.nmiBefore, 3), num(r.nmiAfter, 3), ...(norm ? [num(r.cbNmi, 3), num(r.cbNcc, 3), num(r.meanDispMm, 2)] : []), num(r.treMm, 2), sec(r.elapsedMs)]) });
}

/** Papers by key, for citations. */
const REFS = { has: (key) => Boolean(citation(key)), get: citation };

/** Every report with whether it can be written: `ready` is true or the reason why not. */
export const reportList = (k) => REPORTS.map((r) => ({ id: r.id, no: r.no, title: r.title, subtitle: r.subtitle, ready: k ? r.ready(k) : null }));

/** Writes one report. `o`: { caseLabel, date, names }. */
export function buildReport(id, k, fonts, o) {
  const r = REPORTS.find((q) => q.id === id);
  const write = (tight) => {
    const d = new ReportDoc(fonts, { id: r.id, no: r.no, title: r.title, subtitle: r.subtitle, caseLabel: o.caseLabel, date: o.date, facts: facts(k, o) }, REFS, tight);
    r.build(d, k, o, REPORTS);
    d.bibliography();
    return d;
  };
  const d = write(1);
  if (d.pages.length === 1 || d.y > 110) return d;
  for (const t of [0.75, 0.5]) { // a last page with only a few lines: try to close it
    const q = write(t);
    if (q.pages.length < d.pages.length) return q;
  }
  return d;
}

export function facts(k, o) {
  return [
    ["Case", o.caseLabel || "Unnamed case"], ["Report date", o.date],
    ["Data", k.isDemo ? `Synthetic demo scans${k.fromSession ? ", saved session" : ""}` : k.fromSession ? "Saved session, scans not loaded" : k.hasScans ? `MRI${k.post ? ` and ${k.isCT ? "CT" : "post-op MRI"}` : ""}` : "Template space, no scans"],
  ];
}

export const citedKeys = (docs) => [...new Set(docs.flatMap((d) => [...d.cites.keys()]))];
