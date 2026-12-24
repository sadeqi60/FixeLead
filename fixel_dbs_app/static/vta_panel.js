// VTA section: stimulation settings, method choice, and how far each method is from the axon model.
import { VTA_METHODS, eFieldThreshold, leadContacts, settingClass } from "./vta_engine.js";

export const AXON_METHOD = { id: "axon", label: "Axon model (reference, slower)" };
export const DEFAULT_VTA_MODEL = { method: "efield_pw", diamUm: 3.5, showReference: false, focus: true };
export const DEFAULT_STIM = { mode: "mA", volts: 2.5, pwUs: 60, ohm: 1000, anodes: [] };

// Overlaps closer than this are not a real difference: refining the solver grid moves the reference by as much.
const TIE = 0.02;

export const CLASS_LABEL = {
  mono_ring: "One ring contact",
  multi_ring: "Two ring contacts",
  mono_seg: "Directional segments",
  bipolar_ring: "Bipolar, rings",
  bipolar_seg: "Bipolar, segments",
};

// What each source itself reports. Kept apart from the errors computed in the app.
export const EVIDENCE = [
  ["Matched E-field", "10.1109/TBME.2014.2363494", "Åström 2015",
    "Field threshold by pulse width and fiber diameter, from one ring contact at 1 to 5 V. At 60 µs the threshold rose by up to 19% over that range for 5 µm fibers and 37% for 2.5 µm."],
  ["Activating function", "10.1088/1741-2552/ab3c95", "Duffley 2019",
    "All methods agreed with the axon model for monopolar settings; for bipolar settings only this one did. The article plots its overlap scores but does not print them. Thresholds here were calibrated in FixelLead."],
  ["E-field 0.2 V/mm", "10.1109/TBME.2014.2363494", "Åström 2015",
    "A common fixed threshold. Åström found it corresponds to fibers of 3 to 3.5 µm at 60 µs."],
  ["Dembek sphere", "10.1016/j.nicl.2016.11.019", "Dembek 2017",
    "Radius from current and pulse width, built on Kuncel 2008 and Åström 2015. I found no error figure in the main text."],
  ["Mädler-Coenen", "10.3174/ajnr.A2906", "Mädler 2012",
    "Fit to a published axon simulation at 90 µs. Mean misfit 0.012 mm, SD 0.112 mm at 1003 Ω; largest voltage errors +0.356 and −0.326 V."],
  ["Kuncel sphere", "10.1016/j.clinph.2008.02.025", "Kuncel 2008",
    "From thalamic thresholds at 90 µs. The distance constant was 0.22 ± 0.17 V/mm², and predicted thresholds correlated weakly with measured ones (R² = 0.19, n = 6)."],
  ["Manual radius", null, "", "The sphere FixelLead used before this section existed. It has no published basis."],
].map(([name, doi, source, text]) => ({ name, doi, source, text: text.replace("I found no error figure in the main text.", "No error figure was found in the main text.") }));

export function ensureStim(lead) {
  // Fill in place: the panel holds on to this object between calls.
  lead.stim = Object.assign(lead.stim || {}, { ...DEFAULT_STIM, volts: lead.amplitudeMa, ...lead.stim });
  if (!Array.isArray(lead.stim.anodes)) lead.stim.anodes = [];
  lead.stim.anodes = lead.stim.anodes.filter((id) => !lead.activeContacts.includes(id));
  return lead.stim;
}

/** Keep current and voltage consistent through the impedance; the chosen mode decides which one leads. */
export function syncAmplitude(lead) {
  const s = ensureStim(lead);
  if (s.mode === "V") lead.amplitudeMa = Math.round((s.volts / s.ohm) * 1e5) / 100;
  else s.volts = Math.round(lead.amplitudeMa * s.ohm) / 1000;
}

export function engineStim(lead, model) {
  const s = ensureStim(lead);
  return {
    cathodes: [...lead.activeContacts].sort(), anodes: [...s.anodes].sort(), mA: lead.amplitudeMa, volts: s.volts,
    ohm: s.ohm, pwUs: s.pwUs, diamUm: model.diamUm, manualRadius: lead.vtaRadiusMm,
  };
}

/** Why a method is being used outside the conditions it was published for, or "". */
export function outOfRange(id, stim) {
  const cls = settingClass(stim);
  const why = [];
  if (["dembek", "maedler", "kuncel"].includes(id)) {
    if (cls.startsWith("bipolar")) why.push("it ignores the anode");
    else if (cls !== "mono_ring") why.push("it was derived for one ring contact");
    if (id !== "dembek" && stim.pwUs !== 90) why.push("it was derived at 90 µs");
    if (id === "maedler" && (stim.ohm < 500 || stim.ohm > 2000)) why.push("it covers 500 to 2000 Ω");
  }
  if (id === "efield_pw" && cls !== "mono_ring") why.push("its thresholds were derived for one ring contact");
  return why.length ? `Outside its published range: ${why.join(", and ")}.` : "";
}

const signed = (v, d) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(d)}`;
export const methodLabel = (id) => [...VTA_METHODS, AXON_METHOD].find((m) => m.id === id)?.label || id;
const grade = (d) => (d >= 0.9 ? "good" : d < 0.8 ? "low" : "mid");

/**
 * Fill the VTA tab. `api` supplies the app state and actions:
 *   lead, leads, activeLeadIdx, spec, model, benchmark, result(), comparison(), select()
 *   onLead(i), onStim(), onModel(), rerender()
 * Returns a function that refreshes the numbers in place when a new estimate or comparison arrives.
 */
export function renderVtaPanel(host, api) {
  const { lead, leads, spec, model, benchmark } = api;
  const s = ensureStim(lead);
  const el = (html) => {
    const d = document.createElement("div");
    d.className = "fdbs-card";
    d.innerHTML = html;
    host.appendChild(d);
    return d;
  };
  const role = (id) => (lead.activeContacts.includes(id) ? "cathode" : s.anodes.includes(id) ? "anode" : "off");
  const pill = (c) => {
    const r = role(c.id);
    const name = r === "off" ? "off" : r;
    return `<button class="fdbs-pill ${r === "cathode" ? "active" : r === "anode" ? "anode" : ""}" data-vc="${c.id}" aria-label="${c.id}, ${name}">${c.id}${r === "cathode" ? " −" : r === "anode" ? " +" : ""}</button>`;
  };
  const contacts = leadContacts(spec);
  const levels = [...new Set(contacts.map((c) => c.level))].reverse().map((l) => {
    const row = contacts.filter((c) => c.level === l);
    return `<div class="fdbs-contact-level ${row.length > 1 ? "seg" : "ring"}">${row.map(pill).join("")}</div>`;
  });
  const volt = s.mode === "V";
  const slider = (label, id, min, max, step, val, text) =>
    `<div class="fdbs-slider-row"><span class="fdbs-math">${label}</span><input type="range" id="${id}" aria-label="${label.replace(/<[^>]+>/g, "")}" min="${min}" max="${max}" step="${step}" value="${val}"/><span class="fdbs-val" id="${id}-v">${text}</span></div>`;

  // 1. Stimulation
  const stimCard = el(`
    <div class="fdbs-card-title"><span>Stimulation</span></div>
    <div class="fdbs-row" style="gap:8px;">
      ${leads.map((l, i) => `<button class="fdbs-btn ${i === api.activeLeadIdx ? "active" : ""}" data-vl="${i}" style="flex:1;">${l.label}</button>`).join("")}
    </div>
    <div class="fdbs-note">Click a contact to switch it between off, cathode (−) and anode (+). With no anode, current returns through the case.</div>
    <div class="fdbs-contact-matrix">${levels.join("")}</div>
    <div class="fdbs-row"><span>Amplitude in</span>
      <div style="display:flex;gap:4px;">
        <button class="fdbs-btn fdbs-btn-sm ${volt ? "" : "active"}" data-vmode="mA">Current</button>
        <button class="fdbs-btn fdbs-btn-sm ${volt ? "active" : ""}" data-vmode="V">Voltage</button>
      </div>
    </div>
    ${volt ? slider("U (V)", "vt-amp", 0.5, 8, 0.1, s.volts, `${s.volts.toFixed(1)} V`) : slider("I (mA)", "vt-amp", 0.5, 6, 0.1, lead.amplitudeMa, `${lead.amplitudeMa.toFixed(1)} mA`)}
    ${slider("PW (µs)", "vt-pw", 30, 120, 10, s.pwUs, `${s.pwUs} µs`)}
    ${slider("Z (Ω)", "vt-z", 500, 2000, 50, s.ohm, `${s.ohm} Ω`)}
    <div class="fdbs-note" id="vt-equiv"></div>
  `);

  // 2. Estimate
  const estCard = el(`
    <div class="fdbs-card-title"><span>Estimated VTA</span><span id="vt-status"></span></div>
    <div class="fdbs-row" style="flex-wrap:nowrap;"><span style="flex-shrink:0;">Method</span><div id="vt-method" style="flex:1;min-width:0;max-width:265px;"></div></div>
    <div class="fdbs-vta-read">
      <div><span class="fdbs-note">Volume</span><span class="fdbs-math" id="vt-vol">–</span></div>
      <div><span class="fdbs-note">Equivalent radius</span><span class="fdbs-math" id="vt-rad">–</span></div>
      <div><span class="fdbs-note">Threshold</span><span class="fdbs-math" id="vt-thr">–</span></div>
    </div>
    ${model.method === "original" ? slider("r<sub>VTA</sub> (mm)", "vt-r", 0.8, 5.5, 0.1, lead.vtaRadiusMm, `${lead.vtaRadiusMm.toFixed(1)} mm`) : ""}
    <label class="fdbs-item-check"><input type="checkbox" id="vt-focus" ${model.focus && !api.overlapOn ? "checked" : ""} ${api.overlapOn ? "disabled" : ""}/> ${api.overlapOn ? "The overlap view is on, so overlapping tracts stay visible" : "Dim the atlas and hide tracts on this tab"}</label>
    ${slider("Fiber (µm)", "vt-d", 2, 5, 0.5, model.diamUm, `${model.diamUm.toFixed(1)} µm`)}
    <div class="fdbs-note">Fiber diameter sets which axons count as activated. Smaller fibers need a stronger field, so the VTA shrinks.</div>
    <div class="fdbs-note" id="vt-warn" style="color:var(--warn);"></div>
  `);

  // 3. Accuracy for the current settings
  const cmpCard = el(`
    <div class="fdbs-card-title"><span>Accuracy at these settings</span><span id="vt-cmp-state"></span></div>
    <div id="vt-cmp"></div>
    <button class="fdbs-btn primary" id="vt-best" disabled>Use best method</button>
    <label class="fdbs-item-check"><input type="checkbox" id="vt-ref" ${model.showReference ? "checked" : ""}/> Show the reference VTA in 3D</label>
    <div class="fdbs-note">Errors are against an axon cable model run in the same field, not against measurements in a patient. It assumes uniform tissue at 0.1 S/m and axons running around the lead. Both matched-threshold methods were tuned on this type of axon model, which favors them.</div>
  `);

  // 4. Benchmark averages
  const cls0 = settingClass(engineStim(lead, model));
  const benchCard = benchmark ? el(`
    <div class="fdbs-card-title"><span>Average accuracy</span><span id="vt-b-n"></span></div>
    <div class="fdbs-row" style="flex-wrap:nowrap;"><span style="flex-shrink:0;">Setting</span><div id="vt-b-host" style="flex:1;min-width:0;max-width:265px;"></div></div>
    <div id="vt-bench"></div>
    <div class="fdbs-note">Precomputed over 1 to 5 mA, 30 to 120 µs and fibers of 2.5 to 5 µm at 1000 Ω. The axon model itself reproduces ${benchmark.validation.heldOut} published field thresholds (Åström 2015) with a mean difference of ${benchmark.validation.meanAbsPct}% and a largest of ${benchmark.validation.maxAbsPct}%.</div>
  `) : null;

  // 5. Published evidence
  el(`
    <div class="fdbs-card-title"><span>What the sources report</span></div>
    <div class="fdbs-note">Published figures, each against its own reference, so they can't be ranked against each other.</div>
    ${EVIDENCE.map((e) => `<div class="fdbs-vta-src"><div><span>${e.name}</span>${e.doi ? `<a href="https://doi.org/${e.doi}" target="_blank" rel="noopener">${e.source}</a>` : ""}</div><div class="fdbs-note">${e.text}</div></div>`).join("")}
  `);

  const table = (head, note, rows, bestId, attr) => `
    <div class="fdbs-cmp">
      <table>
        <thead><tr><th>Method</th><th title="Dice overlap with the reference, 1 is identical">Overlap</th><th>${head}</th><th>${note}</th></tr></thead>
        <tbody>${rows.map((r) => `
          <tr ${attr}="${r.id}" class="${r.id === bestId ? "best" : ""}" ${r.id === model.method ? 'aria-current="true"' : ""}>
            <td>${methodLabel(r.id)}</td><td class="${grade(r.dice)}">${r.dice.toFixed(2)}</td><td>${r.vol}</td><td>${r.rad}</td>
          </tr>`).join("")}</tbody>
      </table>
    </div>`;

  const setMethod = (id) => { model.method = id; api.onModel(); api.rerender(); };
  const bindRows = (root, attr) => root.querySelectorAll(`[${attr}]`).forEach((tr) => tr.addEventListener("click", () => setMethod(tr.getAttribute(attr))));

  const drawBench = (cls) => {
    const set = cls === "all" ? benchmark.overall : benchmark.byClass[cls];
    const rows = Object.entries(set).map(([id, v]) => ({ id, dice: v.dice, vol: `±${v.absVolErrPct.toFixed(0)}%`, rad: `±${v.absRadErrMm.toFixed(2)}`, n: v.n })).sort((a, b) => b.dice - a.dice);
    benchCard.querySelector("#vt-b-n").textContent = `${rows[0].n} settings`;
    const h = benchCard.querySelector("#vt-bench");
    h.innerHTML = table("Volume", "Radius mm", rows, rows[0].id, "data-vb");
    bindRows(h, "data-vb");
  };
  if (benchCard) {
    const sel = api.select({
      options: [...Object.entries(CLASS_LABEL).map(([value, label]) => ({ value, label })), { value: "all", label: "All settings" }],
      value: cls0, width: "100%", onChange: drawBench,
    });
    benchCard.querySelector("#vt-b-host").appendChild(sel.el);
    drawBench(cls0);
  }

  const methodSel = api.select({
    options: [...VTA_METHODS, AXON_METHOD].map((m) => ({ value: m.id, label: m.label })),
    value: model.method, width: "100%", onChange: setMethod,
  });
  estCard.querySelector("#vt-method").appendChild(methodSel.el);

  const refresh = () => {
    const stim = engineStim(lead, model);
    stimCard.querySelector("#vt-equiv").innerHTML = `Equals <span class="fdbs-math">${volt ? `${lead.amplitudeMa.toFixed(2)} mA` : `${s.volts.toFixed(2)} V`}</span> at this impedance. Fields scale with current; the Kuncel and Mädler-Coenen spheres use voltage.`;
    const r = api.result();
    const pending = api.pending();
    estCard.querySelector("#vt-status").textContent = api.error() ? "" : !lead.enabled ? "Lead is off" : pending ? (r ? "Updating" : "Solving the field") : "";
    estCard.querySelector("#vt-vol").innerHTML = r ? `${r.volume.toFixed(0)} mm<sup>3</sup>` : "–";
    estCard.querySelector("#vt-rad").textContent = r ? `${r.radius.toFixed(2)} mm` : "–";
    estCard.querySelector("#vt-thr").textContent = model.method === "efield_pw" ? `${eFieldThreshold(stim.pwUs, stim.diamUm).toFixed(3)} V/mm` : model.method === "efield_fixed" ? "0.200 V/mm" : "–";
    estCard.querySelector("#vt-warn").textContent = [
      api.error() ? `VTA could not be computed: ${api.error()}` : "",
      outOfRange(model.method, stim),
      r?.clipped ? "This VTA runs past the 10 mm region that is modelled, so its volume is too low." : "",
    ].filter(Boolean).join(" ");

    const c = api.comparison();
    const state = cmpCard.querySelector("#vt-cmp-state"), box = cmpCard.querySelector("#vt-cmp"), btn = cmpCard.querySelector("#vt-best");
    if (!c.rows) {
      state.textContent = c.error ? "" : !lead.enabled ? "Lead is off" : c.progress != null ? `Running axons ${Math.round(100 * c.progress)}%` : "Preparing";
      if (c.error) box.innerHTML = `<div class="fdbs-note">The check failed: ${c.error}</div>`;
      else if (!box.innerHTML) box.innerHTML = `<div class="fdbs-note">Running the axon model for these settings.</div>`;
      box.style.opacity = c.error ? "" : "0.5";
      btn.disabled = true;
      return;
    }
    box.style.opacity = "";
    if (c.refVolume < 1) {
      state.textContent = "";
      box.innerHTML = `<div class="fdbs-note">The axon model activates less than 1 mm³ here, too little to score against.</div>`;
      btn.disabled = true;
      return;
    }
    const best = c.rows[0], ties = c.rows.slice(1).filter((x) => best.dice - x.dice < TIE);
    state.textContent = `Reference ${c.refVolume.toFixed(0)} mm³`;
    box.innerHTML = table("Volume", "Radius mm", c.rows.map((x) => ({ id: x.id, dice: x.dice, vol: `${signed(x.volErrPct, 0)}%`, rad: signed(x.radErrMm, 2) })), best.id, "data-vm") +
      (ties.length ? `<div class="fdbs-note" style="margin-top:8px;">Too close to separate, given the reference's own numerical error: ${[best, ...ties].map((x) => methodLabel(x.id)).join(", ")}.</div>` : "");
    bindRows(box, "data-vm");
    const onTop = best.id === model.method || ties.some((x) => x.id === model.method);
    btn.disabled = onTop;
    btn.textContent = !onTop ? `Use ${methodLabel(best.id)}` : ties.length ? "Already using one of the best" : "Using the best method";
    btn.onclick = () => setMethod(best.id);
  };

  // Events
  stimCard.querySelectorAll("[data-vl]").forEach((b) => b.addEventListener("click", () => api.onLead(+b.dataset.vl)));
  stimCard.querySelectorAll("[data-vc]").forEach((b) => b.addEventListener("click", () => {
    const id = b.dataset.vc, r = role(id);
    if (r === "off") lead.activeContacts.push(id);
    else if (r === "cathode") {
      // The last cathode stays on: a VTA needs one.
      if (lead.activeContacts.length === 1) return;
      lead.activeContacts = lead.activeContacts.filter((x) => x !== id);
      s.anodes.push(id);
    } else s.anodes = s.anodes.filter((x) => x !== id);
    api.onStim();
    api.rerender();
  }));
  stimCard.querySelectorAll("[data-vmode]").forEach((b) => b.addEventListener("click", () => {
    s.mode = b.dataset.vmode;
    if (s.mode === "V") s.volts = Math.round(Math.min(8, Math.max(0.5, s.volts)) * 10) / 10;
    else lead.amplitudeMa = Math.round(Math.min(6, Math.max(0.5, lead.amplitudeMa)) * 10) / 10;
    syncAmplitude(lead);
    api.onStim();
    api.rerender();
  }));
  const bind = (card, id, fmt, set) => {
    const input = card.querySelector(`#${id}`);
    if (!input) return;
    input.addEventListener("input", () => {
      const v = parseFloat(input.value);
      set(v);
      card.querySelector(`#${id}-v`).textContent = fmt(v);
      api.onStim();
      refresh();
    });
  };
  bind(stimCard, "vt-amp", (v) => `${v.toFixed(1)} ${volt ? "V" : "mA"}`, (v) => {
    if (volt) s.volts = v; else lead.amplitudeMa = v;
    syncAmplitude(lead);
  });
  bind(stimCard, "vt-pw", (v) => `${v} µs`, (v) => { s.pwUs = v; });
  bind(stimCard, "vt-z", (v) => `${v} Ω`, (v) => { s.ohm = v; syncAmplitude(lead); });
  bind(estCard, "vt-r", (v) => `${v.toFixed(1)} mm`, (v) => { lead.vtaRadiusMm = v; });
  bind(estCard, "vt-d", (v) => `${v.toFixed(1)} µm`, (v) => { model.diamUm = v; });
  cmpCard.querySelector("#vt-ref").addEventListener("change", (e) => { model.showReference = e.target.checked; api.onModel(); });

  estCard.querySelector("#vt-focus").addEventListener("change", (e) => { model.focus = e.target.checked; api.onModel(); });

  refresh();
  return refresh;
}
