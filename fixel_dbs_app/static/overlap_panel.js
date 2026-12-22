// Overlap tab: show only the ROIs and tracts the estimated VTA reaches, by VTA method and by atlas.
import { VTA_METHODS } from "./vta_engine.js";
import { AXON_METHOD } from "./vta_panel.js";

export const OVERLAP_METHODS = [...VTA_METHODS, AXON_METHOD];
export const defaultOverlapView = () => ({ on: false, rois: true, tracts: true, whole: false, hidden: new Set(), solo: null });

const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

/**
 * Fill the Overlap tab. `api` supplies the app state and actions:
 *   view, method(), atlases() -> [{slug, name}], rois(), tracts(), byMethod(), pending(), error(), hasLead()
 *   select(), onMethod(id), onView(), onMoreAtlases()
 * Returns a function that refreshes the numbers in place.
 */
export function renderOverlapPanel(host, api) {
  const { view } = api;
  const card = (html) => {
    const d = document.createElement("div");
    d.className = "fdbs-card";
    d.innerHTML = html;
    host.appendChild(d);
    return d;
  };
  const check = (id, label, on) => `<label class="fdbs-item-check"><input type="checkbox" id="${id}" ${on ? "checked" : ""}/> ${label}</label>`;

  const viewCard = card(`
    <div class="fdbs-card-title"><span>Overlap view</span><span id="ov-state"></span></div>
    <button class="fdbs-btn" id="ov-on" aria-pressed="false"></button>
    <div class="fdbs-row" style="flex-wrap:nowrap;"><span style="flex-shrink:0;">VTA method</span><div id="ov-method" style="flex:1;min-width:0;max-width:265px;"></div></div>
    <div class="fdbs-row" style="justify-content:flex-start;gap:8px;">
      ${check("ov-rois", "ROIs", view.rois)}${check("ov-tracts", "Tracts", view.tracts)}
    </div>
    ${check("ov-whole", "Show the rest of each tract faintly", view.whole)}
  `);
  const atlasCard = card(`
    <div class="fdbs-card-title"><span>Atlases</span><button class="fdbs-btn fdbs-btn-sm" id="ov-more">Load more</button></div>
    <div class="fdbs-list" id="ov-atlases" style="max-height:190px;"></div>
  `);
  const methodCard = card(`
    <div class="fdbs-card-title"><span>By VTA method</span><span id="ov-m-state"></span></div>
    <div class="fdbs-cmp" id="ov-methods"></div>
    <div class="fdbs-note">Counts cover the atlases ticked above and all leads that are on. Click a method to show its VTA.</div>
  `);
  const roiCard = card(`<div class="fdbs-card-title"><span>ROIs in the VTA</span><span id="ov-r-n"></span></div><div class="fdbs-list" id="ov-r"></div>`);
  const tractCard = card(`<div class="fdbs-card-title"><span>Tracts through the VTA</span><span id="ov-t-n"></span></div><div class="fdbs-list" id="ov-t"></div>
    <div class="fdbs-note">Percentages are the share of each ROI's volume, or of each tract's displayed streamlines, inside the VTA. Overlap is geometric; it does not show that a pathway was activated.</div>`);
  const $ = (id) => host.querySelector(`#${id}`);

  const methodSel = api.select({
    options: OVERLAP_METHODS.map((m) => ({ value: m.id, label: m.label })), value: api.method(), width: "100%", onChange: api.onMethod,
  });
  $("ov-method").appendChild(methodSel.el);

  const changed = () => { api.onView(); refresh(); };
  $("ov-on").addEventListener("click", () => { view.on = !view.on; if (!view.on) view.solo = null; changed(); });
  for (const [id, key] of [["ov-rois", "rois"], ["ov-tracts", "tracts"], ["ov-whole", "whole"]]) {
    $(id).addEventListener("change", (e) => { view[key] = e.target.checked; view.solo = null; changed(); });
  }
  $("ov-more").addEventListener("click", api.onMoreAtlases);

  // Rows are rebuilt on refresh, so the lists listen instead of the rows.
  $("ov-atlases").addEventListener("change", (e) => {
    const slug = e.target.dataset.ovAtlas;
    if (!slug) return;
    if (e.target.checked) view.hidden.delete(slug); else view.hidden.add(slug);
    view.solo = null;
    changed();
  });
  $("ov-methods").addEventListener("click", (e) => {
    const id = e.target.closest("[data-ov-m]")?.dataset.ovM;
    if (id && id !== api.method()) api.onMethod(id);
  });
  for (const id of ["ov-r", "ov-t"]) {
    $(id).addEventListener("click", (e) => {
      const key = e.target.closest("[data-ov-solo]")?.dataset.ovSolo;
      if (!key) return;
      view.solo = view.solo === key ? null : key;
      view.on = true;
      changed();
      $(id).querySelector(`[data-ov-solo="${CSS.escape(key)}"]`)?.focus();
    });
  }

  const reach = (key, rows) => {
    if (rows.length < OVERLAP_METHODS.length) return "";
    const by = rows.filter((r) => r.keys.has(key));
    return `<span class="fdbs-note" title="${esc(by.map((r) => OVERLAP_METHODS.find((m) => m.id === r.id).label).join(", "))}">${by.length} of ${rows.length} methods</span>`;
  };
  const list = (items, rows, empty, many) => {
    if (!items.length) return `<div class="fdbs-note">${empty}</div>`;
    return items.map((o) => `
      <button class="fdbs-ov-row" data-ov-solo="${esc(o.key)}" aria-pressed="${view.solo === o.key}" title="${view.solo === o.key ? "Show all overlaps" : "Show only this one"}">
        <span class="fdbs-bar-head"><span class="fdbs-ov-name"><span class="fdbs-dot" style="background:${esc(o.color)}"></span><span>${esc(o.name)}</span><span class="fdbs-ov-side">${esc(o.hemi)}</span></span><span class="fdbs-math">${o.value}</span></span>
        <span class="fdbs-bar-track"><span class="fdbs-bar-fill" style="display:block;width:${Math.min(100, o.pct)}%;background:${esc(o.color)}"></span></span>
        <span class="fdbs-ov-sub"><span class="fdbs-note">${many ? esc(o.atlasName) : ""}</span>${reach(o.key, rows)}</span>
      </button>`).join("");
  };

  function refresh() {
    const rois = api.rois(), tracts = api.tracts(), rows = api.byMethod(), atlases = api.atlases();
    const on = view.on;
    $("ov-on").textContent = on ? "Show everything again" : "Show only what overlaps the VTA";
    $("ov-on").classList.toggle("active", on);
    $("ov-on").classList.toggle("primary", !on);
    $("ov-on").setAttribute("aria-pressed", String(on));
    $("ov-state").textContent = api.error() ? "VTA failed" : !api.hasLead() ? "No lead is on" : api.pending() ? "Updating VTA" : view.solo ? "One selected" : "";

    $("ov-atlases").innerHTML = atlases.map((a) => {
      const nr = rois.filter((r) => r.atlas === a.slug).length, nt = tracts.filter((t) => t.atlas === a.slug).length;
      const shown = !view.hidden.has(a.slug);
      return `<label class="fdbs-item-check"><input type="checkbox" data-ov-atlas="${esc(a.slug)}" ${shown ? "checked" : ""}/>
        <span class="fdbs-ov-name" style="flex:1;" title="${esc(a.name)}"><span>${esc(a.name)}</span></span>
        <span class="fdbs-note" style="flex-shrink:0;">${nr} ROIs, ${nt} tracts</span></label>`;
    }).join("");

    $("ov-m-state").textContent = api.hasLead() && rows.length < OVERLAP_METHODS.length ? `${rows.length} of ${OVERLAP_METHODS.length} ready` : "";
    $("ov-methods").innerHTML = `<table><thead><tr><th>Method</th><th>mm³</th><th>ROIs</th><th>Tracts</th></tr></thead><tbody>${OVERLAP_METHODS.map((m) => {
      const r = rows.find((x) => x.id === m.id);
      const cells = r ? [r.error ? "–" : r.volume.toFixed(0), r.error ? "–" : r.nRois, r.error ? "–" : r.nTracts] : ["…", "…", "…"];
      return `<tr data-ov-m="${m.id}" ${m.id === api.method() ? 'aria-current="true"' : ""}><td>${esc(m.id === AXON_METHOD.id ? "Axon model (reference)" : m.label)}</td>${cells.map((c) => `<td>${c}</td>`).join("")}</tr>`;
    }).join("")}</tbody></table>`;

    const many = atlases.length > 1;
    const r = rois.filter((x) => !view.hidden.has(x.atlas)), t = tracts.filter((x) => !view.hidden.has(x.atlas));
    $("ov-r-n").textContent = String(r.length);
    $("ov-t-n").textContent = String(t.length);
    const none = api.hasLead() ? "in the ticked atlases reach this VTA." : "to show while every lead is off.";
    for (const [id, items, word] of [["ov-r", r, "ROIs"], ["ov-t", t, "tracts"]]) {
      const top = $(id).scrollTop;
      $(id).innerHTML = list(items, rows, `No ${word} ${none}`, many);
      $(id).scrollTop = top;
    }
  }
  refresh();
  return refresh;
}
