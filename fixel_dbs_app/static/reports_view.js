// The Reports window: pick a report, look at its pages, and save it as a PDF, save all reports as one PDF, or save a
// bundle with every report, figure and table on its own.
import { BRAND } from "./brand.js";
import { figureSheet, finishToc, frontMatter } from "./report_doc.js";
import { createCaseReader } from "./report_case.js";
import { loadReportFonts } from "./report_fonts.js";
import { toCanvas, toPDF, toSVG } from "./report_surface.js";
import { buildReport, citedKeys, facts, reportList } from "./reports.js";
import { citation, toBibtex } from "./references.js";

const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const slug = (s) => String(s).normalize("NFKD").replace(/[^\w\s-]/g, "").trim().replace(/[\s_]+/g, "_").slice(0, 60);
const breathe = () => new Promise((r) => setTimeout(r, 0));
const csvCell = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
// Spreadsheets read UTF-8 correctly only with the mark at the start
const csv = (rows) => `\ufeff${rows.map((r) => r.map(csvCell).join(",")).join("\r\n")}\r\n`;

// PNG chunk that says 300 dots per inch, so that the pictures open at their printed size
const PNG_300DPI = new Uint8Array([0, 0, 0, 9, 112, 72, 89, 115, 0, 0, 46, 35, 0, 0, 46, 35, 1, 120, 165, 63, 118]);
const png300 = async (canvas) => {
  const blob = await new Promise((res) => canvas.toBlob(res, "image/png"));
  if (!blob) throw new Error("A figure is too large to save");
  return new Blob([blob.slice(0, 33), PNG_300DPI, blob.slice(33)], { type: "image/png" }); // right after the header
};

export function save(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 20000);
}

/** `app` is described in report_case.js; it also gives csv(names) and json(names), the raw data files. */
export function createReportsView({ root, app }) {
  const reader = createCaseReader(app);
  const modal = document.createElement("div");
  modal.className = "qc-modal hidden";
  modal.innerHTML = `
    <div class="qc-shell fdbs-reports" role="dialog" aria-modal="true" aria-labelledby="fdbs-rep-title">
      <div class="qc-topbar">
        <div class="qc-brand-title" id="fdbs-rep-title">Reports</div>
        <div class="fdbs-rep-set">
          <label>Case label <input type="text" class="fdbs-search" id="fdbs-rep-label" maxlength="40" placeholder="Shown on every page" autocomplete="off"/></label>
          <label class="fdbs-item-check" title="File names can hold a patient's name or number"><input type="checkbox" id="fdbs-rep-names"/> Include scan file names</label>
        </div>
        <div class="qc-top-actions">
          <button class="qc-btn" id="fdbs-rep-all">Complete PDF</button>
          <button class="qc-btn fdbs-rep-main" id="fdbs-rep-zip">Download bundle</button>
          <button class="qc-btn qc-btn-close" id="fdbs-rep-close" title="Close reports (Esc)"><svg class="fdbs-i " viewBox="0 0 24 24" aria-hidden="true"><path d="M18 6 6 18M6 6l12 12"/></svg>Close</button>
        </div>
      </div>
      <div class="fdbs-refs-main fdbs-rep-grid">
        <nav class="fdbs-refs-nav" aria-label="Reports"></nav>
        <div class="fdbs-rep-body">
          <div class="fdbs-rep-bar"><span id="fdbs-rep-info"></span><button class="qc-btn" id="fdbs-rep-parts">Figures and tables</button><button class="qc-btn" id="fdbs-rep-one">Download PDF</button></div>
          <div class="fdbs-rep-pages" tabindex="0" aria-label="Report pages"></div>
        </div>
      </div>
      <div class="qc-footer"><span id="fdbs-rep-state" role="status"></span></div>
    </div>`;
  root.appendChild(modal);
  const $ = (s) => modal.querySelector(s), nav = $(".fdbs-refs-nav"), pages = $(".fdbs-rep-pages");
  let fonts = null, k = null, current = "summary", busy = false, returnFocus = null, run = 0;
  const built = new Map();

  const state = (t) => { $("#fdbs-rep-state").textContent = t; };
  const options = () => {
    const now = new Date();
    return { caseLabel: $("#fdbs-rep-label").value.trim(), names: $("#fdbs-rep-names").checked, date: now.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" }) };
  };
  const report = (id) => {
    const o = options(), key = JSON.stringify([id, o]);
    if (!built.has(key)) built.set(key, buildReport(id, k, fonts, o));
    return built.get(key);
  };
  const readyIds = () => reportList(k).filter((r) => r.ready === true).map((r) => r.id);
  const metaOf = () => { const o = options(); return { ...o, facts: facts(k, o) }; };
  const base = () => ["FixelLead", slug(options().caseLabel)].filter(Boolean).join("_");
  const fileOf = (d) => `${d.meta.no}_${slug(d.meta.title)}`;

  function setBusy(on) {
    busy = on;
    modal.querySelectorAll("#fdbs-rep-all,#fdbs-rep-zip,#fdbs-rep-one,#fdbs-rep-parts,#fdbs-rep-label,#fdbs-rep-names").forEach((b) => { b.disabled = on || !k; });
    modal.setAttribute("aria-busy", String(on));
  }

  function paintNav() {
    nav.innerHTML = reportList(k).map((r) => `<button data-id="${r.id}" aria-current="${r.id === current}" ${r.ready === true ? "" : `aria-disabled="true" title="${esc(r.ready || "")}"`}><span><i class="fdbs-math">${r.no}</i>${esc(r.title)}</span>${r.ready === true || !k ? "" : `<small>${k.fromSession ? "Not saved" : "Not run"}</small>`}</button>`).join("");
  }

  function paint() {
    paintNav();
    if (!k) return;
    const r = reportList(k).find((q) => q.id === current);
    if (r.ready !== true) {
      $("#fdbs-rep-info").textContent = r.title;
      pages.innerHTML = `<p class="fdbs-rep-none"><b>This report cannot be written yet.</b> ${esc(r.ready)}</p>`;
      $("#fdbs-rep-one").disabled = $("#fdbs-rep-parts").disabled = true;
      return;
    }
    const d = report(current);
    $("#fdbs-rep-one").disabled = busy;
    $("#fdbs-rep-parts").disabled = busy || !(d.figures.length + d.tables.length);
    $("#fdbs-rep-info").textContent = `${d.pages.length} ${d.pages.length === 1 ? "page" : "pages"}, ${d.figures.length} ${d.figures.length === 1 ? "figure" : "figures"}, ${d.cites.size} ${d.cites.size === 1 ? "reference" : "references"}`;
    pages.innerHTML = d.finished().map((s, i) => `<div class="fdbs-rep-page" role="img" aria-label="Page ${i + 1}">${toSVG(s)}</div>`).join("");
  }

  async function refresh() {
    const mine = ++run;
    k = null;
    built.clear();
    setBusy(true);
    paintNav();
    $("#fdbs-rep-info").textContent = "";
    pages.innerHTML = `<p class="fdbs-rep-none">Reading the case</p>`;
    try {
      state("Loading the fonts");
      fonts = await loadReportFonts();
      const got = await reader.read((t) => { if (mine === run) state(t); });
      if (mine !== run) return;
      k = got;
      if (reportList(k).find((r) => r.id === current)?.ready !== true) current = "summary";
      state(fonts.ok ? "" : "The report fonts could not be loaded, so a standard font is used. Check the internet connection for the full design.");
    } catch (err) {
      if (mine !== run) return;
      console.error("[FixelLead] Reading the case for the reports failed", err);
      pages.innerHTML = `<p class="fdbs-rep-none"><b>The reports could not be written.</b> ${esc(err.message)}</p>`;
      state("");
    }
    setBusy(false);
    if (k) paint();
  }

  // ---- PDF ----
  async function newPDF(title, meta) {
    const { jsPDF } = await import("https://esm.sh/jspdf@2.5.2");
    const doc = new jsPDF({ unit: "mm", format: "a4", compress: true });
    fonts.addToPDF(doc);
    doc.setProperties({ title, subject: [meta.caseLabel, meta.date].filter(Boolean).join(", "), creator: BRAND.name, author: BRAND.name });
    doc.setLanguage("en-US");
    return doc;
  }

  async function onePDF(d) {
    const doc = await newPDF(`${BRAND.name}: ${d.meta.title}`, d.meta);
    d.finished().forEach((s, i) => { if (i) doc.addPage(); toPDF(s, doc); });
    return doc.output("blob");
  }

  async function completePDF(step = () => {}) {
    const meta = metaOf(), docs = readyIds().map(report), doc = await newPDF(`${BRAND.name} case report`, meta);
    const front = frontMatter(fonts, meta, docs, k.pictures.hero), start = new Map();
    let page = 3;
    for (const d of docs) { start.set(d.meta.id, page); page += d.pages.length; }
    finishToc(front.toc, meta, front.total);
    toPDF(front.cover, doc);
    doc.addPage();
    toPDF(front.toc, doc, (id) => start.get(id));
    doc.outline.add(null, "Contents", { pageNumber: 2 });
    for (const d of docs) {
      step(`Complete PDF: ${d.meta.title.toLowerCase()}`);
      await breathe();
      doc.outline.add(null, `${d.meta.no} ${d.meta.title}`, { pageNumber: start.get(d.meta.id) });
      for (const s of d.finished({ offset: start.get(d.meta.id) - 1, total: front.total })) { doc.addPage(); toPDF(s, doc); }
    }
    return doc.output("blob");
  }

  // ---- Bundle ----
  /** Figures as SVG and 300 dpi PNG, and tables as CSV, of one report. */
  async function addParts(zip, d, folder) {
    for (const f of d.figures) {
      const s = figureSheet(fonts, f, d.meta), name = `${folder.figures}Figure_${String(f.no).padStart(2, "0")}_${slug(f.title)}`;
      zip.file(`${name}.svg`, toSVG(s, { file: true, title: f.title, background: "#ffffff" }));
      zip.file(`${name}.png`, await png300(await toCanvas(s, 300)));
      await breathe();
    }
    for (const t of d.tables) zip.file(`${folder.tables}${slug(t.name)}.csv`, csv([t.cols, ...t.rows]));
  }

  function referenceText(keys) {
    return keys.map((q) => { const r = citation(q); return `${r.who} ${r.title} ${r.where}${r.doi ? ` https://doi.org/${r.doi}` : ` ${r.link}`}`; }).sort((a, b) => a.localeCompare(b)).join("\r\n\r\n");
  }

  async function bundle() {
    const { default: JSZip } = await import("https://esm.sh/jszip@3.10.1");
    const zip = new JSZip(), o = options(), docs = readyIds().map(report), keys = citedKeys(docs), top = `${base()}/`;
    for (const d of docs) {
      state(`Bundle: ${d.meta.title.toLowerCase()}`);
      zip.file(`${top}reports/${fileOf(d)}.pdf`, await onePDF(d));
      await addParts(zip, d, { figures: `${top}figures/${fileOf(d)}/`, tables: `${top}tables/${fileOf(d)}/` });
    }
    zip.file(`${top}${base()}_complete_report.pdf`, await completePDF(state));
    zip.file(`${top}data/case_data.json`, app.json(o.names));
    zip.file(`${top}data/case_data.csv`, `\ufeff${app.csv(o.names)}`);
    zip.file(`${top}references/references.bib`, toBibtex(keys));
    zip.file(`${top}references/references.txt`, `\ufeff${referenceText(keys)}\r\n`);
    const missing = reportList(k).filter((r) => r.ready !== true);
    zip.file(`${top}README.txt`, `\ufeff${[
      `FixelLead case bundle`, [o.caseLabel, o.date].filter(Boolean).join(", "), "",
      `${base()}_complete_report.pdf   all reports in one file`, "reports/      each report as its own PDF, with its own references",
      "figures/      every figure as SVG (editable) and PNG (300 dpi)", "tables/       every table as CSV", "data/         the raw numbers as JSON and CSV", "references/   the papers cited, as BibTeX and plain text", "",
      ...(missing.length ? ["Not reported for this case:", ...missing.map((r) => `- ${r.title}: ${r.ready}`), ""] : []),
      k.isDemo ? "The scans in this case are synthetic demo data." : "Check these files for patient information before you share them.",
      "For research. Not for treatment decisions.",
    ].join("\r\n")}\r\n`);
    state("Packing the bundle");
    return zip.generateAsync({ type: "blob", compression: "DEFLATE", compressionOptions: { level: 6 } });
  }

  async function job(text, fn) {
    if (busy || !k) return;
    setBusy(true);
    state(text);
    try {
      await breathe();
      const [blob, name] = await fn();
      save(blob, name);
      state(`Saved ${name}`);
    } catch (err) {
      console.error("[FixelLead] Report download failed", err);
      state(`The download failed: ${err.message}`);
    }
    setBusy(false);
    paint();
  }

  // ---- Events ----
  $("#fdbs-rep-one").addEventListener("click", () => job("Writing the PDF", async () => { const d = report(current); return [await onePDF(d), `${base()}_${fileOf(d)}.pdf`]; }));
  $("#fdbs-rep-parts").addEventListener("click", () => job("Saving the figures and tables", async () => {
    const { default: JSZip } = await import("https://esm.sh/jszip@3.10.1");
    const zip = new JSZip(), d = report(current);
    await addParts(zip, d, { figures: "figures/", tables: "tables/" });
    return [await zip.generateAsync({ type: "blob" }), `${base()}_${fileOf(d)}_figures_tables.zip`];
  }));
  const complete = () => job("Writing the complete PDF", async () => [await completePDF(state), `${base()}_complete_report.pdf`]);
  const everything = () => job("Preparing the bundle", async () => [await bundle(), `${base()}_bundle.zip`]);
  $("#fdbs-rep-all").addEventListener("click", complete);
  $("#fdbs-rep-zip").addEventListener("click", everything);
  let typing = null;
  $("#fdbs-rep-label").addEventListener("input", () => { clearTimeout(typing); typing = setTimeout(() => { built.clear(); if (k && !busy) paint(); }, 350); });
  $("#fdbs-rep-names").addEventListener("change", () => { built.clear(); if (k && !busy) paint(); });
  nav.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-id]");
    if (!b || !k || busy) return;
    current = b.dataset.id;
    paint();
    pages.scrollTop = 0;
    nav.querySelector(`[data-id="${current}"]`)?.focus();
  });

  async function open(id) {
    if (id) current = id;
    if (modal.classList.contains("hidden")) returnFocus = document.activeElement;
    modal.classList.remove("hidden");
    $("#fdbs-rep-close").focus();
    await refresh();
  }
  function close() {
    run++;
    modal.classList.add("hidden");
    pages.innerHTML = "";
    k = null;
    built.clear();
    returnFocus?.focus?.();
  }
  $("#fdbs-rep-close").addEventListener("click", close);
  modal.addEventListener("click", (e) => { if (e.target === modal) close(); });
  modal.addEventListener("keydown", (e) => {
    e.stopPropagation();
    if (e.key === "Escape") { close(); return; }
    if (e.key !== "Tab") return;
    const all = [...modal.querySelectorAll("button:not([disabled]),input:not([disabled]),[tabindex='0']")].filter((q) => q.offsetParent), first = all[0], last = all.at(-1);
    if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); } else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
  });

  return {
    open, close, namesIncluded: () => $("#fdbs-rep-names").checked,
    openAndSave: async (what) => { await open("summary"); await (what === "zip" ? everything() : complete()); },
    /** For tests: the case that was read and a report by id. */
    _peek: () => ({ k, report, readyIds, fonts }),
  };
}
