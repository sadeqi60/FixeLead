// Page layout for reports: A4 pages with the FixelLead masthead, running text with numbered citations, tables,
// figures and a reference list. Pages are Surfaces, so the preview, the PDF and the figure files are the same drawing.
import { BRAND, MARK, MARK_SMALL, WORDMARK, lockup } from "./brand.js";
import { PT } from "./report_fonts.js";
import { Surface } from "./report_surface.js";

export const PAGE = { w: 210, h: 297, left: 18, right: 192, width: 174, top: 27, bottom: 277 };
export const C = {
  ink: "#171717", text: "#2b2b2e", muted: "#66666b", faint: "#8f8f95", line: "#dcdcdf", hair: "#ebebed", panel: "#f5f5f6",
  night: BRAND.night, accent: BRAND.accent, link: "#b92f08", paper: "#ffffff",
};

/** A lockup `h` mm high. */
export function drawLockup(s, x, y, h, ink, small = false) {
  s.shapes(lockup(64, small).shapes, x, y, h / 64, ink);
  return (lockup(64, small).width * h) / 64;
}

const BODY = { size: 8.8, lead: 4.55 };

/** Splits "text **bold** {{key key}}" into styled words. Citation keys become numbers through `cite`. */
function tokens(text, cite, { font = "sans", color = C.text } = {}) {
  const out = [];
  let bold = false;
  for (const part of String(text).split(/(\*\*|\{\{.*?\}\})/)) {
    if (part === "**") { bold = !bold; continue; }
    const c = part.match(/^\{\{(.*)\}\}$/);
    if (c) {
      const nums = cite(c[1].trim().split(/\s+/));
      if (nums) out.push({ str: `[${nums}]`, font: "sans", color: C.link, glue: true, cite: true });
      continue;
    }
    part.split(/( |\n)/).forEach((w) => {
      if (w === "\n") out.push({ br: true });
      else if (w && w !== " ") out.push({ str: w, font: bold ? "medium" : font, color: bold ? C.ink : color, glue: out.length > 0 && !out.at(-1).space && !out.at(-1).br });
      else if (w === " " && out.length) out.at(-1).space = true;
    });
  }
  return out;
}

export class ReportDoc {
  /** `tight` under 1 closes the gaps between blocks. `meta`: { id, no, title, subtitle, caseLabel, date, facts: [[label, value]] }. `refs` resolves citation keys. */
  constructor(fonts, meta, refs, tight = 1) {
    Object.assign(this, { fonts, meta, refs, tight, pages: [], figures: [], tables: [], cites: new Map(), y: 0 });
    this.addPage();
    this.masthead();
  }

  get s() { return this.pages.at(-1); }

  addPage() {
    this.pages.push(new Surface(this.fonts, PAGE.w, PAGE.h));
    this.y = PAGE.top;
  }

  /** Starts a new page when `h` mm do not fit. */
  need(h) {
    if (this.y + h > PAGE.bottom && this.y > PAGE.top + 1) this.addPage();
  }

  space(h) { if (this.y > PAGE.top + 0.5) this.y += h * this.tight; }

  masthead() {
    const { s, meta } = this, H = 66;
    s.rect(-1, -1, PAGE.w + 2, H + 1, { fill: C.night }); // past the edge, so no hairline shows when printed
    s.clip(-1, -1, PAGE.w + 2, H + 1, () => s.shapes(MARK, 137, -14, 1.5, "#212124", "#212124"));
    drawLockup(s, PAGE.left - 0.8, 10.5, 11, "#ededed");
    s.text(meta.no ? `Report ${meta.no}` : "Report", PAGE.right, 17.4, { size: 8, font: "mono", color: "#a8a8ad", align: "right" });
    let size = 27;
    while (s.width(meta.title, { size, font: "display" }) > PAGE.width && size > 16) size -= 1;
    s.text(meta.title, PAGE.left - 0.4, 42, { size, font: "display", color: "#ffffff" });
    s.wrap(meta.subtitle, 132, { size: 9.4 }).slice(0, 3).forEach((l, i) => s.text(l, PAGE.left, 50.5 + i * 4.7, { size: 9.4, color: "#c3c3c8" }));
    const facts = meta.facts.filter(([, v]) => v), w = PAGE.width / facts.length;
    facts.forEach(([k, v], i) => {
      const x = PAGE.left + i * w;
      s.text(k, x, H + 8.2, { size: 7.2, color: C.muted });
      s.wrap(v, w - 4, { size: 8.8, font: "medium" }).slice(0, 2).forEach((l, j) => s.text(l, x, H + 12.8 + j * 4.2, { size: 8.8, font: "medium" }));
    });
    const two = facts.some(([, v]) => s.wrap(v, w - 4, { size: 8.8, font: "medium" }).length > 1);
    this.y = H + (two ? 22 : 18);
    s.line(PAGE.left, this.y, PAGE.right, this.y, { stroke: C.line, width: 0.2 });
    this.y += 9;
  }

  /** Numbers for citation keys, in order of first use. */
  cite(keys) {
    const nums = keys.filter((k) => this.refs.has(k)).map((k) => {
      if (!this.cites.has(k)) this.cites.set(k, this.cites.size + 1);
      return this.cites.get(k);
    }).sort((a, b) => a - b);
    const runs = [];
    for (const n of nums) {
      const last = runs.at(-1);
      if (last && n === last[1] + 1) last[1] = n; else if (!last || n !== last[1]) runs.push([n, n]);
    }
    return runs.map(([a, b]) => (a === b ? a : b === a + 1 ? `${a},${b}` : `${a}–${b}`)).join(",");
  }

  /** Lays styled words out in lines. Returns [{ words: [{str, x, font, color}], w }]. */
  flow(text, width, size, style) {
    const words = tokens(text, (k) => this.cite(k), style), gap = this.s.width(" ", { size }), lines = [[]];
    let x = 0;
    for (const w of words) {
      if (w.br) { lines.push([]); x = 0; continue; }
      const ww = this.s.width(w.str, { size, font: w.font });
      let at = x + (x > 0 && !w.glue ? gap : x > 0 && w.cite ? 0.35 : 0);
      if (at + ww > width && x > 0) { lines.push([]); at = 0; }
      const line = lines.at(-1), prev = line.at(-1);
      if (prev && prev.font === w.font && prev.color === w.color && !w.cite) prev.str += (w.glue ? "" : " ") + w.str;
      else line.push({ str: w.str, x: at, font: w.font, color: w.color });
      x = at + ww;
    }
    return lines;
  }

  draw(lines, x, y, size, lead) {
    lines.forEach((l, i) => l.forEach((w) => this.s.text(w.str, x + w.x, y + i * lead, { size, font: w.font, color: w.color })));
  }

  p(text, { size = BODY.size, lead = BODY.lead, color = C.text, width = PAGE.width, after = 3 } = {}) {
    const lines = this.flow(text, width, size, { color });
    lines.forEach((l, i) => {
      // no single first or last line on its own page
      const rest = lines.length - i;
      this.need(lead * (i === 0 ? Math.min(2, rest) : rest === 2 ? 2 : 1));
      this.draw([l], PAGE.left, this.y + size * PT * 0.8, size, lead);
      this.y += lead;
    });
    this.y += after;
    return this;
  }

  list(items, opts = {}) {
    const size = opts.size || BODY.size, lead = opts.lead || BODY.lead;
    for (const t of items.filter(Boolean)) {
      const lines = this.flow(t, PAGE.width - 5, size, { color: C.text });
      this.need(lines.length * lead);
      this.s.rect(PAGE.left + 0.3, this.y + size * PT * 0.32, 1.1, 1.1, { fill: C.accent });
      this.draw(lines, PAGE.left + 5, this.y + size * PT * 0.8, size, lead);
      this.y += lines.length * lead + 1.2;
    }
    this.y += 2;
    return this;
  }

  h2(text, keep = 32) {
    this.space(4);
    this.need(keep);
    this.s.text(text, PAGE.left - 0.2, this.y + 4.8, { size: 15, font: "display", color: C.ink });
    this.y += 10.5;
    return this;
  }

  h3(text, keep = 20) {
    this.space(1.5);
    this.need(keep);
    this.s.text(text, PAGE.left, this.y + 3, { size: 9.4, font: "bold", color: C.ink });
    this.y += 6.4;
    return this;
  }

  /** Row of key figures: [{ label, value, unit, note }]. */
  stats(items) {
    items = items.filter(Boolean);
    if (!items.length) return this;
    const per = items.length === 5 || items.length === 6 ? 3 : Math.min(4, items.length), w = PAGE.width / per;
    for (let r = 0; r < items.length; r += per) {
      const row = items.slice(r, r + per);
      const notes = row.map((it) => this.s.wrap(it.note || "", w - 7, { size: 7.4 })), h = 17 + Math.max(...notes.map((n) => n.length)) * 3.6;
      this.need(h);
      row.forEach((it, i) => {
        const x = PAGE.left + i * w, y = this.y;
        if (i) this.s.line(x - 3.5, y, x - 3.5, y + h - 3, { stroke: C.line, width: 0.2 });
        this.s.text(it.label, x, y + 2.6, { size: 7.6, color: C.muted });
        let size = 20;
        const unit = it.unit ? ` ${it.unit}` : "";
        while (this.s.width(it.value, { size, font: "display" }) + this.s.width(unit, { size: 9 }) > w - 7 && size > 9) size -= 0.5;
        this.s.text(it.value, x - 0.2, y + 11.2, { size, font: "display", color: C.ink });
        if (unit) this.s.text(it.unit, x + this.s.width(it.value, { size, font: "display" }) + 1.2, y + 11.2, { size: 9, color: C.muted });
        notes[i].forEach((l, j) => l && this.s.text(l, x, y + 15.8 + j * 3.6, { size: 7.4, color: C.muted }));
      });
      this.y += h + 2;
    }
    this.y += 2;
    return this;
  }

  /**
   * Table that continues over pages. `cols`: [{ h, w, align, font }] with relative widths; cells are strings or
   * { t, color, dot, font, sub, url }.
   */
  table({ title, cols, rows, size = 7.9, name }) {
    if (!rows.length) return this;
    this.tables.push({ name: name || title, cols: cols.map((c) => c.h), rows: rows.map((r) => r.map((c) => (typeof c === "object" && c ? `${c.t ?? ""}${c.sub ? ` (${c.sub})` : ""}` : String(c ?? "")))) });
    const sum = cols.reduce((a, c) => a + c.w, 0), W = cols.map((c) => (c.w / sum) * PAGE.width), X = W.map((_, i) => PAGE.left + W.slice(0, i).reduce((a, b) => a + b, 0));
    const lead = size * PT * 1.34, pad = 1.55, inner = (i) => W[i] - (i < cols.length - 1 ? 3 : 0);
    const place = (i, w, align) => (align === "right" ? X[i] + inner(i) : X[i]);
    const cells = rows.map((r) => r.map((c, i) => {
      const o = typeof c === "object" && c ? c : { t: c };
      const font = o.font || cols[i].font || "sans";
      const lines = this.s.wrap(o.t ?? "", inner(i) - (o.dot ? 3.4 : 0), { size, font });
      const sub = o.sub ? this.s.wrap(o.sub, inner(i) - (o.dot ? 3.4 : 0), { size: size - 0.8 }) : [];
      return { ...o, font, lines, sub };
    }));
    const height = (r) => Math.max(...r.map((c) => c.lines.length * lead + c.sub.length * lead * 0.92)) + 2 * pad;
    const heads = cols.map((c, i) => this.s.wrap(c.h, inner(i), { size: size - 0.5 })), hh = Math.max(...heads.map((h) => h.length)) * lead * 0.95 + 2.2;
    const header = (again) => {
      if (title) {
        this.s.text(again ? `${title} (continued)` : title, PAGE.left, this.y + 3, { size: 9.4, font: "bold" });
        this.y += 6.2;
      }
      heads.forEach((lines, i) => lines.forEach((l, j) => this.s.text(l, place(i, 0, cols[i].align), this.y + size * PT * 0.8 + j * lead * 0.95, { size: size - 0.5, color: C.muted, align: cols[i].align || "left" })));
      this.y += hh;
      this.s.line(PAGE.left, this.y, PAGE.right, this.y, { stroke: C.ink, width: 0.25 });
    };
    this.space(1);
    this.need((title ? 6.2 : 0) + hh + cells.slice(0, 3).reduce((a, r) => a + height(r), 0));
    header(false);
    cells.forEach((r, k) => {
      const h = height(r);
      const left = k === cells.length - 2 ? h + height(cells[k + 1]) : h; // never one row alone on a page
      if (this.y + left > PAGE.bottom) { this.addPage(); header(true); }
      r.forEach((c, i) => {
        const dx = c.dot ? 3.4 : 0, base = this.y + pad + size * PT * 0.86;
        if (c.dot) this.s.rect(X[i], this.y + pad + size * PT * 0.16, 1.9, 1.9, { fill: c.dot }, 0.3);
        c.lines.forEach((l, j) => this.s.text(l, place(i, 0, cols[i].align) + (cols[i].align === "right" ? 0 : dx), base + j * lead, { size, font: c.font, color: c.color || C.ink, align: cols[i].align || "left" }));
        c.sub.forEach((l, j) => this.s.text(l, place(i, 0, cols[i].align) + (cols[i].align === "right" ? 0 : dx), base + c.lines.length * lead + j * lead * 0.92, { size: size - 0.8, color: C.muted, align: cols[i].align || "left" }));
        if (c.url) this.s.link(X[i], this.y, W[i], h, { url: c.url });
      });
      this.y += h;
      this.s.line(PAGE.left, this.y, PAGE.right, this.y, { stroke: k === cells.length - 1 ? C.line : C.hair, width: 0.2 });
    });
    this.y += 6 * this.tight;
    return this;
  }

  /** A figure with a number and caption. `draw(s, w, h)` draws in mm from its own top left corner. */
  figure(f) { return this.figureRow([f]); }

  figureRow(figs) {
    figs = figs.filter(Boolean);
    if (!figs.length) return this;
    const gap = 8, free = PAGE.width - gap * (figs.length - 1), parts = figs.reduce((a, f) => a + (f.share || 1), 0);
    const laid = figs.map((f) => {
      const w = f.w || (free * (f.share || 1)) / parts, no = this.figures.length + 1;
      const item = { ...f, w, no, report: this.meta.id };
      this.figures.push(item);
      return { item, w, cap: this.flow(`**Figure ${no}.** **${f.title}.** ${f.caption || ""}`, w, 7.7, { color: C.muted }) };
    });
    const h = Math.max(...figs.map((f) => f.h)), hc = Math.max(...laid.map((l) => l.cap.length)) * 3.75;
    this.space(1);
    this.need(h + hc + 5);
    let x = PAGE.left;
    for (const { item, w, cap } of laid) {
      this.s.at(x, this.y, (s) => item.draw(s, w, item.h));
      this.draw(cap, x, this.y + h + 5, 7.7, 3.75);
      x += w + gap;
    }
    this.y += h + hc + 3.5 + 5.5 * this.tight;
    return this;
  }

  /** Panel that lists what the results do not show. */
  limits(items, title = "Limits to keep in mind") {
    items = items.filter(Boolean);
    if (!items.length) return this;
    const size = 8.3, lead = 4.2, blocks = items.map((t) => this.flow(t, PAGE.width - 17, size, { color: C.text }));
    const h = 13.5 + blocks.reduce((a, b) => a + b.length * lead + 1.4, 0) + 2;
    this.space(3);
    this.need(Math.min(h, PAGE.bottom - PAGE.top));
    this.s.rect(PAGE.left, this.y, PAGE.width, h, { fill: C.panel }, 1.6);
    this.s.text(title, PAGE.left + 6, this.y + 8.4, { size: 11, font: "display" });
    let y = this.y + 13.5;
    for (const b of blocks) {
      this.s.rect(PAGE.left + 6.2, y + 0.95, 1.1, 1.1, { fill: C.faint });
      this.draw(b, PAGE.left + 11, y + size * PT * 0.8, size, lead);
      y += b.length * lead + 1.4;
    }
    this.y += h + 6 * this.tight;
    return this;
  }

  /** What was used, from entries of the References view: name, note and citations. */
  sources(entries, title = "Methods and sources") {
    entries = entries.filter(Boolean);
    if (!entries.length) return this;
    this.h2(title, 28);
    for (const e of entries) {
      const lines = this.flow(`**${e.name}**${e.refs.length ? ` {{${e.refs.join(" ")}}}` : ""}\n${[e.own ? "Written for FixelLead." : "", e.note, e.terms ? `Terms: ${e.terms}` : "", e.refs.length || e.own || e.note ? "" : "No reference is recorded."].filter(Boolean).join(" ")}`.trim(), PAGE.width, 8, { color: C.muted });
      this.need(lines.length * 4 + 1);
      this.draw(lines, PAGE.left, this.y + 2.3, 8, 4);
      this.y += lines.length * 4 + 2 * this.tight;
    }
    this.y += 2;
    return this;
  }

  /** Numbered list of everything cited so far. */
  bibliography() {
    if (!this.cites.size) return this;
    this.h2("References", 26);
    for (const [key, n] of this.cites) {
      const r = this.refs.get(key), size = 7.7, lead = 3.75, tail = r.doi ? `doi:${r.doi}` : r.link?.replace(/^https?:\/\//, "") || "";
      const lines = this.flow(`${r.who} **${r.title}** ${r.where}`, PAGE.width - 9, size, { color: C.muted });
      const last = lines.at(-1), end = last.length ? last.at(-1).x + this.s.width(last.at(-1).str, { size, font: last.at(-1).font }) : 0;
      const own = tail && end + 1.2 + this.s.width(tail, { size }) > PAGE.width - 9, h = (lines.length + (own ? 1 : 0)) * lead;
      this.need(h);
      this.s.text(`${n}`, PAGE.left + 5, this.y + 2.2, { size, font: "mono", color: C.muted, align: "right" });
      this.draw(lines, PAGE.left + 9, this.y + 2.2, size, lead);
      if (tail) {
        const x = PAGE.left + 9 + (own ? 0 : end + 1.2), y = this.y + 2.2 + (lines.length - (own ? 0 : 1)) * lead;
        this.s.text(tail, x, y, { size, color: C.link });
        this.s.link(x, y - 2.6, this.s.width(tail, { size }), 3.4, { url: r.link });
      }
      this.y += h + 1.5;
    }
    return this;
  }

  /** Pages with running header and footer. `offset` and `total` number them inside a longer document. */
  finished({ offset = 0, total = this.pages.length } = {}) {
    return this.pages.map((p, i) => {
      const s = new Surface(this.fonts, PAGE.w, PAGE.h);
      s.ops.push(...p.ops);
      if (i) runningHead(s, this.meta.title);
      footer(s, this.meta, offset + i + 1, total);
      return s;
    });
  }
}

function runningHead(s, title) {
  s.shapes(MARK_SMALL, PAGE.left - 0.8, 10, 7 / 64, C.ink);
  s.shapes(WORDMARK.shapes, PAGE.left + 6.6, 15.1, 3.4 / WORDMARK.cap, C.ink);
  s.text(title, PAGE.right, 15, { size: 8, color: C.muted, align: "right" });
  s.line(PAGE.left, 19.5, PAGE.right, 19.5, { stroke: C.line, width: 0.2 });
}

function footer(s, meta, n, total) {
  const y = 287.5;
  s.line(PAGE.left, y - 4.8, PAGE.right, y - 4.8, { stroke: C.line, width: 0.2 });
  s.text([meta.caseLabel, meta.date].filter(Boolean).join(" · "), PAGE.left, y, { size: 7.2, color: C.muted });
  s.text("For research. Not for treatment decisions.", PAGE.w / 2, y, { size: 7.2, color: C.muted, align: "center" });
  s.text(`${n} / ${total}`, PAGE.right, y, { size: 7.2, font: "mono", color: C.muted, align: "right" });
}

/** Cover and contents of the complete report. `docs`: finished ReportDocs in order; `hero`: image URL (4:3). */
export function frontMatter(fonts, meta, docs, hero) {
  const cover = new Surface(fonts, PAGE.w, PAGE.h);
  cover.rect(-1, -1, PAGE.w + 2, PAGE.h + 2, { fill: C.night });
  if (hero) cover.image(hero, 0, 58, 210, 157.5);
  drawLockup(cover, PAGE.left - 1, 20, 19, "#ededed");
  cover.text("Deep brain stimulation", PAGE.left - 0.4, 236, { size: 30, font: "display", color: "#ffffff" });
  cover.text("case report", PAGE.left - 0.4, 248.5, { size: 30, font: "display", color: "#ffffff" });
  const facts = meta.facts.filter(([, v]) => v), w = PAGE.width / Math.max(3, facts.length);
  facts.forEach(([k, v], i) => {
    cover.text(k, PAGE.left + i * w, 266, { size: 7.6, color: "#a8a8ad" });
    cover.wrap(v, w - 4, { size: 9.6, font: "medium" }).slice(0, 2).forEach((l, j) => cover.text(l, PAGE.left + i * w, 271.4 + j * 4.6, { size: 9.6, font: "medium", color: "#ededed" }));
  });

  const toc = new Surface(fonts, PAGE.w, PAGE.h);
  runningHead(toc, "Contents");
  toc.text("Contents", PAGE.left - 0.3, 42, { size: 27, font: "display" });
  let y = 58, page = 3;
  const step = Math.min(17, 205 / docs.length);
  for (const d of docs) {
    toc.text(d.meta.no, PAGE.left, y, { size: 8.4, font: "mono", color: C.muted });
    toc.text(d.meta.title, PAGE.left + 12, y, { size: 12, font: "display" });
    toc.text(toc.wrap(d.meta.subtitle, 130, { size: 8 })[0], PAGE.left + 12, y + 4.8, { size: 8, color: C.muted });
    toc.text(String(page), PAGE.right, y, { size: 9, font: "mono", align: "right" });
    toc.line(PAGE.left, y + step - 6.2, PAGE.right, y + step - 6.2, { stroke: C.hair, width: 0.2 });
    toc.link(PAGE.left, y - 5, PAGE.width, step - 1.5, { to: d.meta.id });
    y += step;
    page += d.pages.length;
  }
  return { cover, toc, total: page - 1 };
}

export function finishToc(toc, meta, total) { footer(toc, meta, 2, total); }

/** One figure as a drawing of its own: title, plot, caption and a small signature. */
export function figureSheet(fonts, f, meta) {
  const m = 6, W = Math.max(f.w, 84), probe = new Surface(fonts, W, 10);
  const cap = probe.wrap((f.caption || "").replace(/\*\*/g, "").replace(/ ?\{\{.*?\}\}/g, ""), W, { size: 7.4 });
  const H = m + 8 + f.h + 6 + cap.length * 3.7 + 9, s = new Surface(fonts, W + 2 * m, H + m);
  s.text(f.title, m, m + 3.6, { size: 11, font: "display" });
  s.at(m, m + 8, (t) => f.draw(t, f.w, f.h));
  let y = m + 8 + f.h + 6;
  cap.forEach((l, i) => s.text(l, m, y + i * 3.7, { size: 7.4, color: C.muted }));
  y += cap.length * 3.7 + 5.5;
  s.shapes(MARK_SMALL, m - 0.4, y - 3.6, 5 / 64, C.ink);
  s.shapes(WORDMARK.shapes, m + 5, y, 2.6 / WORDMARK.cap, C.ink);
  s.text([meta.caseLabel, meta.date].filter(Boolean).join(" · "), W + m, y, { size: 6.8, color: C.muted, align: "right" });
  return s;
}
