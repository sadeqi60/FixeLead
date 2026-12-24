// Figures for the reports. Every function returns { h, draw(s, w, h) }, drawn in mm on a report_surface.js Surface.
import { C } from "./report_doc.js";
import { cutMesh } from "./report_case.js";
import { LAYOUT, connectionName, nodeOf, sideOf } from "./connectome.js?v=4";

export const minus = (s) => String(s).replace(/-/g, "−");
/** Fixed decimals with a real minus sign; a dash when there is no number. */
export const num = (v, d = 1) => (Number.isFinite(v) ? minus((Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d)) : "–");
export const signed = (v, d = 1) => (Number.isFinite(v) ? `${v > 0 && num(v, d) !== num(0, d) ? "+" : ""}${num(v, d)}` : "–");

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const GRID = { stroke: C.line, width: 0.15 };
const mix = (a, b, f) => `#${[1, 3, 5].map((i) => Math.round(parseInt(a.slice(i, i + 2), 16) * (1 - f) + parseInt(b.slice(i, i + 2), 16) * f).toString(16).padStart(2, "0")).join("")}`;
/** White to orange, for amounts. */
export const heatColor = (f) => mix("#fdf3ef", "#c93208", Math.max(0, Math.min(1, f)) ** 0.85);

const nice = (max) => {
  const p = 10 ** Math.floor(Math.log10(max || 1)), m = max / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p;
};
/** Round steps from 0 to max; a short axis gets fewer. */
const ticksTo = (max, short = false) => {
  const lead = max / 10 ** Math.floor(Math.log10(max) + 1e-9), n = short ? 2 : Math.abs(lead - 2.5) < 1e-6 || Math.abs(lead - 5) < 1e-6 ? 5 : 4;
  return Array.from({ length: n + 1 }, (_, i) => (max * i) / n);
};
const tidy = (v) => minus(+v.toFixed(3));

export function picture(url, aspect, opts = {}) {
  return { aspect, draw: (s, w, h) => s.clip(0, 0, w, h, () => {
    s.rect(0, 0, w, h, { fill: C.night });
    s.image(url, 0, 0, w, h);
    (opts.tags || []).forEach(([t, x, align = "left"]) => s.text(t, x * w, 5.6, { size: 8, font: "medium", color: "#ededed", align }));
  }, 1.4) };
}

export function legend(s, items, x, y, { size = 7.4, gap = 5 } = {}) {
  for (const [name, color, kind = "box"] of items) {
    if (kind === "line") s.line(x, y - 0.9, x + 4.5, y - 0.9, { stroke: color, width: 0.55 });
    else if (kind === "dash") s.line(x, y - 0.9, x + 4.5, y - 0.9, { stroke: color, width: 0.45, dash: [0.9, 0.7] });
    else if (kind === "ring") s.circle(x + 1.1, y - 0.9, 1, { stroke: color, width: 0.35, fill: C.paper });
    else if (kind === "dot") s.circle(x + 1.1, y - 0.9, 1.1, { fill: color });
    else s.rect(x, y - 2, 2.2, 2.2, { fill: color }, 0.3);
    const dx = kind === "line" || kind === "dash" ? 5.8 : 3.4;
    s.text(name, x + dx, y, { size, color: C.text });
    x += dx + s.width(name, { size }) + gap;
  }
  return x;
}

/** Horizontal bars with the value printed at the end. rows: [{ label, value, color, text, sub }] */
export function bars(rows, { max, unit = "", labelW = 52, digits = 1, rowH = 6.2, axis = "" } = {}) {
  const top = nice(max ?? Math.max(...rows.map((r) => r.value), 1e-6));
  return { h: rows.length * rowH + 8, draw: (s, w) => {
    const x0 = labelW, x1 = w - 20, y1 = rows.length * rowH, at = (v) => x0 + ((x1 - x0) * Math.min(v, top)) / top;
    ticksTo(top, x1 - x0 < 36).forEach((t) => {
      s.line(at(t), 0, at(t), y1, GRID);
      s.text(tidy(t), at(t), y1 + 3.8, { size: 6.8, color: C.muted, align: "center" });
    });
    if (axis) s.text(axis, (x0 + x1) / 2, y1 + 7.6, { size: 7, color: C.muted, align: "center" });
    rows.forEach((r, i) => {
      const y = i * rowH, b = Math.min(3.6, rowH * 0.58);
      const lines = s.wrap(r.label, labelW - 4, { size: 7.6 });
      s.text(lines.length > 1 ? `${lines[0].slice(0, -1)}…` : lines[0], x0 - 3, y + rowH / 2 + 1, { size: 7.6, align: "right", color: C.ink, font: r.strong ? "medium" : "sans" });
      if (r.value > 0) s.rect(x0, y + (rowH - b) / 2, Math.max(0.4, at(r.value) - x0), b, { fill: r.color || C.accent }, 0.5);
      s.text(r.text ?? `${num(r.value, digits)}${unit}`, at(Math.max(r.value, 0)) + 1.8, y + rowH / 2 + 1, { size: 7.4, color: C.text });
    });
    s.line(x0, 0, x0, y1, { stroke: C.ink, width: 0.25 });
  } };
}

/** Before and after, joined by a line. rows: [{ label, from, to }] */
export function slopes(rows, { min, max, digits = 3, labelW = 46 } = {}) {
  const vals = rows.flatMap((r) => [r.from, r.to]), lo = min ?? Math.min(...vals), hi = max ?? Math.max(...vals), pad = (hi - lo) * 0.12 || 0.1;
  return { h: rows.length * 10 + 7, draw: (s, w) => {
    const x0 = labelW, x1 = w - 8, at = (v) => x0 + ((v - lo + pad) / (hi - lo + 2 * pad)) * (x1 - x0), y1 = rows.length * 10;
    rows.forEach((r, i) => {
      const y = i * 10 + 6;
      s.text(r.label, x0 - 4, y + 1, { size: 7.8, align: "right" });
      s.line(x0, y, x1, y, GRID);
      s.line(at(r.from), y, at(r.to), y, { stroke: C.accent, width: 0.9 });
      s.circle(at(r.from), y, 1.2, { fill: C.paper, stroke: C.muted, width: 0.4 });
      s.circle(at(r.to), y, 1.4, { fill: C.accent });
      const flip = r.to < r.from;
      s.text(num(r.from, digits), at(r.from), y - 2.4, { size: 7.2, color: C.muted, align: flip ? "left" : "right" });
      s.text(num(r.to, digits), at(r.to), y - 2.4, { size: 7.6, font: "medium", align: flip ? "right" : "left" });
    });
    legend(s, [["Before", C.muted, "ring"], ["After", C.accent, "dot"]], x0, y1 + 6);
  } };
}

/** Points per row on one axis. rows: [{ label, points: [{ v, color, hollow }], text }] */
export function dots(rows, { max, min = 0, axis = "", labelW = 46, rowH = 6.4, key = null, ref = null } = {}) {
  const top = max ?? nice(Math.max(...rows.flatMap((r) => r.points.map((p) => p.v)), 1e-6));
  return { h: rows.length * rowH + (key ? 15 : 9), draw: (s, w) => {
    const x0 = labelW, x1 = w - 14, y1 = rows.length * rowH, at = (v) => x0 + ((x1 - x0) * (Math.max(min, Math.min(v, top)) - min)) / (top - min);
    for (let i = 0; i <= 4; i++) {
      const t = min + ((top - min) * i) / 4;
      s.line(at(t), 0, at(t), y1, GRID);
      s.text(tidy(t), at(t), y1 + 3.8, { size: 6.8, color: C.muted, align: "center" });
    }
    if (ref != null) s.line(at(ref), 0, at(ref), y1, { stroke: C.muted, width: 0.3, dash: [1, 0.8] });
    if (axis) s.text(axis, (x0 + x1) / 2, y1 + 7.6, { size: 7, color: C.muted, align: "center" });
    rows.forEach((r, i) => {
      const y = (i + 0.5) * rowH;
      s.text(r.label, x0 - 4, y + 1, { size: 7.6, align: "right", font: r.strong ? "medium" : "sans" });
      s.line(x0, y, x1, y, { stroke: C.hair, width: 0.15 });
      r.points.forEach((p) => s.circle(at(p.v), y, 1.35, p.hollow ? { fill: C.paper, stroke: p.color || C.accent, width: 0.45 } : { fill: p.color || C.accent }));
      if (r.text) s.text(r.text, x1 + 2, y + 1, { size: 7.2, color: C.text });
    });
    if (key) legend(s, key, x0, y1 + 13);
  } };
}

/** Table of shaded cells. `value` in 0..1 sets the shade; `text` is printed. */
export function matrix(rows, cols, cell, { labelW = 58, rowH = 5.4, colHead = 7, groups = null } = {}) {
  return { h: colHead + rows.length * rowH + (groups ? 4 : 0) + 1, draw: (s, w) => {
    const cw = (w - labelW) / cols.length, y0 = colHead + (groups ? 4 : 0);
    if (groups) {
      let i = 0;
      for (const [name, n, color] of groups) {
        s.text(name, labelW + i * cw + 0.6, 2.6, { size: 7.4, font: "medium" });
        s.line(labelW + i * cw + 0.6, 4, labelW + (i + n) * cw - 0.6, 4, { stroke: color, width: 0.6 });
        i += n;
      }
    }
    cols.forEach((c, i) => s.text(c.label, labelW + (i + 0.5) * cw, y0 - 1.6, { size: 6.8, color: c.on ? C.ink : C.muted, font: c.on ? "bold" : "sans", align: "center" }));
    rows.forEach((r, j) => {
      const y = y0 + j * rowH, lines = s.wrap(r.label, labelW - 3, { size: 7.4 });
      s.text(lines.length > 1 ? `${lines[0].slice(0, -1)}…` : lines[0], labelW - 2.5, y + rowH / 2 + 0.95, { size: 7.4, align: "right" });
      cols.forEach((c, i) => {
        const v = cell(r, c, j, i);
        s.rect(labelW + i * cw + 0.25, y + 0.25, cw - 0.5, rowH - 0.5, { fill: v?.value > 0 ? heatColor(v.value) : C.panel });
        if (v?.text) s.text(v.text, labelW + (i + 0.5) * cw, y + rowH / 2 + 0.9, { size: 6.6, color: v.value > 0.55 ? C.paper : v.value > 0 ? C.ink : C.faint, align: "center" });
      });
    });
  } };
}

// ---- Slices ----
/**
 * One slice. `field` is its size in mm of brain; `over(p)` draws on top, with p.xy(point) for places in atlas space,
 * p.uv(u, v) for the plane's own mm, and p.mm for the scale.
 */
export function slice(k, src, plane, field, { over = null, tag = "", window = null, tint = null, step } = {}) {
  const url = k.sliceImage(src, plane, field[0], field[1], { window, tint, ...(step ? { step } : {}) });
  if (!url) return null;
  return { aspect: field[0] / field[1], draw: (s, w, h) => {
    const mm = w / field[0], uv = (u, v) => [w / 2 + u * mm, h / 2 - v * mm], n = cross(plane.u, plane.v);
    const p = { s, mm, plane, uv, xy: (q) => { const d = sub(q, plane.center); return uv(dot(d, plane.u), dot(d, plane.v)); }, depth: (q) => dot(sub(q, plane.center), n) };
    s.clip(0, 0, w, h, () => {
      s.rect(0, 0, w, h, { fill: "#000000" });
      s.image(url, 0, 0, w, h);
      over?.(p);
    }, 1.2);
    const lab = (t, x, y, align = "left") => s.text(t, x, y, { size: 7, font: "medium", color: "#ffffff", align, halo: "#000000", haloWidth: 0.4 });
    lab([tag || plane.name, plane.at && !tag ? minus(plane.at) : ""].filter(Boolean).join(" "), 1.8, 4.2);
    if (plane.ends) { lab(plane.ends[0], 1.8, h / 2 + 1); lab(plane.ends[1], w - 1.8, h / 2 + 1, "right"); }
    const bar = [50, 20, 10, 5, 2].find((b) => b * mm < w * 0.36) || 1;
    s.line(w - 2 - bar * mm, h - 2.4, w - 2, h - 2.4, { stroke: "#ffffff", width: 0.5 });
    lab(`${bar} mm`, w - 2, h - 3.7, "right");
  } };
}

/** Outline of a mesh on the slice. */
export function outline(p, P, I, color, width = 0.35, fill = 0) {
  for (const line of cutMesh(P, I, p.plane)) {
    const pts = line.map(([u, v]) => p.uv(u, v));
    if (fill) p.s.polyline(pts, { fill: color, opacity: fill }, true);
    p.s.polyline(pts, { stroke: color, width, join: "round" });
  }
}

/** Circle where a lead passes through the slice. */
export function crossing(p, lead) {
  const n = cross(p.plane.u, p.plane.v), d = dot(lead.dir, n);
  if (Math.abs(d) < 0.15) return;
  const t = -p.depth(lead.tip) / d;
  if (t < -0.5 || t > 60) return;
  const [x, y] = p.xy(lead.tip.map((v, i) => v + t * lead.dir[i]));
  p.s.circle(x, y, 1.5, { stroke: "#ffffff", width: 0.75 });
  p.s.circle(x, y, 1.5, { stroke: lead.color, width: 0.45 });
}

/** The plane that holds a lead's shaft, turned so that the shaft runs upwards. */
export function shaftPlane(lead, along = 5) {
  const v = lead.dir;
  let u = cross(v, [0, 0, 1]);
  if (Math.hypot(...u) < 0.2) u = [1, 0, 0];
  const n = Math.hypot(...u);
  u = u.map((c) => c / n);
  if (u[0] < 0) u = u.map((c) => -c);
  return { center: lead.tip.map((c, i) => c + along * v[i]), u, v, name: "Along the lead", at: "" };
}

/** The lead drawn in its own plane, with contact names. */
export function shaft(p, lead, { names = true, reach = 40 } = {}) {
  const { s } = p, r = lead.spec.radius, L = lead.spec.contactLen, along = (t, d = 0) => p.xy(lead.tip.map((c, i) => c + t * lead.dir[i] + d * p.plane.u[i]));
  const box = (t0, t1, style) => s.polyline([along(t0, -r), along(t0, r), along(t1, r), along(t1, -r)], style, true);
  box(0, reach, { stroke: "#ffffff", width: 0.25 });
  for (const lvl of new Set(lead.contacts.map((c) => c.level))) {
    const at = lead.contacts.filter((c) => c.level === lvl), on = at.some((c) => c.active), t = lead.spec.tipOffset + lvl * lead.spec.spacing;
    box(t - L / 2, t + L / 2, on ? { fill: lead.color, stroke: "#ffffff", width: 0.2 } : { stroke: "#ffffff", width: 0.35 });
    if (!names) continue;
    const [x, y] = along(t, r), act = at.filter((c) => c.active).map((c) => c.id).join(" ");
    s.text(act || `C${lvl}`, x + 1.4, y + 0.9, { size: 7, font: on ? "bold" : "medium", color: "#ffffff", halo: "#000000", haloWidth: 0.4 });
  }
}

/** Size of the warp on a slice, from a list of displaced points. */
export function warpMap(k, plane, field, mapped, peak) {
  const nu = 60, nv = Math.round((nu * field[1]) / field[0]), P = new Float32Array(nu * nv * 3);
  for (let j = 0, o = 0; j < nv; j++) for (let i = 0; i < nu; i++) for (let c = 0; c < 3; c++) {
    P[o++] = plane.center[c] + ((i + 0.5) / nu - 0.5) * field[0] * plane.u[c] + (0.5 - (j + 0.5) / nv) * field[1] * plane.v[c];
  }
  const Q = mapped(P), d = new Float32Array(nu * nv).map((_, i) => Math.hypot(Q[3 * i] - P[3 * i], Q[3 * i + 1] - P[3 * i + 1], Q[3 * i + 2] - P[3 * i + 2]));
  const c = document.createElement("canvas"), g = c.getContext("2d"), img = (c.width = nu, c.height = nv, g.createImageData(nu, nv));
  d.forEach((v, i) => { const q = heatColor(v / peak()); img.data.set([1, 3, 5].map((a) => parseInt(q.slice(a, a + 2), 16)).concat(255), 4 * i); });
  return { max: Math.max(...d), url: () => { g.putImageData(img, 0, 0); return c.toDataURL("image/png"); }, d, nu, nv };
}

// ---- Lead, model and rotation ----
/** Lines over a shared x axis. series: [{ pts: [[x, y]], color, width, dash, name }] */
export function lines(series, { x, y = null, xLabel = "", yLabel = "", marks = [], h = 48, digits = 0 } = {}) {
  const ys = series.flatMap((q) => q.pts.map((p) => p[1])), lo = y?.[0] ?? Math.min(0, ...ys), hi = y?.[1] ?? nice(Math.max(...ys));
  return { h, draw: (s, w) => {
    const x0 = 12, x1 = w - 3, y0 = marks.length ? 6 : 2, y1 = h - 15, X = (v) => x0 + ((v - x[0]) / (x[1] - x[0])) * (x1 - x0), Y = (v) => y1 - ((v - lo) / (hi - lo)) * (y1 - y0);
    for (const v of ticksTo(hi - lo).map((t) => lo + t)) {
      s.line(x0, Y(v), x1, Y(v), GRID);
      s.text(num(v, digits), x0 - 1.6, Y(v) + 0.9, { size: 6.6, color: C.muted, align: "right" });
    }
    for (const [a, b, name, on] of marks) {
      s.rect(X(a), y0, X(b) - X(a), y1 - y0, { fill: on ? "#fde3da" : C.panel });
      s.text(name, X((a + b) / 2), y0 - 1.8, { size: 6.6, font: on ? "bold" : "sans", color: on ? C.ink : C.muted, align: "center" });
    }
    const n = Math.round((x[1] - x[0]) / (nice((x[1] - x[0]) / 6))), st = nice((x[1] - x[0]) / 6);
    for (let i = 0; i <= n; i++) {
      const v = Math.ceil(x[0] / st) * st + i * st;
      if (v <= x[1] + 1e-6) s.text(tidy(v), X(v), y1 + 3.8, { size: 6.6, color: C.muted, align: "center" });
    }
    s.line(x0, y1, x1, y1, { stroke: C.ink, width: 0.25 });
    for (const q of series) s.polyline(q.pts.filter((p) => p[0] >= x[0] && p[0] <= x[1]).map(([a, b]) => [X(a), Math.max(y0, Math.min(y1, Y(b)))]), { stroke: q.color, width: q.width || 0.6, dash: q.dash, join: "round", cap: "round" });
    s.text(xLabel, x0, y1 + 8, { size: 7, color: C.muted });
    if (yLabel) s.text(yLabel, x1, y1 + 8, { size: 7, color: C.muted, align: "right" });
    if (series.length > 1) legend(s, series.map((q) => [q.name, q.color, q.dash ? "dash" : "line"]), x0, y1 + 13);
  } };
}

/** The CT across the marker with the angle found, seen down the lead. 0° is up and +90° is to the right. */
export function dial(o, rotDeg, color) {
  let url = null;
  if (o?.sliceU8) {
    const n = o.sliceSize, c = document.createElement("canvas"), g = c.getContext("2d");
    c.width = c.height = n;
    const img = g.createImageData(n, n);
    for (let i = 0; i < n * n; i++) img.data.set([o.sliceU8[i], o.sliceU8[i], o.sliceU8[i], 255], 4 * i);
    g.putImageData(img, 0, 0);
    url = c.toDataURL("image/png");
  }
  return { aspect: 1, draw: (s, w) => {
    const c = w / 2, R = w * 0.36, a = (deg) => (deg * Math.PI) / 180, at = (deg, r) => [c + r * Math.sin(a(deg)), c - r * Math.cos(a(deg))];
    if (url) s.clip(c - R, c - R, 2 * R, 2 * R, () => s.image(url, c - R, c - R, 2 * R, 2 * R), R);
    else s.circle(c, c, R, { fill: C.panel });
    s.circle(c, c, R, { stroke: C.ink, width: 0.3 });
    for (let d = 0; d < 360; d += 30) s.line(...at(d, R), ...at(d, R + (d % 90 ? 1 : 1.8)), { stroke: C.ink, width: 0.25 });
    [[0, "0°"], [90, "90°"], [180, "180°"], [270, "−90°"]].forEach(([d, t]) => { const [x, y] = at(d, R + 4.6); s.text(t, x, y + 1, { size: 7, color: C.muted, align: "center" }); });
    if (o?.uncertaintyDeg) s.sector(c, c, 0, R, rotDeg - 90 - Math.min(180, o.uncertaintyDeg), rotDeg - 90 + Math.min(180, o.uncertaintyDeg), { fill: color, opacity: 0.28 });
    if (o?.polarProfile) {
      const n = o.polarProfile.length;
      s.polyline(Array.from(o.polarProfile, (v, i) => at((360 * i) / n, R * (0.3 + 0.6 * v))), { stroke: "#ffffff", width: 0.3, join: "round" }, true);
    }
    s.line(c, c, ...at(rotDeg, R * 0.98), { stroke: "#ffffff", width: 1.1 });
    s.line(c, c, ...at(rotDeg, R * 0.98), { stroke: color, width: 0.7 });
    ["a", "b", "c"].forEach((q, i) => {
      const d = rotDeg + [0, 120, -120][i];
      s.sector(c, c, R + 7.4, R + 9, d - 90 - 53, d - 90 + 53, { fill: i ? C.faint : color });
      const [x, y] = at(d, R + 11.4);
      s.text(q, x, y + 1, { size: 8, font: "bold", align: "center" });
    });
  } };
}

/** VTA through the lead: along the shaft and across the active contacts. */
export function vtaSection(lead, others = []) {
  const { spec, result: r, stim } = lead;
  const act = lead.contacts.filter((c) => c.active), yc = act.reduce((a, c) => a + spec.tipOffset + c.level * spec.spacing, 0) / act.length;
  const seg = act.filter((c) => c.seg >= 0), dirs = seg.map((c) => (c.seg * 2 * Math.PI) / 3);
  const m = [dirs.reduce((a, d) => a + Math.sin(d), 0), dirs.reduce((a, d) => a + Math.cos(d), 0)], ang = Math.hypot(...m) > 0.3 ? Math.atan2(m[0], m[1]) : 0;
  const u = [Math.sin(ang), 0, Math.cos(ang)], along = { center: [0, yc, 0], u, v: [0, 1, 0] }, across = { center: [0, yc, 0], u: [1, 0, 0], v: [0, 0, 1] };
  const P = r.mesh.positions;
  let reach = 2;
  for (let i = 0; i < P.length; i += 3) reach = Math.max(reach, Math.abs(P[i]), Math.abs(P[i + 1] - yc), Math.abs(P[i + 2]));
  reach = Math.ceil(reach + 1);
  const outside = (mesh, plane) => { // the outer line only; the surface also has small hollows along the shaft
    const all = cutMesh(mesh.positions, mesh.indices, plane).map((l) => [Math.max(...l.map((q) => q[0])) - Math.min(...l.map((q) => q[0])), l]);
    const most = Math.max(...all.map((q) => q[0]));
    return all.filter((q) => q[0] > 0.35 * most).map((q) => q[1]);
  };
  const panel = (plane, body) => ({ aspect: 1, draw: (s, w) => {
    const mm = w / (2 * reach), xy = (a, b) => [w / 2 + a * mm, w / 2 - b * mm];
    s.clip(0, 0, w, w, () => {
      s.rect(0, 0, w, w, { fill: C.panel });
      for (let g = -reach + 1; g < reach; g++) { const [x, y] = xy(g, g); s.line(x, 0, x, w, { stroke: C.paper, width: 0.25 }); s.line(0, y, w, y, { stroke: C.paper, width: 0.25 }); }
      for (const l of outside(r.mesh, plane)) {
        const pts = l.map(([a, b]) => xy(a, b));
        s.polyline(pts, { fill: lead.color, opacity: 0.22 }, true);
        s.polyline(pts, { stroke: lead.color, width: 0.6, join: "round" }, true);
      }
      for (const o of others) for (const l of outside(o.mesh, plane)) s.polyline(l.map(([a, b]) => xy(a, b)), { stroke: C.ink, width: 0.4, dash: [1, 0.7] }, true);
      body(s, mm, xy);
    }, 1.2);
    s.line(w - 2 - 2 * mm, w - 2.4, w - 2, w - 2.4, { stroke: C.ink, width: 0.5 });
    s.text("2 mm", w - 2, w - 3.7, { size: 7, align: "right" });
  } });
  const role = (c) => (stim.cathodes.includes(c.id) ? { fill: lead.color } : stim.anodes.includes(c.id) ? { fill: C.ink } : { fill: "#b9b9be" });
  return {
    along: panel(along, (s, mm, xy) => {
      const [x0] = xy(-spec.radius, 0), [x1] = xy(spec.radius, 0), y = (t) => xy(0, t - yc)[1];
      s.rect(x0, y(80), x1 - x0, y(0) - y(80), { fill: C.paper, stroke: C.muted, width: 0.2 }, spec.radius * mm);
      for (const lvl of new Set(lead.contacts.map((c) => c.level))) {
        const row = lead.contacts.filter((c) => c.level === lvl), t = spec.tipOffset + lvl * spec.spacing, y1 = y(t + spec.contactLen / 2), hh = spec.contactLen * mm;
        for (const side of [-1, 1]) {
          const c = row.length === 1 ? row[0] : row.reduce((a, b) => (Math.cos((b.seg * 2 * Math.PI) / 3 - ang) * side > Math.cos((a.seg * 2 * Math.PI) / 3 - ang) * side ? b : a));
          s.rect(side < 0 ? x0 : (x0 + x1) / 2, y1, (x1 - x0) / 2, hh, role(c));
        }
        s.text(`C${lvl}`, x0 - 1.6, y(t) + 0.9, { size: 7, color: C.text, align: "right", halo: C.panel, haloWidth: 0.5 });
      }
      s.text("Along the lead", 2, 4.4, { size: 7.4, font: "medium" });
    }),
    across: panel(across, (s, mm) => {
      const [cx, cy] = [reach * mm, reach * mm], R = spec.radius * mm, lvl = act[0].level, row = lead.contacts.filter((c) => c.level === lvl);
      s.circle(cx, cy, R, { fill: C.paper, stroke: C.muted, width: 0.2 });
      if (row.length === 1) s.circle(cx, cy, R, role(row[0]));
      else row.forEach((c) => s.sector(cx, cy, R * 0.55, R, c.seg * 120 - 90 - 53, c.seg * 120 - 90 + 53, role(c)));
      if (row.length > 1) row.forEach((c) => {
        const d = (c.seg * 2 * Math.PI) / 3;
        s.text("abc"[c.seg], cx + (R + 2.6) * Math.sin(d), cy - (R + 2.6) * Math.cos(d) + 1, { size: 7, align: "center", halo: C.panel, haloWidth: 0.5 });
      });
      s.text("Across the lead", 2, 4.4, { size: 7.4, font: "medium" });
    }),
  };
}

// ---- Connectome ----
/** Circle of regions; line width is the share of streamlines reached. */
export function connectomeCircle(conns, w) {
  return { h: w, draw: (s) => {
    const mid = w / 2, R = w * 0.345, at = (deg, r) => [mid + r * Math.sin((deg * Math.PI) / 180), mid - r * Math.cos((deg * Math.PI) / 180)];
    const on = new Set(conns.filter((c) => c.hits > 0).flatMap((c) => [c.a, c.b]));
    const chord = (c) => {
      const da = LAYOUT.nodes.get(c.a).deg, db = LAYOUT.nodes.get(c.b).deg, p = at(da, R - 1), q = at(db, R - 1);
      let sep = Math.abs(da - db);
      if (sep > 180) sep = 360 - sep;
      const pull = (1 - Math.min(1, sep / 70) * 0.85) * 0.8, m = [0, 1].map((i) => mid + ((p[i] + q[i]) / 2 - mid) * pull);
      return [["M", ...p], ["C", ...[0, 1].map((i) => p[i] + (2 / 3) * (m[i] - p[i])), ...[0, 1].map((i) => q[i] + (2 / 3) * (m[i] - q[i])), ...q]];
    };
    for (const c of conns) if (!c.hits && c.a !== c.b) s.path(chord(c), { stroke: C.line, width: 0.15 });
    for (const c of [...conns].sort((a, b) => a.hits / a.total - b.hits / b.total)) {
      if (c.hits && c.a !== c.b) s.path(chord(c), { stroke: c.color, width: 0.35 + (2.6 * c.hits) / c.total, opacity: 0.85, cap: "round" });
    }
    for (const [key, n] of LAYOUT.nodes) {
      const lit = on.has(key), right = n.deg > 0, d = nodeOf(key), [x, y] = at(n.deg, R + 4.2);
      s.sector(mid, mid, R + 0.4, R + 2.8, n.deg - n.half - 90, n.deg + n.half - 90, { fill: lit ? C.accent : "#cfcfd3" });
      const rot = right ? n.deg - 90 : n.deg + 90;
      s.text(d.label, x + (right ? -1 : 1) * Math.sin((rot * Math.PI) / 180) * 0.9, y + Math.cos((rot * Math.PI) / 180) * 0.9, { size: 6.8, font: lit ? "bold" : "sans", color: lit ? C.ink : C.muted, align: right ? "left" : "right", rotate: rot });
    }
    s.text("Left", 2, 5, { size: 8.4, font: "medium" });
    s.text("Right", w - 2, 5, { size: 8.4, font: "medium", align: "right" });
  } };
}

export { connectionName, nodeOf, sideOf };

/** Several panels side by side at the same height. */
export function row(panels, w, gap = 3) {
  panels = panels.filter(Boolean);
  if (!panels.length) return null;
  const free = w - gap * (panels.length - 1), h = free / panels.reduce((a, p) => a + p.aspect, 0);
  return { h, draw: (s) => {
    let x = 0;
    for (const p of panels) {
      s.at(x, 0, () => p.draw(s, p.aspect * h, h));
      x += p.aspect * h + gap;
    }
  } };
}

/** Panels in rows. */
export function grid(rows, w, gap = 3) {
  const laid = rows.map((r) => row(r, w, gap)).filter(Boolean);
  if (!laid.length) return null;
  return { h: laid.reduce((a, r) => a + r.h, 0) + gap * (laid.length - 1), draw: (s) => {
    let y = 0;
    for (const r of laid) { s.at(0, y, () => r.draw(s)); y += r.h + gap; }
  } };
}

/** A figure body with a legend under it. */
export function withKey(fig, items) {
  return fig && { h: fig.h + 6, draw: (s, w) => { fig.draw(s, w, fig.h); legend(s, items, 0, fig.h + 5.4); } };
}
