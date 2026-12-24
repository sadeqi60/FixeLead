// A drawing in millimeters that can be shown or saved as SVG, canvas pixels or PDF. Reports and figures are drawn
// once on a Surface; the three writers below replay the same list, so every format matches.
import { BRAND, arcTo, pathData, transform } from "./brand.js";
import { PT } from "./report_fonts.js";

export class Surface {
  constructor(fonts, w, h) {
    Object.assign(this, { fonts, w, h, ops: [], ox: 0, oy: 0 });
  }

  /** Runs `fn` with the origin moved to (x, y). */
  at(x, y, fn) {
    const [px, py] = [this.ox, this.oy];
    this.ox += x;
    this.oy += y;
    fn(this);
    this.ox = px;
    this.oy = py;
    return this;
  }

  path(cmds, style) {
    this.ops.push({ t: "path", cmds: transform(cmds, { x: this.ox, y: this.oy }), ...style });
    return this;
  }

  rect(x, y, w, h, style, r = 0) {
    if (w < 0) { x += w; w = -w; }
    if (h < 0) { y += h; h = -h; }
    r = Math.min(r, w / 2, h / 2);
    if (!(r > 0)) return this.path([["M", x, y], ["L", x + w, y], ["L", x + w, y + h], ["L", x, y + h], ["Z"]], style);
    return this.path([
      ["M", x + r, y], ["L", x + w - r, y], ...arcTo(x + w - r, y + r, r, -90, 0),
      ["L", x + w, y + h - r], ...arcTo(x + w - r, y + h - r, r, 0, 90),
      ["L", x + r, y + h], ...arcTo(x + r, y + h - r, r, 90, 180),
      ["L", x, y + r], ...arcTo(x + r, y + r, r, 180, 270), ["Z"],
    ], style);
  }

  circle(x, y, r, style) {
    return this.path([["M", x + r, y], ...arcTo(x, y, r, 0, 360), ["Z"]], style);
  }

  /** Ring sector. Angles in degrees, clockwise from three o'clock. */
  sector(x, y, r0, r1, a0, a1, style) {
    const p = (r, a) => [x + r * Math.cos((a * Math.PI) / 180), y + r * Math.sin((a * Math.PI) / 180)];
    return this.path([["M", ...p(r1, a0)], ...arcTo(x, y, r1, a0, a1), ["L", ...p(r0, a1)], ...(r0 > 0 ? arcTo(x, y, r0, a1, a0) : []), ["Z"]], style);
  }

  line(x1, y1, x2, y2, style) {
    return this.path([["M", x1, y1], ["L", x2, y2]], style);
  }

  polyline(pts, style, close = false) {
    if (pts.length < 2) return this;
    return this.path([...pts.map((p, i) => [i ? "L" : "M", p[0], p[1]]), ...(close ? [["Z"]] : [])], style);
  }

  /** Brand shapes from brand.js. */
  shapes(list, x, y, scale, ink, accent = BRAND.accent) {
    for (const s of list) this.path(transform(s.cmds, { scale, x, y }), { fill: s.role === "accent" ? accent : ink });
    return this;
  }

  width(str, { size = 8, font = "sans" } = {}) {
    str = String(str);
    font = this.fonts.pick(font, str);
    return this.fonts.width(font, this.fonts.clean(font, str), size);
  }

  /** One line of text. `y` is the baseline and `size` is in points. */
  text(str, x, y, { size = 8, font = "sans", color = BRAND.ink, align = "left", rotate = 0, halo = null, haloWidth = 0.7 } = {}) {
    str = String(str ?? "");
    if (!str) return this;
    font = this.fonts.pick(font, str);
    str = this.fonts.clean(font, str);
    const w = this.fonts.width(font, str, size), k = align === "right" ? 1 : align === "center" ? 0.5 : 0, a = (rotate * Math.PI) / 180;
    this.ops.push({ t: "text", str, x: x + this.ox - k * w * Math.cos(a), y: y + this.oy - k * w * Math.sin(a), size, font, color, rotate, halo, haloWidth });
    return this;
  }

  /** Breaks text into lines that fit `max` mm. */
  wrap(str, max, style = {}) {
    const lines = [];
    for (const para of String(str ?? "").split("\n")) {
      let line = "";
      for (const word of para.split(" ")) {
        const next = line ? `${line} ${word}` : word;
        if (line && this.width(next, style) > max) { lines.push(line); line = word; } else line = next;
        while (this.width(line, style) > max && line.length > 1) { // a word longer than the line
          let n = line.length - 1;
          while (n > 1 && this.width(line.slice(0, n), style) > max) n--;
          lines.push(line.slice(0, n));
          line = line.slice(n);
        }
      }
      lines.push(line);
    }
    return lines;
  }

  image(url, x, y, w, h, { smooth = true } = {}) {
    if (url) this.ops.push({ t: "image", url, x: x + this.ox, y: y + this.oy, w, h, smooth });
    return this;
  }

  clip(x, y, w, h, fn, r = 0) {
    const s = new Surface(this.fonts, this.w, this.h);
    s.ox = this.ox;
    s.oy = this.oy;
    this.ops.push({ t: "clip", cmds: s.rect(x, y, w, h, {}, r).ops[0].cmds });
    fn(this);
    this.ops.push({ t: "unclip" });
    return this;
  }

  /** `target` is { url } or { to } with the id of a place inside the document. */
  link(x, y, w, h, target) {
    this.ops.push({ t: "link", x: x + this.ox, y: y + this.oy, w, h, ...target });
    return this;
  }
}

const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const f = (v) => +v.toFixed(3);
let clipId = 0;

/** `file: true` writes a standalone file with its own fonts; otherwise the page's fonts are used. */
export function toSVG(s, { file = false, title = "", background = null } = {}) {
  const used = {}, out = [];
  for (const o of s.ops) {
    if (o.t === "path") {
      const a = [`d="${pathData(o.cmds)}"`, `fill="${o.fill || "none"}"`];
      if (o.stroke) a.push(`stroke="${o.stroke}"`, `stroke-width="${f(o.width ?? 0.25)}"`);
      if (o.dash) a.push(`stroke-dasharray="${o.dash.join(" ")}"`);
      if (o.cap) a.push(`stroke-linecap="${o.cap}"`);
      if (o.join) a.push(`stroke-linejoin="${o.join}"`);
      if (o.opacity < 1) a.push(`opacity="${f(o.opacity)}"`);
      out.push(`<path ${a.join(" ")}/>`);
    } else if (o.t === "text") {
      const face = file && s.fonts.faces[o.font], css = s.fonts.css(o.font);
      used[o.font] ||= new Set([" "]);
      for (const c of o.str) used[o.font].add(c);
      const a = [
        `x="${f(o.x)}" y="${f(o.y)}" font-size="${f(o.size * PT)}" fill="${o.color}"`,
        face ? `font-family="'${face.family}', Helvetica, Arial, sans-serif" font-weight="${face.weight}"` : `style="font-family:${css.family};font-weight:${css.weight}"`, // a style wins over the app's own rules
      ];
      if (o.rotate) a.push(`transform="rotate(${f(o.rotate)} ${f(o.x)} ${f(o.y)})"`);
      if (o.halo) a.push(`stroke="${o.halo}" stroke-width="${o.haloWidth}" stroke-linejoin="round" paint-order="stroke"`);
      out.push(`<text ${a.join(" ")}>${esc(o.str)}</text>`);
    } else if (o.t === "image") {
      out.push(`<image href="${o.url}" x="${f(o.x)}" y="${f(o.y)}" width="${f(o.w)}" height="${f(o.h)}" preserveAspectRatio="none"${o.smooth ? "" : ' style="image-rendering:pixelated"'}/>`);
    } else if (o.t === "clip") {
      const id = `fl-clip-${++clipId}`;
      out.push(`<clipPath id="${id}"><path d="${pathData(o.cmds)}"/></clipPath><g clip-path="url(#${id})">`);
    } else if (o.t === "unclip") {
      out.push("</g>");
    } else if (o.t === "link" && o.url) {
      out.push(`<a href="${esc(o.url)}" target="_blank" rel="noopener"><rect x="${f(o.x)}" y="${f(o.y)}" width="${f(o.w)}" height="${f(o.h)}" fill="transparent"/></a>`);
    }
  }
  const [w, h] = [f(s.w), f(s.h)];
  return [
    `<svg xmlns="http://www.w3.org/2000/svg" ${file ? `width="${w}mm" height="${h}mm" ` : ""}viewBox="0 0 ${w} ${h}" style="font-kerning:none;font-variant-ligatures:none">`,
    title ? `<title>${esc(title)}</title>` : "",
    file && s.fonts.ok ? `<style>${s.fonts.embed(used)}</style>` : "",
    background ? `<rect width="${w}" height="${h}" fill="${background}"/>` : "",
    ...out, "</svg>",
  ].join("");
}

const loadImage = (url) => new Promise((res, rej) => {
  const i = new Image();
  i.onload = () => res(i);
  i.onerror = () => rej(new Error("A figure image could not be read"));
  i.src = url;
});

const trace = (g, cmds) => {
  g.beginPath();
  for (const [op, ...p] of cmds) {
    if (op === "M") g.moveTo(...p);
    else if (op === "L") g.lineTo(...p);
    else if (op === "C") g.bezierCurveTo(...p);
    else g.closePath();
  }
};

export async function toCanvas(s, dpi = 300, background = "#ffffff") {
  const c = document.createElement("canvas"), k = dpi / 25.4;
  c.width = Math.round(s.w * k);
  c.height = Math.round(s.h * k);
  const g = c.getContext("2d");
  g.scale(c.width / s.w, c.height / s.h);
  if (background) { g.fillStyle = background; g.fillRect(0, 0, s.w, s.h); }
  g.fontKerning = "none";
  for (const o of s.ops) {
    if (o.t === "path") {
      g.save();
      g.globalAlpha = o.opacity ?? 1;
      trace(g, o.cmds);
      if (o.fill) { g.fillStyle = o.fill; g.fill(); }
      if (o.stroke) {
        g.strokeStyle = o.stroke;
        g.lineWidth = o.width ?? 0.25;
        g.setLineDash(o.dash || []);
        g.lineCap = o.cap || "butt";
        g.lineJoin = o.join || "miter";
        g.stroke();
      }
      g.restore();
    } else if (o.t === "text") {
      const css = s.fonts.css(o.font), big = 40, k2 = (o.size * PT) / big; // browsers round tiny font sizes, so draw scaled
      g.save();
      g.translate(o.x, o.y);
      g.rotate((o.rotate * Math.PI) / 180);
      g.scale(k2, k2);
      g.font = `${css.weight} ${big}px ${css.family}`;
      if (o.halo) { g.strokeStyle = o.halo; g.lineWidth = o.haloWidth / k2; g.lineJoin = "round"; g.strokeText(o.str, 0, 0); }
      g.fillStyle = o.color;
      g.fillText(o.str, 0, 0);
      g.restore();
    } else if (o.t === "image") {
      g.imageSmoothingEnabled = o.smooth;
      g.imageSmoothingQuality = "high";
      g.drawImage(await loadImage(o.url), o.x, o.y, o.w, o.h);
    } else if (o.t === "clip") {
      g.save();
      trace(g, o.cmds);
      g.clip();
    } else if (o.t === "unclip") {
      g.restore();
    }
  }
  return c;
}

const rgb = (c) => {
  const n = parseInt(c.slice(1), 16);
  return c.length === 4 ? [((n >> 8) & 15) * 17, ((n >> 4) & 15) * 17, (n & 15) * 17] : [n >> 16, (n >> 8) & 255, n & 255];
};
const CAP = { butt: 0, round: 1, square: 2 }, JOIN = { miter: 0, round: 1, bevel: 2 };

/** Draws the surface on the current page of a jsPDF document (units mm). `pageOf` resolves links inside the file. */
export function toPDF(s, doc, pageOf = null) {
  const outline = (cmds) => {
    for (const [op, ...p] of cmds) {
      if (op === "M") doc.moveTo(...p);
      else if (op === "L") doc.lineTo(...p);
      else if (op === "C") doc.curveTo(...p);
      else doc.close();
    }
  };
  const alpha = (v) => doc.setGState(new doc.GState({ opacity: v, "stroke-opacity": v }));
  for (const o of s.ops) {
    if (o.t === "path") {
      if (!o.fill && !o.stroke) continue;
      const a = o.opacity ?? 1;
      if (a < 1) alpha(a);
      if (o.fill) doc.setFillColor(...rgb(o.fill));
      if (o.stroke) {
        doc.setDrawColor(...rgb(o.stroke));
        doc.setLineWidth(o.width ?? 0.25);
        doc.setLineCap(CAP[o.cap] ?? 0);
        doc.setLineJoin(JOIN[o.join] ?? 0);
        doc.setLineDashPattern(o.dash || [], 0);
      }
      outline(o.cmds);
      if (o.fill && o.stroke) doc.fillStroke();
      else if (o.fill) doc.fill();
      else doc.stroke();
      if (a < 1) alpha(1);
    } else if (o.t === "text") {
      s.fonts.pdfFont(doc, o.font);
      doc.setFontSize(o.size);
      if (o.halo) {
        doc.setDrawColor(...rgb(o.halo));
        doc.setLineWidth(o.haloWidth);
        doc.setLineJoin(1);
        doc.setLineDashPattern([], 0);
        doc.setTextColor(...rgb(o.halo));
        doc.text(o.str, o.x, o.y, { angle: -o.rotate, renderingMode: "fillThenStroke" });
      }
      doc.setTextColor(...rgb(o.color));
      doc.text(o.str, o.x, o.y, { angle: -o.rotate, renderingMode: "fill" });
    } else if (o.t === "image") {
      doc.addImage(o.url, o.url.startsWith("data:image/png") ? "PNG" : "JPEG", o.x, o.y, o.w, o.h, undefined, "FAST");
    } else if (o.t === "clip") {
      doc.saveGraphicsState();
      outline(o.cmds);
      doc.clip();
      doc.discardPath();
    } else if (o.t === "unclip") {
      doc.restoreGraphicsState();
    } else if (o.t === "link") {
      if (o.url) doc.link(o.x, o.y, o.w, o.h, { url: o.url });
      else if (pageOf?.(o.to)) doc.link(o.x, o.y, o.w, o.h, { pageNumber: pageOf(o.to) });
    }
  }
}
