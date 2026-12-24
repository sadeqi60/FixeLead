// Fonts for reports. The TrueType files are read directly, so text is measured the same way for the screen, SVG
// files, images and the PDF, and each exported SVG can carry just the letters it uses.
import { DISPLAY_FONT_URL } from "./brand.js";

const CDN = "https://cdn.jsdelivr.net/npm/@expo-google-fonts/";
const SOURCES = {
  display: { url: DISPLAY_FONT_URL, family: "FixelLead Display", weight: 400 },
  sans: { url: `${CDN}ibm-plex-sans@0.4.1/400Regular/IBMPlexSans_400Regular.ttf`, family: "IBM Plex Sans", weight: 400 },
  medium: { url: `${CDN}ibm-plex-sans@0.4.1/500Medium/IBMPlexSans_500Medium.ttf`, family: "IBM Plex Sans", weight: 500 },
  bold: { url: `${CDN}ibm-plex-sans@0.4.1/600SemiBold/IBMPlexSans_600SemiBold.ttf`, family: "IBM Plex Sans", weight: 600 },
  mono: { url: `${CDN}ibm-plex-mono@0.4.2/400Regular/IBMPlexMono_400Regular.ttf`, family: "IBM Plex Mono", weight: 400 },
};

export const PT = 25.4 / 72; // mm per point

const b64 = (bytes) => {
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
};

class TTF {
  constructor(bytes) {
    this.bytes = bytes;
    const dv = (this.dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength));
    this.tables = {};
    for (let i = 0; i < dv.getUint16(4); i++) {
      const o = 12 + 16 * i;
      this.tables[String.fromCharCode(...bytes.subarray(o, o + 4))] = { off: dv.getUint32(o + 8), len: dv.getUint32(o + 12) };
    }
    const T = this.tables;
    if (!T.glyf || !T.cmap) throw new Error("Not a TrueType font");
    this.upm = dv.getUint16(T.head.off + 18);
    this.longLoca = dv.getInt16(T.head.off + 50) === 1;
    this.numGlyphs = dv.getUint16(T.maxp.off + 4);
    this.numH = dv.getUint16(T.hhea.off + 34);
    this.map = new Map();
    this.readCmap();
  }

  readCmap() {
    const { dv } = this, base = this.tables.cmap.off;
    let pick = 0, rank = -1;
    for (let i = 0; i < dv.getUint16(base + 2); i++) {
      const off = base + dv.getUint32(base + 8 + 8 * i), format = dv.getUint16(off);
      const r = format === 12 ? 2 : format === 4 ? 1 : -1;
      if (r > rank) { rank = r; pick = off; }
    }
    if (rank === 2) {
      for (let i = 0; i < dv.getUint32(pick + 12); i++) {
        const o = pick + 16 + 12 * i, s = dv.getUint32(o), e = dv.getUint32(o + 4), g = dv.getUint32(o + 8);
        for (let c = s; c <= e; c++) this.map.set(c, g + c - s);
      }
    } else if (rank === 1) {
      const n = dv.getUint16(pick + 6) / 2, end = pick + 14, start = end + 2 * n + 2, delta = start + 2 * n, range = delta + 2 * n;
      for (let i = 0; i < n; i++) {
        const s = dv.getUint16(start + 2 * i), e = dv.getUint16(end + 2 * i), d = dv.getUint16(delta + 2 * i), ro = dv.getUint16(range + 2 * i);
        for (let c = s; c <= e && c !== 0xffff; c++) {
          let g = ro ? dv.getUint16(range + 2 * i + ro + 2 * (c - s)) : c;
          if (g || !ro) g = (g + d) & 0xffff;
          if (g) this.map.set(c, g);
        }
      }
    }
  }

  advance(gid) {
    return this.dv.getUint16(this.tables.hmtx.off + 4 * Math.min(gid, this.numH - 1));
  }

  glyphRange(gid) {
    const o = this.tables.loca.off;
    return this.longLoca
      ? [this.dv.getUint32(o + 4 * gid), this.dv.getUint32(o + 4 * gid + 4)]
      : [2 * this.dv.getUint16(o + 2 * gid), 2 * this.dv.getUint16(o + 2 * gid + 2)];
  }

  /** The same font with every glyph outside `text` left empty and the layout tables dropped. */
  subset(text) {
    const { dv, bytes, tables: T } = this;
    const keep = new Set([0]), queue = [0];
    for (const ch of text) {
      const g = this.map.get(ch.codePointAt(0));
      if (g && !keep.has(g)) { keep.add(g); queue.push(g); }
    }
    while (queue.length) { // parts of composite glyphs
      const [a, b] = this.glyphRange(queue.pop());
      let o = T.glyf.off + a;
      if (b <= a || dv.getInt16(o) >= 0) continue;
      o += 10;
      for (let flags = 0x20; flags & 0x20;) {
        flags = dv.getUint16(o);
        const g = dv.getUint16(o + 2);
        if (!keep.has(g)) { keep.add(g); queue.push(g); }
        o += 4 + (flags & 1 ? 4 : 2) + (flags & 8 ? 2 : flags & 0x40 ? 4 : flags & 0x80 ? 8 : 0);
      }
    }
    const loca = new DataView(new ArrayBuffer(4 * (this.numGlyphs + 1))), chunks = [];
    let size = 0;
    for (let g = 0; g < this.numGlyphs; g++) {
      loca.setUint32(4 * g, size);
      if (!keep.has(g)) continue;
      const [a, b] = this.glyphRange(g);
      chunks.push([size, bytes.subarray(T.glyf.off + a, T.glyf.off + b)]);
      size += (b - a + 3) & ~3;
    }
    loca.setUint32(4 * this.numGlyphs, size);
    const glyf = new Uint8Array(Math.max(size, 4));
    chunks.forEach(([o, c]) => glyf.set(c, o));
    const part = (t) => bytes.slice(T[t].off, T[t].off + T[t].len);
    const head = part("head");
    new DataView(head.buffer).setInt16(50, 1);
    const post = new Uint8Array(32);
    new DataView(post.buffer).setUint32(0, 0x00030000);
    const out = {
      "OS/2": part("OS/2"), cmap: part("cmap"), glyf, head, hhea: part("hhea"), hmtx: part("hmtx"),
      loca: new Uint8Array(loca.buffer), maxp: part("maxp"), name: part("name"), post,
    };
    const names = Object.keys(out).sort(), n = names.length, pad = (v) => (v + 3) & ~3;
    let off = 12 + 16 * n;
    const file = new Uint8Array(off + names.reduce((s, t) => s + pad(out[t].length), 0)), fv = new DataView(file.buffer);
    fv.setUint32(0, 0x00010000);
    fv.setUint16(4, n);
    const p = 2 ** Math.floor(Math.log2(n));
    fv.setUint16(6, p * 16);
    fv.setUint16(8, Math.log2(p));
    fv.setUint16(10, (n - p) * 16);
    names.forEach((t, i) => {
      file.set(out[t], off);
      let sum = 0;
      for (let k = 0; k < out[t].length; k += 4) sum = (sum + fv.getUint32(off + k)) >>> 0;
      for (let k = 0; k < 4; k++) file[12 + 16 * i + k] = t.charCodeAt(k);
      fv.setUint32(16 + 16 * i, sum);
      fv.setUint32(20 + 16 * i, off);
      fv.setUint32(24 + 16 * i, out[t].length);
      off += pad(out[t].length);
    });
    return file;
  }
}

// Replacements for characters that a font does not have
const ASCII = {
  "φ": "phi", "Φ": "Phi", "θ": "theta", "σ": "sigma", "κ": "kappa", "Δ": "d", "Ω": "Ohm", "→": "->", "←": "<-", "↔": "<->",
  "≤": "<=", "≥": ">=", "≈": "~", "−": "-", "–": "-", "—": "-", "’": "'", "‘": "'", "“": '"', "”": '"', "…": "...",
  "′": "'", "″": '"', "∩": "and", "\u202f": " ", "\u2009": " ", "\u00a0": " ",
};

let loading = null;

/** Loads the report fonts once. `fonts.ok` is false when the text fonts could not be fetched. */
export function loadReportFonts() {
  loading ||= (async () => {
    const faces = {};
    await Promise.all(Object.entries(SOURCES).map(async ([key, src]) => {
      try {
        const resp = await fetch(src.url);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const bytes = new Uint8Array(await resp.arrayBuffer());
        const ttf = new TTF(bytes), screen = `FLR-${key}`;
        document.fonts.add(await new FontFace(screen, bytes).load());
        faces[key] = { ...src, key, screen, bytes, ttf };
      } catch (err) {
        console.warn(`[FixelLead] Report font ${src.family} is unavailable`, err);
      }
    }));
    const ok = ["sans", "medium", "bold", "mono"].every((k) => faces[k]);
    if (!ok) { // one plain look instead of a mix; the next report tries again
      loading = null;
      for (const k of Object.keys(faces)) delete faces[k];
    }
    const ctx = document.createElement("canvas").getContext("2d");
    const cache = new Map();
    const heavy = (key) => key === "bold" || key === "medium";
    return {
      ok, faces,
      /** The face used for a string: titles fall back when the display font lacks a character. */
      pick(key, str) {
        const d = faces.display;
        return key === "display" && !(d && [...str].every((c) => d.ttf.map.has(c.codePointAt(0)))) ? "medium" : key;
      },
      /** The string as it will be drawn, with missing characters replaced. */
      clean(key, str) {
        const has = faces[key] ? (c) => faces[key].ttf.map.has(c.codePointAt(0)) : (c) => c.codePointAt(0) < 256;
        return [...str].map((c) => (has(c) ? c : ASCII[c] ?? "?")).join("");
      },
      /** Width in mm at `size` points. */
      width(key, str, size) {
        const f = faces[key];
        if (f) {
          let w = 0;
          for (const ch of str) w += f.ttf.advance(f.ttf.map.get(ch.codePointAt(0)) || 0);
          return (w / f.ttf.upm) * size * PT;
        }
        const id = `${key}|${str}`;
        if (!cache.has(id)) {
          ctx.font = `${heavy(key) ? "bold " : ""}100px ${key === "mono" ? "Courier New" : "Helvetica, Arial"}`;
          cache.set(id, ctx.measureText(str).width / 100);
        }
        return cache.get(id) * size * PT;
      },
      css(key) {
        const f = faces[key];
        if (f) return { family: f.screen, weight: 400 };
        return { family: key === "mono" ? "Courier New, monospace" : "Helvetica, Arial, sans-serif", weight: heavy(key) ? 700 : 400 };
      },
      /** @font-face rules that hold only the characters in `used` (key -> Set of characters). */
      embed(used) {
        return Object.entries(used).filter(([k]) => faces[k]).map(([k, set]) =>
          `@font-face{font-family:"${faces[k].family}";font-weight:${faces[k].weight};src:url(data:font/ttf;base64,${b64(faces[k].ttf.subset([...set].join("")))}) format("truetype")}`).join("");
      },
      addToPDF(doc) {
        for (const [k, f] of Object.entries(faces)) {
          doc.addFileToVFS(`${k}.ttf`, (f.b64 ||= b64(f.bytes)));
          doc.addFont(`${k}.ttf`, `fl-${k}`, "normal", undefined, "Identity-H");
        }
      },
      pdfFont(doc, key) {
        if (faces[key]) doc.setFont(`fl-${key}`, "normal");
        else doc.setFont(key === "mono" ? "courier" : "helvetica", heavy(key) ? "bold" : "normal");
      },
    };
  })();
  return loading;
}
