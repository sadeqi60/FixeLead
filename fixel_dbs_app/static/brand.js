// The FixelLead identity: mark, wordmark and colors.
//
// The mark is a capital phi, the letter the app uses for the lead's rotation angle. Its ring is the head seen from
// above and its stem is a DBS lead with separate contacts, entering at 16 degrees, the orange one stimulating.
// The wordmark uses the letter shapes of FixelLeadDisplay.ttf (tools/build_brand_font.py), with an orange contact
// as the dot of the i.
//
// Shapes are lists of absolute M/L/C/Z commands, so the screen, SVG files, canvas and PDF all draw the same thing.

export const BRAND = {
  name: "FixelLead",
  accent: "#FA4616",
  ink: "#171717",
  paper: "#ffffff",
  night: "#141415",
};

export const DISPLAY_FONT_URL = new URL("./brand/FixelLeadDisplay.ttf", import.meta.url).href;

const rad = (d) => (d * Math.PI) / 180;

/** Cubic segments for a circular arc from a0 to a1 degrees (y points down). Starts from the current point. */
export function arcTo(cx, cy, r, a0, a1) {
  const n = Math.max(1, Math.ceil(Math.abs(a1 - a0) / 60)), step = rad((a1 - a0) / n), k = (4 / 3) * Math.tan(step / 4) * r;
  const out = [];
  for (let i = 0; i < n; i++) {
    const s = rad(a0) + i * step, e = s + step;
    out.push(["C",
      cx + r * Math.cos(s) - k * Math.sin(s), cy + r * Math.sin(s) + k * Math.cos(s),
      cx + r * Math.cos(e) + k * Math.sin(e), cy + r * Math.sin(e) - k * Math.cos(e),
      cx + r * Math.cos(e), cy + r * Math.sin(e)]);
  }
  return out;
}

export function transform(cmds, { scale = 1, x = 0, y = 0, rotate = 0, cx = 0, cy = 0 } = {}) {
  const c = Math.cos(rad(rotate)), s = Math.sin(rad(rotate));
  return cmds.map(([op, ...p]) => {
    const q = [op];
    for (let i = 0; i < p.length; i += 2) {
      const dx = p[i] - cx, dy = p[i + 1] - cy;
      q.push((cx + dx * c - dy * s) * scale + x, (cy + dx * s + dy * c) * scale + y);
    }
    return q;
  });
}

const rect = (x0, y0, x1, y1) => [["M", x0, y0], ["L", x1, y0], ["L", x1, y1], ["L", x0, y1], ["Z"]];
const poly = (...pts) => [...pts.map((p, i) => [i ? "L" : "M", ...p]), ["Z"]];

function buildMark(small) {
  const c = 32, half = small ? 3.7 : 3.1, w = small ? 7.4 : 6.6, r = 18, gap = small ? 6.4 : 5.2;
  const ro = r + w / 2, ri = r - w / 2;
  const ao = (Math.asin(gap / ro) * 180) / Math.PI, ai = (Math.asin(gap / ri) * 180) / Math.PI;
  const at = (R, a) => [c + R * Math.cos(rad(a)), c + R * Math.sin(rad(a))];
  const side = (flip) => {
    const o = flip ? 180 : 0;
    return [
      ["M", ...at(ro, o - 90 + ao)], ...arcTo(c, c, ro, o - 90 + ao, o + 90 - ao),
      ["L", ...at(ri, o + 90 - ai)], ...arcTo(c, c, ri, o + 90 - ai, o - 90 + ai), ["Z"],
    ];
  };
  const parts = small
    ? [[2, 21], [24.5, 39.5, 1], [43, 62]]
    : [[1.5, 16.3], [18.7, 24.6], [27, 37, 1], [39.4, 45.3], [47.7, 62.5]];
  const shapes = [side(false), side(true)].map((cmds) => ({ cmds, role: "ink" }));
  for (const [a, b, hot] of parts) shapes.push({ cmds: rect(c - half, a, c + half, b), role: hot ? "accent" : "ink" });
  return shapes.map((s) => ({ ...s, cmds: transform(s.cmds, { rotate: 16, cx: c, cy: c }) }));
}

/** 64 x 64 box. The small drawing has fewer, thicker parts, for sizes under about 28 px. */
export const MARK = buildMark(false);
export const MARK_SMALL = buildMark(true);

/** Wordmark. Baseline at y = 0, cap height 148, letters above it have negative y. */
export const WORDMARK = (() => {
  const W = 17, h = W / 2, C = 148, X = 104, r = X / 2 - h, cy = -X / 2;
  const ring = (cx) => [
    ["M", cx + r + h, cy], ...arcTo(cx, cy, r + h, 0, 360), ["Z"],
    ["M", cx + r - h, cy], ...arcTo(cx, cy, r - h, 0, -360), ["Z"],
  ];
  const k = 21.5;
  const letters = [
    [[poly([0, 0], [0, -C], [82, -C], [82, -C + W], [W, -C + W], [W, -C / 2 - h - 2], [71, -C / 2 - h - 2], [71, -C / 2 + h - 2], [W, -C / 2 + h - 2], [W, 0])], 82, 17],
    [[rect(0, -X, W, 0), rect(0, -C, W, -C + W * 1.25)], W, 14],
    [[poly([0, -X], [k, -X], [46, cy - 15], [92 - k, -X], [92, -X], [58.5, cy], [92, 0], [92 - k, 0], [46, cy + 15], [k, 0], [0, 0], [33.5, cy])], 92, 11],
    [null, X, 18],
    [[rect(0, -C - 6, W, 0)], W, 25],
    [[poly([0, -C], [W, -C], [W, -W], [80, -W], [80, 0], [0, 0])], 80, 10],
    [null, X, 14],
    [[ring(h + r), rect(X - W, -X, X, 0)], X, 20],
    [[ring(h + r), rect(X - W, -C - 6, X, 0)], X, 0],
  ];
  // the e: an open ring and its bar
  const openRing = () => {
    const cx = h + r, at = (R, d) => [cx + R * Math.cos(rad(d)), cy + R * Math.sin(rad(d))], a = -322;
    return [["M", ...at(r + h, 0)], ...arcTo(cx, cy, r + h, 0, a), ["L", ...at(r - h, a)], ...arcTo(cx, cy, r - h, a, 0), ["Z"]];
  };
  const shapes = [];
  let x = 0;
  letters.forEach(([parts, w, gap], i) => {
    (parts || [openRing(), rect(h, cy - h, X, cy + h)]).forEach((cmds, j) =>
      shapes.push({ cmds: transform(cmds, { x }), role: i === 1 && j === 1 ? "accent" : "ink" }));
    x += w + gap;
  });
  return { shapes, width: x, cap: C, ascent: C + 6 };
})();

/** Mark and wordmark side by side. Returns shapes in a box of the given height, plus the width. */
export function lockup(height, small = false) {
  const k = height / 64, wk = (height * 0.5) / WORDMARK.cap, x = height * 0.93;
  return {
    shapes: [
      ...(small ? MARK_SMALL : MARK).map((s) => ({ role: s.role, cmds: transform(s.cmds, { scale: k }) })),
      ...WORDMARK.shapes.map((s) => ({ role: s.role, cmds: transform(s.cmds, { scale: wk, x, y: height * 0.75 }) })),
    ],
    width: x + WORDMARK.width * wk,
    height,
  };
}

const f = (v) => +v.toFixed(3);
export const pathData = (cmds) => cmds.map(([op, ...p]) => op + p.map(f).join(" ")).join("");

export function shapesToSVG(shapes, ink = "currentColor", accent = BRAND.accent) {
  return shapes.map((s) => `<path d="${pathData(s.cmds)}" fill="${s.role === "accent" ? accent : ink}"/>`).join("");
}

export function markSVG(size, { small = size < 28, cls = "", ink } = {}) {
  return `<svg class="${cls}" width="${size}" height="${size}" viewBox="0 0 64 64" aria-hidden="true">${shapesToSVG(small ? MARK_SMALL : MARK, ink)}</svg>`;
}

export function lockupSVG(height, { small = height < 28, cls = "", ink, label = true } = {}) {
  const l = lockup(height, small);
  return `<svg class="${cls}" width="${Math.ceil(l.width)}" height="${height}" viewBox="0 0 ${Math.ceil(l.width)} ${height}" ${label ? `role="img" aria-label="${BRAND.name}"` : 'aria-hidden="true"'}>${shapesToSVG(l.shapes, ink)}</svg>`;
}
