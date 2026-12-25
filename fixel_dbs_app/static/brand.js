// The FixelLead identity, the twin of FixelFellow (FixelMEG): same construction, same letters, same colors.
//
// FixelFellow's mark is two f's that share a recorded field as their crossbar. This one is f and l, bent on the same
// quarter circles. The crossbar is a DBS lead with separate contacts and a round tip: it crosses the f and passes
// behind the l, so that the l does not turn into a t.
// The wordmark uses the same outlines as FixelFellow, from Outfit (SIL Open Font License), semibold and light.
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

/** A stem that bends into a quarter circle with a flat arm: an f. (x, top) is the outer corner of the bend. */
function letterF(x, top, bottom, t, r, tip) {
  const R = r + t;
  return [
    ["M", x, bottom], ["L", x, top + R], ...arcTo(x + R, top + R, R, 180, 270), ["L", x + tip, top], ["L", x + tip, top + t],
    ["L", x + R, top + t], ...arcTo(x + R, top + R, r, 270, 180), ["L", x + t, bottom], ["Z"],
  ];
}

/** The same bend at the foot: an l. */
function letterL(x, top, bottom, t, r, tip) {
  return letterF(x, -bottom, -top, t, r, tip).map(([op, ...p]) => [op, ...p.map((v, i) => (i % 2 ? -v : v))]);
}

const LEAD = { x: 32, y: 35, angle: 20 };

function buildMark(small) {
  const t = small ? 8 : 7, h = small ? 3.9 : 3.2, gap = small ? 3 : 2.7, l = 34, a = rad(LEAD.angle), c = Math.cos(a), s = Math.sin(a);
  const at = (u, v) => [LEAD.x + u * c - v * s, LEAD.y + u * s + v * c];
  const upright = (x, v) => at((x - LEAD.x + v * s) / c, v); // where the edge v of the lead meets a vertical line
  const contact = (...pts) => ({ cmds: [...pts.map((p, i) => [i ? "L" : "M", ...p]), ["Z"]], role: "accent" });
  const start = -31, end = 30.5, cut = -10.6;
  const tip = arcTo(end - h, 0, h, -90, 90).map(([op, ...p]) => [op, ...at(p[0], p[1]), ...at(p[2], p[3]), ...at(p[4], p[5])]);
  return [
    { cmds: letterF(12.5, 9, 59, t, 5, 18.5), role: "ink" },
    { cmds: letterL(l, 4, 59, t, 6.5, 22), role: "ink" },
    ...(small ? [] : [contact(at(start, -h), at(cut, -h), at(cut, h), at(start, h))]),
    contact(at(small ? start : cut + gap, -h), upright(l - gap, -h), upright(l - gap, h), at(small ? start : cut + gap, h)),
    { cmds: [["M", ...upright(l + t + gap, h)], ["L", ...upright(l + t + gap, -h)], ["L", ...at(end - h, -h)], ...tip, ["Z"]], role: "accent" },
  ];
}

/** 64 x 64 box. The small drawing has fewer, thicker parts, for sizes under about 28 px. */
export const MARK = buildMark(false);
export const MARK_SMALL = buildMark(true);

const parse = (d) => [...d.matchAll(/([MLCZ])([^MLCZ]*)/g)].map(([, op, p]) => [op, ...p.trim().split(/\s+/).filter(Boolean).map(Number)]);

/** Wordmark, semibold and light. Baseline at y = 0, cap height 148, letters above it have negative y. */
export const WORDMARK = (() => {
  const stem = (x, top) => `M${x} 0L${x} ${top}L${x + 16.8} ${top}L${x + 16.8} 0Z`;
  const bowl = "M806.2 2.1C796.3 2.1 787.4 -0.2 779.5 -4.9C771.5 -9.6 765.2 -16 760.6 -24C755.9 -32.1 753.5 -41 753.5 -50.9C753.5 -60.8 755.9 -69.6 760.6 -77.5C765.2 -85.4 771.5 -91.7 779.5 -96.4C787.4 -101 796.3 -103.4 806.2 -103.4C816 -103.4 824.9 -101.1 832.9 -96.4C840.9 -91.8 847.2 -85.5 851.8 -77.6C856.5 -69.6 858.9 -60.8 858.9 -50.9C858.9 -41 856.5 -32 851.8 -24C847.2 -16 840.9 -9.6 832.9 -4.9C824.9 -0.2 816 2.1 806.2 2.1ZM806.2 -14C813 -14 819.1 -15.6 824.4 -18.8C829.8 -22 834 -26.4 837 -32C840 -37.6 841.6 -43.9 841.6 -51C841.6 -58 840 -64.2 836.9 -69.6C833.8 -75.1 829.7 -79.4 824.4 -82.5C819.1 -85.7 813 -87.3 806.2 -87.3C799.4 -87.3 793.4 -85.7 788 -82.5C782.6 -79.4 778.4 -75.1 775.4 -69.6C772.3 -64.2 770.8 -58 770.8 -50.9C770.8 -43.8 772.3 -37.5 775.4 -31.9C778.4 -26.3 782.6 -22 788 -18.8C793.4 -15.6 799.4 -14 806.2 -14Z";
  const letters = [
    ["M14.6 0L14.6 -147.9L45.4 -147.9L45.4 0ZM37.7 -59.3L37.7 -86.1L112 -86.1L112 -59.3ZM37.7 -121.1L37.7 -147.9L115.4 -147.9L115.4 -121.1Z"], // F
    ["M130.6 0L130.6 -101.7L160.4 -101.7L160.4 0Z"], // i
    ["M243.3 0L217.7 -40.3L211.5 -44.7L171.7 -101.7L206.8 -101.7L230.4 -64.5L236.5 -60.5L278.1 0ZM169.7 0L211.2 -58.6L228.3 -39L202.7 0ZM236.9 -44.9L219.7 -64.4L243.3 -101.7L276.2 -101.7Z"], // x
    ["M334 2.3C323.2 2.3 313.6 -0 305.1 -4.6C296.7 -9.1 290.1 -15.4 285.2 -23.5C280.4 -31.5 277.9 -40.7 277.9 -50.9C277.9 -61 280.3 -70.1 285.1 -78.1C289.8 -86 296.3 -92.4 304.5 -97C312.7 -101.6 321.8 -104 332 -104C341.9 -104 350.6 -101.8 358.2 -97.4C365.8 -93.1 371.8 -87 376.1 -79.4C380.5 -71.7 382.6 -63 382.6 -53.2C382.6 -51.3 382.5 -49.4 382.3 -47.5C382.1 -45.5 381.8 -43.3 381.2 -40.8L294.6 -40.6L294.6 -61.9L368 -62.1L355.5 -53.2C355.3 -59.1 354.3 -64.1 352.5 -68.1C350.7 -72 348.1 -75 344.7 -77.1C341.3 -79.2 337 -80.2 332 -80.2C326.8 -80.2 322.2 -79.1 318.4 -76.7C314.5 -74.3 311.5 -71 309.4 -66.7C307.3 -62.4 306.3 -57.2 306.3 -51.2C306.3 -45.1 307.4 -39.8 309.6 -35.4C311.9 -31 315.1 -27.6 319.2 -25.3C323.3 -22.9 328.2 -21.7 333.9 -21.7C339 -21.7 343.6 -22.6 347.7 -24.3C351.9 -26.1 355.5 -28.7 358.6 -32.2L375.5 -15.2C370.5 -9.5 364.4 -5.1 357.3 -2.2C350.2 0.8 342.4 2.3 334 2.3Z"], // e
    ["M395 0L395 -152.1L424.9 -152.1L424.9 0Z"], // l
    ["M454.1 0L454.1 -148.1L471.7 -148.1L471.7 -16.1L538 -16.1L538 0Z"], // L
    ["M610.6 2.1C600.5 2.1 591.4 -0.2 583.4 -4.7C575.3 -9.3 569 -15.6 564.3 -23.6C559.6 -31.6 557.3 -40.7 557.3 -50.7C557.3 -60.7 559.6 -69.6 564.1 -77.6C568.7 -85.5 575 -91.8 582.9 -96.4C590.8 -101.1 599.6 -103.4 609.4 -103.4C618.7 -103.4 626.9 -101.3 634 -97C641.1 -92.8 646.7 -87 650.8 -79.5C654.9 -72.1 656.9 -63.6 656.9 -54C656.9 -52.8 656.9 -51.3 656.7 -49.8C656.5 -48.2 656.3 -46.4 655.9 -44.4L569.1 -44.4L569.1 -58.5L646.8 -58.5L640.8 -53.2C640.9 -60.4 639.6 -66.5 637.1 -71.7C634.5 -76.8 630.9 -80.8 626.2 -83.7C621.4 -86.5 615.7 -87.9 609 -87.9C602 -87.9 595.8 -86.4 590.6 -83.3C585.3 -80.2 581.2 -76 578.3 -70.5C575.4 -65.1 573.9 -58.7 573.9 -51.3C573.9 -43.7 575.5 -37.1 578.5 -31.5C581.6 -25.8 585.9 -21.4 591.5 -18.3C597 -15.2 603.5 -13.6 610.9 -13.6C616.8 -13.6 622.2 -14.7 627.3 -16.8C632.3 -19 636.5 -22.1 640 -26.3L650.8 -15.4C646.1 -9.8 640.2 -5.4 633.2 -2.4C626.2 0.6 618.7 2.1 610.6 2.1Z", -11.3], // e
    [bowl, -96.7], [stem(748.4, -101.2)], // a: the bowl of an o and a stem
    [bowl, 30.8], [stem(875.9, -152.4)], // d
  ];
  return {
    shapes: [
      ...letters.map(([d, x = 0]) => ({ cmds: transform(parse(d), { x }), role: "ink" })),
      { cmds: parse("M145.5 -116.9C140.8 -116.9 136.9 -118.5 133.8 -121.7C130.7 -124.9 129.1 -128.9 129.1 -133.6C129.1 -138.3 130.7 -142.2 133.8 -145.4C136.9 -148.7 140.8 -150.3 145.5 -150.3C150.4 -150.3 154.3 -148.7 157.3 -145.4C160.4 -142.2 161.9 -138.3 161.9 -133.6C161.9 -128.9 160.4 -124.9 157.3 -121.7C154.3 -118.5 150.4 -116.9 145.5 -116.9Z"), role: "accent" }, // the dot of the i
    ],
    width: 892.7, cap: 148, ascent: 152.4,
  };
})();

/** Mark and wordmark side by side, spaced as in FixelFellow. Returns shapes in a box of the given height, plus the width. */
export function lockup(height, small = false) {
  const k = (height / 64) * 0.86, wk = (height * 0.5) / WORDMARK.cap, x = height * 0.98, y = height * 0.07;
  return {
    shapes: [
      ...(small ? MARK_SMALL : MARK).map((s) => ({ role: s.role, mark: true, cmds: transform(s.cmds, { scale: k, y }) })),
      ...WORDMARK.shapes.map((s) => ({ role: s.role, cmds: transform(s.cmds, { scale: wk, x, y: y + 59 * k }) })),
    ],
    width: x + WORDMARK.width * wk,
    height,
  };
}

const f = (v) => +v.toFixed(3);
export const pathData = (cmds) => cmds.map(([op, ...p]) => op + p.map(f).join(" ")).join("");

/** With `live`, a pulse runs along the contacts of the lead, at the pace of FixelFellow's moving trace. */
export function shapesToSVG(shapes, ink = "currentColor", accent = BRAND.accent, live = false) {
  let n = 0;
  return shapes.map((s) => {
    const pulse = live && s.mark && s.role === "accent"
      ? `<animate attributeName="fill" dur="2.8s" begin="${(0.25 * n++).toFixed(2)}s" repeatCount="indefinite" keyTimes="0;0.12;0.36;1" values="${accent};#ffb399;${accent};${accent}"/>` : "";
    return `<path d="${pathData(s.cmds)}" fill="${s.role === "accent" ? accent : ink}">${pulse}</path>`;
  }).join("");
}
const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

export function markSVG(size, { small = size < 28, cls = "", ink } = {}) {
  return `<svg class="${cls}" width="${size}" height="${size}" viewBox="0 0 64 64" aria-hidden="true">${shapesToSVG(small ? MARK_SMALL : MARK, ink)}</svg>`;
}

export function lockupSVG(height, { small = height < 28, cls = "", ink, label = true, live = false } = {}) {
  const l = lockup(height, small);
  return `<svg class="${cls}" width="${Math.ceil(l.width)}" height="${height}" viewBox="0 0 ${Math.ceil(l.width)} ${height}" ${label ? `role="img" aria-label="${BRAND.name}"` : 'aria-hidden="true"'}>${shapesToSVG(l.shapes, ink, BRAND.accent, live && !still())}</svg>`;
}

/** The browser tab icon: the mark on a dark tile, readable on light and dark tab bars. */
export function tileSVG(size = 64) {
  const k = 0.86, at = { scale: k, x: 32 - 32.5 * k, y: 32 - 31.5 * k };
  return `<svg class="" width="${size}" height="${size}" viewBox="0 0 64 64"><rect width="64" height="64" rx="15" fill="${BRAND.ink}"/>${shapesToSVG(MARK_SMALL.map((s) => ({ ...s, cmds: transform(s.cmds, at) })), BRAND.paper)}</svg>`;
}
