"""Builds the FixelLead display typeface from line skeletons.

Every letter is one stroke width bent around one ring. Report titles use it, here and in FixelFellow; the wordmark of
the logo is drawn separately, in static/brand.js. Output: fixel_dbs_app/static/brand/FixelLeadDisplay.ttf. Needs only fontTools.

A glyph is a list of closed contours. Contours may overlap: outer ones all run the same way and holes run the other
way, which the nonzero fill rule of TrueType resolves.
"""
import math
import os

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixel_dbs_app", "static", "brand", "FixelLeadDisplay.ttf")
W, C, X, ASC, DESC = 17.0, 148.0, 104.0, 154.0, -44.0
H = W / 2
T, B, XT = C - H, H, X - H      # stroke centers at cap height, baseline and x-height
R = X / 2 - H                    # bowl radius of the lower case
UPM, K = 1000, 700 / C


def arc(cx, cy, rx, ry, a0, a1):
    n = max(6, int(abs(a1 - a0) / 3))
    return [(cx + rx * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cy + ry * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def side(pts, d, closed=False):
    """The polyline moved sideways by d, with mitred corners."""
    p = [q for i, q in enumerate(pts) if i == 0 or math.dist(q, pts[i - 1]) > 1e-6]
    if closed and math.dist(p[0], p[-1]) < 1e-6:
        p.pop()
    n, out = len(p), []
    for i in range(n):
        dirs = [(p[k % n], p[(k + 1) % n]) for k in (i - 1, i) if closed or 0 <= k < n - 1]
        dirs = [((b[0] - a[0]) / math.dist(a, b), (b[1] - a[1]) / math.dist(a, b)) for a, b in dirs]
        nx, ny = sum(-v[1] for v in dirs), sum(v[0] for v in dirs)
        k = 1 if len(dirs) == 1 else 2 / (nx * nx + ny * ny)
        out.append((p[i][0] + nx * k * d, p[i][1] + ny * k * d))
    return out


def area(c):
    return sum(c[i - 1][0] * c[i][1] - c[i][0] * c[i - 1][1] for i in range(len(c))) / 2


def turn(c, sign):
    return c if area(c) * sign > 0 else c[::-1]


def S(*pts):
    """A stroke with square ends."""
    return [turn(side(pts, H) + side(pts, -H)[::-1], -1)]


def outline(pts):
    a, b = side(pts, H, True), side(pts, -H, True)
    if abs(area(a)) < abs(area(b)):
        a, b = b, a
    return [turn(a, -1), turn(b, 1)]


def ring(cx, cy, rx, ry):
    return outline(arc(cx, cy, rx, ry, 0, 360))


def box(x0, y0, x1, y1):
    return [[(x0, y0), (x0, y1), (x1, y1), (x1, y0)]]


def clip(shape, x0, y0, x1, y1):
    """Cuts each contour to a box."""
    res = []
    for c in shape:
        for axis, lim, sgn in ((0, x0, 1), (0, x1, -1), (1, y0, 1), (1, y1, -1)):
            out = []
            for i in range(len(c)):
                a, b = c[i - 1], c[i]
                da, db = (a[axis] - lim) * sgn, (b[axis] - lim) * sgn
                if (da < 0) != (db < 0):
                    t = da / (da - db)
                    out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
                if db >= 0:
                    out.append(b)
            c = out
        res.append(c)
    return res


def dia(lo, hi, *pts):
    """A diagonal whose ends are cut level at `lo` and `hi`."""
    p = [list(q) for q in pts]
    for a, b in ((0, 1), (-1, -2)):
        dx, dy = p[a][0] - p[b][0], p[a][1] - p[b][1]
        n = math.hypot(dx, dy)
        p[a] = [p[a][0] + dx / n * 30, p[a][1] + dy / n * 30]
    return clip(S(*p), -500, lo, 900, hi)


def dot(x, y, h=W * 1.25):
    return box(x - H, y, x + H, y + h)


E = B + 2 * R                    # right side of a bowl


def bowl(x=B + R):
    return ring(x, X / 2, R, R)


def s_curve(x, top, mid, bot, r1, r2, a):
    return S(*arc(x, (top + mid) / 2, r1, (top - mid) / 2, a, 270)[:-1], *arc(x, (mid + bot) / 2, r2, (mid - bot) / 2, 90, -180 + a - 8))


def arch(x0, r=36.5):
    return S((x0, XT - r), *arc(x0 + r, XT - r, r, r, 180, 0), (x0 + 2 * r, 0))


# letter: (side shapes for spacing: s straight, r round, d diagonal; outline parts)
G = {
    "A": ("dd", [dia(0, C, (H, 0), (64, C + 4), (128 - H, 0)), S((30, 42), (98, 42))]),
    "B": ("sr", [outline([(H, 77), (H, T), (46, T), *arc(46, 108.2, 34, T - 108.2, 90, -90)]), outline([(H, B), (H, 77), (50, 77), *arc(50, 42.75, 38, 34.25, 90, -90)])]),
    "C": ("rr", [S(*arc(74, 74, 65.5, 65.5, 46, 314))]),
    "D": ("sr", [outline([(H, B), (H, T), (54, T), *arc(54, 74, 65.5, 65.5, 90, -90)])]),
    "E": ("ss", [S((82, T), (H, T), (H, B), (82, B)), S((H, 74), (72, 74))]),
    "F": ("ss", [S((82, T), (H, T), (H, 0)), S((H, 70), (70, 70))]),
    "G": ("rr", [S(*arc(74, 74, 65.5, 65.5, 46, 360), (78, 74))]),
    "H": ("ss", [S((H, 0), (H, C)), S((108, 0), (108, C)), S((H, 74), (108, 74))]),
    "I": ("ss", [S((H, 0), (H, C))]),
    "J": ("rs", [S((74, C), (74, 41.5), *arc(41, 41.5, 33, 33, 0, -160))]),
    "K": ("sd", [S((H, 0), (H, C)), clip(dia(0, C, (14, 52), (92, C)), H, 0, 300, C), dia(0, 84, (42, 84), (98, 0))]),
    "L": ("ss", [S((H, C), (H, B), (80, B))]),
    "M": ("ss", [S((H, 0), (H, C)), S((133, 0), (133, C)), clip(dia(18, C, (H, C), (70.75, 34), (133, C)), 0, 0, 141.5, C)]),
    "N": ("ss", [S((H, 0), (H, C)), S((112, 0), (112, C)), clip(dia(0, C, (H + 2, C), (110, 0)), 0, 0, 120.5, C)]),
    "O": ("rr", [ring(74, 74, 65.5, 65.5)]),
    "P": ("sr", [S((H, 0), (H, 60)), outline([(H, 62.5), (H, T), (48, T), *arc(48, 101, 38.5, 38.5, 90, -90)])]),
    "Q": ("rr", [ring(74, 74, 65.5, 65.5), S((88, 60), (138, 4))]),
    "R": ("sr", [S((H, 0), (H, 60)), outline([(H, 62.5), (H, T), (48, T), *arc(48, 101, 38.5, 38.5, 90, -90)]), dia(0, 66, (44, 66), (86, 0))]),
    "S": ("rr", [s_curve(47, T, 77, B, 35, 38.5, 32)]),
    "T": ("dd", [S((0, T), (104, T)), S((52, T), (52, 0))]),
    "U": ("ss", [S((H, C), (H, 55), *arc(55, 55, 46.5, 46.5, 180, 360), (101.5, C))]),
    "V": ("dd", [dia(0, C, (H, C), (61, -4), (122 - H, C))]),
    "W": ("dd", [dia(0, C, (H, C), (48, -4), (90, C - 2), (132, -4), (180 - H, C))]),
    "X": ("dd", [dia(0, C, (H + 2, 0), (110, C)), dia(0, C, (H + 2, C), (110, 0))]),
    "Y": ("dd", [dia(60, C, (H, C), (60, 66), (120 - H, C)), S((60, 72), (60, 0))]),
    "Z": ("dd", [S((4, T), (100, T)), S((2, B), (100, B)), clip(dia(0, C, (12, 6), (90, C - 6)), 0, 0, 100, C)]),
    "a": ("rs", [bowl(), S((E, X), (E, 0))]),
    "b": ("sr", [bowl(), S((H, ASC), (H, 0))]),
    "c": ("rr", [S(*arc(B + R, X / 2, R, R, 46, 314))]),
    "d": ("rs", [bowl(), S((E, ASC), (E, 0))]),
    "e": ("rr", [S((H, X / 2), (E, X / 2)), S(*arc(B + R, X / 2, R, R, 0, 322))]),
    "f": ("dd", [S((58, ASC - H), (50, ASC - H), *arc(50, ASC - H - 26, 26, 26, 90, 180), (24, 0)), S((0, XT), (54, XT))]),
    "g": ("rs", [bowl(), S((E, X), (E, -3), *arc(E - 41, -3, 41, 41, 0, -140))]),
    "h": ("ss", [S((H, ASC), (H, 0)), arch(H)]),
    "i": ("ss", [S((H, X), (H, 0)), dot(H, C - W * 1.25)]),
    "j": ("ds", [S((24, X), (24, -18), *arc(2, -18, 22, 22, 0, -90), (-8, -40)), dot(24, C - W * 1.25)]),
    "k": ("sd", [S((H, 0), (H, ASC)), clip(dia(0, X, (14, 34), (78, X)), H, 0, 300, X), dia(0, 62, (36, 62), (82, 0))]),
    "l": ("ss", [S((H, ASC), (H, 0))]),
    "m": ("ss", [S((H, X), (H, 0)), arch(H, 31), arch(H + 62, 31)]),
    "n": ("ss", [S((H, X), (H, 0)), arch(H)]),
    "o": ("rr", [bowl()]),
    "p": ("sr", [bowl(), S((H, X), (H, DESC))]),
    "q": ("rs", [bowl(), S((E, X), (E, DESC))]),
    "r": ("sd", [S((H, X), (H, 0)), S((H, XT - 34), *arc(H + 36, XT - 34, 36, 34, 180, 82))]),
    "s": ("rr", [s_curve(36, XT, 54, B, 24.5, 27.5, 28)]),
    "t": ("dd", [S((24, 136), (24, 32), *arc(48, 32, 24, 23.5, 180, 270), (58, 8.5)), S((0, XT), (56, XT))]),
    "u": ("ss", [S((H, X), (H, 45), *arc(H + 36.5, 45, 36.5, 36.5, 180, 360)), S((H + 73, X), (H + 73, 0))]),
    "v": ("dd", [dia(0, X, (H, X), (47, -4), (94 - H, X))]),
    "w": ("dd", [dia(0, X, (H, X), (40, -4), (74, X - 2), (108, -4), (148 - H, X))]),
    "x": ("dd", [dia(0, X, (H + 2, 0), (81.5, X)), dia(0, X, (H + 2, X), (81.5, 0))]),
    "y": ("dd", [dia(0, X, (H, X), (47, 0)), dia(DESC, X, (22, DESC), (86, X))]),
    "z": ("dd", [S((4, XT), (78, XT)), S((2, B), (78, B)), clip(dia(0, X, (12, 6), (68, X - 6)), 0, 0, 78, X)]),
    "0": ("rr", [ring(50, 74, 41.5, 65.5)]),
    "1": ("dd", [S((44, 0), (44, C)), clip(dia(100, C, (14, 108), (44, T)), 0, 0, 44, C)]),
    "2": ("rr", [S(*arc(47, 101, 38, 38.5, 165, -38), (14, B), (90, B))]),
    "3": ("rr", [S(*arc(44, 108.2, 34, 31.3, 150, -90), (34, 77)), S((34, 77), *arc(46, 42.75, 38.5, 34.25, 90, -152))]),
    "4": ("dd", [S((76, 0), (76, C)), S((6, 38), (102, 38)), clip(dia(30, C, (9, 34), (72, C)), 0, 29.5, 76, C)]),
    "5": ("rr", [S((82, T), (20, T), (15, 80)), S(*arc(44, 50.5, 42, 42, 133, -148))]),
    "6": ("rr", [ring(50, 50, 41.5, 41.5), clip(S((15, 73), (66, 160)), -99, 0, 900, C)]),
    "7": ("dd", [S((2, T), (88, T)), clip(dia(0, C, (24, 0), (86, C)), 0, 0, 90, C)]),
    "8": ("rr", [ring(47, 109, 32, 30.5), ring(47, 43.5, 38.5, 35)]),
    "9": ("rr", [ring(50, 98, 41.5, 41.5), clip(S((85, 75), (34, -12)), -99, 0, 900, C)]),
    ".": ("ss", [box(0, 0, W, W)]),
    ",": ("ss", [[[(0, W), (W, W), (W, 0), (5, -18), (-6, -18), (0, 0)]]]),
    ":": ("ss", [box(0, 0, W, W), box(0, X - W, W, X)]),
    "-": ("rr", [S((0, 52), (46, 52))]),
    "–": ("rr", [S((0, 52), (76, 52))]),
    "·": ("rr", [box(0, 50, W, 50 + W)]),
    "/": ("dd", [dia(-10, ASC, (4, -10), (62, ASC))]),
    "'": ("ss", [box(0, 104, W, C)]),
    "’": ("ss", [box(0, 104, W, C)]),
    "(": ("rd", [S(*arc(78, 60, 70, 110, 118, 242))]),
    ")": ("dr", [S(*arc(0, 60, 70, 110, 62, -62))]),
    "+": ("rr", [S((0, 66), (84, 66)), S((42, 24), (42, 108))]),
    "−": ("rr", [S((0, 66), (84, 66))]),
    "=": ("rr", [S((0, 48), (80, 48)), S((0, 84), (80, 84))]),
    "°": ("rr", [ring(26, 122, 17.5, 17.5)]),
    "%": ("rr", [ring(32, 112, 23.5, 27.5), ring(112, 36, 23.5, 27.5), dia(0, C, (32, 0), (112, C))]),
    "&": ("rd", [S((112, 0), (30, 102), *arc(48, 114, 23, 25.5, 205, -40), (22, 66), *arc(44, 42, 35.5, 33.5, 140, 330), (102, 66))]),
    "Φ": ("rr", [ring(74, 74, 65.5, 48), S((74, -12), (74, 160))]),
    "φ": ("rr", [bowl(), S((B + R, DESC), (B + R, 140))]),
}
SIDE = {"s": 13.5, "r": 8.0, "d": 3.5}


def main():
    names, cmap, glyphs, metrics = [".notdef", "space"], {32: "space", 160: "space"}, {}, {}
    glyphs[".notdef"] = TTGlyphPen(None).glyph()
    glyphs["space"] = TTGlyphPen(None).glyph()
    metrics[".notdef"] = (500, 0)
    metrics["space"] = (round(46 * K), 0)
    for ch, (sides, parts) in G.items():
        name = f"uni{ord(ch):04X}"
        shape = [c for part in parts for c in part]
        x0, x1 = min(p[0] for c in shape for p in c), max(p[0] for c in shape for p in c)
        lsb, rsb = SIDE[sides[0]], SIDE[sides[1]]
        pen = TTGlyphPen(None)
        for c in shape:
            pts = [(round((x - x0 + lsb) * K), round(y * K)) for x, y in c]
            pts = [p for i, p in enumerate(pts) if p != pts[i - 1]]
            pen.moveTo(pts[0])
            for p in pts[1:]:
                pen.lineTo(p)
            pen.closePath()
        names.append(name)
        cmap[ord(ch)] = name
        glyphs[name] = pen.glyph()
        metrics[name] = (round((x1 - x0 + lsb + rsb) * K), round(lsb * K))
    fb = FontBuilder(UPM, isTTF=True)
    fb.setupGlyphOrder(names)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=900, descent=-250)
    fb.setupNameTable({"familyName": "FixelLead Display", "styleName": "Regular", "uniqueFontIdentifier": "FixelLeadDisplay-1", "fullName": "FixelLead Display", "psName": "FixelLeadDisplay", "version": "Version 1.000"})
    fb.setupOS2(sTypoAscender=900, sTypoDescender=-250, usWinAscent=950, usWinDescent=300, sCapHeight=700, sxHeight=round(X * K), usWeightClass=500)
    fb.setupPost()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fb.save(OUT)
    print(OUT, os.path.getsize(OUT), "bytes,", len(G), "glyphs")


if __name__ == "__main__":
    main()
