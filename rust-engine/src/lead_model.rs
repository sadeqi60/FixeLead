//! Which lead is it? Reads the lead model from a post-operative CT.
//!
//! The metal seen along the lead is a bar code: contact length and pitch, the gap up to the orientation marker, and
//! whether there is one marker, two, or none. The measured profile is compared with the published layout of every
//! model, blurred by the scan, and each model gets a probability.

use crate::leads::Mapping;
use crate::orientation::map_mni_to_ct_world;
use crate::volume::Volume;

/// Layout along the lead in mm, 0 at the lower edge of the lowest contact.
pub struct Layout {
    pub name: &'static str,
    levels: usize,
    pitch: f64,
    /// Bit per level that is split into three segments.
    segmented: u32,
    /// Length of the lowest contact when it differs from the usual 1.5 mm.
    tip_len: f64,
    /// Lower and upper edge of each orientation marker.
    markers: &'static [(f64, f64)],
}

const fn ring(name: &'static str, levels: usize, pitch: f64, tip_len: f64) -> Layout {
    Layout { name, levels, pitch, segmented: 0, tip_len, markers: &[] }
}

const fn directed(name: &'static str, levels: usize, pitch: f64, segmented: u32, markers: &'static [(f64, f64)]) -> Layout {
    Layout { name, levels, pitch, segmented, tip_len: 1.5, markers }
}

/// The order is the interface to JavaScript.
pub const LAYOUTS: [Layout; 12] = [
    directed("Medtronic SenSight B33005", 4, 2.0, 0b0110, &[(10.75, 13.05), (13.75, 16.05)]),
    directed("Medtronic SenSight B33015", 4, 3.0, 0b0110, &[(13.75, 16.05), (16.75, 19.05)]),
    directed("Boston Vercise Cartesia", 4, 2.0, 0b0110, &[(9.5, 12.5)]),
    directed("Boston Vercise Cartesia X", 6, 2.0, 0b011111, &[(13.4, 16.4)]),
    directed("Boston Vercise Cartesia HX", 8, 2.0, 0b1111, &[(17.4, 20.4)]),
    directed("Abbott Infinity 6172", 4, 2.0, 0b0110, &[(9.0, 10.5)]),
    directed("Abbott Infinity 6173", 4, 3.0, 0b0110, &[(12.0, 13.5)]),
    ring("Boston Vercise", 8, 2.0, 1.5),
    ring("Medtronic 3389", 4, 2.0, 1.5),
    ring("Medtronic 3387", 4, 3.0, 1.5),
    ring("Abbott ActiveTip 6146-6149", 4, 2.0, 3.0),
    ring("Abbott ActiveTip 6142-6145", 4, 3.0, 3.0),
];

impl Layout {
    fn contact(&self, i: usize) -> (f64, f64) {
        let lo = if i == 0 { 0.0 } else { i as f64 * self.pitch + self.tip_len - 1.5 };
        (lo, if i == 0 { self.tip_len } else { lo + 1.5 })
    }

    /// Upper edge of the highest contact.
    pub fn top(&self) -> f64 {
        self.contact(self.levels - 1).1
    }

    pub fn markers(&self) -> &'static [(f64, f64)] {
        self.markers
    }

    pub fn pitch(&self) -> f64 {
        self.pitch
    }

    /// Whether each contact is split into segments, from the lowest up.
    pub fn split_levels(&self) -> Vec<bool> {
        (0..self.levels).map(|i| self.segmented >> i & 1 == 1).collect()
    }
}

pub struct ModelMatch {
    /// Probability per layout, summing to 1.
    pub prob: [f64; LAYOUTS.len()],
    pub best: usize,
    /// Share of the profile the best layout explains.
    pub r2: f64,
    /// Where the lowest contact starts, measured from the given tip.
    pub shift_mm: f64,
    /// The same for every layout.
    pub shifts: [f64; LAYOUTS.len()],
    /// Contact pitch measured without assuming a model; 0 when the contacts cannot be told apart.
    pub pitch_mm: f64,
    /// The scan cuts off bright metal, so contacts and markers are harder to see.
    pub clipped: bool,
    /// Position, measured and fitted brightness, for display.
    pub profile: Vec<[f64; 3]>,
}

const STEP: f64 = 0.25;
const LO: f64 = -4.0;
const N: usize = 121; // up to 26 mm above the tip
const NC: usize = 7; // background, wire, wire slope, two mixtures of contacts, two of markers
const MARKER_MIN: f64 = 0.07;
/// Independent readings per millimetre of lead, set so that the stated probability matches the benchmark.
const READINGS_PER_MM: f64 = 0.5;

/// Brightness across the lead at each position, following its bend.
struct Measured {
    y: Vec<f64>,
    top: f64,
    /// Samples at the very top of the scale, as left by a scan that cuts off bright metal.
    flat: usize,
}

fn measure(ct: &Volume, map: &Mapping, tip: [f64; 3], dir: [f64; 3]) -> Option<Measured> {
    let at = |s: f64| map_mni_to_ct_world(map.matrix, map.warp, map.nudge, tip[0] + s * dir[0], tip[1] + s * dir[1], tip[2] + s * dir[2]);
    let (p, q) = (at(0.0), at(18.0));
    let mut d: [f64; 3] = std::array::from_fn(|k| q[k] - p[k]);
    let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if !(l > 1.0) {
        return None;
    }
    d.iter_mut().for_each(|x| *x /= l);
    let a: [f64; 3] = if d[2].abs() < 0.8 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let mut u = cross(d, a);
    let n = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
    u.iter_mut().for_each(|x| *x /= n);
    let v = cross(d, u);
    let grid: Vec<(f64, f64)> = (-12i32..=12)
        .flat_map(|i| (-12i32..=12).map(move |j| (i as f64 * 0.2, j as f64 * 0.2)))
        .filter(|(x, y)| x * x + y * y < 5.8)
        .collect();
    let value = |s: f64, x: f64, y: f64| {
        let w: [f64; 3] = std::array::from_fn(|k| p[k] + s * d[k] + x * u[k] + y * v[k]);
        ct.sample_world_checked(w[0], w[1], w[2])
    };
    let centre = |s: f64, mut c: [f64; 2]| {
        for _ in 0..3 {
            let mut m = [0.0f64; 3];
            for &(x, y) in &grid {
                if x * x + y * y < 3.3 {
                    let w = (value(s, c[0] + x, c[1] + y).unwrap_or(0.0) as f64 - 300.0).max(0.0);
                    m[0] += w;
                    m[1] += w * x;
                    m[2] += w * y;
                }
            }
            // too little metal, as below the tip: stay where the lead was last seen
            if m[0] < 8000.0 {
                break;
            }
            c = [c[0] + (m[1] / m[0]).clamp(-0.4, 0.4), c[1] + (m[2] / m[0]).clamp(-0.4, 0.4)];
        }
        c
    };
    let mid = ((5.0 - LO) / STEP) as usize;
    let s_of = |i: usize| LO + i as f64 * STEP;
    let mut c = vec![[0.0f64; 2]; N];
    c[mid] = centre(5.0, [0.0; 2]);
    for i in mid + 1..N {
        c[i] = centre(s_of(i), c[i - 1]);
    }
    for i in (0..mid).rev() {
        c[i] = centre(s_of(i), c[i + 1]);
    }
    let (mut y, mut all) = (vec![0.0; N], vec![]);
    for i in 0..N {
        let (mut sum, mut n) = (0.0, 0);
        for &(x, z) in &grid {
            if let Some(h) = value(s_of(i), c[i][0] + x, c[i][1] + z) {
                sum += h as f64;
                n += 1;
                if s_of(i) > 0.0 && s_of(i) < 7.0 {
                    all.push(h as f64);
                }
            }
        }
        if n * 10 >= grid.len() * 9 {
            y[i] = (sum / n as f64).max(0.0);
        } else if i > mid {
            y.truncate(i); // the scan ends here
            break;
        }
    }
    let top = all.iter().copied().fold(0.0, f64::max);
    let flat = all.iter().filter(|h| **h > top - 15.0).count();
    Some(Measured { y, top, flat })
}

/// Integral of a unit Gaussian.
fn phi(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.2316419 * x.abs());
    let p = 0.398942280401 * (-0.5 * x * x).exp()
        * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    if x >= 0.0 { 1.0 - p } else { p }
}

/// Least squares where brightness can only be added; the background and the slope of the wire may go either way.
fn solve(ata: &[[f64; NC]; NC], atb: &[f64; NC], yy: f64) -> ([f64; NC], f64) {
    let mut on = [true; NC];
    loop {
        let mut m = [[0.0; NC + 1]; NC];
        for i in 0..NC {
            if !on[i] {
                m[i][i] = 1.0;
                continue;
            }
            for j in 0..NC {
                m[i][j] = if on[j] { ata[i][j] } else { 0.0 };
            }
            m[i][NC] = atb[i];
            m[i][i] = m[i][i] * (1.0 + 1e-6) + 1e-12;
        }
        for i in 0..NC {
            let row = m[i];
            for r in m.iter_mut().skip(i + 1) {
                let f = r[i] / row[i];
                for k in i..=NC {
                    r[k] -= f * row[k];
                }
            }
        }
        let mut x = [0.0; NC];
        for i in (0..NC).rev() {
            x[i] = (m[i][NC] - (i + 1..NC).map(|k| m[i][k] * x[k]).sum::<f64>()) / m[i][i];
        }
        let size = |i: usize| x[i] * ata[i][i].sqrt();
        match (1..NC).filter(|&i| i != 2 && x[i] < 0.0).min_by(|&a, &b| size(a).total_cmp(&size(b))) {
            Some(i) => on[i] = false,
            None => return (x, yy - (0..NC).map(|i| x[i] * atb[i]).sum::<f64>()),
        }
    }
}

/// Blur widths tried along the lead in mm, and the share of brightness spread into a wide halo.
const BLURS: [f64; 7] = [0.45, 0.6, 0.75, 0.9, 1.1, 1.35, 1.7];
const HALOS: [f64; 3] = [0.0, 0.25, 0.5];

/// Blurred unit step on a fine grid, so that every blurred bar is a difference of two look-ups.
struct Edge(Vec<f64>);

impl Edge {
    fn new(sig: f64, halo: f64) -> Self {
        let step = |i: i32| {
            let x = i as f64 * 0.02 - 32.0;
            (1.0 - halo) * phi(x / sig) + halo * phi(x / (3.0 * sig))
        };
        Edge((0..=3200).map(step).collect())
    }

    fn at(&self, x: f64) -> f64 {
        let t = ((x + 32.0) * 50.0).clamp(0.0, 3199.0);
        let i = t as usize;
        self.0[i] + (t - i as f64) * (self.0[i + 1] - self.0[i])
    }

    fn bar(&self, s: f64, (lo, hi): (f64, f64)) -> f64 {
        self.at(s - lo) - self.at(s - hi)
    }
}

fn row(lay: &Layout, e: &Edge, s: f64) -> [f64; NC] {
    let mut r = [0.0; NC];
    r[0] = 1.0;
    r[1] = e.at(s);
    r[2] = r[1] * (s - 10.0) / 10.0;
    for l in 0..lay.levels {
        let b = e.bar(s, lay.contact(l));
        // Two mixtures bound how much a split level may differ from a full ring, so that no contact can vanish
        let split = lay.segmented >> l & 1 == 1;
        r[3] += if split { 0.65 * b } else { b };
        r[4] += if split { b } else { 0.75 * b };
    }
    let bar = |m: usize| lay.markers.get(m).map_or(0.0, |&b| e.bar(s, b));
    let (a, b) = (bar(0), bar(1));
    if lay.markers.len() == 2 {
        // Two markers of the same make differ in brightness by at most a factor of 2.5
        r[5] = a + 0.4 * b;
        r[6] = 0.4 * a + b;
    } else {
        r[5] = a;
    }
    // A marker always shows: at least MARKER_MIN of a contact
    r[3] += MARKER_MIN * (a + b);
    r[4] += MARKER_MIN * (a + b);
    r
}

fn fit(y: &[f64], w: &[f64], lay: &Layout, e: &Edge, shift: f64) -> (f64, [f64; NC]) {
    let mut ata = [[0.0; NC]; NC];
    let mut atb = [0.0; NC];
    let mut yy = 0.0;
    for (i, (&y, &w)) in y.iter().zip(w).enumerate() {
        let r = row(lay, e, LO + i as f64 * STEP - shift);
        for a in 0..NC {
            atb[a] += w * r[a] * y;
            for b in 0..NC {
                ata[a][b] += w * r[a] * r[b];
            }
        }
        yy += w * y * y;
    }
    let (x, sse) = solve(&ata, &atb, yy);
    (sse.max(0.0), x)
}

/// Contact pitch from the repeating pattern of the lowest contacts alone; 0 when nothing repeats.
fn pitch(y: &[f64], shift: f64) -> f64 {
    let lo = ((shift + 0.5 - LO) / STEP).max(0.0) as usize;
    let hi = (((shift + 7.4 - LO) / STEP) as usize).min(y.len());
    if hi < lo + 16 {
        return 0.0;
    }
    let n = (hi - lo) as f64;
    let mut best = (0.0, 0.0);
    for k in 0..=50 {
        let p = 1.6 + k as f64 * 0.04;
        // a slow trend plus one wave
        let mut m = [[0.0f64; 6]; 5];
        for i in 0..hi - lo {
            let x = 2.0 * i as f64 / (n - 1.0) - 1.0;
            let (s, c) = (std::f64::consts::TAU * i as f64 * STEP / p).sin_cos();
            let r = [1.0, x, x * x, c, s, y[lo + i]];
            for a in 0..5 {
                for b in 0..6 {
                    m[a][b] += r[a] * r[b];
                }
            }
        }
        for i in 0..5 {
            let row = m[i];
            for r in m.iter_mut().skip(i + 1) {
                let f = r[i] / row[i].max(1e-12);
                for c in i..6 {
                    r[c] -= f * row[c];
                }
            }
        }
        // what the wave alone explains
        let gain = m[3][5].powi(2) / m[3][3].max(1e-12) + m[4][5].powi(2) / m[4][4].max(1e-12);
        if gain > best.0 {
            best = (gain, p);
        }
    }
    let mean = y[lo..hi].iter().sum::<f64>() / n;
    if (best.0 / n).sqrt() > 0.015 * mean { best.1 } else { 0.0 }
}

/// Cost of the coefficients a layout may choose beyond a plain ring lead.
fn freedom(lay: &Layout) -> f64 {
    let extra = lay.markers.len() + usize::from(lay.segmented != 0);
    0.6 * extra as f64
}

struct Fit {
    sse: f64,
    shift: f64,
    blur: usize,
}

pub fn identify(ct: &Volume, map: &Mapping, tip: [f64; 3], dir: [f64; 3]) -> Option<ModelMatch> {
    let Measured { y, top, flat } = measure(ct, map, tip, dir)?;
    if top < 900.0 || y.len() < ((20.0 - LO) / STEP) as usize {
        return None;
    }
    let max = y.iter().copied().fold(0.0, f64::max);
    // Bright contacts are modelled less exactly than the faint markers, in proportion to their brightness
    let w: Vec<f64> = y.iter().map(|v| (0.12 * max + v).powi(-2)).collect();
    let edges: Vec<Edge> = BLURS.iter().flat_map(|&s| HALOS.iter().map(move |&h| Edge::new(s, h))).collect();
    let fits: Vec<Fit> = LAYOUTS
        .iter()
        .map(|lay| {
            let mut best = Fit { sse: f64::INFINITY, shift: 0.0, blur: 0 };
            let look = |blur: usize, shift: f64, best: &mut Fit| {
                let sse = fit(&y, &w, lay, &edges[blur], shift).0;
                if sse < best.sse {
                    *best = Fit { sse, shift, blur };
                }
            };
            for blur in 0..edges.len() {
                for k in -12i32..=12 {
                    look(blur, k as f64 * 0.25, &mut best);
                }
            }
            for step in [0.12, 0.06, 0.03] {
                let (blur, s) = (best.blur, best.shift);
                look(blur, s - step, &mut best);
                look(blur, s + step, &mut best);
            }
            best
        })
        .collect();
    let f = fits.iter().min_by(|a, b| a.sse.total_cmp(&b.sse))?;
    let mean = y.iter().zip(&w).map(|(y, w)| y * w).sum::<f64>() / w.iter().sum::<f64>();
    let tot: f64 = y.iter().zip(&w).map(|(y, w)| w * (y - mean).powi(2)).sum();
    // No fit is trusted beyond 0.1% of the profile: the layouts are not known more exactly than that
    let floor = 1e-3 * tot;
    let n = READINGS_PER_MM * y.len() as f64 * STEP;
    // A layout with more freedom to adapt must explain more
    let score = |i: usize| -0.5 * n * ((fits[i].sse + floor) / (f.sse + floor)).ln() - freedom(&LAYOUTS[i]);
    let top_score = (0..fits.len()).map(score).fold(f64::NEG_INFINITY, f64::max);
    let mut prob: [f64; LAYOUTS.len()] = std::array::from_fn(|i| (score(i) - top_score).exp());
    let sum: f64 = prob.iter().sum();
    prob.iter_mut().for_each(|p| *p /= sum);
    let best = (0..prob.len()).max_by(|&a, &b| prob[a].total_cmp(&prob[b]))?;
    let f = &fits[best];
    let (lay, e) = (&LAYOUTS[best], &edges[f.blur]);
    let x = fit(&y, &w, lay, e, f.shift).1;
    let profile = y
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let s = LO + i as f64 * STEP;
            [s, *v, row(lay, e, s - f.shift).iter().zip(&x).map(|(a, b)| a * b).sum()]
        })
        .collect();
    Some(ModelMatch {
        prob,
        best,
        r2: 1.0 - f.sse / tot.max(1e-12),
        shift_mm: f.shift,
        shifts: std::array::from_fn(|i| fits[i].shift),
        pitch_mm: pitch(&y, f.shift),
        clipped: flat > 60,
        profile,
    })
}
