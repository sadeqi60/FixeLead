//! Joint fit of the orientation markers on a lead that may bend: the two of a SenSight lead, or the single band of a
//! Boston or Abbott lead.
//!
//! The lead near the markers is modelled as a cubic curve carrying a wire, the top of the last contact and the marker
//! arcs. Everything is blurred by the scanner's point spread and compared with the original CT voxels. The curve, the
//! blur and the marker positions are refitted for every candidate rotation, so a bend or a tilt cannot pass for one.

use crate::volume::{transform_pt, Volume};

const DEG: usize = 4; // coefficients per side of the cubic centreline
const NT: usize = 2 * DEG + 7; // + ln sxy, ln sz, halo weight, ln halo width, s0, distal shift, proximal shift
const NC: usize = 4; // background, wire, wire slope, contact
const NH: usize = 7; // marker harmonics 1, cos, sin .. cos 3, sin 3
const NCOL: usize = NC + 2 * NH;
const NB: usize = NC + 2;
const NP: usize = NB + NT;
const SCALE_HU: f64 = 200.0;
/// Manual: seen from the proximal end the segments run counterclockwise, upper marker = segment a, lower = segment b.
pub const DISTAL_STEP_DEG: f64 = 120.0;

/// Lead frame in CT world millimetres, s = 0 at the lower edge of the lowest contact, d pointing up the lead.
pub struct Frame {
    pub tip: [f64; 3],
    pub d: [f64; 3],
    pub u: [f64; 3],
    pub v: [f64; 3],
}

#[derive(Clone, Copy)]
pub enum Markers {
    SenSight,
    /// One band, by its nominal centre and length.
    Single { center: f64, len: f64 },
}

pub struct MarkerFit {
    pub angle_deg: f64,
    /// Posterior over -180..179 degrees, summing to 1.
    pub posterior: Vec<f64>,
    /// Upper and lower marker read separately, both as the rotation of segment a.
    pub prox_deg: f64,
    pub dist_deg: f64,
    pub disagreement_deg: f64,
    pub center_s: f64,
    pub r2: f64,
    /// Furthest distance of the fitted centreline from its chord, in mm.
    pub bend_mm: f64,
}

fn wrap(d: f64) -> f64 {
    (d + 180.0).rem_euclid(360.0) - 180.0
}

/// Cholesky solve of an n x n system; None when it is not positive definite.
fn chol(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !(s > 1e-14) {
                    return None;
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    let mut x = b[..n].to_vec();
    for i in 0..n {
        for k in 0..i {
            x[i] -= l[i * n + k] * x[k];
        }
        x[i] /= l[i * n + i];
    }
    for i in (0..n).rev() {
        for k in i + 1..n {
            x[i] -= l[k * n + i] * x[k];
        }
        x[i] /= l[i * n + i];
    }
    Some(x)
}

/// Taper of each marker: 0 even band, 1 narrowing upwards, 2 narrowing downwards.
#[derive(Clone, Copy)]
struct Shape {
    dist: u8,
    prox: u8,
    len: f64,
    /// Half width of the arc in degrees.
    half: f64,
}

type Theta = [f64; NT];

struct Problem<'a> {
    /// Lead frame along the voxel axes, in mm: that is also how the scanner blurs.
    f: &'a Frame,
    /// Voxel of each value, counted from `base`.
    pts: Vec<[u16; 3]>,
    base: [f64; 3],
    size: [usize; 3],
    sp: [f64; 3],
    y: Vec<f64>,
    shape: Shape,
    /// Nominal centres of the lower and upper marker; a single marker takes the upper place.
    centers: [Option<f64>; 2],
    lo: Theta,
    hi: Theta,
}

fn basis(t: f64) -> [f64; DEG] {
    let x = (t - 14.0) / 6.0;
    [1.0, x, x * x, x * x * x]
}

fn curve(th: &Theta, s: f64) -> [f64; 2] {
    let g = basis(s);
    std::array::from_fn(|m| (0..DEG).map(|c| g[c] * th[m * DEG + c]).sum())
}

impl Problem<'_> {
    /// All columns for one set of curve and blur parameters, `NCOL` per voxel.
    fn columns(&self, th: &Theta, out: &mut [f64]) {
        out.fill(0.0);
        let q = &th[2 * DEG..];
        let (sx, sz, h, hx, s0) = (q[0].exp(), q[1].exp(), q[2], q[3].exp(), q[4]);
        let (a, b) = (0.5 / (sx * sx), 0.5 / (sz * sz));
        let (c, e) = (0.5 / (hx * sx).powi(2), 0.5 / (1.3 * sz).powi(2));
        let (n1, n2) = (1.0 / (sx * sx * sz), h / (hx * hx * sx * sx * 1.3 * sz));
        let f = self.f;
        let mut tab: [Vec<[f64; 2]>; 3] = self.size.map(|n| vec![[0.0; 2]; n]);
        let mut splat = |s: f64, r: f64, ang: f64, w: &[(usize, f64)]| {
            let t = s + s0;
            let [mut eu, mut ev] = curve(th, t);
            eu += r * ang.cos();
            ev += r * ang.sin();
            let q: [f64; 3] = std::array::from_fn(|k| f.tip[k] + t * f.d[k] + eu * f.u[k] + ev * f.v[k]);
            // The blur is a product over the three axes, so each axis needs only one short table
            for k in 0..3 {
                let (narrow, wide) = if k == 2 { (b, e) } else { (a, c) };
                for (i, t) in tab[k].iter_mut().enumerate() {
                    let x = (self.base[k] + i as f64 * self.sp[k] - q[k]).powi(2);
                    *t = if x * wide > 9.0 { [0.0; 2] } else { [(-x * narrow).exp(), (-x * wide).exp()] };
                }
            }
            for (i, p) in self.pts.iter().enumerate() {
                let z = tab[2][p[2] as usize];
                let (x, y) = (tab[0][p[0] as usize], tab[1][p[1] as usize]);
                if x[1] * y[1] * z[1] == 0.0 {
                    continue;
                }
                let g = n1 * x[0] * y[0] * z[0] + n2 * x[1] * y[1] * z[1];
                let row = &mut out[i * NCOL..(i + 1) * NCOL];
                for &(k, wk) in w {
                    row[k] += wk * g;
                }
            }
        };
        let nw = 40;
        for i in 0..nw {
            let s = 7.5 + (i as f64 + 0.5) * 17.5 / nw as f64;
            for k in 0..3 {
                let w = 1.0 / (3 * nw) as f64;
                splat(s, 0.28, k as f64 * std::f64::consts::TAU / 3.0, &[(1, w), (2, w * (s - 14.0) / 6.0)]);
            }
        }
        for i in 0..4 {
            for k in 0..6 {
                let s = 6.0 + (i as f64 + 0.5) * 0.375;
                splat(s, 0.5, k as f64 * std::f64::consts::FRAC_PI_3, &[(3, 1.0 / 24.0)]);
            }
        }
        let (nz, na) = (6usize, 8usize);
        let marks = [(self.shape.dist, q[5]), (self.shape.prox, q[6])];
        for (m, (kind, slide)) in marks.into_iter().enumerate() {
            let Some(center) = self.centers[m].map(|c| c + slide) else { continue };
            let taper = |i: usize| {
                let z = (i as f64 + 0.5) / nz as f64;
                match kind {
                    1 => 1.0 - z,
                    2 => z,
                    _ => 1.0,
                }
            };
            let sum: f64 = (0..nz).map(taper).sum();
            for i in 0..nz {
                let s = center + ((i as f64 + 0.5) / nz as f64 - 0.5) * self.shape.len;
                let half = self.shape.half.to_radians() * taper(i);
                let w = taper(i) / sum / na as f64;
                // Fourier factors of an arc of this half width
                let am: [f64; 3] = std::array::from_fn(|k| {
                    let x = (k + 1) as f64 * half;
                    2.0 * x.sin() / x
                });
                for k in 0..na {
                    let t = k as f64 * std::f64::consts::TAU / na as f64;
                    let o = NC + m * NH;
                    let mut ws = [(o, w); NH];
                    for j in 0..3 {
                        let (sn, cs) = ((j + 1) as f64 * t).sin_cos();
                        ws[1 + 2 * j] = (o + 1 + 2 * j, w * am[j] * cs);
                        ws[2 + 2 * j] = (o + 2 + 2 * j, w * am[j] * sn);
                    }
                    splat(s, 0.65, t, &ws);
                }
            }
        }
    }

    /// Columns and their derivatives by each curve and blur parameter.
    fn linearise(&self, th: &Theta) -> (Vec<f64>, Vec<Vec<f64>>) {
        let n = self.pts.len() * NCOL;
        let mut c0 = vec![0.0; n];
        self.columns(th, &mut c0);
        let dc = (0..NT)
            .map(|k| {
                let mut t2 = *th;
                let step = if t2[k] + 2e-3 < self.hi[k] { 2e-3 } else { -2e-3 };
                t2[k] += step;
                let mut c = vec![0.0; n];
                self.columns(&t2, &mut c);
                for (x, y) in c.iter_mut().zip(&c0) {
                    *x = (*x - y) / step;
                }
                c
            })
            .collect();
        (c0, dc)
    }

    fn mix(ad: f64, ap: f64) -> [[f64; NH]; 2] {
        [ad, ap].map(|a| {
            let mut w = [1.0; NH];
            for j in 0..3 {
                let (s, c) = ((j + 1) as f64 * a).sin_cos();
                w[1 + 2 * j] = c;
                w[2 + 2 * j] = s;
            }
            w
        })
    }

    #[inline]
    fn row(c: &[f64], w: &[[f64; NH]; 2]) -> [f64; NB] {
        let c: &[f64; NCOL] = c.try_into().unwrap();
        let mut r = [c[0], c[1], c[2], c[3], 0.0, 0.0];
        for m in 0..2 {
            for j in 0..NH {
                r[NC + m] += c[NC + m * NH + j] * w[m][j];
            }
        }
        r
    }

    /// Best amplitudes for fixed curve, blur and marker angles, with the squared misfit.
    fn amplitudes(&self, c: &[f64], ad: f64, ap: f64) -> ([f64; NB], f64) {
        let w = Self::mix(ad, ap);
        let mut a = [0.0; NB * NB];
        let mut b = [0.0; NB];
        let mut yy = 0.0;
        for (i, &y) in self.y.iter().enumerate() {
            let mut r = Self::row(&c[i * NCOL..(i + 1) * NCOL], &w);
            r[0] = 1.0;
            for p in 0..NB {
                b[p] += r[p] * y;
                for q in 0..NB {
                    a[p * NB + q] += r[p] * r[q];
                }
            }
            yy += y * y;
        }
        for p in 0..NB {
            a[p * NB + p] *= 1.0 + 1e-9;
        }
        // Metal can only add brightness: a marker that would come out negative is dropped.
        let mut idx: Vec<usize> = (0..NB).filter(|&p| p < NC || self.centers[p - NC].is_some()).collect();
        loop {
            let n = idx.len();
            let mut aa = vec![0.0; n * n];
            for (i, &p) in idx.iter().enumerate() {
                for (j, &q) in idx.iter().enumerate() {
                    aa[i * n + j] = a[p * NB + q];
                }
            }
            let bb: Vec<f64> = idx.iter().map(|&p| b[p]).collect();
            let Some(x) = chol(&aa, &bb, n) else {
                return ([0.0; NB], yy);
            };
            if let Some(k) = (0..n).find(|&k| idx[k] >= NC && x[k] < 0.0) {
                idx.remove(k);
                continue;
            }
            let mut full = [0.0; NB];
            for (k, &p) in idx.iter().enumerate() {
                full[p] = x[k];
            }
            return (full, yy - (0..NB).map(|p| full[p] * b[p]).sum::<f64>());
        }
    }

    /// One damped step for the curve and blur at fixed marker angles; returns the step and the misfit it promises.
    fn step(&self, th: &Theta, c0: &[f64], dc: &[Vec<f64>], ad: f64, ap: f64, damp: f64) -> (Theta, f64) {
        let w = Self::mix(ad, ap);
        let (b, sse) = self.amplitudes(c0, ad, ap);
        let mut a = vec![0.0; NP * NP];
        let mut g = [0.0; NP];
        let mut j = [0.0; NP];
        for (i, &y) in self.y.iter().enumerate() {
            let mut r = Self::row(&c0[i * NCOL..(i + 1) * NCOL], &w);
            r[0] = 1.0;
            let mut res = y;
            for p in 0..NB {
                res -= b[p] * r[p];
                // a marker whose brightness is held at zero stays out of the step
                j[p] = if p >= NC && b[p] <= 0.0 { 0.0 } else { r[p] };
            }
            for (k, d) in dc.iter().enumerate() {
                let r = Self::row(&d[i * NCOL..(i + 1) * NCOL], &w);
                j[NB + k] = (1..NB).map(|p| b[p] * r[p]).sum();
            }
            for (p, row) in a.chunks_exact_mut(NP).enumerate() {
                let x = j[p];
                g[p] += x * res;
                for (o, v) in row.iter_mut().zip(&j) {
                    *o += x * v;
                }
            }
        }
        for p in 0..NP {
            a[p * NP + p] = a[p * NP + p] * (1.0 + 1e-9 + if p >= NB { damp } else { 0.0 }) + 1e-9;
        }
        let Some(x) = chol(&a, &g, NP) else {
            return (*th, sse);
        };
        let mut t = *th;
        for k in 0..NT {
            t[k] = (t[k] + x[NB + k].clamp(-0.35, 0.35)).clamp(self.lo[k], self.hi[k]);
        }
        (t, (sse - (0..NP).map(|p| x[p] * g[p]).sum::<f64>()).max(0.0))
    }

    /// Refine curve, blur and marker positions at fixed marker angles.
    fn refine(&self, th: &Theta, ad: f64, ap: f64, rounds: usize) -> (Theta, f64) {
        let mut best = *th;
        let mut c = vec![0.0; self.pts.len() * NCOL];
        self.columns(&best, &mut c);
        let mut sse = self.amplitudes(&c, ad, ap).1;
        let mut damp = 1e-3;
        for _ in 0..rounds {
            let (c0, dc) = self.linearise(&best);
            let mut moved = false;
            for _ in 0..4 {
                let (t, _) = self.step(&best, &c0, &dc, ad, ap, damp);
                self.columns(&t, &mut c);
                let s = self.amplitudes(&c, ad, ap).1;
                if s < sse {
                    moved = sse - s > 2e-3 * sse;
                    best = t;
                    sse = s;
                    damp *= 0.2;
                    break;
                }
                damp = (damp * 10.0).max(1e-2);
            }
            if !moved {
                break;
            }
        }
        (best, sse)
    }

    /// Misfit at any rotation, letting the curve and blur of this solution follow.
    fn profile(&self, th: &Theta, step_deg: usize) -> Vec<f64> {
        let (c0, dc) = self.linearise(th);
        (0..360)
            .step_by(step_deg)
            .map(|i| {
                let a = (i as f64 - 180.0).to_radians();
                self.step(th, &c0, &dc, a + DISTAL_STEP_DEG.to_radians(), a, 1e-3).1
            })
            .collect()
    }
}

fn sample(ct: &Volume, f: &Frame, s: f64, u: f64, v: f64) -> f64 {
    let p: [f64; 3] = std::array::from_fn(|k| f.tip[k] + s * f.d[k] + u * f.u[k] + v * f.v[k]);
    ct.sample_world(p[0], p[1], p[2]) as f64
}

/// Centre of the bright core along the lead, following its bend; the start of the cubic centreline.
fn centreline(ct: &Volume, f: &Frame, lo_s: f64, hi_s: f64, marked: (f64, f64)) -> Option<[f64; 2 * DEG]> {
    let n = ((hi_s - lo_s) / 0.25) as usize;
    let mut c = [0.0f64; 2];
    let mut a = vec![0.0; DEG * DEG];
    let mut b = [[0.0; DEG]; 2];
    for i in 0..n {
        let s = lo_s + i as f64 * 0.25;
        for _ in 0..4 {
            let mut m = [0.0f64; 3];
            for p in -9i32..=9 {
                for q in -9i32..=9 {
                    let (x, y) = (p as f64 * 0.2, q as f64 * 0.2);
                    if x * x + y * y < 3.3 {
                        let w = (sample(ct, f, s, c[0] + x, c[1] + y) - 300.0).max(0.0);
                        m[0] += w;
                        m[1] += w * x;
                        m[2] += w * y;
                    }
                }
            }
            if m[0] < 1.0 {
                return None;
            }
            c = [c[0] + m[1] / m[0], c[1] + m[2] / m[0]];
        }
        if c[0].hypot(c[1]) > 4.0 {
            return None;
        }
        if s > marked.0 && s < marked.1 {
            continue; // the markers pull the centre sideways
        }
        let g = basis(s);
        for p in 0..DEG {
            b[0][p] += g[p] * c[0];
            b[1][p] += g[p] * c[1];
            for q in 0..DEG {
                a[p * DEG + q] += g[p] * g[q];
            }
        }
    }
    let mut out = [0.0; 2 * DEG];
    for side in 0..2 {
        out[side * DEG..(side + 1) * DEG].copy_from_slice(&chol(&a, &b[side], DEG)?);
    }
    Some(out)
}

/// Rotation of segment a as read from the upper and from the lower marker alone.
fn read_apart(pr: &mut Problem, sh: Shape, th: &Theta) -> (f64, f64) {
    pr.shape = sh;
    let mut t = *th;
    let mut two = (f64::INFINITY, 0.0, 0.0);
    for (round, (half, res)) in [(6i32, 30.0f64), (4, 9.0), (3, 4.0), (3, 1.5)].into_iter().enumerate() {
        let (c0, dc) = pr.linearise(&t);
        let from = (two.1, two.2);
        two.0 = f64::INFINITY;
        for i in -half..=half {
            for j in -half..=half {
                let a = from.0 + (i as f64 * res).to_radians();
                let b = from.1 + (j as f64 * res).to_radians();
                let s = pr.step(&t, &c0, &dc, a, b, 1e-3).1;
                if s < two.0 {
                    two = (s, a, b);
                }
            }
        }
        if round < 3 {
            t = pr.refine(&t, two.1, two.2, 2).0;
        }
    }
    (wrap(two.2.to_degrees()), wrap(two.1.to_degrees() - DISTAL_STEP_DEG))
}

/// `clip`: brightness at which the scan cuts off metal. Voxels there say nothing exact and are left out.
pub fn fit_markers(ct: &Volume, f: &Frame, markers: Markers, clip: Option<f64>) -> Option<MarkerFit> {
    let (lo_s, hi_s) = (if let Markers::Single { .. } = markers { 8.0 } else { 8.6 }, 21.5);
    let (centers, marked) = match markers {
        Markers::SenSight => ([Some(11.9), Some(14.9)], (10.6, 16.4)),
        Markers::Single { center, len } => ([None, Some(center)], (center - 0.5 * len - 0.4, center + 0.5 * len + 0.6)),
    };
    let sp = [ct.spacing[0].abs().max(ct.spacing[1].abs()), ct.spacing[2].abs()];
    let mut th0: Theta = [0.0; NT];
    th0[..2 * DEG].copy_from_slice(&centreline(ct, f, lo_s, hi_s, marked)?);
    let q = 2 * DEG;
    th0[q] = (1.15 * sp[0]).clamp(0.4, 0.9).ln();
    th0[q + 1] = (0.45 * sp[1]).clamp(0.3, 1.0).ln();
    th0[q + 2] = 0.1;
    th0[q + 3] = 2f64.ln();
    let (mut lo, mut hi) = (th0, th0);
    for k in 0..q {
        lo[k] -= 1.0;
        hi[k] += 1.0;
    }
    let bounds = [
        (0.25f64.ln(), 1.1f64.ln()),
        (0.2f64.ln(), 1.3f64.ln()),
        (-0.9, 3.0),
        (1.2f64.ln(), 4f64.ln()),
        (-0.6, 0.6),
        (-0.7, 0.7),
        (-0.7, 0.7),
    ];
    for (k, (a, b)) in bounds.into_iter().enumerate() {
        lo[q + k] = a;
        hi[q + k] = b;
    }

    // Original voxels within 2 mm of the curve
    let mid: [f64; 3] = std::array::from_fn(|k| f.tip[k] + 15.0 * f.d[k]);
    let vc = transform_pt(&ct.inv_affine, mid[0], mid[1], mid[2]);
    let r: [isize; 3] = std::array::from_fn(|k| (11.5 / ct.spacing[k].abs().max(0.2)).ceil() as isize);
    let rng = |k: usize| {
        let c = vc[k].round() as isize;
        (c - r[k]).max(0)..(c + r[k] + 1).min(ct.shape[k] as isize)
    };
    let base = [rng(0).start, rng(1).start, rng(2).start];
    let (mut pts, mut y) = (vec![], vec![]);
    for i in rng(0) {
        for j in rng(1) {
            for k in rng(2) {
                let p = transform_pt(&ct.affine, i as f64, j as f64, k as f64);
                let e = [p[0] - f.tip[0], p[1] - f.tip[1], p[2] - f.tip[2]];
                let dot = |a: &[f64; 3]| e[0] * a[0] + e[1] * a[1] + e[2] * a[2];
                let s = dot(&f.d);
                if s < lo_s || s > hi_s {
                    continue;
                }
                let c = curve(&th0, s);
                if (dot(&f.u) - c[0]).hypot(dot(&f.v) - c[1]) < 2.0 {
                    let h = ct.sample_world(p[0], p[1], p[2]) as f64;
                    if clip.is_some_and(|c| h > c - 30.0) {
                        continue;
                    }
                    y.push(h / SCALE_HU);
                    pts.push([(i - base[0]) as u16, (j - base[1]) as u16, (k - base[2]) as u16]);
                }
            }
        }
    }
    if pts.len() < 80 {
        return None;
    }
    let nv = pts.len() as f64;
    let mean = y.iter().sum::<f64>() / nv;
    let tot: f64 = y.iter().map(|v| (v - mean).powi(2)).sum();
    let step = DISTAL_STEP_DEG.to_radians();
    // The exact outline of the markers is not published, so plausible ones are all tried
    let two = |dist, prox, len| Shape { dist, prox, len, half: 60.0 };
    let shapes = match markers {
        Markers::SenSight => vec![two(0, 0, 2.3), two(1, 2, 3.0), two(1, 1, 3.0), two(2, 2, 2.3), two(2, 1, 2.3)],
        Markers::Single { len, .. } => [90.0, 65.0, 115.0].map(|half| Shape { dist: 0, prox: 0, len, half }).to_vec(),
    };
    let vsp: [f64; 3] = std::array::from_fn(|k| ct.spacing[k].abs());
    let to_vox = |w: [f64; 3], origin: bool| -> [f64; 3] {
        let q = transform_pt(&ct.inv_affine, w[0], w[1], w[2]);
        let o = if origin { [0.0; 3] } else { transform_pt(&ct.inv_affine, 0.0, 0.0, 0.0) };
        std::array::from_fn(|k| (q[k] - o[k]) * vsp[k])
    };
    let fv = Frame { tip: to_vox(f.tip, true), d: to_vox(f.d, false), u: to_vox(f.u, false), v: to_vox(f.v, false) };
    let mut pr = Problem {
        f: &fv,
        pts,
        base: std::array::from_fn(|k| base[k] as f64 * vsp[k]),
        size: [rng(0).len(), rng(1).len(), rng(2).len()],
        sp: vsp,
        y,
        shape: shapes[0],
        centers,
        lo,
        hi,
    };
    let mut runs: Vec<(Shape, Theta, f64, Vec<f64>)> = vec![];
    for sh in shapes {
        pr.shape = sh;
        // Coarse look at every rotation, then full refinement of the most promising ones
        // The first outline explores; the others start from its curve and only need to settle
        let first = runs.is_empty();
        let from = runs.first().map_or(th0, |r| r.1);
        let (c0, dc) = pr.linearise(&from);
        let mut coarse: Vec<(f64, f64, Theta)> = (0..24)
            .map(|i| {
                let a = (i as f64 * 15.0).to_radians();
                let (t, s) = pr.step(&from, &c0, &dc, a + step, a, 0.05);
                (s, a, t)
            })
            .collect();
        coarse.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut picks: Vec<(f64, f64, Theta)> = vec![];
        for c in coarse {
            if picks.len() < if first { 3 } else { 1 } && picks.iter().all(|p| wrap((p.1 - c.1).to_degrees()).abs() > 40.0) {
                picks.push(c);
            }
        }
        let mut prof = vec![f64::INFINITY; 72];
        let mut best = (f64::INFINITY, th0);
        for (_, a0, t0) in picks {
            let mut a = a0;
            let (mut t, mut s) = pr.refine(&t0, a + step, a, if first { 3 } else { 2 });
            for _ in 0..if first { 4 } else { 2 } {
                // Move the angle while the curve follows it
                let (c0, dc) = pr.linearise(&t);
                let mut cand = (s, a, t);
                for d in [-24.0f64, -16.0, -10.0, -6.0, -3.0, -1.5, 1.5, 3.0, 6.0, 10.0, 16.0, 24.0] {
                    let b = a + d.to_radians();
                    let (tt, ss) = pr.step(&t, &c0, &dc, b + step, b, 1e-3);
                    if ss < cand.0 {
                        cand = (ss, b, tt);
                    }
                }
                let (tt, ss) = pr.refine(&cand.2, cand.1 + step, cand.1, 2);
                if ss >= s * 0.998 {
                    break;
                }
                a = cand.1;
                t = tt;
                s = ss;
            }
            for (p, v) in prof.iter_mut().zip(pr.profile(&t, 5)) {
                *p = p.min(v);
            }
            if s < best.0 {
                best = (s, t);
            }
        }
        let fine = (0..360)
            .map(|i| {
                let w = (i % 5) as f64 / 5.0;
                let at = |d: usize| prof[(i / 5 + d) % 72];
                // Catmull-Rom between the 5 degree steps
                let (a, b, c, d) = (at(71), at(0), at(1), at(2));
                b + 0.5 * w * (c - a + w * (2.0 * a - 5.0 * b + 4.0 * c - d + w * (3.0 * (b - c) + d - a)))
            })
            .collect();
        runs.push((sh, best.1, best.0, fine));
    }
    // Neighbouring voxels share blur and noise, so only a fraction of them count as separate evidence. All marker
    // outlines vote, each as far as it explains the scan.
    let (sx, sz) = (runs[0].1[q].exp(), runs[0].1[q + 1].exp());
    let corr = (2.2 * sx / sp[0]).powi(2) * (2.0 * sz / sp[1]).max(1.0);
    let n_eff = (nv / corr.max(4.0) - NP as f64).max(8.0);
    let min_all = runs.iter().flat_map(|r| r.3.iter().copied()).fold(f64::INFINITY, f64::min).max(1e-9);
    let mut post = vec![0.0; 360];
    for r in &runs {
        for (p, s) in post.iter_mut().zip(&r.3) {
            *p += (-0.5 * n_eff * (s / min_all).ln()).exp();
        }
    }
    let sum: f64 = post.iter().sum();
    post.iter_mut().for_each(|p| *p /= sum);
    let k = (0..360).max_by(|&a, &b| post[a].total_cmp(&post[b]))?;
    let (mut c, mut s) = (0.0, 0.0);
    for d in -30i32..=30 {
        let i = (k as i32 + d).rem_euclid(360) as usize;
        let (sn, cs) = (d as f64).to_radians().sin_cos();
        c += post[i] * cs;
        s += post[i] * sn;
    }
    let angle = wrap(k as f64 - 180.0 + s.atan2(c).to_degrees());

    let (sh, th, sse, _) = runs.iter().min_by(|a, b| a.2.total_cmp(&b.2))?;
    // Independent check: let each marker choose its own angle
    let (prox_deg, dist_deg) = if centers[0].is_some() { read_apart(&mut pr, *sh, th) } else { (angle, angle) };
    let (a, b) = (curve(th, 9.0), curve(th, 21.0));
    let bend_mm = (0..=12)
        .map(|i| {
            let w = i as f64 / 12.0;
            let e = curve(th, 9.0 + 12.0 * w);
            (e[0] - a[0] * (1.0 - w) - b[0] * w).hypot(e[1] - a[1] * (1.0 - w) - b[1] * w)
        })
        .fold(0.0, f64::max);
    Some(MarkerFit {
        angle_deg: angle,
        posterior: post,
        prox_deg,
        dist_deg,
        disagreement_deg: wrap(prox_deg - dist_deg).abs(),
        center_s: th[q + 4]
            + match centers {
                [Some(a), Some(b)] => 0.5 * (a + b + th[q + 5] + th[q + 6]),
                _ => centers[1].unwrap_or(0.0) + th[q + 6],
            },
        r2: 1.0 - sse / tot.max(1e-9),
        bend_mm,
    })
}
