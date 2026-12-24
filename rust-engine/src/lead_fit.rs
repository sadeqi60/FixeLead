//! Rotation of a directional lead, with one orientation marker or two, from the whole lead tip at once.
//!
//! Wire, contacts and marker are laid along a cubic curve, blurred as the scanner blurs them and compared with the
//! original voxels. Dense metal also swallows so much of the beam that rays through it read too low, which leaves the
//! dark and bright streaks beside contacts and marker. Those are computed slice by slice from the same metal: the
//! shortfall of every ray is reconstructed the way the scanner does it. The bare wire, which casts no streaks, ties
//! down blur and curve. Voxels at the top of the brightness scale only say "at least this bright".

use crate::volume::{transform_pt, Volume};
use std::f64::consts::{PI, TAU};

/// curve u 0..3 and v 0..3, slide, ln sxy, ln sz, wire, wire slope, contact, marker, background, shortfall and the
/// amount of metal where it starts, radius of the metal, taper of the lower and the upper marker,
/// metal of a split contact against a ring
const NP: usize = 22;
type P = [f64; NP];
const PRIOR: [(usize, f64, f64); 9] = [
    (2, 0.0, 0.4),
    (3, 0.0, 0.3),
    (6, 0.0, 0.4),
    (7, 0.0, 0.3),
    (8, 0.0, 0.35),
    (18, 0.5, 0.15),
    (19, 0.0, 0.7),
    (20, 0.0, 0.7),
    (21, 1.0, 0.2),
];
const VIEWS: usize = 30;
const RAYS: usize = 96;
const RAY_MM: f64 = 0.25;
/// Share of the blur that happens before the beam is measured.
const BEFORE: f64 = 0.4;
const WIRE_R: f64 = 0.3;
const NOISE_HU: f64 = 60.0;
const RADIUS: f64 = 2.8;
/// How much of the cost says nothing about the rotation, given the share of the brightness left unexplained. Set so that
/// the claimed certainty stays at or below what was right on 378 simulated scans with streaks (95% claimed, 97% right)
/// and on the leads of two real scans turned to known rotations (83% claimed, 92% right).
fn allowance(unexplained: f64) -> f64 {
    (3.0 + 600.0 * unexplained).min(20.0)
}

/// Manual: seen from the proximal end the segments run counterclockwise, upper marker = segment a, lower = segment b.
pub const DISTAL_STEP_DEG: f64 = 120.0;

/// Lead frame in CT world millimetres, s = 0 at the lower edge of the lowest contact, d pointing up the lead.
pub struct Frame {
    pub tip: [f64; 3],
    pub d: [f64; 3],
    pub u: [f64; 3],
    pub v: [f64; 3],
}

/// Contacts as (directional?) from the lowest up, their pitch, and the markers from the lowest up.
pub struct Tip {
    pub levels: Vec<bool>,
    pub pitch: f64,
    pub marks: Vec<Mark>,
}

/// Centre and length along the lead, middle of the band relative to segment a, half its width.
#[derive(Clone, Copy)]
pub struct Mark {
    pub center: f64,
    pub len: f64,
    pub turn_deg: f64,
    pub half_deg: f64,
}

impl Tip {
    /// Lower edge of the lowest marker and upper edge of the highest.
    fn span(&self) -> (f64, f64) {
        let ends = |f: fn(&Mark) -> f64| self.marks.iter().map(f);
        (
            ends(|m| m.center - 0.5 * m.len).fold(f64::INFINITY, f64::min),
            ends(|m| m.center + 0.5 * m.len).fold(0.0, f64::max),
        )
    }
}

struct Slice {
    z: f64,
    vox: Vec<usize>,
}

struct Scene<'a> {
    f: &'a Frame,
    tip: &'a Tip,
    x: Vec<[f64; 2]>,
    v: Vec<f64>,
    w: Vec<f64>,
    slices: Vec<Slice>,
    clip: f64,
    exp: Vec<f64>,
    views: Vec<(f64, f64)>,
}

/// exp(-t) from a table; 0 beyond 9.
#[inline]
fn ex(tab: &[f64], t: f64) -> f64 {
    let q = t * 128.0;
    let i = q as usize;
    if i + 1 >= tab.len() {
        return 0.0;
    }
    tab[i] + (q - i as f64) * (tab[i + 1] - tab[i])
}

fn kernel(sx: f64) -> [f64; RAYS] {
    let rest = (1.0 - BEFORE * BEFORE).sqrt() * sx;
    std::array::from_fn(|i| {
        let t = i as f64 * RAY_MM;
        let s: f64 = (0..300)
            .map(|j| {
                let w = (j as f64 + 0.5) * 0.04;
                w * (-0.5 * w * w * rest * rest).exp() * (w * t).cos()
            })
            .sum();
        s * 0.04 * RAY_MM
    })
}

impl Scene<'_> {
    fn metal(&self, p: &P, ang: f64) -> Vec<([f64; 3], f64, bool)> {
        let mut out = Vec::with_capacity(420);
        let mut add = |s: f64, r: f64, a: f64, w: f64, dense: bool| {
            let s = s + p[8];
            let x = (s.clamp(-3.0, 34.0) - 12.0) / 14.0;
            let b = [1.0, x, x * x, x * x * x];
            let (sn, cs) = a.sin_cos();
            let eu = r * cs + (0..4).map(|k| b[k] * p[k]).sum::<f64>();
            let ev = r * sn + (0..4).map(|k| b[k] * p[4 + k]).sum::<f64>();
            let f = self.f;
            out.push((std::array::from_fn(|k| s * f.d[k] + eu * f.u[k] + ev * f.v[k]), w, dense));
        };
        for i in 0..68 {
            let s = i as f64 * 0.5 + 0.25;
            let w = 0.5 / 3.0 * (p[11] + p[12] * (s - 12.0) / 10.0).max(0.0);
            for k in 0..3 {
                add(s, WIRE_R, k as f64 * TAU / 3.0, w, false);
            }
        }
        for (l, &dir) in self.tip.levels.iter().enumerate() {
            for i in 0..3 {
                let s = self.tip.pitch * l as f64 + 0.25 + 0.5 * i as f64;
                for k in 0..12 {
                    if dir && k % 4 == 2 {
                        continue; // the gaps lie opposite the segments
                    }
                    let share = if dir { p[21] * 4.0 / 3.0 } else { 1.0 };
                    add(s, p[18], k as f64 * TAU / 12.0 + if dir { ang } else { 0.0 }, p[13] * share / 24.0, true);
                }
            }
        }
        let two = self.tip.marks.len() > 1;
        for (m, mark) in self.tip.marks.iter().enumerate() {
            for i in 0..5 {
                let z = (i as f64 + 0.5) / 2.5 - 1.0;
                // The markers of a SenSight lead are triangles, but which way each points on the CT is left open
                let wide = if two { 1.0 + p[19 + m] * z } else { 1.0 };
                for k in 0..8 {
                    let off = ((k as f64 + 0.5) / 4.0 - 1.0) * mark.half_deg * wide;
                    let a = ang + (mark.turn_deg + off).to_radians();
                    add(mark.center + 0.5 * z * mark.len, p[18], a, p[14] * mark.len * wide / 40.0, true);
                }
            }
        }
        out
    }

    fn model(&self, p: &P, ang: f64, ker: &[f64; RAYS], out: &mut Vec<f64>) {
        let src = self.metal(p, ang);
        let (sx, sz) = (p[9].exp(), p[10].exp());
        let blur = BEFORE * sx;
        let a = 0.5 / (sx * sx);
        out.clear();
        out.resize(self.x.len(), p[15]);
        for sl in &self.slices {
            let mut mass = 0.0;
            let here: Vec<([f64; 2], f64)> = src
                .iter()
                .filter_map(|(q, w, dense)| {
                    let e = (q[2] - sl.z) / sz;
                    if e.abs() > 3.2 || *w <= 0.0 {
                        return None;
                    }
                    let w = w * ex(&self.exp, 0.5 * e * e) / sz;
                    if *dense {
                        mass += w;
                    }
                    Some(([q[0], q[1]], w))
                })
                .collect();
            for &i in &sl.vox {
                let x = self.x[i];
                let mut s = 0.0;
                for (q, w) in &here {
                    let r = ((x[0] - q[0]).powi(2) + (x[1] - q[1]).powi(2)) * a;
                    if r < 9.0 {
                        s += w * ex(&self.exp, r);
                    }
                }
                out[i] += s / (sx * sx);
            }
            if mass < 5.0 || p[16] == 0.0 {
                continue;
            }
            let n = here.len() as f64;
            let c = [here.iter().map(|h| h.0[0]).sum::<f64>() / n, here.iter().map(|h| h.0[1]).sum::<f64>() / n];
            let mid = RAYS as f64 / 2.0;
            let (g, wd) = (0.5 * (RAY_MM / blur).powi(2), 3.2 * blur / RAY_MM);
            for &(sn, cs) in &self.views {
                let mut ray = [0.0f64; RAYS];
                for (q, w) in &here {
                    let t = ((q[0] - c[0]) * cs + (q[1] - c[1]) * sn) / RAY_MM + mid;
                    let lo = (t - wd).ceil().max(0.0) as usize;
                    let hi = ((t + wd).floor() + 1.0).clamp(0.0, RAYS as f64) as usize;
                    for (i, r) in ray.iter_mut().enumerate().take(hi).skip(lo) {
                        *r += w * ex(&self.exp, (i as f64 - t).powi(2) * g);
                    }
                }
                let mut f = [0.0f64; RAYS];
                let mut any = false;
                for (j, r) in ray.iter().enumerate() {
                    let o = r / blur / 1000.0 - p[17];
                    if o > 0.0 {
                        any = true;
                        let h = p[16] * o * o;
                        for (i, x) in f.iter_mut().enumerate() {
                            *x += h * ker[i.abs_diff(j)];
                        }
                    }
                }
                if !any {
                    continue;
                }
                for &i in &sl.vox {
                    let x = self.x[i];
                    let t = ((x[0] - c[0]) * cs + (x[1] - c[1]) * sn) / RAY_MM + mid;
                    let k = (t.max(0.0) as usize).min(RAYS - 2);
                    out[i] += (f[k] + (t - k as f64) * (f[k + 1] - f[k])) / VIEWS as f64;
                }
            }
        }
    }

    fn residuals(&self, y: &[f64]) -> Vec<f64> {
        (0..y.len()).map(|i| (y[i].min(self.clip) - self.v[i]) / NOISE_HU * self.w[i]).collect()
    }

    fn cost(r: &[f64], p: &P) -> f64 {
        r.iter().map(|x| 2.0 * ((1.0 + x * x).sqrt() - 1.0)).sum::<f64>()
            + PRIOR.iter().map(|&(k, m, s)| ((p[k] - m) / s).powi(2)).sum::<f64>()
    }
}

/// A solution at one rotation, with what is needed to take a further step from it.
#[derive(Clone)]
struct State {
    p: P,
    y: Vec<f64>,
    r: Vec<f64>,
    cost: f64,
}

const FD: P = [
    0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 10.0, 10.0, 10.0, 10.0, 2.0, 3.0, 0.05, 0.01, 0.05, 0.05, 0.02,
];

fn bounds() -> (P, P) {
    let (mut lo, mut hi) = ([-2.0; NP], [2.0; NP]);
    let rest: [(f64, f64); 14] = [
        (-0.8, 0.8),
        (0.3f64.ln(), 1.1f64.ln()),
        (0.25f64.ln(), 1.4f64.ln()),
        (50.0, 9000.0),
        (-2000.0, 2000.0),
        (0.0, 20000.0),
        (0.0, 20000.0),
        (-200.0, 300.0),
        (-4000.0, 0.0),
        (0.0, 40.0),
        (0.25, 0.7),
        (-0.9, 0.9),
        (-0.9, 0.9),
        (0.4, 1.6),
    ];
    for (k, (a, b)) in rest.into_iter().enumerate() {
        lo[8 + k] = a;
        hi[8 + k] = b;
    }
    (lo, hi)
}

impl Scene<'_> {
    fn at(&self, p: P, ang: f64) -> State {
        let mut y = vec![];
        self.model(&p, ang, &kernel(p[9].exp()), &mut y);
        let r = self.residuals(&y);
        let cost = Self::cost(&r, &p);
        State { p, y, r, cost }
    }

    fn jacobian(&self, s: &State, ang: f64) -> Vec<Vec<f64>> {
        let (_, hi) = bounds();
        let ker = kernel(s.p[9].exp());
        let mut y = vec![];
        (0..NP)
            .map(|k| {
                if (k == 19 || k == 20) && self.tip.marks.len() < 2 {
                    return vec![0.0; s.y.len()];
                }
                let mut q = s.p;
                let h = if q[k] + FD[k] > hi[k] { -FD[k] } else { FD[k] };
                q[k] += h;
                if k == 9 {
                    self.model(&q, ang, &kernel(q[9].exp()), &mut y);
                } else {
                    self.model(&q, ang, &ker, &mut y);
                }
                (0..y.len())
                    .map(|i| (y[i].min(self.clip) - s.y[i].min(self.clip)) / h / NOISE_HU * self.w[i])
                    .collect()
            })
            .collect()
    }

    fn step(&self, s: &State, jac: &[Vec<f64>], ang: f64, damp: &mut f64, tries: usize) -> Option<State> {
        let wt: Vec<f64> = s.r.iter().map(|x| 1.0 / (1.0 + x * x).sqrt()).collect();
        let mut a = [0.0; NP * NP];
        let mut b = [0.0; NP];
        for i in 0..NP {
            let wj: Vec<f64> = jac[i].iter().zip(&wt).map(|(j, w)| j * w).collect();
            for j in 0..=i {
                let x: f64 = wj.iter().zip(&jac[j]).map(|(a, b)| a * b).sum();
                a[i * NP + j] = x;
                a[j * NP + i] = x;
            }
            b[i] = -wj.iter().zip(&s.r).map(|(a, b)| a * b).sum::<f64>();
        }
        for (k, m, sd) in PRIOR {
            a[k * NP + k] += 1.0 / (sd * sd);
            b[k] -= (s.p[k] - m) / (sd * sd);
        }
        let (lo, hi) = bounds();
        for _ in 0..tries {
            let mut m = a;
            for i in 0..NP {
                m[i * NP + i] = m[i * NP + i] * (1.0 + *damp) + 1e-9;
            }
            if let Some(x) = solve(&m, &b) {
                let q = std::array::from_fn(|k| (s.p[k] + x[k]).clamp(lo[k], hi[k]));
                let t = self.at(q, ang);
                if t.cost < s.cost {
                    *damp *= 0.2;
                    return Some(t);
                }
            }
            *damp = (*damp * 8.0).max(1e-3);
        }
        None
    }

    fn refine(&self, mut s: State, ang: f64, rounds: usize) -> State {
        let mut damp = 1e-2;
        for _ in 0..rounds {
            let j = self.jacobian(&s, ang);
            let Some(t) = self.step(&s, &j, ang, &mut damp, 5) else { break };
            let done = s.cost - t.cost < 2e-3 * s.cost;
            s = t;
            if done {
                break;
            }
        }
        s
    }
}

fn solve(a: &[f64; NP * NP], b: &[f64; NP]) -> Option<[f64; NP]> {
    let mut l = [0.0; NP * NP];
    for i in 0..NP {
        for j in 0..=i {
            let s = a[i * NP + j] - (0..j).map(|k| l[i * NP + k] * l[j * NP + k]).sum::<f64>();
            if i != j {
                l[i * NP + j] = s / l[j * NP + j];
            } else if s > 0.0 {
                l[i * NP + i] = s.sqrt();
            } else {
                return None;
            }
        }
    }
    let mut x = *b;
    for i in 0..NP {
        x[i] = (x[i] - (0..i).map(|k| l[i * NP + k] * x[k]).sum::<f64>()) / l[i * NP + i];
    }
    for i in (0..NP).rev() {
        x[i] = (x[i] - (i + 1..NP).map(|k| l[k * NP + i] * x[k]).sum::<f64>()) / l[i * NP + i];
    }
    Some(x)
}

/// The middle of the most likely range of rotations rather than the highest point.
pub fn middle(post: &[f64]) -> f64 {
    let near = |i: usize, d: i32| post[(i as i32 + d).rem_euclid(360) as usize];
    let around = |i: usize| (-20i32..=20).map(|d| near(i, d)).sum::<f64>();
    let peak = (0..360).max_by(|&a, &b| around(a).total_cmp(&around(b))).unwrap_or(0);
    let (mut c, mut s) = (0.0, 0.0);
    for d in -45i32..=45 {
        let (a, b) = (d as f64).to_radians().sin_cos();
        c += near(peak, d) * b;
        s += near(peak, d) * a;
    }
    (peak as f64 + s.atan2(c).to_degrees()).rem_euclid(360.0) - 180.0
}

pub struct LeadFit {
    pub angle_deg: f64,
    /// Over -180..179 degrees, summing to 1.
    pub posterior: Vec<f64>,
    /// Cost per voxel, and how much of it says nothing.
    pub misfit: f64,
    pub slack: f64,
    pub center_s: f64,
    pub r2: f64,
    /// Furthest distance of the fitted centreline from its chord, in mm.
    pub bend_mm: f64,
}

/// `f.tip` is the lower edge of the lowest contact.
pub fn fit_lead(ct: &Volume, f: &Frame, tip: &Tip) -> Option<LeadFit> {
    let (bottom, top) = tip.span();
    let half = 0.5 * (top + 16.0);
    let mid: [f64; 3] = std::array::from_fn(|k| f.tip[k] + (half - 2.5) * f.d[k]);
    let vc = transform_pt(&ct.inv_affine, mid[0], mid[1], mid[2]);
    let range = |k: usize| {
        let r = ((half + RADIUS) / ct.spacing[k].abs().max(0.2)).ceil();
        ((vc[k] - r).max(0.0) as usize)..((vc[k] + r).max(0.0) as usize + 1).min(ct.shape[k])
    };
    // Work along the voxel axes, in mm: that is how the scanner blurs, and each slice then has one height
    let vsp: [f64; 3] = std::array::from_fn(|k| ct.spacing[k].abs());
    let zero = transform_pt(&ct.inv_affine, 0.0, 0.0, 0.0);
    let turn = |w: &[f64; 3]| -> [f64; 3] {
        let q = transform_pt(&ct.inv_affine, w[0], w[1], w[2]);
        std::array::from_fn(|k| (q[k] - zero[k]) * vsp[k])
    };
    let org = transform_pt(&ct.inv_affine, f.tip[0], f.tip[1], f.tip[2]);
    let fv = Frame { tip: [0.0; 3], d: turn(&f.d), u: turn(&f.u), v: turn(&f.v) };
    // Near the contacts the streaks are strongest and say least about the marker
    let edge = bottom - 2.3;
    let (mut x, mut v, mut w, mut slices) = (vec![], vec![], vec![], vec![]);
    for k in range(2) {
        let z = (k as f64 - org[2]) * vsp[2];
        let mut vox = vec![];
        for j in range(1) {
            for i in range(0) {
                let q = [(i as f64 - org[0]) * vsp[0], (j as f64 - org[1]) * vsp[1], z];
                let dot = |a: &[f64; 3]| q[0] * a[0] + q[1] * a[1] + q[2] * a[2];
                let s = dot(&fv.d);
                if s < -2.5 || s > top + 13.5 || dot(&fv.u).hypot(dot(&fv.v)) > RADIUS {
                    continue;
                }
                let p = transform_pt(&ct.affine, i as f64, j as f64, k as f64);
                vox.push(x.len());
                x.push([q[0], q[1]]);
                v.push(ct.sample_world(p[0], p[1], p[2]) as f64);
                w.push(if s < edge { 0.3 } else { 1.0 });
            }
        }
        if !vox.is_empty() {
            slices.push(Slice { z, vox });
        }
    }
    if x.len() < 300 {
        return None;
    }
    // Several voxels at exactly the same highest value: the scan cuts off brighter metal there
    let high = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let clip = if v.iter().filter(|&&x| x > high - 1.0).count() >= 4 { high - 10.0 } else { f64::INFINITY };
    v.iter_mut().for_each(|x| *x = x.min(clip));
    let sc = Scene {
        f: &fv,
        tip,
        x,
        v,
        w,
        slices,
        clip,
        exp: (0..=9 * 128).map(|i| (-(i as f64) / 128.0).exp()).collect(),
        views: (0..VIEWS).map(|i| (i as f64 * PI / VIEWS as f64).sin_cos()).collect(),
    };
    let mut p0 = [0.0; NP];
    let start = [0.6f64.ln(), (0.55 * vsp[2]).clamp(0.3, 0.9).ln(), 800.0, 0.0, 1500.0, 1200.0, 30.0, -20.0, 1.5, 0.5, 0.0, 0.0, 1.0];
    p0[9..].copy_from_slice(&start);

    // Solve fully at six rotations, then walk between them with the slopes found there
    const NODES: usize = 6;
    const FINE: usize = 5;
    let mut cost = [f64::INFINITY; 360 / FINE];
    let mut best: Option<(State, f64)> = None;
    let mut from = p0;
    for n in 0..NODES {
        let deg = -180.0 + (n * 360 / NODES) as f64;
        let a = deg.to_radians();
        let s = sc.refine(sc.at(from, a), a, if n == 0 { 16 } else { 8 });
        from = s.p;
        let jac = sc.jacobian(&s, a);
        for dir in [1.0, -1.0] {
            let mut at = s.clone();
            for i in 0..=(180 / NODES / FINE) {
                let d = deg + dir * (i * FINE) as f64;
                if i > 0 {
                    let a = d.to_radians();
                    at = sc.at(at.p, a);
                    let mut damp = 1e-2;
                    if let Some(t) = sc.step(&at, &jac, a, &mut damp, 2) {
                        at = t;
                    }
                }
                let k = ((d + 540.0).rem_euclid(360.0) / FINE as f64).round() as usize % cost.len();
                cost[k] = cost[k].min(at.cost);
                if best.as_ref().is_none_or(|b| at.cost < b.0.cost) {
                    best = Some((at.clone(), d));
                }
            }
        }
    }
    // Settle around the best rotation, where the slopes of a far node are least reliable
    let (s, d0) = best?;
    let mut last = (sc.refine(s, d0.to_radians(), 8), d0);
    let jac = sc.jacobian(&last.0, d0.to_radians());
    let centre = last.0.clone();
    for dir in [1.0, -1.0] {
        let mut at = centre.clone();
        for i in 0..=8 {
            let d = d0 + dir * (i * FINE) as f64;
            let a = d.to_radians();
            if i > 0 {
                at = sc.at(at.p, a);
                let mut damp = 1e-2;
                for _ in 0..2 {
                    if let Some(t) = sc.step(&at, &jac, a, &mut damp, 2) {
                        at = t;
                    }
                }
            }
            let k = ((d + 540.0).rem_euclid(360.0) / FINE as f64).round() as usize % cost.len();
            cost[k] = cost[k].min(at.cost);
            if at.cost < last.0.cost {
                last = (at.clone(), d);
            }
        }
    }

    let s = &last.0;
    let mean = sc.v.iter().sum::<f64>() / sc.v.len() as f64;
    let tot: f64 = sc.v.iter().map(|v| (v - mean).powi(2)).sum();
    let sse: f64 = sc.v.iter().zip(&s.y).map(|(v, y)| (y.min(clip) - v).powi(2)).sum();
    let r2 = 1.0 - sse / tot.max(1e-9);
    let slack = allowance(1.0 - r2);

    let low = cost.iter().copied().fold(f64::INFINITY, f64::min);
    let n = cost.len();
    let mut post: Vec<f64> = (0..360)
        .map(|i| {
            let (k, t) = (i / FINE, (i % FINE) as f64 / FINE as f64);
            let c = cost[k] * (1.0 - t) + cost[(k + 1) % n] * t;
            (-0.5 * (c - low) / slack).exp()
        })
        .collect();
    let sum: f64 = post.iter().sum();
    post.iter_mut().for_each(|p| *p /= sum);
    let angle = middle(&post);

    let curve = |t: f64, o: usize| {
        let q = (t - 12.0) / 14.0;
        s.p[o] + q * (s.p[o + 1] + q * (s.p[o + 2] + q * s.p[o + 3]))
    };
    let bend_mm = (0..=12)
        .map(|i| {
            let t = i as f64 / 12.0;
            let e = |o: usize| curve(21.0 * t, o) - (1.0 - t) * curve(0.0, o) - t * curve(21.0, o);
            e(0).hypot(e(4))
        })
        .fold(0.0, f64::max);
    Some(LeadFit {
        angle_deg: angle,
        posterior: post,
        misfit: low / sc.v.len() as f64,
        slack: slack / sc.v.len() as f64,
        center_s: 0.5 * (bottom + top) + s.p[8],
        r2,
        bend_mm,
    })
}
