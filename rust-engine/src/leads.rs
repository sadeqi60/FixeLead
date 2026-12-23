//! Automatic lead reconstruction from a post-operative CT (bright metal) or MRI (dark susceptibility void).

use crate::orientation::{lead_orthonormal_basis, map_mni_to_ct_world, WarpNudge};
use crate::volume::{Volume, WarpField};

/// MNI position and weight of one voxel that may belong to a lead.
type Point = [f64; 4];

#[derive(Clone, Copy, Debug)]
pub struct LeadFit {
    pub tip: [f64; 3],
    pub ring_deg: f64,
    pub arc_deg: f64,
    pub n_voxels: usize,
    /// False when no clean straight shaft was found and every bright voxel was used.
    pub robust: bool,
    pub tip_shift_mm: Option<f64>,
}

pub struct LeadScan {
    pub left: Option<LeadFit>,
    pub right: Option<LeadFit>,
    pub left_count: usize,
    pub right_count: usize,
    /// Every candidate voxel (x, y, z), for display.
    pub points: Vec<f32>,
}

/// Where the patient's scan is sampled for a point in MNI space.
pub struct Mapping<'a> {
    pub matrix: &'a [f64; 16],
    pub warp: Option<&'a WarpField>,
    pub nudge: Option<&'a WarpNudge>,
}

impl Mapping<'_> {
    fn sample(&self, vol: &Volume, x: f64, y: f64, z: f64) -> f64 {
        let p = map_mni_to_ct_world(self.matrix, self.warp, self.nudge, x, y, z);
        vol.sample_world(p[0], p[1], p[2]) as f64
    }
}

/// Round half up.
fn round_to(v: f64, per_unit: f64) -> f64 {
    (v * per_unit + 0.5).floor() / per_unit
}

fn norm3(x: f64, y: f64, z: f64) -> f64 {
    (x * x + y * y + z * z).sqrt()
}

/// Weighted principal axis of the points, turned to run from the deep tip to the entry.
fn fit_pca(points: &[Point]) -> Option<LeadFit> {
    if points.len() < 8 {
        return None;
    }
    let (mut m, mut w_sum) = ([0.0; 3], 0.0);
    for p in points {
        for k in 0..3 {
            m[k] += p[k] * p[3];
        }
        w_sum += p[3];
    }
    m = m.map(|v| v / w_sum);
    let mut c = [[0.0; 3]; 3];
    for p in points {
        let d = [p[0] - m[0], p[1] - m[1], p[2] - m[2]];
        for i in 0..3 {
            for j in 0..3 {
                c[i][j] += p[3] * d[i] * d[j];
            }
        }
    }
    let mut v = [0.0, 0.4, 0.9];
    for _ in 0..25 {
        let n: [f64; 3] = std::array::from_fn(|i| c[i][0] * v[0] + c[i][1] * v[1] + c[i][2] * v[2]);
        let len = norm3(n[0], n[1], n[2]);
        v = n.map(|x| x / if len > 0.0 { len } else { 1.0 });
    }
    let mut t: Vec<f64> =
        points.iter().map(|p| (p[0] - m[0]) * v[0] + (p[1] - m[1]) * v[1] + (p[2] - m[2]) * v[2]).collect();
    t.sort_by(f64::total_cmp);
    let at = |q: f64| t[(t.len() as f64 * q) as usize];
    let end = |s: f64| [m[0] + v[0] * s, m[1] + v[1] * s, m[2] + v[2] * s];
    // The tip is the end closer to the core of the brain, for frontal and suboccipital approaches alike.
    let core = |e: [f64; 3]| norm3(e[0], e[1] + 25.0, e[2] + 15.0);
    let (lo, hi) = (end(at(0.04)), end(at(0.96)));
    let mut tip = lo;
    if core(hi) < core(lo) {
        v = v.map(|x| -x);
        tip = hi;
    }
    Some(LeadFit {
        tip: tip.map(|x| round_to(x, 10.0)),
        ring_deg: round_to(v[2].atan2(v[1]).to_degrees(), 1.0).clamp(-180.0, 180.0),
        arc_deg: round_to(v[0].clamp(-1.0, 1.0).asin().to_degrees(), 1.0).clamp(-85.0, 85.0),
        n_voxels: points.len(),
        robust: false,
        tip_shift_mm: None,
    })
}

/// Deterministic RANSAC line search. It rejects extension wires, loops, skull and dental metal, keeps the longest
/// contiguous straight run, and returns None when there is no straight run of at least 8 mm.
fn select_inliers(points: &[Point], radius_mm: f64) -> Option<Vec<Point>> {
    const MIN_LEN_MM: f64 = 8.0;
    const MAX_GAP_MM: f64 = 2.5;
    let n = points.len();
    if n < 8 {
        return None;
    }
    let mut seed = 1234567u64;
    let mut pick = || {
        seed = seed * 16807 % 2147483647;
        points[(seed as f64 / 2147483647.0 * n as f64) as usize]
    };
    let r2 = radius_mm * radius_mm;
    // Position along the line when the point is close enough to it
    let along = |p: &Point, a: &Point, u: &[f64; 3]| {
        let d = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
        let t = d[0] * u[0] + d[1] * u[1] + d[2] * u[2];
        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - t * t < r2).then_some(t)
    };
    let mut best: Option<(usize, Point, [f64; 3])> = None;
    for _ in 0..(n * 25).min(2500) {
        let (a, b) = (pick(), pick());
        let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let len = norm3(d[0], d[1], d[2]);
        if len < MIN_LEN_MM {
            continue;
        }
        let u = d.map(|x| x / len);
        let score = points.iter().filter(|p| along(p, &a, &u).is_some()).count();
        if best.map_or(true, |b| score > b.0) {
            best = Some((score, a, u));
        }
    }
    let (_, a, u) = best?;
    let mut inl: Vec<(f64, Point)> = points.iter().filter_map(|p| along(p, &a, &u).map(|t| (t, *p))).collect();
    inl.sort_by(|x, y| x.0.total_cmp(&y.0));
    let (mut run, mut start) = (0..0, 0);
    for i in 1..=inl.len() {
        if i == inl.len() || inl[i].0 - inl[i - 1].0 > MAX_GAP_MM {
            if i - start > run.len() {
                run = start..i;
            }
            start = i;
        }
    }
    let run = &inl[run];
    if run.len() < 8 || run[run.len() - 1].0 - run[0].0 < MIN_LEN_MM {
        return None;
    }
    Some(run.iter().map(|q| q.1).collect())
}

/// Walk the region that can hold subcortical and cerebellar leads. `weigh` returns the weight of a candidate voxel.
fn scan(step: f64, z_max: f64, mut weigh: impl FnMut(f64, f64, f64) -> Option<f64>) -> [Vec<Point>; 3] {
    let mut out = [Vec::new(), Vec::new(), Vec::new()];
    let mut x = -30.0;
    while x <= 30.0 {
        let mut y = -72.0;
        while y <= 16.0 {
            let mut z = -46.0;
            while z <= z_max {
                if let Some(w) = weigh(x, y, z) {
                    let p = [x, y, z, w];
                    if x < -2.0 {
                        out[0].push(p);
                    } else if x > 2.0 {
                        out[1].push(p);
                    }
                    out[2].push(p);
                }
                z += step;
            }
            y += step;
        }
        x += step;
    }
    out
}

fn finish([left, right, all]: [Vec<Point>; 3], fit: impl Fn(&[Point]) -> Option<LeadFit>) -> LeadScan {
    LeadScan {
        left: fit(&left),
        right: fit(&right),
        left_count: left.len(),
        right_count: right.len(),
        points: all.iter().flat_map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect(),
    }
}

/// Move the tip along the shaft to where the intensity falls to half of the shaft median: metal blooms past the
/// physical tip. Searches +-4 mm.
fn refine_tip(fit: LeadFit, vol: &Volume, map: &Mapping) -> LeadFit {
    let (d, _, _) = lead_orthonormal_basis(fit.ring_deg, fit.arc_deg);
    let at = |s: f64| map.sample(vol, fit.tip[0] + d[0] * s, fit.tip[1] + d[1] * s, fit.tip[2] + d[2] * s);
    let mut shaft: Vec<f64> = (0..13).map(|i| at(3.0 + 0.5 * i as f64)).collect();
    shaft.sort_by(f64::total_cmp);
    let background = at(-6.0);
    let half = background + 0.5 * (shaft[6] - background);
    for i in 0..=80 {
        let s = -4.0 + 0.1 * i as f64;
        if at(s) >= half {
            let tip = std::array::from_fn(|k| round_to(fit.tip[k] + d[k] * s, 10.0));
            return LeadFit { tip, tip_shift_mm: Some(round_to(s, 10.0)), ..fit };
        }
    }
    fit
}

pub fn reconstruct_ct(ct: &Volume, map: &Mapping, threshold_hu: f64, refine: bool) -> LeadScan {
    let points = scan(0.9, 24.0, |x, y, z| {
        let hu = map.sample(ct, x, y, z);
        (hu >= threshold_hu).then_some(hu - threshold_hu + 100.0)
    });
    finish(points, |pts| {
        let inl = select_inliers(pts, 1.3);
        let mut fit = fit_pca(inl.as_deref().unwrap_or(pts))?;
        if let Some(inl) = &inl {
            // Refit on the rigid 18.5 mm nearest the tip, so that wire curvature near the burr hole and bending of the
            // MNI warp do not twist the axis of the contacts and marker.
            let (d, _, _) = lead_orthonormal_basis(fit.ring_deg, fit.arc_deg);
            let distal: Vec<Point> = inl
                .iter()
                .filter(|p| {
                    let s = (p[0] - fit.tip[0]) * d[0] + (p[1] - fit.tip[1]) * d[1] + (p[2] - fit.tip[2]) * d[2];
                    (-2.5..=18.5).contains(&s)
                })
                .copied()
                .collect();
            if distal.len() >= 14 {
                // With extended HU, weigh the metal core over its blooming halo
                let max_w = distal.iter().map(|p| p[3]).fold(0.0, f64::max);
                let floor = if max_w > 4000.0 { max_w * 0.16 } else { 0.0 };
                let core: Vec<Point> = if floor > 0.0 {
                    let near = distal.iter().filter(|p| p[3] >= floor);
                    near.map(|p| [p[0], p[1], p[2], (p[3] - floor + 100.0).min(18000.0)]).collect()
                } else {
                    distal.clone()
                };
                if let Some(d_fit) = fit_pca(if core.len() >= 12 { &core } else { &distal }) {
                    fit = LeadFit { n_voxels: fit.n_voxels, ..d_fit };
                }
            }
        }
        fit.robust = inl.is_some();
        Some(if refine { refine_tip(fit, ct, map) } else { fit })
    })
}

/// `pre` is the pre-operative MRI with its MNI matrix. When given, voxels that were already dark are left out.
pub fn reconstruct_mri(post: &Volume, map: &Mapping, pre: Option<(&Volume, &[f64; 16])>, cutoff: f64) -> LeadScan {
    let unit = |v: f64, vol: &Volume| {
        ((v - vol.p2 as f64) / (vol.p98 as f64 - vol.p2 as f64).max(1e-5)).clamp(0.0, 1.0)
    };
    let points = scan(0.8, 26.0, |x, y, z| {
        let after = unit(map.sample(post, x, y, z), post);
        if after > cutoff {
            return None;
        }
        let Some((pre, matrix)) = pre else { return Some(cutoff - after + 0.05) };
        let before = unit(Mapping { matrix, ..*map }.sample(pre, x, y, z), pre);
        (before >= 0.28 && before - after >= 0.25).then_some(before - after)
    });
    finish(points, |pts| {
        let inl = select_inliers(pts, 1.6);
        let fit = fit_pca(inl.as_deref().unwrap_or(pts))?;
        Some(LeadFit { robust: inl.is_some(), ..fit })
    })
}
