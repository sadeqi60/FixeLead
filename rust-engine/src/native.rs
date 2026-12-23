//! Surfaces in the patient's own space: head, skull, brain and deep structures, and how well the brain mapping puts
//! the template's structures onto the patient's.

use crate::leads::Mapping;
use crate::orientation::map_mni_to_ct_world;
use crate::volume::{transform_pt, MemoryOrder, Volume};
use crate::vta::{surface_mesh, Grid};

/// What counts as inside.
pub enum Tissue<'a> {
    /// Voxels whose label is in the bit mask.
    Labels(u32),
    /// Everything enclosed by tissue above the threshold.
    Filled(f32),
    /// The largest connected part above the threshold and outside the labelled brain (volume and scene matrix).
    Bone(f32, Option<(&'a Volume, &'a [f64; 16])>),
}

fn voxel_index(v: &Volume, m: &[f64; 16], p: [f64; 3]) -> [f64; 3] {
    let w = transform_pt(m, p[0], p[1], p[2]);
    transform_pt(&v.inv_affine, w[0], w[1], w[2])
}

fn label_at(v: &Volume, x: i64, y: i64, z: i64) -> u32 {
    let [nx, ny, nz] = v.shape.map(|n| n as i64);
    if x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz {
        return 0;
    }
    let i = match v.order {
        MemoryOrder::F => x + nx * (y + ny * z),
        MemoryOrder::C => (x * ny + y) * nz + z,
    };
    v.data[i as usize] as u32
}

fn nearest_label(v: &Volume, q: [f64; 3]) -> u32 {
    let [x, y, z] = q.map(|c| (c + 0.5).floor() as i64);
    label_at(v, x, y, z)
}

/// Share of the eight voxels around `q` that carry a wanted label, weighted by distance.
fn label_share(v: &Volume, q: [f64; 3], mask: u32) -> f32 {
    let base = q.map(f64::floor);
    let mut sum = 0.0;
    for c in 0..8 {
        let mut w = 1.0;
        let mut at = [0i64; 3];
        for d in 0..3 {
            let up = (c >> d & 1) as f64;
            let t = q[d] - base[d];
            w *= if up > 0.0 { t } else { 1.0 - t };
            at[d] = (base[d] + up) as i64;
        }
        if w > 0.0 && mask >> label_at(v, at[0], at[1], at[2]).min(31) & 1 == 1 {
            sum += w;
        }
    }
    sum as f32
}

/// Gaussian smoothing with `sigma` in grid cells. Outside the box counts as empty.
fn blur(g: &Grid, f: &mut [f32], sigma: f64) {
    if sigma <= 0.0 {
        return;
    }
    let r = (3.0 * sigma).ceil() as usize;
    let mut k: Vec<f32> = (0..=2 * r).map(|i| (-0.5 * ((i as f64 - r as f64) / sigma).powi(2)).exp() as f32).collect();
    let total: f32 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= total);
    let n = [g.nx, g.ny, g.nz];
    let step = [1, g.nx, g.nx * g.ny];
    for d in 0..3 {
        let (e, h) = ((d + 1) % 3, (d + 2) % 3);
        let mut line = vec![0.0f32; n[d] + 2 * r];
        for a in 0..n[e] {
            for b in 0..n[h] {
                let o = a * step[e] + b * step[h];
                for i in 0..n[d] {
                    line[i + r] = f[o + i * step[d]];
                }
                for i in 0..n[d] {
                    f[o + i * step[d]] = line[i..].iter().zip(&k).map(|(v, w)| v * w).sum();
                }
            }
        }
    }
}

/// Everything reachable from `seed` through cells where `open` holds (six neighbours).
fn flood(g: &Grid, seed: usize, open: impl Fn(usize) -> bool, seen: &mut [bool]) -> Vec<usize> {
    if seen[seed] || !open(seed) {
        return Vec::new();
    }
    seen[seed] = true;
    let mut found = vec![seed];
    let (plane, n) = (g.nx * g.ny, g.len());
    let mut at = 0;
    while at < found.len() {
        let i = found[at];
        at += 1;
        let (x, y) = (i % g.nx, i / g.nx % g.ny);
        let near = [
            (x > 0, i.wrapping_sub(1)),
            (x + 1 < g.nx, i + 1),
            (y > 0, i.wrapping_sub(g.nx)),
            (y + 1 < g.ny, i + g.nx),
            (i >= plane, i.wrapping_sub(plane)),
            (i + plane < n, i + plane),
        ];
        for (ok, j) in near {
            if ok && !seen[j] && open(j) {
                seen[j] = true;
                found.push(j);
            }
        }
    }
    found
}

fn keep_largest(g: &Grid, on: &mut [bool]) {
    let mut seen = vec![false; g.len()];
    let mut best: Vec<usize> = Vec::new();
    for s in 0..g.len() {
        let part = flood(g, s, |i| on[i], &mut seen);
        if part.len() > best.len() {
            best = part;
        }
    }
    on.fill(false);
    best.into_iter().for_each(|i| on[i] = true);
}

fn as_field(on: &[bool]) -> Vec<f32> {
    on.iter().map(|&b| b as u8 as f32).collect()
}

/// Closed surface of a tissue on a grid of `h` mm over the scene box `lo`..`hi`. `m` maps the scene to the scan.
pub fn tissue_surface(v: &Volume, m: &[f64; 16], tissue: Tissue, lo: [f64; 3], hi: [f64; 3], h: f64, sigma_mm: f64) -> (Vec<f32>, Vec<u32>) {
    let pad = 4.0;
    let n: [usize; 3] = std::array::from_fn(|d| ((hi[d] - lo[d]) / h + 2.0 * pad).ceil() as usize + 1);
    let g = Grid { nx: n[0], ny: n[1], nz: n[2], h, o: lo.map(|c| c - pad * h), a: 0.0 };
    let each = |f: &dyn Fn([f64; 3]) -> f32| {
        let mut out = Vec::with_capacity(g.len());
        for k in 0..g.nz {
            for j in 0..g.ny {
                for i in 0..g.nx {
                    out.push(f([g.o[0] + i as f64 * h, g.o[1] + j as f64 * h, g.o[2] + k as f64 * h]));
                }
            }
        }
        out
    };
    let value = |p: [f64; 3]| {
        let q = voxel_index(v, m, p);
        v.sample_voxel(q[0], q[1], q[2])
    };
    let mut level = 0.5;
    let mut field = match tissue {
        Tissue::Labels(mask) => each(&|p| label_share(v, voxel_index(v, m, p), mask)),
        Tissue::Filled(t) => {
            let mut on: Vec<bool> = each(&value).into_iter().map(|x| x > t).collect();
            keep_largest(&g, &mut on);
            // Close gaps up to about 1 cm, so that air spaces near the skin do not open the inside
            let mut near = as_field(&on);
            blur(&g, &mut near, 4.0 / h);
            let mut outside = vec![false; g.len()];
            flood(&g, 0, |i| near[i] < 0.5 && !on[i], &mut outside);
            let inside: Vec<bool> = outside.iter().map(|o| !o).collect();
            level = 0.55;
            as_field(&inside)
        }
        Tissue::Bone(t, brain) => {
            let in_brain = |p| brain.is_some_and(|(l, lm)| nearest_label(l, voxel_index(l, lm, p)) != 0);
            let mut on: Vec<bool> = each(&|p| (value(p) > t && !in_brain(p)) as u8 as f32).into_iter().map(|x| x > 0.0).collect();
            keep_largest(&g, &mut on);
            as_field(&on)
        }
    };
    blur(&g, &mut field, sigma_mm / h);
    field.iter_mut().for_each(|f| *f -= level);
    surface_mesh(&g, &field)
}

/// For each label: volume in mm³ of the patient's, the mapped template's and their shared part, then the distance in mm
/// between the two centers. `scan` takes the scene to `v`, `map` takes template positions to the scene. Volumes are
/// counted on the template's grid.
pub fn label_agreement(v: &Volume, scan: &[f64; 16], template: &Volume, map: &Mapping, labels: usize, step: f64) -> Vec<f64> {
    let mut acc = vec![[0.0f64; 9]; labels]; // template count and sum of positions, patient's, shared count
    let last = template.shape.map(|n| (n - 1) as f64);
    let ends = [[0.0; 3], last].map(|c| transform_pt(&template.affine, c[0], c[1], c[2]));
    let lo: [f64; 3] = std::array::from_fn(|d| ends[0][d].min(ends[1][d]));
    let n: [usize; 3] = std::array::from_fn(|d| ((ends[0][d] - ends[1][d]).abs() / step) as usize + 1);
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                let p = [lo[0] + i as f64 * step, lo[1] + j as f64 * step, lo[2] + k as f64 * step];
                let a = nearest_label(template, transform_pt(&template.inv_affine, p[0], p[1], p[2])) as usize;
                let s = map_mni_to_ct_world(map.matrix, map.warp, map.nudge, p[0], p[1], p[2]);
                let b = nearest_label(v, voxel_index(v, scan, s)) as usize;
                for (l, o) in [(a, 0), (b, 4)] {
                    if l > 0 && l < labels {
                        acc[l][o] += 1.0;
                        (0..3).for_each(|d| acc[l][o + 1 + d] += s[d]);
                    }
                }
                if a == b && a < labels {
                    acc[a][8] += 1.0;
                }
            }
        }
    }
    let cell = step.powi(3);
    acc.iter()
        .flat_map(|r| {
            let gap = (0..3).map(|d| (r[1 + d] / r[0] - r[5 + d] / r[4]).powi(2)).sum::<f64>().sqrt();
            [r[4] * cell, r[0] * cell, r[8] * cell, gap]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: [f64; 16] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];

    fn ball(r: f64, c: [f64; 3], hollow: f64) -> Volume {
        let n = 48;
        let mut data = vec![0.0f32; n * n * n];
        for (i, v) in data.iter_mut().enumerate() {
            let p = [i % n, i / n % n, i / (n * n)];
            let d = (0..3).map(|k| (p[k] as f64 - c[k]).powi(2)).sum::<f64>().sqrt();
            *v = (d <= r && d >= hollow) as u8 as f32;
        }
        Volume::from_raw([n; 3], [1.0; 3], ID, data, MemoryOrder::F, 0.0, 1.0, 0.0, 1.0)
    }

    /// Volume enclosed by a mesh; positive when the triangles face outward.
    fn enclosed(p: &[f32], t: &[u32]) -> f64 {
        let at = |i: u32| std::array::from_fn::<f64, 3, _>(|d| p[3 * i as usize + d] as f64);
        let six = |f: &[u32]| {
            let (a, b, c) = (at(f[0]), at(f[1]), at(f[2]));
            a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])
        };
        t.chunks(3).map(six).sum::<f64>() / 6.0
    }

    #[test]
    fn surfaces_keep_the_true_size() {
        let truth = 4.0 / 3.0 * std::f64::consts::PI * 14f64.powi(3);
        let near = |(p, t): (Vec<f32>, Vec<u32>), tol: f64| {
            let v = enclosed(&p, &t);
            assert!((v / truth - 1.0).abs() < tol, "{v} mm3, expected {truth}");
        };
        let (lo, hi) = ([0.0; 3], [47.0; 3]);
        near(tissue_surface(&ball(14.0, [24.0; 3], 0.0), &ID, Tissue::Labels(2), lo, hi, 1.0, 0.8), 0.08);
        // A hollow shell counts as filled
        near(tissue_surface(&ball(14.0, [24.0; 3], 11.0), &ID, Tissue::Filled(0.5), lo, hi, 1.5, 1.5), 0.15);
    }

    #[test]
    fn agreement_finds_a_known_shift() {
        let (a, b) = (ball(8.0, [24.0; 3], 0.0), ball(8.0, [27.0, 24.0, 24.0], 0.0));
        let r = label_agreement(&b, &ID, &a, &Mapping { matrix: &ID, warp: None, nudge: None }, 2, 1.0);
        assert!((r[7] - 3.0).abs() < 0.05, "{r:?}");
        let moved = [1.0, 0.0, 0.0, 3.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let r = label_agreement(&b, &ID, &a, &Mapping { matrix: &moved, warp: None, nudge: None }, 2, 1.0);
        assert!(r[7] < 0.01 && (r[6] / r[5] - 1.0).abs() < 0.01, "{r:?}");
    }
}
