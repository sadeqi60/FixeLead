//! Native Rust Elastix-Style Cubic B-Spline FFD + Adaptive Stochastic Gradient Descent (ASGD)
//! Reference: Klein et al., IEEE TMI (2009, 2010) — Elastix toolbox
//!
//! Algorithm:
//!   - Multi-resolution Cubic B-Spline Free-Form Deformation (FFD) control-point lattice (6^3 -> 10^3 knots)
//!   - Exact uniform cubic B-spline basis functions B_0..B_3
//!   - Adaptive Stochastic Gradient Descent (ASGD) with Robbins-Monro time-step adaptation
//!   - LNCC + 3D Bending-Energy (Laplacian) smoothness regularization on the control lattice

use crate::volume::{
    compute_lncc_gradient_3d, compute_lncc_score_3d, finalize_warp_field, gaussian_smooth_3d,
    sample_roi_pair, warp_image_3d, Volume, WarpField,
};

#[derive(Clone, Debug)]
pub struct ElastixConfig {
    pub grid_n: usize,
    pub spacing_mm: f64,
    pub center: [f64; 3],
    pub coarse_ctrl: usize,
    pub fine_ctrl: usize,
    pub coarse_iters: usize,
    pub fine_iters: usize,
    pub step_a: f32,
    pub bending_weight: f32,
    pub clamp_mm: f32,
}

impl Default for ElastixConfig {
    fn default() -> Self {
        Self {
            grid_n: 48,
            spacing_mm: 2.8,
            center: [0.0, -20.0, 4.0],
            coarse_ctrl: 8,
            fine_ctrl: 13,
            coarse_iters: 26,
            fine_iters: 24,
            step_a: 2.8,
            bending_weight: 0.025,
            clamp_mm: 14.0,
        }
    }
}

pub struct ElastixResult {
    pub warp_field: WarpField,
    pub lncc_before: f32,
    pub lncc_after: f32,
    pub max_disp_mm: f64,
    pub mean_subcortex_disp_mm: f64,
}

#[inline(always)]
fn bspline_basis3(u: f32) -> [f32; 4] {
    let om = 1.0 - u;
    let u2 = u * u;
    let u3 = u2 * u;
    [
        (om * om * om) / 6.0,
        (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0,
        (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0,
        u3 / 6.0,
    ]
}

/// Evaluate dense N^3 displacement field from a C^3 cubic B-spline control-point lattice.
fn eval_bspline_ffd(
    cx: &[f32],
    cy: &[f32],
    cz: &[f32],
    c: usize,
    n: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let nv = n * n * n;
    let nn = n * n;
    let cc = c * c;
    let mut ux = vec![0.0f32; nv];
    let mut uy = vec![0.0f32; nv];
    let mut uz = vec![0.0f32; nv];

    let span = (c as f32 - 3.0).max(1.0);
    let inv_n = span / (n as f32 - 1.0).max(1.0);

    // Precompute 1D B-spline weights and base indices along each axis
    let mut base_idx = vec![0usize; n];
    let mut b_w = vec![[0.0f32; 4]; n];
    for i in 0..n {
        let s = i as f32 * inv_n;
        let k = (s.floor() as usize).min(c.saturating_sub(4));
        let u = (s - k as f32).clamp(0.0, 1.0);
        base_idx[i] = k;
        b_w[i] = bspline_basis3(u);
    }

    for ix in 0..n {
        let kx = base_idx[ix];
        let wx = b_w[ix];
        for iy in 0..n {
            let ky = base_idx[iy];
            let wy = b_w[iy];
            let row_base = ix * nn + iy * n;
            for iz in 0..n {
                let kz = base_idx[iz];
                let wz = b_w[iz];
                let mut sx = 0.0f32;
                let mut sy = 0.0f32;
                let mut sz = 0.0f32;
                for a in 0..4 {
                    let cxa = (kx + a) * cc;
                    let wa = wx[a];
                    for b in 0..4 {
                        let cya = cxa + (ky + b) * c;
                        let wab = wa * wy[b];
                        for d in 0..4 {
                            let w = wab * wz[d];
                            let ci = cya + (kz + d);
                            sx += w * cx[ci];
                            sy += w * cy[ci];
                            sz += w * cz[ci];
                        }
                    }
                }
                let idx = row_base + iz;
                ux[idx] = sx;
                uy[idx] = sy;
                uz[idx] = sz;
            }
        }
    }
    (ux, uy, uz)
}

/// Project dense voxel gradient onto the C^3 B-spline control lattice using B-spline transpose
/// (stochastic strided subsampling for ASGD speed) + 3D bending energy Laplacian penalty.
fn project_grad_to_ctrl(
    gx: &[f32],
    gy: &[f32],
    gz: &[f32],
    cx: &[f32],
    cy: &[f32],
    cz: &[f32],
    c: usize,
    n: usize,
    iter: usize,
    bending_weight: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let nc = c * c * c;
    let cc = c * c;
    let nn = n * n;
    let mut dcx = vec![0.0f32; nc];
    let mut dcy = vec![0.0f32; nc];
    let mut dcz = vec![0.0f32; nc];
    let mut wsum = vec![0.0f32; nc];

    let span = (c as f32 - 3.0).max(1.0);
    let inv_n = span / (n as f32 - 1.0).max(1.0);

    // Deterministic quasi-random phase shift per ASGD iteration (stride 2 -> 8x speedup)
    let ox = iter % 2;
    let oy = (iter / 2) % 2;
    let oz = (iter / 4) % 2;

    let mut ix = ox;
    while ix < n {
        let sx = ix as f32 * inv_n;
        let kx = (sx.floor() as usize).min(c.saturating_sub(4));
        let wx = bspline_basis3((sx - kx as f32).clamp(0.0, 1.0));
        let mut iy = oy;
        while iy < n {
            let sy = iy as f32 * inv_n;
            let ky = (sy.floor() as usize).min(c.saturating_sub(4));
            let wy = bspline_basis3((sy - ky as f32).clamp(0.0, 1.0));
            let row = ix * nn + iy * n;
            let mut iz = oz;
            while iz < n {
                let sz = iz as f32 * inv_n;
                let kz = (sz.floor() as usize).min(c.saturating_sub(4));
                let wz = bspline_basis3((sz - kz as f32).clamp(0.0, 1.0));
                let idx = row + iz;
                let vx = gx[idx];
                let vy = gy[idx];
                let vz = gz[idx];
                if vx.abs() + vy.abs() + vz.abs() > 1e-6 {
                    for a in 0..4 {
                        let cxa = (kx + a) * cc;
                        let wa = wx[a];
                        for b in 0..4 {
                            let cya = cxa + (ky + b) * c;
                            let wab = wa * wy[b];
                            for d in 0..4 {
                                let w = wab * wz[d];
                                let ci = cya + (kz + d);
                                dcx[ci] += w * vx;
                                dcy[ci] += w * vy;
                                dcz[ci] += w * vz;
                                wsum[ci] += w;
                            }
                        }
                    }
                }
                iz += 2;
            }
            iy += 2;
        }
        ix += 2;
    }

    for i in 0..nc {
        if wsum[i] > 1e-4 {
            let inv = 1.0 / wsum[i];
            dcx[i] *= inv;
            dcy[i] *= inv;
            dcz[i] *= inv;
        }
    }

    // Add 3D Bending-Energy (discrete Laplacian) regularization gradient
    if bending_weight > 0.0 && c > 2 {
        for x in 1..(c - 1) {
            for y in 1..(c - 1) {
                for z in 1..(c - 1) {
                    let i = x * cc + y * c + z;
                    let lap_x = cx[i - cc] + cx[i + cc] + cx[i - c] + cx[i + c] + cx[i - 1] + cx[i + 1] - 6.0 * cx[i];
                    let lap_y = cy[i - cc] + cy[i + cc] + cy[i - c] + cy[i + c] + cy[i - 1] + cy[i + 1] - 6.0 * cy[i];
                    let lap_z = cz[i - cc] + cz[i + cc] + cz[i - c] + cz[i + c] + cz[i - 1] + cz[i + 1] - 6.0 * cz[i];
                    dcx[i] += bending_weight * lap_x;
                    dcy[i] += bending_weight * lap_y;
                    dcz[i] += bending_weight * lap_z;
                }
            }
        }
    }

    (dcx, dcy, dcz)
}

fn resample_ctrl_lattice(src: &[f32], c_old: usize, c_new: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; c_new * c_new * c_new];
    let ratio = (c_old as f32 - 1.0) / (c_new as f32 - 1.0).max(1.0);
    let cc_new = c_new * c_new;
    for x in 0..c_new {
        let fx = x as f32 * ratio;
        for y in 0..c_new {
            let fy = y as f32 * ratio;
            for z in 0..c_new {
                let fz = z as f32 * ratio;
                dst[x * cc_new + y * c_new + z] =
                    crate::volume::trilinear_grid_3d(src, c_old, fx, fy, fz);
            }
        }
    }
    dst
}

fn run_asgd_level(
    fix: &[f32],
    mov: &[f32],
    n: usize,
    c: usize,
    cx: &mut [f32],
    cy: &mut [f32],
    cz: &mut [f32],
    iters: usize,
    step_a: f32,
    bending_weight: f32,
) -> (f32, f32) {
    let nc = c * c * c;
    let mut prev_gx = vec![0.0f32; nc];
    let mut prev_gy = vec![0.0f32; nc];
    let mut prev_gz = vec![0.0f32; nc];
    let mut t_k = 0.0f32;
    let big_a = 12.0f32;
    let alpha = 0.602f32;
    let mut lncc_init = 0.0f32;
    let reg_w = 0.0001f32;
    let mut best_cx = cx.to_vec();
    let mut best_cy = cy.to_vec();
    let mut best_cz = cz.to_vec();
    let mut best_obj = f32::NEG_INFINITY;
    let mut best_lncc = 0.0f32;

    for it in 0..iters {
        let (ux, uy, uz) = eval_bspline_ffd(cx, cy, cz, c, n);
        let warped = warp_image_3d(mov, &ux, &uy, &uz, n);
        let (lncc, gx, gy, gz) = compute_lncc_gradient_3d(fix, &warped, n, None);
        if it == 0 {
            lncc_init = lncc;
        }
        let ce: f32 = cx.iter().zip(cy.iter()).zip(cz.iter())
            .map(|((&a, &b), &d)| a * a + b * b + d * d).sum::<f32>() / (nc.max(1) as f32);
        let obj = lncc - reg_w * ce;
        if obj >= best_obj {
            best_obj = obj;
            best_lncc = lncc;
            best_cx.copy_from_slice(cx);
            best_cy.copy_from_slice(cy);
            best_cz.copy_from_slice(cz);
        } else {
            cx.copy_from_slice(&best_cx);
            cy.copy_from_slice(&best_cy);
            cz.copy_from_slice(&best_cz);
            t_k += 4.0;
        }

        let (dcx, dcy, dcz) = project_grad_to_ctrl(&gx, &gy, &gz, cx, cy, cz, c, n, it, bending_weight);

        if it > 0 {
            let mut dot = 0.0f32;
            let mut n1 = 0.0f32;
            let mut n2 = 0.0f32;
            for i in 0..nc {
                dot += dcx[i] * prev_gx[i] + dcy[i] * prev_gy[i] + dcz[i] * prev_gz[i];
                n1 += dcx[i] * dcx[i] + dcy[i] * dcy[i] + dcz[i] * dcz[i];
                n2 += prev_gx[i] * prev_gx[i] + prev_gy[i] * prev_gy[i] + prev_gz[i] * prev_gz[i];
            }
            let cos_sim = dot / ((n1 * n2).sqrt() + 1e-6);
            let delta_t = if cos_sim > 0.1 { -0.4 } else { 1.2 };
            t_k = (t_k + delta_t).max(0.0);
        }

        let gamma = step_a / (t_k + big_a).powf(alpha);
        let max_g = dcx
            .iter()
            .zip(dcy.iter())
            .zip(dcz.iter())
            .map(|((&x, &y), &z)| (x * x + y * y + z * z).sqrt())
            .fold(1e-5f32, f32::max);
        if max_g < 0.003 {
            break;
        }
        let scale = (gamma / max_g.max(0.25)).min(1.1);

        for i in 0..nc {
            cx[i] = (cx[i] + dcx[i] * scale).clamp(-6.0, 6.0);
            cy[i] = (cy[i] + dcy[i] * scale).clamp(-6.0, 6.0);
            cz[i] = (cz[i] + dcz[i] * scale).clamp(-6.0, 6.0);
        }

        prev_gx = dcx;
        prev_gy = dcy;
        prev_gz = dcz;
    }

    let (ux, uy, uz) = eval_bspline_ffd(cx, cy, cz, c, n);
    let warped = warp_image_3d(mov, &ux, &uy, &uz, n);
    let lncc_end = compute_lncc_score_3d(fix, &warped, n, None);
    let ce_end: f32 = cx.iter().zip(cy.iter()).zip(cz.iter())
        .map(|((&a, &b), &d)| a * a + b * b + d * d).sum::<f32>() / (nc.max(1) as f32);
    if lncc_end - reg_w * ce_end < best_obj {
        cx.copy_from_slice(&best_cx);
        cy.copy_from_slice(&best_cy);
        cz.copy_from_slice(&best_cz);
        (lncc_init, best_lncc)
    } else {
        (lncc_init, lncc_end)
    }
}

pub fn run_elastix_bspline(
    fixed: &Volume,
    moving: &Volume,
    fixed_to_moving: &[f64; 16],
    cfg: &ElastixConfig,
    is_ct_moving: bool,
) -> ElastixResult {
    let n = cfg.grid_n;
    let (mut fix, mut mov) = sample_roi_pair(
        fixed,
        moving,
        fixed_to_moving,
        n,
        cfg.center,
        cfg.spacing_mm,
        is_ct_moving,
    );
    gaussian_smooth_3d(&mut fix, n, 0.55);
    gaussian_smooth_3d(&mut mov, n, 0.55);

    // Level 1: Coarse B-spline lattice
    let c1 = cfg.coarse_ctrl;
    let nc1 = c1 * c1 * c1;
    let mut cx1 = vec![0.0f32; nc1];
    let mut cy1 = vec![0.0f32; nc1];
    let mut cz1 = vec![0.0f32; nc1];

    let (lncc_before, _) = run_asgd_level(
        &fix,
        &mov,
        n,
        c1,
        &mut cx1,
        &mut cy1,
        &mut cz1,
        cfg.coarse_iters,
        cfg.step_a * 1.25,
        cfg.bending_weight,
    );

    // Subdivide to fine B-spline lattice
    let c2 = cfg.fine_ctrl;
    let mut cx2 = resample_ctrl_lattice(&cx1, c1, c2);
    let mut cy2 = resample_ctrl_lattice(&cy1, c1, c2);
    let mut cz2 = resample_ctrl_lattice(&cz1, c1, c2);

    let (_, lncc_after) = run_asgd_level(
        &fix,
        &mov,
        n,
        c2,
        &mut cx2,
        &mut cy2,
        &mut cz2,
        cfg.fine_iters,
        cfg.step_a * 0.85,
        cfg.bending_weight * 1.15,
    );

    let (mut ux, mut uy, mut uz) = eval_bspline_ffd(&cx2, &cy2, &cz2, c2, n);
    let mut final_lncc = lncc_after;
    if final_lncc <= lncc_before + 5e-5 {
        ux.fill(0.0);
        uy.fill(0.0);
        uz.fill(0.0);
        final_lncc = lncc_before;
    }
    let warp_field = finalize_warp_field(&ux, &uy, &uz, n, cfg.center, cfg.spacing_mm, cfg.clamp_mm);
    let (max_disp_mm, mean_subcortex_disp_mm) = warp_field.compute_stats();

    ElastixResult {
        warp_field,
        lncc_before,
        lncc_after: final_lncc,
        max_disp_mm,
        mean_subcortex_disp_mm,
    }
}
