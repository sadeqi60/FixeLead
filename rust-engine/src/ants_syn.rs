//! Native Rust ANTs SyN (Symmetric Normalization) Diffeomorphic Registration Engine
//! Reference: Avants et al., Medical Image Analysis (2008)

use crate::volume::{
    compose_fields_3d, compute_lncc_gradient_3d, compute_lncc_score_3d, downsample_3d_half,
    finalize_warp_field, gaussian_smooth_3d, invert_field_3d, sample_roi_pair, upsample_field_3d,
    warp_image_3d, Volume, WarpField,
};

#[derive(Clone, Debug)]
pub struct SyNConfig {
    pub grid_n: usize,
    pub spacing_mm: f64,
    pub center: [f64; 3],
    pub coarse_iters: usize,
    pub fine_iters: usize,
    pub step_size: f32,
    pub sigma_grad: f32,
    pub sigma_total: f32,
    pub clamp_mm: f32,
}

impl Default for SyNConfig {
    fn default() -> Self {
        Self {
            grid_n: 48,
            spacing_mm: 2.8,
            center: [0.0, -20.0, 4.0],
            coarse_iters: 20,
            fine_iters: 18,
            step_size: 0.90,
            sigma_grad: 1.8,
            sigma_total: 0.55,
            clamp_mm: 14.0,
        }
    }
}

pub struct SyNResult {
    pub warp_field: WarpField,
    pub lncc_before: f32,
    pub lncc_after: f32,
    pub max_disp_mm: f64,
    pub mean_subcortex_disp_mm: f64,
}

#[inline]
fn mean_energy(ux: &[f32], uy: &[f32], uz: &[f32]) -> f32 {
    let n = ux.len().max(1) as f64;
    let s: f64 = ux
        .iter()
        .zip(uy.iter())
        .zip(uz.iter())
        .map(|((&x, &y), &z)| (x * x + y * y + z * z) as f64)
        .sum();
    (s / n) as f32
}

fn run_syn_level(
    fix: &[f32],
    mov: &[f32],
    n: usize,
    p1x: &mut [f32],
    p1y: &mut [f32],
    p1z: &mut [f32],
    p2x: &mut [f32],
    p2y: &mut [f32],
    p2z: &mut [f32],
    iters: usize,
    step: f32,
    sigma_grad: f32,
    sigma_total: f32,
) -> (f32, f32) {
    let nv = n * n * n;
    let mut lncc_init = 0.0f32;
    let reg_w = 0.00015f32;

    let mut best_p1x = p1x.to_vec();
    let mut best_p1y = p1y.to_vec();
    let mut best_p1z = p1z.to_vec();
    let mut best_p2x = p2x.to_vec();
    let mut best_p2y = p2y.to_vec();
    let mut best_p2z = p2z.to_vec();
    let mut best_obj = f32::NEG_INFINITY;
    let mut best_lncc = 0.0f32;
    let mut cur_step = step;

    for it in 0..iters {
        let fix_mid = warp_image_3d(fix, p1x, p1y, p1z, n);
        let mov_mid = warp_image_3d(mov, p2x, p2y, p2z, n);

        let (lncc_f, mut g2x, mut g2y, mut g2z) = compute_lncc_gradient_3d(&fix_mid, &mov_mid, n, None);
        let (_, mut g1x, mut g1y, mut g1z) = compute_lncc_gradient_3d(&mov_mid, &fix_mid, n, None);

        if it == 0 {
            lncc_init = lncc_f;
        }
        let e = mean_energy(p1x, p1y, p1z) + mean_energy(p2x, p2y, p2z);
        let obj = lncc_f - reg_w * e;
        if obj >= best_obj {
            best_obj = obj;
            best_lncc = lncc_f;
            best_p1x.copy_from_slice(p1x);
            best_p1y.copy_from_slice(p1y);
            best_p1z.copy_from_slice(p1z);
            best_p2x.copy_from_slice(p2x);
            best_p2y.copy_from_slice(p2y);
            best_p2z.copy_from_slice(p2z);
        } else {
            // Backtrack to best midpoint and damp step size
            p1x.copy_from_slice(&best_p1x);
            p1y.copy_from_slice(&best_p1y);
            p1z.copy_from_slice(&best_p1z);
            p2x.copy_from_slice(&best_p2x);
            p2y.copy_from_slice(&best_p2y);
            p2z.copy_from_slice(&best_p2z);
            cur_step *= 0.6;
            if cur_step < 0.015 {
                break;
            }
        }

        gaussian_smooth_3d(&mut g1x, n, sigma_grad);
        gaussian_smooth_3d(&mut g1y, n, sigma_grad);
        gaussian_smooth_3d(&mut g1z, n, sigma_grad);
        gaussian_smooth_3d(&mut g2x, n, sigma_grad);
        gaussian_smooth_3d(&mut g2y, n, sigma_grad);
        gaussian_smooth_3d(&mut g2z, n, sigma_grad);

        let max_g1 = g1x
            .iter()
            .zip(g1y.iter())
            .zip(g1z.iter())
            .map(|((&x, &y), &z)| (x * x + y * y + z * z).sqrt())
            .fold(1e-5f32, f32::max);
        let max_g2 = g2x
            .iter()
            .zip(g2y.iter())
            .zip(g2z.iter())
            .map(|((&x, &y), &z)| (x * x + y * y + z * z).sqrt())
            .fold(1e-5f32, f32::max);

        if max_g1 < 0.005 && max_g2 < 0.005 {
            break;
        }

        // Calibrated Symmetric Gauss-Newton ESM midpoint step (0.5x each side toward midpoint)
        let s1 = cur_step * 0.55;
        let s2 = cur_step * 0.55;
        let mut u1x = vec![0.0f32; nv];
        let mut u1y = vec![0.0f32; nv];
        let mut u1z = vec![0.0f32; nv];
        let mut u2x = vec![0.0f32; nv];
        let mut u2y = vec![0.0f32; nv];
        let mut u2z = vec![0.0f32; nv];

        for i in 0..nv {
            u1x[i] = (g1x[i] * s1).clamp(-0.5, 0.5);
            u1y[i] = (g1y[i] * s1).clamp(-0.5, 0.5);
            u1z[i] = (g1z[i] * s1).clamp(-0.5, 0.5);
            u2x[i] = (g2x[i] * s2).clamp(-0.5, 0.5);
            u2y[i] = (g2y[i] * s2).clamp(-0.5, 0.5);
            u2z[i] = (g2z[i] * s2).clamp(-0.5, 0.5);
        }

        let (np1x, np1y, np1z) = compose_fields_3d(&u1x, &u1y, &u1z, p1x, p1y, p1z, n);
        let (np2x, np2y, np2z) = compose_fields_3d(&u2x, &u2y, &u2z, p2x, p2y, p2z, n);
        p1x.copy_from_slice(&np1x);
        p1y.copy_from_slice(&np1y);
        p1z.copy_from_slice(&np1z);
        p2x.copy_from_slice(&np2x);
        p2y.copy_from_slice(&np2y);
        p2z.copy_from_slice(&np2z);

        if sigma_total > 0.3 {
            gaussian_smooth_3d(p1x, n, sigma_total);
            gaussian_smooth_3d(p1y, n, sigma_total);
            gaussian_smooth_3d(p1z, n, sigma_total);
            gaussian_smooth_3d(p2x, n, sigma_total);
            gaussian_smooth_3d(p2y, n, sigma_total);
            gaussian_smooth_3d(p2z, n, sigma_total);
        }
    }

    // Final check after last update
    let fix_mid = warp_image_3d(fix, p1x, p1y, p1z, n);
    let mov_mid = warp_image_3d(mov, p2x, p2y, p2z, n);
    let lncc_end = compute_lncc_score_3d(&fix_mid, &mov_mid, n, None);
    let e_end = mean_energy(p1x, p1y, p1z) + mean_energy(p2x, p2y, p2z);
    if lncc_end - reg_w * e_end < best_obj {
        p1x.copy_from_slice(&best_p1x);
        p1y.copy_from_slice(&best_p1y);
        p1z.copy_from_slice(&best_p1z);
        p2x.copy_from_slice(&best_p2x);
        p2y.copy_from_slice(&best_p2y);
        p2z.copy_from_slice(&best_p2z);
        (lncc_init, best_lncc)
    } else {
        (lncc_init, lncc_end)
    }
}

pub fn run_ants_syn(
    fixed: &Volume,
    moving: &Volume,
    fixed_to_moving: &[f64; 16],
    cfg: &SyNConfig,
    is_ct_moving: bool,
) -> SyNResult {
    let n = cfg.grid_n;
    let (mut fix_fine, mut mov_fine) = sample_roi_pair(
        fixed,
        moving,
        fixed_to_moving,
        n,
        cfg.center,
        cfg.spacing_mm,
        is_ct_moving,
    );
    gaussian_smooth_3d(&mut fix_fine, n, 0.55);
    gaussian_smooth_3d(&mut mov_fine, n, 0.55);
    let lncc_before = compute_lncc_score_3d(&fix_fine, &mov_fine, n, None);

    // Level 1: Coarse (N/2)^3
    let (mut fix_c, nc) = downsample_3d_half(&fix_fine, n);
    let (mut mov_c, _) = downsample_3d_half(&mov_fine, n);
    gaussian_smooth_3d(&mut fix_c, nc, 0.7);
    gaussian_smooth_3d(&mut mov_c, nc, 0.7);

    let nvc = nc * nc * nc;
    let mut p1x_c = vec![0.0f32; nvc];
    let mut p1y_c = vec![0.0f32; nvc];
    let mut p1z_c = vec![0.0f32; nvc];
    let mut p2x_c = vec![0.0f32; nvc];
    let mut p2y_c = vec![0.0f32; nvc];
    let mut p2z_c = vec![0.0f32; nvc];

    let (_, _) = run_syn_level(
        &fix_c,
        &mov_c,
        nc,
        &mut p1x_c,
        &mut p1y_c,
        &mut p1z_c,
        &mut p2x_c,
        &mut p2y_c,
        &mut p2z_c,
        cfg.coarse_iters,
        cfg.step_size * 1.15,
        cfg.sigma_grad * 0.75,
        cfg.sigma_total * 0.75,
    );

    let scale = (n as f32) / (nc as f32);
    let mut p1x = upsample_field_3d(&p1x_c, nc, n, scale);
    let mut p1y = upsample_field_3d(&p1y_c, nc, n, scale);
    let mut p1z = upsample_field_3d(&p1z_c, nc, n, scale);
    let mut p2x = upsample_field_3d(&p2x_c, nc, n, scale);
    let mut p2y = upsample_field_3d(&p2y_c, nc, n, scale);
    let mut p2z = upsample_field_3d(&p2z_c, nc, n, scale);

    // Level 2: Fine N^3
    let (_, _) = run_syn_level(
        &fix_fine,
        &mov_fine,
        n,
        &mut p1x,
        &mut p1y,
        &mut p1z,
        &mut p2x,
        &mut p2y,
        &mut p2z,
        cfg.fine_iters,
        cfg.step_size,
        cfg.sigma_grad,
        cfg.sigma_total,
    );

    // Compose full Fixed -> Moving diffeomorphism: Phi = phi_2 o phi_1^{-1}
    let (p1_inv_x, p1_inv_y, p1_inv_z) = invert_field_3d(&p1x, &p1y, &p1z, n, 8);
    let (mut ux, mut uy, mut uz) = compose_fields_3d(&p1_inv_x, &p1_inv_y, &p1_inv_z, &p2x, &p2y, &p2z, n);

    let warped_final = warp_image_3d(&mov_fine, &ux, &uy, &uz, n);
    let mut lncc_after = compute_lncc_score_3d(&fix_fine, &warped_final, n, None);
    if lncc_after <= lncc_before + 5e-5 {
        ux.fill(0.0);
        uy.fill(0.0);
        uz.fill(0.0);
        lncc_after = lncc_before;
    }

    let warp_field = finalize_warp_field(&ux, &uy, &uz, n, cfg.center, cfg.spacing_mm, cfg.clamp_mm);
    let (max_disp_mm, mean_subcortex_disp_mm) = warp_field.compute_stats();

    SyNResult {
        warp_field,
        lncc_before,
        lncc_after,
        max_disp_mm,
        mean_subcortex_disp_mm,
    }
}
