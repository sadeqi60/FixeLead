//! Native Rust FireANTs (Adaptive Riemannian Optimization on Diff(Omega)) Engine
//! Reference: Jena et al., "FireANTs: Adaptive Riemannian Optimization for Multi-Scale Diffeomorphic Registration"

use crate::volume::{
    compose_fields_3d, compute_lncc_gradient_3d, compute_lncc_score_3d, downsample_3d_half,
    finalize_warp_field, gaussian_smooth_3d, sample_roi_pair, upsample_field_3d, warp_image_3d,
    Volume, WarpField,
};

#[derive(Clone, Debug)]
pub struct FireANTsConfig {
    pub grid_n: usize,
    pub spacing_mm: f64,
    pub center: [f64; 3],
    pub coarse_iters: usize,
    pub fine_iters: usize,
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub smooth_grad_sigma: f32,
    pub smooth_warp_sigma: f32,
    pub clamp_mm: f32,
}

impl Default for FireANTsConfig {
    fn default() -> Self {
        Self {
            grid_n: 48,
            spacing_mm: 2.8,
            center: [0.0, -20.0, 4.0],
            coarse_iters: 22,
            fine_iters: 20,
            lr: 0.28,
            beta1: 0.80,
            beta2: 0.98,
            smooth_grad_sigma: 1.8,
            smooth_warp_sigma: 0.55,
            clamp_mm: 15.0,
        }
    }
}

pub struct FireANTsResult {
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

fn run_fireants_level(
    fix: &[f32],
    mov: &[f32],
    n: usize,
    ux: &mut [f32],
    uy: &mut [f32],
    uz: &mut [f32],
    iters: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    smooth_grad: f32,
    smooth_warp: f32,
) -> (f32, f32) {
    let nv = n * n * n;
    let mut mx = vec![0.0f32; nv];
    let mut my = vec![0.0f32; nv];
    let mut mz = vec![0.0f32; nv];
    let mut vx = vec![0.0f32; nv];
    let mut vy = vec![0.0f32; nv];
    let mut vz = vec![0.0f32; nv];

    let eps = 0.08f32;
    let reg_w = 0.00015f32;
    let mut b1_pow = 1.0f32;
    let mut b2_pow = 1.0f32;
    let mut lncc_init = 0.0f32;

    let mut best_ux = ux.to_vec();
    let mut best_uy = uy.to_vec();
    let mut best_uz = uz.to_vec();
    let mut best_obj = f32::NEG_INFINITY;
    let mut best_lncc = 0.0f32;
    let mut cur_lr = lr;

    for it in 0..iters {
        let warped = warp_image_3d(mov, ux, uy, uz, n);
        let (lncc, mut gx, mut gy, mut gz) = compute_lncc_gradient_3d(fix, &warped, n, None);
        if it == 0 {
            lncc_init = lncc;
        }

        let obj = lncc - reg_w * mean_energy(ux, uy, uz);
        if obj >= best_obj {
            best_obj = obj;
            best_lncc = lncc;
            best_ux.copy_from_slice(ux);
            best_uy.copy_from_slice(uy);
            best_uz.copy_from_slice(uz);
        } else {
            ux.copy_from_slice(&best_ux);
            uy.copy_from_slice(&best_uy);
            uz.copy_from_slice(&best_uz);
            cur_lr *= 0.6;
            if cur_lr < 0.02 {
                break;
            }
        }

        gaussian_smooth_3d(&mut gx, n, smooth_grad);
        gaussian_smooth_3d(&mut gy, n, smooth_grad);
        gaussian_smooth_3d(&mut gz, n, smooth_grad);

        let max_g = gx
            .iter()
            .zip(gy.iter())
            .zip(gz.iter())
            .map(|((&x, &y), &z)| (x * x + y * y + z * z).sqrt())
            .fold(0.0f32, f32::max);
        if max_g < 0.005 {
            break;
        }

        b1_pow *= beta1;
        b2_pow *= beta2;
        let inv_b1 = 1.0 / (1.0 - b1_pow);
        let inv_b2 = 1.0 / (1.0 - b2_pow);

        let mut dux = vec![0.0f32; nv];
        let mut duy = vec![0.0f32; nv];
        let mut duz = vec![0.0f32; nv];

        for i in 0..nv {
            mx[i] = beta1 * mx[i] + (1.0 - beta1) * gx[i];
            my[i] = beta1 * my[i] + (1.0 - beta1) * gy[i];
            mz[i] = beta1 * mz[i] + (1.0 - beta1) * gz[i];

            vx[i] = beta2 * vx[i] + (1.0 - beta2) * gx[i] * gx[i];
            vy[i] = beta2 * vy[i] + (1.0 - beta2) * gy[i] * gy[i];
            vz[i] = beta2 * vz[i] + (1.0 - beta2) * gz[i] * gz[i];

            let mhx = mx[i] * inv_b1;
            let mhy = my[i] * inv_b1;
            let mhz = mz[i] * inv_b1;

            let vhx = vx[i] * inv_b2;
            let vhy = vy[i] * inv_b2;
            let vhz = vz[i] * inv_b2;

            dux[i] = (cur_lr * mhx / (vhx.sqrt() + eps)).clamp(-0.45, 0.45);
            duy[i] = (cur_lr * mhy / (vhy.sqrt() + eps)).clamp(-0.45, 0.45);
            duz[i] = (cur_lr * mhz / (vhz.sqrt() + eps)).clamp(-0.45, 0.45);
        }

        let (nx, ny, nz) = compose_fields_3d(&dux, &duy, &duz, ux, uy, uz, n);
        ux.copy_from_slice(&nx);
        uy.copy_from_slice(&ny);
        uz.copy_from_slice(&nz);

        if smooth_warp > 0.3 {
            gaussian_smooth_3d(ux, n, smooth_warp);
            gaussian_smooth_3d(uy, n, smooth_warp);
            gaussian_smooth_3d(uz, n, smooth_warp);
        }
    }

    let warped = warp_image_3d(mov, ux, uy, uz, n);
    let lncc_end = compute_lncc_score_3d(fix, &warped, n, None);
    if lncc_end - reg_w * mean_energy(ux, uy, uz) < best_obj {
        ux.copy_from_slice(&best_ux);
        uy.copy_from_slice(&best_uy);
        uz.copy_from_slice(&best_uz);
        (lncc_init, best_lncc)
    } else {
        (lncc_init, lncc_end)
    }
}

pub fn run_fireants(
    fixed: &Volume,
    moving: &Volume,
    fixed_to_moving: &[f64; 16],
    cfg: &FireANTsConfig,
    is_ct_moving: bool,
) -> FireANTsResult {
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

    let (mut fix_c, nc) = downsample_3d_half(&fix_fine, n);
    let (mut mov_c, _) = downsample_3d_half(&mov_fine, n);
    gaussian_smooth_3d(&mut fix_c, nc, 0.7);
    gaussian_smooth_3d(&mut mov_c, nc, 0.7);

    let nvc = nc * nc * nc;
    let mut ux_c = vec![0.0f32; nvc];
    let mut uy_c = vec![0.0f32; nvc];
    let mut uz_c = vec![0.0f32; nvc];

    let (_, _) = run_fireants_level(
        &fix_c,
        &mov_c,
        nc,
        &mut ux_c,
        &mut uy_c,
        &mut uz_c,
        cfg.coarse_iters,
        cfg.lr * 1.15,
        cfg.beta1,
        cfg.beta2,
        cfg.smooth_grad_sigma * 0.75,
        cfg.smooth_warp_sigma * 0.75,
    );

    let scale = (n as f32) / (nc as f32);
    let mut ux = upsample_field_3d(&ux_c, nc, n, scale);
    let mut uy = upsample_field_3d(&uy_c, nc, n, scale);
    let mut uz = upsample_field_3d(&uz_c, nc, n, scale);

    let (_, mut lncc_after) = run_fireants_level(
        &fix_fine,
        &mov_fine,
        n,
        &mut ux,
        &mut uy,
        &mut uz,
        cfg.fine_iters,
        cfg.lr * 0.8,
        cfg.beta1,
        cfg.beta2,
        cfg.smooth_grad_sigma,
        cfg.smooth_warp_sigma,
    );

    if lncc_after <= lncc_before + 5e-5 {
        ux.fill(0.0);
        uy.fill(0.0);
        uz.fill(0.0);
        lncc_after = lncc_before;
    }

    let warp_field = finalize_warp_field(&ux, &uy, &uz, n, cfg.center, cfg.spacing_mm, cfg.clamp_mm);
    let (max_disp_mm, mean_subcortex_disp_mm) = warp_field.compute_stats();

    FireANTsResult {
        warp_field,
        lncc_before,
        lncc_after,
        max_disp_mm,
        mean_subcortex_disp_mm,
    }
}
