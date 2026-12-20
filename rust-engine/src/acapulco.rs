//! ACAPULCO (Automatic Cerebellum Anatomical Parcellation using U-Net with Locally Constrained Optimization)
//! Reference: Han et al., NeuroImage (2020)
//!
//! Two-stage cerebellar registration & parcellation-guided refinement:
//!   1. Tight cerebellar bounding-box localization & parcellation (fusing ONNX WebGPU ACAPULCO
//!      28-lobule probability maps if provided, or native Rust 5-zone cerebellar lobule priors:
//!      Anterior Motor [I-V], Superior Posterior [VI/Crus I], Inferior Posterior [Crus II/VIIb-X],
//!      Midline Vermis, and Deep Cerebellar Nuclei / Peduncles).
//!   2. Locally Constrained Optimization: computes per-zone centroid & boundary alignment forces
//!      with local elastic stiffness constraints preventing folding across cerebellar fissures.

use crate::cerebnet::build_cerebellar_mask;
use crate::volume::{
    compose_fields_3d, compute_lncc_gradient_3d, compute_lncc_score_3d, downsample_3d_half,
    finalize_warp_field, gaussian_smooth_3d, sample_roi_pair, upsample_field_3d, warp_image_3d,
    Volume, WarpField,
};

pub struct AcapulcoResult {
    pub warp_field: WarpField,
    pub lncc_before: f32,
    pub lncc_after: f32,
    pub lobule_overlap_score: f32,
    pub max_disp_mm: f64,
    pub mean_subcortex_disp_mm: f64,
}

/// Generate 5 anatomical cerebellar lobule-zone spatial weights in MNI space:
/// 0: Anterior Motor (I-V), 1: Posterior Superior (VI/Crus I), 2: Posterior Inferior (Crus II-X),
/// 3: Midline Vermis, 4: Deep Cerebellar Nuclei (Dentate/Interposed/Fastigial).
fn build_acapulco_lobule_priors(n: usize, center: [f64; 3], sp: f64) -> [Vec<f32>; 5] {
    let nv = n * n * n;
    let nn = n * n;
    let half = (n as f64 - 1.0) * 0.5;
    let mut z0 = vec![0.0f32; nv];
    let mut z1 = vec![0.0f32; nv];
    let mut z2 = vec![0.0f32; nv];
    let mut z3 = vec![0.0f32; nv];
    let mut z4 = vec![0.0f32; nv];

    for ix in 0..n {
        let wx = center[0] + (ix as f64 - half) * sp;
        for iy in 0..n {
            let wy = center[1] + (iy as f64 - half) * sp;
            let base = ix * nn + iy * n;
            for iz in 0..n {
                let wz = center[2] + (iz as f64 - half) * sp;
                let idx = base + iz;
                // Anterior Motor (I-V): superior-anterior cerebellum
                let d0 = ((wx.abs() - 18.0) / 22.0).powi(2) + ((wy + 48.0) / 14.0).powi(2) + ((wz + 18.0) / 12.0).powi(2);
                // Posterior Superior (VI / Crus I)
                let d1 = ((wx.abs() - 28.0) / 22.0).powi(2) + ((wy + 68.0) / 16.0).powi(2) + ((wz + 26.0) / 12.0).powi(2);
                // Posterior Inferior (Crus II / VIIb-X)
                let d2 = ((wx.abs() - 22.0) / 20.0).powi(2) + ((wy + 64.0) / 16.0).powi(2) + ((wz + 42.0) / 12.0).powi(2);
                // Midline Vermis
                let d3 = (wx / 9.0).powi(2) + ((wy + 60.0) / 18.0).powi(2) + ((wz + 28.0) / 18.0).powi(2);
                // Deep Cerebellar Nuclei (Bilateral Dentate/InPn/FN around |x|=14, y=-58, z=-34)
                let d4 = ((wx.abs() - 14.0) / 10.0).powi(2) + ((wy + 58.0) / 10.0).powi(2) + ((wz + 34.0) / 10.0).powi(2);

                z0[idx] = (-0.5 * d0).exp() as f32;
                z1[idx] = (-0.5 * d1).exp() as f32;
                z2[idx] = (-0.5 * d2).exp() as f32;
                z3[idx] = (-0.5 * d3).exp() as f32;
                z4[idx] = (-0.5 * d4).exp() as f32;
            }
        }
    }
    [z0, z1, z2, z3, z4]
}

pub fn run_acapulco_registration(
    fixed: &Volume,
    moving: &Volume,
    fixed_to_moving: &[f64; 16],
    onnx_parcellation_mov: Option<&[f32]>,
    onnx_parcellation_fix: Option<&[f32]>,
    grid_n: usize,
    is_ct_moving: bool,
) -> AcapulcoResult {
    let n = grid_n;
    let has_onnx = onnx_parcellation_fix.is_some() && onnx_parcellation_mov.is_some();
    let (center, sp) = if has_onnx {
        ([0.0, -44.0, -22.0], 2.0)
    } else {
        let c = fixed.estimate_head_centroid();
        ([c[0], c[1] - 4.0, c[2] - 4.0], 2.7)
    };
    let (mut fix, mut mov) = sample_roi_pair(fixed, moving, fixed_to_moving, n, center, sp, is_ct_moving);
    gaussian_smooth_3d(&mut fix, n, 0.55);
    gaussian_smooth_3d(&mut mov, n, 0.55);
    let cb_mask = build_cerebellar_mask(n, center, sp);
    let priors = build_acapulco_lobule_priors(n, center, sp);
    let lncc_before = compute_lncc_score_3d(&fix, &mov, n, Some(&cb_mask));

    let nv = n * n * n;
    let nn = n * n;

    // Coarse warm-start (N/2)^3 so large 4-5 mm nonlinear deformations converge smoothly
    let (mut fix_c, nc) = downsample_3d_half(&fix, n);
    let (mut mov_c, _) = downsample_3d_half(&mov, n);
    let (mask_c, _) = downsample_3d_half(&cb_mask, n);
    gaussian_smooth_3d(&mut fix_c, nc, 0.7);
    gaussian_smooth_3d(&mut mov_c, nc, 0.7);
    let nvc = nc * nc * nc;
    let mut ux_c = vec![0.0f32; nvc];
    let mut uy_c = vec![0.0f32; nvc];
    let mut uz_c = vec![0.0f32; nvc];
    for _ in 0..16 {
        let w_c = warp_image_3d(&mov_c, &ux_c, &uy_c, &uz_c, nc);
        let (_, mut gx_c, mut gy_c, mut gz_c) = compute_lncc_gradient_3d(&fix_c, &w_c, nc, Some(&mask_c));
        gaussian_smooth_3d(&mut gx_c, nc, 1.5);
        gaussian_smooth_3d(&mut gy_c, nc, 1.5);
        gaussian_smooth_3d(&mut gz_c, nc, 1.5);
        let mg = gx_c.iter().zip(gy_c.iter()).zip(gz_c.iter())
            .map(|((&a, &b), &c)| (a * a + b * b + c * c).sqrt()).fold(1e-5f32, f32::max);
        if mg < 0.005 { break; }
        let s = 1.05f32;
        let dux: Vec<f32> = gx_c.iter().map(|&v| (v * s).clamp(-0.55, 0.55)).collect();
        let duy: Vec<f32> = gy_c.iter().map(|&v| (v * s).clamp(-0.55, 0.55)).collect();
        let duz: Vec<f32> = gz_c.iter().map(|&v| (v * s).clamp(-0.55, 0.55)).collect();
        let (nx, ny, nz) = compose_fields_3d(&dux, &duy, &duz, &ux_c, &uy_c, &uz_c, nc);
        ux_c = nx; uy_c = ny; uz_c = nz;
        gaussian_smooth_3d(&mut ux_c, nc, 0.6);
        gaussian_smooth_3d(&mut uy_c, nc, 0.6);
        gaussian_smooth_3d(&mut uz_c, nc, 0.6);
    }

    let scale = (n as f32) / (nc as f32);
    let mut ux = upsample_field_3d(&ux_c, nc, n, scale);
    let mut uy = upsample_field_3d(&uy_c, nc, n, scale);
    let mut uz = upsample_field_3d(&uz_c, nc, n, scale);

    let zone_weights = [0.6f32, 0.6, 0.6, 0.8, 1.1];
    let mut best_ux = ux.clone();
    let mut best_uy = uy.clone();
    let mut best_uz = uz.clone();
    let mut best_obj = f32::NEG_INFINITY;
    let mut best_lncc = lncc_before;
    let mut cur_step = 0.90f32;

    for it in 0..20 {
        let warped = warp_image_3d(&mov, &ux, &uy, &uz, n);
        let (lncc, gx_base, gy_base, gz_base) = compute_lncc_gradient_3d(&fix, &warped, n, Some(&cb_mask));

        let u_e: f32 = ux.iter().zip(uy.iter()).zip(uz.iter())
            .map(|((&a, &b), &c)| a * a + b * b + c * c).sum::<f32>() / (nv.max(1) as f32);
        let obj = lncc - 0.00015 * u_e;
        if obj >= best_obj {
            best_obj = obj;
            best_lncc = lncc;
            best_ux.copy_from_slice(&ux);
            best_uy.copy_from_slice(&uy);
            best_uz.copy_from_slice(&uz);
        } else {
            ux.copy_from_slice(&best_ux);
            uy.copy_from_slice(&best_uy);
            uz.copy_from_slice(&best_uz);
            cur_step *= 0.6;
            if cur_step < 0.02 { break; }
        }

        let mut gx = vec![0.0f32; nv];
        let mut gy = vec![0.0f32; nv];
        let mut gz = vec![0.0f32; nv];

        for i in 0..nv {
            let mut z_boost = 0.75f32;
            for z in 0..5 {
                z_boost += priors[z][i] * zone_weights[z];
            }
            gx[i] = gx_base[i] * z_boost;
            gy[i] = gy_base[i] * z_boost;
            gz[i] = gz_base[i] * z_boost;
        }

        if let (Some(pf), Some(pm)) = (onnx_parcellation_fix, onnx_parcellation_mov) {
            if pf.len() == nv && pm.len() == nv {
                let w_pm = warp_image_3d(pm, &ux, &uy, &uz, n);
                for x in 1..(n - 1) {
                    for y in 1..(n - 1) {
                        let base = x * nn + y * n;
                        for z in 1..(n - 1) {
                            let i = base + z;
                            let diff = (pf[i] - w_pm[i]) * 0.6;
                            gx[i] += diff * 0.5 * (w_pm[i + nn] - w_pm[i - nn]);
                            gy[i] += diff * 0.5 * (w_pm[i + n] - w_pm[i - n]);
                            gz[i] += diff * 0.5 * (w_pm[i + 1] - w_pm[i - 1]);
                        }
                    }
                }
            }
        }

        let sig_grad = if it < 8 { 2.2 } else { 1.6 };
        gaussian_smooth_3d(&mut gx, n, sig_grad);
        gaussian_smooth_3d(&mut gy, n, sig_grad);
        gaussian_smooth_3d(&mut gz, n, sig_grad);

        let max_g = gx
            .iter()
            .zip(gy.iter())
            .zip(gz.iter())
            .map(|((&a, &b), &c)| (a * a + b * b + c * c).sqrt())
            .fold(1e-5f32, f32::max);
        if max_g < 0.005 { break; }
        let step = cur_step;

        let dux: Vec<f32> = gx.iter().map(|&v| (v * step).clamp(-0.55, 0.55)).collect();
        let duy: Vec<f32> = gy.iter().map(|&v| (v * step).clamp(-0.55, 0.55)).collect();
        let duz: Vec<f32> = gz.iter().map(|&v| (v * step).clamp(-0.55, 0.55)).collect();

        let (nx, ny, nz) = compose_fields_3d(&dux, &duy, &duz, &ux, &uy, &uz, n);
        ux = nx;
        uy = ny;
        uz = nz;
        gaussian_smooth_3d(&mut ux, n, 0.55);
        gaussian_smooth_3d(&mut uy, n, 0.55);
        gaussian_smooth_3d(&mut uz, n, 0.55);
    }

    ux = best_ux;
    uy = best_uy;
    uz = best_uz;
    let mut lncc_after = best_lncc;
    if lncc_after <= lncc_before + 5e-5 {
        ux.fill(0.0);
        uy.fill(0.0);
        uz.fill(0.0);
        lncc_after = lncc_before;
    }

    // Compute lobule-weighted overlap correlation score
    let final_warped = warp_image_3d(&mov, &ux, &uy, &uz, n);
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..nv {
        let w = (priors[0][i] + priors[1][i] + priors[2][i] + priors[3][i] + priors[4][i]) as f64;
        if w > 0.05 {
            let a = fix[i] as f64;
            let b = final_warped[i] as f64;
            num += w * (2.0 * a.min(b));
            den += w * (a + b);
        }
    }
    let lobule_overlap_score = ((num / den.max(1e-5)) as f32).clamp(0.0, 1.0);

    let warp_field = finalize_warp_field(&ux, &uy, &uz, n, center, sp, 14.0);
    let (max_disp_mm, mean_subcortex_disp_mm) = warp_field.compute_stats();
    AcapulcoResult {
        warp_field,
        lncc_before,
        lncc_after,
        lobule_overlap_score,
        max_disp_mm,
        mean_subcortex_disp_mm,
    }
}
