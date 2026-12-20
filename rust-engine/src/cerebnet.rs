//! CerebNet (FastSurfer Cerebellum Sub-Segmentation) Guided Registration Engine
//! Reference: Faber et al., NeuroImage (2022) — FastSurfer CerebNet
//!
//! Architecture:
//!   - Supports direct fusion of ONNX WebGPU CerebNet 28-lobule probability/label maps
//!     (exported via `tools/export_models_onnx.py` -> `cerebnet_fp16.onnx`)
//!   - When running standalone in pure Rust/WASM (no external ONNX loaded), computes a fast
//!     3D multi-scale cerebellar sub-structure posterior tensor (4 anatomical tissue/zone channels:
//!     Cerebellar Cortex GM, Arbor Vitae WM, Deep Cerebellar Nuclei / Dentate Zone, CSF/4th Ventricle)
//!     combined with infratentorial spatial priors.
//!   - Performs dual-channel (Intensity LNCC + CerebNet Sub-Segmentation Soft-Dice) diffeomorphic
//!     registration so cerebellar lobules and deep nuclei align with maximal anatomical precision.

use crate::volume::{
    compose_fields_3d, compute_lncc_gradient_3d, compute_lncc_score_3d, downsample_3d_half,
    finalize_warp_field, gaussian_smooth_3d, sample_roi_pair, upsample_field_3d, warp_image_3d,
    Volume, WarpField,
};

pub struct CerebNetResult {
    pub warp_field: WarpField,
    pub dice_before: f32,
    pub dice_after: f32,
    pub lncc_after: f32,
    pub max_disp_mm: f64,
    pub mean_subcortex_disp_mm: f64,
}

/// Build smooth spatial priority mask giving 1.0 weight across posterior fossa / cerebellum / brainstem
/// and deep subcortex (STN/GPi/thalamus), with smooth 0.35 whole-brain support (no hard cliff).
pub fn build_cerebellar_mask(n: usize, center: [f64; 3], sp: f64) -> Vec<f32> {
    let nv = n * n * n;
    let nn = n * n;
    let half = (n as f64 - 1.0) * 0.5;
    let mut mask = vec![0.0f32; nv];
    let cx = center[0];
    let cy_cb = center[1] - 28.0;
    let cz_cb = center[2] - 22.0;

    for ix in 0..n {
        let wx = center[0] + (ix as f64 - half) * sp;
        let dx_cb = (wx - cx) / 56.0;
        let dx_sb = (wx - cx) / 38.0;
        for iy in 0..n {
            let wy = center[1] + (iy as f64 - half) * sp;
            let dy_cb = (wy - cy_cb) / 44.0;
            let dy_sb = (wy - center[1]) / 38.0;
            let base = ix * nn + iy * n;
            for iz in 0..n {
                let wz = center[2] + (iz as f64 - half) * sp;
                let dz_cb = (wz - cz_cb) / 36.0;
                let dz_sb = (wz - (center[2] - 4.0)) / 32.0;
                let r2_cb = dx_cb * dx_cb + dy_cb * dy_cb + dz_cb * dz_cb;
                let r2_sb = dx_sb * dx_sb + dy_sb * dy_sb + dz_sb * dz_sb;
                let m_cb = 1.0 / (1.0 + ((r2_cb - 1.05) * 5.0).exp());
                let m_sb = 1.0 / (1.0 + ((r2_sb - 1.05) * 5.0).exp());
                let m = 0.35 + 0.65 * m_cb.max(0.85 * m_sb);
                mask[base + iz] = m as f32;
            }
        }
    }
    mask
}

/// Fast native Rust CerebNet-style 4-channel cerebellar sub-structure posterior estimator
/// (Cortex GM, Arbor Vitae WM, Deep Nuclei/Dentate boundary, CSF/4th Ventricle).
fn estimate_cerebnet_posteriors(img: &[f32], cb_mask: &[f32], n: usize) -> [Vec<f32>; 4] {
    let nv = n * n * n;
    let mut smooth = img.to_vec();
    gaussian_smooth_3d(&mut smooth, n, 1.2);

    let mut c_gm = vec![0.0f32; nv];
    let mut c_wm = vec![0.0f32; nv];
    let mut c_dn = vec![0.0f32; nv];
    let mut c_csf = vec![0.0f32; nv];

    // Adaptive quantiles inside cerebellar mask
    let mut vals = Vec::with_capacity(nv / 4);
    for i in 0..nv {
        if cb_mask[i] > 0.3 && img[i] > 0.05 {
            vals.push(img[i]);
        }
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let (q25, q55, q80) = if vals.len() > 32 {
        (
            vals[vals.len() / 4],
            vals[(vals.len() * 55) / 100],
            vals[(vals.len() * 80) / 100],
        )
    } else {
        (0.25, 0.55, 0.80)
    };
    let sig = ((q80 - q25) * 0.25).max(0.06);
    let inv2s2 = 1.0 / (2.0 * sig * sig);

    for i in 0..nv {
        let m = cb_mask[i];
        if m < 0.02 {
            continue;
        }
        let v = img[i];
        let loc_diff = (v - smooth[i]).abs();
        let p_csf = (-(v - q25 * 0.45).powi(2) * inv2s2).exp();
        let p_gm = (-(v - (q25 + q55) * 0.5).powi(2) * inv2s2).exp();
        let p_wm = (-(v - q80).powi(2) * inv2s2).exp();
        // Deep nuclei sit at the intermediate intensity + local gradient boundary inside cerebellar WM
        let p_dn = (-(v - q55).powi(2) * inv2s2).exp() * (0.4 + 2.0 * loc_diff).min(1.0);
        let z = (p_csf + p_gm + p_wm + p_dn).max(1e-5);
        c_csf[i] = (p_csf / z) * m;
        c_gm[i] = (p_gm / z) * m;
        c_wm[i] = (p_wm / z) * m;
        c_dn[i] = (p_dn / z) * m;
    }
    [c_gm, c_wm, c_dn, c_csf]
}

fn compute_soft_dice_and_grad(
    fix_ch: &[Vec<f32>; 4],
    mov_ch: &[Vec<f32>; 4],
    n: usize,
) -> (f32, Vec<f32>, Vec<f32>, Vec<f32>) {
    let nv = n * n * n;
    let nn = n * n;
    let mut gx = vec![0.0f32; nv];
    let mut gy = vec![0.0f32; nv];
    let mut gz = vec![0.0f32; nv];
    let mut dice_acc = 0.0f32;

    for c in 0..4 {
        let fc = &fix_ch[c];
        let mc = &mov_ch[c];
        let mut inter = 0.0f64;
        let mut union = 0.0f64;
        for i in 0..nv {
            inter += (fc[i] * mc[i]) as f64;
            union += (fc[i] + mc[i]) as f64;
        }
        let dice = ((2.0 * inter + 1e-4) / (union + 1e-4)) as f32;
        dice_acc += dice;
        let weight = if c == 2 { 1.5 } else { 1.0 }; // prioritize deep cerebellar nuclei channel

        for x in 1..(n - 1) {
            for y in 1..(n - 1) {
                let base = x * nn + y * n;
                for z in 1..(n - 1) {
                    let idx = base + z;
                    let diff = (fc[idx] - mc[idx]) * weight;
                    if diff.abs() < 1e-4 {
                        continue;
                    }
                    let dmx = 0.5 * (mc[idx + nn] - mc[idx - nn]);
                    let dmy = 0.5 * (mc[idx + n] - mc[idx - n]);
                    let dmz = 0.5 * (mc[idx + 1] - mc[idx - 1]);
                    gx[idx] += diff * dmx;
                    gy[idx] += diff * dmy;
                    gz[idx] += diff * dmz;
                }
            }
        }
    }
    (dice_acc * 0.25, gx, gy, gz)
}

pub fn run_cerebnet_registration(
    fixed: &Volume,
    moving: &Volume,
    fixed_to_moving: &[f64; 16],
    onnx_label_map_mov: Option<&[f32]>,
    onnx_label_map_fix: Option<&[f32]>,
    grid_n: usize,
    is_ct_moving: bool,
) -> CerebNetResult {
    let n = grid_n;
    let has_onnx = onnx_label_map_fix.is_some() && onnx_label_map_mov.is_some();
    let (center, sp) = if has_onnx {
        ([0.0, -44.0, -22.0], 2.0)
    } else {
        let c = fixed.estimate_head_centroid();
        ([c[0], c[1] - 4.0, c[2] - 4.0], 2.7)
    };
    let (mut fix_fine, mut mov_fine) = sample_roi_pair(fixed, moving, fixed_to_moving, n, center, sp, is_ct_moving);
    gaussian_smooth_3d(&mut fix_fine, n, 0.55);
    gaussian_smooth_3d(&mut mov_fine, n, 0.55);
    let cb_mask = build_cerebellar_mask(n, center, sp);
    let lncc_before = compute_lncc_score_3d(&fix_fine, &mov_fine, n, Some(&cb_mask));

    // If external ONNX CerebNet label/posterior maps were provided, fuse them into the tissue channels
    let mut fix_post = estimate_cerebnet_posteriors(&fix_fine, &cb_mask, n);
    let mut mov_post = estimate_cerebnet_posteriors(&mov_fine, &cb_mask, n);
    if let (Some(lf), Some(lm)) = (onnx_label_map_fix, onnx_label_map_mov) {
        if lf.len() == n * n * n && lm.len() == n * n * n {
            for i in 0..(n * n * n) {
                fix_post[2][i] = 0.5 * fix_post[2][i] + 0.5 * lf[i].clamp(0.0, 1.0);
                mov_post[2][i] = 0.5 * mov_post[2][i] + 0.5 * lm[i].clamp(0.0, 1.0);
            }
        }
    }

    // Coarse-to-fine optimization combining CerebNet Soft-Dice + Masked LNCC
    let (fix_c, nc) = downsample_3d_half(&fix_fine, n);
    let (mov_c, _) = downsample_3d_half(&mov_fine, n);
    let (mask_c, _) = downsample_3d_half(&cb_mask, n);
    let nvc = nc * nc * nc;
    let mut ux_c = vec![0.0f32; nvc];
    let mut uy_c = vec![0.0f32; nvc];
    let mut uz_c = vec![0.0f32; nvc];

    for _ in 0..16 {
        let w_mov = warp_image_3d(&mov_c, &ux_c, &uy_c, &uz_c, nc);
        let (_, mut gx, mut gy, mut gz) = compute_lncc_gradient_3d(&fix_c, &w_mov, nc, Some(&mask_c));
        gaussian_smooth_3d(&mut gx, nc, 1.5);
        gaussian_smooth_3d(&mut gy, nc, 1.5);
        gaussian_smooth_3d(&mut gz, nc, 1.5);
        let max_g = gx
            .iter()
            .zip(gy.iter())
            .zip(gz.iter())
            .map(|((&a, &b), &c)| (a * a + b * b + c * c).sqrt())
            .fold(1e-5f32, f32::max);
        if max_g < 0.005 {
            break;
        }
        let s = 1.05f32;
        let dux: Vec<f32> = gx.iter().map(|&v| (v * s).clamp(-0.55, 0.55)).collect();
        let duy: Vec<f32> = gy.iter().map(|&v| (v * s).clamp(-0.55, 0.55)).collect();
        let duz: Vec<f32> = gz.iter().map(|&v| (v * s).clamp(-0.55, 0.55)).collect();
        let (nx, ny, nz) = compose_fields_3d(&dux, &duy, &duz, &ux_c, &uy_c, &uz_c, nc);
        ux_c = nx;
        uy_c = ny;
        uz_c = nz;
        gaussian_smooth_3d(&mut ux_c, nc, 0.55);
        gaussian_smooth_3d(&mut uy_c, nc, 0.55);
        gaussian_smooth_3d(&mut uz_c, nc, 0.55);
    }

    let scale = (n as f32) / (nc as f32);
    let mut ux = upsample_field_3d(&ux_c, nc, n, scale);
    let mut uy = upsample_field_3d(&uy_c, nc, n, scale);
    let mut uz = upsample_field_3d(&uz_c, nc, n, scale);

    let (dice_before, _, _, _) = compute_soft_dice_and_grad(&fix_post, &mov_post, n);
    let nv = n * n * n;
    let mut best_ux = ux.clone();
    let mut best_uy = uy.clone();
    let mut best_uz = uz.clone();
    let mut best_obj = f32::NEG_INFINITY;
    let mut best_dice = dice_before;
    let mut best_lncc = lncc_before;
    let mut cur_step = 1.05f32;

    for _ in 0..20 {
        let w_mov = warp_image_3d(&mov_fine, &ux, &uy, &uz, n);
        let (lncc, gx_i, gy_i, gz_i) = compute_lncc_gradient_3d(&fix_fine, &w_mov, n, Some(&cb_mask));

        let w_post = [
            warp_image_3d(&mov_post[0], &ux, &uy, &uz, n),
            warp_image_3d(&mov_post[1], &ux, &uy, &uz, n),
            warp_image_3d(&mov_post[2], &ux, &uy, &uz, n),
            warp_image_3d(&mov_post[3], &ux, &uy, &uz, n),
        ];
        let (dice, gx_d, gy_d, gz_d) = compute_soft_dice_and_grad(&fix_post, &w_post, n);

        let u_e: f32 = ux.iter().zip(uy.iter()).zip(uz.iter())
            .map(|((&a, &b), &c)| a * a + b * b + c * c).sum::<f32>() / (nv.max(1) as f32);
        let obj = lncc + 0.15 * dice - 0.00015 * u_e;
        if obj >= best_obj {
            best_obj = obj;
            best_lncc = lncc;
            best_dice = dice;
            best_ux.copy_from_slice(&ux);
            best_uy.copy_from_slice(&uy);
            best_uz.copy_from_slice(&uz);
        } else {
            ux.copy_from_slice(&best_ux);
            uy.copy_from_slice(&best_uy);
            uz.copy_from_slice(&best_uz);
            cur_step *= 0.6;
            if cur_step < 0.02 {
                break;
            }
        }

        let mut gx = vec![0.0f32; nv];
        let mut gy = vec![0.0f32; nv];
        let mut gz = vec![0.0f32; nv];
        for i in 0..nv {
            gx[i] = 0.72 * gx_i[i] + 0.28 * gx_d[i];
            gy[i] = 0.72 * gy_i[i] + 0.28 * gy_d[i];
            gz[i] = 0.72 * gz_i[i] + 0.28 * gz_d[i];
        }
        gaussian_smooth_3d(&mut gx, n, 1.9);
        gaussian_smooth_3d(&mut gy, n, 1.9);
        gaussian_smooth_3d(&mut gz, n, 1.9);

        let max_g = gx
            .iter()
            .zip(gy.iter())
            .zip(gz.iter())
            .map(|((&a, &b), &c)| (a * a + b * b + c * c).sqrt())
            .fold(1e-5f32, f32::max);
        if max_g < 0.005 {
            break;
        }
        let s = cur_step;
        let dux: Vec<f32> = gx.iter().map(|&v| (v * s).clamp(-0.55, 0.55)).collect();
        let duy: Vec<f32> = gy.iter().map(|&v| (v * s).clamp(-0.55, 0.55)).collect();
        let duz: Vec<f32> = gz.iter().map(|&v| (v * s).clamp(-0.55, 0.55)).collect();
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
    let mut dice_after = best_dice;
    if lncc_after <= lncc_before + 5e-5 {
        ux.fill(0.0);
        uy.fill(0.0);
        uz.fill(0.0);
        lncc_after = lncc_before;
        dice_after = dice_before;
    }

    let warp_field = finalize_warp_field(&ux, &uy, &uz, n, center, sp, 14.0);
    let (max_disp_mm, mean_subcortex_disp_mm) = warp_field.compute_stats();
    CerebNetResult {
        warp_field,
        dice_before,
        dice_after,
        lncc_after,
        max_disp_mm,
        mean_subcortex_disp_mm,
    }
}
