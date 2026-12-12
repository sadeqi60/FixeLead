//! uniGradICON (with Cerebellar Masking) Registration & Instance Optimization Engine
//! Reference: Tian et al., CVPR (2023) & IEEE TMI (2024) — GradICON / uniGradICON
//!
//! Algorithm:
//!   - Applies smooth infratentorial cerebellar mask M_cb(x) before & during registration
//!   - Bidirectional diffeomorphic maps phi_AB (fixed -> moving) and phi_BA (moving -> fixed)
//!   - Explicit Gradient Inverse Consistency (GradICON) regularization:
//!         L_GradICON = lambda * || nabla(phi_AB o phi_BA - Id) ||_F^2
//!   - Can initialize from an ONNX WebGPU uniGradICON warp prediction and perform
//!     ultra-fast Rust Instance Optimization (IO), or run standalone from zero warp.

use crate::cerebnet::build_cerebellar_mask;
use crate::volume::{
    compose_fields_3d, compute_lncc_gradient_3d, downsample_3d_half, finalize_warp_field,
    gaussian_smooth_3d, sample_roi_pair, upsample_field_3d, warp_image_3d, Volume, WarpField,
};

pub struct UniGradIconResult {
    pub warp_field: WarpField,
    pub lncc_before: f32,
    pub lncc_after: f32,
    pub inv_consistency_err_mm: f32,
    pub max_disp_mm: f64,
    pub mean_subcortex_disp_mm: f64,
}

/// Compute Gradient Inverse Consistency (GradICON) residual R = phi_AB o phi_BA - Id
/// and its negative Laplacian pull-back force to enforce ||nabla R||_F^2 -> 0.
fn gradicon_regularization_step(
    ab_x: &mut [f32], ab_y: &mut [f32], ab_z: &mut [f32],
    ba_x: &mut [f32], ba_y: &mut [f32], ba_z: &mut [f32],
    n: usize,
    lambda: f32,
) -> f32 {
    let nv = n * n * n;
    let nn = n * n;
    let (rx, ry, rz) = compose_fields_3d(ab_x, ab_y, ab_z, ba_x, ba_y, ba_z, n);

    let mut err_sum = 0.0f64;
    for i in 0..nv {
        err_sum += (rx[i] * rx[i] + ry[i] * ry[i] + rz[i] * rz[i]).sqrt() as f64;
    }

    // Apply negative gradient of ||nabla R||_F^2 (proportional to +Laplacian(R) - R)
    // to both phi_AB and phi_BA symmetrically
    for x in 1..(n - 1) {
        for y in 1..(n - 1) {
            let base = x * nn + y * n;
            for z in 1..(n - 1) {
                let i = base + z;
                let lap_x = rx[i - nn] + rx[i + nn] + rx[i - n] + rx[i + n] + rx[i - 1] + rx[i + 1] - 6.0 * rx[i];
                let lap_y = ry[i - nn] + ry[i + nn] + ry[i - n] + ry[i + n] + ry[i - 1] + ry[i + 1] - 6.0 * ry[i];
                let lap_z = rz[i - nn] + rz[i + nn] + rz[i - n] + rz[i + n] + rz[i - 1] + rz[i + 1] - 6.0 * rz[i];

                let corr_x = lambda * (0.25 * lap_x - 0.5 * rx[i]);
                let corr_y = lambda * (0.25 * lap_y - 0.5 * ry[i]);
                let corr_z = lambda * (0.25 * lap_z - 0.5 * rz[i]);

                ab_x[i] += corr_x;
                ab_y[i] += corr_y;
                ab_z[i] += corr_z;
                ba_x[i] += corr_x;
                ba_y[i] += corr_y;
                ba_z[i] += corr_z;
            }
        }
    }

    (err_sum / nv as f64) as f32
}

pub fn run_unigradicon_masked(
    fixed: &Volume,
    moving: &Volume,
    fixed_to_moving: &[f64; 16],
    init_warp_ab: Option<(&[f32], &[f32], &[f32])>,
    grid_n: usize,
    is_ct_moving: bool,
) -> UniGradIconResult {
    let n = grid_n;
    let sp = 2.0;
    let center = [0.0, -44.0, -22.0];
    let (fix_raw, mov_raw) = sample_roi_pair(fixed, moving, fixed_to_moving, n, center, sp, is_ct_moving);
    let cb_mask = build_cerebellar_mask(n, center, sp);

    // Apply cerebellar masking to both volumes (zeroing supratentorial/neck distractors)
    let nv = n * n * n;
    let fix_masked: Vec<f32> = (0..nv).map(|i| fix_raw[i] * cb_mask[i]).collect();
    let mov_masked: Vec<f32> = (0..nv).map(|i| mov_raw[i] * cb_mask[i]).collect();

    let (mut ab_x, mut ab_y, mut ab_z, mut ba_x, mut ba_y, mut ba_z, lncc_before) =
        if let Some((ix, iy, iz)) = init_warp_ab {
            // Initialize from ONNX WebGPU uniGradICON prediction -> run fast Instance Optimization (IO)
            let bx: Vec<f32> = ix.iter().map(|&v| -v).collect();
            let by: Vec<f32> = iy.iter().map(|&v| -v).collect();
            let bz: Vec<f32> = iz.iter().map(|&v| -v).collect();
            let w0 = warp_image_3d(&mov_masked, ix, iy, iz, n);
            let (l0, _, _, _) = compute_lncc_gradient_3d(&fix_masked, &w0, n, Some(&cb_mask));
            (ix.to_vec(), iy.to_vec(), iz.to_vec(), bx, by, bz, l0)
        } else {
            // Multi-scale coarse warm-start in Rust
            let (fix_c, nc) = downsample_3d_half(&fix_masked, n);
            let (mov_c, _) = downsample_3d_half(&mov_masked, n);
            let (mask_c, _) = downsample_3d_half(&cb_mask, n);
            let nvc = nc * nc * nc;
            let mut abx_c = vec![0.0f32; nvc];
            let mut aby_c = vec![0.0f32; nvc];
            let mut abz_c = vec![0.0f32; nvc];
            let mut bax_c = vec![0.0f32; nvc];
            let mut bay_c = vec![0.0f32; nvc];
            let mut baz_c = vec![0.0f32; nvc];
            let mut l0 = 0.0f32;

            for it in 0..14 {
                let w_ab = warp_image_3d(&mov_c, &abx_c, &aby_c, &abz_c, nc);
                let w_ba = warp_image_3d(&fix_c, &bax_c, &bay_c, &baz_c, nc);
                let (lf, mut g_abx, mut g_aby, mut g_abz) =
                    compute_lncc_gradient_3d(&fix_c, &w_ab, nc, Some(&mask_c));
                let (_, mut g_bax, mut g_bay, mut g_baz) =
                    compute_lncc_gradient_3d(&mov_c, &w_ba, nc, Some(&mask_c));
                if it == 0 {
                    l0 = lf;
                }
                gaussian_smooth_3d(&mut g_abx, nc, 1.5);
                gaussian_smooth_3d(&mut g_aby, nc, 1.5);
                gaussian_smooth_3d(&mut g_abz, nc, 1.5);
                gaussian_smooth_3d(&mut g_bax, nc, 1.5);
                gaussian_smooth_3d(&mut g_bay, nc, 1.5);
                gaussian_smooth_3d(&mut g_baz, nc, 1.5);

                let m_ab = g_abx.iter().zip(g_aby.iter()).zip(g_abz.iter())
                    .map(|((&x, &y), &z)| (x * x + y * y + z * z).sqrt()).fold(1e-5f32, f32::max);
                let m_ba = g_bax.iter().zip(g_bay.iter()).zip(g_baz.iter())
                    .map(|((&x, &y), &z)| (x * x + y * y + z * z).sqrt()).fold(1e-5f32, f32::max);
                let s_ab = 0.35 / m_ab.max(0.6);
                let s_ba = 0.35 / m_ba.max(0.6);
                for i in 0..nvc {
                    abx_c[i] += g_abx[i] * s_ab;
                    aby_c[i] += g_aby[i] * s_ab;
                    abz_c[i] += g_abz[i] * s_ab;
                    bax_c[i] += g_bax[i] * s_ba;
                    bay_c[i] += g_bay[i] * s_ba;
                    baz_c[i] += g_baz[i] * s_ba;
                }
                gradicon_regularization_step(
                    &mut abx_c, &mut aby_c, &mut abz_c,
                    &mut bax_c, &mut bay_c, &mut baz_c,
                    nc, 0.35,
                );
            }

            let scale = (n as f32) / (nc as f32);
            (
                upsample_field_3d(&abx_c, nc, n, scale),
                upsample_field_3d(&aby_c, nc, n, scale),
                upsample_field_3d(&abz_c, nc, n, scale),
                upsample_field_3d(&bax_c, nc, n, scale),
                upsample_field_3d(&bay_c, nc, n, scale),
                upsample_field_3d(&baz_c, nc, n, scale),
                l0,
            )
        };

    // Fine-level GradICON Instance Optimization (IO) with cerebellar masking
    let mut lncc_after = lncc_before;
    let mut ic_err = 0.0f32;
    let io_iters = if init_warp_ab.is_some() { 10 } else { 14 };

    for _ in 0..io_iters {
        let w_ab = warp_image_3d(&mov_masked, &ab_x, &ab_y, &ab_z, n);
        let w_ba = warp_image_3d(&fix_masked, &ba_x, &ba_y, &ba_z, n);
        let (lf, mut g_abx, mut g_aby, mut g_abz) =
            compute_lncc_gradient_3d(&fix_masked, &w_ab, n, Some(&cb_mask));
        let (_, mut g_bax, mut g_bay, mut g_baz) =
            compute_lncc_gradient_3d(&mov_masked, &w_ba, n, Some(&cb_mask));
        lncc_after = lf;

        gaussian_smooth_3d(&mut g_abx, n, 1.8);
        gaussian_smooth_3d(&mut g_aby, n, 1.8);
        gaussian_smooth_3d(&mut g_abz, n, 1.8);
        gaussian_smooth_3d(&mut g_bax, n, 1.8);
        gaussian_smooth_3d(&mut g_bay, n, 1.8);
        gaussian_smooth_3d(&mut g_baz, n, 1.8);

        let m_ab = g_abx.iter().zip(g_aby.iter()).zip(g_abz.iter())
            .map(|((&x, &y), &z)| (x * x + y * y + z * z).sqrt()).fold(1e-5f32, f32::max);
        let m_ba = g_bax.iter().zip(g_bay.iter()).zip(g_baz.iter())
            .map(|((&x, &y), &z)| (x * x + y * y + z * z).sqrt()).fold(1e-5f32, f32::max);
        let s_ab = 0.28 / m_ab.max(0.6);
        let s_ba = 0.28 / m_ba.max(0.6);

        for i in 0..nv {
            ab_x[i] += g_abx[i] * s_ab;
            ab_y[i] += g_aby[i] * s_ab;
            ab_z[i] += g_abz[i] * s_ab;
            ba_x[i] += g_bax[i] * s_ba;
            ba_y[i] += g_bay[i] * s_ba;
            ba_z[i] += g_baz[i] * s_ba;
        }

        ic_err = gradicon_regularization_step(
            &mut ab_x, &mut ab_y, &mut ab_z,
            &mut ba_x, &mut ba_y, &mut ba_z,
            n, 0.35,
        );
    }

    // Mask final displacement smoothly to the cerebellar region
    for i in 0..nv {
        let w = 0.2 + 0.8 * cb_mask[i];
        ab_x[i] *= w;
        ab_y[i] *= w;
        ab_z[i] *= w;
    }

    let warp_field = finalize_warp_field(&ab_x, &ab_y, &ab_z, n, center, sp, 14.0);
    let (max_disp_mm, mean_subcortex_disp_mm) = warp_field.compute_stats();
    UniGradIconResult {
        warp_field,
        lncc_before,
        lncc_after,
        inv_consistency_err_mm: (ic_err * sp as f32 * 100.0).round() / 100.0,
        max_disp_mm,
        mean_subcortex_disp_mm,
    }
}
