//! uniGradICON (with Deep-Brain & Cerebellar Priority Masking) Registration & Instance Optimization
//! Reference: Tian et al., CVPR (2023) & IEEE TMI (2024) — GradICON / uniGradICON

use crate::cerebnet::build_cerebellar_mask;
use crate::volume::{
    compose_fields_3d, compute_lncc_gradient_3d, compute_lncc_score_3d, downsample_3d_half,
    finalize_warp_field, gaussian_smooth_3d, sample_roi_pair, upsample_field_3d, warp_image_3d,
    Volume, WarpField,
};

pub struct UniGradIconResult {
    pub warp_field: WarpField,
    pub lncc_before: f32,
    pub lncc_after: f32,
    pub inv_consistency_err_mm: f32,
    pub max_disp_mm: f64,
    pub mean_subcortex_disp_mm: f64,
}

/// Gradient Inverse Consistency (GradICON) residual R = phi_AB o phi_BA - Id
/// and symmetric negative-Laplacian regularization pull-back enforcing ||nabla R||_F^2 -> 0.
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

    for x in 1..(n - 1) {
        for y in 1..(n - 1) {
            let base = x * nn + y * n;
            for z in 1..(n - 1) {
                let i = base + z;
                let lap_x = rx[i - nn] + rx[i + nn] + rx[i - n] + rx[i + n] + rx[i - 1] + rx[i + 1] - 6.0 * rx[i];
                let lap_y = ry[i - nn] + ry[i + nn] + ry[i - n] + ry[i + n] + ry[i - 1] + ry[i + 1] - 6.0 * ry[i];
                let lap_z = rz[i - nn] + rz[i + nn] + rz[i - n] + rz[i + n] + rz[i - 1] + rz[i + 1] - 6.0 * rz[i];

                let corr_x = lambda * (0.20 * lap_x - 0.45 * rx[i]);
                let corr_y = lambda * (0.20 * lap_y - 0.45 * ry[i]);
                let corr_z = lambda * (0.20 * lap_z - 0.45 * rz[i]);

                ab_x[i] += corr_x;
                ab_y[i] += corr_y;
                ab_z[i] += corr_z;
                ba_x[i] += corr_x;
                ba_y[i] += corr_y;
                ba_z[i] += corr_z;
            }
        }
    }

    (err_sum / nv.max(1) as f64) as f32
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
    let (center, sp) = if init_warp_ab.is_some() {
        ([0.0, -44.0, -22.0], 2.0)
    } else {
        let c = fixed.estimate_head_centroid();
        ([c[0], c[1] - 4.0, c[2] - 4.0], 2.7)
    };
    let (mut fix_raw, mut mov_raw) = sample_roi_pair(fixed, moving, fixed_to_moving, n, center, sp, is_ct_moving);
    gaussian_smooth_3d(&mut fix_raw, n, 0.55);
    gaussian_smooth_3d(&mut mov_raw, n, 0.55);
    // Weight the LNCC objective/gradient by `cb_mask` WITHOUT multiplying raw intensities before warping
    // (multiplying intensities before warping creates artificial mask-border gradients!).
    let cb_mask = build_cerebellar_mask(n, center, sp);
    let lncc_before = compute_lncc_score_3d(&fix_raw, &mov_raw, n, Some(&cb_mask));
    let nv = n * n * n;

    let (mut ab_x, mut ab_y, mut ab_z, mut ba_x, mut ba_y, mut ba_z) =
        if let Some((ix, iy, iz)) = init_warp_ab {
            let bx: Vec<f32> = ix.iter().map(|&v| -v).collect();
            let by: Vec<f32> = iy.iter().map(|&v| -v).collect();
            let bz: Vec<f32> = iz.iter().map(|&v| -v).collect();
            (ix.to_vec(), iy.to_vec(), iz.to_vec(), bx, by, bz)
        } else {
            let (mut fix_c, nc) = downsample_3d_half(&fix_raw, n);
            let (mut mov_c, _) = downsample_3d_half(&mov_raw, n);
            let (mask_c, _) = downsample_3d_half(&cb_mask, n);
            gaussian_smooth_3d(&mut fix_c, nc, 0.7);
            gaussian_smooth_3d(&mut mov_c, nc, 0.7);
            let nvc = nc * nc * nc;
            let mut abx_c = vec![0.0f32; nvc];
            let mut aby_c = vec![0.0f32; nvc];
            let mut abz_c = vec![0.0f32; nvc];
            let mut bax_c = vec![0.0f32; nvc];
            let mut bay_c = vec![0.0f32; nvc];
            let mut baz_c = vec![0.0f32; nvc];

            for _ in 0..16 {
                let w_ab = warp_image_3d(&mov_c, &abx_c, &aby_c, &abz_c, nc);
                let w_ba = warp_image_3d(&fix_c, &bax_c, &bay_c, &baz_c, nc);
                let (_, mut g_abx, mut g_aby, mut g_abz) =
                    compute_lncc_gradient_3d(&fix_c, &w_ab, nc, Some(&mask_c));
                let (_, mut g_bax, mut g_bay, mut g_baz) =
                    compute_lncc_gradient_3d(&mov_c, &w_ba, nc, Some(&mask_c));

                gaussian_smooth_3d(&mut g_abx, nc, 1.6);
                gaussian_smooth_3d(&mut g_aby, nc, 1.6);
                gaussian_smooth_3d(&mut g_abz, nc, 1.6);
                gaussian_smooth_3d(&mut g_bax, nc, 1.6);
                gaussian_smooth_3d(&mut g_bay, nc, 1.6);
                gaussian_smooth_3d(&mut g_baz, nc, 1.6);

                let m_ab = g_abx.iter().zip(g_aby.iter()).zip(g_abz.iter())
                    .map(|((&x, &y), &z)| (x * x + y * y + z * z).sqrt()).fold(1e-5f32, f32::max);
                let m_ba = g_bax.iter().zip(g_bay.iter()).zip(g_baz.iter())
                    .map(|((&x, &y), &z)| (x * x + y * y + z * z).sqrt()).fold(1e-5f32, f32::max);
                if m_ab < 0.005 && m_ba < 0.005 {
                    break;
                }
                let s_ab = 0.95f32;
                let s_ba = 0.95f32;
                let du_abx: Vec<f32> = g_abx.iter().map(|&v| (v * s_ab).clamp(-0.55, 0.55)).collect();
                let du_aby: Vec<f32> = g_aby.iter().map(|&v| (v * s_ab).clamp(-0.55, 0.55)).collect();
                let du_abz: Vec<f32> = g_abz.iter().map(|&v| (v * s_ab).clamp(-0.55, 0.55)).collect();
                let du_bax: Vec<f32> = g_bax.iter().map(|&v| (v * s_ba).clamp(-0.55, 0.55)).collect();
                let du_bay: Vec<f32> = g_bay.iter().map(|&v| (v * s_ba).clamp(-0.55, 0.55)).collect();
                let du_baz: Vec<f32> = g_baz.iter().map(|&v| (v * s_ba).clamp(-0.55, 0.55)).collect();

                let (nabx, naby, nabz) = compose_fields_3d(&du_abx, &du_aby, &du_abz, &abx_c, &aby_c, &abz_c, nc);
                let (nbax, nbay, nbaz) = compose_fields_3d(&du_bax, &du_bay, &du_baz, &bax_c, &bay_c, &baz_c, nc);
                abx_c = nabx; aby_c = naby; abz_c = nabz;
                bax_c = nbax; bay_c = nbay; baz_c = nbaz;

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
            )
        };

    // Fine-level GradICON Instance Optimization (IO)
    let mut best_abx = ab_x.clone();
    let mut best_aby = ab_y.clone();
    let mut best_abz = ab_z.clone();
    let mut best_obj = f32::NEG_INFINITY;
    let mut best_lncc = lncc_before;
    let mut best_ic = 0.0f32;
    let mut ic_err = 0.0f32;
    let mut cur_step = 0.95f32;
    let io_iters = if init_warp_ab.is_some() { 14 } else { 20 };

    for _ in 0..io_iters {
        let w_ab = warp_image_3d(&mov_raw, &ab_x, &ab_y, &ab_z, n);
        let w_ba = warp_image_3d(&fix_raw, &ba_x, &ba_y, &ba_z, n);
        let (lf, mut g_abx, mut g_aby, mut g_abz) =
            compute_lncc_gradient_3d(&fix_raw, &w_ab, n, Some(&cb_mask));
        let (_, mut g_bax, mut g_bay, mut g_baz) =
            compute_lncc_gradient_3d(&mov_raw, &w_ba, n, Some(&cb_mask));

        let u_e: f32 = ab_x.iter().zip(ab_y.iter()).zip(ab_z.iter())
            .map(|((&a, &b), &c)| a * a + b * b + c * c).sum::<f32>() / (nv.max(1) as f32);
        let obj = lf - 0.00015 * u_e;
        if obj >= best_obj {
            best_obj = obj;
            best_lncc = lf;
            best_ic = ic_err;
            best_abx.copy_from_slice(&ab_x);
            best_aby.copy_from_slice(&ab_y);
            best_abz.copy_from_slice(&ab_z);
        } else {
            ab_x.copy_from_slice(&best_abx);
            ab_y.copy_from_slice(&best_aby);
            ab_z.copy_from_slice(&best_abz);
            cur_step *= 0.6;
            if cur_step < 0.02 {
                break;
            }
        }

        gaussian_smooth_3d(&mut g_abx, n, 1.9);
        gaussian_smooth_3d(&mut g_aby, n, 1.9);
        gaussian_smooth_3d(&mut g_abz, n, 1.9);
        gaussian_smooth_3d(&mut g_bax, n, 1.9);
        gaussian_smooth_3d(&mut g_bay, n, 1.9);
        gaussian_smooth_3d(&mut g_baz, n, 1.9);

        let m_ab = g_abx.iter().zip(g_aby.iter()).zip(g_abz.iter())
            .map(|((&x, &y), &z)| (x * x + y * y + z * z).sqrt()).fold(1e-5f32, f32::max);
        let m_ba = g_bax.iter().zip(g_bay.iter()).zip(g_baz.iter())
            .map(|((&x, &y), &z)| (x * x + y * y + z * z).sqrt()).fold(1e-5f32, f32::max);
        if m_ab < 0.005 && m_ba < 0.005 {
            break;
        }
        let s_ab = cur_step;
        let s_ba = cur_step;

        let du_abx: Vec<f32> = g_abx.iter().map(|&v| (v * s_ab).clamp(-0.55, 0.55)).collect();
        let du_aby: Vec<f32> = g_aby.iter().map(|&v| (v * s_ab).clamp(-0.55, 0.55)).collect();
        let du_abz: Vec<f32> = g_abz.iter().map(|&v| (v * s_ab).clamp(-0.55, 0.55)).collect();
        let du_bax: Vec<f32> = g_bax.iter().map(|&v| (v * s_ba).clamp(-0.55, 0.55)).collect();
        let du_bay: Vec<f32> = g_bay.iter().map(|&v| (v * s_ba).clamp(-0.55, 0.55)).collect();
        let du_baz: Vec<f32> = g_baz.iter().map(|&v| (v * s_ba).clamp(-0.55, 0.55)).collect();

        let (nabx, naby, nabz) = compose_fields_3d(&du_abx, &du_aby, &du_abz, &ab_x, &ab_y, &ab_z, n);
        let (nbax, nbay, nbaz) = compose_fields_3d(&du_bax, &du_bay, &du_baz, &ba_x, &ba_y, &ba_z, n);
        ab_x = nabx; ab_y = naby; ab_z = nabz;
        ba_x = nbax; ba_y = nbay; ba_z = nbaz;

        ic_err = gradicon_regularization_step(
            &mut ab_x, &mut ab_y, &mut ab_z,
            &mut ba_x, &mut ba_y, &mut ba_z,
            n, 0.25,
        );
        gaussian_smooth_3d(&mut ab_x, n, 0.50);
        gaussian_smooth_3d(&mut ab_y, n, 0.50);
        gaussian_smooth_3d(&mut ab_z, n, 0.50);
        gaussian_smooth_3d(&mut ba_x, n, 0.50);
        gaussian_smooth_3d(&mut ba_y, n, 0.50);
        gaussian_smooth_3d(&mut ba_z, n, 0.50);
    }

    ab_x = best_abx;
    ab_y = best_aby;
    ab_z = best_abz;
    let mut lncc_after = best_lncc;
    if lncc_after <= lncc_before + 5e-5 {
        ab_x.fill(0.0);
        ab_y.fill(0.0);
        ab_z.fill(0.0);
        lncc_after = lncc_before;
        best_ic = 0.0;
    }

    let warp_field = finalize_warp_field(&ab_x, &ab_y, &ab_z, n, center, sp, 14.0);
    let (max_disp_mm, mean_subcortex_disp_mm) = warp_field.compute_stats();
    UniGradIconResult {
        warp_field,
        lncc_before,
        lncc_after,
        inv_consistency_err_mm: (best_ic * sp as f32 * 100.0).round() / 100.0,
        max_disp_mm,
        mean_subcortex_disp_mm,
    }
}
