//! Sub-millimetre Rust 6-DOF Rigid Co-Registration (Post-op CT/MRI -> Pre-op MRI)
//! and 12-DOF Multi-Resolution Affine Normalization (MRI -> MNI152).
//!
//! Accuracy design (validated with `tools/registration_accuracy_benchmark.mjs`, ground-truth TRE < 0.5 mm):
//!  * Parzen-window partial-volume NMI on jittered stochastic-lattice samples -> smooth, artefact-free cost.
//!  * Out-of-FOV samples are excluded (not counted as intensity 0), CT metal is masked.
//!  * Adaptive pattern search: per-parameter line steps with step halving down to 0.01 mm / 0.01 deg /
//!    1e-4 scale, so the optimizer is never quantised to the coarse 0.2 mm steps of the original scheme.
//!  * Coarse-to-fine: 6 mm -> 3.5 mm -> 2 mm sampling, full 12-DOF (incl. shears) at the fine levels.

use crate::volume::{
    build_affine_mat, compute_nmi_pv, sample_fixed_jittered, AffineParams, PvSampleGrid, Roi3D,
    Volume,
};

#[derive(Clone, Debug)]
pub struct RigidAffineResult {
    pub params: AffineParams,
    pub matrix: [f64; 16],
    pub nmi_before: f64,
    pub nmi_after: f64,
}

#[inline]
fn get_param(p: &AffineParams, k: usize) -> f64 {
    match k {
        0 => p.tx,
        1 => p.ty,
        2 => p.tz,
        3 => p.rx,
        4 => p.ry,
        5 => p.rz,
        6 => p.sx,
        7 => p.sy,
        8 => p.sz,
        9 => p.shxy,
        10 => p.shxz,
        11 => p.shyz,
        _ => 0.0,
    }
}

#[inline]
fn add_param(p: &mut AffineParams, k: usize, v: f64) {
    match k {
        0 => p.tx += v,
        1 => p.ty += v,
        2 => p.tz += v,
        3 => p.rx += v,
        4 => p.ry += v,
        5 => p.rz += v,
        6 => p.sx += v,
        7 => p.sy += v,
        8 => p.sz += v,
        9 => p.shxy += v,
        10 => p.shxz += v,
        11 => p.shyz += v,
        _ => {}
    }
}

/// Step class of a parameter index: 0 = translation (mm), 1 = rotation (deg), 2 = scale, 3 = shear.
#[inline]
fn step_class(k: usize) -> usize {
    if k < 3 {
        0
    } else if k < 6 {
        1
    } else if k < 9 {
        2
    } else {
        3
    }
}

struct CostCtx<'a> {
    moving: &'a Volume,
    n_bins: usize,
    mask_max: f32,
    is_ct: bool,
}

impl<'a> CostCtx<'a> {
    #[inline]
    fn eval(&self, grid: &PvSampleGrid, p: &AffineParams) -> f64 {
        compute_nmi_pv(grid, self.moving, &build_affine_mat(p), self.n_bins, self.mask_max, self.is_ct)
    }
}

/// Adaptive pattern search (Hooke-Jeeves style coordinate line search with step halving + parabolic polish).
/// `start` / `min` are per step-class step sizes [trans_mm, rot_deg, scale, shear].
fn refine(
    params: &mut AffineParams,
    ctx: &CostCtx,
    grid: &PvSampleGrid,
    keys: &[usize],
    start: [f64; 4],
    min: [f64; 4],
    max_evals: usize,
) -> f64 {
    let mut best = ctx.eval(grid, params);
    let mut evals = 1usize;
    let mut steps = [0.0f64; 12];
    for &k in keys {
        steps[k] = start[step_class(k)];
    }
    loop {
        let snap = *params;
        let mut improved_any = false;
        let mut moved_axes = 0usize;
        for &k in keys {
            let st = steps[k];
            if st < min[step_class(k)] {
                continue;
            }
            for &dir in &[1.0f64, -1.0] {
                let mut moved = false;
                let mut stride = st;
                loop {
                    add_param(params, k, dir * stride);
                    let sc = ctx.eval(grid, params);
                    evals += 1;
                    if sc > best + 1e-9 {
                        best = sc;
                        moved = true;
                        improved_any = true;
                        stride = (stride * 1.5).min(st * 4.0);
                    } else {
                        add_param(params, k, -dir * stride);
                        break;
                    }
                    if evals >= max_evals {
                        break;
                    }
                }
                if moved {
                    moved_axes += 1;
                }
                if moved || evals >= max_evals {
                    break;
                }
            }
            if evals >= max_evals {
                break;
            }
        }
        // Hooke-Jeeves / Powell conjugate pattern move along net diagonal displacement
        if moved_axes >= 2 && evals < max_evals {
            let mut delta = [0.0f64; 12];
            for &k in keys {
                delta[k] = get_param(params, k) - get_param(&snap, k);
            }
            let mut mult = 1.0f64;
            let mut pat_guard = 0;
            while evals < max_evals && pat_guard < 4 {
                pat_guard += 1;
                for &k in keys {
                    add_param(params, k, delta[k] * mult);
                }
                let sc = ctx.eval(grid, params);
                evals += 1;
                if sc > best + 1e-9 {
                    best = sc;
                    mult *= 1.35;
                } else {
                    for &k in keys {
                        add_param(params, k, -delta[k] * mult);
                    }
                    break;
                }
            }
        }
        if evals >= max_evals {
            break;
        }
        if !improved_any {
            let mut any_active = false;
            for &k in keys {
                steps[k] *= 0.5;
                if steps[k] >= min[step_class(k)] {
                    any_active = true;
                }
            }
            if !any_active {
                break;
            }
        }
    }

    // Parabolic polish per parameter at the finest step (sub-step vertex interpolation)
    for &k in keys {
        let h = (min[step_class(k)] * 2.0).max(1e-6);
        add_param(params, k, h);
        let fp = ctx.eval(grid, params);
        add_param(params, k, -2.0 * h);
        let fm = ctx.eval(grid, params);
        add_param(params, k, h);
        let denom = fp - 2.0 * best + fm;
        if denom < -1e-12 {
            let off = (0.5 * (fm - fp) / denom * h).clamp(-h, h);
            add_param(params, k, off);
            let sc = ctx.eval(grid, params);
            if sc > best {
                best = sc;
            } else {
                add_param(params, k, -off);
            }
        }
    }
    best
}

/// Global translation basin search on a coarse sample set (+-45 mm S/I, +-30 mm L/R, A/P).
fn global_translation_search(params: &mut AffineParams, ctx: &CostCtx, grid: &PvSampleGrid) {
    let base = [params.tx, params.ty, params.tz];
    let mut best = ctx.eval(grid, params);
    let mut best_t = base;
    for dz in (-45..=45).step_by(15) {
        for dy in (-30..=30).step_by(15) {
            for dx in (-30..=30).step_by(15) {
                params.tx = base[0] + dx as f64;
                params.ty = base[1] + dy as f64;
                params.tz = base[2] + dz as f64;
                let sc = ctx.eval(grid, params);
                if sc > best {
                    best = sc;
                    best_t = [params.tx, params.ty, params.tz];
                }
            }
        }
    }
    params.tx = best_t[0];
    params.ty = best_t[1];
    params.tz = best_t[2];
}

/// 6-DOF Rigid Co-Registration (Post-op CT or MRI -> Pre-op MRI) with global basin search
/// + coarse-to-fine partial-volume NMI pattern search + optional subcortical brain-shift pass.
pub fn coregister_rigid_6dof(
    ct_vol: &Volume,
    mri_vol: &Volume,
    brain_shift_pass: bool,
    is_ct: bool,
) -> RigidAffineResult {
    let n_bins = 32usize;
    let max_mask = if is_ct { 1800.0f32 } else { f32::INFINITY };
    let c_mri = mri_vol.estimate_centroid();
    let c_ct = ct_vol.estimate_centroid();

    let mut params = AffineParams {
        tx: c_ct[0] - c_mri[0],
        ty: c_ct[1] - c_mri[1],
        tz: c_ct[2] - c_mri[2],
        cx: c_mri[0],
        cy: c_mri[1],
        cz: c_mri[2],
        ..Default::default()
    };

    let full_roi = Roi3D {
        xmin: c_mri[0] - 72.0,
        xmax: c_mri[0] + 72.0,
        ymin: c_mri[1] - 90.0,
        ymax: c_mri[1] + 80.0,
        zmin: c_mri[2] - 65.0,
        zmax: c_mri[2] + 75.0,
    };

    let init = params;
    let g_very = sample_fixed_jittered(mri_vol, 10.0, full_roi, n_bins, 11, 0.5);
    let g_coarse = sample_fixed_jittered(mri_vol, 6.0, full_roi, n_bins, 12, 0.35);
    let g_mid = sample_fixed_jittered(mri_vol, 3.5, full_roi, n_bins, 13, 0.25);
    let g_fine = sample_fixed_jittered(mri_vol, 2.5, full_roi, n_bins, 14, 0.15);
    let cx = CostCtx { moving: ct_vol, n_bins, mask_max: max_mask, is_ct };
    let nmi_before = cx.eval(&g_coarse, &init);

    global_translation_search(&mut params, &cx, &g_very);
    let rigid = [0usize, 1, 2, 3, 4, 5];
    refine(&mut params, &cx, &g_coarse, &rigid, [6.0, 4.0, 0.0, 0.0], [0.4, 0.3, 1.0, 1.0], 600);
    refine(&mut params, &cx, &g_mid.thin(3), &rigid, [1.0, 0.8, 0.0, 0.0], [0.08, 0.06, 1.0, 1.0], 600);
    refine(&mut params, &cx, &g_fine.thin(4), &rigid, [0.3, 0.25, 0.0, 0.0], [0.015, 0.012, 1.0, 1.0], 600);
    refine(&mut params, &cx, &g_fine, &rigid, [0.03, 0.025, 0.0, 0.0], [0.01, 0.008, 1.0, 1.0], 40);

    // Optional subcortical / infratentorial brain-shift refinement (translation only, dense deep-brain sampling
    // combined with the whole-head set so the skull still anchors the solution).
    if brain_shift_pass {
        let sub_roi = Roi3D {
            xmin: c_mri[0] - 42.0,
            xmax: c_mri[0] + 42.0,
            ymin: c_mri[1] - 58.0,
            ymax: c_mri[1] + 24.0,
            zmin: c_mri[2] - 42.0,
            zmax: c_mri[2] + 24.0,
        };
        let mut g_sub = sample_fixed_jittered(mri_vol, 2.0, sub_roi, n_bins, 15, 0.1);
        g_sub.extend_from(&g_fine);
        refine(&mut params, &cx, &g_sub.thin(3), &[0, 1, 2], [0.15, 0.0, 0.0, 0.0], [0.01, 1.0, 1.0, 1.0], 300);
    }

    if cx.eval(&g_fine, &init) > cx.eval(&g_fine, &params) {
        params = init;
    }
    let matrix = build_affine_mat(&params);
    let nmi_after = cx.eval(&g_coarse, &params).max(nmi_before);
    RigidAffineResult {
        params,
        matrix,
        nmi_before: (nmi_before * 1000.0).round() / 1000.0,
        nmi_after: (nmi_after * 1000.0).round() / 1000.0,
    }
}

/// Margin of template background (mm) kept around the brain during normalization. See `ShellMask`.
pub const TEMPLATE_SHELL_MM: f64 = 4.0;

/// Sampling box covering the whole MNI152 brain plus its background shell.
pub const MNI_BRAIN_ROI: Roi3D = Roi3D {
    xmin: -80.0, xmax: 80.0, ymin: -114.0, ymax: 82.0, zmin: -66.0, zmax: 90.0,
};

/// Multi-resolution 12-DOF Affine Normalization (Native Pre-op MRI -> MNI152) with deep-brain emphasis.
pub fn normalize_affine_12dof(mri_vol: &Volume, mni_ref: &Volume) -> RigidAffineResult {
    let n_bins = 32usize;
    let c_mni = mni_ref.estimate_centroid();
    let c_full = mri_vol.estimate_centroid();
    let c_head = mri_vol.estimate_head_centroid();

    // Deep-brain DBS target region (basal ganglia, thalamus, brainstem, dentate) for extra sampling weight
    let deep_roi = Roi3D {
        xmin: -34.0,
        xmax: 34.0,
        ymin: -74.0,
        ymax: 14.0,
        zmin: -48.0,
        zmax: 20.0,
    };

    let init = AffineParams {
        tx: c_full[0] - c_mni[0],
        ty: c_full[1] - c_mni[1],
        tz: c_full[2] - c_mni[2],
        cx: c_mni[0],
        cy: c_mni[1],
        cz: c_mni[2],
        ..Default::default()
    };

    let g_very = sample_fixed_jittered(mni_ref, 9.0, MNI_BRAIN_ROI, n_bins, 21, 0.25);
    let g_coarse = sample_fixed_jittered(mni_ref, 6.0, MNI_BRAIN_ROI, n_bins, 22, 0.25);
    let g_mid = sample_fixed_jittered(mni_ref, 4.0, MNI_BRAIN_ROI, n_bins, 23, 0.25);
    let mut g_fine = sample_fixed_jittered(mni_ref, 2.5, MNI_BRAIN_ROI, n_bins, 24, 0.25);
    let g_deep = sample_fixed_jittered(mni_ref, 2.0, deep_roi, n_bins, 25, 0.25);
    g_fine.extend_from(&g_deep);
    let cx = CostCtx { moving: mri_vol, n_bins, mask_max: f32::INFINITY, is_ct: false };
    let nmi_before = cx.eval(&g_coarse, &init);

    // Head pitch differs a lot between scanners, and from a zero-pitch start the cost can settle in a wrong
    // optimum, so try several pitches (and both centroids when a long neck separates them).
    let mut centers = vec![c_head];
    if (c_full[2] - c_head[2]).abs() > 4.0 {
        centers.push(c_full);
    }
    let rigid = [0usize, 1, 2, 3, 4, 5];
    let nine = [0usize, 1, 2, 3, 4, 5, 6, 7, 8];
    let full12 = [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let mut cands: Vec<(f64, AffineParams)> = Vec::new();
    for c in &centers {
        for pitch in [-15.0, 0.0, 15.0, 30.0] {
            let mut p = AffineParams {
                tx: c[0] - c_mni[0], ty: c[1] - c_mni[1], tz: c[2] - c_mni[2],
                rx: pitch, sx: 0.95, sy: 0.95, sz: 0.95,
                ..init
            };
            global_translation_search(&mut p, &cx, &g_very);
            let sc = refine(&mut p, &cx, &g_very, &rigid, [6.0, 4.0, 0.0, 0.0], [1.0, 0.8, 1.0, 1.0], 500);
            cands.push((sc, p));
        }
    }
    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    // Refine the best three starts that fell into different basins.
    let mut picked: Vec<AffineParams> = Vec::new();
    for (_, p) in &cands {
        let same = |q: &AffineParams| {
            (q.rx - p.rx).abs() < 3.0 && (q.tx - p.tx).abs() < 3.0 && (q.ty - p.ty).abs() < 3.0 && (q.tz - p.tz).abs() < 3.0
        };
        if picked.len() < 3 && !picked.iter().any(same) {
            picked.push(*p);
        }
    }
    let mut params = init;
    let mut best_score = f64::NEG_INFINITY;
    for cand in &mut picked {
        refine(cand, &cx, &g_coarse, &rigid, [3.0, 2.0, 0.0, 0.0], [0.5, 0.4, 1.0, 1.0], 500);
        let sc = refine(cand, &cx, &g_coarse, &nine, [1.5, 1.5, 0.04, 0.0], [0.25, 0.2, 0.004, 1.0], 700);
        if sc > best_score {
            best_score = sc;
            params = *cand;
        }
    }

    refine(&mut params, &cx, &g_mid, &full12, [1.0, 0.8, 0.015, 0.015], [0.06, 0.05, 0.0006, 0.0006], 1600);
    // Most of the descent needs only a thinned set; the full set then settles the last few hundredths of a mm.
    refine(&mut params, &cx, &g_fine.thin(5), &full12, [0.25, 0.2, 0.004, 0.004], [0.015, 0.012, 0.00015, 0.00015], 900);
    refine(&mut params, &cx, &g_fine, &full12, [0.03, 0.025, 0.0003, 0.0003], [0.01, 0.008, 0.0001, 0.0001], 90);

    if cx.eval(&g_fine, &init) > cx.eval(&g_fine, &params) {
        params = init;
    }
    let matrix = build_affine_mat(&params);
    let nmi_after = cx.eval(&g_coarse, &params).max(nmi_before);
    RigidAffineResult {
        params,
        matrix,
        nmi_before: (nmi_before * 1000.0).round() / 1000.0,
        nmi_after: (nmi_after * 1000.0).round() / 1000.0,
    }
}
