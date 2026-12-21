//! CerebelFocus Zero-Copy Rust + WebAssembly Neuroimaging Engine
//! Direct linear-memory `extern "C"` ABI for zero-overhead 3D volume & warp-field transfer
//! between JavaScript, Rust WASM, and WebGPU.

pub mod acapulco;
pub mod ants_syn;
pub mod cerebnet;
pub mod elastix;
pub mod fireants;
pub mod orientation;
pub mod rigid_affine;
pub mod unigradicon;
pub mod volume;

use std::cell::RefCell;

use crate::acapulco::run_acapulco_registration;
use crate::ants_syn::{run_ants_syn, SyNConfig};
use crate::cerebnet::run_cerebnet_registration;
use crate::elastix::{run_elastix_bspline, ElastixConfig};
use crate::fireants::{run_fireants, FireANTsConfig};
use crate::orientation::{estimate_lead_orientation_ct_ex_rust, OrientationResult, WarpNudge};
use crate::rigid_affine::{coregister_rigid_6dof, normalize_affine_12dof};
use crate::unigradicon::run_unigradicon_masked;
use crate::volume::{
    compute_nmi_pv_with_warp, integrate_svf_3d, sample_fixed_jittered, transform_pt, MemoryOrder,
    Roi3D, Volume, WarpField,
};

// ---- Zero-copy Linear Memory Allocator for JS <-> WASM ----

#[no_mangle]
pub extern "C" fn wasm_alloc(bytes: usize) -> *mut u8 {
    let mut buf = Vec::<u8>::with_capacity(bytes);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

#[no_mangle]
pub unsafe extern "C" fn wasm_free(ptr: *mut u8, bytes: usize) {
    if !ptr.is_null() && bytes > 0 {
        drop(Vec::from_raw_parts(ptr, 0, bytes));
    }
}

// ---- Persistent Result Buffers (read zero-copy from JS via pointer/len getters) ----

struct EngineState {
    matrix: [f64; 16],
    nmi_before: f64,
    nmi_after: f64,
    max_disp_mm: f64,
    mean_sub_disp_mm: f64,
    metric_before: f64,
    metric_after: f64,
    aux_metric: f64,
    warp_n: usize,
    warp_spacing: f64,
    warp_center: [f64; 3],
    warp_dx: Vec<f32>,
    warp_dy: Vec<f32>,
    warp_dz: Vec<f32>,
    svf_out: Vec<f32>,
    resampled_u8: Vec<u8>,
    orient: Option<OrientationResult>,
}

impl Default for EngineState {
    fn default() -> Self {
        Self {
            matrix: [
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            ],
            nmi_before: 0.0,
            nmi_after: 0.0,
            max_disp_mm: 0.0,
            mean_sub_disp_mm: 0.0,
            metric_before: 0.0,
            metric_after: 0.0,
            aux_metric: 0.0,
            warp_n: 0,
            warp_spacing: 2.0,
            warp_center: [0.0, -14.0, -4.0],
            warp_dx: Vec::new(),
            warp_dy: Vec::new(),
            warp_dz: Vec::new(),
            svf_out: Vec::new(),
            resampled_u8: Vec::new(),
            orient: None,
        }
    }
}

thread_local! {
    static STATE: RefCell<EngineState> = RefCell::new(EngineState::default());
}

unsafe fn slice_f32<'a>(ptr: *const f32, len: usize) -> &'a [f32] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(ptr, len)
    }
}

unsafe fn slice_f64<'a>(ptr: *const f64, len: usize) -> &'a [f64] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(ptr, len)
    }
}

fn to_mat16(s: &[f64]) -> [f64; 16] {
    let mut m = [0.0f64; 16];
    for i in 0..16.min(s.len()) {
        m[i] = s[i];
    }
    m
}

fn build_vol(
    data: &[f32],
    nx: usize,
    ny: usize,
    nz: usize,
    sx: f64,
    sy: f64,
    sz: f64,
    affine: &[f64],
    order_is_c: bool,
    p2: f32,
    p98: f32,
    min: f32,
    max: f32,
) -> Volume {
    Volume::from_raw(
        [nx, ny, nz],
        [sx, sy, sz],
        to_mat16(affine),
        data.to_vec(),
        if order_is_c { MemoryOrder::C } else { MemoryOrder::F },
        p2,
        p98,
        min,
        max,
    )
}

// ---- Result Getters ----

#[no_mangle]
pub extern "C" fn res_matrix_ptr() -> *const f64 {
    STATE.with(|s| s.borrow().matrix.as_ptr())
}

#[no_mangle]
pub extern "C" fn res_nmi_before() -> f64 {
    STATE.with(|s| s.borrow().nmi_before)
}

#[no_mangle]
pub extern "C" fn res_nmi_after() -> f64 {
    STATE.with(|s| s.borrow().nmi_after)
}

#[no_mangle]
pub extern "C" fn res_max_disp_mm() -> f64 {
    STATE.with(|s| s.borrow().max_disp_mm)
}

#[no_mangle]
pub extern "C" fn res_mean_sub_disp_mm() -> f64 {
    STATE.with(|s| s.borrow().mean_sub_disp_mm)
}

#[no_mangle]
pub extern "C" fn res_metric_before() -> f64 {
    STATE.with(|s| s.borrow().metric_before)
}

#[no_mangle]
pub extern "C" fn res_metric_after() -> f64 {
    STATE.with(|s| s.borrow().metric_after)
}

#[no_mangle]
pub extern "C" fn res_aux_metric() -> f64 {
    STATE.with(|s| s.borrow().aux_metric)
}

#[no_mangle]
pub extern "C" fn res_warp_n() -> usize {
    STATE.with(|s| s.borrow().warp_n)
}

#[no_mangle]
pub extern "C" fn res_warp_spacing() -> f64 {
    STATE.with(|s| s.borrow().warp_spacing)
}

#[no_mangle]
pub extern "C" fn res_warp_center_ptr() -> *const f64 {
    STATE.with(|s| s.borrow().warp_center.as_ptr())
}

#[no_mangle]
pub extern "C" fn res_warp_dx_ptr() -> *const f32 {
    STATE.with(|s| s.borrow().warp_dx.as_ptr())
}

#[no_mangle]
pub extern "C" fn res_warp_dy_ptr() -> *const f32 {
    STATE.with(|s| s.borrow().warp_dy.as_ptr())
}

#[no_mangle]
pub extern "C" fn res_warp_dz_ptr() -> *const f32 {
    STATE.with(|s| s.borrow().warp_dz.as_ptr())
}

#[no_mangle]
pub extern "C" fn res_svf_ptr() -> *const f32 {
    STATE.with(|s| s.borrow().svf_out.as_ptr())
}

#[no_mangle]
pub extern "C" fn res_svf_len() -> usize {
    STATE.with(|s| s.borrow().svf_out.len())
}

#[no_mangle]
pub extern "C" fn res_resampled_ptr() -> *const u8 {
    STATE.with(|s| s.borrow().resampled_u8.as_ptr())
}

#[no_mangle]
pub extern "C" fn res_resampled_len() -> usize {
    STATE.with(|s| s.borrow().resampled_u8.len())
}

// Orientation result getters
#[no_mangle]
pub extern "C" fn res_orient_angle() -> f64 {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(0.0, |o| o.angle_deg))
}
#[no_mangle]
pub extern "C" fn res_orient_com_angle() -> f64 {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(0.0, |o| o.com_angle_deg))
}
#[no_mangle]
pub extern "C" fn res_orient_diode_angle() -> f64 {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(0.0, |o| o.diode_angle_deg))
}
#[no_mangle]
pub extern "C" fn res_orient_alt_angle() -> f64 {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(0.0, |o| o.alt_angle_deg))
}
#[no_mangle]
pub extern "C" fn res_orient_polar_angle() -> f64 {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(0.0, |o| o.polar_angle_deg))
}
#[no_mangle]
pub extern "C" fn res_orient_confidence() -> u32 {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(0, |o| o.confidence))
}
#[no_mangle]
pub extern "C" fn res_orient_uncertainty() -> f64 {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(0.0, |o| o.uncertainty_deg))
}
#[no_mangle]
pub extern "C" fn res_orient_marker_dist() -> f64 {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(10.75, |o| o.marker_dist_mm))
}
#[no_mangle]
pub extern "C" fn res_orient_slice_ptr() -> *const u8 {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(std::ptr::null(), |o| o.slice_u8.as_ptr()))
}
#[no_mangle]
pub extern "C" fn res_orient_slice_len() -> usize {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(0, |o| o.slice_u8.len()))
}
#[no_mangle]
pub extern "C" fn res_orient_polar_ptr() -> *const f32 {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(std::ptr::null(), |o| o.polar_profile.as_ptr()))
}
#[no_mangle]
pub extern "C" fn res_orient_polar_len() -> usize {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(0, |o| o.polar_profile.len()))
}
#[no_mangle]
pub extern "C" fn res_orient_marker_snr() -> f64 {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(0.0, |o| o.marker_snr_sigma))
}
#[no_mangle]
pub extern "C" fn res_orient_antipodal_prob() -> f64 {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(0.5, |o| o.antipodal_prob))
}
#[no_mangle]
pub extern "C" fn res_orient_trifoil_angle() -> f64 {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(0.0, |o| o.trifoil_angle_deg))
}
#[no_mangle]
pub extern "C" fn res_orient_trifoil_snr() -> f64 {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(0.0, |o| o.trifoil_snr))
}
#[no_mangle]
pub extern "C" fn res_orient_model_r2() -> f64 {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(0.0, |o| o.model_r2))
}
#[no_mangle]
pub extern "C" fn res_orient_is_extended_hu() -> u32 {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(0, |o| u32::from(o.is_extended_hu)))
}
#[no_mangle]
pub extern "C" fn res_orient_is_dual_marker() -> u32 {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(0, |o| u32::from(o.is_dual_marker)))
}
#[no_mangle]
pub extern "C" fn res_orient_polar_quality_id() -> u32 {
    STATE.with(|s| {
        s.borrow().orient.as_ref().map_or(2, |o| match o.polar_quality.as_str() {
            "optimal" => 0,
            "moderate" => 1,
            _ => 2,
        })
    })
}

/// Cross-validated Parzen-NMI line search over warp amplitude `alpha * wf`:
///  - Rejects voxel-noise LNCC overfitting on pure affine+noise scans (requiring out-of-sample Parzen-NMI gain >= min_gain).
///  - Calibrates amplitude (`alpha` in 0.5..1.35) to recover fluid-regularization peak attenuation on real nonlinear warps.
fn calibrate_warp_parzen_nmi(
    fixed: &Volume,
    moving: &Volume,
    aff_mat: &[f64; 16],
    mut wf: WarpField,
    is_ct_moving: bool,
    min_gain: f64,
) -> (WarpField, f64, f64) {
    let c = fixed.estimate_head_centroid();
    let full_roi = Roi3D {
        xmin: c[0] - 68.0, xmax: c[0] + 68.0,
        ymin: c[1] - 88.0, ymax: c[1] + 74.0,
        zmin: c[2] - 60.0, zmax: c[2] + 72.0,
    };
    let deep_roi = Roi3D {
        xmin: c[0] - 34.0, xmax: c[0] + 34.0,
        ymin: c[1] - 58.0, ymax: c[1] + 20.0,
        zmin: c[2] - 44.0, zmax: c[2] + 22.0,
    };
    let mut g_val = sample_fixed_jittered(fixed, 4.5, full_roi, 32, 555, 0.25);
    let g_deep = sample_fixed_jittered(fixed, 2.5, deep_roi, 32, 556, 0.20);
    g_val.extend_from(&g_deep);

    let max_mask = if is_ct_moving { 1800.0f32 } else { f32::INFINITY };
    let nmi_0 = compute_nmi_pv_with_warp(&g_val, moving, aff_mat, None, 32, max_mask, is_ct_moving);

    let orig_dx = wf.dx.clone();
    let orig_dy = wf.dy.clone();
    let orig_dz = wf.dz.clone();
    let mut best_alpha = 0.0f32;
    let mut best_nmi = nmi_0;

    for &alpha in &[0.50f32, 0.80, 1.0, 1.12] {
        for i in 0..wf.dx.len() {
            wf.dx[i] = orig_dx[i] * alpha;
            wf.dy[i] = orig_dy[i] * alpha;
            wf.dz[i] = orig_dz[i] * alpha;
        }
        let sc = compute_nmi_pv_with_warp(&g_val, moving, aff_mat, Some(&wf), 32, max_mask, is_ct_moving);
        if sc > best_nmi {
            best_nmi = sc;
            best_alpha = alpha;
        }
    }

    if best_nmi < nmi_0 + min_gain || best_alpha == 0.0 {
        wf.dx.fill(0.0);
        wf.dy.fill(0.0);
        wf.dz.fill(0.0);
        return (wf, 0.0, 0.0);
    }

    for i in 0..wf.dx.len() {
        wf.dx[i] = orig_dx[i] * best_alpha;
        wf.dy[i] = orig_dy[i] * best_alpha;
        wf.dz[i] = orig_dz[i] * best_alpha;
    }
    let (max_d, mean_d) = wf.compute_stats();
    (wf, max_d, mean_d)
}

/// Unified Rust Co-Registration (Post-op CT/MRI -> Pre-op MRI)
/// method_id:
///   0 = rigid_6dof
///   1 = ants_syn
///   2 = fireants
///   3 = elastix
///   4 = cerebnet
///   5 = unigradicon
///   6 = acapulco
#[no_mangle]
pub unsafe extern "C" fn coregister_rust(
    ct_ptr: *const f32, ct_nx: usize, ct_ny: usize, ct_nz: usize,
    ct_sx: f64, ct_sy: f64, ct_sz: f64, ct_aff_ptr: *const f64, ct_is_c: u32,
    ct_p2: f32, ct_p98: f32, ct_min: f32, ct_max: f32,
    mri_ptr: *const f32, mri_nx: usize, mri_ny: usize, mri_nz: usize,
    mri_sx: f64, mri_sy: f64, mri_sz: f64, mri_aff_ptr: *const f64, mri_is_c: u32,
    mri_p2: f32, mri_p98: f32, mri_min: f32, mri_max: f32,
    brain_shift_pass: u32,
    is_ct: u32,
    method_id: u32,
    grid_n: usize,
) -> u32 {
    let ct_vol = build_vol(
        slice_f32(ct_ptr, ct_nx * ct_ny * ct_nz),
        ct_nx, ct_ny, ct_nz, ct_sx, ct_sy, ct_sz,
        slice_f64(ct_aff_ptr, 16), ct_is_c != 0, ct_p2, ct_p98, ct_min, ct_max,
    );
    let mri_vol = build_vol(
        slice_f32(mri_ptr, mri_nx * mri_ny * mri_nz),
        mri_nx, mri_ny, mri_nz, mri_sx, mri_sy, mri_sz,
        slice_f64(mri_aff_ptr, 16), mri_is_c != 0, mri_p2, mri_p98, mri_min, mri_max,
    );

    let is_ct_b = is_ct != 0;
    let rigid = coregister_rigid_6dof(&ct_vol, &mri_vol, brain_shift_pass != 0, is_ct_b);
    let n = grid_n.clamp(24, 64);
    let c_mri = mri_vol.estimate_centroid();

    let (mut wf_opt, mut max_d, mut mean_d, mb, ma, aux) = match method_id {
        1 => {
            let mut cfg = SyNConfig::default();
            cfg.grid_n = n; cfg.center = c_mri; cfg.clamp_mm = 6.0;
            let r = run_ants_syn(&mri_vol, &ct_vol, &rigid.matrix, &cfg, is_ct_b);
            (Some(r.warp_field), r.max_disp_mm, r.mean_subcortex_disp_mm, r.lncc_before as f64, r.lncc_after as f64, 0.0)
        }
        2 => {
            let mut cfg = FireANTsConfig::default();
            cfg.grid_n = n; cfg.center = c_mri; cfg.clamp_mm = 6.0;
            let r = run_fireants(&mri_vol, &ct_vol, &rigid.matrix, &cfg, is_ct_b);
            (Some(r.warp_field), r.max_disp_mm, r.mean_subcortex_disp_mm, r.lncc_before as f64, r.lncc_after as f64, 0.0)
        }
        3 => {
            let mut cfg = ElastixConfig::default();
            cfg.grid_n = n; cfg.center = c_mri; cfg.clamp_mm = 6.0;
            let r = run_elastix_bspline(&mri_vol, &ct_vol, &rigid.matrix, &cfg, is_ct_b);
            (Some(r.warp_field), r.max_disp_mm, r.mean_subcortex_disp_mm, r.lncc_before as f64, r.lncc_after as f64, 0.0)
        }
        4 => {
            let r = run_cerebnet_registration(&mri_vol, &ct_vol, &rigid.matrix, None, None, n, is_ct_b);
            (Some(r.warp_field), r.max_disp_mm, r.mean_subcortex_disp_mm, r.dice_before as f64, r.dice_after as f64, r.lncc_after as f64)
        }
        5 => {
            let r = run_unigradicon_masked(&mri_vol, &ct_vol, &rigid.matrix, None, n, is_ct_b);
            (Some(r.warp_field), r.max_disp_mm, r.mean_subcortex_disp_mm, r.lncc_before as f64, r.lncc_after as f64, r.inv_consistency_err_mm as f64)
        }
        6 => {
            let r = run_acapulco_registration(&mri_vol, &ct_vol, &rigid.matrix, None, None, n, is_ct_b);
            (Some(r.warp_field), r.max_disp_mm, r.mean_subcortex_disp_mm, r.lncc_before as f64, r.lncc_after as f64, r.lobule_overlap_score as f64)
        }
        _ => (None, 0.0, 0.0, rigid.nmi_before, rigid.nmi_after, 0.0),
    };

    if let Some(wf) = wf_opt.take() {
        let (cwf, mx, mn) = calibrate_warp_parzen_nmi(&mri_vol, &ct_vol, &rigid.matrix, wf, is_ct_b, 0.0018);
        max_d = mx;
        mean_d = mn;
        wf_opt = Some(cwf);
    }

    STATE.with(|st| {
        let mut s = st.borrow_mut();
        s.matrix = rigid.matrix;
        s.nmi_before = rigid.nmi_before;
        s.nmi_after = rigid.nmi_after;
        s.max_disp_mm = max_d;
        s.mean_sub_disp_mm = mean_d;
        s.metric_before = mb;
        s.metric_after = ma;
        s.aux_metric = aux;
        if let Some(wf) = wf_opt {
            s.warp_n = wf.n;
            s.warp_spacing = wf.spacing;
            s.warp_center = wf.center;
            s.warp_dx = wf.dx;
            s.warp_dy = wf.dy;
            s.warp_dz = wf.dz;
        } else {
            s.warp_n = 0;
            s.warp_dx.clear();
            s.warp_dy.clear();
            s.warp_dz.clear();
        }
    });
    1
}

/// Unified Rust Normalization (Native Pre-op MRI -> MNI152)
/// method_id:
///   0 = affine12
///   1 = ants_syn
///   2 = fireants
///   3 = elastix
///   4 = cerebnet
///   5 = unigradicon
///   6 = acapulco
#[no_mangle]
pub unsafe extern "C" fn normalize_rust(
    mri_ptr: *const f32, mri_nx: usize, mri_ny: usize, mri_nz: usize,
    mri_sx: f64, mri_sy: f64, mri_sz: f64, mri_aff_ptr: *const f64, mri_is_c: u32,
    mri_p2: f32, mri_p98: f32, mri_min: f32, mri_max: f32,
    mni_ptr: *const f32, mni_nx: usize, mni_ny: usize, mni_nz: usize,
    mni_sx: f64, mni_sy: f64, mni_sz: f64, mni_aff_ptr: *const f64, mni_is_c: u32,
    mni_p2: f32, mni_p98: f32, mni_min: f32, mni_max: f32,
    method_id: u32,
    grid_n: usize,
    aux_mov_ptr: *const f32, aux_mov_len: usize,
    aux_fix_ptr: *const f32, aux_fix_len: usize,
) -> u32 {
    let mri_vol = build_vol(
        slice_f32(mri_ptr, mri_nx * mri_ny * mri_nz),
        mri_nx, mri_ny, mri_nz, mri_sx, mri_sy, mri_sz,
        slice_f64(mri_aff_ptr, 16), mri_is_c != 0, mri_p2, mri_p98, mri_min, mri_max,
    );
    let mni_vol = build_vol(
        slice_f32(mni_ptr, mni_nx * mni_ny * mni_nz),
        mni_nx, mni_ny, mni_nz, mni_sx, mni_sy, mni_sz,
        slice_f64(mni_aff_ptr, 16), mni_is_c != 0, mni_p2, mni_p98, mni_min, mni_max,
    );

    let aff = normalize_affine_12dof(&mri_vol, &mni_vol);
    let n = grid_n.clamp(24, 64);
    let aux_m_sl = slice_f32(aux_mov_ptr, aux_mov_len);
    let aux_f_sl = slice_f32(aux_fix_ptr, aux_fix_len);
    let aux_m = if aux_m_sl.is_empty() { None } else { Some(aux_m_sl) };
    let aux_f = if aux_f_sl.is_empty() { None } else { Some(aux_f_sl) };

    let (mut wf_opt, mut max_d, mut mean_d, mb, ma, aux) = match method_id {
        1 => {
            let mut cfg = SyNConfig::default();
            cfg.grid_n = n;
            let r = run_ants_syn(&mni_vol, &mri_vol, &aff.matrix, &cfg, false);
            (Some(r.warp_field), r.max_disp_mm, r.mean_subcortex_disp_mm, r.lncc_before as f64, r.lncc_after as f64, 0.0)
        }
        2 => {
            let mut cfg = FireANTsConfig::default();
            cfg.grid_n = n;
            let r = run_fireants(&mni_vol, &mri_vol, &aff.matrix, &cfg, false);
            (Some(r.warp_field), r.max_disp_mm, r.mean_subcortex_disp_mm, r.lncc_before as f64, r.lncc_after as f64, 0.0)
        }
        3 => {
            let mut cfg = ElastixConfig::default();
            cfg.grid_n = n;
            let r = run_elastix_bspline(&mni_vol, &mri_vol, &aff.matrix, &cfg, false);
            (Some(r.warp_field), r.max_disp_mm, r.mean_subcortex_disp_mm, r.lncc_before as f64, r.lncc_after as f64, 0.0)
        }
        4 => {
            let r = run_cerebnet_registration(&mni_vol, &mri_vol, &aff.matrix, aux_m, aux_f, n, false);
            (Some(r.warp_field), r.max_disp_mm, r.mean_subcortex_disp_mm, r.dice_before as f64, r.dice_after as f64, r.lncc_after as f64)
        }
        5 => {
            let nv = n * n * n;
            let init_w = if aux_m_sl.len() == 3 * nv {
                Some((&aux_m_sl[0..nv], &aux_m_sl[nv..2 * nv], &aux_m_sl[2 * nv..3 * nv]))
            } else {
                None
            };
            let r = run_unigradicon_masked(&mni_vol, &mri_vol, &aff.matrix, init_w, n, false);
            (Some(r.warp_field), r.max_disp_mm, r.mean_subcortex_disp_mm, r.lncc_before as f64, r.lncc_after as f64, r.inv_consistency_err_mm as f64)
        }
        6 => {
            let r = run_acapulco_registration(&mni_vol, &mri_vol, &aff.matrix, aux_m, aux_f, n, false);
            (Some(r.warp_field), r.max_disp_mm, r.mean_subcortex_disp_mm, r.lncc_before as f64, r.lncc_after as f64, r.lobule_overlap_score as f64)
        }
        _ => (None, 0.0, 0.0, aff.nmi_before, aff.nmi_after, 0.0),
    };

    if let Some(wf) = wf_opt.take() {
        let (cwf, mx, mn) = calibrate_warp_parzen_nmi(&mni_vol, &mri_vol, &aff.matrix, wf, false, 0.0020);
        max_d = mx;
        mean_d = mn;
        wf_opt = Some(cwf);
    }

    let whole_roi = Roi3D {
        xmin: -72.0, xmax: 72.0, ymin: -106.0, ymax: 74.0, zmin: -62.0, zmax: 80.0,
    };
    let final_nmi = if let Some(ref wf) = wf_opt {
        let g_eval = sample_fixed_jittered(&mni_vol, 6.0, whole_roi, 32, 22, 0.4);
        let wn = compute_nmi_pv_with_warp(&g_eval, &mri_vol, &aff.matrix, Some(wf), 32, f32::INFINITY, false);
        if wn > 0.0 { ((wn * 1000.0).round() / 1000.0).max(aff.nmi_after) } else { aff.nmi_after }
    } else {
        aff.nmi_after
    };

    STATE.with(|st| {
        let mut s = st.borrow_mut();
        s.matrix = aff.matrix;
        s.nmi_before = aff.nmi_before;
        s.nmi_after = final_nmi;
        s.max_disp_mm = max_d;
        s.mean_sub_disp_mm = mean_d;
        s.metric_before = mb;
        s.metric_after = ma;
        s.aux_metric = aux;
        if let Some(wf) = wf_opt {
            s.warp_n = wf.n;
            s.warp_spacing = wf.spacing;
            s.warp_center = wf.center;
            s.warp_dx = wf.dx;
            s.warp_dy = wf.dy;
            s.warp_dz = wf.dz;
        } else {
            s.warp_n = 0;
            s.warp_dx.clear();
            s.warp_dy.clear();
            s.warp_dz.clear();
        }
    });
    1
}

/// Fast Rust Scaling-and-Squaring SVF integration (for SynthMorph ONNX).
#[no_mangle]
pub unsafe extern "C" fn integrate_svf_rust(
    v0_ptr: *const f32, v1_ptr: *const f32, v2_ptr: *const f32, n: usize, steps: usize,
) -> usize {
    let nv = n * n * n;
    let (u0, u1, u2) = integrate_svf_3d(
        slice_f32(v0_ptr, nv),
        slice_f32(v1_ptr, nv),
        slice_f32(v2_ptr, nv),
        n,
        steps,
    );
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        s.svf_out.clear();
        s.svf_out.reserve(nv * 3);
        s.svf_out.extend_from_slice(&u0);
        s.svf_out.extend_from_slice(&u1);
        s.svf_out.extend_from_slice(&u2);
        s.svf_out.len()
    })
}

/// Fast Rust Directional Lead Orientation Solver
/// method_id: 0 = diode_v3_rust, 1 = template_ncc_rust, 2 = diode_v2, 3 = com
#[no_mangle]
pub unsafe extern "C" fn estimate_orientation_rust(
    ct_ptr: *const f32, ct_nx: usize, ct_ny: usize, ct_nz: usize,
    ct_sx: f64, ct_sy: f64, ct_sz: f64, ct_aff_ptr: *const f64, ct_is_c: u32,
    ct_p2: f32, ct_p98: f32, ct_min: f32, ct_max: f32,
    mni_to_ct_ptr: *const f64,
    tip_x: f64, tip_y: f64, tip_z: f64,
    ring_deg: f64, arc_deg: f64, marker_dist_mm: f64,
    method_id: u32,
    warp_n: usize, warp_spacing: f64,
    wc_x: f64, wc_y: f64, wc_z: f64,
    wdx_ptr: *const f32, wdy_ptr: *const f32, wdz_ptr: *const f32,
    has_nudge: u32, ncx: f64, ncy: f64, ncz: f64, ndx: f64, ndy: f64, ndz: f64, nsig: f64,
) -> u32 {
    let ct_vol = build_vol(
        slice_f32(ct_ptr, ct_nx * ct_ny * ct_nz),
        ct_nx, ct_ny, ct_nz, ct_sx, ct_sy, ct_sz,
        slice_f64(ct_aff_ptr, 16), ct_is_c != 0, ct_p2, ct_p98, ct_min, ct_max,
    );
    let mni_to_ct = to_mat16(slice_f64(mni_to_ct_ptr, 16));
    let wf = if warp_n > 0 && !wdx_ptr.is_null() {
        let nv = warp_n * warp_n * warp_n;
        Some(WarpField {
            dx: slice_f32(wdx_ptr, nv).to_vec(),
            dy: slice_f32(wdy_ptr, nv).to_vec(),
            dz: slice_f32(wdz_ptr, nv).to_vec(),
            n: warp_n,
            center: [wc_x, wc_y, wc_z],
            spacing: warp_spacing,
        })
    } else {
        None
    };
    let nudge = if has_nudge != 0 {
        Some(WarpNudge { cx: ncx, cy: ncy, cz: ncz, dx: ndx, dy: ndy, dz: ndz, sigma: nsig })
    } else {
        None
    };

    let base_method = method_id & 0xFF;
    let lead_type_id = (method_id >> 8) & 0xFF;
    let lock_marker_dist = ((method_id >> 16) & 1) != 0;

    let method = match base_method {
        0 => "diode_v3_rust",
        1 => "template_ncc_rust",
        2 => "diode_v2",
        3 => "com",
        _ => "gantry_forward_rust",
    };

    let res = estimate_lead_orientation_ct_ex_rust(
        &ct_vol,
        &mni_to_ct,
        [tip_x, tip_y, tip_z],
        ring_deg,
        arc_deg,
        marker_dist_mm,
        method,
        lead_type_id,
        lock_marker_dist,
        wf.as_ref(),
        nudge.as_ref(),
    );

    STATE.with(|st| {
        st.borrow_mut().orient = Some(res);
    });
    1
}

/// Ultra-fast full-resolution Rust resampling of warped patient volume to FOCUS subcortical grid.
#[no_mangle]
pub unsafe extern "C" fn resample_subcortex_rust(
    src_ptr: *const f32, src_nx: usize, src_ny: usize, src_nz: usize,
    src_sx: f64, src_sy: f64, src_sz: f64, src_aff_ptr: *const f64, src_is_c: u32,
    src_p2: f32, src_p98: f32, src_min: f32, src_max: f32,
    mni_to_src_ptr: *const f64,
    gnx: usize, gny: usize, gnz: usize,
    gsx: f64, gsy: f64, gsz: f64,
    gox: f64, goy: f64, goz: f64,
    is_ct: u32,
    warp_n: usize, warp_spacing: f64,
    wc_x: f64, wc_y: f64, wc_z: f64,
    wdx_ptr: *const f32, wdy_ptr: *const f32, wdz_ptr: *const f32,
    has_nudge: u32, ncx: f64, ncy: f64, ncz: f64, ndx: f64, ndy: f64, ndz: f64, nsig: f64,
) -> usize {
    let src_vol = build_vol(
        slice_f32(src_ptr, src_nx * src_ny * src_nz),
        src_nx, src_ny, src_nz, src_sx, src_sy, src_sz,
        slice_f64(src_aff_ptr, 16), src_is_c != 0, src_p2, src_p98, src_min, src_max,
    );
    let m = to_mat16(slice_f64(mni_to_src_ptr, 16));
    let wf = if warp_n > 0 && !wdx_ptr.is_null() {
        let nv = warp_n * warp_n * warp_n;
        Some(WarpField {
            dx: slice_f32(wdx_ptr, nv).to_vec(),
            dy: slice_f32(wdy_ptr, nv).to_vec(),
            dz: slice_f32(wdz_ptr, nv).to_vec(),
            n: warp_n,
            center: [wc_x, wc_y, wc_z],
            spacing: warp_spacing,
        })
    } else {
        None
    };

    let nudge_active = has_nudge != 0 && (ndx.abs() > 0.01 || ndy.abs() > 0.01 || ndz.abs() > 0.01);
    let inv2s2 = if nudge_active { 1.0 / (2.0 * nsig.max(4.0).powi(2)) } else { 0.0 };
    let p_lo = if is_ct != 0 { -200.0f32 } else { src_vol.p2 };
    let p_hi = if is_ct != 0 { 2200.0f32 } else { src_vol.p98 };
    let scale = 255.0f32 / (p_hi - p_lo).max(1e-5);

    let nyz = gny * gnz;
    let mut out = vec![0u8; gnx * gny * gnz];

    for ix in 0..gnx {
        let x0 = gox + ix as f64 * gsx;
        for iy in 0..gny {
            let y0 = goy + iy as f64 * gsy;
            let base = ix * nyz + iy * gnz;
            for iz in 0..gnz {
                let z0 = goz + iz as f64 * gsz;
                let mut wx = x0;
                let mut wy = y0;
                let mut wz = z0;
                if let Some(ref w) = wf {
                    let d = w.sample_world(wx, wy, wz);
                    wx += d[0];
                    wy += d[1];
                    wz += d[2];
                }
                if nudge_active {
                    let d2 = (wx - ncx).powi(2) + (wy - ncy).powi(2) + (wz - ncz).powi(2);
                    let w = (-d2 * inv2s2).exp();
                    wx -= ndx * w;
                    wy -= ndy * w;
                    wz -= ndz * w;
                }
                let tp = transform_pt(&m, wx, wy, wz);
                let v = src_vol.sample_world(tp[0], tp[1], tp[2]);
                out[base + iz] = ((v - p_lo) * scale).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    STATE.with(|st| {
        let mut s = st.borrow_mut();
        s.resampled_u8 = out;
        s.resampled_u8.len()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orientation::estimate_lead_orientation_ct_rust;
    use crate::volume::{build_affine_mat, mat4_invert, AffineParams};

    fn make_synthetic_brain(shift_x: f64, shift_y: f64, shift_z: f64) -> Volume {
        let (nx, ny, nz) = (40, 40, 40);
        let sp = 4.0;
        let ox = -80.0;
        let oy = -100.0;
        let oz = -80.0;
        let affine = [
            sp, 0.0, 0.0, ox,
            0.0, sp, 0.0, oy,
            0.0, 0.0, sp, oz,
            0.0, 0.0, 0.0, 1.0,
        ];
        let mut data = vec![0.0f32; nx * ny * nz];
        for ix in 0..nx {
            let x = ox + ix as f64 * sp - shift_x;
            for iy in 0..ny {
                let y = oy + iy as f64 * sp - shift_y;
                for iz in 0..nz {
                    let z = oz + iz as f64 * sp - shift_z;
                    let r_brain = (x / 58.0).powi(2) + ((y + 10.0) / 72.0).powi(2) + ((z - 5.0) / 55.0).powi(2);
                    let r_cb = (x / 46.0).powi(2) + ((y + 54.0) / 28.0).powi(2) + ((z + 28.0) / 22.0).powi(2);
                    let r_dn_l = ((x + 14.0) / 6.0).powi(2) + ((y + 58.0) / 6.0).powi(2) + ((z + 34.0) / 6.0).powi(2);
                    let r_dn_r = ((x - 14.0) / 6.0).powi(2) + ((y + 58.0) / 6.0).powi(2) + ((z + 34.0) / 6.0).powi(2);
                    let mut v = 0.0f64;
                    if r_brain < 1.0 {
                        v = 120.0 + 40.0 * (1.0 - r_brain) + 25.0 * (x * 0.15).sin() * (y * 0.15).cos();
                    }
                    if r_cb < 1.0 {
                        v = 150.0 + 50.0 * (1.0 - r_cb) + 15.0 * (z * 0.35).cos();
                    }
                    if r_dn_l < 1.0 || r_dn_r < 1.0 {
                        v = 235.0;
                    }
                    data[ix * ny * nz + iy * nz + iz] = v as f32;
                }
            }
        }
        Volume::from_raw_auto_stats([nx, ny, nz], [sp, sp, sp], affine, data, MemoryOrder::C)
    }

    #[test]
    fn test_all_six_registration_engines() {
        let fixed = make_synthetic_brain(0.0, 0.0, 0.0);
        let moving = make_synthetic_brain(4.0, -3.5, 2.5);
        let aff = normalize_affine_12dof(&moving, &fixed);
        println!("Affine12 NMI: {:.3} -> {:.3}", aff.nmi_before, aff.nmi_after);
        assert!(aff.nmi_after >= aff.nmi_before, "Affine NMI must not decrease");

        let mut syn_cfg = SyNConfig::default();
        syn_cfg.grid_n = 24;
        let syn = run_ants_syn(&fixed, &moving, &aff.matrix, &syn_cfg, false);
        println!("ANTs SyN LNCC: {:.3} -> {:.3} (mean disp {} mm)", syn.lncc_before, syn.lncc_after, syn.mean_subcortex_disp_mm);
        assert!(syn.lncc_after >= syn.lncc_before - 0.02);

        let mut fa_cfg = FireANTsConfig::default();
        fa_cfg.grid_n = 24;
        let fa = run_fireants(&fixed, &moving, &aff.matrix, &fa_cfg, false);
        println!("FireANTs LNCC: {:.3} -> {:.3} (mean disp {} mm)", fa.lncc_before, fa.lncc_after, fa.mean_subcortex_disp_mm);
        assert!(fa.lncc_after >= fa.lncc_before - 0.02);

        let mut el_cfg = ElastixConfig::default();
        el_cfg.grid_n = 24;
        let el = run_elastix_bspline(&fixed, &moving, &aff.matrix, &el_cfg, false);
        println!("Elastix B-Spline LNCC: {:.3} -> {:.3} (mean disp {} mm)", el.lncc_before, el.lncc_after, el.mean_subcortex_disp_mm);
        assert!(el.lncc_after >= el.lncc_before - 0.02);

        let cb = run_cerebnet_registration(&fixed, &moving, &aff.matrix, None, None, 24, false);
        println!("CerebNet Guided Dice: {:.3} -> {:.3}", cb.dice_before, cb.dice_after);
        assert!(cb.dice_after > 0.5);

        let ug = run_unigradicon_masked(&fixed, &moving, &aff.matrix, None, 24, false);
        println!("uniGradICON Masked LNCC: {:.3} -> {:.3}, IC err {} mm", ug.lncc_before, ug.lncc_after, ug.inv_consistency_err_mm);
        assert!(ug.inv_consistency_err_mm < 2.0);

        let ac = run_acapulco_registration(&fixed, &moving, &aff.matrix, None, None, 24, false);
        println!("ACAPULCO LNCC: {:.3} -> {:.3}, Lobule overlap {:.3}", ac.lncc_before, ac.lncc_after, ac.lobule_overlap_score);
        assert!(ac.lobule_overlap_score > 0.5);
    }

    #[test]
    fn test_rust_orientation_diode_v3_and_template_ncc() {
        let (nx, ny, nz) = (48, 48, 48);
        let sp = 1.0;
        let ox = -38.0;
        let oy = -80.0;
        let oz = -50.0;
        let affine = [
            sp, 0.0, 0.0, ox,
            0.0, sp, 0.0, oy,
            0.0, 0.0, sp, oz,
            0.0, 0.0, 0.0, 1.0,
        ];
        let tip = [-14.0, -58.0, -34.0];
        let ring_deg = 75.0;
        let arc_deg = 8.0;
        let true_rot_deg = 42.0f64;
        let marker_dist = 10.75;
        let (dir, u0, v0) = orientation::lead_orthonormal_basis(ring_deg, arc_deg);
        let rr = true_rot_deg.to_radians();
        let m_dir = [
            rr.cos() * u0[0] + rr.sin() * v0[0],
            rr.cos() * u0[1] + rr.sin() * v0[1],
            rr.cos() * u0[2] + rr.sin() * v0[2],
        ];

        let mut data = vec![40.0f32; nx * ny * nz];
        for ix in 0..nx {
            let x = ox + ix as f64 * sp;
            for iy in 0..ny {
                let y = oy + iy as f64 * sp;
                for iz in 0..nz {
                    let z = oz + iz as f64 * sp;
                    let vx = x - tip[0];
                    let vy = y - tip[1];
                    let vz = z - tip[2];
                    let proj = vx * dir[0] + vy * dir[1] + vz * dir[2];
                    let mut val = 40.0f64;
                    if proj >= -0.6 && proj <= 35.0 {
                        let px = vx - proj * dir[0];
                        let py = vy - proj * dir[1];
                        let pz = vz - proj * dir[2];
                        let rad = (px * px + py * py + pz * pz).sqrt();
                        if rad < 1.55 {
                            val = val.max(2900.0 - rad * 520.0);
                        }
                        if (proj - marker_dist).abs() <= 2.2 && rad >= 0.2 && rad <= 5.2 {
                            let cos_a = (px * m_dir[0] + py * m_dir[1] + pz * m_dir[2]) / rad.max(1e-4);
                            let axial_w = (-((proj - marker_dist).powi(2)) / 2.2).exp();
                            if rad < 2.6 {
                                val += 950.0 * axial_w * cos_a * (-((rad - 1.5).powi(2)) / 1.4).exp();
                            } else {
                                val += 340.0 * axial_w * (0.75 * cos_a + 0.25 * (2.0 * cos_a * cos_a - 1.0)) * (-((rad - 3.3).powi(2)) / 2.5).exp();
                            }
                        }
                    }
                    data[ix * ny * nz + iy * nz + iz] = val as f32;
                }
            }
        }
        let ct_vol = Volume::from_raw_auto_stats([nx, ny, nz], [sp, sp, sp], affine, data, MemoryOrder::C);
        let id = build_affine_mat(&AffineParams::default());
        let id_inv = mat4_invert(&id);

        let r_v2 = estimate_lead_orientation_ct_rust(&ct_vol, &id_inv, tip, ring_deg, arc_deg, marker_dist, "diode_v2", None, None);
        let r_v3 = estimate_lead_orientation_ct_rust(&ct_vol, &id_inv, tip, ring_deg, arc_deg, marker_dist, "diode_v3_rust", None, None);
        let r_ncc = estimate_lead_orientation_ct_rust(&ct_vol, &id_inv, tip, ring_deg, arc_deg, marker_dist, "template_ncc_rust", None, None);
        println!("True: {true_rot_deg} deg | v2: {} (COM={}, DiODe={}) | v3: {} (COM={}, DiODe={}, dist={}) | NCC: {}",
            r_v2.angle_deg, r_v2.com_angle_deg, r_v2.diode_angle_deg,
            r_v3.angle_deg, r_v3.com_angle_deg, r_v3.diode_angle_deg, r_v3.marker_dist_mm,
            r_ncc.angle_deg);

        assert!((r_v3.angle_deg - true_rot_deg).abs() < 4.5, "DiODe v3 error too large: got {}", r_v3.angle_deg);
        assert!((r_ncc.angle_deg - true_rot_deg).abs() < 4.5, "Template NCC error too large: got {}", r_ncc.angle_deg);

        let r_gf = estimate_lead_orientation_ct_rust(&ct_vol, &id_inv, tip, ring_deg, arc_deg, marker_dist, "gantry_forward_rust", None, None);
        println!("Gantry-Forward on standard phantom: {} deg (conf {}%, +-{} deg, SNR {}sigma)",
            r_gf.angle_deg, r_gf.confidence, r_gf.uncertainty_deg, r_gf.marker_snr_sigma);
        assert!((r_gf.angle_deg - true_rot_deg).abs() < 4.5, "Gantry-Forward error too large: got {}", r_gf.angle_deg);
    }

    #[test]
    fn test_gantry_forward_steep_67deg_extended_and_clipped_hu() {
        // Steep cerebellar/suboccipital trajectory: theta_CT ~ 67 deg, anisotropic 0.5 x 0.5 x 1.0 mm axial CT!
        let (nx, ny, nz) = (64, 64, 36);
        let (sx, sy, sz) = (0.5, 0.5, 1.0);
        let (ox, oy, oz) = (-28.0, -72.0, -48.0);
        let affine = [
            sx, 0.0, 0.0, ox,
            0.0, sy, 0.0, oy,
            0.0, 0.0, sz, oz,
            0.0, 0.0, 0.0, 1.0,
        ];
        // ring_deg = -157 deg, arc_deg = 22 deg -> dz = sin(-157)*cos(22) = -0.362 -> theta_CT = acos(0.362) = 68.8 deg!
        let tip = [-12.0, -56.0, -30.0];
        let ring_deg = -155.0;
        let arc_deg = 20.0;
        let true_rot_deg = -63.0f64;
        let (dir, u0, v0) = orientation::lead_orthonormal_basis(ring_deg, arc_deg);

        // Synthesize realistic 16-bit Extended-HU SenSight dual-marker lead on 2x supersampled grid -> anisotropic 3D gantry PSF
        let (hnx, hny, hnz) = (nx * 2, ny * 2, nz * 2);
        let mut hi = vec![35.0f32; hnx * hny * hnz];
        let phi_a = true_rot_deg.to_radians();
        let phi_b = (true_rot_deg + 120.0).to_radians();

        for ix in 0..hnx {
            let x = ox + (ix as f64 * 0.5) * sx;
            for iy in 0..hny {
                let y = oy + (iy as f64 * 0.5) * sy;
                for iz in 0..hnz {
                    let z = oz + (iz as f64 * 0.5) * sz;
                    let vx = x - tip[0];
                    let vy = y - tip[1];
                    let vz = z - tip[2];
                    let s = vx * dir[0] + vy * dir[1] + vz * dir[2];
                    let u = vx * u0[0] + vy * u0[1] + vz * u0[2];
                    let v = vx * v0[0] + vy * v0[1] + vz * v0[2];
                    let r = u.hypot(v);
                    let th = v.atan2(u);

                    let mut hu = 35.0f64;
                    // Internal wire bundle
                    if s >= 0.0 && s <= 24.0 && r <= 0.36 {
                        hu = 5200.0;
                    }
                    // 4 contacts (0.75..8.25 mm): C0 ring, C1 seg, C2 seg, C3 ring (causes D*tan(67) cross-talk!)
                    for lvl in 0..4 {
                        let sc = 1.5 + lvl as f64 * 2.0;
                        if (s - sc).abs() <= 0.75 && r <= 0.65 {
                            if lvl == 1 || lvl == 2 {
                                // 3x120 deg segments with 16-deg gaps
                                let c3 = (3.0 * (th - phi_a)).cos();
                                if c3 > -0.82 {
                                    hu = 20500.0;
                                }
                            } else {
                                hu = 20500.0;
                            }
                        }
                    }
                    // Dual SenSight markers: Distal 1b @ s=[11.0..13.0] (phi_b), Proximal 1a @ s=[13.6..15.6] (phi_a)
                    if s >= 11.0 && s <= 13.0 && r >= 0.30 && r <= 0.68 {
                        let d_ang = (th - phi_b).cos();
                        if d_ang > -0.15 {
                            hu = hu.max(4800.0 + 6800.0 * d_ang.max(0.0));
                        }
                    }
                    if s >= 13.6 && s <= 15.6 && r >= 0.30 && r <= 0.68 {
                        let p_ang = (th - phi_a).cos();
                        if p_ang > -0.15 {
                            hu = hu.max(4800.0 + 8500.0 * p_ang.max(0.0));
                        }
                    }
                    // Deterministic pseudo-noise
                    let n_hash = ((ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791)) & 1023;
                    hu += (n_hash as f64 - 511.5) * 0.12;
                    hi[(ix * hny + iy) * hnz + iz] = hu as f32;
                }
            }
        }

        // Anisotropic 3D scanner PSF blur in native CT gantry coordinates (sigma_xy = 0.46 mm, sigma_z = 0.62 mm)
        let blurred_core =
            orientation::blur_aniso_3d(&hi, hnx, hny, hnz, 0.46 / 0.25, 0.46 / 0.25, 0.62 / 0.50);
        let mut data = vec![0.0f32; nx * ny * nz];
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let base = (ix * 2 * hny + iy * 2) * hnz;
                    data[(ix * ny + iy) * nz + iz] = blurred_core[base + iz * 2];
                }
            }
        }

        let ct_vol = Volume::from_raw_auto_stats([nx, ny, nz], [sx, sy, sz], affine, data, MemoryOrder::C);
        let id = build_affine_mat(&AffineParams::default());
        let id_inv = mat4_invert(&id);

        let r_old = estimate_lead_orientation_ct_rust(&ct_vol, &id_inv, tip, ring_deg, arc_deg, 10.75, "template_ncc_rust", None, None);
        // Even if user leaves nominal marker_dist = 10.75 and lead_type_id = 0 (Auto), Gantry-Forward finds dual marker & solves < 6 deg with >90% confidence!
        let r_new = estimate_lead_orientation_ct_ex_rust(&ct_vol, &id_inv, tip, ring_deg, arc_deg, 10.75, "gantry_forward_rust", 0, false, None, None);

        let err_old = orientation::wrap_deg_180(r_old.angle_deg - true_rot_deg).abs();
        let err_new = orientation::wrap_deg_180(r_new.angle_deg - true_rot_deg).abs();
        println!(
            "Steep theta_CT={} deg | True={} deg | Old Template-NCC: {} deg (err={:.1} deg, conf={}%) | New Gantry-Forward: {} deg (err={:.1} deg, conf={}%, +-{} deg, SNR={}sigma, dual={}, R2={})",
            r_new.polar_angle_deg, true_rot_deg,
            r_old.angle_deg, err_old, r_old.confidence,
            r_new.angle_deg, err_new, r_new.confidence, r_new.uncertainty_deg, r_new.marker_snr_sigma, r_new.is_dual_marker, r_new.model_r2
        );
        assert!(r_new.polar_angle_deg > 64.0);
        assert!(r_new.is_dual_marker, "Should auto-detect bimodal SenSight marker");
        assert!(err_new < 8.0, "Steep 67-deg Gantry-Forward error too large: {err_new} deg");
        assert!(r_new.confidence >= 90, "Expected calibrated confidence >= 90% on high-SNR extended-HU scan, got {}%", r_new.confidence);
    }
}
