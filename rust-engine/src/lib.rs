//! CerebelFocus Zero-Copy Rust + WebAssembly Neuroimaging Engine
//! Direct linear-memory `extern "C"` ABI for zero-overhead 3D volume & warp-field transfer
//! between JavaScript, Rust WASM, and WebGPU.

pub mod acapulco;
pub mod ants_syn;
pub mod cerebnet;
pub mod elastix;
pub mod fireants;
pub mod leads;
pub mod lead_fit;
pub mod lead_model;
pub mod marker_fit;
pub mod native;
pub mod orientation;
pub mod rigid_affine;
pub mod unigradicon;
pub mod volume;
pub mod vta;

use std::cell::RefCell;
use std::rc::Rc;

use crate::acapulco::run_acapulco_registration;
use crate::ants_syn::{run_ants_syn, SyNConfig};
use crate::cerebnet::run_cerebnet_registration;
use crate::elastix::{run_elastix_bspline, ElastixConfig};
use crate::fireants::{run_fireants, FireANTsConfig};
use crate::leads::{reconstruct_ct, reconstruct_mri, LeadScan, Mapping};
use crate::native::{label_agreement, tissue_surface, Tissue};
use crate::orientation::{estimate_lead_orientation_ct_ex_rust, map_mni_to_ct_world, resample_u8, OrientationResult, WarpNudge};
use crate::rigid_affine::{coregister_rigid_6dof, normalize_affine_12dof, RigidAffineResult, MNI_BRAIN_ROI, TEMPLATE_SHELL_MM};
use crate::unigradicon::run_unigradicon_masked;
use crate::volume::{
    compute_nmi_pv_with_warp, integrate_svf_3d, residual_shift_mm, sample_fixed_jittered, sample_roi_pair, transform_pt,
    MemoryOrder, Roi3D, ShellMask, Volume, WarpField,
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
    out_f32: Vec<f32>,
    out_f64: Vec<f64>,
    resampled_u8: Vec<u8>,
    orient: Option<OrientationResult>,
    volumes: Vec<Option<Rc<Volume>>>,
    warp: Option<WarpField>,
    nudge: Option<WarpNudge>,
    /// Linear registrations of the loaded scans, which every engine starts from.
    linear: Vec<([u32; 4], RigidAffineResult)>,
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
            out_f32: Vec::new(),
            out_f64: Vec::new(),
            resampled_u8: Vec::new(),
            orient: None,
            volumes: Vec::new(),
            warp: None,
            nudge: None,
            linear: Vec::new(),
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

// ---- Scans kept between calls, so each one crosses from JavaScript once ----

fn vol(h: u32) -> Rc<Volume> {
    STATE.with(|s| s.borrow().volumes[h as usize].clone().expect("released volume"))
}

/// Room for a scan. The caller then writes the voxels at `volume_data`.
///
/// # Safety
/// `affine` must point to 16 readable values.
#[no_mangle]
pub unsafe extern "C" fn volume_new(
    nx: usize, ny: usize, nz: usize, sx: f64, sy: f64, sz: f64, affine: *const f64, order_is_c: u32,
    p2: f32, p98: f32, min: f32, max: f32,
) -> u32 {
    let order = if order_is_c != 0 { MemoryOrder::C } else { MemoryOrder::F };
    let data = vec![0.0f32; nx * ny * nz];
    let v = Volume::from_raw([nx, ny, nz], [sx, sy, sz], to_mat16(slice_f64(affine, 16)), data, order, p2, p98, min, max);
    STATE.with(|s| {
        let list = &mut s.borrow_mut().volumes;
        let i = list.iter().position(|v| v.is_none()).unwrap_or_else(|| {
            list.push(None);
            list.len() - 1
        });
        list[i] = Some(Rc::new(v));
        i as u32
    })
}

#[no_mangle]
pub extern "C" fn volume_data(h: u32) -> *mut f32 {
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let v = s.volumes[h as usize].as_mut().and_then(Rc::get_mut).expect("volume in use");
        v.data.as_mut_ptr()
    })
}

/// Mark a loaded volume as the skull-stripped template. See `ShellMask`.
#[no_mangle]
pub extern "C" fn volume_mark_template(h: u32) {
    let shell = ShellMask::new(&vol(h), TEMPLATE_SHELL_MM);
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let v = s.volumes[h as usize].as_mut().and_then(Rc::get_mut).expect("volume in use");
        v.shell = Some(shell);
    })
}

#[no_mangle]
pub extern "C" fn volume_free(h: u32) {
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        s.volumes[h as usize] = None;
        s.linear.clear(); // the number may be given to another scan
    })
}

/// The linear registration stored under `key`, computed on first use.
fn linear_once(key: [u32; 4], compute: impl FnOnce() -> RigidAffineResult) -> RigidAffineResult {
    let known = STATE.with(|s| s.borrow().linear.iter().find(|r| r.0 == key).map(|r| r.1.clone()));
    known.unwrap_or_else(|| {
        let r = compute();
        STATE.with(|s| s.borrow_mut().linear.push((key, r.clone())));
        r
    })
}

/// Warp used by the next call that takes one; `n` = 0 for none. The caller then writes each axis at `warp_data`.
#[no_mangle]
pub extern "C" fn warp_set(n: usize, spacing: f64, cx: f64, cy: f64, cz: f64) {
    let warp = (n > 0).then(|| WarpField::zeros(n, [cx, cy, cz], spacing));
    STATE.with(|s| s.borrow_mut().warp = warp)
}

#[no_mangle]
pub extern "C" fn warp_data(axis: u32) -> *mut f32 {
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let w = s.warp.as_mut().expect("no warp set");
        [&mut w.dx, &mut w.dy, &mut w.dz][axis as usize].as_mut_ptr()
    })
}

/// Manual local correction used by the next call that takes one.
#[no_mangle]
pub extern "C" fn nudge_set(on: u32, cx: f64, cy: f64, cz: f64, dx: f64, dy: f64, dz: f64, sigma: f64) {
    let nudge = (on != 0).then_some(WarpNudge { cx, cy, cz, dx, dy, dz, sigma });
    STATE.with(|s| s.borrow_mut().nudge = nudge)
}

fn take_warp() -> (Option<WarpField>, Option<WarpNudge>) {
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        (s.warp.take(), s.nudge.take())
    })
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
pub extern "C" fn res_f32_ptr() -> *const f32 {
    STATE.with(|s| s.borrow().out_f32.as_ptr())
}

#[no_mangle]
pub extern "C" fn res_f32_len() -> usize {
    STATE.with(|s| s.borrow().out_f32.len())
}

#[no_mangle]
pub extern "C" fn res_f64_ptr() -> *const f64 {
    STATE.with(|s| s.borrow().out_f64.as_ptr())
}

#[no_mangle]
pub extern "C" fn res_f64_len() -> usize {
    STATE.with(|s| s.borrow().out_f64.len())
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
pub extern "C" fn res_orient_marker_disagreement() -> f64 {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(0.0, |o| o.marker_disagreement_deg))
}
#[no_mangle]
pub extern "C" fn res_orient_layout_prob() -> f64 {
    STATE.with(|s| s.borrow().orient.as_ref().map_or(1.0, |o| o.layout_prob))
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
pub extern "C" fn coregister_rust(
    ct: u32, mri: u32, brain_shift_pass: u32, is_ct: u32, method_id: u32, grid_n: usize,
) -> u32 {
    let (ct_vol, mri_vol) = (vol(ct), vol(mri));
    let is_ct_b = is_ct != 0;
    let rigid = linear_once([ct, mri, brain_shift_pass, is_ct], || {
        coregister_rigid_6dof(&ct_vol, &mri_vol, brain_shift_pass != 0, is_ct_b)
    });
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
///
/// # Safety
/// The auxiliary pointers must cover their lengths.
#[no_mangle]
pub unsafe extern "C" fn normalize_rust(
    mri: u32, mni: u32, method_id: u32, grid_n: usize,
    aux_mov_ptr: *const f32, aux_mov_len: usize,
    aux_fix_ptr: *const f32, aux_fix_len: usize,
) -> u32 {
    let (mri_vol, mni_vol) = (vol(mri), vol(mni));
    let aff = linear_once([mri, mni, u32::MAX, u32::MAX], || normalize_affine_12dof(&mri_vol, &mni_vol));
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

    let final_nmi = if let Some(ref wf) = wf_opt {
        let g_eval = sample_fixed_jittered(&mni_vol, 6.0, MNI_BRAIN_ROI, 32, 22, 0.25);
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

/// Turn SynthMorph's two velocity fields (forward and swapped inputs, LIA voxel units) into a warp in mm on the RAS
/// grid: antisymmetric average, scaling and squaring, clamp, and a taper over the outer 3 voxels.
///
/// # Safety
/// Both pointers must cover 3 n^3 values.
#[no_mangle]
pub unsafe extern "C" fn synthmorph_warp(
    fw: *const f32, bw: *const f32, n: usize, spacing: f64, cx: f64, cy: f64, cz: f64,
) {
    let nv = n * n * n;
    let (fw, bw) = (slice_f32(fw, 3 * nv), slice_f32(bw, 3 * nv));
    let v: Vec<f32> = fw.iter().zip(bw).map(|(a, b)| 0.5 * (a - b)).collect();
    let (l, i, a) = integrate_svf_3d(&v[..nv], &v[nv..2 * nv], &v[2 * nv..], n, 5);
    let mut wf = WarpField::zeros(n, [cx, cy, cz], spacing);
    let half = (n as f64 - 1.0) * 0.5;
    let edge = |k: usize| (k.min(n - 1 - k) as f32 / 3.0).min(1.0);
    let deep = |k: usize| (k as f64 - half).abs() <= 12.0;
    let (mut max_d, mut sum, mut count) = (0.0f64, 0.0f64, 0usize);
    let sp = spacing as f32;
    for i0 in 0..n {
        for i1 in 0..n {
            for i2 in 0..n {
                let (ix, iy, iz) = (n - 1 - i0, i2, n - 1 - i1);
                let from = (i0 * n + i1) * n + i2;
                let to = (ix * n + iy) * n + iz;
                let w = edge(i0) * edge(i1) * edge(i2);
                let d = [-sp * l[from], sp * a[from], -sp * i[from]].map(|x| x.clamp(-16.0, 16.0) * w);
                (wf.dx[to], wf.dy[to], wf.dz[to]) = (d[0], d[1], d[2]);
                let mag = ((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) as f64).sqrt();
                max_d = max_d.max(mag);
                if deep(ix) && deep(iy) && deep(iz) {
                    sum += mag;
                    count += 1;
                }
            }
        }
    }
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        s.max_disp_mm = (max_d * 10.0).round() / 10.0;
        s.mean_sub_disp_mm = (sum / count.max(1) as f64 * 100.0).round() / 100.0;
        s.warp_n = n;
        s.warp_spacing = spacing;
        s.warp_center = wf.center;
        (s.warp_dx, s.warp_dy, s.warp_dz) = (wf.dx, wf.dy, wf.dz);
    })
}

/// SynthMorph inputs on an n^3 LIA grid, each scaled to 0..1: the fixed image, then the moving one.
///
/// # Safety
/// `m` must point to 16 readable values.
#[no_mangle]
pub unsafe extern "C" fn synthmorph_inputs(
    fixed: u32, moving: u32, m: *const f64, n: usize, cx: f64, cy: f64, cz: f64, sp: f64, is_ct: u32,
) {
    let (f, v) = (vol(fixed), vol(moving));
    let m = to_mat16(slice_f64(m, 16));
    let half = (n as f64 - 1.0) * 0.5;
    let nv = n * n * n;
    let mut out = vec![f32::NAN; 2 * nv];
    let (fix, mov) = out.split_at_mut(nv);
    for i in 0..nv {
        let (i0, i1, i2) = (i / (n * n), i / n % n, i % n);
        let (x, y, z) = (cx + (half - i0 as f64) * sp, cy + (i2 as f64 - half) * sp, cz + (half - i1 as f64) * sp);
        fix[i] = f.sample_world(x, y, z);
        if f.shell.as_ref().map_or(true, |s| s.contains(x, y, z)) {
            let p = transform_pt(&m, x, y, z);
            let q = v.sample_world(p[0], p[1], p[2]);
            // Soft-tissue window for CT, with metal set to its middle
            mov[i] = if is_ct == 0 { q } else if q > 1600.0 { 25.0 } else { q.clamp(-150.0, 200.0) };
        }
    }
    for part in [fix, mov] {
        let (lo, hi) = part.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
        let inv = 1.0 / (hi - lo).max(1e-5);
        // No evidence outside the template brain, so those voxels stay at background
        part.iter_mut().for_each(|x| *x = if x.is_nan() { 0.0 } else { (*x - lo) * inv });
    }
    STATE.with(|s| s.borrow_mut().out_f32 = out)
}

/// The two images on an n^3 RAS grid, scaled to 0..1, for the WebGPU and ONNX engines: fixed, then moving.
///
/// # Safety
/// `m` must point to 16 readable values.
#[no_mangle]
pub unsafe extern "C" fn roi_pair_rust(
    fixed: u32, moving: u32, m: *const f64, n: usize, cx: f64, cy: f64, cz: f64, sp: f64, is_ct: u32,
) {
    let m = to_mat16(slice_f64(m, 16));
    let (mut a, b) = sample_roi_pair(&vol(fixed), &vol(moving), &m, n, [cx, cy, cz], sp, is_ct != 0);
    a.extend_from_slice(&b);
    STATE.with(|s| s.borrow_mut().out_f32 = a)
}

/// Similarity of two scans under a matrix and the current warp, over a box around (cx, cy, cz).
///
/// # Safety
/// `m` must point to 16 readable values and `roi` to 6 (x, y, z ranges).
#[no_mangle]
pub unsafe extern "C" fn nmi_rust(
    fixed: u32, moving: u32, m: *const f64, roi: *const f64, step_mm: f64, seed: u32, keep_background: f64, is_ct: u32,
) -> f64 {
    let (warp, _) = take_warp();
    let r = slice_f64(roi, 6);
    let roi = Roi3D { xmin: r[0], xmax: r[1], ymin: r[2], ymax: r[3], zmin: r[4], zmax: r[5] };
    let g = sample_fixed_jittered(&vol(fixed), step_mm, roi, 32, seed as u64, keep_background);
    let mask_max = if is_ct != 0 { 1800.0 } else { f32::INFINITY };
    compute_nmi_pv_with_warp(&g, &vol(moving), &to_mat16(slice_f64(m, 16)), warp.as_ref(), 32, mask_max, is_ct != 0)
}

/// Correlation of the two images around the deep nuclei and cerebellum, 0 to 1.
///
/// # Safety
/// `m` must point to 16 readable values.
#[no_mangle]
pub unsafe extern "C" fn deep_ncc_rust(fixed: u32, moving: u32, m: *const f64) -> f64 {
    let (warp, _) = take_warp();
    let (f, v) = (vol(fixed), vol(moving));
    let m = to_mat16(slice_f64(m, 16));
    let (mut n, mut sf, mut sm, mut sff, mut smm, mut sfm) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (ix, iy, iz) in (0..23).flat_map(|x| (0..17).flat_map(move |y| (0..13).map(move |z| (x, y, z)))) {
        let (x, y, z) = (-44.0 + 4.0 * ix as f64, -42.0 + 4.0 * iy as f64, -24.0 + 4.0 * iz as f64);
        let a = f.sample_world(x, y, z);
        if a <= f.p2 {
            continue;
        }
        let p = map_mni_to_ct_world(&m, warp.as_ref(), None, x, y, z);
        let (a, b) = (a as f64, v.sample_world(p[0], p[1], p[2]) as f64);
        (n, sf, sm, sff, smm, sfm) = (n + 1.0, sf + a, sm + b, sff + a * a, smm + b * b, sfm + a * b);
    }
    if n < 50.0 {
        return 0.0;
    }
    let (mf, mm) = (sf / n, sm / n);
    let (vf, vm) = ((sff / n - mf * mf).max(1e-6), (smm / n - mm * mm).max(1e-6));
    ((sfm / n - mf * mm) / (vf * vm).sqrt()).clamp(0.0, 1.0)
}

/// Residual registration offset in mm: whole brain, then deep brain, in the f64 output.
///
/// # Safety
/// `m` must point to 16 readable values.
#[no_mangle]
pub unsafe extern "C" fn residual_rust(fixed: u32, moving: u32, m: *const f64, is_ct: u32) {
    let (warp, _) = take_warp();
    let (f, v) = (vol(fixed), vol(moving));
    let m = to_mat16(slice_f64(m, 16));
    let c = f.estimate_centroid();
    let around = |x: f64, y0: f64, y1: f64, z0: f64, z1: f64| Roi3D {
        xmin: c[0] - x, xmax: c[0] + x, ymin: c[1] - y0, ymax: c[1] + y1, zmin: c[2] - z0, zmax: c[2] + z1,
    };
    let shift = |roi, step, seed| residual_shift_mm(&f, &v, &m, warp.as_ref(), is_ct != 0, roi, step, seed);
    let whole = shift(around(62.0, 78.0, 66.0, 54.0, 64.0), 4.2, 777);
    let deep = shift(around(32.0, 46.0, 22.0, 38.0, 22.0), 2.8, 778);
    STATE.with(|s| s.borrow_mut().out_f64 = vec![whole, deep])
}

/// Find the leads. `pre` is the pre-operative MRI for the MRI modality, or u32::MAX. The f64 output holds the two voxel
/// counts, then per side: found, tip x, y, z, ring, arc, voxels, clean shaft, tip shift (NaN when not refined).
/// Candidate voxels go to the f32 output.
///
/// # Safety
/// Both matrices must point to 16 readable values.
#[no_mangle]
pub unsafe extern "C" fn reconstruct_leads_rust(
    post: u32, pre: u32, m_post: *const f64, m_pre: *const f64, is_ct: u32, threshold: f64, refine_tip: u32,
) {
    let (warp, nudge) = take_warp();
    let (m_post, m_pre) = (to_mat16(slice_f64(m_post, 16)), to_mat16(slice_f64(m_pre, 16)));
    let map = Mapping { matrix: &m_post, warp: warp.as_ref(), nudge: nudge.as_ref() };
    let post = vol(post);
    let r: LeadScan = if is_ct != 0 {
        reconstruct_ct(&post, &map, threshold, refine_tip != 0)
    } else {
        let pre = (pre != u32::MAX).then(|| vol(pre));
        reconstruct_mri(&post, &map, pre.as_deref().map(|p| (p, &m_pre)), threshold)
    };
    let mut out = vec![r.left_count as f64, r.right_count as f64];
    for f in [r.left, r.right] {
        match f {
            Some(f) => out.extend([
                1.0, f.tip[0], f.tip[1], f.tip[2], f.ring_deg, f.arc_deg, f.n_voxels as f64,
                f64::from(u8::from(f.robust)), f.tip_shift_mm.unwrap_or(f64::NAN),
            ]),
            None => out.extend([0.0; 9]),
        }
    }
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        s.out_f64 = out;
        s.out_f32 = r.points;
    })
}

/// Compare the metal along a lead with every known model. Returns 0 when there is no lead to read. The f64 output holds
/// the best layout, share explained, shift of the lowest contact, contact pitch, clipped flag, then one probability per
/// layout; the f32 output holds position, measured and fitted brightness.
///
/// # Safety
/// `mni_to_ct_ptr` must point to 16 readable values.
#[no_mangle]
pub unsafe extern "C" fn identify_lead_rust(
    ct: u32, mni_to_ct_ptr: *const f64, tip_x: f64, tip_y: f64, tip_z: f64, ring_deg: f64, arc_deg: f64,
) -> u32 {
    let (warp, nudge) = take_warp();
    let m = to_mat16(slice_f64(mni_to_ct_ptr, 16));
    let map = Mapping { matrix: &m, warp: warp.as_ref(), nudge: nudge.as_ref() };
    let (dir, _, _) = orientation::lead_orthonormal_basis(ring_deg, arc_deg);
    let Some(r) = lead_model::identify(&vol(ct), &map, [tip_x, tip_y, tip_z], dir) else {
        return 0;
    };
    let mut out = vec![r.best as f64, r.r2, r.shift_mm, r.pitch_mm, f64::from(u8::from(r.clipped))];
    out.extend(r.prob);
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        s.out_f64 = out;
        s.out_f32 = r.profile.iter().flatten().map(|v| *v as f32).collect();
    });
    1
}

/// Fast Rust Directional Lead Orientation Solver
/// method_id: 0 = diode_v3_rust, 1 = template_ncc_rust, 2 = diode_v2, 3 = com
///
/// # Safety
/// `mni_to_ct_ptr` must point to 16 readable values.
#[no_mangle]
pub unsafe extern "C" fn estimate_orientation_rust(
    ct: u32, mni_to_ct_ptr: *const f64,
    tip_x: f64, tip_y: f64, tip_z: f64,
    ring_deg: f64, arc_deg: f64, marker_dist_mm: f64,
    method_id: u32,
) -> u32 {
    let ct_vol = vol(ct);
    let mni_to_ct = to_mat16(slice_f64(mni_to_ct_ptr, 16));
    let (wf, nudge) = take_warp();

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
///
/// # Safety
/// `mni_to_src_ptr` must point to 16 readable values.
#[no_mangle]
pub unsafe extern "C" fn resample_subcortex_rust(
    src: u32, mni_to_src_ptr: *const f64,
    gnx: usize, gny: usize, gnz: usize,
    gsx: f64, gsy: f64, gsz: f64,
    gox: f64, goy: f64, goz: f64,
    is_ct: u32,
) -> usize {
    let src_vol = vol(src);
    let m = to_mat16(slice_f64(mni_to_src_ptr, 16));
    let (wf, nudge) = take_warp();
    let (lo, hi) = if is_ct != 0 { (-200.0, 2200.0) } else { (src_vol.p2, src_vol.p98) };
    let axis = |n: usize, start: f64, step: f64| (0..n).map(|i| start + i as f64 * step).collect::<Vec<f64>>();
    let grid = [axis(gnx, gox, gsx), axis(gny, goy, gsy), axis(gnz, goz, gsz)];
    let out = resample_u8(&src_vol, &m, wf.as_ref(), nudge.as_ref(), &grid, lo, hi);

    STATE.with(|st| {
        let mut s = st.borrow_mut();
        s.resampled_u8 = out;
        s.resampled_u8.len()
    })
}

/// Surface of a tissue in scene coordinates, left in the f32 result: vertex count, positions, then triangle indices as
/// raw bits. `kind`: 0 the labels in `mask`, 1 everything inside `threshold`, 2 bone above `threshold` and outside the
/// labelled brain `labels`. `bounds` is the scene box as two corners.
///
/// # Safety
/// The matrices must point to 16 readable values and `bounds` to 6.
#[no_mangle]
pub unsafe extern "C" fn native_surface(
    scan: u32, scene_to_scan: *const f64, kind: u32, mask: u32, threshold: f32,
    labels: u32, scene_to_labels: *const f64, bounds: *const f64, h: f64, sigma_mm: f64,
) {
    let (v, l) = (vol(scan), vol(labels));
    let (m, lm) = (to_mat16(slice_f64(scene_to_scan, 16)), to_mat16(slice_f64(scene_to_labels, 16)));
    let tissue = match kind {
        0 => Tissue::Labels(mask),
        1 => Tissue::Filled(threshold),
        _ => Tissue::Bone(threshold, Some((&*l, &lm))),
    };
    let b = slice_f64(bounds, 6);
    let (pos, tri) = tissue_surface(&v, &m, tissue, [b[0], b[1], b[2]], [b[3], b[4], b[5]], h, sigma_mm);
    let mut out = Vec::with_capacity(1 + pos.len() + tri.len());
    out.push((pos.len() / 3) as f32);
    out.extend(pos);
    out.extend(tri.into_iter().map(f32::from_bits));
    STATE.with(|s| s.borrow_mut().out_f32 = out);
}

/// Atlas points moved through the current warp and nudge, then `matrix`. Left in the f32 result.
///
/// # Safety
/// `pts` must point to `n` xyz triples and `matrix` to 16 values.
#[no_mangle]
pub unsafe extern "C" fn map_points(pts: *const f32, n: usize, matrix: *const f64) {
    let m = to_mat16(slice_f64(matrix, 16));
    let (warp, nudge) = take_warp();
    let out = slice_f32(pts, 3 * n)
        .chunks(3)
        .flat_map(|p| map_mni_to_ct_world(&m, warp.as_ref(), nudge.as_ref(), p[0] as f64, p[1] as f64, p[2] as f64))
        .map(|c| c as f32)
        .collect();
    STATE.with(|s| s.borrow_mut().out_f32 = out);
}

/// How the mapped template labels compare with the patient's. See `label_agreement`; left in the f64 result.
///
/// # Safety
/// Both matrices must point to 16 readable values.
#[no_mangle]
pub unsafe extern "C" fn native_agreement(labels: u32, template: u32, scene_to_labels: *const f64, mni_to_scene: *const f64, n: usize) {
    let (scan, matrix) = (to_mat16(slice_f64(scene_to_labels, 16)), to_mat16(slice_f64(mni_to_scene, 16)));
    let (warp, nudge) = take_warp();
    let map = Mapping { matrix: &matrix, warp: warp.as_ref(), nudge: nudge.as_ref() };
    let out = label_agreement(&vol(labels), &scan, &vol(template), &map, n, 1.0);
    STATE.with(|s| s.borrow_mut().out_f64 = out);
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
