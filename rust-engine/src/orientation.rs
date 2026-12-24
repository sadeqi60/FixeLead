//! State-of-the-art Rust Directional DBS Lead Orientation Solvers:
//!   1. `gantry_forward_rust`: Next-Generation 3D Gantry Forward-CT (Analysis-by-Synthesis)
//!      + Self-Calibrating Empirical Ring Contact 3D Anisotropic PSF & Oblique Tilt-Shear Subtraction
//!      + 16-Bit Extended-HU Near-Field + 12-Bit Saturated Skirt & Gantry-Plane Radon Streak Inversion
//!      + Multi-Level Directional Contact Trifoil (`Seg[1,2] - Ring[0,3]`, m=3) Fusion
//!      + Empirical Control-Shaft Mardia-Jupp Projected-Normal Bayesian Posterior
//!   2. `template_ncc_rust`: 3D Physics-Based Marker Template Matching (360-deg 1-deg NCC + parabolic sub-degree peak)
//!   3. `diode_v3_rust`: Multi-slice 3D Radon/Sinogram + Auto-Axial Peak Search + Huber Robust Streak Rejection
//!   4. `diode_v2` & `com`: Fast Rust-accelerated implementations of standard CT DiODe v2 and CT COM

use crate::lead_fit::{fit_lead, middle, Frame, LeadFit, Mark, Tip, DISTAL_STEP_DEG};
use crate::lead_model::{self, Layout, LAYOUTS};
use crate::leads::Mapping;
use crate::volume::{mat4_mul, mat4_invert, transform_pt, MemoryOrder, Volume, WarpField};

#[derive(Clone, Copy, Debug)]
pub struct WarpNudge {
    pub cx: f64,
    pub cy: f64,
    pub cz: f64,
    pub dx: f64,
    pub dy: f64,
    pub dz: f64,
    pub sigma: f64,
}

#[derive(Clone, Debug)]
pub struct OrientationResult {
    pub method: String,
    pub angle_deg: f64,
    pub com_angle_deg: f64,
    pub diode_angle_deg: f64,
    pub alt_angle_deg: f64,
    pub polar_angle_deg: f64,
    pub polar_quality: String,
    pub confidence: u32,
    pub uncertainty_deg: f64,
    pub marker_dist_mm: f64,
    pub slice_size: usize,
    pub slice_fov_mm: f64,
    pub slice_u8: Vec<u8>,
    pub polar_profile: Vec<f32>,
    // Extended physical diagnostics for Gantry Forward-CT Bayesian solver
    pub marker_snr_sigma: f64,
    pub antipodal_prob: f64,
    pub trifoil_angle_deg: f64,
    pub trifoil_snr: f64,
    pub model_r2: f64,
    pub is_extended_hu: bool,
    pub is_dual_marker: bool,
    /// Angle between the rotations read from the two SenSight markers separately (0 for a single marker).
    pub marker_disagreement_deg: f64,
    /// Probability of the chosen marker layout (one marker or two), from the length of the bright marker band.
    pub layout_prob: f64,
}

/// Exact match to Three.js Quaternion.setFromUnitVectors((0,1,0), dir) so rotDeg=0 aligns with Segment A (u0).
pub fn lead_orthonormal_basis(ring_deg: f64, arc_deg: f64) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let r = ring_deg.to_radians();
    let a = arc_deg.to_radians();
    let mut dx = a.sin();
    let mut dy = r.cos() * a.cos();
    let mut dz = r.sin() * a.cos();
    let d_len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-9);
    dx /= d_len;
    dy /= d_len;
    dz /= d_len;

    let (qx, qy, qz, qw) = if dy < -0.999999 {
        (1.0, 0.0, 0.0, 0.0)
    } else {
        let x = dz;
        let y = 0.0;
        let z = -dx;
        let w = 1.0 + dy;
        let ql = (x * x + y * y + z * z + w * w).sqrt().max(1e-9);
        (x / ql, y / ql, z / ql, w / ql)
    };

    let rot_vec = |vx: f64, vy: f64, vz: f64| -> [f64; 3] {
        let tx = 2.0 * (qy * vz - qz * vy);
        let ty = 2.0 * (qz * vx - qx * vz);
        let tz = 2.0 * (qx * vy - qy * vx);
        [
            vx + qw * tx + (qy * tz - qz * ty),
            vy + qw * ty + (qz * tx - qx * tz),
            vz + qw * tz + (qx * ty - qy * tx),
        ]
    };

    ([dx, dy, dz], rot_vec(0.0, 0.0, 1.0), rot_vec(1.0, 0.0, 0.0))
}

#[inline]
pub fn wrap_deg_180(deg: f64) -> f64 {
    ((((deg + 180.0) % 360.0) + 360.0) % 360.0) - 180.0
}

#[inline]
pub(crate) fn map_mni_to_ct_world(
    mni_to_ct: &[f64; 16],
    warp_field: Option<&WarpField>,
    nudge: Option<&WarpNudge>,
    x: f64,
    y: f64,
    z: f64,
) -> [f64; 3] {
    let mut wx = x;
    let mut wy = y;
    let mut wz = z;
    if let Some(wf) = warp_field {
        let d = wf.sample_world(wx, wy, wz);
        wx += d[0];
        wy += d[1];
        wz += d[2];
    }
    if let Some(n) = nudge {
        if n.dx.abs() > 0.01 || n.dy.abs() > 0.01 || n.dz.abs() > 0.01 {
            let d2 = (wx - n.cx).powi(2) + (wy - n.cy).powi(2) + (wz - n.cz).powi(2);
            let inv2s2 = 1.0 / (2.0 * n.sigma.max(4.0).powi(2));
            let w = (-d2 * inv2s2).exp();
            wx -= n.dx * w;
            wy -= n.dy * w;
            wz -= n.dz * w;
        }
    }
    transform_pt(mni_to_ct, wx, wy, wz)
}

/// Volume resampled onto an MNI grid given by its axis coordinates, with `lo`..`hi` mapped to 0..255. The warp and the
/// voxel position are linear along each z row, so most of the work is shared by the row.
pub fn resample_u8(
    vol: &Volume,
    m: &[f64; 16],
    warp: Option<&WarpField>,
    nudge: Option<&WarpNudge>,
    grid: &[Vec<f64>; 3],
    lo: f32,
    hi: f32,
) -> Vec<u8> {
    let scale = 255.0 / (hi - lo).max(1e-5);
    let vm = mat4_mul(&vol.inv_affine, m);
    let nudge = nudge.filter(|n| n.dx.abs() > 0.01 || n.dy.abs() > 0.01 || n.dz.abs() > 0.01);
    // Warp cell and fraction of a coordinate, or None outside the warp grid
    let cell = |w: &WarpField, axis: usize, c: f64| {
        let f = (c - w.center[axis]) / w.spacing + (w.n as f64 - 1.0) * 0.5;
        (f > 0.0 && f < (w.n - 1) as f64).then(|| (f as usize, (f - f.floor()) as f32))
    };
    let z_cells: Vec<_> = grid[2].iter().map(|&z| warp.and_then(|w| cell(w, 2, z))).collect();
    let mut column = vec![[0.0f32; 3]; warp.map_or(0, |w| w.n)];
    let mut out = Vec::with_capacity(grid.iter().map(Vec::len).product());
    for &x in &grid[0] {
        for &y in &grid[1] {
            let xy = warp.and_then(|w| Some((w, cell(w, 0, x)?, cell(w, 1, y)?)));
            if let Some((w, (ix, tx), (iy, ty))) = xy {
                let n = w.n;
                let i = (ix * n + iy) * n;
                for (k, c) in column.iter_mut().enumerate() {
                    for (v, d) in c.iter_mut().zip([&w.dx, &w.dy, &w.dz]) {
                        let near = d[i + k] * (1.0 - ty) + d[i + n + k] * ty;
                        let far = d[i + n * n + k] * (1.0 - ty) + d[i + n * n + n + k] * ty;
                        *v = near * (1.0 - tx) + far * tx;
                    }
                }
            }
            for (&z, z_cell) in grid[2].iter().zip(&z_cells) {
                let mut p = [x, y, z];
                if let (Some(_), Some((iz, tz))) = (xy, z_cell) {
                    for k in 0..3 {
                        p[k] += (column[*iz][k] * (1.0 - tz) + column[iz + 1][k] * tz) as f64;
                    }
                }
                if let Some(n) = nudge {
                    let d2 = (p[0] - n.cx).powi(2) + (p[1] - n.cy).powi(2) + (p[2] - n.cz).powi(2);
                    let w = (-d2 / (2.0 * n.sigma.max(4.0).powi(2))).exp();
                    p = [p[0] - n.dx * w, p[1] - n.dy * w, p[2] - n.dz * w];
                }
                let v = transform_pt(&vm, p[0], p[1], p[2]);
                // The cast saturates, so this rounds and clamps to 0..255
                out.push(((vol.sample_voxel(v[0], v[1], v[2]) - lo) * scale + 0.5) as u8);
            }
        }
    }
    out
}

#[inline]
fn map_mni_to_ct_voxel(
    ct_vol: &Volume,
    mni_to_ct: &[f64; 16],
    warp_field: Option<&WarpField>,
    nudge: Option<&WarpNudge>,
    x: f64,
    y: f64,
    z: f64,
) -> [f64; 3] {
    let cw = map_mni_to_ct_world(mni_to_ct, warp_field, nudge, x, y, z);
    transform_pt(&ct_vol.inv_affine, cw[0], cw[1], cw[2])
}

#[inline]
fn sample_mni_ct(
    ct_vol: &Volume,
    mni_to_ct: &[f64; 16],
    warp_field: Option<&WarpField>,
    nudge: Option<&WarpNudge>,
    x: f64,
    y: f64,
    z: f64,
) -> f64 {
    let tp = map_mni_to_ct_world(mni_to_ct, warp_field, nudge, x, y, z);
    ct_vol.sample_world(tp[0], tp[1], tp[2]) as f64
}

#[inline]
fn get_ct_voxel_raw(ct_vol: &Volume, ix: usize, iy: usize, iz: usize) -> f64 {
    let [nx, ny, nz] = ct_vol.shape;
    let idx = match ct_vol.order {
        MemoryOrder::F => ix + nx * (iy + ny * iz),
        MemoryOrder::C => (ix * ny + iy) * nz + iz,
    };
    ct_vol.data[idx] as f64
}

/// Robust median absolute deviation (MAD) Huber clipper for rejecting bone/contralateral metal streaks.
fn huber_clip_profile(prof: &mut [f64]) {
    let mut sorted = prof.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = sorted[sorted.len() / 2];
    let mut devs: Vec<f64> = sorted.iter().map(|&v| (v - med).abs()).collect();
    devs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mad = (devs[devs.len() / 2] * 1.4826).max(25.0);
    let cap = 2.6 * mad;
    for v in prof.iter_mut() {
        let d = *v - med;
        if d.abs() > cap {
            *v = med + d.signum() * cap;
        }
    }
}

/// Fast standard normal CDF Phi(x) (Abramowitz & Stegun 7.1.26, error < 1.5e-7).
#[inline]
fn norm_cdf(x: f64) -> f64 {
    let z = x / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * z.abs());
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf_approx = 1.0 - poly * (-z * z).exp();
    0.5 * (1.0 + z.signum() * erf_approx)
}

/// Anisotropic 3D separable Gaussian convolution on a C-ordered `[nx, ny, nz]` sub-brick.
pub fn blur_aniso_3d(
    src: &[f32],
    nx: usize,
    ny: usize,
    nz: usize,
    sig_x: f64,
    sig_y: f64,
    sig_z: f64,
) -> Vec<f32> {
    let make_kernel = |sigma: f64| -> Vec<f32> {
        if sigma <= 0.15 {
            return vec![1.0f32];
        }
        let rad = ((sigma * 3.0).ceil() as usize).clamp(1, 9);
        let mut k = Vec::with_capacity(2 * rad + 1);
        let inv2s2 = 1.0 / (2.0 * sigma * sigma);
        let mut sum = 0.0f64;
        for i in -(rad as isize)..=(rad as isize) {
            let w = (-(i as f64 * i as f64) * inv2s2).exp();
            k.push(w as f32);
            sum += w;
        }
        let inv_sum = (1.0 / sum) as f32;
        for v in k.iter_mut() {
            *v *= inv_sum;
        }
        k
    };

    let kx = make_kernel(sig_x);
    let ky = make_kernel(sig_y);
    let kz = make_kernel(sig_z);
    let nyz = ny * nz;
    // Each pass adds whole rows at a time, which the compiler turns into SIMD
    let add = |to: &mut [f32], from: &[f32], w: f32| to.iter_mut().zip(from).for_each(|(t, f)| *t += f * w);
    let clamped = |i: usize, k: usize, kernel: &[f32], n: usize| (i + k).saturating_sub(kernel.len() / 2).min(n - 1);

    // Pass 1: Z
    let mut tmp1 = vec![0.0f32; nx * nyz];
    let rz = kz.len() / 2;
    let mut padded = vec![0.0f32; nz + 2 * rz];
    for (row, out) in src.chunks_exact(nz).zip(tmp1.chunks_exact_mut(nz)) {
        padded[..rz].fill(row[0]);
        padded[rz..rz + nz].copy_from_slice(row);
        padded[rz + nz..].fill(row[nz - 1]);
        for (k, &w) in kz.iter().enumerate() {
            add(out, &padded[k..k + nz], w);
        }
    }

    // Pass 2: Y
    let mut tmp2 = vec![0.0f32; nx * nyz];
    for (plane, out) in tmp1.chunks_exact(nyz).zip(tmp2.chunks_exact_mut(nyz)) {
        for (iy, row) in out.chunks_exact_mut(nz).enumerate() {
            for (k, &w) in ky.iter().enumerate() {
                add(row, &plane[clamped(iy, k, &ky, ny) * nz..][..nz], w);
            }
        }
    }

    // Pass 3: X
    let mut out = vec![0.0f32; nx * nyz];
    for (ix, plane) in out.chunks_exact_mut(nyz).enumerate() {
        for (k, &w) in kx.iter().enumerate() {
            add(plane, &tmp2[clamped(ix, k, &kx, nx) * nyz..][..nyz], w);
        }
    }
    out
}

/// Small dense Cholesky / Gaussian elimination linear least-squares solver `(A^T A + reg I) x = A^T y`.
fn solve_normal_eq<const K: usize>(ata: &[[f64; K]; K], aty: &[f64; K], diag_reg: f64) -> [f64; K] {
    let mut m = [[0.0f64; K]; K];
    let mut rhs = *aty;
    for r in 0..K {
        for c in 0..K {
            m[r][c] = ata[r][c];
        }
        m[r][r] += diag_reg;
    }
    for col in 0..K {
        let mut piv = col;
        let mut best = m[col][col].abs();
        for r in (col + 1)..K {
            if m[r][col].abs() > best {
                best = m[r][col].abs();
                piv = r;
            }
        }
        if best < 1e-12 {
            continue;
        }
        if piv != col {
            m.swap(col, piv);
            rhs.swap(col, piv);
        }
        let diag = m[col][col];
        for c in col..K {
            m[col][c] /= diag;
        }
        rhs[col] /= diag;
        for r in 0..K {
            if r != col {
                let f = m[r][col];
                if f.abs() > 1e-15 {
                    for c in col..K {
                        m[r][c] -= f * m[col][c];
                    }
                    rhs[r] -= f * rhs[col];
                }
            }
        }
    }
    rhs
}

#[inline]
fn eval_quad(p: &[f64; 3], s: f64) -> f64 {
    p[0] + p[1] * s + p[2] * s * s
}

/// Backward-compatible entry point (defaults `lead_type_id = 0` Auto).
pub fn estimate_lead_orientation_ct_rust(
    ct_vol: &Volume,
    mni_to_ct: &[f64; 16],
    tip: [f64; 3],
    ring_deg: f64,
    arc_deg: f64,
    marker_dist_mm: f64,
    method: &str,
    warp_field: Option<&WarpField>,
    nudge: Option<&WarpNudge>,
) -> OrientationResult {
    estimate_lead_orientation_ct_ex_rust(
        ct_vol,
        mni_to_ct,
        tip,
        ring_deg,
        arc_deg,
        marker_dist_mm,
        method,
        0,
        false,
        warp_field,
        nudge,
    )
}

/// Extended entry point supporting `lead_type_id`:
///   `0` = Auto-detect Single C/B-Marker vs Dual-Lobe SenSight Marker
///   `1` = Single C/B-Marker (Boston Vercise Cartesia / Abbott Infinity) — promotes to Dual only if overwhelming bimodal evidence
///   `2` = Dual 120-deg Triangular Marker (Medtronic SenSight B33005 / B33015)
/// The bits above the lowest four hold how many mm longer the contact array is than on a 7.5 mm lead.
pub fn estimate_lead_orientation_ct_ex_rust(
    ct_vol: &Volume,
    mni_to_ct: &[f64; 16],
    tip: [f64; 3],
    ring_deg: f64,
    arc_deg: f64,
    marker_dist_mm: f64,
    method: &str,
    lead_type_id: u32,
    lock_marker_dist: bool,
    warp_field: Option<&WarpField>,
    nudge: Option<&WarpNudge>,
) -> OrientationResult {
    if method == "gantry_forward_rust" {
        return estimate_gantry_forward_bayesian(
            ct_vol,
            mni_to_ct,
            tip,
            ring_deg,
            arc_deg,
            marker_dist_mm,
            lead_type_id,
            lock_marker_dist,
            warp_field,
            nudge,
        );
    }

    let (dir, u0, v0) = lead_orthonormal_basis(ring_deg, arc_deg);

    // Polar angle of lead relative to CT Z-axis
    let ct_z = [
        mni_to_ct[0] * dir[0] + mni_to_ct[1] * dir[1] + mni_to_ct[2] * dir[2],
        mni_to_ct[4] * dir[0] + mni_to_ct[5] * dir[1] + mni_to_ct[6] * dir[2],
        mni_to_ct[8] * dir[0] + mni_to_ct[9] * dir[1] + mni_to_ct[10] * dir[2],
    ];
    let ct_len = (ct_z[0] * ct_z[0] + ct_z[1] * ct_z[1] + ct_z[2] * ct_z[2]).sqrt().max(1e-9);
    let polar_rad = (ct_z[2] / ct_len).abs().min(1.0).acos();
    let polar_angle_deg = (polar_rad.to_degrees() * 10.0).round() / 10.0;
    let polar_quality = if polar_angle_deg <= 35.0 {
        "optimal"
    } else if polar_angle_deg <= 55.0 {
        "moderate"
    } else {
        "low"
    }
    .to_string();

    // Step 1: Bilateral symmetric shaft re-centering
    let mut off_u_acc = 0.0;
    let mut off_v_acc = 0.0;
    let mut off_cnt = 0.0;
    for &axial_off in &[-4.5, -3.5, 3.5, 4.5, 5.5] {
        let rc = [
            tip[0] + dir[0] * (marker_dist_mm + axial_off),
            tip[1] + dir[1] * (marker_dist_mm + axial_off),
            tip[2] + dir[2] * (marker_dist_mm + axial_off),
        ];
        let mut su = 0.0;
        let mut sv = 0.0;
        let mut sw = 0.0;
        for iu in -10..=10 {
            let du = iu as f64 * 0.25;
            for iv in -10..=10 {
                let dv = iv as f64 * 0.25;
                let hu = sample_mni_ct(
                    ct_vol,
                    mni_to_ct,
                    warp_field,
                    nudge,
                    rc[0] + du * u0[0] + dv * v0[0],
                    rc[1] + du * u0[1] + dv * v0[1],
                    rc[2] + du * u0[2] + dv * v0[2],
                );
                if hu > 1600.0 {
                    let w = hu - 1600.0;
                    su += du * w;
                    sv += dv * w;
                    sw += w;
                }
            }
        }
        if sw > 0.0 {
            off_u_acc += su / sw;
            off_v_acc += sv / sw;
            off_cnt += 1.0;
        }
    }
    let (off_u, off_v) = if off_cnt > 0.0 {
        (off_u_acc / off_cnt, off_v_acc / off_cnt)
    } else {
        (0.0, 0.0)
    };

    let mut best_dist = marker_dist_mm;
    if !lock_marker_dist && (method == "diode_v3_rust" || method == "template_ncc_rust") {
        let mut best_snr = -1.0f64;
        let n_probe = 36usize;
        let mut d_off = -1.5;
        while d_off <= 1.51 {
            let cand_dist = marker_dist_mm + d_off;
            let mc_c = [
                tip[0] + dir[0] * cand_dist + off_u * u0[0] + off_v * v0[0],
                tip[1] + dir[1] * cand_dist + off_u * u0[1] + off_v * v0[1],
                tip[2] + dir[2] * cand_dist + off_u * u0[2] + off_v * v0[2],
            ];
            let ctrl_c = [
                mc_c[0] + dir[0] * 4.5,
                mc_c[1] + dir[1] * 4.5,
                mc_c[2] + dir[2] * 4.5,
            ];
            let mut h1c = 0.0;
            let mut h1s = 0.0;
            for b in 0..n_probe {
                let th = (b as f64 / n_probe as f64) * std::f64::consts::TAU;
                let (st, ct) = th.sin_cos();
                let rx = ct * u0[0] + st * v0[0];
                let ry = ct * u0[1] + st * v0[1];
                let rz = ct * u0[2] + st * v0[2];
                let hm = sample_mni_ct(ct_vol, mni_to_ct, warp_field, nudge, mc_c[0] + 1.4 * rx, mc_c[1] + 1.4 * ry, mc_c[2] + 1.4 * rz);
                let hc = sample_mni_ct(ct_vol, mni_to_ct, warp_field, nudge, ctrl_c[0] + 1.4 * rx, ctrl_c[1] + 1.4 * ry, ctrl_c[2] + 1.4 * rz);
                let diff = hm - hc;
                h1c += diff * ct;
                h1s += diff * st;
            }
            let prior = (-0.5 * (d_off / 1.2).powi(2)).exp();
            let snr = h1c.hypot(h1s) * (0.85 + 0.15 * prior);
            if snr > best_snr {
                best_snr = snr;
                best_dist = cand_dist;
            }
            d_off += 0.3;
        }
    }

    let mc = [
        tip[0] + dir[0] * best_dist + off_u * u0[0] + off_v * v0[0],
        tip[1] + dir[1] * best_dist + off_u * u0[1] + off_v * v0[1],
        tip[2] + dir[2] * best_dist + off_u * u0[2] + off_v * v0[2],
    ];

    let (slice_u8, is_ext_slice) = render_perpendicular_marker_slice(
        ct_vol, mni_to_ct, warp_field, nudge, mc, u0, v0, 64, 12.0,
    );

    let n_bins = 72usize;
    let mut core_prof = vec![0.0f64; n_bins];
    let mut streak_prof = vec![0.0f64; n_bins];
    let axial_slices: &[(f64, f64)] = if method == "diode_v3_rust" || method == "template_ncc_rust" {
        &[(-0.6, 0.14), (-0.3, 0.22), (0.0, 0.28), (0.3, 0.22), (0.6, 0.14)]
    } else {
        &[(0.0, 1.0)]
    };

    for b in 0..n_bins {
        let theta = (b as f64 / n_bins as f64) * std::f64::consts::TAU;
        let (cv, cu) = theta.sin_cos();
        let rx = cu * u0[0] + cv * v0[0];
        let ry = cu * u0[1] + cv * v0[1];
        let rz = cu * u0[2] + cv * v0[2];

        let mut c_acc = 0.0;
        let mut st_acc = 0.0;
        for &(dz, aw) in axial_slices {
            let m_x = mc[0] + dir[0] * dz;
            let m_y = mc[1] + dir[1] * dz;
            let m_z = mc[2] + dir[2] * dz;

            let mut c_sum = 0.0;
            let mut c_cnt = 0.0;
            let mut r = 1.7;
            while r <= 2.61 {
                let hu_m = sample_mni_ct(ct_vol, mni_to_ct, warp_field, nudge, m_x + r * rx, m_y + r * ry, m_z + r * rz);
                c_sum += hu_m;
                c_cnt += 1.0;
                r += 0.22;
            }
            c_acc += aw * (c_sum / c_cnt);

            let mut st_sum = 0.0;
            let mut st_cnt = 0.0;
            let mut r2 = 2.6;
            while r2 <= 5.01 {
                let hu_m = sample_mni_ct(ct_vol, mni_to_ct, warp_field, nudge, m_x + r2 * rx, m_y + r2 * ry, m_z + r2 * rz);
                st_sum += hu_m;
                st_cnt += 1.0;
                r2 += 0.35;
            }
            st_acc += aw * (st_sum / st_cnt);
        }
        core_prof[b] = c_acc;
        streak_prof[b] = st_acc;
    }

    if method == "diode_v3_rust" {
        huber_clip_profile(&mut streak_prof);
    }

    let core_mean: f64 = core_prof.iter().sum::<f64>() / n_bins as f64;
    let streak_mean: f64 = streak_prof.iter().sum::<f64>() / n_bins as f64;

    let mut com_u = 0.0;
    let mut com_v = 0.0;
    let mut com_w = 0.0;
    let mut c3_u = 0.0;
    let mut c3_v = 0.0;
    for b in 0..n_bins {
        let th = (b as f64 / n_bins as f64) * std::f64::consts::TAU;
        let w = core_prof[b] - core_mean;
        com_u += w * th.cos();
        com_v += w * th.sin();
        com_w += w.abs();
        c3_u += w * (3.0 * th).cos();
        c3_v += w * (3.0 * th).sin();
    }
    let com_angle_deg = wrap_deg_180(com_v.atan2(com_u).to_degrees());

    let mut f1c = 0.0;
    let mut f1s = 0.0;
    let mut f2c = 0.0;
    let mut f2s = 0.0;
    let mut st_energy = 0.0;
    for b in 0..n_bins {
        let th = (b as f64 / n_bins as f64) * std::f64::consts::TAU;
        let w = streak_prof[b] - streak_mean;
        f1c += w * th.cos();
        f1s += w * th.sin();
        f2c += w * (2.0 * th).cos();
        f2s += w * (2.0 * th).sin();
        st_energy += w.abs();
    }
    let f1_mag = f1c.hypot(f1s);
    let f2_mag = f2c.hypot(f2s);

    let mut diode_angle_deg = com_angle_deg;
    if f1_mag > 1e-3 || f2_mag > 1e-3 {
        let f1_ang = f1s.atan2(f1c);
        let h2_axis = 0.5 * f2s.atan2(f2c);
        let h2_res = if (h2_axis - f1_ang).cos() >= 0.0 {
            h2_axis
        } else {
            h2_axis + std::f64::consts::PI
        };
        let com_rad = com_angle_deg.to_radians();
        if method == "diode_v3_rust" {
            let snr_core = (com_u.hypot(com_v) / com_w.max(1e-4)).clamp(0.0, 1.0);
            let snr_str = (f1_mag / st_energy.max(1e-4)).clamp(0.0, 1.0);
            let w_str1 = 0.68 * snr_str + 0.20;
            let w_str2 = 0.16 * (f2_mag / st_energy.max(1e-4)).clamp(0.0, 1.0);
            let w_core = 0.14 * snr_core + 0.04;
            let h3_ang = c3_v.atan2(c3_u) / 3.0;
            let mut best_h3 = h3_ang;
            let mut best_d = f64::INFINITY;
            for k in 0..3 {
                let cand = h3_ang + k as f64 * (std::f64::consts::TAU / 3.0);
                let d = (cand - f1_ang).sin().atan2((cand - f1_ang).cos()).abs();
                if d < best_d {
                    best_d = d;
                    best_h3 = cand;
                }
            }
            let w_h3 = 0.05;
            let comb_u = w_str1 * (f1c / f1_mag.max(1e-5))
                + w_str2 * h2_res.cos()
                + w_core * com_rad.cos()
                + w_h3 * best_h3.cos();
            let comb_v = w_str1 * (f1s / f1_mag.max(1e-5))
                + w_str2 * h2_res.sin()
                + w_core * com_rad.sin()
                + w_h3 * best_h3.sin();
            diode_angle_deg = wrap_deg_180(comb_v.atan2(comb_u).to_degrees());
        } else {
            let comb_u = 0.65 * (f1c / f1_mag.max(1e-5)) + 0.15 * h2_res.cos() + 0.20 * com_rad.cos();
            let comb_v = 0.65 * (f1s / f1_mag.max(1e-5)) + 0.15 * h2_res.sin() + 0.20 * com_rad.sin();
            diode_angle_deg = wrap_deg_180(comb_v.atan2(comb_u).to_degrees());
        }
    }

    let mut final_angle_raw = match method {
        "com" => com_angle_deg,
        _ => diode_angle_deg,
    };

    if method == "template_ncc_rust" {
        let core_std = (core_prof.iter().map(|&v| (v - core_mean).powi(2)).sum::<f64>() / n_bins as f64).sqrt().max(1e-4);
        let str_std = (streak_prof.iter().map(|&v| (v - streak_mean).powi(2)).sum::<f64>() / n_bins as f64).sqrt().max(1e-4);
        let mut obs = vec![0.0f64; n_bins];
        let mut obs_norm2 = 0.0;
        for b in 0..n_bins {
            let v = 0.22 * ((core_prof[b] - core_mean) / core_std) + 0.78 * ((streak_prof[b] - streak_mean) / str_std);
            obs[b] = v;
            obs_norm2 += v * v;
        }
        let obs_norm = obs_norm2.sqrt().max(1e-6);

        let mut ncc_scores = [0.0f64; 360];
        let mut best_deg = 0usize;
        let mut best_ncc = f64::NEG_INFINITY;
        for deg in 0..360 {
            let phi = (deg as f64).to_radians();
            let mut dot = 0.0;
            let mut t_norm2 = 0.0;
            for b in 0..n_bins {
                let th = (b as f64 / n_bins as f64) * std::f64::consts::TAU;
                let d = th - phi;
                let tmpl = 0.75 * d.cos() + 0.25 * (2.0 * d).cos();
                dot += obs[b] * tmpl;
                t_norm2 += tmpl * tmpl;
            }
            let ncc = dot / (obs_norm * t_norm2.sqrt().max(1e-6));
            ncc_scores[deg] = ncc;
            if ncc > best_ncc {
                best_ncc = ncc;
                best_deg = deg;
            }
        }
        let prev = ncc_scores[(best_deg + 359) % 360];
        let curr = ncc_scores[best_deg];
        let next = ncc_scores[(best_deg + 1) % 360];
        let denom = prev - 2.0 * curr + next;
        let delta = if denom.abs() > 1e-8 {
            (0.5 * (prev - next) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        final_angle_raw = wrap_deg_180(best_deg as f64 + delta);
    }

    let final_deg = (final_angle_raw * 10.0).round() / 10.0;
    let alt_deg = (wrap_deg_180(final_deg + 180.0) * 10.0).round() / 10.0;

    let raw_prof: Vec<f64> = if method == "com" {
        core_prof.clone()
    } else {
        (0..n_bins)
            .map(|i| 0.65 * (core_prof[i] - core_mean) + 0.35 * (streak_prof[i] - streak_mean))
            .collect()
    };
    let p_min = raw_prof.iter().cloned().fold(f64::INFINITY, f64::min);
    let p_max = raw_prof.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let p_span = (p_max - p_min).max(1e-4);
    let polar_profile: Vec<f32> = raw_prof.iter().map(|&v| ((v - p_min) / p_span) as f32).collect();

    let snr = ((com_u.hypot(com_v) / com_w.max(1e-4)) * 1.45 + (f1_mag / st_energy.max(1e-4)) * 0.4).min(1.0);
    let polar_factor = if polar_angle_deg <= 35.0 {
        1.0
    } else if polar_angle_deg <= 55.0 {
        0.78
    } else {
        0.48
    };
    let method_bonus = if method == "diode_v3_rust" || method == "template_ncc_rust" {
        1.06
    } else {
        1.0
    };
    let confidence = ((snr * polar_factor * method_bonus * 100.0).round() as i32).clamp(15, 99) as u32;
    let uncertainty_deg = (((1.0 - (confidence as f64 / 100.0)) * 22.0 + 1.2) * 10.0).round() / 10.0;

    OrientationResult {
        method: method.to_string(),
        angle_deg: final_deg,
        com_angle_deg: (com_angle_deg * 10.0).round() / 10.0,
        diode_angle_deg: (diode_angle_deg * 10.0).round() / 10.0,
        alt_angle_deg: alt_deg,
        polar_angle_deg,
        polar_quality,
        confidence,
        uncertainty_deg,
        marker_dist_mm: (best_dist * 100.0).round() / 100.0,
        slice_size: 64,
        slice_fov_mm: 12.0,
        slice_u8,
        polar_profile,
        marker_snr_sigma: (snr * 4.0 * 10.0).round() / 10.0,
        antipodal_prob: 0.5 + 0.45 * snr,
        trifoil_angle_deg: final_deg,
        trifoil_snr: 0.0,
        model_r2: 0.0,
        is_extended_hu: is_ext_slice,
        is_dual_marker: false,
        marker_disagreement_deg: 0.0,
        layout_prob: 1.0,
    }
}

/// Adaptive perpendicular CT slice renderer supporting both 12-bit (`<= 3,071 HU`) and 16-bit Extended-HU (`> 4,000 HU`) scans.
fn render_perpendicular_marker_slice(
    ct_vol: &Volume,
    mni_to_ct: &[f64; 16],
    warp_field: Option<&WarpField>,
    nudge: Option<&WarpNudge>,
    mc: [f64; 3],
    u0: [f64; 3],
    v0: [f64; 3],
    s_dim: usize,
    fov: f64,
) -> (Vec<u8>, bool) {
    let half_fov = fov * 0.5;
    let mut slice_raw = vec![0.0f32; s_dim * s_dim];
    let mut s_min = f64::INFINITY;
    let mut s_max = f64::NEG_INFINITY;
    for iy in 0..s_dim {
        let u_coord = half_fov - (iy as f64 / (s_dim - 1) as f64) * fov;
        for ix in 0..s_dim {
            let v_coord = -half_fov + (ix as f64 / (s_dim - 1) as f64) * fov;
            let hu = sample_mni_ct(
                ct_vol,
                mni_to_ct,
                warp_field,
                nudge,
                mc[0] + u_coord * u0[0] + v_coord * v0[0],
                mc[1] + u_coord * u0[1] + v_coord * v0[1],
                mc[2] + u_coord * u0[2] + v_coord * v0[2],
            );
            slice_raw[iy * s_dim + ix] = hu as f32;
            if hu < s_min {
                s_min = hu;
            }
            if hu > s_max {
                s_max = hu;
            }
        }
    }
    let is_ext = s_max > 3800.0;
    let (s_lo, s_hi) = if is_ext {
        // Window directly to the unsaturated metallic marker dynamic range so C-band / triangle asymmetry is crisp
        let lo = s_min.max(0.0);
        let hi = (s_max * 0.96).max(lo + 800.0);
        (lo, hi)
    } else {
        let lo = s_min.max(-200.0);
        let hi = s_max.min(3400.0).max(lo + 400.0);
        (lo, hi)
    };
    let s_scale = 255.0 / (s_hi - s_lo);
    let slice_u8: Vec<u8> = slice_raw
        .iter()
        .map(|&v| ((v as f64 - s_lo) * s_scale).round().clamp(0.0, 255.0) as u8)
        .collect();
    (slice_u8, is_ext)
}

// ========================================================================================================
// NEXT-GENERATION SOLVER: 3D GANTRY FORWARD-CT + SELF-CALIBRATING RING PSF + MULTI-LEVEL BAYESIAN POSTERIOR
// ========================================================================================================

fn estimate_gantry_forward_bayesian(
    ct_vol: &Volume,
    mni_to_ct_in: &[f64; 16],
    tip_in: [f64; 3],
    ring_deg: f64,
    arc_deg: f64,
    marker_dist_mm_in: f64,
    lead_type_id: u32,
    lock_marker_dist: bool,
    warp_field_in: Option<&WarpField>,
    nudge_in: Option<&WarpNudge>,
) -> OrientationResult {
    let beyond_mm = (lead_type_id >> 4) as f64;
    let lead_type_id = lead_type_id & 15;
    let (dir_nom, u0_nom, v0_nom) = lead_orthonormal_basis(ring_deg, arc_deg);

    // Construct Exact Local Euclidean Native-CT Frame `euclid_mat` (O(3) rigid isometry in mm):
    //   A physical DBS lead is a rigid straight cylinder in native patient CT space — it does NOT stretch or
    //   curve with nonlinear brain-atrophy MNI diffeomorphisms (FireANTs / ANTs SyN / SynthMorph)!
    //   Mapping `(tip_in, dir_nom, u0_nom, v0_nom)` once into an orthonormal Euclidean native-CT frame preserves
    //   exact manufacturer millimetre geometry (0.65 mm radius, 7.5 mm contact array, 10.75 / 13.4 mm markers)
    //   and eliminates per-sample warp evaluations inside the 3D gantry solver!
    let ct_tip0 = map_mni_to_ct_world(mni_to_ct_in, warp_field_in, nudge_in, tip_in[0], tip_in[1], tip_in[2]);
    let ct_p10 = map_mni_to_ct_world(
        mni_to_ct_in,
        warp_field_in,
        nudge_in,
        tip_in[0] + 10.0 * dir_nom[0],
        tip_in[1] + 10.0 * dir_nom[1],
        tip_in[2] + 10.0 * dir_nom[2],
    );
    let chord_vec = [
        ct_p10[0] - ct_tip0[0],
        ct_p10[1] - ct_tip0[1],
        ct_p10[2] - ct_tip0[2],
    ];
    let chord_len = (chord_vec[0].powi(2) + chord_vec[1].powi(2) + chord_vec[2].powi(2))
        .sqrt()
        .max(1e-6);
    let axial_scale_mni_to_ct = (chord_len / 10.0).clamp(0.65, 1.55);
    let d_ct = [
        chord_vec[0] / chord_len,
        chord_vec[1] / chord_len,
        chord_vec[2] / chord_len,
    ];
    // Read a longer lead from higher up, where its last contacts and marker sit as on the short model
    let ct_tip0: [f64; 3] = std::array::from_fn(|k| ct_tip0[k] + beyond_mm * d_ct[k]);

    let m_anchor = [
        tip_in[0] + 10.0 * dir_nom[0],
        tip_in[1] + 10.0 * dir_nom[1],
        tip_in[2] + 10.0 * dir_nom[2],
    ];
    let gu_p = map_mni_to_ct_world(
        mni_to_ct_in,
        warp_field_in,
        nudge_in,
        m_anchor[0] + u0_nom[0],
        m_anchor[1] + u0_nom[1],
        m_anchor[2] + u0_nom[2],
    );
    let gu_m = map_mni_to_ct_world(
        mni_to_ct_in,
        warp_field_in,
        nudge_in,
        m_anchor[0] - u0_nom[0],
        m_anchor[1] - u0_nom[1],
        m_anchor[2] - u0_nom[2],
    );
    let gv_p = map_mni_to_ct_world(
        mni_to_ct_in,
        warp_field_in,
        nudge_in,
        m_anchor[0] + v0_nom[0],
        m_anchor[1] + v0_nom[1],
        m_anchor[2] + v0_nom[2],
    );
    let gv_m = map_mni_to_ct_world(
        mni_to_ct_in,
        warp_field_in,
        nudge_in,
        m_anchor[0] - v0_nom[0],
        m_anchor[1] - v0_nom[1],
        m_anchor[2] - v0_nom[2],
    );
    let gu = [0.5 * (gu_p[0] - gu_m[0]), 0.5 * (gu_p[1] - gu_m[1]), 0.5 * (gu_p[2] - gu_m[2])];
    let gv = [0.5 * (gv_p[0] - gv_m[0]), 0.5 * (gv_p[1] - gv_m[1]), 0.5 * (gv_p[2] - gv_m[2])];

    let gu_dot_d = gu[0] * d_ct[0] + gu[1] * d_ct[1] + gu[2] * d_ct[2];
    let mut u_ct = [
        gu[0] - gu_dot_d * d_ct[0],
        gu[1] - gu_dot_d * d_ct[1],
        gu[2] - gu_dot_d * d_ct[2],
    ];
    let u_len = (u_ct[0].powi(2) + u_ct[1].powi(2) + u_ct[2].powi(2)).sqrt().max(1e-9);
    u_ct[0] /= u_len;
    u_ct[1] /= u_len;
    u_ct[2] /= u_len;

    let mut v_ct = [
        d_ct[1] * u_ct[2] - d_ct[2] * u_ct[1],
        d_ct[2] * u_ct[0] - d_ct[0] * u_ct[2],
        d_ct[0] * u_ct[1] - d_ct[1] * u_ct[0],
    ];
    if v_ct[0] * gv[0] + v_ct[1] * gv[1] + v_ct[2] * gv[2] < 0.0 {
        v_ct[0] = -v_ct[0];
        v_ct[1] = -v_ct[1];
        v_ct[2] = -v_ct[2];
    }

    // Build orthonormal rigid MNI->CT matrix `R_euclid = d_ct * d_nom^T + u_ct * u0_nom^T + v_ct * v0_nom^T`
    let mut euclid_mat = [0.0f64; 16];
    for r in 0..3 {
        for c in 0..3 {
            euclid_mat[r * 4 + c] =
                d_ct[r] * dir_nom[c] + u_ct[r] * u0_nom[c] + v_ct[r] * v0_nom[c];
        }
        euclid_mat[r * 4 + 3] = ct_tip0[r]
            - (euclid_mat[r * 4] * tip_in[0]
                + euclid_mat[r * 4 + 1] * tip_in[1]
                + euclid_mat[r * 4 + 2] * tip_in[2]);
    }
    euclid_mat[15] = 1.0;

    let mni_to_ct = &euclid_mat;
    let warp_field: Option<&WarpField> = None;
    let nudge: Option<&WarpNudge> = None;
    let marker_dist_mm = if lock_marker_dist {
        marker_dist_mm_in * axial_scale_mni_to_ct - beyond_mm
    } else {
        marker_dist_mm_in - beyond_mm
    };

    // 0. Local Distal Metal-Core 3D Axis Self-Refinement (`s in [-2.0 .. 17.5 mm]`, `r <= 3.6 mm`):
    //    Compensates for proximal wire bending & nonlinear MNI->CT warp curvature so longitudinal tracking
    //    passes dead-center through the rigid distal contact-and-marker assembly, parallel-transporting `(u0, v0)`
    //    with zero torsion so `rotDeg` aligns 1-to-1 with Fixelead's 3D viewer!
    let mut tip = tip_in;
    let mut dir = dir_nom;
    let mut u0 = u0_nom;
    let mut v0 = v0_nom;

    {
        let mut tube_samples: Vec<([f64; 3], f64)> = Vec::with_capacity(640);
        let mut tube_max = f64::NEG_INFINITY;
        let mut is = 0usize;
        while is < 17 {
            let s = -2.0 + is as f64 * 1.20;
            let bx = tip_in[0] + dir_nom[0] * s;
            let by = tip_in[1] + dir_nom[1] * s;
            let bz = tip_in[2] + dir_nom[2] * s;
            for iu in -8..=8 {
                let du = iu as f64 * 0.45;
                for iv in -8..=8 {
                    let dv = iv as f64 * 0.45;
                    if du * du + dv * dv > 13.0 {
                        continue;
                    }
                    let px = bx + du * u0_nom[0] + dv * v0_nom[0];
                    let py = by + du * u0_nom[1] + dv * v0_nom[1];
                    let pz = bz + du * u0_nom[2] + dv * v0_nom[2];
                    let hu = sample_mni_ct(ct_vol, mni_to_ct, warp_field, nudge, px, py, pz);
                    if hu > 1400.0 {
                        if hu > tube_max {
                            tube_max = hu;
                        }
                        tube_samples.push(([px, py, pz], hu));
                    }
                }
            }
            is += 1;
        }
        // Only run whole-tube metal-core axis refinement on 16-bit Extended-HU CTs (`tube_max > 6500 HU`)
        // where `core_thr >= 4500 HU` strictly isolates the `< 0.7 mm` PtIr core without outer marker-bloom bias;
        // on 12-bit / <= 4500 HU scans, Step 3's marker-excluding two-anchor centerline handles centering cleanly!
        if tube_max > 6500.0 {
            let core_thr = (0.30 * tube_max).max(4200.0);
            let mut mx = 0.0;
            let mut my = 0.0;
            let mut mz = 0.0;
            let mut w_sum = 0.0;
            let mut n_core = 0usize;
            for &(p, hu) in &tube_samples {
                if hu >= core_thr {
                    let w = (hu - core_thr + 150.0).min(16000.0);
                    mx += p[0] * w;
                    my += p[1] * w;
                    mz += p[2] * w;
                    w_sum += w;
                    n_core += 1;
                }
            }
            if n_core >= 14 && w_sum > 0.0 {
                mx /= w_sum;
                my /= w_sum;
                mz /= w_sum;
                let (mut cxx, mut cxy, mut cxz, mut cyy, mut cyz, mut czz) =
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                for &(p, hu) in &tube_samples {
                    if hu >= core_thr {
                        let w = (hu - core_thr + 150.0).min(16000.0);
                        let dx = p[0] - mx;
                        let dy = p[1] - my;
                        let dz = p[2] - mz;
                        cxx += w * dx * dx;
                        cxy += w * dx * dy;
                        cxz += w * dx * dz;
                        cyy += w * dy * dy;
                        cyz += w * dy * dz;
                        czz += w * dz * dz;
                    }
                }
                let mut vx = dir_nom[0];
                let mut vy = dir_nom[1];
                let mut vz = dir_nom[2];
                for _ in 0..20 {
                    let nx = cxx * vx + cxy * vy + cxz * vz;
                    let ny = cxy * vx + cyy * vy + cyz * vz;
                    let nz = cxz * vx + cyz * vy + czz * vz;
                    let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-12);
                    vx = nx / len;
                    vy = ny / len;
                    vz = nz / len;
                }
                if vx * dir_nom[0] + vy * dir_nom[1] + vz * dir_nom[2] < 0.0 {
                    vx = -vx;
                    vy = -vy;
                    vz = -vz;
                }
                let cos_align = (vx * dir_nom[0] + vy * dir_nom[1] + vz * dir_nom[2]).clamp(-1.0, 1.0);
                let lam1 = vx * (cxx * vx + cxy * vy + cxz * vz)
                    + vy * (cxy * vx + cyy * vy + cyz * vz)
                    + vz * (cxz * vx + cyz * vy + czz * vz);
                let trace = cxx + cyy + czz;
                let lam_perp = ((trace - lam1) * 0.5).max(1e-6);
                // Accept refined axis if linear (eigenvalue ratio > 5) and within 32 deg of nominal trajectory
                if lam1 / lam_perp > 5.0 && cos_align > 0.848 {
                    dir = [vx, vy, vz];
                    // Zero-torsion parallel transport of `(u0_nom, v0_nom)` from `dir_nom` -> `dir`
                    let qx = dir_nom[1] * dir[2] - dir_nom[2] * dir[1];
                    let qy = dir_nom[2] * dir[0] - dir_nom[0] * dir[2];
                    let qz = dir_nom[0] * dir[1] - dir_nom[1] * dir[0];
                    let qw = 1.0 + cos_align;
                    let ql = (qx * qx + qy * qy + qz * qz + qw * qw).sqrt().max(1e-12);
                    let (qx, qy, qz, qw) = (qx / ql, qy / ql, qz / ql, qw / ql);
                    let transport = |vec: [f64; 3]| -> [f64; 3] {
                        let tx = 2.0 * (qy * vec[2] - qz * vec[1]);
                        let ty = 2.0 * (qz * vec[0] - qx * vec[2]);
                        let tz = 2.0 * (qx * vec[1] - qy * vec[0]);
                        [
                            vec[0] + qw * tx + (qy * tz - qz * ty),
                            vec[1] + qw * ty + (qz * tx - qx * tz),
                            vec[2] + qw * tz + (qx * ty - qy * tx),
                        ]
                    };
                    u0 = transport(u0_nom);
                    v0 = transport(v0_nom);
                    // Projectcore distal endpoint (5th percentile along `dir`) so tip offset from nonlinear warp is corrected too!
                    let mut projs: Vec<f64> = tube_samples
                        .iter()
                        .filter(|&&(_, hu)| hu >= core_thr)
                        .map(|&(p, _)| {
                            (p[0] - mx) * dir[0] + (p[1] - my) * dir[1] + (p[2] - mz) * dir[2]
                        })
                        .collect();
                    projs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    let t_nom_tip = (tip_in[0] - mx) * dir[0]
                        + (tip_in[1] - my) * dir[1]
                        + (tip_in[2] - mz) * dir[2];
                    let t_p05 = projs[projs.len() / 20] - 0.5;
                    // Blend smoothly if core endpoint shifted by > 1.2 mm due to nonlinear warp
                    let t_tip = if beyond_mm == 0.0 && (t_p05 - t_nom_tip).abs() > 1.2 {
                        t_p05
                    } else {
                        t_nom_tip
                    };
                    tip = [
                        mx + t_tip * dir[0],
                        my + t_tip * dir[1],
                        mz + t_tip * dir[2],
                    ];
                }
            }
        }
    }

    // What the metal along the lead says: where the contacts end, and whether there is one marker or two
    let start: [f64; 3] = std::array::from_fn(|k| tip[k] - beyond_mm * dir[k]);
    let found = lead_model::identify(ct_vol, &Mapping { matrix: mni_to_ct, warp: None, nudge: None }, start, dir);
    // Which leads it can be, with the place of the lowest contact and the probability of each
    let mut could_be: Vec<(&Layout, f64, f64)> = LAYOUTS
        .iter()
        .enumerate()
        .filter(|(_, l)| !l.markers().is_empty() && (found.is_some() || (l.top() - 7.5 - beyond_mm).abs() < 0.1))
        .map(|(i, l)| match &found {
            Some(m) => (l, m.shifts[i], m.prob[i]),
            None => (l, 0.0, if lead_type_id == 0 || l.markers().len() as u32 == lead_type_id { 1.0 } else { 0.0 }),
        })
        .collect();
    let most = could_be.iter().map(|c| c.2).fold(0.0, f64::max);
    could_be.retain(|c| c.2 > 0.02 * most);
    let seen = {
        found
            .filter(|m| m.prob[m.best] >= 0.5 && m.r2 >= 0.97 && (LAYOUTS[m.best].top() - 7.5 - beyond_mm).abs() < 0.1)
            .map(|m| (&LAYOUTS[m.best], m.shift_mm))
            .filter(|(lay, _)| !lay.markers().is_empty())
    };
    if let (Some((_, shift)), true) = (&seen, beyond_mm > 0.0) {
        tip = std::array::from_fn(|k| tip[k] + shift * dir[k]);
    }
    let lead_type_id = seen.as_ref().map_or(lead_type_id, |(lay, _)| lay.markers().len() as u32);

    // 1. Native CT Gantry Polar Angle (using actual nonlinearly-warped distal CT world chord!) & Anisotropic Effective Resolution
    let ct_p0 = map_mni_to_ct_world(mni_to_ct, warp_field, nudge, tip[0], tip[1], tip[2]);
    let ct_p1 = map_mni_to_ct_world(
        mni_to_ct,
        warp_field,
        nudge,
        tip[0] + 12.0 * dir[0],
        tip[1] + 12.0 * dir[1],
        tip[2] + 12.0 * dir[2],
    );
    let ct_dir = [ct_p1[0] - ct_p0[0], ct_p1[1] - ct_p0[1], ct_p1[2] - ct_p0[2]];
    let ct_len = (ct_dir[0] * ct_dir[0] + ct_dir[1] * ct_dir[1] + ct_dir[2] * ct_dir[2])
        .sqrt()
        .max(1e-9);
    let cos_theta = (ct_dir[2] / ct_len).abs().min(1.0);
    let polar_rad = cos_theta.acos();
    let polar_angle_deg = (polar_rad.to_degrees() * 10.0).round() / 10.0;

    let s_xy = 0.5 * (ct_vol.spacing[0].abs() + ct_vol.spacing[1].abs()).max(0.25);
    let s_z = ct_vol.spacing[2].abs().max(0.25);
    let eff_perp_res_mm =
        ((s_xy * cos_theta).powi(2) + (s_z * polar_rad.sin()).powi(2)).sqrt();

    // 2. Longitudinal Core Profile (s = -1.5 .. +21.5 mm at 0.25 mm step) to locate contact array,
    //    detect 16-bit Extended-HU vs 12-bit Clipped-HU, and locate single vs bimodal marker envelope.
    let n_long = 93usize; // -1.5 to +21.5 step 0.25
    let mut s_long = Vec::with_capacity(n_long);
    let mut hu_peak_long = Vec::with_capacity(n_long);
    let mut max_shaft_hu = f64::NEG_INFINITY;
    let mut near_max_hits = 0usize;

    for i in 0..n_long {
        let s = -1.5 + i as f64 * 0.25;
        let cx = tip[0] + dir[0] * s;
        let cy = tip[1] + dir[1] * s;
        let cz = tip[2] + dir[2] * s;
        let mut local_max = sample_mni_ct(ct_vol, mni_to_ct, warp_field, nudge, cx, cy, cz);
        for &(du, dv) in &[
            (0.45, 0.0),
            (-0.45, 0.0),
            (0.0, 0.45),
            (0.0, -0.45),
            (0.35, 0.35),
            (-0.35, 0.35),
            (0.35, -0.35),
            (-0.35, -0.35),
        ] {
            let v = sample_mni_ct(
                ct_vol,
                mni_to_ct,
                warp_field,
                nudge,
                cx + du * u0[0] + dv * v0[0],
                cy + du * u0[1] + dv * v0[1],
                cz + du * u0[2] + dv * v0[2],
            );
            if v > local_max {
                local_max = v;
            }
        }
        s_long.push(s);
        hu_peak_long.push(local_max);
        if s >= -0.5 && s <= 17.0 && local_max > max_shaft_hu {
            max_shaft_hu = local_max;
        }
    }
    for (&s, &h) in s_long.iter().zip(hu_peak_long.iter()) {
        if s >= 0.0 && s <= 16.0 && (max_shaft_hu - h).abs() <= 12.0 {
            near_max_hits += 1;
        }
    }

    let is_extended_hu = max_shaft_hu > 3650.0;
    let is_clipped_12bit = !is_extended_hu && max_shaft_hu >= 2850.0 && near_max_hits >= 5;
    let clip_hu = if is_clipped_12bit {
        max_shaft_hu.clamp(2850.0, 4150.0)
    } else {
        f64::INFINITY
    };

    // Locate distal 4-contact array [s_c0_bot .. s_c3_top] on extended-HU scans
    let mut s_c0_bot = 0.5f64;
    let mut s_c3_top = 8.0f64;
    let mut has_distinct_contacts = false;
    if is_extended_hu {
        // Contacts sit ~10,000-25,000 HU while wire/marker sit ~3,000-8,000 HU
        let wire_ref = {
            let mut tail: Vec<f64> = s_long
                .iter()
                .zip(hu_peak_long.iter())
                .filter(|(&s, _)| s >= 15.5 && s <= 20.5)
                .map(|(_, &h)| h)
                .collect();
            tail.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            if tail.is_empty() {
                3200.0
            } else {
                tail[tail.len() / 2]
            }
        };
        let contact_thr = (0.5 * (max_shaft_hu + wire_ref)).max(wire_ref + 2200.0);
        if max_shaft_hu > wire_ref + 3500.0 {
            let mut first_s = None;
            let mut last_s = None;
            for (&s, &h) in s_long.iter().zip(hu_peak_long.iter()) {
                if s >= -1.0 && s <= 10.5 && h >= contact_thr {
                    if first_s.is_none() {
                        first_s = Some(s);
                    }
                    last_s = Some(s);
                }
            }
            if let (Some(f), Some(l)) = (first_s, last_s) {
                let span = l - f;
                if span >= 5.0 && span <= 10.2 {
                    s_c0_bot = f;
                    s_c3_top = l;
                    has_distinct_contacts = true;
                }
            }
        }
    }

    // 3. Smooth Quadratic Centerline `(u_c(s), v_c(s))` anchored strictly on symmetric levels
    //    (distal contacts + pre-marker gap + proximal wire shaft)
    let measure_transverse_com = |s_val: f64| -> Option<(f64, f64)> {
        let cx = tip[0] + dir[0] * s_val;
        let cy = tip[1] + dir[1] * s_val;
        let cz = tip[2] + dir[2] * s_val;
        let mut grid = [0.0f64; 17 * 17];
        for iu in 0..17 {
            let du = (iu as f64 - 8.0) * 0.25;
            for iv in 0..17 {
                let dv = (iv as f64 - 8.0) * 0.25;
                grid[iu * 17 + iv] = sample_mni_ct(
                    ct_vol,
                    mni_to_ct,
                    warp_field,
                    nudge,
                    cx + du * u0[0] + dv * v0[0],
                    cy + du * u0[1] + dv * v0[1],
                    cz + du * u0[2] + dv * v0[2],
                );
            }
        }
        let mut sorted = grid.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p80 = sorted[(sorted.len() * 80) / 100];
        let p_max = sorted[sorted.len() - 1];
        if p_max < 900.0 || p_max - p80 < 80.0 {
            return None;
        }
        let mut su = 0.0;
        let mut sv = 0.0;
        let mut sw = 0.0;
        for iu in 0..17 {
            let du = (iu as f64 - 8.0) * 0.25;
            for iv in 0..17 {
                let dv = (iv as f64 - 8.0) * 0.25;
                let excess = grid[iu * 17 + iv] - p80;
                if excess > 0.0 {
                    let w = excess * excess.sqrt();
                    su += du * w;
                    sv += dv * w;
                    sw += w;
                }
            }
        }
        if sw > 1e-3 {
            Some((su / sw, sv / sw))
        } else {
            None
        }
    };

    //Two-Anchor Symmetric-Cancelling Linear Centerline `(u_c(s), v_c(s)) = (a_u + b_u*s, a_v + b_v*s)`:
    //  - Distal Anchor: symmetric average across the contact-array interior (rising & falling z_CT edge shears cancel identically!)
    //  - Proximal Anchor: uniform proximal wire shaft above the marker zone (dI/ds = 0 -> zero z_CT edge shear!)
    //  Avoids quadratic parabola bowing from C0/C3 edge tilt-shear while tracking true linear trajectory drift.
    let avg_anchor = |slices: &[f64]| -> Option<(f64, f64, f64)> {
        let mut ss = 0.0;
        let mut su = 0.0;
        let mut sv = 0.0;
        let mut n = 0.0;
        for &sv_i in slices {
            if let Some((cu, cv)) = measure_transverse_com(sv_i) {
                ss += sv_i;
                su += cu;
                sv += cv;
                n += 1.0;
            }
        }
        if n > 0.0 {
            Some((ss / n, su / n, sv / n))
        } else {
            None
        }
    };

    let (dist_slices, prox_slices): (Vec<f64>, Vec<f64>) = if has_distinct_contacts {
        let c_mid = 0.5 * (s_c0_bot + s_c3_top);
        let half_w = (0.5 * (s_c3_top - s_c0_bot) - 0.3).clamp(1.2, 3.2);
        (
            vec![
                c_mid - half_w,
                c_mid - 0.5 * half_w,
                c_mid,
                c_mid + 0.5 * half_w,
                c_mid + half_w,
            ],
            vec![
                s_c3_top + 9.2,
                s_c3_top + 10.4,
                s_c3_top + 11.6,
                s_c3_top + 12.8,
            ],
        )
    } else {
        (
            vec![
                (marker_dist_mm - 6.0).max(1.0),
                (marker_dist_mm - 4.8).max(1.5),
                (marker_dist_mm - 3.6).max(2.0),
            ],
            vec![
                marker_dist_mm + 4.4,
                marker_dist_mm + 5.6,
                marker_dist_mm + 6.8,
            ],
        )
    };

    let (poly_u, poly_v) = match (avg_anchor(&dist_slices), avg_anchor(&prox_slices)) {
        (Some((s1, u1, v1)), Some((s2, u2, v2))) if (s2 - s1).abs() > 2.0 => {
            let bu = ((u2 - u1) / (s2 - s1)).clamp(-0.08, 0.08);
            let bv = ((v2 - v1) / (s2 - s1)).clamp(-0.08, 0.08);
            ([u1 - bu * s1, bu, 0.0], [v1 - bv * s1, bv, 0.0])
        }
        (Some((_, u1, v1)), _) => ([u1, 0.0, 0.0], [v1, 0.0, 0.0]),
        (_, Some((_, u2, v2))) => ([u2, 0.0, 0.0], [v2, 0.0, 0.0]),
        _ => ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
    };

    // 4. Detect Marker Axial Envelope & Dual-Marker (SenSight) vs Single-Marker (Cartesia/Infinity) Candidate Centers
    let mut single_center_s = marker_dist_mm;
    let mut dual_center_s = if has_distinct_contacts {
        s_c3_top + 5.65 // Physical SenSight midpoint (~13.4-13.7 mm from CT tip)
    } else if lead_type_id == 2 {
        marker_dist_mm // already the midpoint of the two SenSight markers
    } else {
        marker_dist_mm + 2.6
    };
    let mut envelope_span_mm = 2.8f64;

    if !lock_marker_dist {
        if has_distinct_contacts {
            // Measure radiopaque bump above proximal wire baseline in [s_c3_top + 1.6 .. s_c3_top + 9.2]
            let mut wire_vals = Vec::new();
            for (&s, &h) in s_long.iter().zip(hu_peak_long.iter()) {
                if (s >= s_c3_top + 0.9 && s <= s_c3_top + 1.9)
                    || (s >= s_c3_top + 8.8 && s <= s_c3_top + 12.5)
                {
                    wire_vals.push(h);
                }
            }
            wire_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let wire_base = if wire_vals.is_empty() {
                3500.0
            } else {
                wire_vals[wire_vals.len() / 2]
            };
            let mut bump_max = wire_base;
            for (&s, &h) in s_long.iter().zip(hu_peak_long.iter()) {
                if s >= s_c3_top + 2.0 && s <= s_c3_top + 8.6 && h > bump_max {
                    bump_max = h;
                }
            }
            if bump_max > wire_base + 500.0 {
                let half_thr = wire_base + 0.38 * (bump_max - wire_base);
                let mut m_lo = None;
                let mut m_hi = None;
                let mut w_sum = 0.0;
                let mut sw_sum = 0.0;
                for (&s, &h) in s_long.iter().zip(hu_peak_long.iter()) {
                    if s >= s_c3_top + 1.8 && s <= s_c3_top + 8.8 && h >= half_thr {
                        if m_lo.is_none() {
                            m_lo = Some(s);
                        }
                        m_hi = Some(s);
                        let w = h - wire_base;
                        w_sum += w;
                        sw_sum += s * w;
                    }
                }
                if let (Some(lo), Some(hi)) = (m_lo, m_hi) {
                    envelope_span_mm = (hi - lo).max(1.5);
                    let centroid_s = if w_sum > 0.0 {
                        sw_sum / w_sum
                    } else {
                        0.5 * (lo + hi)
                    };
                    dual_center_s = centroid_s;
                    single_center_s = centroid_s;
                }
            }
        } else {
            // 12-bit / saturated shaft: refine single_center_s within +-1.8 mm using dipole+streak contrast vs control shaft
            let mut best_score = -1.0f64;
            let mut d_off = -1.8f64;
            while d_off <= 1.81 {
                let cand = marker_dist_mm + d_off;
                let cu = eval_quad(&poly_u, cand);
                let cv = eval_quad(&poly_v, cand);
                let mc_c = [
                    tip[0] + dir[0] * cand + cu * u0[0] + cv * v0[0],
                    tip[1] + dir[1] * cand + cu * u0[1] + cv * v0[1],
                    tip[2] + dir[2] * cand + cu * u0[2] + cv * v0[2],
                ];
                let ctrl_s = cand + 4.8;
                let ccu = eval_quad(&poly_u, ctrl_s);
                let ccv = eval_quad(&poly_v, ctrl_s);
                let ctrl_c = [
                    tip[0] + dir[0] * ctrl_s + ccu * u0[0] + ccv * v0[0],
                    tip[1] + dir[1] * ctrl_s + ccu * u0[1] + ccv * v0[1],
                    tip[2] + dir[2] * ctrl_s + ccu * u0[2] + ccv * v0[2],
                ];
                let mut h1c = 0.0;
                let mut h1s = 0.0;
                for b in 0..36 {
                    let th = (b as f64 / 36.0) * std::f64::consts::TAU;
                    let (st, ct) = th.sin_cos();
                    let rx = ct * u0[0] + st * v0[0];
                    let ry = ct * u0[1] + st * v0[1];
                    let rz = ct * u0[2] + st * v0[2];
                    let mut diff = 0.0;
                    for &rad in &[1.35, 1.85, 2.85] {
                        let hm = sample_mni_ct(
                            ct_vol,
                            mni_to_ct,
                            warp_field,
                            nudge,
                            mc_c[0] + rad * rx,
                            mc_c[1] + rad * ry,
                            mc_c[2] + rad * rz,
                        );
                        let hc = sample_mni_ct(
                            ct_vol,
                            mni_to_ct,
                            warp_field,
                            nudge,
                            ctrl_c[0] + rad * rx,
                            ctrl_c[1] + rad * ry,
                            ctrl_c[2] + rad * rz,
                        );
                        diff += hm - hc;
                    }
                    h1c += diff * ct;
                    h1s += diff * st;
                }
                let prior = (-0.5 * (d_off / 1.5).powi(2)).exp();
                let sc = h1c.hypot(h1s) * (0.88 + 0.12 * prior);
                if sc > best_score {
                    best_score = sc;
                    single_center_s = cand;
                }
                d_off += 0.3;
            }
        }
    } else {
        single_center_s = marker_dist_mm;
        dual_center_s = marker_dist_mm;
    }

    // Decide marker mode(s) to evaluate
    let eval_dual = if lock_marker_dist {
        lead_type_id == 2
    } else {
        lead_type_id == 2 || (seen.is_none() && has_distinct_contacts && envelope_span_mm >= 3.85)
    };

    // 5. Build Local Native-CT Voxel Sub-Brick + 2x Supersampled 3D Gantry Forward-CT Grid
    let ref_s = if eval_dual { dual_center_s } else { single_center_s };
    let ref_mni = [
        tip[0] + dir[0] * ref_s,
        tip[1] + dir[1] * ref_s,
        tip[2] + dir[2] * ref_s,
    ];
    let vox_center = map_mni_to_ct_voxel(
        ct_vol,
        mni_to_ct,
        warp_field,
        nudge,
        ref_mni[0],
        ref_mni[1],
        ref_mni[2],
    );

    // Local 3x3 Jacobian J: (ds, du, dv) -> (df_i, df_j, df_k) in native CT continuous voxel units
    let vp_s = map_mni_to_ct_voxel(
        ct_vol,
        mni_to_ct,
        warp_field,
        nudge,
        ref_mni[0] + 2.0 * dir[0],
        ref_mni[1] + 2.0 * dir[1],
        ref_mni[2] + 2.0 * dir[2],
    );
    let vm_s = map_mni_to_ct_voxel(
        ct_vol,
        mni_to_ct,
        warp_field,
        nudge,
        ref_mni[0] - 2.0 * dir[0],
        ref_mni[1] - 2.0 * dir[1],
        ref_mni[2] - 2.0 * dir[2],
    );
    let vp_u = map_mni_to_ct_voxel(
        ct_vol,
        mni_to_ct,
        warp_field,
        nudge,
        ref_mni[0] + u0[0],
        ref_mni[1] + u0[1],
        ref_mni[2] + u0[2],
    );
    let vm_u = map_mni_to_ct_voxel(
        ct_vol,
        mni_to_ct,
        warp_field,
        nudge,
        ref_mni[0] - u0[0],
        ref_mni[1] - u0[1],
        ref_mni[2] - u0[2],
    );
    let vp_v = map_mni_to_ct_voxel(
        ct_vol,
        mni_to_ct,
        warp_field,
        nudge,
        ref_mni[0] + v0[0],
        ref_mni[1] + v0[1],
        ref_mni[2] + v0[2],
    );
    let vm_v = map_mni_to_ct_voxel(
        ct_vol,
        mni_to_ct,
        warp_field,
        nudge,
        ref_mni[0] - v0[0],
        ref_mni[1] - v0[1],
        ref_mni[2] - v0[2],
    );

    let j_mat = [
        (vp_s[0] - vm_s[0]) * 0.25,
        (vp_u[0] - vm_u[0]) * 0.5,
        (vp_v[0] - vm_v[0]) * 0.5,
        0.0,
        (vp_s[1] - vm_s[1]) * 0.25,
        (vp_u[1] - vm_u[1]) * 0.5,
        (vp_v[1] - vm_v[1]) * 0.5,
        0.0,
        (vp_s[2] - vm_s[2]) * 0.25,
        (vp_u[2] - vm_u[2]) * 0.5,
        (vp_v[2] - vm_v[2]) * 0.5,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ];
    let j_inv = mat4_invert(&j_mat);

    // Tight Jacobian-projected bounding box in native CT voxels covering `|ds| <= 7.6 mm` and `r <= 2.9 mm`
    let [cnx, cny, cnz] = ct_vol.shape;
    let calc_pad = |row: usize, max_pad: isize| -> isize {
        let js = j_mat[row * 4].abs();
        let ju = j_mat[row * 4 + 1].abs();
        let jv = j_mat[row * 4 + 2].abs();
        ((7.6 * js + 2.9 * (ju + jv) + 2.0).ceil() as isize).clamp(5, max_pad)
    };
    let pad_i = calc_pad(0, 20);
    let pad_j = calc_pad(1, 20);
    let pad_k = calc_pad(2, 15);

    let ci0 = (vox_center[0].round() as isize - pad_i).clamp(0, cnx as isize - 1) as usize;
    let ci1 = (vox_center[0].round() as isize + pad_i + 1).clamp((ci0 + 1) as isize, cnx as isize) as usize;
    let cj0 = (vox_center[1].round() as isize - pad_j).clamp(0, cny as isize - 1) as usize;
    let cj1 = (vox_center[1].round() as isize + pad_j + 1).clamp((cj0 + 1) as isize, cny as isize) as usize;
    let ck0 = (vox_center[2].round() as isize - pad_k).clamp(0, cnz as isize - 1) as usize;
    let ck1 = (vox_center[2].round() as isize + pad_k + 1).clamp((ck0 + 1) as isize, cnz as isize) as usize;

    let bnx = ci1 - ci0;
    let bny = cj1 - cj0;
    let bnz = ck1 - ck0;
    let hnx = (bnx * 2).saturating_sub(1).max(1);
    let hny = (bny * 2).saturating_sub(1).max(1);
    let hnz = (bnz * 2).saturating_sub(1).max(1);
    let h_nyz = hny * hnz;
    let h_tot = hnx * h_nyz;

    // Precompute lead cylindrical coordinates `(S, R, cos TH, sin TH)` on the 2x supersampled native CT lattice
    let mut s_hi = vec![0.0f32; h_tot];
    let mut r_hi = vec![0.0f32; h_tot];
    let mut c1_hi = vec![0.0f32; h_tot];
    let mut s1_hi = vec![0.0f32; h_tot];
    let mut c2_hi = vec![0.0f32; h_tot];
    let mut s2_hi = vec![0.0f32; h_tot];

    for hi in 0..hnx {
        let di = (ci0 as f64 + 0.5 * hi as f64) - vox_center[0];
        for hj in 0..hny {
            let dj = (cj0 as f64 + 0.5 * hj as f64) - vox_center[1];
            let base = hi * h_nyz + hj * hnz;
            for hk in 0..hnz {
                let dk = (ck0 as f64 + 0.5 * hk as f64) - vox_center[2];
                let s = ref_s + j_inv[0] * di + j_inv[1] * dj + j_inv[2] * dk;
                let u_raw = j_inv[4] * di + j_inv[5] * dj + j_inv[6] * dk;
                let v_raw = j_inv[8] * di + j_inv[9] * dj + j_inv[10] * dk;
                let u = u_raw - eval_quad(&poly_u, s);
                let v = v_raw - eval_quad(&poly_v, s);
                let r = u.hypot(v);
                let idx = base + hk;
                s_hi[idx] = s as f32;
                r_hi[idx] = r as f32;
                if r > 1e-5 {
                    let ct = u / r;
                    let st = v / r;
                    c1_hi[idx] = ct as f32;
                    s1_hi[idx] = st as f32;
                    c2_hi[idx] = (ct * ct - st * st) as f32;
                    s2_hi[idx] = (2.0 * ct * st) as f32;
                }
            }
        }
    }

    // Extract native integer CT observations + lead coords on `[bnx, bny, bnz]`
    let b_nyz = bny * bnz;
    let b_tot = bnx * b_nyz;
    let mut obs_brick = vec![0.0f64; b_tot];
    let mut s_brick = vec![0.0f64; b_tot];
    let mut r_brick = vec![0.0f64; b_tot];
    for ix in 0..bnx {
        for iy in 0..bny {
            for iz in 0..bnz {
                let b_idx = ix * b_nyz + iy * bnz + iz;
                let h_idx = (ix * 2) * h_nyz + (iy * 2) * hnz + (iz * 2);
                obs_brick[b_idx] = get_ct_voxel_raw(ct_vol, ci0 + ix, cj0 + iy, ck0 + iz);
                s_brick[b_idx] = s_hi[h_idx] as f64;
                r_brick[b_idx] = r_hi[h_idx] as f64;
            }
        }
    }

    // 6. Self-Calibrate Scanner Anisotropic 3D PSF `(sigma_xy_mm, sigma_z_mm, halo_ratio)` directly on
    //    the patient's own omnidirectional Ring Contact C3 (or symmetric control shaft on continuous 12-bit phantoms)!
    let sp0_hi = 0.5 * ct_vol.spacing[0].abs().max(0.25);
    let sp1_hi = 0.5 * ct_vol.spacing[1].abs().max(0.25);
    let sp2_hi = 0.5 * ct_vol.spacing[2].abs().max(0.25);

    let mut cad_contacts = vec![0.0f32; h_tot];
    let mut cad_wire = vec![0.0f32; h_tot];
    for idx in 0..h_tot {
        let s = s_hi[idx];
        let r = r_hi[idx];
        if r <= 0.38 && s >= -1.0 && s <= 28.0 {
            cad_wire[idx] = 1.0;
        }
        if has_distinct_contacts {
            if s >= s_c0_bot as f32 && s <= s_c3_top as f32 && r <= 0.65 {
                cad_contacts[idx] = 1.0;
            }
        } else if s >= -0.5 && s <= 28.0 && r <= 0.65 {
            cad_contacts[idx] = 1.0;
        }
    }

    let cal_roi: Vec<usize> = (0..b_tot)
        .filter(|&i| {
            let s = s_brick[i];
            let r = r_brick[i];
            if has_distinct_contacts {
                s >= s_c3_top - 2.2 && s <= s_c3_top + 1.4 && r <= 2.2
            } else {
                s >= ref_s + 3.2 && s <= ref_s + 6.5 && r <= 2.3
            }
        })
        .collect();

    let mut best_sxy = (0.95 * s_xy).clamp(0.36, 0.90);
    let mut best_sz = (0.58 * s_z).clamp(0.38, 1.35);
    let mut best_halo = 0.65f64;

    if cal_roi.len() >= 18 {
        let mut best_r2 = -1.0f64;
        let y_mean = cal_roi.iter().map(|&i| obs_brick[i]).sum::<f64>() / cal_roi.len() as f64;
        let ss_tot: f64 = cal_roi
            .iter()
            .map(|&i| (obs_brick[i] - y_mean).powi(2))
            .sum::<f64>()
            .max(1.0);

        for &f_xy in &[0.82, 1.04] {
            let cand_sxy = (f_xy * s_xy).clamp(0.34, 0.95);
            for &f_z in &[0.52, 0.68] {
                let cand_sz = (f_z * s_z).clamp(0.34, 1.45);
                let c_core = blur_aniso_3d(
                    &cad_contacts,
                    hnx,
                    hny,
                    hnz,
                    cand_sxy / sp0_hi,
                    cand_sxy / sp1_hi,
                    cand_sz / sp2_hi,
                );
                let c_halo = blur_aniso_3d(
                    &cad_contacts,
                    hnx,
                    hny,
                    hnz,
                    (cand_sxy * 2.05) / sp0_hi,
                    (cand_sxy * 2.05) / sp1_hi,
                    (cand_sz * 1.55) / sp2_hi,
                );
                let w_core = blur_aniso_3d(
                    &cad_wire,
                    hnx,
                    hny,
                    hnz,
                    cand_sxy / sp0_hi,
                    cand_sxy / sp1_hi,
                    cand_sz / sp2_hi,
                );

                let mut ata = [[0.0f64; 4]; 4];
                let mut aty = [0.0f64; 4];
                let mut rows = Vec::with_capacity(cal_roi.len());
                for &bi in &cal_roi {
                    let ix = bi / b_nyz;
                    let rem = bi % b_nyz;
                    let iy = rem / bnz;
                    let iz = rem % bnz;
                    let hi = (ix * 2) * h_nyz + (iy * 2) * hnz + (iz * 2);
                    let row = [1.0, c_core[hi] as f64, c_halo[hi] as f64, w_core[hi] as f64];
                    rows.push((row, obs_brick[bi]));
                    for r in 0..4 {
                        aty[r] += row[r] * obs_brick[bi];
                        for c in 0..4 {
                            ata[r][c] += row[r] * row[c];
                        }
                    }
                }
                let beta = solve_normal_eq::<4>(&ata, &aty, 1e-4);
                let mut rss = 0.0;
                for &(row, y) in &rows {
                    let mut pred =
                        beta[0] + beta[1] * row[1] + beta[2].max(0.0) * row[2] + beta[3] * row[3];
                    if is_clipped_12bit {
                        pred = pred.min(clip_hu);
                    }
                    rss += (y - pred).powi(2);
                }
                let r2 = 1.0 - rss / ss_tot;
                if r2 > best_r2 {
                    best_r2 = r2;
                    best_sxy = cand_sxy;
                    best_sz = cand_sz;
                    if beta[1] > 10.0 {
                        best_halo = (beta[2] / beta[1]).clamp(0.10, 1.25);
                    }
                }
            }
        }
    }

    // Helper closure: apply calibrated 2-component anisotropic 3D gantry PSF and downsample 2x to native CT brick
    let apply_psf_brick = |hi_field: &[f32]| -> Vec<f64> {
        let g1 = blur_aniso_3d(
            hi_field,
            hnx,
            hny,
            hnz,
            best_sxy / sp0_hi,
            best_sxy / sp1_hi,
            best_sz / sp2_hi,
        );
        let g2 = blur_aniso_3d(
            hi_field,
            hnx,
            hny,
            hnz,
            (best_sxy * 2.05) / sp0_hi,
            (best_sxy * 2.05) / sp1_hi,
            (best_sz * 1.55) / sp2_hi,
        );
        let mut out = vec![0.0f64; b_tot];
        let hr = best_halo;
        for ix in 0..bnx {
            for iy in 0..bny {
                for iz in 0..bnz {
                    let b_idx = ix * b_nyz + iy * bnz + iz;
                    let h_idx = (ix * 2) * h_nyz + (iy * 2) * hnz + (iz * 2);
                    out[b_idx] = g1[h_idx] as f64 + hr * (g2[h_idx] as f64);
                }
            }
        }
        out
    };

    let b_contacts_psf = apply_psf_brick(&cad_contacts);
    let b_wire_psf = apply_psf_brick(&cad_wire);

    // 7. Evaluate 3D Gantry Forward-CT Marker Model (Single C/B-Marker vs Dual SenSight Marker)
    struct ForwardFit3D {
        is_dual: bool,
        center_s: f64,
        best_phi_deg: f64,
        r2_best: f64,
        log_lik_360: [f64; 360],
        snr_gamma: f64,
        sym_pred_brick: Vec<f64>,
        /// Angle between the rotations the two SenSight markers give when each is fitted freely.
        marker_disagreement_deg: f64,
    }

    let evaluate_3d_marker_arch = |is_dual: bool, s_mid: f64| -> ForwardFit3D {
        let mut sym_d_hi = vec![0.0f32; h_tot];
        let mut sym_p_hi = vec![0.0f32; h_tot];
        let mut dc1_hi = vec![0.0f32; h_tot];
        let mut ds1_hi = vec![0.0f32; h_tot];
        let mut pc1_hi = vec![0.0f32; h_tot];
        let mut ps1_hi = vec![0.0f32; h_tot];
        let mut q2c_hi = vec![0.0f32; h_tot];
        let mut q2s_hi = vec![0.0f32; h_tot];

        for idx in 0..h_tot {
            let s = s_hi[idx] as f64;
            let r = r_hi[idx] as f64;
            if r >= 0.45 && r <= 2.40 {
                q2c_hi[idx] = c2_hi[idx];
                q2s_hi[idx] = s2_hi[idx];
            }
            if is_dual {
                // Medtronic SenSight B33005: Distal 1b [s_mid - 2.25 .. s_mid - 0.20] @ phi + 120 deg,
                //                            Proximal 1a [s_mid + 0.20 .. s_mid + 2.25] @ phi
                if s >= s_mid - 2.25 && s <= s_mid - 0.20 {
                    if r <= 0.68 {
                        sym_d_hi[idx] = 1.0;
                    }
                    if r >= 0.28 && r <= 0.74 {
                        dc1_hi[idx] = c1_hi[idx];
                        ds1_hi[idx] = s1_hi[idx];
                    }
                } else if s >= s_mid + 0.20 && s <= s_mid + 2.25 {
                    if r <= 0.68 {
                        sym_p_hi[idx] = 1.0;
                    }
                    if r >= 0.28 && r <= 0.74 {
                        pc1_hi[idx] = c1_hi[idx];
                        ps1_hi[idx] = s1_hi[idx];
                    }
                }
            } else {
                // Boston Cartesia / Abbott Infinity: Single 2.9 mm C/B-Marker [s_mid - 1.45 .. s_mid + 1.45] @ phi
                if (s - s_mid).abs() <= 1.45 {
                    if r <= 0.68 {
                        sym_p_hi[idx] = 1.0;
                    }
                    if r >= 0.28 && r <= 0.76 {
                        pc1_hi[idx] = c1_hi[idx];
                        ps1_hi[idx] = s1_hi[idx];
                    }
                }
            }
        }

        let b_psym = apply_psf_brick(&sym_p_hi);
        let b_dsym = if is_dual {
            apply_psf_brick(&sym_d_hi)
        } else {
            vec![0.0f64; b_tot]
        };
        let pc1 = apply_psf_brick(&pc1_hi);
        let ps1 = apply_psf_brick(&ps1_hi);
        let q2c = apply_psf_brick(&q2c_hi);
        let q2s = apply_psf_brick(&q2s_hi);
        let (dc1, ds1) = if is_dual {
            (apply_psf_brick(&dc1_hi), apply_psf_brick(&ds1_hi))
        } else {
            (vec![0.0f64; b_tot], vec![0.0f64; b_tot])
        };

        let half_len = if is_dual { 2.65 } else { 1.95 };
        let r_max = 1.95;
        let roi_idx: Vec<usize> = (0..b_tot)
            .filter(|&i| {
                let ds = (s_brick[i] - s_mid).abs();
                let r = r_brick[i];
                ds <= half_len && r >= 0.15 && r <= r_max
            })
            .collect();

        if roi_idx.len() < 12 {
            return ForwardFit3D {
                is_dual,
                center_s: s_mid,
                best_phi_deg: 0.0,
                r2_best: 0.0,
                log_lik_360: [0.0; 360],
                snr_gamma: 0.0,
                sym_pred_brick: vec![0.0; b_tot],
                marker_disagreement_deg: if is_dual { 180.0 } else { 0.0 },
            };
        }

        // Fit 7-column 3D null model:
        //   [1, Contacts3D, Wire3D, MarkerProxSym3D, MarkerDistSym3D, ObliqueQuadCos2, ObliqueQuadSin2]
        // Captures 100% of background, Contact-3 D*tan(theta) cross-talk, oblique z_CT edge tilt-shear,
        // AND 1/cos(theta_CT) elliptical gantry m=2 streak!
        let mut ata0 = [[0.0f64; 7]; 7];
        let mut aty0 = [0.0f64; 7];
        let mut y_mean = 0.0;
        for &bi in &roi_idx {
            let y = obs_brick[bi];
            y_mean += y;
            let row = [
                1.0,
                b_contacts_psf[bi],
                b_wire_psf[bi],
                b_psym[bi],
                if is_dual { b_dsym[bi] } else { 0.0 },
                q2c[bi],
                q2s[bi],
            ];
            for r in 0..7 {
                aty0[r] += row[r] * y;
                for c in 0..7 {
                    ata0[r][c] += row[r] * row[c];
                }
            }
        }
        y_mean /= roi_idx.len() as f64;
        let ss_tot: f64 = roi_idx
            .iter()
            .map(|&i| (obs_brick[i] - y_mean).powi(2))
            .sum::<f64>()
            .max(1.0);
        let b_null = solve_normal_eq::<7>(&ata0, &aty0, 1e-3);

        let mut sym_pred_brick = vec![0.0f64; b_tot];
        for i in 0..b_tot {
            // Keep purely m=0 symmetric prediction in sym_pred_brick for slice profile tilt-subtraction,
            // and add m=2 oblique quadrupole nuisance on the ROI below.
            sym_pred_brick[i] = b_null[0]
                + b_null[1] * b_contacts_psf[i]
                + b_null[2] * b_wire_psf[i]
                + b_null[3].max(0.0) * b_psym[i]
                + b_null[4].max(0.0) * b_dsym[i];
        }

        // Frisch-Waugh-Lovell orthogonalization of marker basis columns `[pc1, ps1, dc1, ds1]` against `Anull`
        // Eliminates anisotropic PSF norm bias (`||pc1|| != ||ps1||`) at steep theta_CT!
        let n_roi = roi_idx.len();
        let project_out_null = |col_brick: &[f64]| -> Vec<f64> {
            let mut atc = [0.0f64; 7];
            for &bi in &roi_idx {
                let v = col_brick[bi];
                let row = [
                    1.0,
                    b_contacts_psf[bi],
                    b_wire_psf[bi],
                    b_psym[bi],
                    if is_dual { b_dsym[bi] } else { 0.0 },
                    q2c[bi],
                    q2s[bi],
                ];
                for r in 0..7 {
                    atc[r] += row[r] * v;
                }
            }
            let gamma = solve_normal_eq::<7>(&ata0, &atc, 1e-3);
            let mut out = Vec::with_capacity(n_roi);
            for &bi in &roi_idx {
                let row = [
                    1.0,
                    b_contacts_psf[bi],
                    b_wire_psf[bi],
                    b_psym[bi],
                    if is_dual { b_dsym[bi] } else { 0.0 },
                    q2c[bi],
                    q2s[bi],
                ];
                let proj = gamma[0] * row[0]
                    + gamma[1] * row[1]
                    + gamma[2] * row[2]
                    + gamma[3] * row[3]
                    + gamma[4] * row[4]
                    + gamma[5] * row[5]
                    + gamma[6] * row[6];
                out.push(col_brick[bi] - proj);
            }
            out
        };

        let pc1_perp = project_out_null(&pc1);
        let ps1_perp = project_out_null(&ps1);
        let dc1_perp = if is_dual { project_out_null(&dc1) } else { vec![0.0; n_roi] };
        let ds1_perp = if is_dual { project_out_null(&ds1) } else { vec![0.0; n_roi] };

        let mut y_resid0 = Vec::with_capacity(n_roi);
        let mut null_full_roi = Vec::with_capacity(n_roi);
        let mut rss_null = 0.0;
        for &bi in &roi_idx {
            let nf = sym_pred_brick[bi] + b_null[5] * q2c[bi] + b_null[6] * q2s[bi];
            null_full_roi.push(nf);
            let yp = if !is_clipped_12bit { nf } else { nf.min(clip_hu) };
            let r0 = obs_brick[bi] - yp;
            y_resid0.push(r0);
            rss_null += r0 * r0;
        }

        // The two markers are two readings of the same rotation, so their disagreement measures the error directly.
        // Both dipoles are fitted together, next to the symmetric model: on a tilted lead the blur across slices shifts
        // the two markers in opposite directions, which reading them slice by slice mistakes for a disagreement.
        let marker_disagreement_deg = if is_dual {
            let mut ata = [[0.0f64; 4]; 4];
            let mut aty = [0.0f64; 4];
            for (k, &bi) in roi_idx.iter().enumerate() {
                if is_clipped_12bit && obs_brick[bi] >= clip_hu - 40.0 {
                    continue; // saturated: says nothing about direction
                }
                let row = [pc1_perp[k], ps1_perp[k], dc1_perp[k], ds1_perp[k]];
                for r in 0..4 {
                    aty[r] += row[r] * y_resid0[k];
                    for c in 0..4 {
                        ata[r][c] += row[r] * row[c];
                    }
                }
            }
            let b = solve_normal_eq::<4>(&ata, &aty, 1e-6);
            let (prox, dist) = (b[1].atan2(b[0]).to_degrees(), b[3].atan2(b[2]).to_degrees());
            wrap_deg_180(prox - (dist - 120.0)).abs()
        } else {
            0.0
        };

        // Evaluate 360 angles (1 deg grid) against 3D Gantry Forward-CT synthesis
        let mut rss_phi = [rss_null; 360];
        for deg in 0..360 {
            let ph = (deg as f64 - 180.0).to_radians();
            let (sph, cph) = ph.sin_cos();
            let pd = ph + (120.0f64).to_radians();
            let (spd, cpd) = pd.sin_cos();

            if !is_clipped_12bit {
                let mut m_dot_y = 0.0;
                let mut m_dot_m = 0.0;
                for k in 0..n_roi {
                    let mut m_val = cph * pc1_perp[k] + sph * ps1_perp[k];
                    if is_dual {
                        m_val += 0.72 * (cpd * dc1_perp[k] + spd * ds1_perp[k]);
                    }
                    m_dot_y += m_val * y_resid0[k];
                    m_dot_m += m_val * m_val;
                }
                if m_dot_y > 0.0 && m_dot_m > 1e-8 {
                    let amp = m_dot_y / m_dot_m;
                    rss_phi[deg] = (rss_null - amp * m_dot_y).max(1.0);
                }
            } else {
                // 12-bit Clipped-HU nonlinear forward saturation operator `min(null_full + amp * M(phi), clip_hu)`
                let mut num = 0.0;
                let mut den = 0.0;
                for (k, &bi) in roi_idx.iter().enumerate() {
                    if obs_brick[bi] < clip_hu - 40.0 || null_full_roi[k] < clip_hu - 40.0 {
                        let mut m_val = cph * pc1[bi] + sph * ps1[bi];
                        if is_dual {
                            m_val += 0.72 * (cpd * dc1[bi] + spd * ds1[bi]);
                        }
                        num += m_val * (obs_brick[bi] - null_full_roi[k].min(clip_hu));
                        den += m_val * m_val;
                    }
                }
                if num > 0.0 && den > 1e-8 {
                    let amp = (num / den) * 1.15;
                    let mut rss = 0.0;
                    for (k, &bi) in roi_idx.iter().enumerate() {
                        let mut m_val = cph * pc1[bi] + sph * ps1[bi];
                        if is_dual {
                            m_val += 0.72 * (cpd * dc1[bi] + spd * ds1[bi]);
                        }
                        let yp = (null_full_roi[k] + amp * m_val).min(clip_hu);
                        rss += (obs_brick[bi] - yp).powi(2);
                    }
                    rss_phi[deg] = rss.min(rss_null);
                }
            }
        }

        let mut best_idx = 0usize;
        let mut min_rss = rss_phi[0];
        for i in 1..360 {
            if rss_phi[i] < min_rss {
                min_rss = rss_phi[i];
                best_idx = i;
            }
        }
        // Parabolic sub-degree refinement
        let r_prev = rss_phi[(best_idx + 359) % 360];
        let r_curr = rss_phi[best_idx];
        let r_next = rss_phi[(best_idx + 1) % 360];
        let denom = r_prev - 2.0 * r_curr + r_next;
        let sub = if denom > 1e-8 {
            (0.5 * (r_prev - r_next) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let best_phi_deg = wrap_deg_180((best_idx as f64 - 180.0) + sub);

        let corr_vox = (2.1 * best_sxy / s_xy).powi(2) * (1.8 * best_sz / s_z);
        let n_eff = (roi_idx.len() as f64 / corr_vox.clamp(1.8, 8.0)).max(8.0);
        let dof = (n_eff - 5.0).max(4.0);
        let sigma2 = min_rss / dof;
        let f_stat = ((rss_null - min_rss).max(0.0)) / sigma2.max(1.0);
        let mut log_lik_360 = [0.0f64; 360];
        for i in 0..360 {
            log_lik_360[i] = -0.5 * (rss_phi[i] - min_rss) / sigma2.max(1.0);
        }
        let r2_best = (1.0 - min_rss / ss_tot).clamp(0.0, 0.999);

        ForwardFit3D {
            is_dual,
            center_s: s_mid,
            best_phi_deg,
            r2_best,
            log_lik_360,
            snr_gamma: f_stat.sqrt(),
            sym_pred_brick,
            marker_disagreement_deg,
        }
    };

    // Fit candidate architecture(s) with fine axial refinement maximizing true 3D data log-likelihood (R^2_best),
    // never rewarding misalignment-induced null-model tilt-shear inflation!
    let fit_best_shift = |is_dual: bool, s_nom: f64| -> ForwardFit3D {
        if lock_marker_dist {
            return evaluate_3d_marker_arch(is_dual, s_nom);
        }
        let mut best: Option<ForwardFit3D> = None;
        // Without distinct contacts the marker position comes from the tip alone, so look a little further
        let shifts: &[f64] = if is_dual && !has_distinct_contacts {
            &[-0.9, -0.45, 0.0, 0.45, 0.9]
        } else {
            &[-0.45, 0.0, 0.45]
        };
        for &ds in shifts {
            let cand = evaluate_3d_marker_arch(is_dual, s_nom + ds);
            let score = cand.r2_best + 0.0015 * cand.snr_gamma.min(12.0);
            if best.as_ref().map_or(true, |b| {
                let b_score = b.r2_best + 0.0015 * b.snr_gamma.min(12.0);
                score > b_score
            }) {
                best = Some(cand);
            }
        }
        best.unwrap()
    };

    // One marker or two? The band of bright metal above the contacts is the strongest evidence: about 3 mm long for
    // a single C-/B-marker, about 5 mm for the two stacked SenSight markers. Fit quality barely separates the two
    // layouts (R^2 differs by under 0.02 either way, and flips when the tip moves by 0.3 mm), so it only nudges the
    // decision. When the layouts would give different rotations, the doubt is carried into the confidence below.
    let mut layout_prob = 1.0f64;
    let mut layout_gap_deg = 0.0f64;
    let chosen_3d = if lead_type_id == 2 {
        fit_best_shift(true, dual_center_s)
    } else if eval_dual {
        let f_dual = fit_best_shift(true, dual_center_s);
        let f_sing = fit_best_shift(false, single_center_s);
        let model_prior = if lead_type_id == 1 { -1.0 } else { 0.0 };
        let log_odds = (envelope_span_mm - 4.0) / 0.15
            + 100.0 * (f_dual.r2_best - f_sing.r2_best).clamp(-0.03, 0.03)
            + model_prior;
        let p_dual = 1.0 / (1.0 + (-log_odds).exp());
        layout_gap_deg = wrap_deg_180(f_dual.best_phi_deg - f_sing.best_phi_deg).abs();
        layout_prob = p_dual.max(1.0 - p_dual);
        if p_dual >= 0.5 { f_dual } else { f_sing }
    } else {
        fit_best_shift(false, single_center_s)
    };

    let best_dist = chosen_3d.center_s;
    let is_dual_marker = chosen_3d.is_dual;

    // 8. Empirical Control-Shaft Tilt-Subtracted Near-Field Dipole & Far-Field Gantry Streak Analysis
    //    Measures true empirical noise floor `sigma_ctrl` directly on the patient's own symmetric lead shaft
    //    at the exact same theta_CT and gantry streak environment!
    let sample_sym_brick_world = |wx: f64, wy: f64, wz: f64| -> f64 {
        let vf = map_mni_to_ct_voxel(ct_vol, mni_to_ct, warp_field, nudge, wx, wy, wz);
        let fx = vf[0] - ci0 as f64;
        let fy = vf[1] - cj0 as f64;
        let fz = vf[2] - ck0 as f64;
        if fx < 0.0 || fy < 0.0 || fz < 0.0 {
            return 0.0;
        }
        let x0 = fx as usize;
        let y0 = fy as usize;
        let z0 = fz as usize;
        if x0 + 1 >= bnx || y0 + 1 >= bny || z0 + 1 >= bnz {
            return 0.0;
        }
        let tx = fx - x0 as f64;
        let ty = fy - y0 as f64;
        let tz = fz - z0 as f64;
        let g = |x: usize, y: usize, z: usize| chosen_3d.sym_pred_brick[x * b_nyz + y * bnz + z];
        let c00 = g(x0, y0, z0) * (1.0 - tx) + g(x0 + 1, y0, z0) * tx;
        let c10 = g(x0, y0 + 1, z0) * (1.0 - tx) + g(x0 + 1, y0 + 1, z0) * tx;
        let c01 = g(x0, y0, z0 + 1) * (1.0 - tx) + g(x0 + 1, y0, z0 + 1) * tx;
        let c11 = g(x0, y0 + 1, z0 + 1) * (1.0 - tx) + g(x0 + 1, y0 + 1, z0 + 1) * tx;
        (c00 * (1.0 - ty) + c10 * ty) * (1.0 - tz) + (c01 * (1.0 - ty) + c11 * ty) * tz
    };

    let n_bins = 72usize;
    // Helper: sample near-field (tilt-shear corrected!) and far-field streak profiles at axial position `s_pos`
    let sample_corrected_profiles = |s_pos: f64| -> ([f64; 72], [f64; 72]) {
        let cu = eval_quad(&poly_u, s_pos);
        let cv = eval_quad(&poly_v, s_pos);
        let cx = tip[0] + dir[0] * s_pos + cu * u0[0] + cv * v0[0];
        let cy = tip[1] + dir[1] * s_pos + cu * u0[1] + cv * v0[1];
        let cz = tip[2] + dir[2] * s_pos + cu * u0[2] + cv * v0[2];

        let near_radii: &[f64] = if is_extended_hu {
            &[0.45, 0.72, 1.00, 1.32]
        } else {
            &[1.15, 1.50, 1.85, 2.20]
        };
        let far_radii: &[f64] = &[2.35, 2.85, 3.45, 4.15, 4.85];

        let mut p_obs_near = [0.0f64; 72];
        let mut p_sym_near = [0.0f64; 72];
        let mut p_far = [0.0f64; 72];

        for b in 0..n_bins {
            let th = (b as f64 / n_bins as f64) * std::f64::consts::TAU;
            let (sv, su) = th.sin_cos();
            let rx = su * u0[0] + sv * v0[0];
            let ry = su * u0[1] + sv * v0[1];
            let rz = su * u0[2] + sv * v0[2];

            let mut no = 0.0;
            let mut ns = 0.0;
            for &rv in near_radii {
                let wx = cx + rv * rx;
                let wy = cy + rv * ry;
                let wz = cz + rv * rz;
                no += sample_mni_ct(ct_vol, mni_to_ct, warp_field, nudge, wx, wy, wz);
                let sp = sample_sym_brick_world(wx, wy, wz);
                ns += if is_extended_hu { sp } else { sp.min(clip_hu) };
            }
            p_obs_near[b] = no / near_radii.len() as f64;
            p_sym_near[b] = ns / near_radii.len() as f64;

            let mut fo = 0.0;
            for &rv in far_radii {
                fo += sample_mni_ct(
                    ct_vol,
                    mni_to_ct,
                    warp_field,
                    nudge,
                    cx + rv * rx,
                    cy + rv * ry,
                    cz + rv * rz,
                );
            }
            p_far[b] = fo / far_radii.len() as f64;
        }

        // Subtract scaled 3D symmetric tilt-shear template from near-field profile
        let mean_obs: f64 = p_obs_near.iter().sum::<f64>() / n_bins as f64;
        let mean_sym: f64 = p_sym_near.iter().sum::<f64>() / n_bins as f64;
        let scale = if mean_sym.abs() > 80.0 {
            (mean_obs / mean_sym).clamp(0.25, 2.5)
        } else {
            0.0
        };
        let mut p_near_corr = [0.0f64; 72];
        for b in 0..n_bins {
            p_near_corr[b] = p_obs_near[b] - scale * p_sym_near[b];
        }
        huber_clip_profile(&mut p_far);
        (p_near_corr, p_far)
    };

    // Sample empirical control shaft profiles strictly proximal/distal to the marker envelope (never inside C-marker!)
    let ctrl_prox_start = if is_dual_marker {
        best_dist + 3.6
    } else {
        best_dist + 2.9
    };
    let ctrl_slices: Vec<f64> = if has_distinct_contacts {
        vec![
            ctrl_prox_start,
            ctrl_prox_start + 0.9,
            ctrl_prox_start + 1.8,
            ctrl_prox_start + 2.7,
        ]
    } else {
        vec![
            (best_dist - 4.6).max(1.2),
            (best_dist - 3.6).max(1.8),
            ctrl_prox_start + 0.6,
            ctrl_prox_start + 1.6,
            ctrl_prox_start + 2.6,
        ]
    };

    let mut ctrl_far_mean = [0.0f64; 72];
    let mut ctrl_near_dipoles = Vec::new();
    let mut ctrl_far_dipoles = Vec::new();
    let mut ctrl_near_list = Vec::new();
    let mut ctrl_far_list = Vec::new();

    for &cs in &ctrl_slices {
        let (pn, pf) = sample_corrected_profiles(cs);
        for b in 0..n_bins {
            ctrl_far_mean[b] += pf[b] / ctrl_slices.len() as f64;
        }
        ctrl_near_list.push(pn);
        ctrl_far_list.push(pf);
    }

    let extract_m1 = |prof: &[f64; 72]| -> (f64, f64) {
        let mut cu = 0.0;
        let mut cv = 0.0;
        for b in 0..n_bins {
            let th = (b as f64 / n_bins as f64) * std::f64::consts::TAU;
            cu += prof[b] * th.cos();
            cv += prof[b] * th.sin();
        }
        (cu * (2.0 / n_bins as f64), cv * (2.0 / n_bins as f64))
    };

    for i in 0..ctrl_near_list.len() {
        ctrl_near_dipoles.push(extract_m1(&ctrl_near_list[i]));
        let mut pf_diff = [0.0f64; 72];
        for b in 0..n_bins {
            pf_diff[b] = ctrl_far_list[i][b] - ctrl_far_mean[b];
        }
        ctrl_far_dipoles.push(extract_m1(&pf_diff));
    }

    // 1D component noise standard deviation on control shaft (floor at realistic CT noise so synthetic zero-noise phantoms stay bounded)
    let noise_floor_near = if is_extended_hu { 65.0 } else { 22.0 };
    let sig_near_1d = (0.5
        * ctrl_near_dipoles
            .iter()
            .map(|&(u, v)| u * u + v * v)
            .sum::<f64>()
        / ctrl_near_dipoles.len().max(1) as f64)
        .sqrt()
        .max(noise_floor_near);
    let sig_far_1d = (0.5
        * ctrl_far_dipoles
            .iter()
            .map(|&(u, v)| u * u + v * v)
            .sum::<f64>()
        / ctrl_far_dipoles.len().max(1) as f64)
        .sqrt()
        .max(18.0);

    // Sample marker near-field & empirical-ring-subtracted far-field streak profiles
    let mut z_near_u = 0.0;
    let mut z_near_v = 0.0;
    let mut z_far_u = 0.0;
    let mut z_far_v = 0.0;
    let mut far_streak_agg = [0.0f64; 72];
    let mut radar_prof = [0.0f64; 72];

    let mut marker_disagreement_deg = chosen_3d.marker_disagreement_deg;
    if is_dual_marker {
        // Proximal 1a (0 deg) + Distal 1b (+120 deg -> unrotate by -120 deg!)
        let rot_m120 = (-120.0f64).to_radians();
        let (sm, cm) = rot_m120.sin_cos();

        let mut pu = 0.0;
        let mut pv = 0.0;
        let mut pfu = 0.0;
        let mut pfv = 0.0;
        for &ds in &[0.65, 1.25, 1.85] {
            let (pn, pf) = sample_corrected_profiles(best_dist + ds);
            let mut pfd = [0.0f64; 72];
            for b in 0..n_bins {
                pfd[b] = pf[b] - ctrl_far_mean[b];
                far_streak_agg[b] += 0.58 * pfd[b] / 3.0;
                radar_prof[b] += pn[b] / 6.0;
            }
            let (nu, nv) = extract_m1(&pn);
            let (fu, fv) = extract_m1(&pfd);
            pu += nu / 3.0;
            pv += nv / 3.0;
            pfu += fu / 3.0;
            pfv += fv / 3.0;
        }

        let mut du = 0.0;
        let mut dv = 0.0;
        let mut dfu = 0.0;
        let mut dfv = 0.0;
        for &ds in &[-1.85, -1.25, -0.65] {
            let (pn, pf) = sample_corrected_profiles(best_dist + ds);
            let mut pfd = [0.0f64; 72];
            for b in 0..n_bins {
                pfd[b] = pf[b] - ctrl_far_mean[b];
            }
            for b in 0..n_bins {
                let b_rot = (b + 24) % n_bins;
                far_streak_agg[b] += 0.42 * pfd[b_rot] / 3.0;
                radar_prof[b] += pn[b_rot] / 6.0;
            }
            let (nu, nv) = extract_m1(&pn);
            let (fu, fv) = extract_m1(&pfd);
            du += nu / 3.0;
            dv += nv / 3.0;
            dfu += fu / 3.0;
            dfv += fv / 3.0;
        }
        // Coherently add Proximal (1a) + unrotated Distal (1b * exp(-i*120 deg))
        z_near_u = 0.58 * pu + 0.42 * (du * cm - dv * sm);
        z_near_v = 0.58 * pv + 0.42 * (du * sm + dv * cm);
        z_far_u = 0.58 * pfu + 0.42 * (dfu * cm - dfv * sm);
        z_far_v = 0.58 * pfv + 0.42 * (dfu * sm + dfv * cm);
    } else {
        let weights = [(-0.75, 0.20), (-0.25, 0.30), (0.25, 0.30), (0.75, 0.20)];
        for &(ds, w) in &weights {
            let (pn, pf) = sample_corrected_profiles(best_dist + ds);
            let mut pfd = [0.0f64; 72];
            for b in 0..n_bins {
                pfd[b] = pf[b] - ctrl_far_mean[b];
                far_streak_agg[b] += w * pfd[b];
                radar_prof[b] += w * (0.65 * pn[b] + 0.35 * pfd[b]);
            }
            let (nu, nv) = extract_m1(&pn);
            let (fu, fv) = extract_m1(&pfd);
            z_near_u += w * nu;
            z_near_v += w * nv;
            z_far_u += w * fu;
            z_far_v += w * fv;
        }
    }

    // Sub-degree m=1 + m=2 C-marker Radon streak template peak (`0.76*cos(d) + 0.24*cos(2d)`) on empirical-ring-subtracted far-field!
    let mut far_scores = [0.0f64; 360];
    let mut best_far_idx = 0usize;
    for deg in 0..360 {
        let phi = (deg as f64 - 180.0).to_radians();
        let mut dot = 0.0;
        for b in 0..n_bins {
            let th = (b as f64 / n_bins as f64) * std::f64::consts::TAU;
            let d = th - phi;
            dot += far_streak_agg[b] * (0.76 * d.cos() + 0.24 * (2.0 * d).cos());
        }
        far_scores[deg] = dot * (2.0 / n_bins as f64);
        if far_scores[deg] > far_scores[best_far_idx] {
            best_far_idx = deg;
        }
    }
    let fs_prev = far_scores[(best_far_idx + 359) % 360];
    let fs_curr = far_scores[best_far_idx];
    let fs_next = far_scores[(best_far_idx + 1) % 360];
    let fs_den = fs_prev - 2.0 * fs_curr + fs_next;
    let fs_sub = if fs_den.abs() > 1e-8 {
        (0.5 * (fs_prev - fs_next) / fs_den).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let far_template_deg = wrap_deg_180((best_far_idx as f64 - 180.0) + fs_sub);

    let gamma_near = z_near_u.hypot(z_near_v) / sig_near_1d;
    let gamma_far = z_far_u.hypot(z_far_v).max(fs_curr * 0.92) / sig_far_1d;
    let com_angle_deg = wrap_deg_180(z_near_v.atan2(z_near_u).to_degrees());
    let diode_angle_deg = if gamma_far > 0.5 {
        far_template_deg
    } else {
        com_angle_deg
    };

    // 9. Multi-Level Directional Contact Trifoil (`Seg[1,2] - Ring[0,3]`, m=3) Decoding
    let mut trifoil_snr = 0.0f64;
    let mut trifoil_phase_rad = 0.0f64; // phase of 3*phi
    if has_distinct_contacts && beyond_mm == 0.0 {
        let c_span = (s_c3_top - s_c0_bot).clamp(5.5, 9.5);
        let pitch = (c_span - 1.5) / 3.0; // ~2.0 mm for 0.5 mm spacing, ~3.0 mm for 1.5 mm spacing
        let s_lvl = [
            s_c0_bot + 0.75,
            s_c0_bot + 0.75 + pitch,
            s_c0_bot + 0.75 + 2.0 * pitch,
            s_c0_bot + 0.75 + 3.0 * pitch,
        ];

        let measure_norm_m3 = |s_c: f64| -> (f64, f64) {
            let mut m3c = 0.0;
            let mut m3s = 0.0;
            let mut m0 = 0.0;
            for &ds in &[-0.22, 0.0, 0.22] {
                let s_here = s_c + ds;
                let (cu, cv) = measure_transverse_com(s_here)
                    .unwrap_or((eval_quad(&poly_u, s_here), eval_quad(&poly_v, s_here)));
                let cx = tip[0] + dir[0] * s_here + cu * u0[0] + cv * v0[0];
                let cy = tip[1] + dir[1] * s_here + cu * u0[1] + cv * v0[1];
                let cz = tip[2] + dir[2] * s_here + cu * u0[2] + cv * v0[2];
                for b in 0..90 {
                    let th = (b as f64 / 90.0) * std::f64::consts::TAU;
                    let (sv, su) = th.sin_cos();
                    let rx = su * u0[0] + sv * v0[0];
                    let ry = su * u0[1] + sv * v0[1];
                    let rz = su * u0[2] + sv * v0[2];
                    let mut h = 0.0;
                    for &rv in &[0.48, 0.72, 0.96] {
                        h += sample_mni_ct(
                            ct_vol,
                            mni_to_ct,
                            warp_field,
                            nudge,
                            cx + rv * rx,
                            cy + rv * ry,
                            cz + rv * rz,
                        ) / 3.0;
                    }
                    m0 += h;
                    m3c += h * (3.0 * th).cos();
                    m3s += h * (3.0 * th).sin();
                }
            }
            let mean0 = (m0 / 270.0).max(500.0);
            ((m3c / 135.0) / mean0, (m3s / 135.0) / mean0)
        };

        let r0 = measure_norm_m3(s_lvl[0]);
        let g1 = measure_norm_m3(s_lvl[1]);
        let g2 = measure_norm_m3(s_lvl[2]);
        let r3 = measure_norm_m3(s_lvl[3]);

        // Empirical Ring-Subtracted Trifoil Phasor: 0.5*(Seg1 + Seg2) - 0.5*(Ring0 + Ring3)
        let diff_c = 0.5 * (g1.0 + g2.0) - 0.5 * (r0.0 + r3.0);
        let diff_s = 0.5 * (g1.1 + g2.1) - 0.5 * (r0.1 + r3.1);
        let diff_mag = diff_c.hypot(diff_s);

        // Empirical noise variance from inter-ring `(r0 - r3)` and inter-segment `(g1 - g2)` discrepancy
        let var_emp = 0.25
            * ((g1.0 - g2.0).powi(2)
                + (g1.1 - g2.1).powi(2)
                + (r0.0 - r3.0).powi(2)
                + (r0.1 - r3.1).powi(2));
        let sig_m3 = (0.5 * var_emp).sqrt().max(0.008);
        trifoil_snr = (diff_mag / sig_m3).min(4.5);
        trifoil_phase_rad = diff_s.atan2(diff_c);
    }

    // 10. Precision-Weighted Joint Multi-Cue Bayesian Posterior & Honest Calibration
    //     Combine:
    //       (a) 3D Gantry Forward-CT Voxel Likelihood (normalized so peak Fisher curvature matches empirical control-shaft SNR!)
    //       (b) Empirical-Ring-Subtracted Near-Field & Far-Field Gantry Streak Projected-Normal Likelihood
    //       (c) Ring-Subtracted Directional Contact Trifoil (m=3) Log-Likelihood
    // Integrate empirical near-field + 3D forward-CT SNR (avoiding double-counting correlated near-field data!)
    // Shannon-Nyquist core sampling factor: a 0.65 mm radius lead requires `s_xy <= 0.65 mm` to Nyquist-resolve
    // sub-millimetre core dipole phase without single-pixel lattice aliasing; coarse `s_xy >= 0.85 mm` 12-bit grids
    // automatically rely on the Nyquist-resolved far-field Radon streak ring (`r = 2.35..4.85 mm`)!
    let nyquist_core_w = if is_extended_hu {
        1.0
    } else {
        (0.65 / s_xy).clamp(0.22, 1.0).powi(3)
    };
    let gamma_near_joint = nyquist_core_w
        * if is_extended_hu {
            (0.55 * gamma_near + 0.45 * chosen_3d.snr_gamma).min(gamma_near * 1.25 + 0.5)
        } else {
            (0.45 * gamma_near + 0.55 * chosen_3d.snr_gamma).min(gamma_near * 1.35 + 0.8)
        };

    // Combine near-field dipole vector (anchored to 3D forward-CT peak direction to remove slice-sampling bias!)
    // and independent far-field gantry streak vector via inverse-variance precision weighting:
    let phi_3d_rad = chosen_3d.best_phi_deg.to_radians();
    let near_u_3d = gamma_near_joint * phi_3d_rad.cos();
    let near_v_3d = gamma_near_joint * phi_3d_rad.sin();

    // Far-field streak gets modest weight on fine-pixel extended-HU scans, and higher precision weight on
    // 12-bit or coarse in-plane (`s_xy >= 0.75 mm`) scans where sub-millimetre core is sub-pixel!
    let w_far = if is_extended_hu {
        0.35
    } else {
        (0.85 * (s_xy / 0.55).powf(1.35)).clamp(0.75, 2.10)
    };
    let far_rad = diode_angle_deg.to_radians();
    let comb_stat_u = near_u_3d + w_far * gamma_far * far_rad.cos();
    let comb_stat_v = near_v_3d + w_far * gamma_far * far_rad.sin();
    let norm_var = 1.0 + w_far * w_far;
    let gamma_stat = comb_stat_u.hypot(comb_stat_v) / norm_var.sqrt();
    let phi_stat_rad = comb_stat_v.atan2(comb_stat_u);

    // Build 360-bin statistical posterior via exact Mardia-Jupp Projected-Normal PDF + m=3 Trifoil log-likelihood
    let mut post_stat = [0.0f64; 360];
    // Conservative weight on m=3 trifoil so voxel aliasing never overrides a strong m=1 marker
    let kappa_m3 = if trifoil_snr > 1.15 {
        (0.18 * (trifoil_snr - 1.0).powi(2)).min(1.35)
    } else {
        0.0
    };

    let mut max_log_p = f64::NEG_INFINITY;
    let mut log_p = [0.0f64; 360];
    for i in 0..360 {
        let phi = (i as f64 - 180.0).to_radians();
        let delta = phi - phi_stat_rad;
        let gc = gamma_stat * delta.cos();
        let gs = gamma_stat * delta.sin();
        // Exact Mardia & Jupp (Eq. 3.5.46) projected normal angular density
        let mj_pdf = ((-0.5 * gamma_stat * gamma_stat).exp() / std::f64::consts::TAU)
            + (gc / (2.0 * std::f64::consts::PI).sqrt())
                * (-0.5 * gs * gs).exp()
                * norm_cdf(gc);
        // Blend subtle higher-harmonic shape from 3D Gantry Forward-CT log-likelihood + m=3 trifoil contacts
        let shape_3d = 0.12 * chosen_3d.log_lik_360[i].max(-12.0);
        let lp = mj_pdf.max(1e-18).ln() + shape_3d + kappa_m3 * (3.0 * phi - trifoil_phase_rad).cos();
        log_p[i] = lp;
        if lp > max_log_p {
            max_log_p = lp;
        }
    }

    // The slice-based reading above is quick but assumes a straight, well placed lead. The fit of the whole lead tip
    // does not. When the model is unclear, every model that can be is fitted and counts by how well it explains the scan.
    let joint = if lock_marker_dist {
        None
    } else {
        let at = |s: f64, o: [f64; 3]| {
            let p: [f64; 3] = std::array::from_fn(|k| start[k] + s * dir[k] + o[k]);
            map_mni_to_ct_world(mni_to_ct, warp_field, nudge, p[0], p[1], p[2])
        };
        let axis = |a: [f64; 3]| {
            let (o, q) = (at(beyond_mm, [0.0; 3]), at(beyond_mm, a));
            let e = [q[0] - o[0], q[1] - o[1], q[2] - o[2]];
            let l = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt().max(1e-9);
            e.map(|x| x / l)
        };
        let fits: Vec<(LeadFit, f64)> = could_be
            .iter()
            .filter_map(|(lay, shift, prob)| {
                let marks = lay.markers();
                // Two markers: the lower one stands for segment b, a third of a turn on
                let mark = |i: usize, (lo, hi): (f64, f64)| Mark {
                    center: 0.5 * (lo + hi),
                    len: hi - lo,
                    turn_deg: if i + 1 < marks.len() { DISTAL_STEP_DEG } else { 0.0 },
                    half_deg: if marks.len() > 1 { 50.0 } else { 70.0 },
                };
                let lead = Tip {
                    levels: lay.split_levels(),
                    pitch: lay.pitch(),
                    marks: marks.iter().enumerate().map(|(i, m)| mark(i, *m)).collect(),
                };
                let frame = Frame { tip: at(*shift, [0.0; 3]), d: axis(dir), u: axis(u0), v: axis(v0) };
                fit_lead(ct_vol, &frame, &lead).map(|f| (f, *prob))
            })
            .collect();
        let best = fits.iter().map(|f| f.0.misfit).fold(f64::INFINITY, f64::min);
        let weight = |f: &(LeadFit, f64)| f.1 * (-0.5 * (f.0.misfit - best) / f.0.slack).exp();
        let total: f64 = fits.iter().map(weight).sum();
        let mut post = vec![0.0; 360];
        for f in &fits {
            post.iter_mut().zip(&f.0.posterior).for_each(|(p, q)| *p += weight(f) / total * q);
        }
        fits.into_iter()
            .max_by(|a, b| weight(a).total_cmp(&weight(b)))
            .map(|(f, _)| LeadFit { angle_deg: middle(&post), posterior: post, ..f })
            .map(|f| {
                // The fit is unsure and the slice-based reading explains the scan better: take that direction, but let
                // the fit's doubt count for a quarter
                let near = |i: usize| wrap_deg_180(i as f64 - 180.0 - f.angle_deg).abs() <= 20.0;
                let sure = (0..360).filter(|&i| near(i)).map(|i| f.posterior[i]).sum::<f64>() >= 0.5;
                if sure || f.r2 >= chosen_3d.r2_best {
                    return f;
                }
                let sum: f64 = log_p.iter().map(|l| (l - max_log_p).exp()).sum();
                let posterior: Vec<f64> = (0..360)
                    .map(|i| 0.75 * (log_p[i] - max_log_p).exp() / sum + 0.25 * f.posterior[i])
                    .collect();
                LeadFit { angle_deg: middle(&posterior), posterior, r2: chosen_3d.r2_best, ..f }
            })
    };
    if let Some(j) = &joint {
        marker_disagreement_deg = 0.0;
        max_log_p = 0.0;
        for i in 0..360 {
            log_p[i] = j.posterior[i].max(1e-30).ln();
            max_log_p = if i == 0 { log_p[0] } else { max_log_p.max(log_p[i]) };
        }
    }

    let mut sum_p = 0.0;
    for i in 0..360 {
        post_stat[i] = (log_p[i] - max_log_p).exp();
        sum_p += post_stat[i];
    }
    for v in post_stat.iter_mut() {
        *v /= sum_p.max(1e-18);
    }

    // Sub-degree MAP angle from log_p peak
    let mut best_i = 0usize;
    for i in 1..360 {
        if log_p[i] > log_p[best_i] {
            best_i = i;
        }
    }
    let lp_prev = log_p[(best_i + 359) % 360];
    let lp_curr = log_p[best_i];
    let lp_next = log_p[(best_i + 1) % 360];
    let lp_den = lp_prev - 2.0 * lp_curr + lp_next;
    let sub_deg = if lp_den < -1e-8 {
        (0.5 * (lp_prev - lp_next) / lp_den).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let peak_deg = joint.as_ref().map_or((best_i as f64 - 180.0) + sub_deg, |j| j.angle_deg);
    let final_deg = (wrap_deg_180(peak_deg) * 10.0).round() / 10.0;
    let alt_deg = (wrap_deg_180(final_deg + 180.0) * 10.0).round() / 10.0;

    // Nearest m=3 directional-contact trifoil branch to final_deg
    let base_trifoil_deg = trifoil_phase_rad.to_degrees() / 3.0;
    let mut best_tri_deg = final_deg;
    let mut min_tri_diff = f64::INFINITY;
    for k in 0..3 {
        let cand = wrap_deg_180(base_trifoil_deg + k as f64 * 120.0);
        let d = wrap_deg_180(cand - final_deg).abs();
        if d < min_tri_diff {
            min_tri_diff = d;
            best_tri_deg = cand;
        }
    }

    // Convolve statistical posterior `post_stat` with irreducible geometric/systematic Gaussian kernel `sigma_sys`:
    //   Accounts honestly for voxel spacing anisotropy `(s_xy, s_z)`, trajectory tilt `theta_CT`, 12-bit saturation,
    //   and Nyquist axial slice-thickness aliasing when `s_z * sin(theta_CT) > 1.15 mm` (thick-slice non-protocol CTs).
    let tilt_term = (polar_angle_deg.min(80.0) * 0.52).to_radians().tan();
    let sat_extra = if is_extended_hu { 0.0 } else { 1.8 };
    let z_footprint_mm = s_z * polar_rad.sin();
    let nyquist_alias_deg = if z_footprint_mm > 1.15 {
        11.5 * (z_footprint_mm - 1.15).powf(1.35)
    } else {
        0.0
    };
    let sigma_sys_deg = 2.6
        + (1.75 + 0.45 * sat_extra) * (s_z / 0.80) * tilt_term
        + 1.6 * ((s_xy / 0.50) - 1.0).max(0.0)
        + nyquist_alias_deg;
    // In simulated scans with known rotation the error is about a quarter of the disagreement. Above 30 degrees such
    // scans are rare: there the marker model itself fits poorly, so the disagreement counts more, up to half of it.
    let doubt = 0.25 + 0.25 * ((marker_disagreement_deg - 30.0) / 30.0).clamp(0.0, 1.0);
    // Leads lying almost in the slice plane, with streaks the fit cannot explain: on simulated scans above 80 degrees
    // about 1 in 5 was more than 20 degrees off, some by a third of a turn. Clean scans are not affected.
    let flat = joint.as_ref().map_or(0.0, |j| {
        ((polar_angle_deg - 76.0) / 5.0).clamp(0.0, 1.0) * ((1.0 - j.r2) / 0.03).clamp(0.0, 1.0)
    });
    let sigma_sys_deg = if joint.is_some() {
        // About the error measured on artificial lead tips added to a real scan; on simulated scans it is smaller
        9.5f64.hypot(nyquist_alias_deg).hypot(11.0 * flat)
    } else {
        sigma_sys_deg.hypot(doubt * marker_disagreement_deg)
    };

    let mut post_cal = [0.0f64; 360];
    let inv2sys2 = 1.0 / (2.0 * sigma_sys_deg * sigma_sys_deg);
    let mut cal_sum = 0.0;
    for i in 0..360 {
        let mut acc = 0.0;
        for d in -179isize..=180isize {
            let j = ((i as isize + d).rem_euclid(360)) as usize;
            let w = (-(d as f64 * d as f64) * inv2sys2).exp();
            acc += post_stat[j] * w;
        }
        post_cal[i] = acc;
        cal_sum += acc;
    }
    for v in post_cal.iter_mut() {
        *v = *v / cal_sum.max(1e-18) * (1.0 - 0.1 * flat) + 0.1 * flat / 360.0;
    }

    // Calibrated Bayesian Posterior Metrics:
    //   1. `confidence`: Posterior probability P(|phi - final_deg| <= 20 deg) within clinical directional-steering sector!
    //   2. `uncertainty_deg`: Posterior circular 1-sigma standard deviation from resultant vector length R_bar.
    //   3. `antipodal_prob`: Posterior probability P(|phi - final_deg| < 90 deg) of correct 180-deg hemisphere.
    let mut p_sector20 = 0.0;
    let mut p_hemi90 = 0.0;
    let mut res_cos = 0.0;
    let mut res_sin = 0.0;
    for i in 0..360 {
        let ang_deg = i as f64 - 180.0;
        let diff = wrap_deg_180(ang_deg - final_deg).abs();
        let p = post_cal[i];
        if diff <= 20.0 {
            p_sector20 += p;
        }
        if diff < 90.0 {
            p_hemi90 += p;
        }
        let rad = ang_deg.to_radians();
        res_cos += p * rad.cos();
        res_sin += p * rad.sin();
    }
    if layout_gap_deg > 20.0 {
        // The rejected marker layout points elsewhere: only `layout_prob` of the belief supports this angle.
        p_sector20 *= layout_prob;
        let keep = layout_prob + (1.0 - layout_prob) * layout_gap_deg.to_radians().cos();
        if layout_gap_deg > 90.0 {
            p_hemi90 *= layout_prob;
        }
        res_cos *= keep.max(0.0);
        res_sin *= keep.max(0.0);
    }
    let r_bar = res_cos.hypot(res_sin).clamp(1e-6, 0.99995);
    let circ_std_deg = ((-2.0 * r_bar.ln()).max(0.0).sqrt().to_degrees() * 10.0).round() / 10.0;
    let confidence = ((p_sector20 * 100.0).round() as i32).clamp(12, 98) as u32;

    // Anisotropy- & Gantry-Forward-aware polar quality classification
    let polar_quality = if polar_angle_deg <= 40.0 || (eff_perp_res_mm <= 0.92 && confidence >= 85) {
        "optimal"
    } else if polar_angle_deg <= 74.0 && s_z <= 1.35 && confidence >= 65 {
        "moderate"
    } else {
        "low"
    }
    .to_string();

    // Render crisp perpendicular CT slice at detected marker center (or proximal 1a lobe on dual marker)
    let slice_s = if is_dual_marker {
        best_dist + 1.25
    } else {
        best_dist
    };
    let scu = eval_quad(&poly_u, slice_s);
    let scv = eval_quad(&poly_v, slice_s);
    let mc_vis = [
        tip[0] + dir[0] * slice_s + scu * u0[0] + scv * v0[0],
        tip[1] + dir[1] * slice_s + scu * u0[1] + scv * v0[1],
        tip[2] + dir[2] * slice_s + scu * u0[2] + scv * v0[2],
    ];
    let (slice_u8, _) = render_perpendicular_marker_slice(
        ct_vol, mni_to_ct, warp_field, nudge, mc_vis, u0, v0, 64, 12.0,
    );

    // Normalized 72-bin polar profile [0..1] for UI Polar Radar
    let p_min = radar_prof.iter().cloned().fold(f64::INFINITY, f64::min);
    let p_max = radar_prof.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let p_span = (p_max - p_min).max(1e-4);
    let polar_profile: Vec<f32> = radar_prof
        .iter()
        .map(|&v| ((v - p_min) / p_span) as f32)
        .collect();

    OrientationResult {
        method: "gantry_forward_rust".to_string(),
        angle_deg: final_deg,
        com_angle_deg: (com_angle_deg * 10.0).round() / 10.0,
        diode_angle_deg: (diode_angle_deg * 10.0).round() / 10.0,
        alt_angle_deg: alt_deg,
        polar_angle_deg,
        polar_quality,
        confidence,
        uncertainty_deg: circ_std_deg.clamp(2.5, 85.0),
        marker_dist_mm: ((best_dist + beyond_mm) * 100.0).round() / 100.0,
        slice_size: 64,
        slice_fov_mm: 12.0,
        slice_u8,
        polar_profile,
        marker_snr_sigma: (gamma_stat * 10.0).round() / 10.0,
        antipodal_prob: (p_hemi90 * 1000.0).round() / 1000.0,
        trifoil_angle_deg: (best_tri_deg * 10.0).round() / 10.0,
        trifoil_snr: (trifoil_snr * 10.0).round() / 10.0,
        model_r2: (joint.as_ref().map_or(chosen_3d.r2_best, |j| j.r2) * 1000.0).round() / 1000.0,
        is_extended_hu,
        is_dual_marker,
        marker_disagreement_deg: (marker_disagreement_deg * 10.0).round() / 10.0,
        layout_prob,
    }
}
