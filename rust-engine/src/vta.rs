//! Volume of tissue activated (VTA) for DBS leads, and its overlap with atlas points and streamlines.
//!
//! Everything works in the lead's own frame: Y runs up the shaft from the tip, X and Z are radial, and the azimuth is
//! atan2(x, z), so segment "a" faces +Z. Lengths are mm, potentials V, fields V/mm, currents mA.
//!
//! Field: finite-volume solution of div(sigma grad phi) = 0 on a cylindrical grid. The shaft insulates, each contact
//! is an equipotential, idle contacts float, and tissue is homogeneous. Reference: a multi-compartment cable model of a
//! myelinated axon (Astrom et al. 2015, IEEE TBME 62:664-672, doi:10.1109/TBME.2014.2363494) placed in that field.

use std::cell::RefCell;
use std::f64::consts::PI;

const SIGMA_S_PER_MM: f64 = 0.1e-3;
const SEG_ARC_DEG: f64 = 105.0;

type Pair = [f64; 2];

// ---------------------------------------------------------------------------------------------------------------
// Field solver
// ---------------------------------------------------------------------------------------------------------------

pub struct LeadSpec {
    pub radius: f64,
    pub contact_len: f64,
    pub spacing: f64,
    pub tip_offset: f64,
    pub levels: usize,
    /// Bit `l` is set when level `l` is split into three segments.
    pub seg_mask: u32,
}

#[derive(Clone, Copy)]
struct Contact {
    seg: i32,
    y0: f64,
    y1: f64,
}

pub struct Field {
    pub nt: usize,
    pub nr: usize,
    pub ny: usize,
    rf: Vec<f64>,
    yf: Vec<f64>,
    rc: Vec<f64>,
    yc: Vec<f64>,
    ia: usize,
    iy0: usize,
    a: f64,
    dt: f64,
    top: f64,
    contacts: Vec<Contact>,
    pub basis: Vec<Vec<f64>>,
    /// Current (A) leaving contact j when contact i sits at 1 V, stored [j * nc + i].
    pub cond: Vec<f64>,
    pub iterations: usize,
    den_r: Vec<[f64; 4]>,
    den_y: Vec<[f64; 4]>,
    /// Radial cell by distance, for a fast lookup.
    lut: Vec<u16>,
}

/// One symmetry sector of the linear system. Arrays carry one empty plane at each end, so neighbour reads need no
/// bounds tests, and cells inside the shaft have all their coefficients at zero.
struct Sector {
    nt: usize,
    plane: usize,
    lo: usize,
    hi: usize,
    diag: Vec<f64>,
    g_r: Vec<f64>,
    g_y: Vec<f64>,
    g_t: Vec<f64>,
    d_inv: Vec<f64>,
    surf: Vec<(usize, usize, f64)>,
}

impl Sector {
    #[inline]
    fn apply_dot(&self, x: &[Pair], y: &mut [Pair]) -> Pair {
        let (nt, pl) = (self.nt, self.plane);
        let mut dot = [0.0; 2];
        assert!(x.len() == self.hi + pl && y.len() == x.len() && self.diag.len() == x.len());
        for n in self.lo..self.hi {
            // SAFETY: lo >= plane >= nt >= 1 and hi + plane == len, checked above.
            unsafe {
                let d = *self.diag.get_unchecked(n);
                let (rp, rm) = (*self.g_r.get_unchecked(n), *self.g_r.get_unchecked(n - nt));
                let (yp, ym) = (*self.g_y.get_unchecked(n), *self.g_y.get_unchecked(n - pl));
                let (tp, tm) = (*self.g_t.get_unchecked(n), *self.g_t.get_unchecked(n - 1));
                for k in 0..2 {
                    let xn = x.get_unchecked(n)[k];
                    let v = d * xn
                        - rp * x.get_unchecked(n + nt)[k]
                        - rm * x.get_unchecked(n - nt)[k]
                        - yp * x.get_unchecked(n + pl)[k]
                        - ym * x.get_unchecked(n - pl)[k]
                        - tp * x.get_unchecked(n + 1)[k]
                        - tm * x.get_unchecked(n - 1)[k];
                    y.get_unchecked_mut(n)[k] = v;
                    dot[k] += xn * v;
                }
            }
        }
        dot
    }

    /// Modified incomplete Cholesky with zero fill: most of the dropped fill is moved to the diagonal, which cuts the
    /// iterations. It changes the path to the solution, not the solution.
    fn factor(&mut self) {
        const MOVE: f64 = 0.97;
        let mut d = self.diag.clone();
        for n in self.lo..self.hi {
            if self.diag[n] == 0.0 {
                continue;
            }
            let inv = 1.0 / d[n];
            self.d_inv[n] = inv;
            let (r, y, t) = (self.g_r[n], self.g_y[n], self.g_t[n]);
            d[n + self.nt] -= r * (r + MOVE * (y + t)) * inv;
            d[n + self.plane] -= y * (y + MOVE * (r + t)) * inv;
            d[n + 1] -= t * (t + MOVE * (r + y)) * inv;
        }
    }

    fn precond_dot(&self, r: &[Pair], z: &mut [Pair]) -> Pair {
        let (nt, pl) = (self.nt, self.plane);
        assert!(r.len() == self.hi + pl && z.len() == r.len() && self.d_inv.len() == r.len());
        // SAFETY: same bounds as apply_dot.
        unsafe {
            for n in self.lo..self.hi {
                let di = *self.d_inv.get_unchecked(n);
                let (rm, ym, tm) =
                    (*self.g_r.get_unchecked(n - nt), *self.g_y.get_unchecked(n - pl), *self.g_t.get_unchecked(n - 1));
                for k in 0..2 {
                    let s = r.get_unchecked(n)[k]
                        + rm * z.get_unchecked(n - nt)[k]
                        + ym * z.get_unchecked(n - pl)[k]
                        + tm * z.get_unchecked(n - 1)[k];
                    z.get_unchecked_mut(n)[k] = s * di;
                }
            }
            let mut dot = [0.0; 2];
            for n in (self.lo..self.hi).rev() {
                let di = *self.d_inv.get_unchecked(n);
                let (rp, yp, tp) = (*self.g_r.get_unchecked(n), *self.g_y.get_unchecked(n), *self.g_t.get_unchecked(n));
                for k in 0..2 {
                    let s = rp * z.get_unchecked(n + nt)[k]
                        + yp * z.get_unchecked(n + pl)[k]
                        + tp * z.get_unchecked(n + 1)[k];
                    let v = z.get_unchecked(n)[k] + di * s;
                    z.get_unchecked_mut(n)[k] = v;
                    dot[k] += v * r.get_unchecked(n)[k];
                }
            }
            dot
        }
    }

    /// Conjugate gradients for two contacts at once.
    fn solve(&self, ci: [usize; 2], tol: f64) -> (Vec<Pair>, usize) {
        let len = self.hi + self.plane;
        let zero = || vec![[0.0f64; 2]; len];
        let (mut x, mut r, mut z, mut q) = (zero(), zero(), zero(), zero());
        for &(n, c, k) in &self.surf {
            for l in 0..2 {
                if c == ci[l] {
                    r[n][l] += k;
                }
            }
        }
        let mut rz = self.precond_dot(&r, &mut z);
        let mut p = z.clone();
        let mut stop = [0.0; 2];
        for v in &r {
            for k in 0..2 {
                stop[k] += v[k] * v[k] * tol * tol;
            }
        }
        let mut done = [false; 2];
        for it in 1..=2000 {
            let pq = self.apply_dot(&p, &mut q);
            let mut al = [0.0; 2];
            for k in 0..2 {
                if !done[k] {
                    al[k] = rz[k] / pq[k];
                }
            }
            let mut r2 = [0.0; 2];
            for (((x, r), p), q) in x.iter_mut().zip(r.iter_mut()).zip(p.iter()).zip(q.iter()) {
                for k in 0..2 {
                    x[k] += al[k] * p[k];
                    r[k] -= al[k] * q[k];
                    r2[k] += r[k] * r[k];
                }
            }
            for k in 0..2 {
                done[k] |= r2[k] < stop[k];
            }
            if done[0] && done[1] {
                return (x, it);
            }
            let rz_new = self.precond_dot(&r, &mut z);
            let mut be = [0.0; 2];
            for k in 0..2 {
                if !done[k] {
                    be[k] = rz_new[k] / rz[k];
                }
            }
            rz = rz_new;
            for (p, z) in p.iter_mut().zip(z.iter()) {
                for k in 0..2 {
                    p[k] = z[k] + be[k] * p[k];
                }
            }
        }
        (x, 2000)
    }
}

impl Field {
    pub fn solve(spec: &LeadSpec, n_theta: usize, tol: f64) -> Field {
        let (dr0, grow_r, dy, grow_y, far) = (0.06, 1.09, 0.125, 1.15, 100.0);
        let a = spec.radius;
        let nt = if spec.seg_mask != 0 { n_theta } else { 1 };
        assert!(nt == 1 || nt % 6 == 0, "the azimuth needs a multiple of 6 cells");
        let mut rf = vec![0.0, a * 0.3, a * 0.55, a * 0.8, a];
        let ia = rf.len() - 1;
        let mut d = dr0;
        while *rf.last().unwrap() < far {
            rf.push(rf.last().unwrap() + d);
            d *= grow_r;
        }
        let last = spec.tip_offset + (spec.levels as f64 - 1.0) * spec.spacing;
        let top = last + spec.contact_len / 2.0;
        let lo = -0.5;
        let n_mid = ((top + 0.5 - lo) / dy).round() as usize;
        let mid: Vec<f64> = (0..=n_mid).map(|i| lo + i as f64 * dy).collect();
        let mut yf = Vec::new();
        let (mut p, mut d) = (lo, dy * grow_y);
        while p > -far {
            p -= d;
            d *= grow_y;
            yf.push(p);
        }
        yf.reverse();
        yf.extend_from_slice(&mid);
        p = *mid.last().unwrap();
        d = dy * grow_y;
        while p < far {
            p += d;
            d *= grow_y;
            yf.push(p);
        }
        let centers = |f: &[f64]| f.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect::<Vec<_>>();
        let (rc, yc) = (centers(&rf), centers(&yf));
        let iy0 = yc.iter().position(|&y| y >= 0.0).unwrap();
        let (den_r, den_y) = (lagrange_denominators(&rc), lagrange_denominators(&yc));
        let n = (rc[rc.len() - 1] * LUT_PER_MM) as usize + 2;
        let lut = (0..n).map(|i| find(&rc, i as f64 / LUT_PER_MM) as u16).collect();
        let mut contacts = Vec::new();
        for l in 0..spec.levels {
            let y = spec.tip_offset + l as f64 * spec.spacing;
            let (y0, y1) = (y - spec.contact_len / 2.0, y + spec.contact_len / 2.0);
            if spec.seg_mask >> l & 1 == 1 {
                contacts.extend((0..3).map(|seg| Contact { seg, y0, y1 }));
            } else {
                contacts.push(Contact { seg: -1, y0, y1 });
            }
        }
        let mut f = Field {
            nt,
            nr: rc.len(),
            ny: yc.len(),
            rf,
            yf,
            rc,
            yc,
            ia,
            iy0,
            a,
            dt: 2.0 * PI / nt as f64,
            top: last,
            contacts,
            basis: Vec::new(),
            cond: Vec::new(),
            iterations: 0,
            den_r,
            den_y,
            lut,
        };
        f.fill_basis(tol);
        f
    }

    pub fn unknowns(&self) -> usize {
        self.nt * self.nr * self.ny
    }

    /// Contact that covers a shaft-surface cell. Cells are centred on the segments: 7 cells of 15 degrees give the
    /// 105 degree arc.
    fn contact_at(&self, y: f64, it: usize) -> Option<usize> {
        let theta = it as f64 * 360.0 / self.nt as f64;
        self.contacts.iter().position(|k| {
            if y < k.y0 || y > k.y1 {
                return false;
            }
            if k.seg < 0 {
                return true;
            }
            let da = (theta - 120.0 * k.seg as f64).abs();
            da.min(360.0 - da) < SEG_ARC_DEG / 2.0
        })
    }

    /// The first `m` azimuth cells. With m < nt the two end cells lie on mirror planes and count half.
    fn sector(&self, m: usize) -> Sector {
        let Field { nt, nr, ny, ref rf, ref yf, ref rc, ref yc, ia, iy0, a, dt, .. } = *self;
        let plane = m * nr;
        let (lo, hi) = (plane, plane + plane * ny);
        let z = || vec![0.0f64; hi + plane];
        let mut s =
            Sector { nt: m, plane, lo, hi, diag: z(), g_r: z(), g_y: z(), g_t: z(), d_inv: z(), surf: Vec::new() };
        let live = |ir: usize, iy: usize| !(ir < ia && iy >= iy0);
        let sigma = SIGMA_S_PER_MM;
        for iy in 0..ny {
            let h = yf[iy + 1] - yf[iy];
            for ir in 0..nr {
                if !live(ir, iy) {
                    continue;
                }
                let area = dt * (rf[ir + 1] * rf[ir + 1] - rf[ir] * rf[ir]) / 2.0;
                let outer = if ir + 1 < nr { rc[ir + 1] } else { rf[nr] };
                let cond_r = sigma * dt * h / (outer / rc[ir]).ln();
                let cond_t = sigma * h * (rf[ir + 1] - rf[ir]) / (rc[ir] * dt);
                for it in 0..m {
                    let w = if m < nt && (it == 0 || it == m - 1) { 0.5 } else { 1.0 };
                    let n = lo + (iy * nr + ir) * m + it;
                    s.diag[n] += w * cond_r;
                    if ir + 1 < nr {
                        s.g_r[n] = w * cond_r;
                        s.diag[n + m] += w * cond_r;
                    }
                    if iy + 1 < ny {
                        if live(ir, iy + 1) {
                            let c = w * sigma * area / (yc[iy + 1] - yc[iy]);
                            s.g_y[n] = c;
                            s.diag[n] += c;
                            s.diag[n + plane] += c;
                        }
                    } else {
                        s.diag[n] += w * sigma * area / (yf[ny] - yc[iy]);
                    }
                    if iy == 0 {
                        s.diag[n] += w * sigma * area / (yc[0] - yf[0]);
                    }
                    if it + 1 < m {
                        s.g_t[n] = cond_t;
                        s.diag[n] += cond_t;
                        s.diag[n + 1] += cond_t;
                    }
                    if ir == ia && iy >= iy0 {
                        if let Some(c) = self.contact_at(yc[iy], it) {
                            let k = w * sigma * dt * h / (rc[ia] / a).ln();
                            s.surf.push((n, c, k));
                            s.diag[n] += k;
                        }
                    }
                }
            }
        }
        s.factor();
        s
    }

    /// Solve once per contact with that contact at 1 V and the rest at 0 V. A ring's solution repeats every 120
    /// degrees and is mirror symmetric, a segment's is mirror symmetric about its own middle, so only a sixth or a
    /// half of the azimuth has to be solved.
    fn fill_basis(&mut self, tol: f64) {
        let nt = self.nt;
        let nc = self.contacts.len();
        self.basis = vec![Vec::new(); nc];
        for rings in [true, false] {
            let first = if rings { -1 } else { 0 };
            let todo: Vec<usize> = (0..nc).filter(|&i| self.contacts[i].seg == first).collect();
            if todo.is_empty() {
                continue;
            }
            let (m, period) = match (nt, rings) {
                (1, _) => (1, 1),
                (_, true) => (nt / 6 + 1, nt / 3),
                _ => (nt / 2 + 1, nt),
            };
            let sec = self.sector(m);
            for pair in todo.chunks(2) {
                let (x, it) = sec.solve([pair[0], *pair.last().unwrap()], tol);
                self.iterations = self.iterations.max(it);
                for (l, &c) in pair.iter().enumerate() {
                    // Segments b and c are segment a turned by 120 and 240 degrees.
                    for turn in 0..if rings { 1 } else { 3 } {
                        let mut out = vec![0.0; self.unknowns()];
                        for (row, cells) in out.chunks_mut(nt).enumerate() {
                            for (it, v) in cells.iter_mut().enumerate() {
                                let t = (it + nt - turn * nt / 3) % period;
                                *v = x[sec.lo + row * m + t.min(period - t)][l];
                            }
                        }
                        self.basis[c + turn] = out;
                    }
                }
            }
        }
        self.cond = vec![0.0; nc * nc];
        for iy in self.iy0..self.ny {
            let k = SIGMA_S_PER_MM * self.dt * (self.yf[iy + 1] - self.yf[iy]) / (self.rc[self.ia] / self.a).ln();
            for it in 0..nt {
                if let Some(c) = self.contact_at(self.yc[iy], it) {
                    let n = (iy * self.nr + self.ia) * nt + it;
                    for i in 0..nc {
                        self.cond[c * nc + i] += k * (if c == i { 1.0 } else { 0.0 } - self.basis[i][n]);
                    }
                }
            }
        }
    }

    pub fn compose(&self, volts: &[f64]) -> Vec<f64> {
        let mut phi = vec![0.0; self.unknowns()];
        for (b, &v) in self.basis.iter().zip(volts) {
            if v != 0.0 {
                phi.iter_mut().zip(b).for_each(|(p, b)| *p += v * b);
            }
        }
        phi
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Cubic interpolation. Stencils never reach into the shaft.
// ---------------------------------------------------------------------------------------------------------------

/// Largest i in [0, len - 2] with arr[i] <= v, or 0.
fn find(arr: &[f64], v: f64) -> usize {
    arr.partition_point(|&a| a <= v).saturating_sub(1).min(arr.len() - 2)
}

fn lagrange_denominators(arr: &[f64]) -> Vec<[f64; 4]> {
    arr.windows(4)
        .map(|p| {
            let mut w = [1.0; 4];
            for i in 0..4 {
                for j in 0..4 {
                    if i != j {
                        w[i] /= p[i] - p[j];
                    }
                }
            }
            w
        })
        .collect()
}

#[inline]
fn lagrange(arr: &[f64], den: &[[f64; 4]], s: usize, v: f64) -> [f64; 4] {
    let (d, w) = (&arr[s..s + 4], &den[s]);
    let (a, b, c, e) = (v - d[0], v - d[1], v - d[2], v - d[3]);
    let (ab, ce) = (a * b, c * e);
    [b * ce * w[0], a * ce * w[1], ab * e * w[2], ab * c * w[3]]
}

const LUT_PER_MM: f64 = 50.0;

pub struct Sampler<'a> {
    f: &'a Field,
    phi: &'a [f64],
}

/// The potential at one height: rows already combined, so each sample needs 16 values and not 64.
struct Slice {
    y: f64,
    outer: Vec<f64>,
    /// Used under the tip, closer to the axis than the shaft radius.
    inner: Vec<f64>,
}

impl<'a> Sampler<'a> {
    pub fn new(f: &'a Field, phi: &'a [f64]) -> Self {
        Sampler { f, phi }
    }

    fn rows(&self, y: f64, below: bool, out: &mut Vec<f64>) {
        let f = self.f;
        let mut sy = find(&f.yc, y).saturating_sub(1).min(f.ny - 4);
        if below {
            sy = sy.min(f.iy0 - 4);
        }
        let w = lagrange(&f.yc, &f.den_y, sy, y);
        let plane = f.nt * f.nr;
        let p = &self.phi[sy * plane..(sy + 4) * plane];
        let (p0, r) = p.split_at(plane);
        let (p1, r) = r.split_at(plane);
        let (p2, p3) = r.split_at(plane);
        out.clear();
        out.extend((0..plane).map(|i| w[0] * p0[i] + w[1] * p1[i] + w[2] * p2[i] + w[3] * p3[i]));
    }

    fn slice_into(&self, y: f64, s: &mut Slice) {
        s.y = y;
        self.rows(y, false, &mut s.outer);
        if y < 0.0 {
            self.rows(y, true, &mut s.inner);
        }
    }

    fn slice(&self, y: f64) -> Slice {
        let mut s = Slice { y, outer: Vec::new(), inner: Vec::new() };
        self.slice_into(y, &mut s);
        s
    }

    #[inline]
    fn at(&self, s: &Slice, x: f64, z: f64) -> f64 {
        let f = self.f;
        let mut r = (x * x + z * z).sqrt();
        if r < f.a && s.y >= 0.0 {
            r = f.a;
        }
        let v = if r < f.a { &s.inner } else { &s.outer };
        let mut i = f.lut[((r * LUT_PER_MM) as usize).min(f.lut.len() - 1)] as usize;
        while i + 2 < f.nr && f.rc[i + 1] <= r {
            i += 1;
        }
        let sr = i.saturating_sub(1).min(f.nr - 4).max(if r >= f.a { f.ia } else { 0 });
        let w = lagrange(&f.rc, &f.den_r, sr, r);
        if f.nt == 1 {
            let q = &v[sr..sr + 4];
            return w[0] * q[0] + w[1] * q[1] + w[2] * q[2] + w[3] * q[3];
        }
        let nt = f.nt;
        let q = &v[sr * nt..(sr + 4) * nt];
        let t = x.atan2(z) / f.dt;
        let fl = t.floor();
        let u = t - fl;
        let wt = [
            -u * (u - 1.0) * (u - 2.0) / 6.0,
            (u + 1.0) * (u - 1.0) * (u - 2.0) / 2.0,
            -(u + 1.0) * u * (u - 2.0) / 2.0,
            (u + 1.0) * u * (u - 1.0) / 6.0,
        ];
        let t0 = (fl as i32 - 1).rem_euclid(nt as i32) as usize;
        let mut sum = 0.0;
        for k in 0..4 {
            let t = if t0 + k >= nt { t0 + k - nt } else { t0 + k };
            sum += wt[k] * (w[0] * q[t] + w[1] * q[nt + t] + w[2] * q[2 * nt + t] + w[3] * q[3 * nt + t]);
        }
        sum
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Regular grid in the lead frame, shared by every method
// ---------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
pub struct Grid {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub h: f64,
    pub o: [f64; 3],
    pub a: f64,
}

impl Grid {
    pub fn len(&self) -> usize {
        self.nx * self.ny * self.nz
    }
    #[inline]
    fn id(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.ny + j) * self.nx + i
    }
}

/// Field strength (V/mm) or peak activating function (V/mm^2) on the box. The activating function is the second
/// derivative of the potential along a tangential axon, and the map holds its largest value on that axon (AF-Max of
/// Duffley 2019).
pub fn unit_map(f: &Field, phi: &[f64], b: &Grid, activating: bool) -> Vec<f32> {
    let s = Sampler::new(f, phi);
    let r_min = f.a + 0.15;
    let e = if activating { 0.4 } else { 0.1 }; // 0.4 mm is close to the internode length of a 3.5 um fiber
    let mut sl = [s.slice(0.0), s.slice(0.0), s.slice(0.0)];
    let value = |sl: &[Slice; 3], x: f64, z: f64| -> f64 {
        // Points in the shaft take the value beside it, so contours close across the lead.
        let mut r = (x * x + z * z).sqrt();
        let (ux, uz) = if r > 1e-6 { (x / r, z / r) } else { (0.0, 1.0) };
        if sl[0].y > -0.15 && r < r_min {
            r = r_min;
        }
        let (x, z) = (r * ux, r * uz);
        if !activating {
            let p = s.at(&sl[0], x + e, z) - s.at(&sl[0], x - e, z);
            let q = s.at(&sl[2], x, z) - s.at(&sl[1], x, z);
            let t = s.at(&sl[0], x, z + e) - s.at(&sl[0], x, z - e);
            return (p * p + q * q + t * t).sqrt() / (2.0 * e);
        }
        let mut line = [0.0; 21];
        for (i, v) in line.iter_mut().enumerate() {
            let d = (i as f64 - 10.0) * e;
            *v = s.at(&sl[0], x + d * uz, z - d * ux);
        }
        line.windows(3).map(|w| (w[0] - 2.0 * w[1] + w[2]) / (e * e)).fold(1e-9, f64::max)
    };
    let mut out = vec![0.0f32; b.len()];
    // A symmetric lead needs one radial profile per height.
    let dr = b.h / 4.0;
    let n_prof = (((b.o[0] * b.o[0] + b.o[2] * b.o[2]).sqrt() + b.h) / dr).ceil() as usize + 1;
    let mut prof = vec![0.0; n_prof];
    for j in 0..b.ny {
        let y = b.o[1] + j as f64 * b.h;
        s.slice_into(y, &mut sl[0]);
        if !activating {
            s.slice_into(y - e, &mut sl[1]);
            s.slice_into(y + e, &mut sl[2]);
        }
        if f.nt == 1 {
            for (i, p) in prof.iter_mut().enumerate() {
                *p = value(&sl, 0.0, i as f64 * dr);
            }
        }
        for k in 0..b.nz {
            let z = b.o[2] + k as f64 * b.h;
            for i in 0..b.nx {
                let x = b.o[0] + i as f64 * b.h;
                out[b.id(i, j, k)] = if f.nt == 1 {
                    let g = (x * x + z * z).sqrt() / dr;
                    let q = g as usize;
                    let u = g - q as f64;
                    ((1.0 - u) * prof[q] + u * prof[q + 1]) as f32
                } else {
                    value(&sl, x, z) as f32
                };
            }
        }
    }
    out
}

/// Distance inside a union of spheres (mm), positive inside. `spheres` holds x, y, z, r.
pub fn sphere_scalar(b: &Grid, spheres: &[f64]) -> Vec<f32> {
    let mut out = vec![-99.0f32; b.len()];
    for s in spheres.chunks_exact(4).filter(|s| s[3] > 0.0) {
        for k in 0..b.nz {
            for j in 0..b.ny {
                let (dy, dz) = (b.o[1] + j as f64 * b.h - s[1], b.o[2] + k as f64 * b.h - s[2]);
                for (i, v) in out[b.id(0, j, k)..][..b.nx].iter_mut().enumerate() {
                    let dx = b.o[0] + i as f64 * b.h - s[0];
                    let d = (s[3] - (dx * dx + dy * dy + dz * dz).sqrt()) as f32;
                    *v = v.max(d);
                }
            }
        }
    }
    out
}

/// Trilinear lookup of a box scalar; -99 outside the box.
#[inline]
pub fn sample_box(b: &Grid, s: &[f32], x: f64, y: f64, z: f64) -> f64 {
    let (fx, fy, fz) = ((x - b.o[0]) / b.h, (y - b.o[1]) / b.h, (z - b.o[2]) / b.h);
    let inside = fx >= 0.0
        && fy >= 0.0
        && fz >= 0.0
        && fx < (b.nx - 1) as f64
        && fy < (b.ny - 1) as f64
        && fz < (b.nz - 1) as f64;
    if !inside {
        return -99.0;
    }
    let (i, j, k) = (fx as usize, fy as usize, fz as usize);
    let (u, v, w) = (fx - i as f64, fy - j as f64, fz - k as f64);
    let o = b.id(i, j, k);
    let g = |o: usize| (1.0 - u) * s[o] as f64 + u * s[o + 1] as f64;
    let q = o + b.nx * b.ny;
    (1.0 - w) * ((1.0 - v) * g(o) + v * g(o + b.nx)) + w * ((1.0 - v) * g(q) + v * g(q + b.nx))
}

// ---------------------------------------------------------------------------------------------------------------
// Axon cable model
// ---------------------------------------------------------------------------------------------------------------

const N_NODES: usize = 21;
pub const N_COMP: usize = 2 * N_NODES - 1;
const V_REST: f64 = -0.084;
const GATE_N: usize = 4001;
const GATE_V0: f64 = -0.2;
const GATE_DV: f64 = 1e-4;

fn vtrap(x: f64, y: f64) -> f64 {
    if (x / y).abs() < 1e-6 {
        y
    } else {
        x / (1.0 - (-x / y).exp())
    }
}

/// Opening and closing rates of the m, h, n and s gates at 37 C.
fn gate_rates(v: f64) -> [(f64, f64); 4] {
    [
        (6.81e6 * vtrap(v + 0.0184, 0.0103), 3.15e5 * vtrap(-0.0227 - v, 0.00916)),
        (2.17e5 * vtrap(-0.111 - v, 0.011), 1.48e4 / (1.0 + ((-0.0288 - v) / 0.0134).exp())),
        (5.46e4 * vtrap(v + 0.0932, 0.0011), 9.71e4 * vtrap(-0.076 - v, 0.0105)),
        (8.34e3 * vtrap(v + 0.0125, 0.0236), 5.05e3 * vtrap(-0.0801 - v, 0.0218)),
    ]
}

/// Goldman-Hodgkin-Katz sodium current per unit m^3 h (A/m^2); concentrations in mol/m^3.
fn ghk(v: f64) -> f64 {
    let f = 96485.0;
    let u = v * (f / (8.314 * 310.15));
    let e = u.exp();
    let g = if u.abs() < 1e-6 { 1.0 } else { u / (e - 1.0) };
    7.04e-5 * f * g * (20.0 * e - 154.0)
}

pub struct Axon {
    pub internode_um: f64,
    node_area: f64,
    g_my: f64,
    c_my: f64,
    c_node: f64,
    g_a: f64,
    dt: f64,
    i_hold: f64,
    rest: [f64; 4],
    /// Per 0.1 mV: steady state and decay over dt of the four gates, then the sodium current.
    tab: Vec<[f64; 9]>,
}

impl Axon {
    pub fn new(diam_um: f64, dt_us: f64, node_ratio: f64) -> Axon {
        let um = 1e-6;
        let g_ratio = 0.74 * (1.0 - (-diam_um / 1.15).exp());
        let d = diam_um * g_ratio;
        let l = 146.0 * d.powf(1.12);
        let node_area = PI * node_ratio * d * um * um;
        let nl = diam_um * (1.0 - g_ratio) / (2.0 * 0.024);
        let my_area = PI * diam_um * um * l * um * (1.0 + g_ratio) / (2.0 * nl);
        let dt = dt_us * 1e-6;
        let tab = (0..GATE_N)
            .map(|i| {
                let v = GATE_V0 + i as f64 * GATE_DV;
                let mut t = [0.0; 9];
                for (k, (a, b)) in gate_rates(v).into_iter().enumerate() {
                    t[k] = a / (a + b);
                    t[4 + k] = (-dt * (a + b)).exp();
                }
                t[8] = ghk(v);
                t
            })
            .collect::<Vec<_>>();
        let i0 = ((V_REST - GATE_V0) / GATE_DV).round() as usize;
        let rest = [tab[i0][0], tab[i0][1], tab[i0][2], tab[i0][3]];
        Axon {
            internode_um: l,
            node_area,
            g_my: my_area * 5.0,
            c_my: my_area * 0.0005,
            c_node: node_area * 0.028,
            g_a: PI * (d * um) * (d * um) / (2.0 * l * um * 0.4),
            dt,
            // Constant current that holds the node at rest
            i_hold: rest[0].powi(3) * rest[1] * tab[i0][8],
            rest,
            tab,
        }
    }

    /// True when the pulse launches an action potential that reaches the second node from either end.
    pub fn fires(&self, ve: &[f64; N_COMP], pw_us: f64) -> bool {
        let Axon { node_area, g_my, c_my, c_node, g_a, dt, i_hold, .. } = *self;
        const LAST: usize = N_COMP - 1;
        const DET_A: usize = 4;
        const DET_B: usize = 2 * (N_NODES - 3);
        let mut drive = [0.0; N_COMP];
        for i in 0..N_COMP {
            let l = if i > 0 { ve[i - 1] - ve[i] } else { 0.0 };
            let r = if i < LAST { ve[i + 1] - ve[i] } else { 0.0 };
            drive[i] = g_a * (l + r);
        }
        let mut v = [V_REST; N_COMP];
        let mut gate = [self.rest; N_NODES];
        let (mut cp, mut dp) = ([0.0; N_COMP], [0.0; N_COMP]);
        let pw = pw_us * 1e-6;
        let steps = ((pw + 1.4e-3) / dt).ceil() as usize;
        let tab = &self.tab[..GATE_N];
        let b_my = c_my / dt + g_my + 2.0 * g_a;
        for step in 0..steps {
            let t0 = step as f64 * dt;
            let t1 = t0 + dt;
            // Charge-balanced pulse: cathodic phase, 0.4 ms gap, 10x longer phase at a tenth of the amplitude.
            let on = (t1.min(pw) - t0).max(0.0) / dt;
            let back = (t1 - t0.max(pw + 0.4e-3)).max(0.0) / dt;
            let amp = on - 0.1 * back;
            let (mut c_prev, mut d_prev) = (0.0, 0.0);
            for i in 0..N_COMP {
                let (b, mut rhs);
                if i & 1 == 1 {
                    b = b_my;
                    rhs = c_my / dt * v[i] + g_my * V_REST;
                } else {
                    let f = ((v[i] - GATE_V0) / GATE_DV).clamp(0.0, (GATE_N - 2) as f64);
                    let j = f as usize;
                    let u = f - j as f64;
                    let (lo, hi) = (&tab[j], &tab[j + 1]);
                    let mut t = [0.0; 9];
                    for k in 0..9 {
                        t[k] = lo[k] + u * (hi[k] - lo[k]);
                    }
                    let g = &mut gate[i >> 1];
                    for k in 0..4 {
                        g[k] = t[k] + (g[k] - t[k]) * t[4 + k];
                    }
                    let na = g[0] * g[0] * g[0] * g[1];
                    let i_na = na * t[8];
                    let d_na = na * (hi[8] - lo[8]) / GATE_DV;
                    let n2 = g[2] * g[2];
                    let g_k = 300.0 * n2 * n2 + 600.0 * g[3] + 400.0;
                    let g_lin = d_na.max(0.0);
                    let ends = if i == 0 || i == LAST { g_a } else { 2.0 * g_a };
                    b = c_node / dt + node_area * (g_k + g_lin) + ends;
                    rhs = c_node / dt * v[i] + node_area * (g_k * V_REST + g_lin * v[i] - i_na + i_hold);
                }
                rhs += amp * drive[i];
                let left = if i > 0 { g_a } else { 0.0 };
                let w = 1.0 / (b - left * c_prev);
                c_prev = if i < LAST { g_a * w } else { 0.0 };
                d_prev = (rhs + left * d_prev) * w;
                cp[i] = c_prev;
                dp[i] = d_prev;
            }
            v[LAST] = dp[LAST];
            for i in (0..LAST).rev() {
                v[i] = dp[i] + cp[i] * v[i + 1];
            }
            if v[DET_A] > -0.02 || v[DET_B] > -0.02 {
                return true;
            }
            if t0 > pw + 0.1e-3 && v.iter().step_by(2).all(|&x| x < -0.065) {
                return false;
            }
        }
        false
    }
}

pub struct BoundaryOpts {
    pub dy: f64,
    pub n_theta: usize,
    pub pad: f64,
    pub r_max: f64,
    pub tol: f64,
}

/// Axon-model VTA at one azimuth: for each height, the farthest radius at which a tangential axon fires. This is the
/// placement used by Astrom 2015 and Duffley 2019. Returns the radii and the number of axons simulated.
pub fn axon_boundary(
    f: &Field,
    phi: &[f64],
    axon: &Axon,
    pw_us: f64,
    o: &BoundaryOpts,
    it: usize,
) -> (Vec<f32>, usize) {
    let s = Sampler::new(f, phi);
    let nt = if f.nt == 1 { 1 } else { o.n_theta };
    let (st, ct) = (2.0 * PI * it as f64 / nt as f64).sin_cos();
    let half = axon.internode_um * 1e-3 / 2.0;
    let mut runs = 0;
    let mut sl = s.slice(0.0);
    let rows = ((f.top + 2.0 * o.pad) / o.dy).round() as usize + 1;
    let radii = (0..rows)
        .map(|j| {
            let y = -o.pad + j as f64 * o.dy;
            s.slice_into(y, &mut sl);
            let mut test = |r: f64| {
                let mut ve = [0.0; N_COMP];
                for (i, v) in ve.iter_mut().enumerate() {
                    let d = (i as f64 - (N_COMP / 2) as f64) * half;
                    *v = s.at(&sl, r * st + d * ct, r * ct - d * st);
                }
                runs += 1;
                axon.fires(&ve, pw_us)
            };
            let r_min = if y >= -0.05 { f.a + 0.1 } else { 0.1 };
            // Search from outside inward: right next to a strong cathode axons can be blocked, and those non-firing
            // sites sit inside the activated region.
            let (mut lo, mut hi) = (o.r_max, o.r_max);
            while lo > r_min && !test(lo) {
                hi = lo;
                lo -= 0.5;
            }
            if lo <= r_min {
                lo = r_min;
                if !test(lo) {
                    return 0.0;
                }
            }
            while hi - lo > o.tol {
                let c = 0.5 * (lo + hi);
                if test(c) {
                    lo = c
                } else {
                    hi = c
                }
            }
            (0.5 * (lo + hi)) as f32
        })
        .collect();
    (radii, runs)
}

/// Reference VTA as a box scalar: boundary radius minus radius (mm). `radii` is stored [azimuth][height].
pub fn boundary_scalar(b: &Grid, radii: &[f32], nt: usize, y0: f64, dy: f64) -> Vec<f32> {
    let rows = radii.len() / nt;
    let mut out = vec![0.0f32; b.len()];
    let mut ring = vec![0.0; nt];
    for j in 0..b.ny {
        let fy = (b.o[1] + j as f64 * b.h - y0) / dy;
        let j0 = fy.floor();
        let v = fy - j0;
        for (it, r) in ring.iter_mut().enumerate() {
            let at = |q: f64| if q < 0.0 || q >= rows as f64 { 0.0 } else { radii[it * rows + q as usize] as f64 };
            *r = (1.0 - v) * at(j0) + v * at(j0 + 1.0);
        }
        for k in 0..b.nz {
            let z = b.o[2] + k as f64 * b.h;
            for i in 0..b.nx {
                let x = b.o[0] + i as f64 * b.h;
                let rb = if nt == 1 {
                    ring[0]
                } else {
                    let mut f = x.atan2(z) / (2.0 * PI) * nt as f64;
                    if f < 0.0 {
                        f += nt as f64;
                    }
                    let t0 = f.floor();
                    let u = f - t0;
                    let w = |d: usize| ring[(t0 as usize + nt + d - 1) % nt];
                    let (p0, p1, p2, p3) = (w(0), w(1), w(2), w(3));
                    let bend = 2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + u * (3.0 * (p1 - p2) + p3 - p0);
                    (p1 + 0.5 * u * (p2 - p0 + u * bend)).max(0.0)
                };
                out[b.id(i, j, k)] = if rb > 0.02 { (rb - (x * x + z * z).sqrt()) as f32 } else { -99.0 };
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------
// Comparing two VTAs, and the surface of one
// ---------------------------------------------------------------------------------------------------------------

/// Counts of half-size voxels outside the shaft: inside `s`, inside `r`, inside both; and whether either touches the
/// edge of the box.
pub fn compare(b: &Grid, s: &[f32], r: &[f32]) -> ([u32; 3], bool) {
    const SUB: [f64; 2] = [0.25, 0.75];
    assert!(s.len() == b.len() && r.len() == b.len());
    let same = std::ptr::eq(s, r);
    let mut n = [0u32; 3];
    let mut clipped = false;
    let plane = b.nx * b.ny;
    // Eight sub-voxel values of one cell, bit = positive
    let bits = |v: &[f32], o: usize| -> u8 {
        let mut e = [[0.0f64; 2]; 4];
        for (q, e) in [o, o + b.nx, o + plane, o + plane + b.nx].into_iter().zip(e.iter_mut()) {
            for (u, e) in SUB.iter().zip(e.iter_mut()) {
                *e = (1.0 - u) * v[q] as f64 + u * v[q + 1] as f64;
            }
        }
        let mut m = 0;
        for (iw, w) in SUB.iter().enumerate() {
            for (iv, y) in SUB.iter().enumerate() {
                for iu in 0..2 {
                    let p = (1.0 - w) * ((1.0 - y) * e[0][iu] + y * e[1][iu])
                        + w * ((1.0 - y) * e[2][iu] + y * e[3][iu]);
                    m |= ((p > 0.0) as u8) << (iw * 4 + iv * 2 + iu);
                }
            }
        }
        m
    };
    let touched = |v: &[f32], o: usize| {
        [o, o + b.nx, o + plane, o + plane + b.nx].iter().any(|&q| v[q] > 0.0 || v[q + 1] > 0.0)
    };
    for k in 0..b.nz - 1 {
        for j in 0..b.ny - 1 {
            for i in 0..b.nx - 1 {
                let o = b.id(i, j, k);
                let (ts, tr) = (touched(s, o), !same && touched(r, o));
                if !ts && !tr {
                    continue;
                }
                clipped |= i == 0 || j == 0 || k == 0 || i == b.nx - 2 || j == b.ny - 2 || k == b.nz - 2;
                let p = if ts { bits(s, o) } else { 0 };
                let q = if same {
                    p
                } else if tr {
                    bits(r, o)
                } else {
                    0
                };
                // Leave out the shaft
                let mut keep = 0xffu8;
                for (iw, w) in SUB.iter().enumerate() {
                    for (iv, v) in SUB.iter().enumerate() {
                        for (iu, u) in SUB.iter().enumerate() {
                            let x = b.o[0] + (i as f64 + u) * b.h;
                            let y = b.o[1] + (j as f64 + v) * b.h;
                            let z = b.o[2] + (k as f64 + w) * b.h;
                            if y > 0.0 && x * x + z * z < b.a * b.a {
                                keep &= !(1 << (iw * 4 + iv * 2 + iu));
                            }
                        }
                    }
                }
                n[0] += (p & keep).count_ones();
                n[1] += (q & keep).count_ones();
                n[2] += (p & q & keep).count_ones();
            }
        }
    }
    (n, clipped)
}

/// Closed surface of a box scalar (naive surface nets), in lead-frame coordinates.
pub fn surface_mesh(b: &Grid, s: &[f32]) -> (Vec<f32>, Vec<u32>) {
    const EDGES: [(usize, usize); 12] =
        [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)];
    const NONE: u32 = u32::MAX;
    let mut vert = vec![NONE; b.len()];
    let (mut pos, mut tri) = (Vec::new(), Vec::new());
    let plane = b.nx * b.ny;
    let step = [1, b.nx, plane];
    for k in 0..b.nz - 1 {
        for j in 0..b.ny - 1 {
            for i in 0..b.nx - 1 {
                let o = b.id(i, j, k);
                let mut v = [0.0f64; 8];
                let mut mask = 0u32;
                for (c, v) in v.iter_mut().enumerate() {
                    *v = (s[o + (c & 1) + (c >> 1 & 1) * b.nx + (c >> 2) * plane] as f64).max(-3.0);
                    mask |= ((*v > 0.0) as u32) << c;
                }
                if mask == 0 || mask == 255 {
                    continue;
                }
                let (mut p, mut n) = ([0.0; 3], 0.0);
                for (a, c) in EDGES {
                    if (v[a] > 0.0) == (v[c] > 0.0) {
                        continue;
                    }
                    let t = v[a] / (v[a] - v[c]);
                    for (d, p) in p.iter_mut().enumerate() {
                        let (q0, q1) = ((a >> d & 1) as f64, (c >> d & 1) as f64);
                        *p += q0 + t * (q1 - q0);
                    }
                    n += 1.0;
                }
                vert[o] = (pos.len() / 3) as u32;
                for (d, c) in [i, j, k].into_iter().enumerate() {
                    pos.push((b.o[d] + (c as f64 + p[d] / n) * b.h) as f32);
                }
            }
        }
    }
    for k in 1..b.nz - 1 {
        for j in 1..b.ny - 1 {
            for i in 1..b.nx - 1 {
                let o = b.id(i, j, k);
                let p = s[o] > 0.0;
                for d in 0..3 {
                    if p == (s[o + step[d]] > 0.0) {
                        continue;
                    }
                    // The four cells around this grid edge, turning the same way for every axis
                    let (e, f) = (step[(d + 1) % 3], step[(d + 2) % 3]);
                    let q = [vert[o - e - f], vert[o - f], vert[o], vert[o - e]];
                    if q.contains(&NONE) {
                        continue;
                    }
                    let t = if p { [0, 1, 2, 0, 2, 3] } else { [0, 2, 1, 0, 3, 2] };
                    tri.extend(t.map(|c: usize| q[c]));
                }
            }
        }
    }
    (pos, tri)
}

// ---------------------------------------------------------------------------------------------------------------
// Overlap of placed VTAs with atlas points and streamlines
// ---------------------------------------------------------------------------------------------------------------

#[derive(Default)]
struct Shape {
    grid: Grid,
    scalar: Vec<f32>,
    /// The three lead axes in MNI space, then the tip and the box around the VTA.
    axes: [f64; 9],
    tip: [f64; 3],
    min: [f64; 3],
    max: [f64; 3],
}

impl Shape {
    #[inline]
    fn contains(&self, p: [f64; 3]) -> bool {
        for a in 0..3 {
            if p[a] < self.min[a] || p[a] > self.max[a] {
                return false;
            }
        }
        let (x, y, z) = (p[0] - self.tip[0], p[1] - self.tip[1], p[2] - self.tip[2]);
        let m = &self.axes;
        let q = |c: usize| m[c * 3] * x + m[c * 3 + 1] * y + m[c * 3 + 2] * z;
        sample_box(&self.grid, &self.scalar, q(0), q(1), q(2)) > 0.0
    }
}

// ---------------------------------------------------------------------------------------------------------------
// WebAssembly interface. Fields, potentials and axons stay on this side and are named by handle.
// ---------------------------------------------------------------------------------------------------------------

struct Slab<T>(Vec<Option<T>>);

impl<T> Slab<T> {
    fn add(&mut self, v: T) -> u32 {
        let i = self.0.iter().position(|s| s.is_none()).unwrap_or_else(|| {
            self.0.push(None);
            self.0.len() - 1
        });
        self.0[i] = Some(v);
        i as u32
    }
    fn get(&self, i: u32) -> &T {
        self.0[i as usize].as_ref().expect("released handle")
    }
}

struct Store {
    fields: Slab<Field>,
    phis: Slab<Vec<f64>>,
    axons: Slab<Axon>,
    points: Slab<Vec<f32>>,
    shapes: Vec<Shape>,
    grid: Grid,
    out_f32: Vec<f32>,
    out_u32: Vec<u32>,
    runs: usize,
}

thread_local! {
    static VTA: RefCell<Store> = const { RefCell::new(Store {
        fields: Slab(Vec::new()), phis: Slab(Vec::new()), axons: Slab(Vec::new()), points: Slab(Vec::new()),
        shapes: Vec::new(), grid: Grid { nx: 0, ny: 0, nz: 0, h: 0.0, o: [0.0; 3], a: 0.0 },
        out_f32: Vec::new(), out_u32: Vec::new(), runs: 0,
    }) };
}

fn with<R>(f: impl FnOnce(&mut Store) -> R) -> R {
    VTA.with(|s| f(&mut s.borrow_mut()))
}

unsafe fn slice<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if n == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(p, n)
    }
}

#[no_mangle]
pub extern "C" fn vta_out_f32() -> *const f32 {
    with(|s| s.out_f32.as_ptr())
}
#[no_mangle]
pub extern "C" fn vta_out_f32_len() -> usize {
    with(|s| s.out_f32.len())
}
#[no_mangle]
pub extern "C" fn vta_out_u32() -> *const u32 {
    with(|s| s.out_u32.as_ptr())
}
#[no_mangle]
pub extern "C" fn vta_out_u32_len() -> usize {
    with(|s| s.out_u32.len())
}

#[no_mangle]
pub extern "C" fn vta_field_new(
    radius: f64,
    contact_len: f64,
    spacing: f64,
    tip_offset: f64,
    levels: usize,
    seg_mask: u32,
    n_theta: usize,
    tol: f64,
) -> u32 {
    let f = Field::solve(&LeadSpec { radius, contact_len, spacing, tip_offset, levels, seg_mask }, n_theta, tol);
    with(|s| s.fields.add(f))
}
#[no_mangle]
pub extern "C" fn vta_field_free(h: u32) {
    with(|s| s.fields.0[h as usize] = None)
}
#[no_mangle]
pub extern "C" fn vta_field_nt(h: u32) -> usize {
    with(|s| s.fields.get(h).nt)
}
#[no_mangle]
pub extern "C" fn vta_field_unknowns(h: u32) -> usize {
    with(|s| s.fields.get(h).unknowns())
}
#[no_mangle]
pub extern "C" fn vta_field_iterations(h: u32) -> usize {
    with(|s| s.fields.get(h).iterations)
}
#[no_mangle]
pub extern "C" fn vta_field_cond(h: u32) -> *const f64 {
    with(|s| s.fields.get(h).cond.as_ptr())
}

/// Potential on the solver grid for the given contact voltages.
///
/// # Safety
/// `volts` must point to `n` readable values.
#[no_mangle]
pub unsafe extern "C" fn vta_phi_new(field: u32, volts: *const f64, n: usize) -> u32 {
    let v = slice(volts, n);
    with(|s| {
        let p = s.fields.get(field).compose(v);
        s.phis.add(p)
    })
}
#[no_mangle]
pub extern "C" fn vta_phi_free(h: u32) {
    with(|s| s.phis.0[h as usize] = None)
}
#[no_mangle]
pub extern "C" fn vta_phi_ptr(h: u32) -> *const f64 {
    with(|s| s.phis.get(h).as_ptr())
}

/// Potential at `n` points (x, y, z each).
///
/// # Safety
/// `xyz` must point to 3n readable values and `out` to n writable ones.
#[no_mangle]
pub unsafe extern "C" fn vta_sample(field: u32, phi: u32, xyz: *const f64, n: usize, out: *mut f64) {
    let (p, out) = (slice(xyz, 3 * n), std::slice::from_raw_parts_mut(out, n));
    with(|s| {
        let sm = Sampler::new(s.fields.get(field), s.phis.get(phi));
        let mut sl = sm.slice(0.0);
        for (q, o) in p.chunks_exact(3).zip(out) {
            if q[1] != sl.y {
                sm.slice_into(q[1], &mut sl);
            }
            *o = sm.at(&sl, q[0], q[2]);
        }
    })
}

/// Box used by the following calls.
#[no_mangle]
pub extern "C" fn vta_box(nx: usize, ny: usize, nz: usize, h: f64, ox: f64, oy: f64, oz: f64, a: f64) {
    with(|s| s.grid = Grid { nx, ny, nz, h, o: [ox, oy, oz], a })
}
#[no_mangle]
pub extern "C" fn vta_unit_map(field: u32, phi: u32, activating: u32) {
    with(|s| s.out_f32 = unit_map(s.fields.get(field), s.phis.get(phi), &s.grid, activating != 0))
}
/// ln(map * k): positive where the threshold is exceeded.
///
/// # Safety
/// `map` must point to `n` readable values.
#[no_mangle]
pub unsafe extern "C" fn vta_threshold(map: *const f32, n: usize, k: f64) {
    let m = slice(map, n);
    with(|s| s.out_f32 = m.iter().map(|&v| (v as f64 * k).max(1e-9).ln() as f32).collect())
}
/// # Safety
/// `spheres` must point to 4n readable values.
#[no_mangle]
pub unsafe extern "C" fn vta_spheres(spheres: *const f64, n: usize) {
    let v = slice(spheres, 4 * n);
    with(|s| s.out_f32 = sphere_scalar(&s.grid, v))
}

#[no_mangle]
pub extern "C" fn vta_axon_new(diam_um: f64, dt_us: f64, node_ratio: f64) -> u32 {
    with(|s| s.axons.add(Axon::new(diam_um, dt_us, node_ratio)))
}
#[no_mangle]
pub extern "C" fn vta_axon_free(h: u32) {
    with(|s| s.axons.0[h as usize] = None)
}
/// # Safety
/// `ve` must point to 41 readable values.
#[no_mangle]
pub unsafe extern "C" fn vta_axon_fires(h: u32, ve: *const f64, pw_us: f64) -> u32 {
    let ve: &[f64; N_COMP] = slice(ve, N_COMP).try_into().unwrap();
    with(|s| s.axons.get(h).fires(ve, pw_us) as u32)
}
/// Boundary radii of one azimuth.
#[no_mangle]
pub extern "C" fn vta_axon_boundary(
    field: u32,
    phi: u32,
    axon: u32,
    pw_us: f64,
    dy: f64,
    n_theta: usize,
    pad: f64,
    r_max: f64,
    tol: f64,
    it: usize,
) {
    with(|s| {
        let o = BoundaryOpts { dy, n_theta, pad, r_max, tol };
        (s.out_f32, s.runs) = axon_boundary(s.fields.get(field), s.phis.get(phi), s.axons.get(axon), pw_us, &o, it);
    })
}
#[no_mangle]
pub extern "C" fn vta_axon_runs() -> usize {
    with(|s| s.runs)
}
/// # Safety
/// `radii` must point to `n` readable values.
#[no_mangle]
pub unsafe extern "C" fn vta_boundary_scalar(radii: *const f32, n: usize, nt: usize, y0: f64, dy: f64) {
    let r = slice(radii, n);
    with(|s| s.out_f32 = boundary_scalar(&s.grid, r, nt, y0, dy))
}

/// Counts go to the u32 output. Pass the same pointer twice for the volume of one VTA.
///
/// # Safety
/// Both pointers must cover the box.
#[no_mangle]
pub unsafe extern "C" fn vta_compare(a: *const f32, r: *const f32) -> u32 {
    with(|s| {
        let n = s.grid.len();
        let (c, clipped) = compare(&s.grid, slice(a, n), slice(r, n));
        s.out_u32 = c.to_vec();
        clipped as u32
    })
}
/// # Safety
/// `v` must cover the box.
#[no_mangle]
pub unsafe extern "C" fn vta_surface(v: *const f32) {
    with(|s| (s.out_f32, s.out_u32) = surface_mesh(&s.grid, slice(v, s.grid.len())))
}

/// Keep a copy of atlas points (x, y, z each) for later overlap tests.
///
/// # Safety
/// `p` must point to 3n readable values.
#[no_mangle]
pub unsafe extern "C" fn overlap_points_new(p: *const f32, n: usize) -> u32 {
    let v = slice(p, 3 * n).to_vec();
    with(|s| s.points.add(v))
}
#[no_mangle]
pub extern "C" fn overlap_points_free(h: u32) {
    with(|s| s.points.0[h as usize] = None)
}
/// Place the VTA scalar `v` of the current box at `slot`. `pose` holds the three lead axes, tip, box min and box max.
///
/// # Safety
/// `v` must cover the box and `pose` must point to 18 readable values.
#[no_mangle]
pub unsafe extern "C" fn overlap_shape_set(slot: usize, v: *const f32, pose: *const f64) {
    let p = slice(pose, 18);
    with(|s| {
        let grid = s.grid;
        while s.shapes.len() <= slot {
            s.shapes.push(Shape::default());
        }
        let sh = &mut s.shapes[slot];
        sh.grid = grid;
        sh.scalar.clear();
        sh.scalar.extend_from_slice(slice(v, grid.len()));
        sh.axes.copy_from_slice(&p[..9]);
        sh.tip.copy_from_slice(&p[9..12]);
        sh.min.copy_from_slice(&p[12..15]);
        sh.max.copy_from_slice(&p[15..18]);
    })
}
#[no_mangle]
pub extern "C" fn overlap_contains(slot: usize, x: f64, y: f64, z: f64) -> u32 {
    with(|s| s.shapes[slot].contains([x, y, z]) as u32)
}
/// Groups of `per` points with at least one point inside any shape whose bit is set in `mask`. Returns their number
/// and leaves their indices in the u32 output. `per` = 1 counts points.
#[no_mangle]
pub extern "C" fn overlap_hits(points: u32, per: usize, mask: u32) -> usize {
    with(|s| {
        let on = |i: &usize| mask >> i & 1 == 1;
        let shapes: Vec<&Shape> = (0..s.shapes.len()).filter(on).map(|i| &s.shapes[i]).collect();
        let hits: Vec<u32> = s
            .points
            .get(points)
            .chunks_exact(3 * per)
            .enumerate()
            .filter(|(_, g)| {
                g.chunks_exact(3).any(|p| {
                    let p = [p[0] as f64, p[1] as f64, p[2] as f64];
                    shapes.iter().any(|v| v.contains(p))
                })
            })
            .map(|(i, _)| i as u32)
            .collect();
        s.out_u32 = hits;
        s.out_u32.len()
    })
}
