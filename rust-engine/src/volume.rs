//! Core 3D neuroimaging volume, affine math, trilinear interpolation,
//! 3D separable Gaussian smoothing, warp-field integration, and similarity metrics.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryOrder {
    /// Fortran order: idx = x + nx * (y + ny * z) (NIfTI, DICOM, NRRD, MGH)
    F,
    /// C order: idx = x * ny * nz + y * nz + z (MNI cache, synthetic)
    C,
}

#[derive(Clone, Debug)]
pub struct Volume {
    pub shape: [usize; 3],
    pub spacing: [f64; 3],
    pub affine: [f64; 16],
    pub inv_affine: [f64; 16],
    pub data: Vec<f32>,
    pub order: MemoryOrder,
    pub min: f32,
    pub max: f32,
    pub p2: f32,
    pub p98: f32,
    /// Set for a skull-stripped template: the region where it says something about the patient.
    pub shell: Option<ShellMask>,
}

#[derive(Clone, Debug)]
pub struct WarpField {
    pub dx: Vec<f32>,
    pub dy: Vec<f32>,
    pub dz: Vec<f32>,
    pub n: usize,
    pub center: [f64; 3],
    pub spacing: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Roi3D {
    pub xmin: f64,
    pub xmax: f64,
    pub ymin: f64,
    pub ymax: f64,
    pub zmin: f64,
    pub zmax: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct AffineParams {
    pub tx: f64,
    pub ty: f64,
    pub tz: f64,
    pub rx: f64,
    pub ry: f64,
    pub rz: f64,
    pub sx: f64,
    pub sy: f64,
    pub sz: f64,
    pub shxy: f64,
    pub shxz: f64,
    pub shyz: f64,
    pub cx: f64,
    pub cy: f64,
    pub cz: f64,
}

impl Default for AffineParams {
    fn default() -> Self {
        Self {
            tx: 0.0, ty: 0.0, tz: 0.0,
            rx: 0.0, ry: 0.0, rz: 0.0,
            sx: 1.0, sy: 1.0, sz: 1.0,
            shxy: 0.0, shxz: 0.0, shyz: 0.0,
            cx: 0.0, cy: 0.0, cz: 0.0,
        }
    }
}

#[inline]
pub fn mat4_identity() -> [f64; 16] {
    [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

#[inline]
pub fn mat4_mul(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let mut out = [0.0f64; 16];
    for r in 0..4 {
        let r4 = r * 4;
        for c in 0..4 {
            out[r4 + c] = a[r4] * b[c]
                + a[r4 + 1] * b[4 + c]
                + a[r4 + 2] * b[8 + c]
                + a[r4 + 3] * b[12 + c];
        }
    }
    out
}

pub fn mat4_invert(m: &[f64; 16]) -> [f64; 16] {
    let mut a = *m;
    let mut inv = mat4_identity();
    for col in 0..4 {
        let mut pivot_row = col;
        let mut max_val = a[col * 4 + col].abs();
        for r in (col + 1)..4 {
            let v = a[r * 4 + col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = r;
            }
        }
        if max_val < 1e-12 {
            return mat4_identity();
        }
        if pivot_row != col {
            for c in 0..4 {
                a.swap(col * 4 + c, pivot_row * 4 + c);
                inv.swap(col * 4 + c, pivot_row * 4 + c);
            }
        }
        let diag = a[col * 4 + col];
        for c in 0..4 {
            a[col * 4 + c] /= diag;
            inv[col * 4 + c] /= diag;
        }
        for r in 0..4 {
            if r == col {
                continue;
            }
            let f = a[r * 4 + col];
            for c in 0..4 {
                a[r * 4 + c] -= f * a[col * 4 + c];
                inv[r * 4 + c] -= f * inv[col * 4 + c];
            }
        }
    }
    inv
}

pub fn build_affine_mat(p: &AffineParams) -> [f64; 16] {
    let deg = std::f64::consts::PI / 180.0;
    let (sxr, cxr) = (p.rx * deg).sin_cos();
    let (syr, cyr) = (p.ry * deg).sin_cos();
    let (szr, czr) = (p.rz * deg).sin_cos();

    let rx = [
        1.0, 0.0, 0.0, 0.0,
        0.0, cxr, -sxr, 0.0,
        0.0, sxr, cxr, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    let ry = [
        cyr, 0.0, syr, 0.0,
        0.0, 1.0, 0.0, 0.0,
        -syr, 0.0, cyr, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    let rz = [
        czr, -szr, 0.0, 0.0,
        szr, czr, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    let s = [
        p.sx, p.shxy, p.shxz, 0.0,
        0.0, p.sy, p.shyz, 0.0,
        0.0, 0.0, p.sz, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    let r = mat4_mul(&rz, &mat4_mul(&ry, &rx));
    let mut rs = mat4_mul(&r, &s);
    rs[3] = p.tx + p.cx - (rs[0] * p.cx + rs[1] * p.cy + rs[2] * p.cz);
    rs[7] = p.ty + p.cy - (rs[4] * p.cx + rs[5] * p.cy + rs[6] * p.cz);
    rs[11] = p.tz + p.cz - (rs[8] * p.cx + rs[9] * p.cy + rs[10] * p.cz);
    rs
}

#[inline]
pub fn transform_pt(m: &[f64; 16], x: f64, y: f64, z: f64) -> [f64; 3] {
    [
        m[0] * x + m[1] * y + m[2] * z + m[3],
        m[4] * x + m[5] * y + m[6] * z + m[7],
        m[8] * x + m[9] * y + m[10] * z + m[11],
    ]
}

impl Volume {
    pub fn from_raw(
        shape: [usize; 3],
        spacing: [f64; 3],
        affine: [f64; 16],
        data: Vec<f32>,
        order: MemoryOrder,
        p2: f32,
        p98: f32,
        min: f32,
        max: f32,
    ) -> Self {
        let inv_affine = mat4_invert(&affine);
        Self {
            shape,
            spacing,
            affine,
            inv_affine,
            data,
            order,
            min,
            max,
            p2,
            p98,
            shell: None,
        }
    }

    pub fn from_raw_auto_stats(
        shape: [usize; 3],
        spacing: [f64; 3],
        affine: [f64; 16],
        data: Vec<f32>,
        order: MemoryOrder,
    ) -> Self {
        let step = (data.len() / 25000).max(1);
        let mut samples = Vec::with_capacity(26000);
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut i = 0;
        while i < data.len() {
            let v = data[i];
            if v.is_finite() {
                if v < min { min = v; }
                if v > max { max = v; }
                if v > 0.0 { samples.push(v); }
            }
            i += step;
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p2 = if !samples.is_empty() {
            samples[(samples.len() as f64 * 0.02) as usize]
        } else {
            min
        };
        let p98 = if !samples.is_empty() {
            samples[((samples.len() as f64 * 0.98) as usize).min(samples.len() - 1)]
        } else {
            max
        };
        Self::from_raw(shape, spacing, affine, data, order, p2, p98, min, max)
    }

    #[inline(always)]
    pub fn sample_world(&self, wx: f64, wy: f64, wz: f64) -> f32 {
        let m = &self.inv_affine;
        let fx = m[0] * wx + m[1] * wy + m[2] * wz + m[3];
        let fy = m[4] * wx + m[5] * wy + m[6] * wz + m[7];
        let fz = m[8] * wx + m[9] * wy + m[10] * wz + m[11];
        self.sample_voxel(fx, fy, fz)
    }

    /// Trilinear value at a voxel position, 0 outside the volume.
    #[inline(always)]
    pub fn sample_voxel(&self, fx: f64, fy: f64, fz: f64) -> f32 {
        let [nx, ny, nz] = self.shape;
        if fx < 0.0 || fy < 0.0 || fz < 0.0 {
            return 0.0;
        }
        let x0 = fx as usize;
        let y0 = fy as usize;
        let z0 = fz as usize;
        if x0 + 1 >= nx || y0 + 1 >= ny || z0 + 1 >= nz {
            return 0.0;
        }
        let tx = (fx - x0 as f64) as f32;
        let ty = (fy - y0 as f64) as f32;
        let tz = (fz - z0 as f64) as f32;
        let d = &self.data;

        match self.order {
            MemoryOrder::F => {
                let nxy = nx * ny;
                let i000 = x0 + nx * y0 + nxy * z0;
                let c00 = d[i000] * (1.0 - tx) + d[i000 + 1] * tx;
                let c10 = d[i000 + nx] * (1.0 - tx) + d[i000 + nx + 1] * tx;
                let c01 = d[i000 + nxy] * (1.0 - tx) + d[i000 + nxy + 1] * tx;
                let c11 = d[i000 + nx + nxy] * (1.0 - tx) + d[i000 + nx + nxy + 1] * tx;
                let c0 = c00 * (1.0 - ty) + c10 * ty;
                let c1 = c01 * (1.0 - ty) + c11 * ty;
                c0 * (1.0 - tz) + c1 * tz
            }
            MemoryOrder::C => {
                let nyz = ny * nz;
                let i000 = x0 * nyz + y0 * nz + z0;
                let c00 = d[i000] * (1.0 - tz) + d[i000 + 1] * tz;
                let c10 = d[i000 + nz] * (1.0 - tz) + d[i000 + nz + 1] * tz;
                let c01 = d[i000 + nyz] * (1.0 - tz) + d[i000 + nyz + 1] * tz;
                let c11 = d[i000 + nyz + nz] * (1.0 - tz) + d[i000 + nyz + nz + 1] * tz;
                let c0 = c00 * (1.0 - ty) + c10 * ty;
                let c1 = c01 * (1.0 - ty) + c11 * ty;
                c0 * (1.0 - tx) + c1 * tx
            }
        }
    }

    /// Trilinear sample directly in continuous voxel coordinates; returns `None` outside `[0, shape - 1]`.
    #[inline(always)]
    pub fn sample_voxel_checked(&self, fx: f64, fy: f64, fz: f64) -> Option<f32> {
        let [nx, ny, nz] = self.shape;
        if fx < 0.0 || fy < 0.0 || fz < 0.0 || fx > (nx - 1) as f64 || fy > (ny - 1) as f64 || fz > (nz - 1) as f64 {
            return None;
        }
        let x0 = (fx as usize).min(nx.saturating_sub(2));
        let y0 = (fy as usize).min(ny.saturating_sub(2));
        let z0 = (fz as usize).min(nz.saturating_sub(2));
        let tx = (fx - x0 as f64) as f32;
        let ty = (fy - y0 as f64) as f32;
        let tz = (fz - z0 as f64) as f32;
        let d = &self.data;
        Some(match self.order {
            MemoryOrder::F => {
                let nxy = nx * ny;
                let i000 = x0 + nx * y0 + nxy * z0;
                let c00 = d[i000] * (1.0 - tx) + d[i000 + 1] * tx;
                let c10 = d[i000 + nx] * (1.0 - tx) + d[i000 + nx + 1] * tx;
                let c01 = d[i000 + nxy] * (1.0 - tx) + d[i000 + nxy + 1] * tx;
                let c11 = d[i000 + nx + nxy] * (1.0 - tx) + d[i000 + nx + nxy + 1] * tx;
                let c0 = c00 * (1.0 - ty) + c10 * ty;
                let c1 = c01 * (1.0 - ty) + c11 * ty;
                c0 * (1.0 - tz) + c1 * tz
            }
            MemoryOrder::C => {
                let nyz = ny * nz;
                let i000 = x0 * nyz + y0 * nz + z0;
                let c00 = d[i000] * (1.0 - tz) + d[i000 + 1] * tz;
                let c10 = d[i000 + nz] * (1.0 - tz) + d[i000 + nz + 1] * tz;
                let c01 = d[i000 + nyz] * (1.0 - tz) + d[i000 + nyz + 1] * tz;
                let c11 = d[i000 + nyz + nz] * (1.0 - tz) + d[i000 + nyz + nz + 1] * tz;
                let c0 = c00 * (1.0 - ty) + c10 * ty;
                let c1 = c01 * (1.0 - ty) + c11 * ty;
                c0 * (1.0 - tx) + c1 * tx
            }
        })
    }

    /// Trilinear sample that reports out-of-FOV positions as `None` (instead of 0).
    #[inline(always)]
    pub fn sample_world_checked(&self, wx: f64, wy: f64, wz: f64) -> Option<f32> {
        let m = &self.inv_affine;
        let fx = m[0] * wx + m[1] * wy + m[2] * wz + m[3];
        let fy = m[4] * wx + m[5] * wy + m[6] * wz + m[7];
        let fz = m[8] * wx + m[9] * wy + m[10] * wz + m[11];
        self.sample_voxel_checked(fx, fy, fz)
    }

    pub fn estimate_centroid(&self) -> [f64; 3] {
        self.estimate_centroid_impl(false)
    }

    /// Estimate intracranial head center-of-mass with automatic 150 mm superior-apex
    /// (`robustfov`-style) neck cropping so full-neck clinical T1/CT scans align cleanly
    /// onto cropped MNI152 brain templates without inferior neck-pull bias.
    pub fn estimate_head_centroid(&self) -> [f64; 3] {
        self.estimate_centroid_impl(true)
    }

    fn estimate_centroid_impl(&self, neck_crop: bool) -> [f64; 3] {
        let [nx, ny, nz] = self.shape;
        let step = (nx.max(ny).max(nz) / 40).max(1);
        let thr = self.p2 + (self.p98 - self.p2) * 0.18;
        let a = &self.affine;
        let mut pts: Vec<[f64; 3]> = Vec::with_capacity(4096);
        let mut x = 0;
        while x < nx {
            let mut y = 0;
            while y < ny {
                let mut z = 0;
                while z < nz {
                    let idx = match self.order {
                        MemoryOrder::F => x + nx * (y + ny * z),
                        MemoryOrder::C => x * ny * nz + y * nz + z,
                    };
                    let v = self.data[idx];
                    if v > thr && v < 1800.0 {
                        let xf = x as f64;
                        let yf = y as f64;
                        let zf = z as f64;
                        let wx = a[0] * xf + a[1] * yf + a[2] * zf + a[3];
                        let wy = a[4] * xf + a[5] * yf + a[6] * zf + a[7];
                        let wz = a[8] * xf + a[9] * yf + a[10] * zf + a[11];
                        pts.push([wx, wy, wz]);
                    }
                    z += step;
                }
                y += step;
            }
            x += step;
        }
        if pts.is_empty() {
            return [0.0, 0.0, 0.0];
        }
        let z_cut = if neck_crop {
            let mut zs: Vec<f64> = pts.iter().map(|p| p[2]).collect();
            zs.sort_by(|u, v| u.partial_cmp(v).unwrap_or(std::cmp::Ordering::Equal));
            let z_top = zs[((zs.len() - 1) as f64 * 0.995) as usize];
            let z_min = zs[0];
            if z_top - z_min > 155.0 {
                z_top - 150.0
            } else {
                f64::NEG_INFINITY
            }
        } else {
            f64::NEG_INFINITY
        };

        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sz = 0.0;
        let mut w_sum = 0.0;
        for p in &pts {
            if p[2] >= z_cut {
                sx += p[0];
                sy += p[1];
                sz += p[2];
                w_sum += 1.0;
            }
        }
        if w_sum > 0.0 {
            [sx / w_sum, sy / w_sum, sz / w_sum]
        } else {
            [0.0, 0.0, 0.0]
        }
    }
}

impl WarpField {
    pub fn zeros(n: usize, center: [f64; 3], spacing: f64) -> Self {
        let n_vox = n * n * n;
        Self {
            dx: vec![0.0; n_vox],
            dy: vec![0.0; n_vox],
            dz: vec![0.0; n_vox],
            n,
            center,
            spacing,
        }
    }

    #[inline(always)]
    pub fn sample_world(&self, wx: f64, wy: f64, wz: f64) -> [f64; 3] {
        let n = self.n;
        let half = (n as f64 - 1.0) * 0.5;
        let fx = (wx - self.center[0]) / self.spacing + half;
        let fy = (wy - self.center[1]) / self.spacing + half;
        let fz = (wz - self.center[2]) / self.spacing + half;
        if fx <= 0.0 || fy <= 0.0 || fz <= 0.0 || fx >= (n - 1) as f64 || fy >= (n - 1) as f64 || fz >= (n - 1) as f64 {
            return [0.0, 0.0, 0.0];
        }
        [
            trilinear_grid_3d(&self.dx, n, fx as f32, fy as f32, fz as f32) as f64,
            trilinear_grid_3d(&self.dy, n, fx as f32, fy as f32, fz as f32) as f64,
            trilinear_grid_3d(&self.dz, n, fx as f32, fy as f32, fz as f32) as f64,
        ]
    }

    pub fn compute_stats(&self) -> (f64, f64) {
        let n = self.n;
        let half = (n as f64 - 1.0) * 0.5;
        let nn = n * n;
        let mut max_disp = 0.0f64;
        let mut sub_sum = 0.0f64;
        let mut sub_cnt = 0usize;
        for ix in 0..n {
            for iy in 0..n {
                let base = ix * nn + iy * n;
                for iz in 0..n {
                    let idx = base + iz;
                    let mag = ((self.dx[idx] as f64).powi(2)
                        + (self.dy[idx] as f64).powi(2)
                        + (self.dz[idx] as f64).powi(2))
                    .sqrt();
                    if mag > max_disp {
                        max_disp = mag;
                    }
                    if (ix as f64 - half).abs() <= 12.0
                        && (iy as f64 - half).abs() <= 12.0
                        && (iz as f64 - half).abs() <= 12.0
                    {
                        sub_sum += mag;
                        sub_cnt += 1;
                    }
                }
            }
        }
        let mean_sub = sub_sum / sub_cnt.max(1) as f64;
        (
            (max_disp * 10.0).round() / 10.0,
            (mean_sub * 100.0).round() / 100.0,
        )
    }
}

#[inline(always)]
pub fn trilinear_grid_3d(arr: &[f32], n: usize, x: f32, y: f32, z: f32) -> f32 {
    let max_c = (n as f32) - 1.0001;
    let cx = x.clamp(0.0, max_c);
    let cy = y.clamp(0.0, max_c);
    let cz = z.clamp(0.0, max_c);
    let x0 = cx as usize;
    let y0 = cy as usize;
    let z0 = cz as usize;
    let tx = cx - x0 as f32;
    let ty = cy - y0 as f32;
    let tz = cz - z0 as f32;
    let nn = n * n;
    let i000 = x0 * nn + y0 * n + z0;
    let c00 = arr[i000] * (1.0 - tz) + arr[i000 + 1] * tz;
    let c10 = arr[i000 + n] * (1.0 - tz) + arr[i000 + n + 1] * tz;
    let c01 = arr[i000 + nn] * (1.0 - tz) + arr[i000 + nn + 1] * tz;
    let c11 = arr[i000 + nn + n] * (1.0 - tz) + arr[i000 + nn + n + 1] * tz;
    let c0 = c00 * (1.0 - ty) + c10 * ty;
    let c1 = c01 * (1.0 - ty) + c11 * ty;
    c0 * (1.0 - tx) + c1 * tx
}

/// Fast separable 3D Gaussian filter on an N^3 C-ordered volume.
pub fn gaussian_smooth_3d(data: &mut [f32], n: usize, sigma: f32) {
    if sigma <= 0.15 {
        return;
    }
    let radius = (sigma * 2.5).ceil().max(1.0) as usize;
    let klen = 2 * radius + 1;
    let mut kernel = vec![0.0f32; klen];
    let inv2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut ksum = 0.0f32;
    for k in 0..klen {
        let d = (k as isize - radius as isize) as f32;
        let w = (-d * d * inv2s2).exp();
        kernel[k] = w;
        ksum += w;
    }
    for w in &mut kernel {
        *w /= ksum;
    }

    let nn = n * n;
    let mut tmp = vec![0.0f32; n * nn];

    // Pass Z
    for x in 0..n {
        for y in 0..n {
            let base = x * nn + y * n;
            for z in 0..n {
                let mut acc = 0.0f32;
                for k in 0..klen {
                    let zz = (z as isize + k as isize - radius as isize).clamp(0, (n - 1) as isize) as usize;
                    acc += data[base + zz] * kernel[k];
                }
                tmp[base + z] = acc;
            }
        }
    }
    // Pass Y
    for x in 0..n {
        let xbase = x * nn;
        for y in 0..n {
            for z in 0..n {
                let mut acc = 0.0f32;
                for k in 0..klen {
                    let yy = (y as isize + k as isize - radius as isize).clamp(0, (n - 1) as isize) as usize;
                    acc += tmp[xbase + yy * n + z] * kernel[k];
                }
                data[xbase + y * n + z] = acc;
            }
        }
    }
    // Pass X
    for x in 0..n {
        for y in 0..n {
            let yz = y * n;
            for z in 0..n {
                let mut acc = 0.0f32;
                for k in 0..klen {
                    let xx = (x as isize + k as isize - radius as isize).clamp(0, (n - 1) as isize) as usize;
                    acc += data[xx * nn + yz + z] * kernel[k];
                }
                tmp[x * nn + yz + z] = acc;
            }
        }
    }
    data.copy_from_slice(&tmp);
}

/// Downsample an N^3 grid to (N/2)^3 via 2x2x2 box averaging.
pub fn downsample_3d_half(src: &[f32], n: usize) -> (Vec<f32>, usize) {
    let m = (n / 2).max(4);
    let mut dst = vec![0.0f32; m * m * m];
    let nn = n * n;
    let mm = m * m;
    for x in 0..m {
        let x0 = (2 * x).min(n - 1);
        let x1 = (2 * x + 1).min(n - 1);
        for y in 0..m {
            let y0 = (2 * y).min(n - 1);
            let y1 = (2 * y + 1).min(n - 1);
            for z in 0..m {
                let z0 = (2 * z).min(n - 1);
                let z1 = (2 * z + 1).min(n - 1);
                let s = src[x0 * nn + y0 * n + z0]
                    + src[x0 * nn + y0 * n + z1]
                    + src[x0 * nn + y1 * n + z0]
                    + src[x0 * nn + y1 * n + z1]
                    + src[x1 * nn + y0 * n + z0]
                    + src[x1 * nn + y0 * n + z1]
                    + src[x1 * nn + y1 * n + z0]
                    + src[x1 * nn + y1 * n + z1];
                dst[x * mm + y * m + z] = s * 0.125;
            }
        }
    }
    (dst, m)
}

/// Upsample a displacement field from M^3 -> N^3 with exact cell-center alignment
/// (coarse voxel `c` of `2x2x2` box-downsampled grid sits at fine coordinate `2*c + 0.5`).
pub fn upsample_field_3d(src: &[f32], m: usize, n: usize, scale_factor: f32) -> Vec<f32> {
    let mut dst = vec![0.0f32; n * n * n];
    let nn = n * n;
    let ratio = (m as f32) / (n as f32).max(1.0);
    let max_c = (m as f32 - 1.0).max(0.0);
    for x in 0..n {
        let fx = ((x as f32 + 0.5) * ratio - 0.5).clamp(0.0, max_c);
        for y in 0..n {
            let fy = ((y as f32 + 0.5) * ratio - 0.5).clamp(0.0, max_c);
            let base = x * nn + y * n;
            for z in 0..n {
                let fz = ((z as f32 + 0.5) * ratio - 0.5).clamp(0.0, max_c);
                dst[base + z] = trilinear_grid_3d(src, m, fx, fy, fz) * scale_factor;
            }
        }
    }
    dst
}

/// Warp an N^3 scalar image by a voxel-unit displacement field (ux, uy, uz).
pub fn warp_image_3d(img: &[f32], ux: &[f32], uy: &[f32], uz: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n * n * n];
    let nn = n * n;
    for x in 0..n {
        for y in 0..n {
            let base = x * nn + y * n;
            for z in 0..n {
                let idx = base + z;
                out[idx] = trilinear_grid_3d(
                    img,
                    n,
                    x as f32 + ux[idx],
                    y as f32 + uy[idx],
                    z as f32 + uz[idx],
                );
            }
        }
    }
    out
}

/// Compose two displacement fields: out(x) = u(x) + v(x + u(x)).
pub fn compose_fields_3d(
    ux: &[f32], uy: &[f32], uz: &[f32],
    vx: &[f32], vy: &[f32], vz: &[f32],
    n: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let nv = n * n * n;
    let mut ox = vec![0.0f32; nv];
    let mut oy = vec![0.0f32; nv];
    let mut oz = vec![0.0f32; nv];
    let nn = n * n;
    for x in 0..n {
        for y in 0..n {
            let base = x * nn + y * n;
            for z in 0..n {
                let idx = base + z;
                let px = x as f32 + ux[idx];
                let py = y as f32 + uy[idx];
                let pz = z as f32 + uz[idx];
                ox[idx] = ux[idx] + trilinear_grid_3d(vx, n, px, py, pz);
                oy[idx] = uy[idx] + trilinear_grid_3d(vy, n, px, py, pz);
                oz[idx] = uz[idx] + trilinear_grid_3d(vz, n, px, py, pz);
            }
        }
    }
    (ox, oy, oz)
}

/// Fixed-point inversion of a smooth diffeomorphic displacement field: inv(x) = -u(x + inv(x)).
pub fn invert_field_3d(
    ux: &[f32], uy: &[f32], uz: &[f32],
    n: usize,
    iters: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let nv = n * n * n;
    let mut ix = vec![0.0f32; nv];
    let mut iy = vec![0.0f32; nv];
    let mut iz = vec![0.0f32; nv];
    let nn = n * n;
    for _ in 0..iters {
        let mut nx = vec![0.0f32; nv];
        let mut ny = vec![0.0f32; nv];
        let mut nz = vec![0.0f32; nv];
        for x in 0..n {
            for y in 0..n {
                let base = x * nn + y * n;
                for z in 0..n {
                    let idx = base + z;
                    let px = x as f32 + ix[idx];
                    let py = y as f32 + iy[idx];
                    let pz = z as f32 + iz[idx];
                    nx[idx] = -trilinear_grid_3d(ux, n, px, py, pz);
                    ny[idx] = -trilinear_grid_3d(uy, n, px, py, pz);
                    nz[idx] = -trilinear_grid_3d(uz, n, px, py, pz);
                }
            }
        }
        ix = nx;
        iy = ny;
        iz = nz;
    }
    (ix, iy, iz)
}

/// Scaling-and-squaring integration of stationary velocity field (SVF) -> diffeomorphism.
pub fn integrate_svf_3d(
    v0: &[f32], v1: &[f32], v2: &[f32],
    n: usize,
    steps: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let scale = 1.0f32 / (1u32 << steps) as f32;
    let mut u0: Vec<f32> = v0.iter().map(|&v| v * scale).collect();
    let mut u1: Vec<f32> = v1.iter().map(|&v| v * scale).collect();
    let mut u2: Vec<f32> = v2.iter().map(|&v| v * scale).collect();
    for _ in 0..steps {
        let (n0, n1, n2) = compose_fields_3d(&u0, &u1, &u2, &u0, &u1, &u2, n);
        u0 = n0;
        u1 = n1;
        u2 = n2;
    }
    (u0, u1, u2)
}

/// Residual offset (mm) between two registered scans: how far the similarity peak on a fresh set of sample points
/// lies from the current solution.
pub fn residual_shift_mm(
    fixed: &Volume,
    moving: &Volume,
    m: &[f64; 16],
    warp: Option<&WarpField>,
    is_ct: bool,
    roi: Roi3D,
    step_mm: f64,
    seed: u64,
) -> f64 {
    let grid = sample_fixed_jittered(fixed, step_mm, roi, 32, seed, 0.15);
    let mask_max = if is_ct { 1800.0 } else { f32::INFINITY };
    let eval = |d: [f64; 3]| {
        let mut g = grid.clone();
        for p in g.pts.chunks_exact_mut(3) {
            for k in 0..3 {
                p[k] += d[k] as f32;
            }
        }
        compute_nmi_pv_with_warp(&g, moving, m, warp, 32, mask_max, is_ct)
    };
    let f0 = eval([0.0; 3]);
    if f0 <= 1.001 {
        return 0.0;
    }
    // First look 2 mm away along each axis, in case the registration is far off
    let (mut base, mut fb) = ([0.0; 3], f0);
    for d in [-2.0, 2.0] {
        for k in 0..3 {
            let mut p = [0.0; 3];
            p[k] = d;
            let f = eval(p);
            if f > fb + 5e-4 {
                (base, fb) = (p, f);
            }
        }
    }
    const H: f64 = 0.75;
    let mut peak = base;
    for k in 0..3 {
        let side = |s: f64| {
            let mut p = base;
            p[k] += s * H;
            eval(p)
        };
        let (fp, fm) = (side(1.0), side(-1.0));
        let den = fp - 2.0 * fb + fm;
        if den < -1e-7 {
            peak[k] += (0.5 * (fm - fp) / den * H).clamp(-H, H);
        }
    }
    // A gain this small is within sampling noise, so shrink it smoothly to zero
    let w = ((eval(peak) - f0).max(0.0) / 3.5e-4).min(1.0);
    w * (peak[0] * peak[0] + peak[1] * peak[1] + peak[2] * peak[2]).sqrt()
}

/// Sample fixed (MNI or Pre-op) and affine-aligned moving volume onto an N^3 RAS grid
/// centered at `center` with isotropic spacing `sp` mm, normalized to [0, 1].
pub fn sample_roi_pair(
    fixed: &Volume,
    moving: &Volume,
    fixed_to_moving: &[f64; 16],
    n: usize,
    center: [f64; 3],
    sp: f64,
    is_ct_moving: bool,
) -> (Vec<f32>, Vec<f32>) {
    let nv = n * n * n;
    let nn = n * n;
    let half = (n as f64 - 1.0) * 0.5;
    let mut fix_arr = vec![0.0f32; nv];
    let mut mov_arr = vec![0.0f32; nv];

    let f_lo = fixed.p2;
    let f_inv = 1.0 / (fixed.p98 - f_lo).max(1e-5);
    let m_lo = if is_ct_moving { -150.0 } else { moving.p2 };
    let m_inv = if is_ct_moving {
        1.0 / 350.0
    } else {
        1.0 / (moving.p98 - m_lo).max(1e-5)
    };

    for ix in 0..n {
        let wx = center[0] + (ix as f64 - half) * sp;
        for iy in 0..n {
            let wy = center[1] + (iy as f64 - half) * sp;
            let base = ix * nn + iy * n;
            for iz in 0..n {
                let wz = center[2] + (iz as f64 - half) * sp;
                if let Some(sh) = &fixed.shell {
                    if !sh.contains(wx, wy, wz) {
                        continue; // outside the template brain: no evidence, so leave both images at background
                    }
                }
                let fv = fixed.sample_world(wx, wy, wz);
                let mp = transform_pt(fixed_to_moving, wx, wy, wz);
                let mv = moving.sample_world(mp[0], mp[1], mp[2]);

                let fn_val = ((fv - f_lo) * f_inv).clamp(0.0, 1.0);
                let mn_val = if is_ct_moving {
                    if mv > 1600.0 {
                        // Suppress metal artifact streaks during deformable registration
                        0.5
                    } else {
                        ((mv - m_lo) * m_inv).clamp(0.0, 1.0)
                    }
                } else {
                    ((mv - m_lo) * m_inv).clamp(0.0, 1.0)
                };

                fix_arr[base + iz] = fn_val;
                mov_arr[base + iz] = mn_val;
            }
        }
    }
    (fix_arr, mov_arr)
}

/// Fast f64 separable 3D box blur of radius `r` (prevents f32 catastrophic cancellation in LNCC moments).
pub fn box_blur_3d_f64(data: &mut [f64], n: usize, r: usize) {
    let nn = n * n;
    let mut tmp = vec![0.0f64; n * nn];
    let inv_k = 1.0f64 / (2 * r + 1) as f64;

    for x in 0..n {
        for y in 0..n {
            let base = x * nn + y * n;
            for z in 0..n {
                let mut s = 0.0f64;
                for d in -(r as isize)..=(r as isize) {
                    let zz = (z as isize + d).clamp(0, (n - 1) as isize) as usize;
                    s += data[base + zz];
                }
                tmp[base + z] = s * inv_k;
            }
        }
    }
    for x in 0..n {
        let xbase = x * nn;
        for y in 0..n {
            for z in 0..n {
                let mut s = 0.0f64;
                for d in -(r as isize)..=(r as isize) {
                    let yy = (y as isize + d).clamp(0, (n - 1) as isize) as usize;
                    s += tmp[xbase + yy * n + z];
                }
                data[xbase + y * n + z] = s * inv_k;
            }
        }
    }
    for x in 0..n {
        for y in 0..n {
            let yz = y * n;
            for z in 0..n {
                let mut s = 0.0f64;
                for d in -(r as isize)..=(r as isize) {
                    let xx = (x as isize + d).clamp(0, (n - 1) as isize) as usize;
                    s += data[xx * nn + yz + z];
                }
                tmp[x * nn + yz + z] = s * inv_k;
            }
        }
    }
    data.copy_from_slice(&tmp);
}

/// Evaluate mean Local Normalized Cross-Correlation (LNCC^2) without allocating gradient buffers.
pub fn compute_lncc_score_3d(
    fixed: &[f32],
    moving: &[f32],
    n: usize,
    mask: Option<&[f32]>,
) -> f32 {
    let nn = n * n;
    let mut f_mean: Vec<f64> = fixed.iter().map(|&v| v as f64).collect();
    let mut m_mean: Vec<f64> = moving.iter().map(|&v| v as f64).collect();
    let mut ff_mean: Vec<f64> = fixed.iter().map(|&v| (v as f64) * (v as f64)).collect();
    let mut mm_mean: Vec<f64> = moving.iter().map(|&v| (v as f64) * (v as f64)).collect();
    let mut fm_mean: Vec<f64> = fixed.iter().zip(moving.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).collect();

    box_blur_3d_f64(&mut f_mean, n, 2);
    box_blur_3d_f64(&mut m_mean, n, 2);
    box_blur_3d_f64(&mut ff_mean, n, 2);
    box_blur_3d_f64(&mut mm_mean, n, 2);
    box_blur_3d_f64(&mut fm_mean, n, 2);

    let mut lncc_sum = 0.0f64;
    let mut w_sum = 0.0f64;
    let min_var = 6e-4f64;

    for x in 1..(n - 1) {
        for y in 1..(n - 1) {
            let base = x * nn + y * n;
            for z in 1..(n - 1) {
                let idx = base + z;
                let w_mask = mask.map_or(1.0f64, |mk| mk[idx] as f64);
                if w_mask < 1e-3 {
                    continue;
                }
                let fm = f_mean[idx];
                let mm = m_mean[idx];
                let vf = ff_mean[idx] - fm * fm;
                let vm = mm_mean[idx] - mm * mm;
                if vf < min_var || vm < min_var {
                    continue;
                }
                let cov = fm_mean[idx] - fm * mm;
                let cc = (cov / (vf * vm).sqrt()).clamp(-1.0, 1.0);
                lncc_sum += (cc * cc) * w_mask;
                w_sum += w_mask;
            }
        }
    }
    if w_sum > 0.0 {
        (lncc_sum / w_sum) as f32
    } else {
        0.0
    }
}

/// Compute Locally Z-Scored Symmetric Gauss-Newton (ESM LNCC-Demons) forces on an N^3 grid.
/// Because local z-scoring `(I - fm)/sqrt(vf + s0^2)` normalizes local mean and contrast,
/// `0.5 * ||z_fix - z_mov||^2 == 1 - LNCC`, and the Symmetric ESM Gauss-Newton step
/// `(z_fix - z_mov) * 0.5*(grad(z_fix) + grad(z_mov)) / (||grad||^2 + lambda_lm)` is directly in
/// calibrated voxel displacement units with 2nd-order convergence and wide capture range!
pub fn compute_lncc_gradient_3d(
    fixed: &[f32],
    moving: &[f32],
    n: usize,
    mask: Option<&[f32]>,
) -> (f32, Vec<f32>, Vec<f32>, Vec<f32>) {
    let nv = n * n * n;
    let nn = n * n;

    // Exact f64 separable box-filtered local moments (radius = 2 -> 5x5x5 window)
    let mut f_mean: Vec<f64> = fixed.iter().map(|&v| v as f64).collect();
    let mut m_mean: Vec<f64> = moving.iter().map(|&v| v as f64).collect();
    let mut ff_mean: Vec<f64> = fixed.iter().map(|&v| (v as f64) * (v as f64)).collect();
    let mut mm_mean: Vec<f64> = moving.iter().map(|&v| (v as f64) * (v as f64)).collect();
    let mut fm_mean: Vec<f64> = fixed.iter().zip(moving.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).collect();

    box_blur_3d_f64(&mut f_mean, n, 2);
    box_blur_3d_f64(&mut m_mean, n, 2);
    box_blur_3d_f64(&mut ff_mean, n, 2);
    box_blur_3d_f64(&mut mm_mean, n, 2);
    box_blur_3d_f64(&mut fm_mean, n, 2);

    // Precompute locally z-scored images z_fix and z_mov
    let var_reg = 1.2e-3f64;
    let mut z_fix = vec![0.0f32; nv];
    let mut z_mov = vec![0.0f32; nv];
    for i in 0..nv {
        let vf = (ff_mean[i] - f_mean[i] * f_mean[i]).max(0.0);
        let vm = (mm_mean[i] - m_mean[i] * m_mean[i]).max(0.0);
        z_fix[i] = ((fixed[i] as f64 - f_mean[i]) / (vf + var_reg).sqrt()) as f32;
        z_mov[i] = ((moving[i] as f64 - m_mean[i]) / (vm + var_reg).sqrt()) as f32;
    }

    let mut gx = vec![0.0f32; nv];
    let mut gy = vec![0.0f32; nv];
    let mut gz = vec![0.0f32; nv];
    let mut lncc_sum = 0.0f64;
    let mut w_sum = 0.0f64;
    let min_var = 5e-4f64;
    let snr_floor = 2.5e-6f64;
    let lambda_lm = 0.40f32;

    for x in 1..(n - 1) {
        for y in 1..(n - 1) {
            let base = x * nn + y * n;
            for z in 1..(n - 1) {
                let idx = base + z;
                let w_mask = mask.map_or(1.0f64, |mk| mk[idx] as f64);
                if w_mask < 1e-3 {
                    continue;
                }
                let vf = ff_mean[idx] - f_mean[idx] * f_mean[idx];
                let vm = mm_mean[idx] - m_mean[idx] * m_mean[idx];
                if vf < min_var || vm < min_var {
                    continue;
                }
                let cov = fm_mean[idx] - f_mean[idx] * m_mean[idx];
                let vf_vm = vf * vm;
                let cc = (cov / vf_vm.sqrt()).clamp(-1.0, 1.0);
                lncc_sum += (cc * cc) * w_mask;
                w_sum += w_mask;

                let w_snr = (vf_vm / (vf_vm + snr_floor)) as f32 * (w_mask as f32);
                let diff = z_fix[idx] - z_mov[idx];

                // Symmetric ESM spatial gradient of locally z-scored images: 0.5 * (grad(z_fix) + grad(z_mov))
                let sx = 0.25 * ((z_fix[idx + nn] - z_fix[idx - nn]) + (z_mov[idx + nn] - z_mov[idx - nn]));
                let sy = 0.25 * ((z_fix[idx + n] - z_fix[idx - n]) + (z_mov[idx + n] - z_mov[idx - n]));
                let sz = 0.25 * ((z_fix[idx + 1] - z_fix[idx - 1]) + (z_mov[idx + 1] - z_mov[idx - 1]));
                let g2 = sx * sx + sy * sy + sz * sz;
                let factor = w_snr * diff / (g2 + lambda_lm);

                gx[idx] = (factor * sx).clamp(-1.5, 1.5);
                gy[idx] = (factor * sy).clamp(-1.5, 1.5);
                gz[idx] = (factor * sz).clamp(-1.5, 1.5);
            }
        }
    }

    let mean_lncc = if w_sum > 0.0 {
        (lncc_sum / w_sum) as f32
    } else {
        0.0
    };
    (mean_lncc, gx, gy, gz)
}

/// Fast separable 3D box blur of radius `r` (O(N^3) independent of r).
pub fn box_blur_3d(data: &mut [f32], n: usize, r: usize) {
    let nn = n * n;
    let mut tmp = vec![0.0f32; n * nn];
    let inv_k = 1.0f32 / (2 * r + 1) as f32;

    // Z pass
    for x in 0..n {
        for y in 0..n {
            let base = x * nn + y * n;
            for z in 0..n {
                let mut s = 0.0f32;
                for d in -(r as isize)..=(r as isize) {
                    let zz = (z as isize + d).clamp(0, (n - 1) as isize) as usize;
                    s += data[base + zz];
                }
                tmp[base + z] = s * inv_k;
            }
        }
    }
    // Y pass
    for x in 0..n {
        let xbase = x * nn;
        for y in 0..n {
            for z in 0..n {
                let mut s = 0.0f32;
                for d in -(r as isize)..=(r as isize) {
                    let yy = (y as isize + d).clamp(0, (n - 1) as isize) as usize;
                    s += tmp[xbase + yy * n + z];
                }
                data[xbase + y * n + z] = s * inv_k;
            }
        }
    }
    // X pass
    for x in 0..n {
        for y in 0..n {
            let yz = y * n;
            for z in 0..n {
                let mut s = 0.0f32;
                for d in -(r as isize)..=(r as isize) {
                    let xx = (x as isize + d).clamp(0, (n - 1) as isize) as usize;
                    s += data[xx * nn + yz + z];
                }
                tmp[x * nn + yz + z] = s * inv_k;
            }
        }
    }
    data.copy_from_slice(&tmp);
}

/// Convert voxel-unit displacement field on an N^3 RAS grid to mm with smooth 3-voxel edge taper.
pub fn finalize_warp_field(
    ux: &[f32],
    uy: &[f32],
    uz: &[f32],
    n: usize,
    center: [f64; 3],
    sp: f64,
    clamp_mm: f32,
) -> WarpField {
    let nv = n * n * n;
    let nn = n * n;
    let sp_f = sp as f32;
    let mut dx = vec![0.0f32; nv];
    let mut dy = vec![0.0f32; nv];
    let mut dz = vec![0.0f32; nv];

    for ix in 0..n {
        let tx = (ix.min(n - 1 - ix) as f32 / 3.0).min(1.0);
        for iy in 0..n {
            let ty = (iy.min(n - 1 - iy) as f32 / 3.0).min(1.0);
            let base = ix * nn + iy * n;
            for iz in 0..n {
                let tz = (iz.min(n - 1 - iz) as f32 / 3.0).min(1.0);
                let taper = tx * ty * tz;
                let idx = base + iz;
                dx[idx] = (ux[idx] * sp_f).clamp(-clamp_mm, clamp_mm) * taper;
                dy[idx] = (uy[idx] * sp_f).clamp(-clamp_mm, clamp_mm) * taper;
                dz[idx] = (uz[idx] * sp_f).clamp(-clamp_mm, clamp_mm) * taper;
            }
        }
    }
    WarpField {
        dx,
        dy,
        dz,
        n,
        center,
        spacing: sp,
    }
}

/// Sample a fixed grid of world coordinates and quantized intensity bins for NMI.
pub struct FixedSampleGrid {
    pub pts: Vec<f32>,
    pub bins: Vec<u8>,
}

pub fn sample_fixed_grid(vol: &Volume, step_mm: f64, roi: Roi3D, n_bins: usize) -> FixedSampleGrid {
    let mut pts = Vec::new();
    let mut bins = Vec::new();
    let p2 = vol.p2.max(vol.min + (vol.max - vol.min) * 0.05);
    let inv_range = 1.0f32 / (vol.p98 - p2).max(1e-5);
    let n_bins_m2 = (n_bins - 2) as f32;

    let mut x = roi.xmin;
    while x <= roi.xmax + 1e-6 {
        let mut y = roi.ymin;
        while y <= roi.ymax + 1e-6 {
            let mut z = roi.zmin;
            while z <= roi.zmax + 1e-6 {
                let v = vol.sample_world(x, y, z);
                let b = if v <= p2 {
                    0u8
                } else {
                    (1 + ((v - p2) * inv_range * n_bins_m2) as usize).min(n_bins - 1) as u8
                };
                pts.push(x as f32);
                pts.push(y as f32);
                pts.push(z as f32);
                bins.push(b);
                z += step_mm;
            }
            y += step_mm;
        }
        x += step_mm;
    }
    FixedSampleGrid { pts, bins }
}

// ---------------------------------------------------------------------------------------------
// Sub-millimetre precision similarity: jittered stochastic-lattice sampling + Parzen (linear B-spline)
// partial-volume joint histogram. Unlike the hard-binned lattice NMI above, this cost is continuous in
// the transform parameters and free of grid-aligned interpolation artefacts, which is what lets the
// optimizer converge to < 0.1 mm instead of stalling on 0.2-0.5 mm histogram plateaus.
// ---------------------------------------------------------------------------------------------

/// Fixed-image sample set with continuous (fractional) intensity-bin coordinates.
#[derive(Clone)]
pub struct PvSampleGrid {
    pub pts: Vec<f32>,
    pub fb: Vec<f32>,
}

impl PvSampleGrid {
    pub fn len(&self) -> usize {
        self.fb.len()
    }
    pub fn is_empty(&self) -> bool {
        self.fb.is_empty()
    }
    /// Concatenate two sample sets (used to up-weight the deep-brain DBS target region).
    pub fn extend_from(&mut self, other: &PvSampleGrid) {
        self.pts.extend_from_slice(&other.pts);
        self.fb.extend_from_slice(&other.fb);
        self.sort_tiles();
    }
    /// Every `k`-th sample: an even thinning, because the list is ordered by tiles.
    pub fn thin(&self, k: usize) -> PvSampleGrid {
        PvSampleGrid {
            pts: self.pts.chunks_exact(3).step_by(k).flatten().copied().collect(),
            fb: self.fb.iter().step_by(k).copied().collect(),
        }
    }
    /// Order samples by 8 mm tiles, so neighbours in the list are neighbours in memory (fewer cache misses).
    fn sort_tiles(&mut self) {
        let n = self.fb.len();
        let mut keyed: Vec<(u64, u32)> = (0..n)
            .map(|i| {
                let q = |v: f32| ((v + 1024.0) * 0.125).clamp(0.0, 255.0) as u64;
                let f = |v: f32| ((v + 1024.0) * 2.0).clamp(0.0, 4095.0) as u64;
                let (x, y, z) = (self.pts[3 * i], self.pts[3 * i + 1], self.pts[3 * i + 2]);
                ((q(z) << 52) | (q(y) << 44) | (q(x) << 36) | (f(z) << 24) | (f(y) << 12) | f(x), i as u32)
            })
            .collect();
        keyed.sort_unstable();
        let mut pts = Vec::with_capacity(self.pts.len());
        let mut fb = Vec::with_capacity(n);
        for &(_, i) in &keyed {
            let i = i as usize;
            pts.extend_from_slice(&self.pts[3 * i..3 * i + 3]);
            fb.push(self.fb[i]);
        }
        self.pts = pts;
        self.fb = fb;
    }
}

#[inline(always)]
fn lcg_next(state: &mut u64) -> f64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*state >> 11) as f64) / ((1u64 << 53) as f64)
}

/// Continuous MRI intensity -> bin coordinate in [0, n_bins - 1] (robust p2..p98 window).
#[inline(always)]
pub fn mri_bin_coord(v: f32, lo: f32, inv_range: f32, n_bins: usize) -> f32 {
    (1.0 + (v - lo) * inv_range * (n_bins as f32 - 2.0)).clamp(0.0, n_bins as f32 - 1.0)
}

/// Continuous CT HU -> bin coordinate: air ramp, ~60% of bins for brain/soft tissue, rest for bone.
#[inline(always)]
pub fn ct_bin_coord(hu: f32, n_bins: usize) -> f32 {
    let nb = n_bins as f32;
    let c = if hu < -150.0 {
        ((hu + 250.0) / 100.0).clamp(0.0, 1.0)
    } else if hu <= 120.0 {
        1.0 + ((hu + 150.0) / 270.0) * (nb * 0.60)
    } else {
        1.0 + nb * 0.60 + ((hu - 120.0).min(1600.0) / 1480.0) * (nb * 0.38)
    };
    c.clamp(0.0, nb - 1.0)
}

/// Jittered (stratified random) sampling of the fixed image: one sample per `step_mm` cell, at a
/// deterministic pseudo-random position inside the cell. `fg_frac` keeps only that fraction of pure
/// background samples (fixed intensity <= p2), which concentrates the cost on anatomy and boundaries.
/// A volume with a `shell` keeps every sample inside the shell and none outside it.
pub fn sample_fixed_jittered(
    vol: &Volume,
    step_mm: f64,
    roi: Roi3D,
    n_bins: usize,
    seed: u64,
    bg_keep_frac: f64,
) -> PvSampleGrid {
    let mut pts = Vec::new();
    let mut fb = Vec::new();
    let lo = vol.p2.max(vol.min + (vol.max - vol.min) * 0.05);
    let inv_range = 1.0f32 / (vol.p98 - lo).max(1e-5);
    let mut st = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(0xD1B54A32D192ED03);
    let mut x = roi.xmin;
    while x <= roi.xmax + 1e-6 {
        let mut y = roi.ymin;
        while y <= roi.ymax + 1e-6 {
            let mut z = roi.zmin;
            while z <= roi.zmax + 1e-6 {
                let px = x + (lcg_next(&mut st) - 0.5) * step_mm;
                let py = y + (lcg_next(&mut st) - 0.5) * step_mm;
                let pz = z + (lcg_next(&mut st) - 0.5) * step_mm;
                let keep_draw = lcg_next(&mut st);
                if let Some(v) = vol.sample_world_checked(px, py, pz) {
                    let keep = match &vol.shell {
                        Some(sh) => sh.contains(px, py, pz),
                        None => v > lo || keep_draw < bg_keep_frac,
                    };
                    if keep {
                        pts.push(px as f32);
                        pts.push(py as f32);
                        pts.push(pz as f32);
                        fb.push(mri_bin_coord(v, lo, inv_range, n_bins));
                    }
                }
                z += step_mm;
            }
            y += step_mm;
        }
        x += step_mm;
    }
    let mut g = PvSampleGrid { pts, fb };
    g.sort_tiles();
    g
}

/// City-block distance (mm) from every voxel of a skull-stripped template to its foreground, up to `max_mm`.
/// Template background is "no data", not "air": in a patient scan the same place holds CSF, skull and scalp.
/// Samples far outside the brain therefore reward fitting the brain outline to the patient's scalp, so
/// normalization keeps only a thin shell of background, which still marks the brain surface.
#[derive(Clone, Debug)]
pub struct ShellMask {
    dist: Vec<u8>,
    shape: [usize; 3],
    inv_affine: [f64; 16],
    max_mm: f64,
    step_mm: f64,
}

impl ShellMask {
    pub fn new(vol: &Volume, max_mm: f64) -> Self {
        let [nx, ny, nz] = vol.shape;
        let lo = vol.p2.max(vol.min + (vol.max - vol.min) * 0.05);
        let step_mm = vol.spacing.iter().cloned().fold(f64::INFINITY, f64::min).max(0.1);
        let layers = ((max_mm / step_mm).round() as usize).clamp(1, 60);
        let mut dist = vec![255u8; nx * ny * nz];
        let mut front: Vec<usize> = Vec::new();
        for x in 0..nx {
            for y in 0..ny {
                for z in 0..nz {
                    let c = (x * ny + y) * nz + z;
                    let i = match vol.order {
                        MemoryOrder::F => x + nx * (y + ny * z),
                        MemoryOrder::C => c,
                    };
                    if vol.data[i] > lo {
                        dist[c] = 0;
                        front.push(c);
                    }
                }
            }
        }
        for s in 1..=layers {
            let mut next = Vec::new();
            for &i in &front {
                let (x, y, z) = (i / (ny * nz), (i / nz) % ny, i % nz);
                let mut visit = |j: usize| {
                    if dist[j] == 255 {
                        dist[j] = s as u8;
                        next.push(j);
                    }
                };
                if x > 0 { visit(i - ny * nz); }
                if x + 1 < nx { visit(i + ny * nz); }
                if y > 0 { visit(i - nz); }
                if y + 1 < ny { visit(i + nz); }
                if z > 0 { visit(i - 1); }
                if z + 1 < nz { visit(i + 1); }
            }
            front = next;
        }
        Self { dist, shape: vol.shape, inv_affine: vol.inv_affine, max_mm, step_mm }
    }

    #[inline]
    pub fn contains(&self, wx: f64, wy: f64, wz: f64) -> bool {
        let p = transform_pt(&self.inv_affine, wx, wy, wz);
        let [nx, ny, nz] = self.shape;
        let (x, y, z) = (p[0].round(), p[1].round(), p[2].round());
        if x < 0.0 || y < 0.0 || z < 0.0 || x >= nx as f64 || y >= ny as f64 || z >= nz as f64 {
            return false;
        }
        let d = self.dist[(x as usize * ny + y as usize) * nz + z as usize];
        d != 255 && d as f64 * self.step_mm <= self.max_mm + 1e-6
    }
}

/// Parzen-window (linear B-spline) partial-volume NMI with optional 3D nonlinear `WarpField`.
/// Points mapping outside the moving FOV are excluded (instead of being counted as intensity 0),
/// and moving intensities above `mask_max_moving` (e.g. CT metal / streaks) are ignored.
pub fn compute_nmi_pv_with_warp(
    grid: &PvSampleGrid,
    moving: &Volume,
    fixed_to_moving: &[f64; 16],
    warp: Option<&WarpField>,
    n_bins: usize,
    mask_max_moving: f32,
    is_ct_moving: bool,
) -> f64 {
    let nb = n_bins.min(32);
    let vm = mat4_mul(&moving.inv_affine, fixed_to_moving);
    let lo = moving.p2;
    let inv_range = 1.0f32 / (moving.p98 - lo).max(1e-5);
    let n_pts = grid.fb.len();
    let mut used = 0usize;
    let max_c = nb as f32 - 1.0;

    let [nx, ny, nz] = moving.shape;
    if nx < 2 || ny < 2 || nz < 2 || moving.data.len() < nx * ny * nz || nb < 2 {
        return 0.0;
    }
    let (sx, sy, sz) = match moving.order {
        MemoryOrder::F => (1, nx, nx * ny),
        MemoryOrder::C => (ny * nz, nz, 1),
    };
    let lim = [(nx - 1) as f64, (ny - 1) as f64, (nz - 1) as f64];
    let d = &moving.data[..nx * ny * nz];
    let mut hist = [0.0f64; 32 * 32];

    for (p, &fc) in grid.pts.chunks_exact(3).zip(&grid.fb) {
        let (mut px, mut py, mut pz) = (p[0] as f64, p[1] as f64, p[2] as f64);
        if let Some(wf) = warp {
            let w = wf.sample_world(px, py, pz);
            px += w[0];
            py += w[1];
            pz += w[2];
        }
        let fx = vm[0] * px + vm[1] * py + vm[2] * pz + vm[3];
        let fy = vm[4] * px + vm[5] * py + vm[6] * pz + vm[7];
        let fz = vm[8] * px + vm[9] * py + vm[10] * pz + vm[11];
        if !(fx >= 0.0 && fy >= 0.0 && fz >= 0.0 && fx <= lim[0] && fy <= lim[1] && fz <= lim[2]) {
            continue;
        }
        let x0 = (fx as usize).min(nx - 2);
        let y0 = (fy as usize).min(ny - 2);
        let z0 = (fz as usize).min(nz - 2);
        let tx = (fx - x0 as f64) as f32;
        let ty = (fy - y0 as f64) as f32;
        let tz = (fz - z0 as f64) as f32;
        let i = x0 * sx + y0 * sy + z0 * sz;
        // SAFETY: x0 <= nx-2, y0 <= ny-2, z0 <= nz-2, so all eight corners lie inside `d`.
        let mv = unsafe {
            let g = |k: usize| *d.get_unchecked(i + k);
            let (a0, a1, a2, a3) = (g(0), g(sy), g(sz), g(sy + sz));
            let c00 = a0 + (g(sx) - a0) * tx;
            let c10 = a1 + (g(sx + sy) - a1) * tx;
            let c01 = a2 + (g(sx + sz) - a2) * tx;
            let c11 = a3 + (g(sx + sy + sz) - a3) * tx;
            let c0 = c00 + (c10 - c00) * ty;
            let c1 = c01 + (c11 - c01) * ty;
            c0 + (c1 - c0) * tz
        };
        if mv > mask_max_moving {
            continue;
        }
        let mc = if is_ct_moving {
            ct_bin_coord(mv, nb)
        } else {
            mri_bin_coord(mv, lo, inv_range, nb)
        };
        let f0 = (fc.min(max_c - 1e-4)) as usize;
        let m0 = (mc.min(max_c - 1e-4)) as usize;
        let wf = (fc - f0 as f32) as f64;
        let wm = (mc - m0 as f32) as f64;
        let r = f0 * nb + m0;
        debug_assert!(f0 + 1 < nb && m0 + 1 < nb);
        // SAFETY: both bin coordinates are clamped to [0, nb - 1), so f0, m0 <= nb - 2.
        unsafe {
            let hi = wf * wm;
            *hist.get_unchecked_mut(r) += 1.0 - wf - wm + hi;
            *hist.get_unchecked_mut(r + 1) += wm - hi;
            *hist.get_unchecked_mut(r + nb) += wf - hi;
            *hist.get_unchecked_mut(r + nb + 1) += hi;
        }
        used += 1;
    }
    nmi_from_hist(&hist, nb, used, n_pts)
}

fn nmi_from_hist(hist: &[f64; 32 * 32], nb: usize, used: usize, n_pts: usize) -> f64 {
    if used < 200usize.max((n_pts as f64 * 0.40) as usize) {
        return 0.0;
    }
    let inv = 1.0 / (used as f64);
    let mut h_f = [0.0f64; 32];
    let mut h_m = [0.0f64; 32];
    let mut ent_fm = 0.0;
    for a in 0..nb {
        let row = a * nb;
        for b in 0..nb {
            let c = hist[row + b];
            if c > 0.0 {
                h_f[a] += c;
                h_m[b] += c;
                let p = c * inv;
                ent_fm -= p * p.ln();
            }
        }
    }
    let mut ent_f = 0.0;
    let mut ent_m = 0.0;
    for k in 0..nb {
        if h_f[k] > 0.0 {
            let p = h_f[k] * inv;
            ent_f -= p * p.ln();
        }
        if h_m[k] > 0.0 {
            let p = h_m[k] * inv;
            ent_m -= p * p.ln();
        }
    }
    if ent_fm > 1e-9 {
        (ent_f + ent_m) / ent_fm
    } else {
        0.0
    }
}

#[inline]
pub fn compute_nmi_pv(
    grid: &PvSampleGrid,
    moving: &Volume,
    fixed_to_moving: &[f64; 16],
    n_bins: usize,
    mask_max_moving: f32,
    is_ct_moving: bool,
) -> f64 {
    compute_nmi_pv_with_warp(grid, moving, fixed_to_moving, None, n_bins, mask_max_moving, is_ct_moving)
}

/// Fast Normalized Mutual Information (NMI) with CT piecewise windowing and optional warp field.
pub fn compute_nmi(
    grid: &FixedSampleGrid,
    moving: &Volume,
    fixed_to_moving: &[f64; 16],
    warp: Option<&WarpField>,
    n_bins: usize,
    mask_max_moving: f32,
    is_ct_moving: bool,
) -> f64 {
    let mut hist = vec![0u32; n_bins * n_bins];
    let mut h_f = vec![0u32; n_bins];
    let mut h_m = vec![0u32; n_bins];
    let m = fixed_to_moving;
    let p2 = moving.p2;
    let inv_range = 1.0f32 / (moving.p98 - p2).max(1e-5);
    let n_bins_f = n_bins as f32;
    let mut count = 0u32;
    let n_pts = grid.bins.len();

    for i in 0..n_pts {
        let mut fx = grid.pts[i * 3] as f64;
        let mut fy = grid.pts[i * 3 + 1] as f64;
        let mut fz = grid.pts[i * 3 + 2] as f64;
        if let Some(wf) = warp {
            let d = wf.sample_world(fx, fy, fz);
            fx += d[0];
            fy += d[1];
            fz += d[2];
        }
        let mx = m[0] * fx + m[1] * fy + m[2] * fz + m[3];
        let my = m[4] * fx + m[5] * fy + m[6] * fz + m[7];
        let mz = m[8] * fx + m[9] * fy + m[10] * fz + m[11];
        let mv = moving.sample_world(mx, my, mz);
        if mv > mask_max_moving {
            continue;
        }
        let mb = if is_ct_moving {
            if mv < -150.0 {
                0usize
            } else if mv <= 120.0 {
                (1 + (((mv + 150.0) / 270.0) * (n_bins_f * 0.60)) as usize).min(n_bins - 1)
            } else {
                let base = (n_bins_f * 0.65) as usize;
                let extra = (((mv - 120.0).min(1600.0) / 1480.0) * (n_bins_f * 0.34)) as usize;
                (base + extra).min(n_bins - 1)
            }
        } else if mv <= p2 {
            0usize
        } else {
            (1 + ((mv - p2) * inv_range * (n_bins_f - 2.0)) as usize).min(n_bins - 1)
        };
        let fb = grid.bins[i] as usize;
        hist[fb * n_bins + mb] += 1;
        h_f[fb] += 1;
        h_m[mb] += 1;
        count += 1;
    }

    let min_cnt = 80u32.max((n_pts as f64 * 0.45) as u32);
    if count < min_cnt {
        return 0.0;
    }

    let inv_cnt = 1.0 / count as f64;
    let mut ent_f = 0.0;
    let mut ent_m = 0.0;
    let mut ent_fm = 0.0;
    for i in 0..n_bins {
        if h_f[i] > 0 {
            let p = h_f[i] as f64 * inv_cnt;
            ent_f -= p * p.ln();
        }
        if h_m[i] > 0 {
            let p = h_m[i] as f64 * inv_cnt;
            ent_m -= p * p.ln();
        }
    }
    for &c in &hist {
        if c > 0 {
            let p = c as f64 * inv_cnt;
            ent_fm -= p * p.ln();
        }
    }
    if ent_fm > 1e-8 {
        (ent_f + ent_m) / ent_fm
    } else {
        0.0
    }
}
