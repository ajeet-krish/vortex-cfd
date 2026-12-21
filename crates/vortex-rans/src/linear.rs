/// Sparse linear system for cell-centered unstructured FVM:
/// `diag[i] * x[i] + sum_{(j, val) in off[i]} val * x[j] = rhs[i]`
#[derive(Debug, Clone)]
pub struct SparseSystem {
    pub n: usize,
    pub diag: Vec<f64>,
    pub off: Vec<Vec<(usize, f64)>>,
    pub rhs: Vec<f64>,
}

impl SparseSystem {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            diag: vec![0.0; n],
            off: vec![Vec::with_capacity(4); n],
            rhs: vec![0.0; n],
        }
    }

    pub fn clear(&mut self) {
        self.diag.fill(0.0);
        self.rhs.fill(0.0);
        for row in &mut self.off {
            row.clear();
        }
    }

    #[inline]
    pub fn add_off(&mut self, row: usize, col: usize, val: f64) {
        if row == col {
            self.diag[row] += val;
            return;
        }
        for (c, v) in &mut self.off[row] {
            if *c == col {
                *v += val;
                return;
            }
        }
        self.off[row].push((col, val));
    }

    pub fn matvec(&self, x: &[f64], y: &mut [f64]) {
        for i in 0..self.n {
            let mut sum = self.diag[i] * x[i];
            for &(j, v) in &self.off[i] {
                sum += v * x[j];
            }
            y[i] = sum;
        }
    }

    /// Compute normalized L2 residual `||b - A x||_2 / (||b||_2 + 1e-30)`.
    pub fn relative_residual(&self, x: &[f64]) -> f64 {
        let mut r2 = 0.0f64;
        let mut b2 = 0.0f64;
        for i in 0..self.n {
            let mut ax = self.diag[i] * x[i];
            for &(j, v) in &self.off[i] {
                ax += v * x[j];
            }
            let r = self.rhs[i] - ax;
            r2 += r * r;
            b2 += self.rhs[i] * self.rhs[i];
        }
        (r2.sqrt()) / (b2.sqrt() + 1e-30)
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

/// Jacobi-preconditioned BiCGSTAB for non-symmetric momentum and turbulence systems.
pub fn solve_bicgstab(
    sys: &SparseSystem,
    x: &mut [f64],
    max_iter: usize,
    tol: f64,
) -> (usize, f64) {
    let n = sys.n;
    if n == 0 {
        return (0, 0.0);
    }
    let mut inv_diag = vec![1.0; n];
    for (inv_d, &d) in inv_diag.iter_mut().zip(sys.diag.iter()) {
        *inv_d = if d.abs() > 1e-30 { 1.0 / d } else { 1.0 };
    }

    let mut r = vec![0.0; n];
    sys.matvec(x, &mut r);
    let mut b_norm2 = 0.0;
    let mut r_norm2 = 0.0;
    for (r_i, &b_i) in r.iter_mut().zip(sys.rhs.iter()) {
        *r_i = b_i - *r_i;
        b_norm2 += b_i * b_i;
        r_norm2 += *r_i * *r_i;
    }
    let b_norm = b_norm2.sqrt().max(1e-30);
    let mut rel = r_norm2.sqrt() / b_norm;
    if rel <= tol {
        return (0, rel);
    }

    let r_hat = r.clone();
    let mut p = vec![0.0; n];
    let mut v = vec![0.0; n];
    let mut s = vec![0.0; n];
    let mut t = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut z = vec![0.0; n];

    let mut rho = 1.0f64;
    let mut alpha = 1.0f64;
    let mut omega = 1.0f64;

    for iter in 1..=max_iter {
        let rho_new = dot(&r_hat, &r);
        if rho_new.abs() < 1e-30 || !rho_new.is_finite() {
            return (iter, rel);
        }
        let beta = (rho_new / rho) * (alpha / omega);
        for i in 0..n {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
            y[i] = inv_diag[i] * p[i];
        }
        sys.matvec(&y, &mut v);
        let rhat_v = dot(&r_hat, &v);
        if rhat_v.abs() < 1e-30 || !rhat_v.is_finite() {
            return (iter, rel);
        }
        alpha = rho_new / rhat_v;
        for i in 0..n {
            s[i] = r[i] - alpha * v[i];
        }
        let s_norm = dot(&s, &s).sqrt();
        if s_norm / b_norm <= tol {
            for i in 0..n {
                x[i] += alpha * y[i];
            }
            return (iter, s_norm / b_norm);
        }
        for i in 0..n {
            z[i] = inv_diag[i] * s[i];
        }
        sys.matvec(&z, &mut t);
        let tt = dot(&t, &t);
        if tt.abs() < 1e-30 || !tt.is_finite() {
            for i in 0..n {
                x[i] += alpha * y[i];
            }
            return (iter, s_norm / b_norm);
        }
        omega = dot(&t, &s) / tt;
        if omega.abs() < 1e-30 || !omega.is_finite() {
            for i in 0..n {
                x[i] += alpha * y[i];
            }
            return (iter, s_norm / b_norm);
        }
        let mut r2 = 0.0;
        for i in 0..n {
            x[i] += alpha * y[i] + omega * z[i];
            r[i] = s[i] - omega * t[i];
            r2 += r[i] * r[i];
        }
        rel = r2.sqrt() / b_norm;
        if rel <= tol {
            return (iter, rel);
        }
        rho = rho_new;
    }
    (max_iter, rel)
}

/// Jacobi-preconditioned Conjugate Gradient for symmetric pressure correction.
pub fn solve_pcg(sys: &SparseSystem, x: &mut [f64], max_iter: usize, tol: f64) -> (usize, f64) {
    let n = sys.n;
    if n == 0 {
        return (0, 0.0);
    }
    let mut inv_diag = vec![1.0; n];
    for (inv_d, &d) in inv_diag.iter_mut().zip(sys.diag.iter()) {
        *inv_d = if d.abs() > 1e-30 { 1.0 / d } else { 1.0 };
    }

    let mut r = vec![0.0; n];
    sys.matvec(x, &mut r);
    let mut b_norm2 = 0.0;
    let mut r_norm2 = 0.0;
    for (r_i, &b_i) in r.iter_mut().zip(sys.rhs.iter()) {
        *r_i = b_i - *r_i;
        b_norm2 += b_i * b_i;
        r_norm2 += *r_i * *r_i;
    }
    let b_norm = b_norm2.sqrt().max(1e-30);
    let mut rel = r_norm2.sqrt() / b_norm;
    if rel <= tol {
        return (0, rel);
    }

    let mut z = vec![0.0; n];
    for i in 0..n {
        z[i] = inv_diag[i] * r[i];
    }
    let mut p = z.clone();
    let mut ap = vec![0.0; n];
    let mut rz = dot(&r, &z);

    for iter in 1..=max_iter {
        sys.matvec(&p, &mut ap);
        let pap = dot(&p, &ap);
        if pap.abs() < 1e-30 || !pap.is_finite() {
            return (iter, rel);
        }
        let alpha = rz / pap;
        let mut r2 = 0.0;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            r2 += r[i] * r[i];
        }
        rel = r2.sqrt() / b_norm;
        if rel <= tol {
            return (iter, rel);
        }
        for i in 0..n {
            z[i] = inv_diag[i] * r[i];
        }
        let rz_new = dot(&r, &z);
        if rz.abs() < 1e-30 {
            return (iter, rel);
        }
        let beta = rz_new / rz;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }
    (max_iter, rel)
}
