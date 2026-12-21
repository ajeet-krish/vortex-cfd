use crate::bc::{RansBcKind, C_MU, KAPPA};
use crate::linear::{solve_bicgstab, SparseSystem};
use crate::mesh::UnstructuredMesh2D;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurbulenceModel {
    Laminar,
    SpalartAllmaras,
    KOmegaSst,
}

impl TurbulenceModel {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "laminar" => Ok(Self::Laminar),
            "spalart_allmaras" | "sa" => Ok(Self::SpalartAllmaras),
            "k_omega_sst" | "sst" | "k-omega-sst" => Ok(Self::KOmegaSst),
            other => Err(format!(
                "unsupported turbulence_model '{other}'; expected laminar, spalart_allmaras, or k_omega_sst"
            )),
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Laminar => "laminar",
            Self::SpalartAllmaras => "spalart_allmaras",
            Self::KOmegaSst => "k_omega_sst",
        }
    }
}

pub struct TurbulenceState {
    pub model: TurbulenceModel,
    pub mu_t: Vec<f64>,
    pub nu_tilde: Vec<f64>,
    pub k: Vec<f64>,
    pub omega: Vec<f64>,
    pub k_inlet: f64,
    pub omega_inlet: f64,
    pub nu_tilde_inlet: f64,
}

impl TurbulenceState {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: TurbulenceModel,
        n_cells: usize,
        rho: f64,
        mu: f64,
        u_ref: f64,
        turb_intensity: f64,
        eddy_ratio: f64,
        l_ref: f64,
    ) -> Self {
        let nu = (mu / rho).max(1e-15);
        let u = u_ref.abs().max(1e-6);
        let ti = turb_intensity.clamp(1e-4, 0.25);
        let ratio = eddy_ratio.clamp(0.1, 100.0);
        let k_inlet = (1.5 * (u * ti).powi(2)).max(1e-8 * u * u);
        let omega_from_ratio = (k_inlet / (nu * ratio)).max(u / l_ref.max(1e-6));
        let omega_inlet = omega_from_ratio.max(1e-3);
        let nu_tilde_inlet = (ratio * nu).max(1e-10 * nu);

        let mu_t_init = match model {
            TurbulenceModel::Laminar => 0.0,
            TurbulenceModel::SpalartAllmaras => {
                let chi = ratio;
                let cv1 = 7.1f64;
                let fv1 = chi.powi(3) / (chi.powi(3) + cv1.powi(3));
                rho * nu_tilde_inlet * fv1
            }
            TurbulenceModel::KOmegaSst => rho * k_inlet / omega_inlet,
        };

        Self {
            model,
            mu_t: vec![mu_t_init; n_cells],
            nu_tilde: vec![nu_tilde_inlet; n_cells],
            k: vec![k_inlet; n_cells],
            omega: vec![omega_inlet; n_cells],
            k_inlet,
            omega_inlet,
            nu_tilde_inlet,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        mesh: &UnstructuredMesh2D,
        bcs: &[RansBcKind],
        rho: f64,
        mu: f64,
        mdot_f: &[f64],
        grad_u: &[[f64; 2]],
        grad_v: &[[f64; 2]],
        alpha_turb: f64,
        sys: &mut SparseSystem,
    ) -> f64 {
        match self.model {
            TurbulenceModel::Laminar => {
                self.mu_t.fill(0.0);
                0.0
            }
            TurbulenceModel::SpalartAllmaras => {
                self.step_sa(mesh, bcs, rho, mu, mdot_f, grad_u, grad_v, alpha_turb, sys)
            }
            TurbulenceModel::KOmegaSst => {
                self.step_sst(mesh, bcs, rho, mu, mdot_f, grad_u, grad_v, alpha_turb, sys)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_sa(
        &mut self,
        mesh: &UnstructuredMesh2D,
        bcs: &[RansBcKind],
        rho: f64,
        mu: f64,
        mdot_f: &[f64],
        grad_u: &[[f64; 2]],
        grad_v: &[[f64; 2]],
        alpha_turb: f64,
        sys: &mut SparseSystem,
    ) -> f64 {
        const CB1: f64 = 0.1355;
        const SIGMA: f64 = 2.0 / 3.0;
        const CB2: f64 = 0.622;
        const CW2: f64 = 0.3;
        const CW3: f64 = 2.0;
        const CV1: f64 = 7.1;
        let cw1 = CB1 / (KAPPA * KAPPA) + (1.0 + CB2) / SIGMA;

        let n = mesh.cells.len();
        let nu = (mu / rho).max(1e-15);
        let grad_nt = green_gauss_scalar(mesh, bcs, &self.nu_tilde, self.nu_tilde_inlet, 0.0);

        sys.clear();
        for (fid, face) in mesh.faces.iter().enumerate() {
            let p = face.owner;
            let mdot = mdot_f[fid];
            if let Some(q) = face.neighbor {
                let w = face.interp_weight;
                let nt_f = w * self.nu_tilde[p] + (1.0 - w) * self.nu_tilde[q];
                let diff = rho * ((nu + nt_f.max(0.0)) / SIGMA) * face.length / face.d_ortho;
                let f_p = mdot.max(0.0);
                let f_q = (-mdot).max(0.0);

                sys.diag[p] += f_p + diff;
                sys.add_off(p, q, -(f_q + diff));

                sys.diag[q] += f_q + diff;
                sys.add_off(q, p, -(f_p + diff));
            } else {
                let pid = face.patch_id.unwrap();
                let bc = &bcs[pid];
                let diff =
                    rho * ((nu + self.nu_tilde[p].max(0.0)) / SIGMA) * face.length / face.d_ortho;
                match bc {
                    RansBcKind::VelocityInlet(_) | RansBcKind::Farfield(_, _) => {
                        let f_in = (-mdot).max(0.0);
                        let f_out = mdot.max(0.0);
                        sys.diag[p] += f_out + diff;
                        sys.rhs[p] += (f_in + diff) * self.nu_tilde_inlet;
                    }
                    RansBcKind::NoSlipWall | RansBcKind::MovingWall(_) => {
                        sys.diag[p] += diff;
                    }
                    RansBcKind::PressureOutlet(_) | RansBcKind::SlipWall | RansBcKind::Symmetry => {
                        sys.diag[p] += mdot.max(0.0);
                        if mdot < 0.0 {
                            sys.rhs[p] += (-mdot) * self.nu_tilde_inlet;
                        }
                    }
                }
            }
        }

        for i in 0..n {
            let vol = mesh.cells[i].area;
            let d = mesh.cells[i].d_wall.max(1e-10);
            let nt = self.nu_tilde[i].max(1e-12 * nu);
            let omega_vort = (grad_v[i][0] - grad_u[i][1]).abs();
            let chi = nt / nu;
            let chi3 = chi * chi * chi;
            let fv1 = chi3 / (chi3 + CV1 * CV1 * CV1);
            let fv2 = 1.0 - chi / (1.0 + chi * fv1);
            let s_tilde = (omega_vort + nt / (KAPPA * KAPPA * d * d) * fv2).max(0.3 * omega_vort);

            let r = (nt / (s_tilde.max(1e-12) * KAPPA * KAPPA * d * d)).min(10.0);
            let r6 = r.powi(6);
            let g = r + CW2 * (r6 - r);
            let g6 = g.powi(6);
            let cw3_6 = CW3.powi(6);
            let fw = g * ((1.0 + cw3_6) / (g6 + cw3_6)).powf(1.0 / 6.0);

            let prod = rho * CB1 * s_tilde * nt * vol;
            let dest_diag = rho * cw1 * fw * (nt / (d * d)) * vol;
            let cross = rho * (CB2 / SIGMA) * (grad_nt[i][0].powi(2) + grad_nt[i][1].powi(2)) * vol;

            sys.diag[i] += dest_diag;
            sys.rhs[i] += prod + cross;
        }

        let res = sys.relative_residual(&self.nu_tilde);
        apply_under_relaxation(sys, &self.nu_tilde, alpha_turb);
        solve_bicgstab(sys, &mut self.nu_tilde, 60, 1e-4);

        for i in 0..n {
            if !self.nu_tilde[i].is_finite() {
                self.nu_tilde[i] = self.nu_tilde_inlet;
            }
            self.nu_tilde[i] = self.nu_tilde[i].clamp(1e-12 * nu, 1e5 * nu);
            let chi = self.nu_tilde[i] / nu;
            let chi3 = chi * chi * chi;
            let fv1 = chi3 / (chi3 + CV1 * CV1 * CV1);
            self.mu_t[i] = rho * self.nu_tilde[i] * fv1;
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn step_sst(
        &mut self,
        mesh: &UnstructuredMesh2D,
        bcs: &[RansBcKind],
        rho: f64,
        mu: f64,
        mdot_f: &[f64],
        grad_u: &[[f64; 2]],
        grad_v: &[[f64; 2]],
        alpha_turb: f64,
        sys: &mut SparseSystem,
    ) -> f64 {
        const BETA_STAR: f64 = C_MU;
        const ALPHA1: f64 = 5.0 / 9.0;
        const BETA1: f64 = 0.075;
        const SIGMA_K1: f64 = 0.85;
        const SIGMA_W1: f64 = 0.5;
        const ALPHA2: f64 = 0.44;
        const BETA2: f64 = 0.0828;
        const SIGMA_K2: f64 = 1.0;
        const SIGMA_W2: f64 = 0.856;
        const A1: f64 = 0.31;

        let n = mesh.cells.len();
        let nu = (mu / rho).max(1e-15);

        let grad_k = green_gauss_scalar(mesh, bcs, &self.k, self.k_inlet, 0.0);
        let grad_w = green_gauss_scalar(mesh, bcs, &self.omega, self.omega_inlet, self.omega_inlet);

        // Compute blending functions F1 and F2, strain rate S, and production P_k
        let mut f1 = vec![1.0f64; n];
        let mut f2 = vec![1.0f64; n];
        let mut s_mag = vec![0.0f64; n];
        let mut prod_k = vec![0.0f64; n];
        let mut cd_kw = vec![0.0f64; n];

        for i in 0..n {
            let d = mesh.cells[i].d_wall.max(1e-10);
            let k_i = self.k[i].max(1e-12);
            let w_i = self.omega[i].max(1e-6);

            let dot_kw = grad_k[i][0] * grad_w[i][0] + grad_k[i][1] * grad_w[i][1];
            let cd = (2.0 * rho * SIGMA_W2 / w_i * dot_kw).max(1e-10);
            cd_kw[i] = 2.0 * rho * SIGMA_W2 / w_i * dot_kw;

            let arg1_a = k_i.sqrt() / (BETA_STAR * w_i * d);
            let arg1_b = 500.0 * nu / (d * d * w_i);
            let arg1_c = 4.0 * rho * SIGMA_W2 * k_i / (cd * d * d);
            let arg1 = arg1_a.max(arg1_b).min(arg1_c);
            f1[i] = arg1.powi(4).tanh();

            let arg2 = (2.0 * k_i.sqrt() / (BETA_STAR * w_i * d)).max(500.0 * nu / (d * d * w_i));
            f2[i] = (arg2 * arg2).tanh();

            let dudx = grad_u[i][0];
            let dudy = grad_u[i][1];
            let dvdx = grad_v[i][0];
            let dvdy = grad_v[i][1];
            let s11 = dudx;
            let s22 = dvdy;
            let s12 = 0.5 * (dudy + dvdx);
            let s2 = 2.0 * (s11 * s11 + s22 * s22 + 2.0 * s12 * s12);
            s_mag[i] = s2.sqrt();
            let pk_raw = self.mu_t[i] * s2;
            let pk_lim = 10.0 * BETA_STAR * rho * k_i * w_i;
            prod_k[i] = pk_raw.min(pk_lim);
        }

        // Identify wall-adjacent cells for automatic wall treatment
        let mut wall_omega = vec![None::<f64>; n];
        for face in &mesh.faces {
            if face.neighbor.is_none() {
                let pid = face.patch_id.unwrap();
                if bcs[pid].is_wall() {
                    let c = face.owner;
                    let d = face.d_ortho.max(1e-10);
                    let w_vis = 6.0 * nu / (BETA1 * d * d);
                    let w_log = self.k[c].max(1e-12).sqrt() / (BETA_STAR.powf(0.25) * KAPPA * d);
                    let w_wall = (w_vis * w_vis + w_log * w_log).sqrt();
                    wall_omega[c] = Some(match wall_omega[c] {
                        Some(prev) => prev.max(w_wall),
                        None => w_wall,
                    });
                }
            }
        }

        // 1. Solve k equation
        sys.clear();
        for (fid, face) in mesh.faces.iter().enumerate() {
            let p = face.owner;
            let mdot = mdot_f[fid];
            if let Some(q) = face.neighbor {
                let w = face.interp_weight;
                let f1_f = w * f1[p] + (1.0 - w) * f1[q];
                let sigma_k = f1_f * SIGMA_K1 + (1.0 - f1_f) * SIGMA_K2;
                let mu_t_f = w * self.mu_t[p] + (1.0 - w) * self.mu_t[q];
                let diff = (mu + sigma_k * mu_t_f) * face.length / face.d_ortho;
                let f_p = mdot.max(0.0);
                let f_q = (-mdot).max(0.0);

                sys.diag[p] += f_p + diff;
                sys.add_off(p, q, -(f_q + diff));

                sys.diag[q] += f_q + diff;
                sys.add_off(q, p, -(f_p + diff));
            } else {
                let pid = face.patch_id.unwrap();
                let bc = &bcs[pid];
                let sigma_k = f1[p] * SIGMA_K1 + (1.0 - f1[p]) * SIGMA_K2;
                let diff = (mu + sigma_k * self.mu_t[p]) * face.length / face.d_ortho;
                match bc {
                    RansBcKind::VelocityInlet(_) | RansBcKind::Farfield(_, _) => {
                        sys.diag[p] += mdot.max(0.0) + diff;
                        sys.rhs[p] += ((-mdot).max(0.0) + diff) * self.k_inlet;
                    }
                    RansBcKind::NoSlipWall | RansBcKind::MovingWall(_) => {
                        // Zero-gradient k at wall (automatic wall treatment via omega_wall)
                    }
                    RansBcKind::PressureOutlet(_) | RansBcKind::SlipWall | RansBcKind::Symmetry => {
                        sys.diag[p] += mdot.max(0.0);
                        if mdot < 0.0 {
                            sys.rhs[p] += (-mdot) * self.k_inlet;
                        }
                    }
                }
            }
        }
        for (i, &pk) in prod_k.iter().enumerate() {
            let vol = mesh.cells[i].area;
            sys.diag[i] += rho * BETA_STAR * self.omega[i].max(1e-6) * vol;
            sys.rhs[i] += pk * vol;
        }
        let res_k = sys.relative_residual(&self.k);
        apply_under_relaxation(sys, &self.k, alpha_turb);
        solve_bicgstab(sys, &mut self.k, 60, 1e-4);
        for val in &mut self.k {
            if !val.is_finite() {
                *val = self.k_inlet;
            }
            *val = val.clamp(1e-12, 1e4);
        }

        // 2. Solve omega equation
        sys.clear();
        for (fid, face) in mesh.faces.iter().enumerate() {
            let p = face.owner;
            let mdot = mdot_f[fid];
            if let Some(q) = face.neighbor {
                let w = face.interp_weight;
                let f1_f = w * f1[p] + (1.0 - w) * f1[q];
                let sigma_w = f1_f * SIGMA_W1 + (1.0 - f1_f) * SIGMA_W2;
                let mu_t_f = w * self.mu_t[p] + (1.0 - w) * self.mu_t[q];
                let diff = (mu + sigma_w * mu_t_f) * face.length / face.d_ortho;
                let f_p = mdot.max(0.0);
                let f_q = (-mdot).max(0.0);

                sys.diag[p] += f_p + diff;
                sys.add_off(p, q, -(f_q + diff));

                sys.diag[q] += f_q + diff;
                sys.add_off(q, p, -(f_p + diff));
            } else {
                let pid = face.patch_id.unwrap();
                let bc = &bcs[pid];
                let sigma_w = f1[p] * SIGMA_W1 + (1.0 - f1[p]) * SIGMA_W2;
                let diff = (mu + sigma_w * self.mu_t[p]) * face.length / face.d_ortho;
                match bc {
                    RansBcKind::VelocityInlet(_) | RansBcKind::Farfield(_, _) => {
                        sys.diag[p] += mdot.max(0.0) + diff;
                        sys.rhs[p] += ((-mdot).max(0.0) + diff) * self.omega_inlet;
                    }
                    RansBcKind::NoSlipWall | RansBcKind::MovingWall(_) => {
                        // Handled via wall_omega penalty in cell loop
                    }
                    RansBcKind::PressureOutlet(_) | RansBcKind::SlipWall | RansBcKind::Symmetry => {
                        sys.diag[p] += mdot.max(0.0);
                        if mdot < 0.0 {
                            sys.rhs[p] += (-mdot) * self.omega_inlet;
                        }
                    }
                }
            }
        }
        for i in 0..n {
            let vol = mesh.cells[i].area;
            let gamma = f1[i] * ALPHA1 + (1.0 - f1[i]) * ALPHA2;
            let beta = f1[i] * BETA1 + (1.0 - f1[i]) * BETA2;
            let w_old = self.omega[i].max(1e-6);

            let nu_t = (self.mu_t[i] / rho).max(1e-12 * nu);
            let prod_w = gamma * (prod_k[i] / (rho * nu_t)) * rho * vol;
            sys.diag[i] += rho * beta * w_old * vol;
            sys.rhs[i] += prod_w;

            let cross = (1.0 - f1[i]) * cd_kw[i] * vol;
            if cross >= 0.0 {
                sys.rhs[i] += cross;
            } else {
                sys.diag[i] += (-cross) / w_old;
            }

            if let Some(w_wall) = wall_omega[i] {
                let penalty = 1e12 * sys.diag[i].abs().max(1.0);
                sys.diag[i] += penalty;
                sys.rhs[i] += penalty * w_wall;
            }
        }
        let res_w = sys.relative_residual(&self.omega);
        apply_under_relaxation(sys, &self.omega, alpha_turb);
        solve_bicgstab(sys, &mut self.omega, 60, 1e-4);
        for i in 0..n {
            if !self.omega[i].is_finite() {
                self.omega[i] = self.omega_inlet;
            }
            self.omega[i] = self.omega[i].clamp(1e-4, 1e9);
            if let Some(w_wall) = wall_omega[i] {
                self.omega[i] = w_wall;
            }
            let denom = (A1 * self.omega[i]).max(s_mag[i] * f2[i]).max(1e-12);
            self.mu_t[i] = (rho * A1 * self.k[i] / denom).min(1e5 * mu);
        }

        res_k.max(res_w)
    }
}

fn apply_under_relaxation(sys: &mut SparseSystem, x_old: &[f64], alpha: f64) {
    let a = alpha.clamp(0.05, 1.0);
    if (a - 1.0).abs() < 1e-12 {
        return;
    }
    let factor = (1.0 - a) / a;
    for (i, &xo) in x_old.iter().enumerate().take(sys.n) {
        let d_base = sys.diag[i];
        sys.diag[i] = d_base / a;
        sys.rhs[i] += factor * d_base * xo;
    }
}

/// Green-Gauss cell gradient for a scalar field.
pub fn green_gauss_scalar(
    mesh: &UnstructuredMesh2D,
    bcs: &[RansBcKind],
    phi: &[f64],
    inlet_val: f64,
    wall_val: f64,
) -> Vec<[f64; 2]> {
    let mut grad = vec![[0.0f64; 2]; mesh.cells.len()];
    for face in &mesh.faces {
        let p = face.owner;
        let phi_f = if let Some(q) = face.neighbor {
            let w = face.interp_weight;
            w * phi[p] + (1.0 - w) * phi[q]
        } else {
            let pid = face.patch_id.unwrap();
            match &bcs[pid] {
                RansBcKind::VelocityInlet(_) | RansBcKind::Farfield(_, _) => inlet_val,
                RansBcKind::NoSlipWall | RansBcKind::MovingWall(_) => wall_val,
                _ => phi[p],
            }
        };
        let fx = phi_f * face.normal[0] * face.length;
        let fy = phi_f * face.normal[1] * face.length;
        grad[p][0] += fx;
        grad[p][1] += fy;
        if let Some(q) = face.neighbor {
            grad[q][0] -= fx;
            grad[q][1] -= fy;
        }
    }
    for (i, cell) in mesh.cells.iter().enumerate() {
        let inv_vol = 1.0 / cell.area.max(1e-18);
        grad[i][0] *= inv_vol;
        grad[i][1] *= inv_vol;
    }
    grad
}
