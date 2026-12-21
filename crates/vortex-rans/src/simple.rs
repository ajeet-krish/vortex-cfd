use serde::{Deserialize, Serialize};

use crate::bc::{wall_shear_and_yplus, RansBcKind};
use crate::linear::{solve_bicgstab, solve_pcg, SparseSystem};
use crate::mesh::UnstructuredMesh2D;
use crate::turbulence::{TurbulenceModel, TurbulenceState};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConvectionScheme {
    Upwind,
    SecondOrder,
}

impl ConvectionScheme {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "upwind" | "first_order" => Ok(Self::Upwind),
            "second_order" | "sou" | "linear_upwind" => Ok(Self::SecondOrder),
            other => Err(format!(
                "unsupported convection_scheme '{other}'; expected upwind or second_order"
            )),
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Upwind => "upwind",
            Self::SecondOrder => "second_order",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RansConfig {
    pub rho: f64,
    pub mu: f64,
    pub u_ref: f64,
    pub l_ref: f64,
    pub reference_area: f64,
    pub aoa_deg: f64,
    pub turbulence_model: String,
    pub convection_scheme: String,
    pub alpha_u: f64,
    pub alpha_p: f64,
    pub alpha_turb: f64,
    pub turbulence_intensity: f64,
    pub eddy_viscosity_ratio: f64,
    pub wall_function: bool,
    pub max_iter: usize,
    pub residual_tol: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RansHistoryRow {
    pub step: u64,
    pub res_mass: f64,
    pub res_u: f64,
    pub res_v: f64,
    pub res_turb: f64,
    pub res_max: f64,
    pub max_speed: f64,
    pub cd: f64,
    pub cl: f64,
    pub mass_imbalance_rel: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WallSample {
    pub patch: String,
    pub x: f64,
    pub y: f64,
    pub cp: f64,
    pub cf: f64,
    pub tau_w: f64,
    pub y_plus: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RansDiagnostics {
    pub cells: usize,
    pub faces: usize,
    pub turbulence_model: String,
    pub convection_scheme: String,
    pub y_plus_min: f64,
    pub y_plus_mean: f64,
    pub y_plus_max: f64,
    pub eddy_viscosity_ratio_mean: f64,
    pub eddy_viscosity_ratio_max: f64,
    pub net_mass_imbalance_rel: f64,
    pub cd: f64,
    pub cl: f64,
    pub reattachment_x_over_h: Option<f64>,
    pub converged: bool,
    pub diverged: bool,
    pub iterations: usize,
    pub final_res_mass: f64,
    pub final_res_u: f64,
    pub final_res_v: f64,
    pub final_res_turb: f64,
    pub final_res_max: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RansResult {
    pub diagnostics: RansDiagnostics,
    pub history: Vec<RansHistoryRow>,
    pub wall_profile: Vec<WallSample>,
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    pub p: Vec<f64>,
    pub mu_t: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RansCheckpoint {
    pub iter: usize,
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    pub p: Vec<f64>,
    pub mdot_f: Vec<f64>,
    pub mu_t: Vec<f64>,
    pub nu_tilde: Vec<f64>,
    pub k: Vec<f64>,
    pub omega: Vec<f64>,
}

pub fn run_simple(
    mesh: &UnstructuredMesh2D,
    bcs: &[RansBcKind],
    cfg: &RansConfig,
    cancel_check: Option<&dyn Fn() -> bool>,
) -> Result<RansResult, String> {
    run_simple_with_checkpoint(mesh, bcs, cfg, cancel_check, None, None, 0)
}

pub fn run_simple_with_checkpoint(
    mesh: &UnstructuredMesh2D,
    bcs: &[RansBcKind],
    cfg: &RansConfig,
    cancel_check: Option<&dyn Fn() -> bool>,
    initial_checkpoint: Option<&RansCheckpoint>,
    mut on_checkpoint: Option<&mut dyn FnMut(&RansCheckpoint)>,
    checkpoint_interval: usize,
) -> Result<RansResult, String> {
    let turb_model = TurbulenceModel::parse(&cfg.turbulence_model)?;
    let conv_scheme = ConvectionScheme::parse(&cfg.convection_scheme)?;
    let n = mesh.cells.len();
    let nf = mesh.faces.len();
    if n == 0 {
        return Err("mesh has 0 cells".to_string());
    }

    let rho = cfg.rho.max(1e-9);
    let mu = cfg.mu.max(1e-12);
    let u_ref = cfg.u_ref.abs().max(1e-6);
    let l_ref = cfg.l_ref.abs().max(1e-6);
    let alpha_u = cfg.alpha_u.clamp(0.1, 0.95);
    let alpha_p = cfg.alpha_p.clamp(0.05, 0.8);
    let alpha_turb = cfg.alpha_turb.clamp(0.1, 0.95);

    // Initialize velocity from first inlet or farfield BC, else 0.
    let mut u_init = [0.0f64; 2];
    for bc in bcs {
        match bc {
            RansBcKind::VelocityInlet(v) | RansBcKind::Farfield(v, _) => {
                u_init = *v;
                break;
            }
            _ => {}
        }
    }

    let mut u = vec![u_init[0]; n];
    let mut v = vec![u_init[1]; n];
    let mut p = vec![0.0f64; n];
    let mut p_prime = vec![0.0f64; n];
    let mut mdot_f = vec![0.0f64; nf];
    for (fid, face) in mesh.faces.iter().enumerate() {
        let uf = if let Some(q) = face.neighbor {
            let w = face.interp_weight;
            [
                w * u[face.owner] + (1.0 - w) * u[q],
                w * v[face.owner] + (1.0 - w) * v[q],
            ]
        } else {
            match &bcs[face.patch_id.unwrap()] {
                RansBcKind::VelocityInlet(vel) | RansBcKind::Farfield(vel, _) => *vel,
                RansBcKind::NoSlipWall | RansBcKind::MovingWall(_) => [0.0, 0.0],
                _ => [u[face.owner], v[face.owner]],
            }
        };
        mdot_f[fid] = rho * (uf[0] * face.normal[0] + uf[1] * face.normal[1]) * face.length;
    }

    let has_fixed_p = bcs.iter().any(|b| b.is_fixed_pressure());
    let mut turb = TurbulenceState::new(
        turb_model,
        n,
        rho,
        mu,
        u_ref,
        cfg.turbulence_intensity,
        cfg.eddy_viscosity_ratio,
        l_ref,
    );

    let mut sys_u = SparseSystem::new(n);
    let mut sys_v = SparseSystem::new(n);
    let mut sys_p = SparseSystem::new(n);
    let mut sys_t = SparseSystem::new(n);
    let mut a_p_mom = vec![1.0f64; n];

    let mut start_iter = 1usize;
    if let Some(ckpt) = initial_checkpoint {
        if ckpt.u.len() != n
            || ckpt.v.len() != n
            || ckpt.p.len() != n
            || ckpt.mdot_f.len() != nf
            || ckpt.mu_t.len() != n
            || ckpt.nu_tilde.len() != n
            || ckpt.k.len() != n
            || ckpt.omega.len() != n
        {
            return Err("RANS checkpoint buffer length mismatch".to_string());
        }
        u.copy_from_slice(&ckpt.u);
        v.copy_from_slice(&ckpt.v);
        p.copy_from_slice(&ckpt.p);
        mdot_f.copy_from_slice(&ckpt.mdot_f);
        turb.mu_t.copy_from_slice(&ckpt.mu_t);
        turb.nu_tilde.copy_from_slice(&ckpt.nu_tilde);
        turb.k.copy_from_slice(&ckpt.k);
        turb.omega.copy_from_slice(&ckpt.omega);
        start_iter = ckpt.iter.saturating_add(1);
    }

    let mut history = Vec::new();
    let mut converged = false;
    let mut diverged = false;
    let mut iters_done = initial_checkpoint.map(|c| c.iter).unwrap_or(0);
    let mut last_res = (1.0, 1.0, 1.0, 0.0, 1.0, 0.0);

    let mdot_scale = (rho * u_ref * l_ref).max(1e-12);
    let mom_scale = (rho * u_ref * u_ref * l_ref).max(1e-12);

    for iter in start_iter..=cfg.max_iter {
        if let Some(check) = cancel_check {
            if check() {
                if let Some(cb) = on_checkpoint.as_mut() {
                    cb(&RansCheckpoint {
                        iter: iters_done,
                        u: u.clone(),
                        v: v.clone(),
                        p: p.clone(),
                        mdot_f: mdot_f.clone(),
                        mu_t: turb.mu_t.clone(),
                        nu_tilde: turb.nu_tilde.clone(),
                        k: turb.k.clone(),
                        omega: turb.omega.clone(),
                    });
                }
                break;
            }
        }
        iters_done = iter;

        // 1. Cell gradients for u, v, p
        let grad_u = compute_velocity_grad(mesh, bcs, &u, &v, 0);
        let grad_v = compute_velocity_grad(mesh, bcs, &u, &v, 1);
        let grad_p = compute_pressure_grad(mesh, bcs, &p);

        let lim_u = if conv_scheme == ConvectionScheme::SecondOrder {
            barth_jespersen_limiter(mesh, &u, &grad_u)
        } else {
            vec![0.0; n]
        };
        let lim_v = if conv_scheme == ConvectionScheme::SecondOrder {
            barth_jespersen_limiter(mesh, &v, &grad_v)
        } else {
            vec![0.0; n]
        };

        // 2. Assemble u and v momentum systems
        sys_u.clear();
        sys_v.clear();

        for (fid, face) in mesh.faces.iter().enumerate() {
            let p_idx = face.owner;
            let mdot = mdot_f[fid];
            if let Some(q_idx) = face.neighbor {
                let w = face.interp_weight;
                let mu_eff = mu + w * turb.mu_t[p_idx] + (1.0 - w) * turb.mu_t[q_idx];
                let diff = mu_eff * face.length / face.d_ortho;
                let f_p = mdot.max(0.0);
                let f_q = (-mdot).max(0.0);

                sys_u.diag[p_idx] += f_p + diff;
                sys_u.add_off(p_idx, q_idx, -(f_q + diff));
                sys_u.diag[q_idx] += f_q + diff;
                sys_u.add_off(q_idx, p_idx, -(f_p + diff));

                sys_v.diag[p_idx] += f_p + diff;
                sys_v.add_off(p_idx, q_idx, -(f_q + diff));
                sys_v.diag[q_idx] += f_q + diff;
                sys_v.add_off(q_idx, p_idx, -(f_p + diff));

                // Second-order upwind deferred correction
                if conv_scheme == ConvectionScheme::SecondOrder && iter > 2 {
                    let (up, r_x, r_y) = if mdot >= 0.0 {
                        (
                            p_idx,
                            face.centroid[0] - mesh.cells[p_idx].centroid[0],
                            face.centroid[1] - mesh.cells[p_idx].centroid[1],
                        )
                    } else {
                        (
                            q_idx,
                            face.centroid[0] - mesh.cells[q_idx].centroid[0],
                            face.centroid[1] - mesh.cells[q_idx].centroid[1],
                        )
                    };
                    let du_corr = lim_u[up] * (grad_u[up][0] * r_x + grad_u[up][1] * r_y);
                    let dv_corr = lim_v[up] * (grad_v[up][0] * r_x + grad_v[up][1] * r_y);
                    sys_u.rhs[p_idx] -= mdot * du_corr;
                    sys_u.rhs[q_idx] += mdot * du_corr;
                    sys_v.rhs[p_idx] -= mdot * dv_corr;
                    sys_v.rhs[q_idx] += mdot * dv_corr;
                }
            } else {
                let pid = face.patch_id.unwrap();
                let bc = &bcs[pid];
                let mu_eff = mu + turb.mu_t[p_idx];
                let diff = mu_eff * face.length / face.d_ortho;
                match bc {
                    RansBcKind::VelocityInlet(vel) => {
                        let f_out = mdot.max(0.0);
                        let f_in = (-mdot).max(0.0);
                        sys_u.diag[p_idx] += f_out + diff;
                        sys_u.rhs[p_idx] += (f_in + diff) * vel[0];
                        sys_v.diag[p_idx] += f_out + diff;
                        sys_v.rhs[p_idx] += (f_in + diff) * vel[1];
                    }
                    RansBcKind::Farfield(vel, _) => {
                        if mdot < 0.0 {
                            sys_u.diag[p_idx] += diff;
                            sys_u.rhs[p_idx] += ((-mdot) + diff) * vel[0];
                            sys_v.diag[p_idx] += diff;
                            sys_v.rhs[p_idx] += ((-mdot) + diff) * vel[1];
                        } else {
                            sys_u.diag[p_idx] += mdot;
                            sys_v.diag[p_idx] += mdot;
                        }
                    }
                    RansBcKind::PressureOutlet(_) => {
                        if mdot >= 0.0 {
                            sys_u.diag[p_idx] += mdot;
                            sys_v.diag[p_idx] += mdot;
                        } else {
                            // Weak backflow stabilization
                            sys_u.diag[p_idx] += (-mdot) * 0.5;
                            sys_u.rhs[p_idx] += (-mdot) * 0.5 * u[p_idx];
                            sys_v.diag[p_idx] += (-mdot) * 0.5;
                            sys_v.rhs[p_idx] += (-mdot) * 0.5 * v[p_idx];
                        }
                    }
                    RansBcKind::NoSlipWall | RansBcKind::MovingWall(_) => {
                        let u_w = match bc {
                            RansBcKind::MovingWall(vel) => *vel,
                            _ => [0.0, 0.0],
                        };
                        let nx = face.normal[0];
                        let ny = face.normal[1];
                        let rel_x = u[p_idx] - u_w[0];
                        let rel_y = v[p_idx] - u_w[1];
                        let un = rel_x * nx + rel_y * ny;
                        let ut_x = rel_x - un * nx;
                        let ut_y = rel_y - un * ny;
                        let u_tan_mag = (ut_x * ut_x + ut_y * ut_y).sqrt();
                        let k_c = if turb_model == TurbulenceModel::KOmegaSst {
                            turb.k[p_idx]
                        } else {
                            0.0
                        };
                        let use_wf = cfg.wall_function && turb_model != TurbulenceModel::Laminar;
                        let (_, _, mu_wall, _) =
                            wall_shear_and_yplus(u_tan_mag, face.d_ortho, rho, mu, k_c, use_wf);
                        let d_w = mu_wall * face.length / face.d_ortho;
                        // Tangential shear + normal damping
                        sys_u.diag[p_idx] += d_w * (1.0 - nx * nx);
                        sys_u.rhs[p_idx] +=
                            d_w * ((1.0 - nx * nx) * u_w[0] + nx * ny * (v[p_idx] - u_w[1]));
                        sys_v.diag[p_idx] += d_w * (1.0 - ny * ny);
                        sys_v.rhs[p_idx] +=
                            d_w * ((1.0 - ny * ny) * u_w[1] + nx * ny * (u[p_idx] - u_w[0]));
                    }
                    RansBcKind::SlipWall | RansBcKind::Symmetry => {
                        // Zero normal velocity, zero tangential shear
                        let nx = face.normal[0];
                        let ny = face.normal[1];
                        let pen = (mu_eff * face.length / face.d_ortho) * 10.0;
                        sys_u.diag[p_idx] += pen * nx * nx;
                        sys_u.rhs[p_idx] -= pen * nx * ny * v[p_idx];
                        sys_v.diag[p_idx] += pen * ny * ny;
                        sys_v.rhs[p_idx] -= pen * nx * ny * u[p_idx];
                    }
                }
            }
        }

        // Pressure gradient source
        for (i, gp) in grad_p.iter().enumerate() {
            let vol = mesh.cells[i].area;
            sys_u.rhs[i] -= gp[0] * vol;
            sys_v.rhs[i] -= gp[1] * vol;
        }

        let res_u = pde_residual(&sys_u, &u, mom_scale);
        let res_v = pde_residual(&sys_v, &v, mom_scale);

        // Under-relaxation for momentum
        let factor_u = (1.0 - alpha_u) / alpha_u;
        for i in 0..n {
            let d_u = sys_u.diag[i].max(1e-18);
            let d_v = sys_v.diag[i].max(1e-18);
            let d_avg = 0.5 * (d_u + d_v) / alpha_u;
            a_p_mom[i] = d_avg;

            sys_u.diag[i] = d_u / alpha_u;
            sys_u.rhs[i] += factor_u * d_u * u[i];
            sys_v.diag[i] = d_v / alpha_u;
            sys_v.rhs[i] += factor_u * d_v * v[i];
        }

        solve_bicgstab(&sys_u, &mut u, 40, 1e-3);
        solve_bicgstab(&sys_v, &mut v, 40, 1e-3);

        // 3. Rhie-Chow face mass fluxes and pressure correction
        sys_p.clear();
        let mut cell_mass_imb = vec![0.0f64; n];
        let mut inflow_mass = 0.0f64;
        let mut net_boundary_mass = 0.0f64;

        for (fid, face) in mesh.faces.iter().enumerate() {
            let p_idx = face.owner;
            if let Some(q_idx) = face.neighbor {
                let w = face.interp_weight;
                let u_f = w * u[p_idx] + (1.0 - w) * u[q_idx];
                let v_f = w * v[p_idx] + (1.0 - w) * v[q_idx];
                let d_p = mesh.cells[p_idx].area / a_p_mom[p_idx].max(1e-18);
                let d_q = mesh.cells[q_idx].area / a_p_mom[q_idx].max(1e-18);
                let d_f = w * d_p + (1.0 - w) * d_q;

                let dx = mesh.cells[q_idx].centroid[0] - mesh.cells[p_idx].centroid[0];
                let dy = mesh.cells[q_idx].centroid[1] - mesh.cells[p_idx].centroid[1];
                let d_pn = (dx * dx + dy * dy).sqrt().max(1e-14);
                let dp_dn = (p[q_idx] - p[p_idx]) / d_pn;
                let grad_p_avg_n = (w * grad_p[p_idx][0] + (1.0 - w) * grad_p[q_idx][0])
                    * face.normal[0]
                    + (w * grad_p[p_idx][1] + (1.0 - w) * grad_p[q_idx][1]) * face.normal[1];
                let u_rc_n =
                    (u_f * face.normal[0] + v_f * face.normal[1]) - d_f * (dp_dn - grad_p_avg_n);

                let mdot = rho * u_rc_n * face.length;
                mdot_f[fid] = mdot;
                cell_mass_imb[p_idx] += mdot;
                cell_mass_imb[q_idx] -= mdot;

                let coeff = rho * d_f * face.length / face.d_ortho;
                sys_p.diag[p_idx] += coeff;
                sys_p.add_off(p_idx, q_idx, -coeff);
                sys_p.diag[q_idx] += coeff;
                sys_p.add_off(q_idx, p_idx, -coeff);
            } else {
                let pid = face.patch_id.unwrap();
                let bc = &bcs[pid];
                let mdot = match bc {
                    RansBcKind::VelocityInlet(vel) => {
                        let m =
                            rho * (vel[0] * face.normal[0] + vel[1] * face.normal[1]) * face.length;
                        if m < 0.0 {
                            inflow_mass += -m;
                        }
                        m
                    }
                    RansBcKind::NoSlipWall
                    | RansBcKind::MovingWall(_)
                    | RansBcKind::SlipWall
                    | RansBcKind::Symmetry => 0.0,
                    RansBcKind::PressureOutlet(p_g) => {
                        let d_p = mesh.cells[p_idx].area / a_p_mom[p_idx].max(1e-18);
                        let dp_dn = (p_g - p[p_idx]) / face.d_ortho;
                        let grad_p_n =
                            grad_p[p_idx][0] * face.normal[0] + grad_p[p_idx][1] * face.normal[1];
                        let un = u[p_idx] * face.normal[0] + v[p_idx] * face.normal[1]
                            - d_p * (dp_dn - grad_p_n);
                        let coeff = rho * d_p * face.length / face.d_ortho;
                        sys_p.diag[p_idx] += coeff;
                        let m = rho * un * face.length;
                        if m < 0.0 {
                            inflow_mass += -m;
                        }
                        m
                    }
                    RansBcKind::Farfield(vel, p_g) => {
                        let d_p = mesh.cells[p_idx].area / a_p_mom[p_idx].max(1e-18);
                        let un_inf = vel[0] * face.normal[0] + vel[1] * face.normal[1];
                        let coeff = rho * d_p * face.length / face.d_ortho;
                        sys_p.diag[p_idx] += coeff;
                        if un_inf < 0.0 {
                            inflow_mass += -rho * un_inf * face.length;
                            rho * un_inf * face.length
                        } else {
                            let dp_dn = (p_g - p[p_idx]) / face.d_ortho;
                            let grad_p_n = grad_p[p_idx][0] * face.normal[0]
                                + grad_p[p_idx][1] * face.normal[1];
                            let un = u[p_idx] * face.normal[0] + v[p_idx] * face.normal[1]
                                - d_p * (dp_dn - grad_p_n);
                            rho * un * face.length
                        }
                    }
                };
                mdot_f[fid] = mdot;
                cell_mass_imb[p_idx] += mdot;
                net_boundary_mass += mdot;
            }
        }

        let mut mass_l2 = 0.0f64;
        for (rhs_p, &imb) in sys_p.rhs.iter_mut().zip(cell_mass_imb.iter()) {
            *rhs_p = -imb;
            mass_l2 += imb * imb;
        }
        let res_mass = mass_l2.sqrt() / mdot_scale.max(inflow_mass);
        let mass_imbalance_rel = net_boundary_mass.abs() / inflow_mass.max(mdot_scale);

        if !has_fixed_p {
            let penalty = 1e12 * sys_p.diag[0].abs().max(1.0);
            sys_p.diag[0] += penalty;
            sys_p.rhs[0] = 0.0;
        }

        p_prime.fill(0.0);
        solve_pcg(&sys_p, &mut p_prime, 200, 1e-4);

        // 4. Correct p, u, v, and mdot_f
        let grad_pp = compute_pressure_grad(mesh, bcs, &p_prime);
        let p_ref_offset = if !has_fixed_p { p[0] } else { 0.0 };
        for i in 0..n {
            let pp = if p_prime[i].is_finite() {
                p_prime[i]
            } else {
                0.0
            };
            p[i] = p[i] + alpha_p * pp - p_ref_offset;
            let d_p = mesh.cells[i].area / a_p_mom[i].max(1e-18);
            u[i] -= d_p * grad_pp[i][0];
            v[i] -= d_p * grad_pp[i][1];
        }
        for (fid, face) in mesh.faces.iter().enumerate() {
            let p_idx = face.owner;
            if let Some(q_idx) = face.neighbor {
                let w = face.interp_weight;
                let d_p = mesh.cells[p_idx].area / a_p_mom[p_idx].max(1e-18);
                let d_q = mesh.cells[q_idx].area / a_p_mom[q_idx].max(1e-18);
                let d_f = w * d_p + (1.0 - w) * d_q;
                mdot_f[fid] -=
                    rho * d_f * face.length * (p_prime[q_idx] - p_prime[p_idx]) / face.d_ortho;
            } else {
                let pid = face.patch_id.unwrap();
                if bcs[pid].is_fixed_pressure() {
                    let d_p = mesh.cells[p_idx].area / a_p_mom[p_idx].max(1e-18);
                    mdot_f[fid] += rho * d_p * face.length * p_prime[p_idx] / face.d_ortho;
                }
            }
        }

        // 5. Turbulence transport
        let res_turb = turb.step(
            mesh, bcs, rho, mu, &mdot_f, &grad_u, &grad_v, alpha_turb, &mut sys_t,
        );

        let mut max_speed = 0.0f64;
        let mut all_finite = true;
        for i in 0..n {
            if !u[i].is_finite() || !v[i].is_finite() || !p[i].is_finite() {
                all_finite = false;
                break;
            }
            let spd = (u[i] * u[i] + v[i] * v[i]).sqrt();
            if spd > max_speed {
                max_speed = spd;
            }
        }
        if !all_finite || max_speed > 100.0 * u_ref {
            diverged = true;
            last_res = (
                res_mass,
                res_u,
                res_v,
                res_turb,
                f64::NAN,
                mass_imbalance_rel,
            );
            break;
        }

        let res_max = res_mass.max(res_u).max(res_v).max(res_turb);
        last_res = (
            res_mass,
            res_u,
            res_v,
            res_turb,
            res_max,
            mass_imbalance_rel,
        );

        if iter == 1 || iter % 2 == 0 || res_max <= cfg.residual_tol || iter == cfg.max_iter {
            let (cd, cl, _, _, _, _, _) =
                extract_wall_diagnostics(mesh, bcs, &u, &v, &p, &turb.k, turb_model, cfg);
            history.push(RansHistoryRow {
                step: iter as u64,
                res_mass,
                res_u,
                res_v,
                res_turb,
                res_max,
                max_speed,
                cd,
                cl,
                mass_imbalance_rel,
            });
        }

        if checkpoint_interval > 0 && iter % checkpoint_interval == 0 {
            if let Some(cb) = on_checkpoint.as_mut() {
                cb(&RansCheckpoint {
                    iter,
                    u: u.clone(),
                    v: v.clone(),
                    p: p.clone(),
                    mdot_f: mdot_f.clone(),
                    mu_t: turb.mu_t.clone(),
                    nu_tilde: turb.nu_tilde.clone(),
                    k: turb.k.clone(),
                    omega: turb.omega.clone(),
                });
            }
        }

        if iter >= 20 && res_max <= cfg.residual_tol {
            converged = true;
            break;
        }
    }

    let (cd, cl, yp_min, yp_mean, yp_max, wall_profile, reattach_x) =
        extract_wall_diagnostics(mesh, bcs, &u, &v, &p, &turb.k, turb_model, cfg);

    let mut ratio_sum = 0.0f64;
    let mut ratio_max = 0.0f64;
    for &mt in &turb.mu_t {
        let r = mt / mu;
        ratio_sum += r;
        if r > ratio_max {
            ratio_max = r;
        }
    }
    let ratio_mean = ratio_sum / n as f64;

    Ok(RansResult {
        diagnostics: RansDiagnostics {
            cells: n,
            faces: nf,
            turbulence_model: turb_model.label().to_string(),
            convection_scheme: conv_scheme.label().to_string(),
            y_plus_min: yp_min,
            y_plus_mean: yp_mean,
            y_plus_max: yp_max,
            eddy_viscosity_ratio_mean: ratio_mean,
            eddy_viscosity_ratio_max: ratio_max,
            net_mass_imbalance_rel: last_res.5,
            cd,
            cl,
            reattachment_x_over_h: reattach_x,
            converged,
            diverged,
            iterations: iters_done,
            final_res_mass: last_res.0,
            final_res_u: last_res.1,
            final_res_v: last_res.2,
            final_res_turb: last_res.3,
            final_res_max: last_res.4,
        },
        history,
        wall_profile,
        u,
        v,
        p,
        mu_t: turb.mu_t,
    })
}

fn pde_residual(sys: &SparseSystem, x: &[f64], scale: f64) -> f64 {
    let mut r2 = 0.0f64;
    let mut b2 = 0.0f64;
    let mut dx2 = 0.0f64;
    for i in 0..sys.n {
        let diag_x = sys.diag[i] * x[i];
        let mut ax = diag_x;
        for &(j, val) in &sys.off[i] {
            ax += val * x[j];
        }
        let r = sys.rhs[i] - ax;
        r2 += r * r;
        b2 += sys.rhs[i] * sys.rhs[i];
        dx2 += diag_x * diag_x;
    }
    let denom = b2.sqrt().max(dx2.sqrt()).max(scale * 1e-3).max(1e-12);
    r2.sqrt() / denom
}

fn compute_velocity_grad(
    mesh: &UnstructuredMesh2D,
    bcs: &[RansBcKind],
    u: &[f64],
    v: &[f64],
    comp: usize,
) -> Vec<[f64; 2]> {
    let field = if comp == 0 { u } else { v };
    let mut grad = vec![[0.0f64; 2]; mesh.cells.len()];
    for face in &mesh.faces {
        let p = face.owner;
        let phi_f = if let Some(q) = face.neighbor {
            let w = face.interp_weight;
            w * field[p] + (1.0 - w) * field[q]
        } else {
            let pid = face.patch_id.unwrap();
            match &bcs[pid] {
                RansBcKind::VelocityInlet(vel) | RansBcKind::Farfield(vel, _) => vel[comp],
                RansBcKind::NoSlipWall => 0.0,
                RansBcKind::MovingWall(vel) => vel[comp],
                _ => field[p],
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
        let inv = 1.0 / cell.area.max(1e-18);
        grad[i][0] *= inv;
        grad[i][1] *= inv;
    }
    grad
}

fn compute_pressure_grad(
    mesh: &UnstructuredMesh2D,
    bcs: &[RansBcKind],
    p: &[f64],
) -> Vec<[f64; 2]> {
    let mut grad = vec![[0.0f64; 2]; mesh.cells.len()];
    for face in &mesh.faces {
        let owner = face.owner;
        let pf = if let Some(neigh) = face.neighbor {
            let w = face.interp_weight;
            w * p[owner] + (1.0 - w) * p[neigh]
        } else {
            let pid = face.patch_id.unwrap();
            match &bcs[pid] {
                RansBcKind::PressureOutlet(pg) | RansBcKind::Farfield(_, pg) => *pg,
                _ => p[owner],
            }
        };
        let fx = pf * face.normal[0] * face.length;
        let fy = pf * face.normal[1] * face.length;
        grad[owner][0] += fx;
        grad[owner][1] += fy;
        if let Some(neigh) = face.neighbor {
            grad[neigh][0] -= fx;
            grad[neigh][1] -= fy;
        }
    }
    for (i, cell) in mesh.cells.iter().enumerate() {
        let inv = 1.0 / cell.area.max(1e-18);
        grad[i][0] *= inv;
        grad[i][1] *= inv;
    }
    grad
}

fn barth_jespersen_limiter(mesh: &UnstructuredMesh2D, phi: &[f64], grad: &[[f64; 2]]) -> Vec<f64> {
    let n = mesh.cells.len();
    let mut phi_min = phi.to_vec();
    let mut phi_max = phi.to_vec();
    for face in &mesh.faces {
        if let Some(q) = face.neighbor {
            let p = face.owner;
            phi_min[p] = phi_min[p].min(phi[q]);
            phi_max[p] = phi_max[p].max(phi[q]);
            phi_min[q] = phi_min[q].min(phi[p]);
            phi_max[q] = phi_max[q].max(phi[p]);
        }
    }
    let mut lim = vec![1.0f64; n];
    for (i, cell) in mesh.cells.iter().enumerate() {
        let mut psi = 1.0f64;
        for &fid in &cell.faces {
            let face = &mesh.faces[fid];
            if face.neighbor.is_none() {
                continue;
            }
            let rx = face.centroid[0] - cell.centroid[0];
            let ry = face.centroid[1] - cell.centroid[1];
            let dphi = grad[i][0] * rx + grad[i][1] * ry;
            if dphi > 1e-14 {
                psi = psi.min((phi_max[i] - phi[i]) / dphi);
            } else if dphi < -1e-14 {
                psi = psi.min((phi_min[i] - phi[i]) / dphi);
            }
        }
        lim[i] = psi.clamp(0.0, 1.0);
    }
    lim
}

#[allow(clippy::too_many_arguments)]
fn extract_wall_diagnostics(
    mesh: &UnstructuredMesh2D,
    bcs: &[RansBcKind],
    u: &[f64],
    v: &[f64],
    p: &[f64],
    k: &[f64],
    turb_model: TurbulenceModel,
    cfg: &RansConfig,
) -> (f64, f64, f64, f64, f64, Vec<WallSample>, Option<f64>) {
    let rho = cfg.rho.max(1e-9);
    let mu = cfg.mu.max(1e-12);
    let q_inf = (0.5 * rho * cfg.u_ref * cfg.u_ref).max(1e-12);
    let area_ref = cfg.reference_area.max(1e-12);
    let aoa_rad = cfg.aoa_deg.to_radians();
    let cos_a = aoa_rad.cos();
    let sin_a = aoa_rad.sin();

    let mut fx_tot = 0.0f64;
    let mut fy_tot = 0.0f64;
    let mut yp_min = f64::INFINITY;
    let mut yp_max = 0.0f64;
    let mut yp_sum = 0.0f64;
    let mut wall_count = 0usize;
    let mut wall_profile = Vec::new();

    for (pid, patch) in mesh.patches.iter().enumerate() {
        if !bcs[pid].is_wall() {
            continue;
        }
        let u_wall = match &bcs[pid] {
            RansBcKind::MovingWall(vel) => *vel,
            _ => [0.0, 0.0],
        };
        let use_wf = cfg.wall_function && turb_model != TurbulenceModel::Laminar;
        for &fid in &patch.faces {
            let face = &mesh.faces[fid];
            let c = face.owner;
            let nx = face.normal[0];
            let ny = face.normal[1];
            let rel_x = u[c] - u_wall[0];
            let rel_y = v[c] - u_wall[1];
            let un = rel_x * nx + rel_y * ny;
            let ut_x = rel_x - un * nx;
            let ut_y = rel_y - un * ny;
            let u_tan_mag = (ut_x * ut_x + ut_y * ut_y).sqrt();
            let k_c = if turb_model == TurbulenceModel::KOmegaSst {
                k[c]
            } else {
                0.0
            };
            let (tau_w, _, _, yp) =
                wall_shear_and_yplus(u_tan_mag, face.d_ortho, rho, mu, k_c, use_wf);

            // Force exerted ON the wall by fluid:
            // pressure pushes along outward normal n (which points INTO wall): p * n * L
            // shear pulls along tangential velocity direction ut: tau_w * (ut / |ut|) * L
            let (sx, sy) = if u_tan_mag > 1e-14 {
                (tau_w * ut_x / u_tan_mag, tau_w * ut_y / u_tan_mag)
            } else {
                (0.0, 0.0)
            };
            fx_tot += (p[c] * nx + sx) * face.length;
            fy_tot += (p[c] * ny + sy) * face.length;

            // Signed tau_w along +x for flat-plate / step bottom-wall profile
            let signed_tau = if ut_x >= 0.0 { tau_w } else { -tau_w };
            wall_profile.push(WallSample {
                patch: patch.name.clone(),
                x: face.centroid[0],
                y: face.centroid[1],
                cp: p[c] / q_inf,
                cf: signed_tau / q_inf,
                tau_w: signed_tau,
                y_plus: yp,
            });

            yp_min = yp_min.min(yp);
            yp_max = yp_max.max(yp);
            yp_sum += yp;
            wall_count += 1;
        }
    }

    let (yp_min_out, yp_mean_out, yp_max_out) = if wall_count > 0 {
        (yp_min, yp_sum / wall_count as f64, yp_max)
    } else {
        (0.0, 0.0, 0.0)
    };

    let f_drag = fx_tot * cos_a + fy_tot * sin_a;
    let f_lift = -fx_tot * sin_a + fy_tot * cos_a;
    let cd = f_drag / (q_inf * area_ref);
    let cl = f_lift / (q_inf * area_ref);

    // Detect reattachment point on `bottom_wall` (where tau_w crosses from negative to positive for x > 0)
    let mut bottom_pts: Vec<&WallSample> = wall_profile
        .iter()
        .filter(|s| s.patch == "bottom_wall" && s.x > 0.0)
        .collect();
    bottom_pts.sort_by(|a, b| a.x.partial_cmp(&b.x).unwrap_or(std::cmp::Ordering::Equal));
    let mut reattach_x = None;
    for pair in bottom_pts.windows(2) {
        if pair[0].tau_w < 0.0 && pair[1].tau_w >= 0.0 {
            let frac = (-pair[0].tau_w) / (pair[1].tau_w - pair[0].tau_w).max(1e-18);
            let xr = pair[0].x + frac * (pair[1].x - pair[0].x);
            reattach_x = Some(xr / cfg.l_ref.max(1e-12));
            break;
        }
    }

    (
        cd,
        cl,
        yp_min_out,
        yp_mean_out,
        yp_max_out,
        wall_profile,
        reattach_x,
    )
}
