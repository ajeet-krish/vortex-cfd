use vortex_ir::BoundaryKind;

pub const KAPPA: f64 = 0.41;
pub const E_WALL: f64 = 9.8;
pub const C_MU: f64 = 0.09;

#[derive(Debug, Clone)]
pub enum RansBcKind {
    VelocityInlet([f64; 2]),
    PressureOutlet(f64),
    NoSlipWall,
    SlipWall,
    Symmetry,
    MovingWall([f64; 2]),
    Farfield([f64; 2], f64),
}

impl RansBcKind {
    pub fn from_ir(kind: &BoundaryKind) -> Result<Self, String> {
        match kind {
            BoundaryKind::VelocityInlet { velocity } => {
                Ok(Self::VelocityInlet([velocity[0], velocity[1]]))
            }
            BoundaryKind::PressureOutlet { p_gauge } => Ok(Self::PressureOutlet(*p_gauge)),
            BoundaryKind::NoSlipWall => Ok(Self::NoSlipWall),
            BoundaryKind::SlipWall => Ok(Self::SlipWall),
            BoundaryKind::Symmetry => Ok(Self::Symmetry),
            BoundaryKind::MovingWall { velocity } => {
                Ok(Self::MovingWall([velocity[0], velocity[1]]))
            }
            BoundaryKind::Farfield { velocity, p_gauge } => {
                Ok(Self::Farfield([velocity[0], velocity[1]], *p_gauge))
            }
            BoundaryKind::HeatFlux { .. } => Err(
                "HeatFlux boundary condition is not supported by steady incompressible RANS"
                    .to_string(),
            ),
        }
    }

    pub fn is_wall(&self) -> bool {
        matches!(self, Self::NoSlipWall | Self::MovingWall(_))
    }

    pub fn is_fixed_pressure(&self) -> bool {
        matches!(self, Self::PressureOutlet(_) | Self::Farfield(_, _))
    }
}

/// Evaluate wall shear stress magnitude `tau_w`, friction velocity `u_tau`,
/// effective tangential viscosity `mu_wall` (so `tau_w = mu_wall * u_tan / d_wall`),
/// and dimensionless wall distance `y_plus`.
pub fn wall_shear_and_yplus(
    u_tan_mag: f64,
    d_wall: f64,
    rho: f64,
    mu: f64,
    k_cell: f64,
    use_wall_function: bool,
) -> (f64, f64, f64, f64) {
    let nu = (mu / rho).max(1e-15);
    let d = d_wall.max(1e-12);
    let u_mag = u_tan_mag.abs();

    if !use_wall_function {
        let tau_w = mu * u_mag / d;
        let u_tau = (tau_w / rho).sqrt().max(1e-12);
        let y_plus = u_tau * d / nu;
        return (tau_w, u_tau, mu, y_plus);
    }

    // Initial estimate from laminar relation and k-based scale
    let u_tau_k = if k_cell > 0.0 {
        C_MU.powf(0.25) * k_cell.sqrt()
    } else {
        0.0
    };
    let u_tau_lam = (nu * u_mag / d).sqrt();
    let mut u_tau = u_tau_lam.max(u_tau_k).max(1e-12);

    // Check if inside viscous sublayer (y+ <= 11.225)
    let y_plus_test = u_tau * d / nu;
    if y_plus_test <= 11.225 {
        let tau_w = mu * u_mag / d;
        let u_tau_out = (tau_w / rho).sqrt().max(u_tau_k).max(1e-12);
        let y_plus = u_tau_out * d / nu;
        return (tau_w, u_tau_out, mu, y_plus);
    }

    // Solve log-law: u_mag / u_tau = (1/kappa) * ln(E * u_tau * d / nu)
    for _ in 0..8 {
        let yp = (u_tau * d / nu).max(11.225);
        let ln_term = (E_WALL * yp).ln();
        let f = u_tau * ln_term / KAPPA - u_mag;
        let df = (ln_term + 1.0) / KAPPA;
        let next = u_tau - f / df.max(1e-9);
        if (next - u_tau).abs() < 1e-10 * u_tau.max(1.0) {
            u_tau = next.max(1e-12);
            break;
        }
        u_tau = next.max(1e-12);
    }
    let y_plus = u_tau * d / nu;
    if y_plus <= 11.225 {
        let tau_w = mu * u_mag / d;
        return (tau_w, u_tau, mu, y_plus);
    }
    let u_tau_eff = u_tau.max(u_tau_k);
    let y_plus = u_tau_eff * d / nu;
    let tau_w = rho * u_tau * u_tau;
    let mu_wall = if u_mag > 1e-12 {
        (tau_w * d / u_mag).max(mu)
    } else {
        mu
    };
    (tau_w, u_tau_eff, mu_wall, y_plus)
}
