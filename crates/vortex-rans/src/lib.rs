pub mod bc;
pub mod linear;
pub mod mesh;
pub mod simple;
pub mod turbulence;

pub use bc::{wall_shear_and_yplus, RansBcKind};
pub use mesh::{
    generate_bfs_msh, generate_channel_msh, generate_flat_plate_msh, generate_naca0012_msh,
    UnstructuredMesh2D,
};
pub use simple::{
    run_simple, run_simple_with_checkpoint, ConvectionScheme, RansCheckpoint, RansConfig,
    RansDiagnostics, RansHistoryRow, RansResult, WallSample,
};
pub use turbulence::TurbulenceModel;

use std::fs;
use std::path::Path;

use vortex_ir::{BoundaryCondition, CaseDocument, GeometryKind, MeshFormat, RansParams};

pub struct RansSolver2D;

impl RansSolver2D {
    pub fn config_from_case(
        case: &CaseDocument,
        max_iter: usize,
        residual_tol: f64,
    ) -> Result<RansConfig, String> {
        let params: RansParams = case.rans.clone().unwrap_or_default();
        let rho = params.rho;
        if !rho.is_finite() || rho <= 0.0 {
            return Err(format!("invalid RANS density rho={rho}"));
        }
        let u_ref = case.fluid.u_inflow.abs().max(1e-6);
        let l_ref = case.ref_length.unwrap_or(1.0).abs().max(1e-6);
        let mu = match params.mu {
            Some(m) => {
                if !m.is_finite() || m <= 0.0 {
                    return Err(format!("invalid RANS viscosity mu={m}"));
                }
                m
            }
            None => rho * u_ref * l_ref / case.fluid.reynolds.max(1e-6),
        };
        let reference_area = params.reference_area.unwrap_or(l_ref).max(1e-6);
        let aoa_deg = params.aoa_deg.unwrap_or(0.0);

        // Validate enums early
        TurbulenceModel::parse(&params.turbulence_model)?;
        ConvectionScheme::parse(&params.convection_scheme)?;

        Ok(RansConfig {
            rho,
            mu,
            u_ref,
            l_ref,
            reference_area,
            aoa_deg,
            turbulence_model: params.turbulence_model,
            convection_scheme: params.convection_scheme,
            alpha_u: params.alpha_u,
            alpha_p: params.alpha_p,
            alpha_turb: params.alpha_turb,
            turbulence_intensity: params.turbulence_intensity,
            eddy_viscosity_ratio: params.eddy_viscosity_ratio,
            wall_function: params.wall_function,
            max_iter,
            residual_tol,
        })
    }

    pub fn load_mesh_from_case(
        case: &CaseDocument,
        base_dir: Option<&Path>,
    ) -> Result<UnstructuredMesh2D, String> {
        for entity in &case.geometry {
            if !entity.visible {
                continue;
            }
            if let GeometryKind::MeshFile { path, format, .. } = &entity.kind {
                let resolved = match base_dir {
                    Some(dir) if !Path::new(path).is_absolute() => dir.join(path),
                    _ => Path::new(path).to_path_buf(),
                };
                let text = fs::read_to_string(&resolved).map_err(|e| {
                    format!("failed to read RANS mesh '{}': {e}", resolved.display())
                })?;
                return match format {
                    MeshFormat::Msh => UnstructuredMesh2D::from_msh_ascii(&text),
                    MeshFormat::Su2 => UnstructuredMesh2D::from_su2(&text),
                    other => Err(format!(
                        "RANS requires Msh or Su2 mesh format, got {:?}",
                        other
                    )),
                };
            }
        }
        Err("RANS case has no visible MeshFile geometry entity (Msh or Su2)".to_string())
    }

    pub fn bind_bcs(
        mesh: &mut UnstructuredMesh2D,
        bcs: &[BoundaryCondition],
    ) -> Result<Vec<RansBcKind>, String> {
        let ir_bcs = mesh.bind_and_compute_wall_distances(bcs)?;
        ir_bcs.iter().map(RansBcKind::from_ir).collect()
    }

    pub fn solve(
        mesh: &mut UnstructuredMesh2D,
        case: &CaseDocument,
        max_iter: usize,
        residual_tol: f64,
        cancel_check: Option<&dyn Fn() -> bool>,
    ) -> Result<RansResult, String> {
        Self::solve_with_checkpoint(
            mesh,
            case,
            max_iter,
            residual_tol,
            cancel_check,
            None,
            None,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_checkpoint(
        mesh: &mut UnstructuredMesh2D,
        case: &CaseDocument,
        max_iter: usize,
        residual_tol: f64,
        cancel_check: Option<&dyn Fn() -> bool>,
        initial_checkpoint: Option<&RansCheckpoint>,
        on_checkpoint: Option<&mut dyn FnMut(&RansCheckpoint)>,
        checkpoint_interval: usize,
    ) -> Result<RansResult, String> {
        let cfg = Self::config_from_case(case, max_iter, residual_tol)?;
        let bcs = Self::bind_bcs(mesh, &case.boundaries)?;
        run_simple_with_checkpoint(
            mesh,
            &bcs,
            &cfg,
            cancel_check,
            initial_checkpoint,
            on_checkpoint,
            checkpoint_interval,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vortex_ir::{
        BoundaryCondition, BoundaryKind, CaseDocument, Dimension, DomainGrid, FluidParams,
        InletProfile, SolverBackend, WallTreatment,
    };

    fn channel_bcs(u_in: f64) -> Vec<BoundaryCondition> {
        vec![
            BoundaryCondition {
                id: "bc-inlet".to_string(),
                name: "Inlet".to_string(),
                target_patch: "inlet".to_string(),
                kind: BoundaryKind::VelocityInlet {
                    velocity: [u_in, 0.0, 0.0],
                },
            },
            BoundaryCondition {
                id: "bc-outlet".to_string(),
                name: "Outlet".to_string(),
                target_patch: "outlet".to_string(),
                kind: BoundaryKind::PressureOutlet { p_gauge: 0.0 },
            },
            BoundaryCondition {
                id: "bc-bottom".to_string(),
                name: "Bottom Wall".to_string(),
                target_patch: "bottom_wall".to_string(),
                kind: BoundaryKind::NoSlipWall,
            },
            BoundaryCondition {
                id: "bc-top".to_string(),
                name: "Top Wall".to_string(),
                target_patch: "top_wall".to_string(),
                kind: BoundaryKind::NoSlipWall,
            },
        ]
    }

    fn channel_case(re: f64, u_in: f64, model: &str) -> CaseDocument {
        CaseDocument {
            id: "test-channel".to_string(),
            name: "Channel Test".to_string(),
            dimension: Dimension::D2,
            backend: SolverBackend::RansFvm,
            grid: DomainGrid {
                nx: 40,
                ny: 20,
                nz: 1,
                lx: 10.0,
                ly: 1.0,
                lz: 0.0,
            },
            fluid: FluidParams {
                reynolds: re,
                mach: 0.05,
                gamma: 1.4,
                t_ref: 300.0,
                u_inflow: u_in,
            },
            geometry: vec![],
            boundaries: channel_bcs(u_in),
            wall_treatment: WallTreatment::NoSlip,
            inlet_profile: InletProfile::Uniform,
            ref_length: Some(1.0),
            internal_flow: true,
            initial_rest: false,
            min_tau: None,
            omega_max: None,
            trt: false,
            fp16_storage: false,
            disable_les: false,
            les_model: None,
            quarter_symmetry: false,
            thermal: None,
            rans: Some(RansParams {
                turbulence_model: model.to_string(),
                convection_scheme: "second_order".to_string(),
                rho: 1.0,
                mu: None,
                alpha_u: 0.65,
                alpha_p: 0.3,
                alpha_turb: 0.5,
                turbulence_intensity: 0.02,
                eddy_viscosity_ratio: 5.0,
                wall_function: true,
                reference_area: Some(1.0),
                aoa_deg: None,
            }),
            objective: None,
            deliverables: vec![],
            checks: None,
            allow_outside_envelope: false,
        }
    }

    #[test]
    fn fails_closed_on_unmapped_patch() {
        let msh = generate_channel_msh(10, 6, 4.0, 1.0, 0.0);
        let mut mesh = UnstructuredMesh2D::from_msh_ascii(&msh).unwrap();
        let mut bcs = channel_bcs(1.0);
        bcs.pop(); // drop top_wall
        let err = RansSolver2D::bind_bcs(&mut mesh, &bcs).unwrap_err();
        assert!(err.contains("top_wall"), "unexpected err: {err}");
    }

    #[test]
    fn fails_closed_on_unnamed_msh_boundary_edge() {
        // 1 quad with physical group on only 3 edges -> fail closed
        let bad_msh = "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n2\n1 1 \"inlet\"\n2 2 \"fluid\"\n$EndPhysicalNames\n$Nodes\n4\n1 0 0 0\n2 1 0 0\n3 1 1 0\n4 0 1 0\n$EndNodes\n$Elements\n2\n1 1 2 1 1 4 1\n2 3 2 2 2 1 2 3 4\n$EndElements\n";
        let err = UnstructuredMesh2D::from_msh_ascii(bad_msh).unwrap_err();
        assert!(err.contains("unmapped boundary edge"), "err={err}");
    }

    #[test]
    fn laminar_channel_poiseuille_profile_and_mass_conservation() {
        let msh = generate_channel_msh(32, 16, 12.0, 1.0, 0.0);
        let mut mesh = UnstructuredMesh2D::from_msh_ascii(&msh).unwrap();
        let case = channel_case(50.0, 1.0, "laminar");
        let res = RansSolver2D::solve(&mut mesh, &case, 800, 1e-3, None).unwrap();
        assert!(
            res.diagnostics.converged,
            "laminar channel did not converge: {:?}",
            res.diagnostics
        );
        assert!(
            res.diagnostics.net_mass_imbalance_rel < 1e-4,
            "mass imbalance={}",
            res.diagnostics.net_mass_imbalance_rel
        );
        // Check centerline velocity near outlet approaches 1.5 * u_in (Poiseuille)
        let mut max_u_outlet = 0.0f64;
        for (i, cell) in mesh.cells.iter().enumerate() {
            if cell.centroid[0] > 10.5 && (cell.centroid[1] - 0.5).abs() < 0.1 {
                max_u_outlet = max_u_outlet.max(res.u[i]);
            }
        }
        assert!(
            (max_u_outlet - 1.5).abs() < 0.08,
            "expected Poiseuille centerline ~1.5, got {max_u_outlet}"
        );
    }

    #[test]
    fn su2_mesh_parses_and_solves() {
        let su2 = "NDIME= 2\nNELEM= 4\n9 0 1 4 3\n9 1 2 5 4\n9 3 4 7 6\n9 4 5 8 7\nNPOIN= 9\n0.0 0.0 0\n1.0 0.0 1\n2.0 0.0 2\n0.0 0.5 3\n1.0 0.5 4\n2.0 0.5 5\n0.0 1.0 6\n1.0 1.0 7\n2.0 1.0 8\nNMARK= 4\nMARKER_TAG= inlet\nMARKER_ELEMS= 2\n3 0 3\n3 3 6\nMARKER_TAG= outlet\nMARKER_ELEMS= 2\n3 2 5\n3 5 8\nMARKER_TAG= bottom_wall\nMARKER_ELEMS= 2\n3 0 1\n3 1 2\nMARKER_TAG= top_wall\nMARKER_ELEMS= 2\n3 6 7\n3 7 8\n";
        let mut mesh = UnstructuredMesh2D::from_su2(su2).unwrap();
        assert_eq!(mesh.cells.len(), 4);
        let case = channel_case(100.0, 1.0, "spalart_allmaras");
        let res = RansSolver2D::solve(&mut mesh, &case, 150, 1e-4, None).unwrap();
        assert!(!res.diagnostics.diverged);
        assert!(res.diagnostics.y_plus_max > 0.0);
    }
}
