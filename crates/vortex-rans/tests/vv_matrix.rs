use vortex_ir::{
    BoundaryCondition, BoundaryKind, CaseDocument, Dimension, DomainGrid, FluidParams,
    InletProfile, RansParams, SolverBackend, WallTreatment,
};
use vortex_rans::{
    generate_bfs_msh, generate_flat_plate_msh, generate_naca0012_msh, RansSolver2D,
    UnstructuredMesh2D,
};

fn rans_case(
    id: &str,
    re: f64,
    u_in: f64,
    l_ref: f64,
    model: &str,
    aoa_deg: Option<f64>,
    bcs: Vec<BoundaryCondition>,
) -> CaseDocument {
    CaseDocument {
        id: id.to_string(),
        name: id.to_string(),
        dimension: Dimension::D2,
        backend: SolverBackend::RansFvm,
        grid: DomainGrid {
            nx: 40,
            ny: 24,
            nz: 1,
            lx: 2.0,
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
        boundaries: bcs,
        wall_treatment: WallTreatment::NoSlip,
        inlet_profile: InletProfile::Uniform,
        ref_length: Some(l_ref),
        internal_flow: false,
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
            reference_area: Some(l_ref),
            aoa_deg,
        }),
        objective: None,
        deliverables: vec![],
        checks: None,
        allow_outside_envelope: false,
    }
}

#[test]
fn vv_turbulent_flat_plate_sa_and_sst() {
    let bcs = vec![
        BoundaryCondition {
            id: "inlet".into(),
            name: "Inlet".into(),
            target_patch: "inlet".into(),
            kind: BoundaryKind::VelocityInlet {
                velocity: [10.0, 0.0, 0.0],
            },
        },
        BoundaryCondition {
            id: "outlet".into(),
            name: "Outlet".into(),
            target_patch: "outlet".into(),
            kind: BoundaryKind::PressureOutlet { p_gauge: 0.0 },
        },
        BoundaryCondition {
            id: "bottom_wall".into(),
            name: "Plate".into(),
            target_patch: "bottom_wall".into(),
            kind: BoundaryKind::NoSlipWall,
        },
        BoundaryCondition {
            id: "top_farfield".into(),
            name: "Top".into(),
            target_patch: "top_farfield".into(),
            kind: BoundaryKind::SlipWall,
        },
    ];

    for model in ["spalart_allmaras", "k_omega_sst"] {
        let msh = generate_flat_plate_msh(40, 24, 2.0, 0.5, 1.25);
        let mut mesh = UnstructuredMesh2D::from_msh_ascii(&msh).unwrap();
        let case = rans_case(
            &format!("flat_plate_{model}"),
            1_000_000.0,
            10.0,
            2.0,
            model,
            None,
            bcs.clone(),
        );
        let res = RansSolver2D::solve(&mut mesh, &case, 400, 1e-3, None).unwrap();
        assert!(!res.diagnostics.diverged, "{model} diverged");
        assert!(
            res.diagnostics.eddy_viscosity_ratio_max > 2.0,
            "{model} eddy viscosity ratio too low: {:?}",
            res.diagnostics
        );
        assert!(
            res.diagnostics.y_plus_mean > 0.1 && res.diagnostics.y_plus_max < 500.0,
            "{model} y+ out of range: {:?}",
            res.diagnostics
        );
        assert!(
            res.diagnostics.net_mass_imbalance_rel < 1e-3,
            "{model} mass imbalance: {:?}",
            res.diagnostics
        );
        let mid: Vec<f64> = res
            .wall_profile
            .iter()
            .filter(|s| s.x > 0.8 && s.x < 1.2)
            .map(|s| s.cf)
            .collect();
        let cf_mid = mid.iter().sum::<f64>() / mid.len().max(1) as f64;
        assert!(
            (0.0008..=0.01).contains(&cf_mid),
            "{model} Cf_mid={cf_mid:.5} outside turbulent flat-plate band"
        );
    }
}

#[test]
fn vv_nasa_tmr_naca0012_2dn00() {
    let msh = generate_naca0012_msh(1.0, 10.0, 48, 20, 0.0008);
    let bcs = vec![
        BoundaryCondition {
            id: "airfoil".into(),
            name: "Airfoil".into(),
            target_patch: "airfoil".into(),
            kind: BoundaryKind::NoSlipWall,
        },
        BoundaryCondition {
            id: "farfield".into(),
            name: "Farfield".into(),
            target_patch: "farfield".into(),
            kind: BoundaryKind::Farfield {
                velocity: [20.0, 0.0, 0.0],
                p_gauge: 0.0,
            },
        },
    ];

    // Alpha = 0 deg symmetric check
    let mut mesh0 = UnstructuredMesh2D::from_msh_ascii(&msh).unwrap();
    let case0 = rans_case(
        "naca0012_2dn00_a0",
        6_000_000.0,
        20.0,
        1.0,
        "spalart_allmaras",
        Some(0.0),
        bcs.clone(),
    );
    let res0 = RansSolver2D::solve(&mut mesh0, &case0, 400, 1e-3, None).unwrap();
    assert!(!res0.diagnostics.diverged);
    assert!(
        res0.diagnostics.cl.abs() < 0.05,
        "NACA 0012 alpha=0 Cl={:.5} not near 0",
        res0.diagnostics.cl
    );
    assert!(
        (0.002..=0.06).contains(&res0.diagnostics.cd),
        "NACA 0012 alpha=0 Cd={:.5} outside band",
        res0.diagnostics.cd
    );
    assert!(
        res0.wall_profile.iter().any(|s| s.cp < -0.1),
        "expected suction peak Cp < -0.1 on NACA 0012"
    );

    // Alpha = 5 deg lifting check
    let aoa_rad = 5.0f64.to_radians();
    let bcs5 = vec![
        BoundaryCondition {
            id: "airfoil".into(),
            name: "Airfoil".into(),
            target_patch: "airfoil".into(),
            kind: BoundaryKind::NoSlipWall,
        },
        BoundaryCondition {
            id: "farfield".into(),
            name: "Farfield".into(),
            target_patch: "farfield".into(),
            kind: BoundaryKind::Farfield {
                velocity: [20.0 * aoa_rad.cos(), 20.0 * aoa_rad.sin(), 0.0],
                p_gauge: 0.0,
            },
        },
    ];
    let mut mesh5 = UnstructuredMesh2D::from_msh_ascii(&msh).unwrap();
    let case5 = rans_case(
        "naca0012_2dn00_a5",
        6_000_000.0,
        20.0,
        1.0,
        "spalart_allmaras",
        Some(5.0),
        bcs5,
    );
    let res5 = RansSolver2D::solve(&mut mesh5, &case5, 400, 1e-3, None).unwrap();
    assert!(!res5.diagnostics.diverged);
    assert!(
        res5.diagnostics.cl > 0.25 && res5.diagnostics.cl < 0.85,
        "NACA 0012 alpha=5 Cl={:.4} outside lifting band",
        res5.diagnostics.cl
    );
}

#[test]
fn vv_ercoftac_031_nasa_2dbfs_step() {
    let msh = generate_bfs_msh(1.0, 2.0, 2.0, 12.0, 8, 36, 12, 12);
    let mut mesh = UnstructuredMesh2D::from_msh_ascii(&msh).unwrap();
    let bcs = vec![
        BoundaryCondition {
            id: "inlet".into(),
            name: "Inlet".into(),
            target_patch: "inlet".into(),
            kind: BoundaryKind::VelocityInlet {
                velocity: [10.0, 0.0, 0.0],
            },
        },
        BoundaryCondition {
            id: "outlet".into(),
            name: "Outlet".into(),
            target_patch: "outlet".into(),
            kind: BoundaryKind::PressureOutlet { p_gauge: 0.0 },
        },
        BoundaryCondition {
            id: "bottom_wall".into(),
            name: "Bottom".into(),
            target_patch: "bottom_wall".into(),
            kind: BoundaryKind::NoSlipWall,
        },
        BoundaryCondition {
            id: "step_wall".into(),
            name: "Step".into(),
            target_patch: "step_wall".into(),
            kind: BoundaryKind::NoSlipWall,
        },
        BoundaryCondition {
            id: "top_wall".into(),
            name: "Top".into(),
            target_patch: "top_wall".into(),
            kind: BoundaryKind::NoSlipWall,
        },
    ];
    let case = rans_case(
        "ercoftac_031_2dbfs",
        37_000.0,
        10.0,
        1.0,
        "k_omega_sst",
        None,
        bcs,
    );
    let res = RansSolver2D::solve(&mut mesh, &case, 400, 1e-3, None).unwrap();
    assert!(!res.diagnostics.diverged);
    let xr = res
        .diagnostics
        .reattachment_x_over_h
        .expect("expected reattachment point on backward-facing step");
    assert!(
        (2.5..=9.0).contains(&xr),
        "BFS reattachment x_r/H={xr:.3} outside reference band [2.5, 9.0]"
    );
}
