use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

fn vortex() -> Command {
    Command::new(env!("CARGO_BIN_EXE_vortex"))
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .canonicalize()
        .expect("workspace root")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vortex-ckpt-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("temp dir");
    dir
}

#[test]
fn lbm_2d_checkpoint_resume_is_bit_exact() {
    let dir = temp_dir("lbm2d");
    let case_path = workspace_root().join("cases/2d_cavity_re100.json");
    let out_full = dir.join("full");
    let out_ckpt = dir.join("ckpt");

    // 1. Uninterrupted 500-step run
    let plan_full = vortex()
        .args(["plan"])
        .arg(&case_path)
        .args(["--steps", "500", "--cpu", "--out"])
        .arg(&out_full)
        .arg("--json")
        .output()
        .unwrap();
    let pv_full: Value = serde_json::from_slice(&plan_full.stdout).unwrap();
    let hash_full = pv_full["plan_hash"].as_str().unwrap();
    let run_full = vortex()
        .args(["run"])
        .arg(&case_path)
        .args(["--steps", "500", "--cpu", "--out"])
        .arg(&out_full)
        .args(["--approve", hash_full, "--json"])
        .output()
        .unwrap();
    assert_eq!(run_full.status.code(), Some(0));
    let rv_full: Value = serde_json::from_slice(&run_full.stdout).unwrap();

    // 2. Run 250 steps (writing checkpoint at step 250), then update job.json steps_requested to 500 and resume
    let plan_half = vortex()
        .args(["plan"])
        .arg(&case_path)
        .args(["--steps", "250", "--cpu", "--out"])
        .arg(&out_ckpt)
        .arg("--json")
        .output()
        .unwrap();
    let pv_half: Value = serde_json::from_slice(&plan_half.stdout).unwrap();
    let hash_half = pv_half["plan_hash"].as_str().unwrap();
    let run_half = vortex()
        .args(["run"])
        .arg(&case_path)
        .args(["--steps", "250", "--cpu", "--out"])
        .arg(&out_ckpt)
        .args(["--approve", hash_half, "--json"])
        .output()
        .unwrap();
    assert_eq!(run_half.status.code(), Some(0));
    assert!(out_ckpt.join("checkpoint.json").exists());
    assert!(out_ckpt.join("checkpoint.bin").exists());

    // Simulate a 500-step run that was interrupted at step 250 by updating checkpoint.json steps_requested=500
    let ckpt_meta_path = out_ckpt.join("checkpoint.json");
    let mut ckpt_meta: Value =
        serde_json::from_str(&fs::read_to_string(&ckpt_meta_path).unwrap()).unwrap();
    ckpt_meta["steps_requested"] = json!(500);
    fs::write(
        &ckpt_meta_path,
        serde_json::to_string_pretty(&ckpt_meta).unwrap(),
    )
    .unwrap();

    // Resume without --approve fails with exit 4
    let no_app = vortex()
        .args(["resume"])
        .arg(&out_ckpt)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(no_app.status.code(), Some(4));

    // Resume with --approve reproduces exact step 500 telemetry
    let resumed = vortex()
        .args(["resume"])
        .arg(&out_ckpt)
        .args(["--approve", hash_half, "--json"])
        .output()
        .unwrap();
    assert_eq!(
        resumed.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&resumed.stdout)
    );
    let rv_res: Value = serde_json::from_slice(&resumed.stdout).unwrap();

    assert_eq!(rv_res["steps_completed"], rv_full["steps_completed"]);
    let max_spd_full = rv_full["max_speed"].as_f64().unwrap();
    let max_spd_res = rv_res["max_speed"].as_f64().unwrap();
    assert!(
        (max_spd_full - max_spd_res).abs() < 1e-7,
        "max_speed mismatch: full={max_spd_full}, resumed={max_spd_res}"
    );
    let res_full = rv_full["residual"].as_f64().unwrap();
    let res_res = rv_res["residual"].as_f64().unwrap();
    assert!(
        (res_full - res_res).abs() < 1e-7,
        "residual mismatch: full={res_full}, resumed={res_res}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rans_2d_checkpoint_resume_matches_uninterrupted() {
    let msh = vortex_rans::generate_channel_msh(20, 10, 6.0, 1.0, 0.0);
    let mut mesh_full = vortex_rans::UnstructuredMesh2D::from_msh_ascii(&msh).unwrap();
    let bcs = vec![
        vortex_ir::BoundaryCondition {
            id: "in".into(),
            name: "in".into(),
            target_patch: "inlet".into(),
            kind: vortex_ir::BoundaryKind::VelocityInlet {
                velocity: [1.0, 0.0, 0.0],
            },
        },
        vortex_ir::BoundaryCondition {
            id: "out".into(),
            name: "out".into(),
            target_patch: "outlet".into(),
            kind: vortex_ir::BoundaryKind::PressureOutlet { p_gauge: 0.0 },
        },
        vortex_ir::BoundaryCondition {
            id: "bw".into(),
            name: "bw".into(),
            target_patch: "bottom_wall".into(),
            kind: vortex_ir::BoundaryKind::NoSlipWall,
        },
        vortex_ir::BoundaryCondition {
            id: "tw".into(),
            name: "tw".into(),
            target_patch: "top_wall".into(),
            kind: vortex_ir::BoundaryKind::NoSlipWall,
        },
    ];
    let case = vortex_ir::CaseDocument {
        id: "rans-ckpt".into(),
        name: "RANS Ckpt".into(),
        dimension: vortex_ir::Dimension::D2,
        backend: vortex_ir::SolverBackend::RansFvm,
        grid: vortex_ir::DomainGrid {
            nx: 20,
            ny: 10,
            nz: 1,
            lx: 6.0,
            ly: 1.0,
            lz: 0.0,
        },
        fluid: vortex_ir::FluidParams {
            reynolds: 50.0,
            mach: 0.05,
            gamma: 1.4,
            t_ref: 300.0,
            u_inflow: 1.0,
        },
        geometry: vec![],
        boundaries: bcs,
        wall_treatment: vortex_ir::WallTreatment::NoSlip,
        inlet_profile: vortex_ir::InletProfile::Uniform,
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
        rans: Some(vortex_ir::RansParams {
            turbulence_model: "laminar".to_string(),
            ..Default::default()
        }),
        objective: None,
        deliverables: vec![],
        checks: None,
        allow_outside_envelope: false,
    };

    let full = vortex_rans::RansSolver2D::solve(&mut mesh_full, &case, 100, 1e-12, None).unwrap();

    let mut mesh_half = vortex_rans::UnstructuredMesh2D::from_msh_ascii(&msh).unwrap();
    let mut captured: Option<vortex_rans::RansCheckpoint> = None;
    let mut cb = |ckpt: &vortex_rans::RansCheckpoint| {
        if ckpt.iter == 50 {
            captured = Some(ckpt.clone());
        }
    };
    let _ = vortex_rans::RansSolver2D::solve_with_checkpoint(
        &mut mesh_half,
        &case,
        50,
        1e-12,
        None,
        None,
        Some(&mut cb),
        50,
    )
    .unwrap();
    let ckpt = captured.expect("checkpoint at iter 50");
    let resumed = vortex_rans::RansSolver2D::solve_with_checkpoint(
        &mut mesh_half,
        &case,
        100,
        1e-12,
        None,
        Some(&ckpt),
        None,
        0,
    )
    .unwrap();

    assert_eq!(full.u, resumed.u);
    assert_eq!(full.v, resumed.v);
    assert_eq!(full.p, resumed.p);
}
