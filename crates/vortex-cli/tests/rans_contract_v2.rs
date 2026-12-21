use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

fn vortex() -> Command {
    Command::new(env!("CARGO_BIN_EXE_vortex"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vortex-rans-cli-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn write_rans_job(dir: &Path, extra_acceptance: Option<Value>) -> PathBuf {
    let msh = vortex_rans::generate_channel_msh(24, 12, 8.0, 1.0, 0.0);
    let msh_path = dir.join("channel.msh");
    fs::write(&msh_path, msh).unwrap();

    let mut job = json!({
        "schema_version": "1",
        "id": "rans_channel_test",
        "analysis": "rans",
        "steps": 800,
        "case": {
            "id": "rans_channel_test",
            "name": "RANS Channel Test",
            "dimension": "D2",
            "backend": "RansFvm",
            "grid": { "nx": 24, "ny": 12, "nz": 1, "lx": 8.0, "ly": 1.0, "lz": 0.0 },
            "fluid": { "reynolds": 50000.0, "mach": 0.05, "gamma": 1.4, "t_ref": 300.0, "u_inflow": 1.0 },
            "geometry": [{
                "id": "mesh-1",
                "name": "Channel Mesh",
                "visible": true,
                "kind": {
                    "MeshFile": {
                        "path": msh_path.to_string_lossy(),
                        "format": "Msh"
                    }
                }
            }],
            "boundaries": [
                { "id": "b1", "name": "in", "target_patch": "inlet", "kind": { "VelocityInlet": { "velocity": [1.0, 0.0, 0.0] } } },
                { "id": "b2", "name": "out", "target_patch": "outlet", "kind": { "PressureOutlet": { "p_gauge": 0.0 } } },
                { "id": "b3", "name": "bw", "target_patch": "bottom_wall", "kind": { "NoSlipWall": null } },
                { "id": "b4", "name": "tw", "target_patch": "top_wall", "kind": { "NoSlipWall": null } }
            ],
            "ref_length": 1.0,
            "internal_flow": true
        }
    });
    if let Some(acc) = extra_acceptance {
        job["acceptance_criteria"] = acc;
    }
    let job_path = dir.join("job.json");
    fs::write(&job_path, serde_json::to_string_pretty(&job).unwrap()).unwrap();
    job_path
}

#[test]
fn rans_end_to_end_check_plan_run_show_report_with_png_and_html() {
    let dir = temp_dir("e2e");
    let out_dir = dir.join("run_out");
    let job_path = write_rans_job(
        &dir,
        Some(json!([
            { "metric": "net_mass_imbalance_rel", "op": "le", "max": 0.01 }
        ])),
    );

    let check = vortex()
        .args(["check"])
        .arg(&job_path)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(
        check.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&check.stdout)
    );
    assert!(check.stdout.len() <= 2048);
    let cv: Value = serde_json::from_slice(&check.stdout).unwrap();
    assert_eq!(cv["valid"], true);
    assert_eq!(cv["analysis"], "rans");
    assert!(!cv["confirmations_needed"].as_array().unwrap().is_empty());

    let plan = vortex()
        .args(["plan"])
        .arg(&job_path)
        .args(["--out"])
        .arg(&out_dir)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(
        plan.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&plan.stdout)
    );
    assert!(plan.stdout.len() <= 2048);
    let pv: Value = serde_json::from_slice(&plan.stdout).unwrap();
    let hash = pv["plan_hash"].as_str().unwrap();

    let run = vortex()
        .args(["run"])
        .arg(&job_path)
        .args(["--out"])
        .arg(&out_dir)
        .args(["--approve", hash, "--json"])
        .output()
        .unwrap();
    assert_eq!(
        run.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&run.stdout)
    );
    let rv: Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(rv["verification_verdict"], "converged");

    let show = vortex()
        .args(["show"])
        .arg(&out_dir)
        .args(["--detail", "full", "--json"])
        .output()
        .unwrap();
    assert_eq!(show.status.code(), Some(0));
    let sv: Value = serde_json::from_slice(&show.stdout).unwrap();
    assert!(sv["rans_diagnostics"]["cells"].as_u64().unwrap() > 0);
    assert_eq!(sv["acceptance_results"][0]["status"], "pass");

    let report = vortex()
        .args(["report"])
        .arg(&out_dir)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(report.status.code(), Some(0));
    assert!(out_dir.join("report.md").exists());
    assert!(out_dir.join("report.html").exists());
    let html = fs::read_to_string(out_dir.join("report.html")).unwrap();
    assert!(html.contains("data:image/png;base64,"));

    let png = fs::read(out_dir.join("plots/residual_history.png")).unwrap();
    assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    assert!(out_dir.join("plots/wall_profile.png").exists());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn acceptance_failure_exits_with_code_8() {
    let dir = temp_dir("exit8");
    let out_dir = dir.join("run_out");
    let job_path = write_rans_job(
        &dir,
        Some(json!([
            { "metric": "net_mass_imbalance_rel", "op": "le", "max": -1.0 }
        ])),
    );

    let plan = vortex()
        .args(["plan"])
        .arg(&job_path)
        .args(["--out"])
        .arg(&out_dir)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(plan.status.code(), Some(0));
    let pv: Value = serde_json::from_slice(&plan.stdout).unwrap();
    let hash = pv["plan_hash"].as_str().unwrap();

    let run = vortex()
        .args(["run"])
        .arg(&job_path)
        .args(["--out"])
        .arg(&out_dir)
        .args(["--approve", hash, "--json"])
        .output()
        .unwrap();
    assert_eq!(
        run.status.code(),
        Some(8),
        "expected exit 8, got {:?}: {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stdout)
    );
    let rv: Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(rv["exit_code"], 8);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn vv_doctor_geometry_inspect_and_mesh_contract() {
    let doc = vortex().args(["doctor", "--json"]).output().unwrap();
    assert_eq!(doc.status.code(), Some(0));
    assert!(doc.stdout.len() <= 2048);
    let dv: Value = serde_json::from_slice(&doc.stdout).unwrap();
    assert!(dv.get("external_tools").is_some());

    let vv_list = vortex().args(["vv", "--json"]).output().unwrap();
    assert_eq!(vv_list.status.code(), Some(0));
    let vl: Value = serde_json::from_slice(&vv_list.stdout).unwrap();
    assert!(vl["packs"].as_array().unwrap().len() >= 5);

    let vv_run = vortex()
        .args(["vv", "--run", "--case", "rans_poiseuille", "--json"])
        .output()
        .unwrap();
    assert_eq!(
        vv_run.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&vv_run.stdout)
    );
    let vr: Value = serde_json::from_slice(&vv_run.stdout).unwrap();
    assert_eq!(vr["passed"], 1);
    assert_eq!(vr["failed"], 0);

    let dir = temp_dir("geom");
    let msh_path = dir.join("test.msh");
    fs::write(
        &msh_path,
        vortex_rans::generate_channel_msh(4, 4, 1.0, 1.0, 0.0),
    )
    .unwrap();
    let insp = vortex()
        .args(["geometry", "inspect"])
        .arg(&msh_path)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(
        insp.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&insp.stdout)
    );
    let iv: Value = serde_json::from_slice(&insp.stdout).unwrap();
    assert!(
        iv.get("confirmations_needed").is_some()
            || iv.get("patches").is_some()
            || iv.get("groups").is_some()
    );

    // Mesh forwarding when anvil is absent returns exit 2 with anvil_not_found
    let mesh_missing = vortex()
        .env("VORTEX_ANVIL_BIN", "/nonexistent/anvil_bin")
        .env("PATH", "/nonexistent")
        .args(["mesh", "capabilities"])
        .output()
        .unwrap();
    assert_eq!(mesh_missing.status.code(), Some(2));

    let _ = fs::remove_dir_all(&dir);
}
