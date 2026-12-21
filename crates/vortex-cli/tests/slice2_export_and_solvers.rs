use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

fn vortex() -> Command {
    Command::new(env!("CARGO_BIN_EXE_vortex"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vortex-s2-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn plan_and_run(job_path: &Path, out_dir: &Path) -> Value {
    let plan = vortex()
        .args(["plan"])
        .arg(job_path)
        .args(["--out"])
        .arg(out_dir)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(
        plan.status.code(),
        Some(0),
        "plan failed: {}",
        String::from_utf8_lossy(&plan.stdout)
    );
    let pv: Value = serde_json::from_slice(&plan.stdout).unwrap();
    let hash = pv["plan_hash"].as_str().unwrap();

    let run = vortex()
        .args(["run"])
        .arg(job_path)
        .args(["--out"])
        .arg(out_dir)
        .args(["--approve", hash, "--json"])
        .output()
        .unwrap();
    assert_eq!(
        run.status.code(),
        Some(0),
        "run failed: {}",
        String::from_utf8_lossy(&run.stdout)
    );
    serde_json::from_slice(&run.stdout).unwrap()
}

#[test]
fn steady_and_cht_jobs_run_and_export_surface_bundles() {
    let dir = temp_dir("steady_cht");

    // 1. Steady FVM job + export-surface
    let steady_job = dir.join("steady_job.json");
    let steady_out = dir.join("steady_run");
    let steady_bundle = dir.join("steady_bundle");
    fs::write(
        &steady_job,
        serde_json::to_string_pretty(&json!({
            "schema_version": "1",
            "id": "steady_channel",
            "analysis": "steady",
            "steps": 400,
            "case": {
                "id": "steady_channel",
                "name": "Steady Channel",
                "dimension": "D2",
                "backend": "GpuLbm",
                "grid": { "nx": 32, "ny": 32, "nz": 1, "lx": 4.0, "ly": 1.0, "lz": 0.0 },
                "fluid": { "reynolds": 50.0, "mach": 0.05, "gamma": 1.4, "t_ref": 300.0, "u_inflow": 0.08 },
                "geometry": [],
                "boundaries": [
                    { "id": "in", "name": "in", "target_patch": "west", "kind": { "VelocityInlet": { "velocity": [0.08, 0.0, 0.0] } } },
                    { "id": "out", "name": "out", "target_patch": "east", "kind": { "PressureOutlet": { "p_gauge": 0.0 } } }
                ]
            }
        }))
        .unwrap(),
    )
    .unwrap();

    plan_and_run(&steady_job, &steady_out);
    let exp_steady = vortex()
        .args(["export-surface"])
        .arg(&steady_out)
        .args(["--surface", "wall", "--out"])
        .arg(&steady_bundle)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(
        exp_steady.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&exp_steady.stdout)
    );
    let sm: Value =
        serde_json::from_str(&fs::read_to_string(steady_bundle.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(sm["schema_version"], 1);
    assert_eq!(sm["contract"], "fsi-cht-exchange-v1");
    assert_eq!(sm["units"], "SI");
    assert_eq!(sm["source_solver"], "vortex-cfd");
    assert!(sm["fields"]["pressure_pa"].is_array());
    assert!(sm["fields"]["traction_pa"].is_array());
    assert!(sm["fields"].get("temperature_k").is_none());
    assert_eq!(sm["fields_hash"].as_str().unwrap().len(), 64);

    // 2. CHT FVM job + export-surface
    let cht_job = dir.join("cht_job.json");
    let cht_out = dir.join("cht_run");
    let cht_bundle = dir.join("cht_bundle");
    fs::write(
        &cht_job,
        serde_json::to_string_pretty(&json!({
            "schema_version": "1",
            "id": "cht_plate",
            "analysis": "cht",
            "steps": 400,
            "case": {
                "id": "cht_plate",
                "name": "CHT Heated Block",
                "dimension": "D2",
                "backend": "GpuLbm",
                "grid": { "nx": 32, "ny": 32, "nz": 1, "lx": 1.0, "ly": 1.0, "lz": 0.0 },
                "fluid": { "reynolds": 100.0, "mach": 0.05, "gamma": 1.4, "t_ref": 300.0, "u_inflow": 0.08 },
                "geometry": [
                    {
                        "id": "heater",
                        "name": "Heater Block",
                        "visible": true,
                        "kind": { "Rectangle": { "origin": { "x": 0.3, "y": 0.0 }, "width": 0.3, "height": 0.25 } }
                    }
                ],
                "boundaries": [
                    { "id": "in", "name": "in", "target_patch": "west", "kind": { "VelocityInlet": { "velocity": [0.08, 0.0, 0.0] } } },
                    { "id": "out", "name": "out", "target_patch": "east", "kind": { "PressureOutlet": { "p_gauge": 0.0 } } }
                ],
                "thermal": {
                    "ambient_temp": 300.0,
                    "wall_temp": 350.0,
                    "beta": 0.0033,
                    "gravity": [0.0, 0.0, 0.0],
                    "prandtl": 0.71,
                    "delta_t_ref": 50.0,
                    "u_phys": 1.0
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();

    plan_and_run(&cht_job, &cht_out);
    let exp_cht = vortex()
        .args(["export-surface"])
        .arg(&cht_out)
        .args(["--surface", "cht_interface", "--out"])
        .arg(&cht_bundle)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(
        exp_cht.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&exp_cht.stdout)
    );
    let cm: Value =
        serde_json::from_str(&fs::read_to_string(cht_bundle.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(cm["schema_version"], 1);
    assert_eq!(cm["contract"], "fsi-cht-exchange-v1");
    assert_eq!(cm["metadata"]["analysis"], "cht");
    assert!(cm["fields"]["temperature_k"].is_array());
    assert!(cm["fields"]["heat_flux_w_m2"].is_array());
    assert!(cm["fields"]["htc_w_m2k"].is_array());
    assert!(cm["fields"]["t_ref_k"].is_array());
    assert!(cm["fields"].get("pressure_pa").is_none());
    assert!(cm["metadata"]["total_heat_rate_w"]
        .as_f64()
        .unwrap()
        .is_finite());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rans_export_surface_produces_pressure_and_traction() {
    let dir = temp_dir("rans_exp");
    let msh = vortex_rans::generate_channel_msh(20, 10, 6.0, 1.0, 0.0);
    let msh_path = dir.join("ch.msh");
    fs::write(&msh_path, msh).unwrap();

    let job_path = dir.join("job.json");
    let out_dir = dir.join("rans_run");
    let bundle_dir = dir.join("rans_bundle");
    fs::write(
        &job_path,
        serde_json::to_string_pretty(&json!({
            "schema_version": "1",
            "id": "rans_export_test",
            "analysis": "rans",
            "steps": 400,
            "case": {
                "id": "rans_export_test",
                "name": "RANS Export Test",
                "dimension": "D2",
                "backend": "RansFvm",
                "grid": { "nx": 20, "ny": 10, "nz": 1, "lx": 6.0, "ly": 1.0, "lz": 0.0 },
                "fluid": { "reynolds": 50000.0, "mach": 0.05, "gamma": 1.4, "t_ref": 300.0, "u_inflow": 1.0 },
                "geometry": [{
                    "id": "mesh-1",
                    "name": "Mesh",
                    "visible": true,
                    "kind": { "MeshFile": { "path": msh_path.to_string_lossy(), "format": "Msh" } }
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
        }))
        .unwrap(),
    )
    .unwrap();

    plan_and_run(&job_path, &out_dir);
    let exp = vortex()
        .args(["export-surface"])
        .arg(&out_dir)
        .args(["--surface", "bottom_wall", "--out"])
        .arg(&bundle_dir)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(
        exp.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&exp.stdout)
    );
    let rm: Value =
        serde_json::from_str(&fs::read_to_string(bundle_dir.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(rm["surface_name"], "bottom_wall");
    assert_eq!(rm["metadata"]["analysis"], "rans");
    assert!(rm["fields"]["pressure_pa"].as_array().unwrap().len() >= 10);
    assert!(rm["fields"]["traction_pa"].as_array().unwrap().len() >= 10);
    assert!(rm["fields"].get("temperature_k").is_none());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cht_wall_exchange_file_ingests_temperature_and_updates_plan_hash() {
    let dir = temp_dir("cht_wall_exchange");
    let wall_bundle = dir.join("solid_wall");
    fs::create_dir_all(&wall_bundle).unwrap();
    let manifest = wall_bundle.join("manifest.json");
    let write_wall = |t0: f64| {
        fs::write(
            &manifest,
            serde_json::to_string_pretty(&json!({
                "schema_version": 1,
                "contract": "fsi-cht-exchange-v1",
                "units": "SI",
                "source_solver": "crucible-fea",
                "source_run_id": "solid-iter-1",
                "surface_name": "wetted_surface",
                "dimension": 2,
                "points": [[0.3, 0.0, 0.0], [0.6, 0.0, 0.0], [0.45, 0.25, 0.0]],
                "faces": [],
                "fields": { "temperature_k": [t0, t0 + 5.0, t0 + 10.0] }
            }))
            .unwrap(),
        )
        .unwrap();
    };
    write_wall(340.0);

    let cht_job = dir.join("cht_wall_ex.json");
    let cht_out = dir.join("cht_run");
    fs::write(
        &cht_job,
        serde_json::to_string_pretty(&json!({
            "schema_version": "1",
            "id": "cht_wall_ex",
            "analysis": "cht",
            "steps": 200,
            "case": {
                "id": "cht_wall_ex",
                "name": "CHT Wall Exchange",
                "dimension": "D2",
                "backend": "GpuLbm",
                "grid": { "nx": 32, "ny": 32, "nz": 1, "lx": 1.0, "ly": 1.0, "lz": 0.0 },
                "fluid": { "reynolds": 100.0, "mach": 0.05, "gamma": 1.4, "t_ref": 300.0, "u_inflow": 0.08 },
                "geometry": [
                    {
                        "id": "heater",
                        "name": "Heater Block",
                        "visible": true,
                        "kind": { "Rectangle": { "origin": { "x": 0.3, "y": 0.0 }, "width": 0.3, "height": 0.25 } }
                    }
                ],
                "boundaries": [
                    { "id": "in", "name": "in", "target_patch": "west", "kind": { "VelocityInlet": { "velocity": [0.08, 0.0, 0.0] } } },
                    { "id": "out", "name": "out", "target_patch": "east", "kind": { "PressureOutlet": { "p_gauge": 0.0 } } }
                ],
                "thermal": {
                    "ambient_temp": 300.0,
                    "wall_temp": 350.0,
                    "beta": 0.0033,
                    "gravity": [0.0, 0.0, 0.0],
                    "prandtl": 0.71,
                    "delta_t_ref": 50.0,
                    "u_phys": 1.0,
                    "wall_exchange_file": manifest.to_string_lossy()
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let p1 = vortex().args(["plan"]).arg(&cht_job).args(["--out"]).arg(&cht_out).arg("--json").output().unwrap();
    assert_eq!(p1.status.code(), Some(0));
    let h1: Value = serde_json::from_slice(&p1.stdout).unwrap();
    let hash1 = h1["plan_hash"].as_str().unwrap().to_string();

    // Updating the solid wall exchange file must invalidate old plan_hash
    write_wall(360.0);
    let p2 = vortex().args(["plan"]).arg(&cht_job).args(["--out"]).arg(&cht_out).arg("--json").output().unwrap();
    assert_eq!(p2.status.code(), Some(0));
    let h2: Value = serde_json::from_slice(&p2.stdout).unwrap();
    assert_ne!(hash1, h2["plan_hash"].as_str().unwrap());

    plan_and_run(&cht_job, &cht_out);
    let res: Value = serde_json::from_str(&fs::read_to_string(cht_out.join("result.json")).unwrap()).unwrap();
    assert_eq!(res["status"], "ok");

    let _ = fs::remove_dir_all(&dir);
}
