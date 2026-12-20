//! Contract v2 tests: capacity discovery, check, plan next, run summary,
//! show detail levels, report, geometry, bench, resume refusal and default
//! JSON outside a TTY.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

fn cube_stl() -> String {
    let faces: [[[i32; 3]; 3]; 12] = [
        [[0, 0, 0], [0, 1, 0], [1, 1, 0]],
        [[0, 0, 0], [1, 1, 0], [1, 0, 0]],
        [[0, 0, 1], [1, 0, 1], [1, 1, 1]],
        [[0, 0, 1], [1, 1, 1], [0, 1, 1]],
        [[0, 0, 0], [1, 0, 0], [1, 0, 1]],
        [[0, 0, 0], [1, 0, 1], [0, 0, 1]],
        [[0, 1, 0], [0, 1, 1], [1, 1, 1]],
        [[0, 1, 0], [1, 1, 1], [1, 1, 0]],
        [[0, 0, 0], [0, 0, 1], [0, 1, 1]],
        [[0, 0, 0], [0, 1, 1], [0, 1, 0]],
        [[1, 0, 0], [1, 1, 0], [1, 1, 1]],
        [[1, 0, 0], [1, 1, 1], [1, 0, 1]],
    ];
    let mut s = String::from("solid cube\n");
    for face in faces {
        s.push_str("facet normal 0 0 0\nouter loop\n");
        for v in face {
            s.push_str(&format!("vertex {} {} {}\n", v[0], v[1], v[2]));
        }
        s.push_str("endloop\nendfacet\n");
    }
    s.push_str("endsolid cube\n");
    s
}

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

fn case_path(name: &str) -> PathBuf {
    workspace_root().join("cases").join(name)
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ak-vortex-v2-{}-{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn run_plan_hash(case: &Path, out: &Path, extra: &[&str]) -> (Value, String) {
    let out_cmd = vortex()
        .args(["plan"])
        .arg(case)
        .args(["--steps", "20", "--cpu", "--json", "--out"])
        .arg(out)
        .args(extra)
        .output()
        .unwrap();
    assert_eq!(
        out_cmd.status.code(),
        Some(0),
        "plan failed: {}",
        String::from_utf8_lossy(&out_cmd.stdout)
    );
    let value: Value = serde_json::from_slice(&out_cmd.stdout).unwrap();
    let hash = value["plan_hash"].as_str().unwrap().to_string();
    (value, hash)
}

#[test]
fn capabilities_check_help_and_errors_carry_v2_fields() {
    let caps = vortex().args(["capabilities", "--json"]).output().unwrap();
    assert!(caps.status.success());
    let v: Value = serde_json::from_slice(&caps.stdout).unwrap();
    assert_eq!(v["schema_version"], "2");
    let commands: Vec<&str> = v["commands"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|c| c.as_str())
        .map(|c| c.split_whitespace().next().unwrap_or(""))
        .collect();
    for expected in [
        "check", "doctor", "show", "sweep", "report", "geometry", "bench", "help", "resume",
    ] {
        assert!(commands.contains(&expected), "missing command {expected}");
    }
    let deprecated: Vec<&str> = v["deprecated_commands"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|c| c.as_str())
        .collect();
    for expected in ["inspect", "validate", "batch", "result", "thermal", "vv-3d"] {
        assert!(
            deprecated.contains(&expected),
            "missing deprecated {expected}"
        );
    }

    let job = workspace_root().join("examples/job_3d_sphere_re100.json");
    let check = vortex()
        .args(["check"])
        .arg(&job)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(check.status.code(), Some(0));
    let v: Value = serde_json::from_slice(&check.stdout).unwrap();
    assert_eq!(v["valid"], true);
    assert_eq!(v["cells"], 65536);
    assert!(v["next"][0]["cmd"]
        .as_str()
        .unwrap()
        .contains("vortex plan"));
    assert!(check.stdout.len() <= 2048);

    // JSON is the default when stdout is a pipe even without --json.
    let plain = vortex().args(["check"]).arg(&job).output().unwrap();
    assert_eq!(plain.status.code(), Some(0));
    let v: Value = serde_json::from_slice(&plain.stdout).unwrap();
    assert_eq!(v["valid"], true);

    let help = vortex().args(["help", "plan", "--json"]).output().unwrap();
    assert_eq!(help.status.code(), Some(0));
    let v: Value = serde_json::from_slice(&help.stdout).unwrap();
    assert!(v["usage"].as_str().unwrap().contains("vortex plan"));

    let unknown = vortex()
        .args(["help", "nonesuch", "--json"])
        .output()
        .unwrap();
    assert_eq!(unknown.status.code(), Some(2));
    let v: Value = serde_json::from_slice(&unknown.stdout).unwrap();
    assert_eq!(v["error"]["code"], "unknown_command");

    // Missing approval error includes a structured next command derived from the hint.
    let no_approval = vortex()
        .args(["run"])
        .arg(&job)
        .args(["--steps", "20", "--cpu", "--json"])
        .output()
        .unwrap();
    assert_eq!(no_approval.status.code(), Some(4));
    let v: Value = serde_json::from_slice(&no_approval.stdout).unwrap();
    assert_eq!(v["error"]["code"], "approval_required");
    assert!(v["error"]["next"][0]["cmd"]
        .as_str()
        .unwrap()
        .starts_with("vortex plan"));
}

#[test]
fn plan_assumptions_and_next_command_approve_exactly() {
    let dir = temp_dir("plan_next");
    let out = dir.join("run1");
    let case = case_path("2d_cavity_re100.json");
    let (plan, hash) = run_plan_hash(&case, &out, &[]);
    assert_eq!(plan["schema_version"], "2");
    assert_eq!(plan["analysis"], "lbm");
    assert!(plan["assumptions"]["boundary_mapping"]
        .as_str()
        .unwrap()
        .contains("north=moving_wall"));
    assert!(plan["warnings"].is_array());
    let cmd = plan["next"][0]["cmd"].as_str().unwrap();
    assert!(
        cmd.contains("--approve"),
        "next command missing approval: {cmd}"
    );
    assert!(cmd.contains(&hash), "next command missing plan hash: {cmd}");
    assert!(cmd.contains("--steps 20"));
    assert!(cmd.contains(&out.to_string_lossy().to_string()));

    // Execute the advertised next command verbatim (minus the leading `vortex`).
    let argv: Vec<&str> = cmd.split_whitespace().skip(1).collect();
    let run = vortex().args(&argv).output().unwrap();
    assert_eq!(
        run.status.code(),
        Some(0),
        "advertised next command failed: {}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(out.join("result.json").exists());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn run_show_detail_levels_and_deterministic_report() {
    let dir = temp_dir("show");
    let out = dir.join("run1");
    let case = case_path("2d_cavity_re100.json");
    let (_, hash) = run_plan_hash(&case, &out, &[]);
    let run = vortex()
        .args(["run"])
        .arg(&case)
        .args(["--steps", "20", "--cpu", "--json", "--out"])
        .arg(&out)
        .args(["--approve", &hash])
        .output()
        .unwrap();
    assert_eq!(run.status.code(), Some(0));
    assert!(run.stdout.len() <= 2048, "run summary over 2 KB");
    let v: Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(v["schema_version"], "2");
    assert_eq!(v["reused"], false);
    assert_eq!(
        v["checks_passed"].as_u64().unwrap() + v["checks_failed"].as_u64().unwrap(),
        5
    );
    assert!(v["first_failed_check"].is_string());
    assert!(v["diagnostics"].is_array());
    assert!(!v["next"].as_array().unwrap().is_empty());
    assert!(v["artifacts"].as_array().unwrap().len() >= 3);

    let show = vortex()
        .args(["show"])
        .arg(&out)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(show.status.code(), Some(0));
    assert!(show.stdout.len() <= 2048);
    let s: Value = serde_json::from_slice(&show.stdout).unwrap();
    assert_eq!(s["schema_version"], "2");
    assert_eq!(s["phase"], "completed");
    assert_eq!(s["steps_completed"], 20);
    assert_eq!(s["checks_failed"], 1);
    assert!(s["first_failed_check"].is_string());
    assert_eq!(s["eta"], "unknown");
    assert_eq!(s["confidence"]["verdict"], "not_converged");
    assert!(!s["next"].as_array().unwrap().is_empty());

    let checks = vortex()
        .args(["show"])
        .arg(&out)
        .args(["--detail", "checks", "--json"])
        .output()
        .unwrap();
    assert_eq!(checks.status.code(), Some(0));
    let c: Value = serde_json::from_slice(&checks.stdout).unwrap();
    assert_eq!(c["verification"]["checks"].as_array().unwrap().len(), 5);
    assert!(!c["diagnostics"].as_array().unwrap().is_empty());

    let history = vortex()
        .args(["show"])
        .arg(&out)
        .args(["--detail", "history", "--json"])
        .output()
        .unwrap();
    let h: Value = serde_json::from_slice(&history.stdout).unwrap();
    assert!(h["rows"].as_array().unwrap().len() >= 2);

    let artifacts = vortex()
        .args(["show"])
        .arg(&out)
        .args(["--detail", "artifacts", "--json"])
        .output()
        .unwrap();
    let a: Value = serde_json::from_slice(&artifacts.stdout).unwrap();
    assert!(a["artifacts"].as_array().unwrap().len() >= 5);

    let full = vortex()
        .args(["show"])
        .arg(&out)
        .args(["--detail", "full"])
        .output()
        .unwrap();
    assert_eq!(full.status.code(), Some(0));
    let full_doc: Value = serde_json::from_slice(&full.stdout).unwrap();
    assert!(full_doc["provenance"]["approval"]["plan_hash"] == hash);
    assert_eq!(full_doc["confidence"]["verdict"], "not_converged");
    assert!(full_doc["confidence"]["limiting_checks"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c == "residual_convergence"));
    assert_eq!(full_doc["confidence"]["grid_convergence"], "not_assessed");
    assert!(full_doc["confidence"]["recorded_overrides"].is_array());

    let report = vortex()
        .args(["report"])
        .arg(&out)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(report.status.code(), Some(0));
    let r: Value = serde_json::from_slice(&report.stdout).unwrap();
    let report_path = PathBuf::from(r["report_path"].as_str().unwrap());
    assert!(report_path.exists());
    assert!(r["bytes"].as_u64().unwrap() > 500);
    let first = fs::read(&report_path).unwrap();
    let text = String::from_utf8(first.clone()).unwrap();
    assert!(text.starts_with("# vortex-cfd run report"));
    assert!(text.contains("## Verification checks"));
    assert!(text.contains("residual_convergence"));
    assert!(text.contains("## Confidence"));
    assert!(text.contains("Grid convergence: not_assessed"));

    let other = dir.join("client_report.md");
    let report2 = vortex()
        .args(["report"])
        .arg(&out)
        .args(["--out"])
        .arg(&other)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(report2.status.code(), Some(0));
    assert_eq!(
        fs::read(&other).unwrap(),
        first,
        "report must be deterministic"
    );

    let missing = vortex()
        .args(["report", "does-not-exist-xyz", "--json"])
        .output()
        .unwrap();
    assert_eq!(missing.status.code(), Some(2));
    let m: Value = serde_json::from_slice(&missing.stdout).unwrap();
    assert_eq!(m["error"]["code"], "result_not_found");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn default_run_is_deterministic_and_reuses_same_plan() {
    let dir = temp_dir("reuse");
    let case = case_path("2d_cavity_re100.json");
    let plan = vortex()
        .current_dir(&dir)
        .args(["plan"])
        .arg(&case)
        .args(["--steps", "20", "--cpu", "--json"])
        .output()
        .unwrap();
    assert_eq!(plan.status.code(), Some(0));
    let p: Value = serde_json::from_slice(&plan.stdout).unwrap();
    let hash = p["plan_hash"].as_str().unwrap().to_string();

    let first = vortex()
        .current_dir(&dir)
        .args(["run"])
        .arg(&case)
        .args(["--steps", "20", "--cpu", "--approve", &hash, "--json"])
        .output()
        .unwrap();
    assert_eq!(first.status.code(), Some(0));
    let r1: Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(r1["reused"], false);
    let job_id = r1["job_id"].as_str().unwrap().to_string();
    assert!(
        job_id.starts_with("2d_cavity_re100-") && job_id.ends_with(&hash[..12]),
        "unexpected deterministic run id {job_id}"
    );
    let run_dir = dir.join("runs").join(&job_id);
    assert!(run_dir.join("result.json").exists());

    let second = vortex()
        .current_dir(&dir)
        .args(["run"])
        .arg(&case)
        .args(["--steps", "20", "--cpu", "--approve", &hash, "--json"])
        .output()
        .unwrap();
    assert_eq!(second.status.code(), Some(0));
    let r2: Value = serde_json::from_slice(&second.stdout).unwrap();
    assert_eq!(r2["reused"], true);
    assert_eq!(r2["job_id"], job_id);
    let entries: Vec<_> = fs::read_dir(dir.join("runs"))
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    assert_eq!(entries.len(), 1, "reuse must not create a second run dir");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn workstation_profile_changes_plan_policy_and_hash() {
    let dir = temp_dir("profile");
    let out = dir.join("run1");
    let case = case_path("2d_cavity_re100.json");
    let (polite, polite_hash) = run_plan_hash(&case, &out, &[]);
    assert_eq!(polite["budget"]["profile"], "polite");
    assert!((polite["budget"]["gpu_duty"].as_f64().unwrap() - 0.6).abs() < 0.01);
    assert_eq!(polite["budget"]["batch_target_ms"], 30);

    let (work, work_hash) = run_plan_hash(&case, &out, &["--profile", "workstation"]);
    assert_eq!(work["budget"]["profile"], "workstation");
    assert_eq!(work["budget"]["gpu_duty"], 1.0);
    assert_eq!(work["budget"]["batch_target_ms"], 100);
    assert_ne!(polite_hash, work_hash);
    assert!(
        work["budget"]["effective_threads"].as_u64().unwrap()
            >= polite["budget"]["effective_threads"].as_u64().unwrap()
    );
    let next = work["next"][0]["cmd"].as_str().unwrap();
    assert!(next.contains("--profile workstation"), "{next}");

    let bad = vortex()
        .args(["plan"])
        .arg(&case)
        .args(["--profile", "turbo", "--json"])
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(2));
    let b: Value = serde_json::from_slice(&bad.stdout).unwrap();
    assert_eq!(b["error"]["code"], "invalid_args");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn geometry_bench_resume_and_sweep_alias() {
    let dir = temp_dir("misc");
    let stl = dir.join("cube.stl");
    fs::write(&stl, cube_stl()).unwrap();
    let geom = vortex()
        .args(["geometry", "check"])
        .arg(&stl)
        .args(["--cell-size", "0.75", "--json"])
        .output()
        .unwrap();
    assert_eq!(geom.status.code(), Some(0));
    let g: Value = serde_json::from_slice(&geom.stdout).unwrap();
    assert_eq!(g["valid"], true);
    assert_eq!(g["watertight"], true);
    assert_eq!(g["outward"], true);
    assert_eq!(g["triangles"], 12);
    assert_eq!(g["bodies"], 1);
    assert_eq!(g["boundary_edges"], 0);
    assert_eq!(g["format"], "stl");
    assert!((g["signed_volume"].as_f64().unwrap() - 1.0).abs() < 1e-6);
    assert!(g["min_feature_cells"].as_f64().unwrap() > 1.0);
    assert!(g["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w.as_str().unwrap().contains("cells")));
    assert!(geom.stdout.len() <= 2048);

    // An open triangle parses but is reported as not watertight, and a job
    // using it fails validation closed with mesh_not_watertight.
    let open = dir.join("open.stl");
    fs::write(
        &open,
        "solid t\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid t\n",
    )
    .unwrap();
    let open_report = vortex()
        .args(["geometry", "check"])
        .arg(&open)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(open_report.status.code(), Some(0));
    let og: Value = serde_json::from_slice(&open_report.stdout).unwrap();
    assert_eq!(og["valid"], false);
    assert_eq!(og["watertight"], false);
    assert_eq!(og["boundary_edges"], 3);
    let open_job = json!({
        "schema_version": "1",
        "id": "open_mesh_job",
        "case": {
            "id": "open_mesh_case",
            "name": "Open mesh",
            "dimension": "D3",
            "backend": "GpuLbm",
            "grid": {"nx": 16, "ny": 16, "nz": 16, "lx": 1.0, "ly": 1.0, "lz": 1.0},
            "fluid": {"reynolds": 100.0, "mach": 0.05, "gamma": 1.4, "t_ref": 300.0, "u_inflow": 0.06},
            "geometry": [{"id": "m", "name": "Open", "visible": true, "kind": {"MeshFile": {"path": open.to_string_lossy(), "format": "Stl"}}}],
            "boundaries": [],
            "wall_treatment": "FreeSlip"
        },
        "steps": 10
    });
    let open_job_path = dir.join("open_job.json");
    fs::write(
        &open_job_path,
        serde_json::to_string_pretty(&open_job).unwrap(),
    )
    .unwrap();
    let open_check = vortex()
        .args(["check"])
        .arg(&open_job_path)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(open_check.status.code(), Some(2));
    let oc: Value = serde_json::from_slice(&open_check.stdout).unwrap();
    assert_eq!(oc["valid"], false);
    assert_eq!(oc["errors"][0]["code"], "mesh_not_watertight");

    let bad = dir.join("bad.stl");
    fs::write(&bad, "not an stl").unwrap();
    let geom_bad = vortex()
        .args(["geometry", "check"])
        .arg(&bad)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(geom_bad.status.code(), Some(2));
    let gb: Value = serde_json::from_slice(&geom_bad.stdout).unwrap();
    assert_eq!(gb["error"]["code"], "invalid_mesh");

    let bench = vortex().args(["bench", "--json"]).output().unwrap();
    assert_eq!(bench.status.code(), Some(0));
    assert!(bench.stdout.len() <= 2048);
    let b: Value = serde_json::from_slice(&bench.stdout).unwrap();
    assert_eq!(b["steps"], 300);
    assert!(b["cell_updates_per_sec"].as_f64().unwrap() > 0.0);

    let resume = vortex()
        .args(["resume", "some-run", "--json"])
        .output()
        .unwrap();
    assert_eq!(resume.status.code(), Some(2));
    let r: Value = serde_json::from_slice(&resume.stdout).unwrap();
    assert_eq!(r["error"]["code"], "resume_unsupported");
    assert!(r["error"]["next"][0]["cmd"].is_string());

    let job = json!({
        "schema_version": "1",
        "id": "sweep_cavity",
        "case": case_path("2d_cavity_re100.json").to_string_lossy(),
        "steps": 20
    });
    fs::write(dir.join("job.json"), serde_json::to_string(&job).unwrap()).unwrap();
    let batch = json!({"schema_version": "1", "jobs": ["job.json"], "budget": {"backend": "cpu"}});
    fs::write(
        dir.join("batch.json"),
        serde_json::to_string(&batch).unwrap(),
    )
    .unwrap();
    let sweep = vortex()
        .args(["sweep"])
        .arg(dir.join("batch.json"))
        .args(["--plan", "--json", "--out-root"])
        .arg(dir.join("runs"))
        .output()
        .unwrap();
    assert_eq!(sweep.status.code(), Some(0));
    let s: Value = serde_json::from_slice(&sweep.stdout).unwrap();
    assert_eq!(s["type"], "batch_plan");
    assert!(s["approvals"][0].is_string());
    let _ = fs::remove_dir_all(&dir);
}
