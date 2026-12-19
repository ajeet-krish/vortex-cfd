//! Slice 1 contract tests: deterministic batch preapproval, detached runs,
//! and live status from disk.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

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
    let dir = std::env::temp_dir().join(format!("ak-vortex-slice1-{}-{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn case_path(name: &str) -> PathBuf {
    workspace_root().join("cases").join(name)
}

#[test]
fn batch_plan_makes_preapproval_deterministic() {
    let dir = temp_dir("batch");
    let out_root = dir.join("runs");
    let case = case_path("2d_cavity_re100.json");
    let job = json!({
        "schema_version": "1",
        "id": "batch_cavity",
        "case": case.to_string_lossy(),
        "steps": 20
    });
    fs::write(
        dir.join("job.json"),
        serde_json::to_string_pretty(&job).unwrap(),
    )
    .unwrap();
    let mut batch = json!({
        "schema_version": "1",
        "jobs": ["job.json"],
        "budget": {"backend": "cpu"}
    });
    fs::write(
        dir.join("batch.json"),
        serde_json::to_string_pretty(&batch).unwrap(),
    )
    .unwrap();

    let plan = vortex()
        .args(["batch"])
        .arg(dir.join("batch.json"))
        .args(["--plan", "--json", "--out-root"])
        .arg(&out_root)
        .output()
        .unwrap();
    assert_eq!(
        plan.status.code(),
        Some(0),
        "batch plan failed: {}",
        String::from_utf8_lossy(&plan.stdout)
    );
    let plan_json: Value = serde_json::from_slice(&plan.stdout).unwrap();
    let hash = plan_json["approvals"][0].as_str().unwrap().to_string();
    let out_dir = PathBuf::from(plan_json["jobs"][0]["out_dir"].as_str().unwrap());
    assert!(out_dir.starts_with(&out_root));

    // Adding approvals (and repeating --plan) must not change the batch id or
    // the per-job plan hash.
    batch["approvals"] = json!([hash]);
    fs::write(
        dir.join("batch.json"),
        serde_json::to_string_pretty(&batch).unwrap(),
    )
    .unwrap();
    let plan2 = vortex()
        .args(["batch"])
        .arg(dir.join("batch.json"))
        .args(["--plan", "--json", "--out-root"])
        .arg(&out_root)
        .output()
        .unwrap();
    let plan_json2: Value = serde_json::from_slice(&plan2.stdout).unwrap();
    assert_eq!(plan_json2["batch_id"], plan_json["batch_id"]);
    assert_eq!(plan_json2["approvals"][0], hash);

    let run = vortex()
        .args(["batch"])
        .arg(dir.join("batch.json"))
        .args(["--json", "--out-root"])
        .arg(&out_root)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert_eq!(run.status.code(), Some(0), "batch run failed: {stdout}");
    let summary = stdout.lines().last().unwrap();
    let v: Value = serde_json::from_str(summary).unwrap();
    assert_eq!(v["ok"], 1, "summary: {v}");
    assert_eq!(v["skipped"], 0, "summary: {v}");
    assert!(out_dir.join("result.json").exists());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn detached_run_starts_and_status_reads_from_disk() {
    let dir = temp_dir("detach");
    let out = dir.join("run_out");
    let case = case_path("2d_cavity_re100.json");
    let plan = vortex()
        .args(["plan"])
        .arg(&case)
        .args(["--steps", "20", "--cpu", "--json", "--out"])
        .arg(&out)
        .output()
        .unwrap();
    assert_eq!(plan.status.code(), Some(0));
    let plan_json: Value = serde_json::from_slice(&plan.stdout).unwrap();
    let hash = plan_json["plan_hash"].as_str().unwrap();

    let start = vortex()
        .args(["run"])
        .arg(&case)
        .args(["--steps", "20", "--cpu", "--json", "--detach", "--out"])
        .arg(&out)
        .args(["--approve", hash])
        .output()
        .unwrap();
    assert_eq!(
        start.status.code(),
        Some(0),
        "detach failed: {}",
        String::from_utf8_lossy(&start.stdout)
    );
    let payload: Value = serde_json::from_slice(&start.stdout).unwrap();
    assert_eq!(payload["status"], "started");
    assert!(payload["pid"].as_u64().is_some());

    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    while !out.join("result.json").exists() && std::time::Instant::now() < deadline {
        thread::sleep(Duration::from_millis(50));
    }
    assert!(
        out.join("result.json").exists(),
        "detached run never finished"
    );

    let status = vortex()
        .args(["status"])
        .arg(&out)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(status.status.code(), Some(0));
    let v: Value = serde_json::from_slice(&status.stdout).unwrap();
    assert_eq!(v["phase"], "completed");
    assert_eq!(v["steps_completed"], 20);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn status_reports_requested_steps_and_eta_for_live_manifest() {
    let dir = temp_dir("live");
    fs::create_dir_all(dir.join("logs")).unwrap();
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let manifest = json!({
        "schema_version": "1",
        "job_id": "live_fixture",
        "case_id": "2d_cavity_re100",
        "pid": std::process::id(),
        "status": "running",
        "started_unix": now.saturating_sub(10),
        "updated_unix": now,
        "output_dir": dir.to_string_lossy(),
        "log_file": "logs/solver.log",
        "result_file": "result.json",
        "budget": {
            "gpu_duty": 0.6,
            "batch_target_ms": 30,
            "max_threads": 0,
            "effective_threads": 2,
            "max_memory_fraction": 0.6,
            "max_memory_bytes": 1048576,
            "backend": "cpu",
            "unthrottled": false
        }
    });
    fs::write(
        dir.join("manifest.json"),
        serde_json::to_string(&manifest).unwrap(),
    )
    .unwrap();
    let job = json!({
        "schema_version": "1",
        "id": "live_fixture",
        "case": case_path("2d_cavity_re100.json").to_string_lossy(),
        "steps": 1000
    });
    fs::write(dir.join("job.json"), serde_json::to_string(&job).unwrap()).unwrap();
    fs::write(
        dir.join("logs").join("solver.log"),
        "progress step=100 max_speed=0.05\n",
    )
    .unwrap();
    fs::write(
        dir.join("history.jsonl"),
        "{\"step\":100,\"residual\":0.01,\"max_speed\":0.05,\"mass\":4096.0,\"cd\":0.0,\"cl\":0.0}\n",
    )
    .unwrap();

    let out = vortex()
        .args(["status"])
        .arg(&dir)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["phase"], "running");
    assert_eq!(v["steps_completed"], 100);
    assert_eq!(v["steps_requested"], 1000);
    assert!(v["eta"].as_f64().is_some(), "eta should be numeric: {v}");
    let _ = fs::remove_dir_all(&dir);
}
