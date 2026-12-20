//! Grid convergence study command over three completed runs.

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
    let dir = std::env::temp_dir().join(format!("ak-vortex-gci-{}-{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn make_case(dir: &Path, name: &str, case_text: &str, nx: u32, ny: u32) -> PathBuf {
    let mut v: Value = serde_json::from_str(case_text).unwrap();
    v["grid"]["nx"] = json!(nx);
    v["grid"]["ny"] = json!(ny);
    let path = dir.join(format!("{name}.json"));
    fs::write(&path, serde_json::to_string_pretty(&v).unwrap()).unwrap();
    path
}

fn run_case(case: &Path, out: &Path) {
    let plan = vortex()
        .args(["plan"])
        .arg(case)
        .args(["--steps", "5", "--cpu", "--json", "--out"])
        .arg(out)
        .output()
        .unwrap();
    assert_eq!(
        plan.status.code(),
        Some(0),
        "plan failed: {}",
        String::from_utf8_lossy(&plan.stdout)
    );
    let p: Value = serde_json::from_slice(&plan.stdout).unwrap();
    let hash = p["plan_hash"].as_str().unwrap();
    let run = vortex()
        .args(["run"])
        .arg(case)
        .args(["--steps", "5", "--cpu", "--json", "--out"])
        .arg(out)
        .args(["--approve", hash])
        .output()
        .unwrap();
    assert_eq!(
        run.status.code(),
        Some(0),
        "run failed: {}",
        String::from_utf8_lossy(&run.stdout)
    );
    assert!(out.join("result.json").exists());
}

#[test]
fn study_gci_reads_three_runs_and_refuses_bad_order_or_metric() {
    let dir = temp_dir("command");
    let base = fs::read_to_string(workspace_root().join("cases/2d_cylinder_re100.json")).unwrap();
    let coarse_case = make_case(&dir, "coarse", &base, 64, 32);
    let medium_case = make_case(&dir, "medium", &base, 96, 48);
    let fine_case = make_case(&dir, "fine", &base, 128, 64);
    let coarse_out = dir.join("coarse_run");
    let medium_out = dir.join("medium_run");
    let fine_out = dir.join("fine_run");
    run_case(&coarse_case, &coarse_out);
    run_case(&medium_case, &medium_out);
    run_case(&fine_case, &fine_out);

    let study = vortex()
        .args(["study", "gci"])
        .arg(&coarse_out)
        .arg(&medium_out)
        .arg(&fine_out)
        .args(["--metric", "cd", "--json"])
        .output()
        .unwrap();
    assert_eq!(
        study.status.code(),
        Some(0),
        "study failed: {}",
        String::from_utf8_lossy(&study.stdout)
    );
    assert!(study.stdout.len() <= 2048, "study summary over 2 KB");
    let v: Value = serde_json::from_slice(&study.stdout).unwrap();
    assert_eq!(v["schema_version"], "2");
    assert_eq!(v["metric"], "cd");
    assert_eq!(v["levels"].as_array().unwrap().len(), 3);
    assert_eq!(v["levels"][0]["grid"], json!([64, 32, 1]));
    assert_eq!(v["levels"][2]["grid"], json!([128, 64, 1]));
    assert!(v["refinement_ratios"][0].as_f64().unwrap() > 1.0);
    assert!(v["refinement_ratios"][1].as_f64().unwrap() > 1.0);
    assert!(v["convergence"].is_string());
    assert!(v["status"].is_string());
    assert_eq!(v["safety_factor"], 1.25);
    assert!(v["interpretation"].as_str().unwrap().len() > 10);
    assert!(v["next"][0]["cmd"].as_str().unwrap().contains("report"));

    let reversed = vortex()
        .args(["study", "gci"])
        .arg(&fine_out)
        .arg(&medium_out)
        .arg(&coarse_out)
        .args(["--metric", "cd", "--json"])
        .output()
        .unwrap();
    assert_eq!(reversed.status.code(), Some(2));
    let rv: Value = serde_json::from_slice(&reversed.stdout).unwrap();
    assert_eq!(rv["error"]["code"], "study_grid_order");

    let bad_metric = vortex()
        .args(["study", "gci"])
        .arg(&coarse_out)
        .arg(&medium_out)
        .arg(&fine_out)
        .args(["--metric", "drag", "--json"])
        .output()
        .unwrap();
    assert_eq!(bad_metric.status.code(), Some(2));
    let bv: Value = serde_json::from_slice(&bad_metric.stdout).unwrap();
    assert_eq!(bv["error"]["code"], "unsupported_metric");

    let help = vortex().args(["help", "study", "--json"]).output().unwrap();
    assert_eq!(help.status.code(), Some(0));
    let hv: Value = serde_json::from_slice(&help.stdout).unwrap();
    assert!(hv["usage"].as_str().unwrap().contains("study gci"));

    let _ = fs::remove_dir_all(&dir);
}
