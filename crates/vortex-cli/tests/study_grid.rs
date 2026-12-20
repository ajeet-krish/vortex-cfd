//! End-to-end grid study: generate three job levels, plan and approve them
//! through sweep, run, and feed the outputs to study gci.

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
    let dir = std::env::temp_dir().join(format!(
        "ak-vortex-study-grid-{}-{}",
        tag,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("temp dir");
    dir
}

#[test]
fn study_grid_generates_jobs_and_runs_gci_loop() {
    let dir = temp_dir("loop");
    let case_text =
        fs::read_to_string(workspace_root().join("cases/2d_cylinder_re100.json")).expect("case");
    let mut case: Value = serde_json::from_str(&case_text).unwrap();
    case["grid"]["nx"] = json!(64);
    case["grid"]["ny"] = json!(32);
    fs::write(
        dir.join("case.json"),
        serde_json::to_string_pretty(&case).unwrap(),
    )
    .unwrap();
    let job = json!({
        "schema_version": "1",
        "id": "grid_study_cyl",
        "case": "case.json",
        "steps": 5
    });
    fs::write(
        dir.join("job.json"),
        serde_json::to_string_pretty(&job).unwrap(),
    )
    .unwrap();

    let study = vortex()
        .current_dir(&dir)
        .args([
            "study",
            "grid",
            "job.json",
            "--ratio",
            "1.5",
            "--steps",
            "5",
            "--cpu",
            "--out-root",
            "runs",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        study.status.code(),
        Some(0),
        "study grid failed: {}",
        String::from_utf8_lossy(&study.stdout)
    );
    assert!(study.stdout.len() <= 2048, "study grid payload over 2 KB");
    let v: Value = serde_json::from_slice(&study.stdout).unwrap();
    assert_eq!(v["schema_version"], "2");
    assert_eq!(v["type"], "grid_study");
    assert_eq!(v["ratio"], 1.5);
    assert_eq!(v["levels"][0]["grid"], json!([64, 32, 1]));
    assert_eq!(v["levels"][1]["grid"], json!([96, 48, 1]));
    assert_eq!(v["levels"][2]["grid"], json!([144, 72, 1]));
    assert!(v["next"][0]["cmd"]
        .as_str()
        .unwrap()
        .contains("vortex sweep"));
    let sweep_file = v["sweep_file"].as_str().unwrap().to_string();
    let study_dir = v["study_dir"].as_str().unwrap().to_string();
    assert!(dir.join(&sweep_file).exists());
    for name in ["coarse", "medium", "fine"] {
        assert!(dir.join(&study_dir).join(format!("{name}.json")).exists());
    }

    let again = vortex()
        .current_dir(&dir)
        .args([
            "study",
            "grid",
            "job.json",
            "--ratio",
            "1.5",
            "--steps",
            "5",
            "--cpu",
            "--out-root",
            "runs",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(again.status.code(), Some(2));
    let av: Value = serde_json::from_slice(&again.stdout).unwrap();
    assert_eq!(av["error"]["code"], "output_exists");

    let out_root = format!("{study_dir}/runs");
    let plan = vortex()
        .current_dir(&dir)
        .args([
            "sweep",
            &sweep_file,
            "--plan",
            "--json",
            "--out-root",
            &out_root,
        ])
        .output()
        .unwrap();
    assert_eq!(
        plan.status.code(),
        Some(0),
        "sweep plan failed: {}",
        String::from_utf8_lossy(&plan.stdout)
    );
    let pv: Value = serde_json::from_slice(&plan.stdout).unwrap();
    let approvals: Vec<String> = pv["approvals"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a.as_str().unwrap().to_string())
        .collect();
    let out_dirs: Vec<String> = pv["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|j| j["out_dir"].as_str().unwrap().to_string())
        .collect();
    let mut manifest: Value =
        serde_json::from_str(&fs::read_to_string(dir.join(&sweep_file)).unwrap()).unwrap();
    manifest["approvals"] = json!(approvals);
    fs::write(
        dir.join(&sweep_file),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let run = vortex()
        .current_dir(&dir)
        .args(["sweep", &sweep_file, "--json", "--out-root", &out_root])
        .output()
        .unwrap();
    assert_eq!(
        run.status.code(),
        Some(0),
        "sweep run failed: {}",
        String::from_utf8_lossy(&run.stdout)
    );

    let gci = vortex()
        .current_dir(&dir)
        .args(["study", "gci"])
        .arg(&out_dirs[0])
        .arg(&out_dirs[1])
        .arg(&out_dirs[2])
        .args(["--metric", "cd", "--json"])
        .output()
        .unwrap();
    assert_eq!(
        gci.status.code(),
        Some(0),
        "study gci failed: {}",
        String::from_utf8_lossy(&gci.stdout)
    );
    let gv: Value = serde_json::from_slice(&gci.stdout).unwrap();
    assert_eq!(gv["levels"][0]["grid"], json!([64, 32, 1]));
    assert_eq!(gv["levels"][2]["grid"], json!([144, 72, 1]));
    assert!(gv["refinement_ratios"][0].as_f64().unwrap() > 1.0);
    assert!(gv["status"].is_string());

    let _ = fs::remove_dir_all(&dir);
}
