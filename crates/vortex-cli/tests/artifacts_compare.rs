//! Artifact integrity, show artifact/field projections, field metadata sidecar
//! and sweep --compare table.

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
        "ak-vortex-artifacts-{}-{}",
        tag,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn run_case(case: &Path, out: &Path, steps: &str) -> Value {
    let plan = vortex()
        .args(["plan"])
        .arg(case)
        .args(["--steps", steps, "--cpu", "--json", "--out"])
        .arg(out)
        .output()
        .unwrap();
    assert_eq!(
        plan.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&plan.stdout)
    );
    let p: Value = serde_json::from_slice(&plan.stdout).unwrap();
    let hash = p["plan_hash"].as_str().unwrap();
    let run = vortex()
        .args(["run"])
        .arg(case)
        .args(["--steps", steps, "--cpu", "--json", "--out"])
        .arg(out)
        .args(["--approve", hash])
        .output()
        .unwrap();
    assert_eq!(
        run.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&run.stdout)
    );
    let v: Value = serde_json::from_slice(&run.stdout).unwrap();
    v
}

#[test]
fn artifact_checksums_fields_metadata_and_show_projections() {
    let dir = temp_dir("show");
    let out = dir.join("run2d");
    let case = workspace_root().join("cases/2d_cavity_re100.json");
    run_case(&case, &out, "5");
    let doc: Value =
        serde_json::from_str(&fs::read_to_string(out.join("result.json")).unwrap()).unwrap();
    let artifacts = doc["artifacts"].as_array().unwrap();
    assert!(!artifacts.is_empty());
    let snap = artifacts
        .iter()
        .find(|a| a["path"] == "snapshot.json")
        .expect("snapshot artifact record");
    assert_eq!(snap["kind"], "json");
    assert_eq!(snap["sha256"].as_str().unwrap().len(), 64);
    assert_eq!(
        snap["bytes"].as_u64().unwrap(),
        fs::metadata(out.join("snapshot.json")).unwrap().len()
    );

    let artifact = vortex()
        .args(["show"])
        .arg(&out)
        .args(["--artifact", "snapshot.json", "--json"])
        .output()
        .unwrap();
    assert_eq!(artifact.status.code(), Some(0));
    let av: Value = serde_json::from_slice(&artifact.stdout).unwrap();
    assert_eq!(av["artifact"]["sha256"], snap["sha256"]);
    assert_eq!(av["artifact"]["kind"], "json");

    let field = vortex()
        .args(["show"])
        .arg(&out)
        .args(["--field", "speed", "--json"])
        .output()
        .unwrap();
    assert_eq!(field.status.code(), Some(0));
    let fv: Value = serde_json::from_slice(&field.stdout).unwrap();
    assert_eq!(fv["field"], "speed");
    assert_eq!(fv["count"], 4096);
    assert_eq!(fv["finite"], 4096);
    assert!(fv["max"].as_f64().unwrap() >= fv["min"].as_f64().unwrap());
    assert!(fv["rms"].as_f64().unwrap() >= 0.0);

    let missing_artifact = vortex()
        .args(["show"])
        .arg(&out)
        .args(["--artifact", "nope.bin", "--json"])
        .output()
        .unwrap();
    assert_eq!(missing_artifact.status.code(), Some(2));
    let mv: Value = serde_json::from_slice(&missing_artifact.stdout).unwrap();
    assert_eq!(mv["error"]["code"], "artifact_not_found");

    let missing_field = vortex()
        .args(["show"])
        .arg(&out)
        .args(["--field", "nope", "--json"])
        .output()
        .unwrap();
    assert_eq!(missing_field.status.code(), Some(2));
    let mfv: Value = serde_json::from_slice(&missing_field.stdout).unwrap();
    assert_eq!(mfv["error"]["code"], "field_not_found");

    // 3D run writes fields.json metadata and hashes the binary snapshot.
    let out3 = dir.join("run3d");
    let case3 = workspace_root().join("cases/3d_cavity_re100.json");
    run_case(&case3, &out3, "2");
    let doc3: Value =
        serde_json::from_str(&fs::read_to_string(out3.join("result.json")).unwrap()).unwrap();
    assert!(doc3["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .any(|o| o == "fields.json"));
    let fields: Value =
        serde_json::from_str(&fs::read_to_string(out3.join("fields.json")).unwrap()).unwrap();
    assert_eq!(fields["files"][0]["path"], "snapshot_3d.bin");
    assert_eq!(fields["files"][0]["fields"].as_array().unwrap().len(), 6);
    assert_eq!(fields["files"][0]["shape"], json!([32, 32, 32]));
    let bin = doc3["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["path"] == "snapshot_3d.bin")
        .expect("binary artifact");
    assert_eq!(bin["kind"], "binary");
    assert_eq!(bin["sha256"].as_str().unwrap().len(), 64);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sweep_compare_tabulates_verdicts_and_missing_rows() {
    let dir = temp_dir("compare");
    // Wrap each case in a small job file so sweep steps are deterministic.
    let job_paths = ["job_a.json", "job_b.json"];
    for (name, case) in [
        ("job_a.json", "cases/2d_cavity_re100.json"),
        ("job_b.json", "cases/2d_cylinder_re100.json"),
    ] {
        let job = json!({
            "schema_version": "1",
            "id": name,
            "case": workspace_root().join(case).to_string_lossy(),
            "steps": 5
        });
        fs::write(dir.join(name), serde_json::to_string(&job).unwrap()).unwrap();
    }
    let manifest = json!({
        "schema_version": "1",
        "jobs": job_paths,
        "budget": {"backend": "cpu"}
    });
    let manifest_path = dir.join("sweep.json");
    fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let before = vortex()
        .current_dir(&dir)
        .args([
            "sweep",
            "sweep.json",
            "--compare",
            "--json",
            "--out-root",
            "runs",
        ])
        .output()
        .unwrap();
    assert_eq!(before.status.code(), Some(0));
    let bv: Value = serde_json::from_slice(&before.stdout).unwrap();
    assert_eq!(bv["type"], "sweep_compare");
    assert_eq!(bv["summary"]["missing"], 2);

    let plan = vortex()
        .current_dir(&dir)
        .args([
            "sweep",
            "sweep.json",
            "--plan",
            "--json",
            "--out-root",
            "runs",
        ])
        .output()
        .unwrap();
    assert_eq!(plan.status.code(), Some(0));
    let pv: Value = serde_json::from_slice(&plan.stdout).unwrap();
    let mut m: Value = serde_json::from_str(&fs::read_to_string(&manifest_path).unwrap()).unwrap();
    m["approvals"] = pv["approvals"].clone();
    fs::write(&manifest_path, serde_json::to_string_pretty(&m).unwrap()).unwrap();
    let run = vortex()
        .current_dir(&dir)
        .args(["sweep", "sweep.json", "--json", "--out-root", "runs"])
        .output()
        .unwrap();
    assert_eq!(
        run.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&run.stdout)
    );

    let compare = vortex()
        .current_dir(&dir)
        .args([
            "sweep",
            "sweep.json",
            "--compare",
            "--json",
            "--out-root",
            "runs",
        ])
        .output()
        .unwrap();
    assert_eq!(compare.status.code(), Some(0));
    assert!(compare.stdout.len() <= 2048);
    let cv: Value = serde_json::from_slice(&compare.stdout).unwrap();
    assert_eq!(cv["rows"].as_array().unwrap().len(), 2);
    assert_eq!(cv["summary"]["rows"], 2);
    assert_eq!(cv["summary"]["missing"], 0);
    for row in cv["rows"].as_array().unwrap() {
        assert!(row["verification_verdict"].is_string());
        assert!(row["residual"].is_number());
        assert!(row["run_id"].is_string());
    }
    assert!(
        cv["summary"]["converged"].as_u64().unwrap()
            + cv["summary"]["not_converged"].as_u64().unwrap()
            + cv["summary"]["indeterminate"].as_u64().unwrap()
            + cv["summary"]["failed_checks"].as_u64().unwrap()
            == 2
    );
    let _ = fs::remove_dir_all(&dir);
}
