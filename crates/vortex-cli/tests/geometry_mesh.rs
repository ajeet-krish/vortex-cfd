//! CLI geometry check for external Gmsh and SU2 mesh files.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

fn vortex() -> Command {
    Command::new(env!("CARGO_BIN_EXE_vortex"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("ak-vortex-geom-cli-{}-{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn check(mesh: &Path) -> (i32, Value) {
    let out = vortex()
        .args(["geometry", "check"])
        .arg(mesh)
        .arg("--json")
        .output()
        .unwrap();
    let code = out.status.code().unwrap_or(-1);
    let value: Value = serde_json::from_slice(&out.stdout).unwrap_or_else(|_| {
        panic!(
            "geometry check output was not JSON: {}",
            String::from_utf8_lossy(&out.stdout)
        )
    });
    (code, value)
}

#[test]
fn gmsh_and_su2_cli_reports() {
    let dir = temp_dir("formats");
    let msh2d = dir.join("square.msh");
    fs::write(
        &msh2d,
        "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n4\n1 0 0 0\n2 1 0 0\n3 1 1 0\n4 0 1 0\n$EndNodes\n$Elements\n2\n1 2 2 1 0 1 2 3\n2 2 2 1 0 1 3 4\n$EndElements\n",
    )
    .unwrap();
    let (code, v) = check(&msh2d);
    assert_eq!(code, 0, "{v}");
    assert_eq!(v["valid"], true);
    assert_eq!(v["format"], "msh");
    assert_eq!(v["dimension"], 2);
    assert_eq!(v["triangles"], 2);
    assert_eq!(v["nodes"], 4);
    assert_eq!(v["watertight"], false);
    assert_eq!(v["boundary_edges"], 4);
    assert_eq!(v["orientation_mismatch_edges"], 0);

    let su2_3d = dir.join("cube.su2");
    fs::write(
        &su2_3d,
        "NDIME= 3\nNELEM= 6\n10 0 1 2 6\n10 0 2 3 6\n10 0 3 7 6\n10 0 7 4 6\n10 0 4 5 6\n10 0 5 1 6\nNPOIN= 8\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n0 0 1\n1 0 1\n1 1 1\n0 1 1\n",
    )
    .unwrap();
    let (code, v) = check(&su2_3d);
    assert_eq!(code, 0, "{v}");
    assert_eq!(v["valid"], true);
    assert_eq!(v["format"], "su2");
    assert_eq!(v["dimension"], 3);
    assert_eq!(v["tetrahedra"], 6);
    assert_eq!(v["watertight"], true);
    assert_eq!(v["outward"], true);
    assert!((v["volume"].as_f64().unwrap() - 1.0).abs() < 1e-9);

    let binary_msh = dir.join("binary.msh");
    fs::write(&binary_msh, "$MeshFormat\n2.2 1 8\n$EndMeshFormat\n").unwrap();
    let (code, v) = check(&binary_msh);
    assert_eq!(code, 2);
    assert_eq!(v["error"]["code"], "invalid_mesh");

    let unknown = dir.join("mesh.obj");
    fs::write(&unknown, "v 0 0 0\n").unwrap();
    let (code, v) = check(&unknown);
    assert_eq!(code, 2);
    assert_eq!(v["error"]["code"], "unsupported_mesh_format");

    let _ = fs::remove_dir_all(&dir);
}
