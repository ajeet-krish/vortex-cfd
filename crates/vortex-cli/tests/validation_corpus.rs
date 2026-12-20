//! Validation corpus: 20 fixtures covering the fail-closed input rules.
//! Each entry writes a case or job JSON, runs `vortex validate --json`, and
//! checks the exit code plus the first expected error code.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

fn vortex() -> Command {
    Command::new(env!("CARGO_BIN_EXE_vortex"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ak-vortex-corpus-{}-{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("temp dir");
    dir
}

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

fn base_2d() -> Value {
    json!({
        "id": "fixture-2d",
        "name": "Fixture 2D",
        "dimension": "D2",
        "backend": "GpuLbm",
        "grid": {"nx": 32, "ny": 32, "nz": 1, "lx": 1.0, "ly": 1.0, "lz": 0.0},
        "fluid": {"reynolds": 100.0, "mach": 0.05, "gamma": 1.4, "t_ref": 300.0, "u_inflow": 0.1},
        "geometry": [],
        "boundaries": [],
        "wall_treatment": "NoSlip"
    })
}

fn base_3d() -> Value {
    json!({
        "id": "fixture-3d",
        "name": "Fixture 3D",
        "dimension": "D3",
        "backend": "GpuLbm",
        "grid": {"nx": 20, "ny": 20, "nz": 20, "lx": 1.0, "ly": 1.0, "lz": 1.0},
        "fluid": {"reynolds": 100.0, "mach": 0.05, "gamma": 1.4, "t_ref": 300.0, "u_inflow": 0.06},
        "geometry": [],
        "boundaries": [],
        "wall_treatment": "FreeSlip"
    })
}

fn lid_boundaries() -> Value {
    json!([
        {"id": "lid", "name": "Lid", "target_patch": "north", "kind": {"MovingWall": {"velocity": [0.1, 0.0, 0.0]}}},
        {"id": "walls", "name": "Walls", "target_patch": "south_east_west", "kind": "NoSlipWall"}
    ])
}

fn inlet_outlet() -> Value {
    json!([
        {"id": "in", "name": "Inlet", "target_patch": "west", "kind": {"VelocityInlet": {"velocity": [0.1, 0.0, 0.0]}}},
        {"id": "out", "name": "Outlet", "target_patch": "east", "kind": {"PressureOutlet": {"p_gauge": 0.0}}}
    ])
}

fn check(dir: &Path, name: &str, value: &Value) -> (i32, Value) {
    let path = dir.join(format!("{name}.json"));
    fs::write(&path, serde_json::to_string_pretty(value).unwrap()).unwrap();
    let out = vortex()
        .args(["validate"])
        .arg(&path)
        .arg("--json")
        .output()
        .unwrap();
    let code = out.status.code().unwrap_or(-1);
    let parsed: Value = serde_json::from_slice(&out.stdout).unwrap_or_else(|_| {
        panic!(
            "{name}: validate output was not JSON: {}",
            String::from_utf8_lossy(&out.stdout)
        )
    });
    (code, parsed)
}

#[test]
fn validation_corpus_of_twenty_fixtures() {
    let dir = temp_dir("twenty");
    let good_stl = dir.join("good.stl");
    fs::write(&good_stl, cube_stl()).unwrap();
    let bad_stl = dir.join("bad.stl");
    fs::write(&bad_stl, "this is not an stl file").unwrap();

    type Case = (&'static str, Box<dyn Fn() -> Value>, bool, &'static str);
    let cases: Vec<Case> = vec![
        (
            "valid_minimal_2d",
            Box::new(|| {
                let mut v = base_2d();
                v["boundaries"] = json!([]);
                v
            }),
            true,
            "",
        ),
        (
            "valid_lid_cavity",
            Box::new(|| {
                let mut v = base_2d();
                v["boundaries"] = lid_boundaries();
                v["wall_treatment"] = json!("FreeSlip");
                v
            }),
            true,
            "",
        ),
        (
            "valid_channel",
            Box::new(|| {
                let mut v = base_2d();
                let mut b = inlet_outlet();
                b.as_array_mut().unwrap().push(json!({"id": "w", "name": "Walls", "target_patch": "north_south", "kind": "NoSlipWall"}));
                v["boundaries"] = b;
                v
            }),
            true,
            "",
        ),
        (
            "valid_sphere_3d",
            Box::new(|| {
                let mut v = base_3d();
                v["geometry"] = json!([{"id": "s", "name": "Sphere", "visible": true, "kind": {"Sphere": {"center": {"x": 0.5, "y": 0.5, "z": 0.5}, "radius": 0.1}}}]);
                let mut b = inlet_outlet();
                b[0]["kind"] = json!({"VelocityInlet": {"velocity": [0.06, 0.0, 0.0]}});
                v["boundaries"] = b;
                v
            }),
            true,
            "",
        ),
        (
            "valid_stl_mesh",
            Box::new({
                let good = good_stl.to_string_lossy().to_string();
                move || {
                    let mut v = base_3d();
                    v["geometry"] = json!([{"id": "m", "name": "Mesh", "visible": true, "kind": {"MeshFile": {"path": good, "format": "Stl"}}}]);
                    v["fluid"]["u_inflow"] = json!(0.1);
                    v["boundaries"] = inlet_outlet();
                    v
                }
            }),
            true,
            "",
        ),
        (
            "missing_id",
            Box::new(|| {
                let mut v = base_2d();
                v["id"] = json!("");
                v
            }),
            false,
            "missing_id",
        ),
        (
            "unsupported_analysis",
            Box::new(|| {
                json!({
                    "schema_version": "1",
                    "id": "fixture-job",
                    "case": base_2d(),
                    "analysis": "compressible"
                })
            }),
            false,
            "unsupported_analysis",
        ),
        (
            "grid_too_large",
            Box::new(|| {
                let mut v = base_2d();
                v["grid"]["nx"] = json!(5000);
                v
            }),
            false,
            "grid_too_large",
        ),
        (
            "zero_grid",
            Box::new(|| {
                let mut v = base_2d();
                v["grid"]["nx"] = json!(0);
                v
            }),
            false,
            "invalid_grid",
        ),
        (
            "trt_in_2d",
            Box::new(|| {
                let mut v = base_2d();
                v["trt"] = json!(true);
                v
            }),
            false,
            "trt_requires_3d",
        ),
        (
            "quarter_symmetry_in_2d",
            Box::new(|| {
                let mut v = base_2d();
                v["quarter_symmetry"] = json!(true);
                v
            }),
            false,
            "quarter_symmetry_requires_3d",
        ),
        (
            "circle_in_3d",
            Box::new(|| {
                let mut v = base_3d();
                v["geometry"] = json!([{"id": "c", "name": "Circle", "visible": true, "kind": {"Circle": {"center": {"x": 0.5, "y": 0.5}, "radius": 0.1}}}]);
                v
            }),
            false,
            "unsupported_geometry_kind",
        ),
        (
            "step_mesh_unsupported",
            Box::new(|| {
                let mut v = base_3d();
                v["geometry"] = json!([{"id": "m", "name": "Mesh", "visible": true, "kind": {"MeshFile": {"path": "/tmp/none.step", "format": "Step"}}}]);
                v
            }),
            false,
            "unsupported_geometry_format",
        ),
        (
            "mesh_in_2d",
            Box::new(|| {
                let mut v = base_2d();
                v["geometry"] = json!([{"id": "m", "name": "Mesh", "visible": true, "kind": {"MeshFile": {"path": "/tmp/foo.stl", "format": "Stl"}}}]);
                v
            }),
            false,
            "unsupported_geometry_kind",
        ),
        (
            "missing_mesh",
            Box::new(|| {
                let mut v = base_3d();
                v["geometry"] = json!([{"id": "m", "name": "Mesh", "visible": true, "kind": {"MeshFile": {"path": "/tmp/definitely-not-a-real-vortex-mesh.stl", "format": "Stl"}}}]);
                v
            }),
            false,
            "missing_mesh",
        ),
        (
            "invalid_mesh",
            Box::new({
                let bad = bad_stl.to_string_lossy().to_string();
                move || {
                    let mut v = base_3d();
                    v["geometry"] = json!([{"id": "m", "name": "Mesh", "visible": true, "kind": {"MeshFile": {"path": bad, "format": "Stl"}}}]);
                    v
                }
            }),
            false,
            "invalid_mesh",
        ),
        (
            "heat_flux_boundary",
            Box::new(|| {
                let mut v = base_2d();
                v["boundaries"] = json!([{"id": "h", "name": "Heat", "target_patch": "floor", "kind": {"HeatFlux": {"q_w_m2": 10.0}}}]);
                v
            }),
            false,
            "boundary_unsupported",
        ),
        (
            "inlet_wrong_target",
            Box::new(|| {
                let mut v = base_2d();
                v["boundaries"] = json!([{"id": "in", "name": "Inlet", "target_patch": "east", "kind": {"VelocityInlet": {"velocity": [0.1, 0.0, 0.0]}}}]);
                v
            }),
            false,
            "boundary_target_unsupported",
        ),
        (
            "inlet_wrong_value",
            Box::new(|| {
                let mut v = base_2d();
                v["boundaries"] = json!([{"id": "in", "name": "Inlet", "target_patch": "west", "kind": {"VelocityInlet": {"velocity": [0.2, 0.0, 0.0]}}}]);
                v
            }),
            false,
            "boundary_value_unsupported",
        ),
        (
            "wall_treatment_mismatch",
            Box::new(|| {
                let mut v = base_2d();
                let mut b = inlet_outlet();
                b.as_array_mut().unwrap().push(json!({"id": "w", "name": "Walls", "target_patch": "north_south", "kind": "SlipWall"}));
                v["boundaries"] = b;
                v["wall_treatment"] = json!("NoSlip");
                v
            }),
            false,
            "boundary_wall_mismatch",
        ),
    ];
    assert_eq!(cases.len(), 20, "corpus must contain exactly 20 fixtures");
    for (name, build, expect_valid, expected_code) in cases {
        let value = build();
        let (code, report) = check(&dir, name, &value);
        if expect_valid {
            assert_eq!(code, 0, "{name}: expected valid, got {report}");
            assert_eq!(report["valid"], true, "{name}: {report}");
        } else {
            assert_eq!(code, 2, "{name}: expected exit 2, got {code} {report}");
            assert_eq!(report["valid"], false, "{name}: {report}");
            let codes: Vec<&str> = report["errors"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|e| e["code"].as_str())
                .collect();
            assert!(
                codes.contains(&expected_code),
                "{name}: expected error {expected_code}, got {codes:?}"
            );
        }
    }
    let _ = fs::remove_dir_all(&dir);
}
