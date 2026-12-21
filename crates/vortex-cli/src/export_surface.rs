//! Neutral FSI/CHT surface exchange exporter (`fsi-cht-exchange-v1`).

use std::fs;
use std::path::Path;

use serde::Serialize;

use crate::checks::sha256_hex;
use crate::contract::{atomic_write, compact_json, CliError, EXIT_OK};
use crate::{find_run_dir, read_result_file};

#[derive(Debug, Serialize)]
pub struct ExchangeFields {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pressure_pa: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub traction_pa: Option<Vec<[f64; 3]>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature_k: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heat_flux_w_m2: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub htc_w_m2k: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub t_ref_k: Option<Vec<f64>>,
}

#[derive(Debug, Serialize)]
pub struct ExchangeMetadata {
    pub analysis: String,
    pub surface_area_m2: f64,
    pub total_force_n: [f64; 3],
    pub total_heat_rate_w: f64,
}

#[derive(Debug, Serialize)]
pub struct FsiChtManifest {
    pub schema_version: u32,
    pub contract: String,
    pub units: String,
    pub source_solver: String,
    pub source_run_id: String,
    pub surface_name: String,
    pub dimension: u8,
    pub points: Vec<[f64; 3]>,
    pub faces: Vec<Vec<usize>>,
    pub fields: ExchangeFields,
    pub fields_hash: String,
    pub metadata: ExchangeMetadata,
}

fn check_finite_1d(vals: &[f64], name: &str) -> Result<(), CliError> {
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(CliError::invalid_with(
            "non_finite_field",
            format!("surface field '{name}' contains non-finite values"),
            Some(name),
            None,
        ));
    }
    Ok(())
}

fn check_finite_3d(vals: &[[f64; 3]], name: &str) -> Result<(), CliError> {
    if vals
        .iter()
        .any(|v| !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite())
    {
        return Err(CliError::invalid_with(
            "non_finite_field",
            format!("surface field '{name}' contains non-finite values"),
            Some(name),
            None,
        ));
    }
    Ok(())
}

pub fn cmd_export_surface(
    target: &str,
    surface: &str,
    out_dir: &Path,
    json: bool,
) -> Result<i32, CliError> {
    let run_dir = find_run_dir(target)?;
    let result_path = run_dir.join("result.json");
    if !result_path.exists() {
        return Err(CliError::invalid_with(
            "result_not_found",
            format!("no finished result.json in {}", run_dir.display()),
            Some("run_dir"),
            Some("run the simulation before exporting surfaces".to_string()),
        ));
    }
    let doc = read_result_file(&result_path)?;
    let analysis = doc
        .provenance
        .as_ref()
        .map(|p| p.analysis.clone())
        .unwrap_or_else(|| "lbm".to_string());

    let (dimension, points, faces, fields, metadata) = if run_dir.join("wall_profile.json").exists()
        && analysis == "rans"
    {
        let raw = fs::read_to_string(run_dir.join("wall_profile.json"))
            .map_err(|e| CliError::Other(e.to_string()))?;
        let samples: Vec<vortex_rans::WallSample> =
            serde_json::from_str(&raw).map_err(|e| CliError::Other(e.to_string()))?;
        let filtered: Vec<&vortex_rans::WallSample> = if surface == "all" {
            samples.iter().collect()
        } else {
            let exact: Vec<&vortex_rans::WallSample> =
                samples.iter().filter(|s| s.patch == surface).collect();
            if exact.is_empty() && surface == "wall" {
                samples.iter().collect()
            } else {
                exact
            }
        };
        if filtered.is_empty() {
            return Err(CliError::invalid_with(
                "surface_not_found",
                format!("surface '{surface}' not found in wall_profile.json"),
                Some("surface"),
                Some("pass a valid wall patch name or --surface all".to_string()),
            ));
        }
        let u_ref = doc
            .conventions
            .as_ref()
            .map(|c| c.u_ref_lattice.max(1e-6))
            .unwrap_or(1.0);
        let rho = doc
            .conventions
            .as_ref()
            .map(|c| c.rho_ref.max(1e-6))
            .unwrap_or(1.225);
        let q_inf = 0.5 * rho * u_ref * u_ref;

        let mut pts = Vec::with_capacity(filtered.len());
        let mut fcs = Vec::new();
        let mut p_pa = Vec::with_capacity(filtered.len());
        let mut trac = Vec::with_capacity(filtered.len());
        let mut area_tot = 0.0f64;
        let mut fx_tot = 0.0f64;
        for (i, s) in filtered.iter().enumerate() {
            pts.push([s.x, s.y, 0.0]);
            if i > 0 {
                let dx = s.x - filtered[i - 1].x;
                let dy = s.y - filtered[i - 1].y;
                let ds = (dx * dx + dy * dy).sqrt();
                area_tot += ds;
                fx_tot += s.tau_w * ds;
                fcs.push(vec![i - 1, i]);
            }
            p_pa.push(s.cp * q_inf);
            trac.push([s.tau_w, -s.cp * q_inf, 0.0]);
        }
        (
            2u8,
            pts,
            fcs,
            ExchangeFields {
                pressure_pa: Some(p_pa),
                traction_pa: Some(trac),
                temperature_k: None,
                heat_flux_w_m2: None,
                htc_w_m2k: None,
                t_ref_k: None,
            },
            ExchangeMetadata {
                analysis: "rans".to_string(),
                surface_area_m2: area_tot,
                total_force_n: [fx_tot, 0.0, 0.0],
                total_heat_rate_w: 0.0,
            },
        )
    } else if run_dir.join("cht_surface.json").exists() && analysis == "cht" {
        let raw = fs::read_to_string(run_dir.join("cht_surface.json"))
            .map_err(|e| CliError::Other(e.to_string()))?;
        let v: serde_json::Value =
            serde_json::from_str(&raw).map_err(|e| CliError::Other(e.to_string()))?;
        let pts: Vec<[f64; 3]> = serde_json::from_value(v["points"].clone()).unwrap_or_default();
        if pts.is_empty() {
            return Err(CliError::invalid_with(
                "surface_not_found",
                "cht_surface.json contains no surface points",
                Some("surface"),
                None,
            ));
        }
        let fcs: Vec<Vec<usize>> = serde_json::from_value(v["faces"].clone()).unwrap_or_default();
        let temp: Vec<f64> = serde_json::from_value(v["temperature_k"].clone()).unwrap_or_default();
        let q: Vec<f64> = serde_json::from_value(v["heat_flux_w_m2"].clone()).unwrap_or_default();
        let htc: Vec<f64> = serde_json::from_value(v["htc_w_m2k"].clone()).unwrap_or_default();
        let tref: Vec<f64> = serde_json::from_value(v["t_ref_k"].clone()).unwrap_or_default();
        let dim = v["dimension"].as_u64().unwrap_or(2) as u8;
        let area = v["surface_area_m2"].as_f64().unwrap_or(0.0);
        let q_tot = v["total_heat_rate_w"].as_f64().unwrap_or(0.0);
        (
            dim,
            pts,
            fcs,
            ExchangeFields {
                pressure_pa: None,
                traction_pa: None,
                temperature_k: Some(temp),
                heat_flux_w_m2: Some(q),
                htc_w_m2k: Some(htc),
                t_ref_k: Some(tref),
            },
            ExchangeMetadata {
                analysis: "cht".to_string(),
                surface_area_m2: area,
                total_force_n: [0.0, 0.0, 0.0],
                total_heat_rate_w: q_tot,
            },
        )
    } else if run_dir.join("steady_surface.json").exists() && analysis == "steady" {
        let raw = fs::read_to_string(run_dir.join("steady_surface.json"))
            .map_err(|e| CliError::Other(e.to_string()))?;
        let v: serde_json::Value =
            serde_json::from_str(&raw).map_err(|e| CliError::Other(e.to_string()))?;
        let pts: Vec<[f64; 3]> = serde_json::from_value(v["points"].clone()).unwrap_or_default();
        if pts.is_empty() {
            return Err(CliError::invalid_with(
                "surface_not_found",
                "steady_surface.json contains no surface points",
                Some("surface"),
                None,
            ));
        }
        let fcs: Vec<Vec<usize>> = serde_json::from_value(v["faces"].clone()).unwrap_or_default();
        let p_pa: Vec<f64> = serde_json::from_value(v["pressure_pa"].clone()).unwrap_or_default();
        let trac: Vec<[f64; 3]> =
            serde_json::from_value(v["traction_pa"].clone()).unwrap_or_default();
        let dim = v["dimension"].as_u64().unwrap_or(2) as u8;
        let area = v["surface_area_m2"].as_f64().unwrap_or(0.0);
        let f_tot: [f64; 3] =
            serde_json::from_value(v["total_force_n"].clone()).unwrap_or([0.0, 0.0, 0.0]);
        (
            dim,
            pts,
            fcs,
            ExchangeFields {
                pressure_pa: Some(p_pa),
                traction_pa: Some(trac),
                temperature_k: None,
                heat_flux_w_m2: None,
                htc_w_m2k: None,
                t_ref_k: None,
            },
            ExchangeMetadata {
                analysis: "steady".to_string(),
                surface_area_m2: area,
                total_force_n: f_tot,
                total_heat_rate_w: 0.0,
            },
        )
    } else if run_dir.join("surface_cp.json").exists() {
        let raw = fs::read_to_string(run_dir.join("surface_cp.json"))
            .map_err(|e| CliError::Other(e.to_string()))?;
        let surf: vortex_ir::SurfaceField3D =
            serde_json::from_str(&raw).map_err(|e| CliError::Other(e.to_string()))?;
        if surf.samples.is_empty() {
            return Err(CliError::invalid_with(
                "surface_not_found",
                "surface_cp.json contains no surface samples",
                Some("surface"),
                None,
            ));
        }
        let mut pts = Vec::with_capacity(surf.samples.len());
        let mut p_pa = Vec::with_capacity(surf.samples.len());
        let mut trac = Vec::with_capacity(surf.samples.len());
        for s in &surf.samples {
            pts.push([s.x as f64, s.y as f64, s.z as f64]);
            let p_val = s.pressure as f64;
            p_pa.push(p_val);
            trac.push([
                -p_val * s.nx as f64,
                -p_val * s.ny as f64,
                -p_val * s.nz as f64,
            ]);
        }
        (
            3u8,
            pts,
            Vec::new(),
            ExchangeFields {
                pressure_pa: Some(p_pa),
                traction_pa: Some(trac),
                temperature_k: None,
                heat_flux_w_m2: None,
                htc_w_m2k: None,
                t_ref_k: None,
            },
            ExchangeMetadata {
                analysis: "lbm".to_string(),
                surface_area_m2: surf.samples.len() as f64,
                total_force_n: [
                    (surf.cd * surf.q_inf) as f64,
                    (surf.cl * surf.q_inf) as f64,
                    (surf.cz * surf.q_inf) as f64,
                ],
                total_heat_rate_w: 0.0,
            },
        )
    } else {
        return Err(CliError::invalid_with(
            "surface_not_found",
            format!(
                "no exportable surface data (wall_profile.json, cht_surface.json, steady_surface.json, surface_cp.json) in {}",
                run_dir.display()
            ),
            Some("surface"),
            Some("run a RANS, CHT, Steady, or 3D LBM external flow case first".to_string()),
        ));
    };

    check_finite_3d(&points, "points")?;
    if let Some(v) = &fields.pressure_pa {
        check_finite_1d(v, "pressure_pa")?;
    }
    if let Some(v) = &fields.traction_pa {
        check_finite_3d(v, "traction_pa")?;
    }
    if let Some(v) = &fields.temperature_k {
        check_finite_1d(v, "temperature_k")?;
    }
    if let Some(v) = &fields.heat_flux_w_m2 {
        check_finite_1d(v, "heat_flux_w_m2")?;
    }
    if let Some(v) = &fields.htc_w_m2k {
        check_finite_1d(v, "htc_w_m2k")?;
    }
    if let Some(v) = &fields.t_ref_k {
        check_finite_1d(v, "t_ref_k")?;
    }

    let hash_input = serde_json::json!({
        "points": &points,
        "fields": &fields,
    });
    let canonical = serde_json::to_string(&hash_input)
        .map_err(|e| CliError::Other(format!("failed to hash surface fields: {e}")))?;
    let fields_hash = sha256_hex(canonical.as_bytes());

    let manifest = FsiChtManifest {
        schema_version: 1,
        contract: "fsi-cht-exchange-v1".to_string(),
        units: "SI".to_string(),
        source_solver: "vortex-cfd".to_string(),
        source_run_id: doc.summary.job_id.clone(),
        surface_name: surface.to_string(),
        dimension,
        points,
        faces,
        fields,
        fields_hash: fields_hash.clone(),
        metadata,
    };

    fs::create_dir_all(out_dir)
        .map_err(|e| CliError::Other(format!("failed to create {}: {e}", out_dir.display())))?;
    let manifest_path = out_dir.join("manifest.json");
    let manifest_text = serde_json::to_string_pretty(&manifest)
        .map_err(|e| CliError::Other(format!("failed to serialize manifest.json: {e}")))?;
    atomic_write(&manifest_path, format!("{manifest_text}\n").as_bytes())?;

    let summary = serde_json::json!({
        "schema_version": "2",
        "contract": "fsi-cht-exchange-v1",
        "manifest_path": manifest_path.display().to_string(),
        "source_run_id": doc.summary.job_id,
        "surface_name": surface,
        "points": manifest.points.len(),
        "fields_hash": fields_hash,
    });
    if crate::contract::json_output(json) {
        println!("{}", compact_json(&summary)?);
    } else {
        println!(
            "exported surface '{}' ({} points) to {}",
            surface,
            manifest.points.len(),
            manifest_path.display()
        );
    }
    Ok(EXIT_OK)
}
