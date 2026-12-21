//! One reviewable input: `job.json` wraps a case, run limits and budget, and
//! is diffable and reusable by a human. Legacy case JSON files are accepted
//! anywhere a job is accepted.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use vortex_ir::{
    BoundaryKind, CaseDocument, CheckOverrides, Dimension, GeometryKind, MeshFormat, SolverBackend,
};
use vortex_lbm::RunBackend;
use vortex_lbm::RunBudget;

use crate::contract::{AcceptanceCriterion, AssumptionRecord, CliError, ConfirmationNeeded};

pub const JOB_SCHEMA_VERSION: &str = "1";

/// Either a path to a case JSON (relative to the job file) or an inline case.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CaseRef {
    Path(String),
    Inline(Box<CaseDocument>),
}

/// Budget overrides carried by a job file.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobBudget {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_duty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_target_ms: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_threads: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_memory_fraction: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_memory_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unthrottled: Option<bool>,
}

impl JobBudget {
    pub fn from_run_budget(budget: &RunBudget) -> Self {
        Self {
            profile: Some(budget.profile.label().to_string()),
            backend: Some(budget.backend.label().to_string()),
            gpu_duty: Some(budget.duty()),
            batch_target_ms: Some(budget.batch_target_ms()),
            max_threads: if budget.max_threads > 0 {
                Some(budget.max_threads)
            } else {
                None
            },
            max_memory_fraction: Some(budget.max_memory_fraction),
            max_memory_bytes: budget.max_memory_bytes,
            unthrottled: Some(budget.unthrottled),
        }
    }
}

/// A single reviewable job description.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobDocument {
    pub schema_version: String,
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub case: CaseRef,
    /// "lbm" (default) or "thermal" (2D thermal solver entry point).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analysis: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_from: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<JobBudget>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deliverables: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checks: Option<CheckOverrides>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub acceptance_criteria: Vec<AcceptanceCriterion>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub allow_outside_envelope: bool,
}

/// Loaded input, resolved into a case plus effective run metadata.
#[derive(Debug, Clone)]
pub struct Input {
    pub input_path: PathBuf,
    pub kind: String,
    pub job_id: Option<String>,
    pub case: CaseDocument,
    pub analysis: String,
    pub steps: Option<u32>,
    pub timeout_secs: Option<u64>,
    pub avg_from: Option<u32>,
    pub job_budget: Option<JobBudget>,
    pub objective: Option<String>,
    pub deliverables: Vec<String>,
    pub checks: Option<CheckOverrides>,
    pub acceptance_criteria: Vec<AcceptanceCriterion>,
    pub allow_outside_envelope: bool,
}

fn extract_field(message: &str) -> Option<String> {
    // serde messages like: unknown field `foo`, expected one of ...
    let marker = "unknown field `";
    if let Some(rest) = message.split(marker).nth(1) {
        if let Some(field) = rest.split('`').next() {
            if !field.is_empty() {
                return Some(field.to_string());
            }
        }
    }
    None
}

fn parse_json<T: for<'de> Deserialize<'de>>(raw: &str, what: &str) -> Result<T, CliError> {
    serde_json::from_str(raw).map_err(|e| {
        let message = e.to_string();
        let field = extract_field(&message);
        CliError::invalid_with(
            "parse_error",
            format!("failed to parse {what}: {message}"),
            field.as_deref(),
            Some("compare against schema/job-v1.schema.json".to_string()),
        )
    })
}

fn load_case_file(path: &Path) -> Result<CaseDocument, CliError> {
    let raw = fs::read_to_string(path).map_err(|e| {
        CliError::invalid_with(
            "unreadable_input",
            format!("failed to read {}: {e}", path.display()),
            Some("case"),
            Some("check the path and permissions".to_string()),
        )
    })?;
    parse_json::<CaseDocument>(&raw, &format!("case {}", path.display()))
}

/// Resolve a path from a job file: relative paths are relative to the job
/// file's directory.
fn resolve_relative(base_dir: &Path, candidate: &str) -> PathBuf {
    let path = Path::new(candidate);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        base_dir.join(path)
    }
}

/// Load a job.json or a legacy case.json. Detection is by content: an object
/// with `schema_version` and `case` keys is a job document.
pub fn load_input(path: &Path) -> Result<Input, CliError> {
    let raw = fs::read_to_string(path).map_err(|e| {
        CliError::invalid_with(
            "unreadable_input",
            format!("failed to read {}: {e}", path.display()),
            None,
            Some("pass a readable job.json or case.json".to_string()),
        )
    })?;
    let value: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
        CliError::invalid_with(
            "parse_error",
            format!("failed to parse {}: {e}", path.display()),
            None,
            Some("input must be valid JSON".to_string()),
        )
    })?;
    let base_dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    let is_job = value
        .as_object()
        .map(|obj| obj.contains_key("schema_version") && obj.contains_key("case"))
        .unwrap_or(false);

    if is_job {
        let job: JobDocument = parse_json(&raw, &format!("job {}", path.display()))?;
        if job.schema_version != JOB_SCHEMA_VERSION {
            return Err(CliError::invalid_with(
                "unsupported_schema",
                format!(
                    "unsupported schema_version '{}' (supported: {})",
                    job.schema_version, JOB_SCHEMA_VERSION
                ),
                Some("schema_version"),
                Some("set schema_version to \"1\"".to_string()),
            ));
        }
        let case = match &job.case {
            CaseRef::Inline(case) => (**case).clone(),
            CaseRef::Path(rel) => {
                let resolved = resolve_relative(base_dir, rel);
                load_case_file(&resolved).map_err(|e| match e {
                    CliError::Invalid {
                        code,
                        message,
                        hint,
                        ..
                    } => CliError::invalid_with(&code, message, Some("case"), hint),
                    other => other,
                })?
            }
        };
        let analysis = job
            .analysis
            .clone()
            .unwrap_or_else(|| "lbm".to_string())
            .to_ascii_lowercase();
        let objective = job.objective.clone().or_else(|| case.objective.clone());
        let deliverables = if job.deliverables.is_empty() {
            case.deliverables.clone()
        } else {
            job.deliverables.clone()
        };
        let checks = job.checks.clone().or_else(|| case.checks.clone());
        let allow_outside_envelope = job.allow_outside_envelope || case.allow_outside_envelope;
        Ok(Input {
            input_path: path.to_path_buf(),
            kind: "job".to_string(),
            job_id: Some(job.id.clone()),
            case,
            analysis,
            steps: job.steps,
            timeout_secs: job.timeout_secs,
            avg_from: job.avg_from,
            job_budget: job.budget.clone(),
            objective,
            deliverables,
            checks,
            acceptance_criteria: job.acceptance_criteria,
            allow_outside_envelope,
        })
    } else {
        let case: CaseDocument = parse_json(&raw, &format!("case {}", path.display()))?;
        let objective = case.objective.clone();
        let deliverables = case.deliverables.clone();
        let checks = case.checks.clone();
        let allow_outside_envelope = case.allow_outside_envelope;
        Ok(Input {
            input_path: path.to_path_buf(),
            kind: "case".to_string(),
            job_id: None,
            case,
            analysis: "lbm".to_string(),
            steps: None,
            timeout_secs: None,
            avg_from: None,
            job_budget: None,
            objective,
            deliverables,
            checks,
            acceptance_criteria: Vec::new(),
            allow_outside_envelope,
        })
    }
}

/// Apply job-file budget overrides to a budget already resolved from
/// defaults, `vortex.toml` and environment.
pub fn apply_job_budget(budget: &mut RunBudget, overrides: &JobBudget) -> Result<(), CliError> {
    if let Some(profile) = &overrides.profile {
        budget.profile = vortex_lbm::RunProfile::parse(profile).ok_or_else(|| {
            CliError::invalid_with(
                "invalid_budget",
                format!("invalid profile '{profile}'"),
                Some("budget.profile"),
                Some("use polite or workstation".to_string()),
            )
        })?;
    }
    if let Some(backend) = &overrides.backend {
        budget.backend = RunBackend::parse(backend).ok_or_else(|| {
            CliError::invalid_with(
                "invalid_budget",
                format!("invalid backend '{backend}'"),
                Some("budget.backend"),
                Some("use auto, cpu, gpu or low-power".to_string()),
            )
        })?;
    }
    if let Some(duty) = overrides.gpu_duty {
        if !(0.05..=1.0).contains(&duty) {
            return Err(CliError::invalid_with(
                "invalid_budget",
                format!("gpu_duty {duty} out of range [0.05, 1.0]"),
                Some("budget.gpu_duty"),
                Some("use a value between 0.05 and 1.0".to_string()),
            ));
        }
        budget.gpu_duty = duty;
    }
    if let Some(ms) = overrides.batch_target_ms {
        if ms == 0 || ms > 1000 {
            return Err(CliError::invalid_with(
                "invalid_budget",
                format!("batch_target_ms {ms} out of range [1, 1000]"),
                Some("budget.batch_target_ms"),
                None,
            ));
        }
        budget.batch_target_ms = ms;
    }
    if let Some(threads) = overrides.max_threads {
        if threads == 0 {
            return Err(CliError::invalid_with(
                "invalid_budget",
                "max_threads must be at least 1",
                Some("budget.max_threads"),
                Some("omit it to use physical cores minus one".to_string()),
            ));
        }
        budget.max_threads = threads;
    }
    if let Some(fraction) = overrides.max_memory_fraction {
        if !(0.05..=1.0).contains(&fraction) {
            return Err(CliError::invalid_with(
                "invalid_budget",
                format!("max_memory_fraction {fraction} out of range [0.05, 1.0]"),
                Some("budget.max_memory_fraction"),
                None,
            ));
        }
        budget.max_memory_fraction = fraction;
        budget.max_memory_bytes = None;
    }
    if let Some(bytes) = overrides.max_memory_bytes {
        budget.max_memory_bytes = Some(bytes);
    }
    if let Some(unthrottled) = overrides.unthrottled {
        budget.unthrottled = unthrottled;
    }
    Ok(())
}

/// Structured validation issue.
#[derive(Debug, Clone, Serialize)]
pub struct ValidationIssue {
    pub code: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ValidationReport {
    pub valid: bool,
    pub errors: Vec<ValidationIssue>,
    pub warnings: Vec<ValidationIssue>,
}

fn issue(
    code: &str,
    message: impl Into<String>,
    field: Option<&str>,
    hint: Option<&str>,
) -> ValidationIssue {
    ValidationIssue {
        code: code.to_string(),
        message: message.into(),
        field: field.map(str::to_string),
        hint: hint.map(str::to_string),
    }
}

fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

fn approx_vec3(v: [f64; 3], expected: [f64; 3]) -> bool {
    approx(v[0], expected[0]) && approx(v[1], expected[1]) && approx(v[2], expected[2])
}

fn finite_vec3(v: [f64; 3]) -> bool {
    v.iter().all(|x| x.is_finite())
}

/// Resolve a declared boundary set to what the solvers actually implement.
/// Unsupported kinds, targets, or values are errors: the solver never silently
/// substitutes a different boundary condition.
fn validate_boundaries(input: &Input, errors: &mut Vec<ValidationIssue>) {
    let case = &input.case;
    let dim = case.dimension;
    let is_rans = input.analysis == "rans" || case.backend == SolverBackend::RansFvm;
    if is_rans {
        for (i, bc) in case.boundaries.iter().enumerate() {
            if matches!(bc.kind, BoundaryKind::HeatFlux { .. }) {
                errors.push(issue(
                    "boundary_unsupported",
                    "HeatFlux boundaries are not supported by steady incompressible RANS",
                    Some(&format!("case.boundaries[{i}].kind")),
                    Some("use NoSlipWall, SlipWall, VelocityInlet, PressureOutlet, or Farfield"),
                ));
            }
        }
        return;
    }
    let compressible =
        case.backend == SolverBackend::CompressibleFvm && input.analysis != "thermal";
    let has_moving = case
        .boundaries
        .iter()
        .any(|b| matches!(b.kind, BoundaryKind::MovingWall { .. }));
    let u_ref = if compressible {
        case.fluid.mach
    } else {
        case.fluid.u_inflow
    };
    let mut moving_count = 0usize;
    for (i, bc) in case.boundaries.iter().enumerate() {
        let field = format!("case.boundaries[{i}]");
        let target = bc.target_patch.as_str();
        match &bc.kind {
            BoundaryKind::VelocityInlet { velocity } => {
                if target != "west" {
                    errors.push(issue(
                        "boundary_target_unsupported",
                        format!("velocity inlet on '{}' is not mapped by the solver", target),
                        Some(&format!("{field}.target_patch")),
                        Some("the solver applies the velocity inlet on \"west\"; set target_patch to \"west\""),
                    ));
                }
                if !approx_vec3(*velocity, [u_ref, 0.0, 0.0]) {
                    let source = if compressible {
                        "case.fluid.mach"
                    } else {
                        "case.fluid.u_inflow"
                    };
                    errors.push(issue(
                        "boundary_value_unsupported",
                        format!(
                            "declared inlet velocity {:?} differs from the solver value [{:.4}, 0, 0] from {}",
                            velocity, u_ref, source
                        ),
                        Some(&format!("{field}.kind")),
                        Some(&format!("set {} to the intended velocity and use [u, 0, 0] in the boundary", source)),
                    ));
                }
            }
            BoundaryKind::PressureOutlet { p_gauge } => {
                if target != "east" {
                    errors.push(issue(
                        "boundary_target_unsupported",
                        format!("pressure outlet on '{}' is not mapped by the solver", target),
                        Some(&format!("{field}.target_patch")),
                        Some("the solver applies the pressure outlet on \"east\"; set target_patch to \"east\""),
                    ));
                }
                if !approx(*p_gauge, 0.0) {
                    errors.push(issue(
                        "boundary_value_unsupported",
                        format!("declared gauge pressure {p_gauge} is not supported; the solver fixes zero gauge pressure"),
                        Some(&format!("{field}.kind")),
                        Some("set p_gauge to 0.0"),
                    ));
                }
            }
            BoundaryKind::MovingWall { velocity } => {
                moving_count += 1;
                if compressible {
                    errors.push(issue(
                        "boundary_unsupported",
                        "moving walls are not implemented by the compressible FVM solver",
                        Some(&format!("{field}.kind")),
                        Some("remove the MovingWall boundary or use the LBM solver"),
                    ));
                    continue;
                }
                let expected_target = match dim {
                    Dimension::D2 => "north",
                    Dimension::D3 => "top",
                };
                if target != expected_target {
                    errors.push(issue(
                        "boundary_target_unsupported",
                        format!(
                            "moving wall on '{}' is not mapped; the lid is {}",
                            target, expected_target
                        ),
                        Some(&format!("{field}.target_patch")),
                        Some(&format!("set target_patch to \"{}\"", expected_target)),
                    ));
                }
                if !approx_vec3(*velocity, [u_ref, 0.0, 0.0]) {
                    errors.push(issue(
                        "boundary_value_unsupported",
                        format!(
                            "declared moving wall velocity {:?} differs from case.fluid.u_inflow [{:.4}, 0, 0]",
                            velocity, u_ref
                        ),
                        Some(&format!("{field}.kind")),
                        Some("set case.fluid.u_inflow to the lid speed and use [u, 0, 0]"),
                    ));
                }
            }
            BoundaryKind::NoSlipWall | BoundaryKind::SlipWall => {
                let is_slip = matches!(bc.kind, BoundaryKind::SlipWall);
                let geometry_target = target.starts_with("geo-") || target.starts_with("geometry");
                if geometry_target {
                    if is_slip {
                        errors.push(issue(
                            "boundary_unsupported",
                            "SlipWall on a geometry target is not implemented; solid obstacles use no-slip",
                            Some(&format!("{field}.kind")),
                            Some("use NoSlipWall on geometry targets"),
                        ));
                    }
                    continue;
                }
                if has_moving {
                    // Lid cavity: all non-lid walls are no-slip bounce-back.
                    if is_slip {
                        errors.push(issue(
                            "boundary_unsupported",
                            "SlipWall is not implemented inside a lid-cavity case",
                            Some(&format!("{field}.kind")),
                            Some("use NoSlipWall for the cavity walls"),
                        ));
                    }
                    continue;
                }
                let wall_slip = case.wall_treatment == vortex_ir::WallTreatment::FreeSlip;
                if is_slip != wall_slip {
                    let declared = if is_slip { "SlipWall" } else { "NoSlipWall" };
                    let applied = if wall_slip { "FreeSlip" } else { "NoSlip" };
                    errors.push(issue(
                        "boundary_wall_mismatch",
                        format!(
                            "{} declares {declared} on '{}' but case.wall_treatment is {applied}",
                            field, target
                        ),
                        Some(&format!("{field}.kind")),
                        Some("set case.wall_treatment and the boundary kind to the same wall condition"),
                    ));
                }
            }
            BoundaryKind::HeatFlux { .. } => {
                errors.push(issue(
                    "boundary_unsupported",
                    "HeatFlux boundaries are not mapped by the solver",
                    Some(&format!("{field}.kind")),
                    Some("use case.thermal.wall_temp and case.thermal.wall_bc for wall thermal conditions"),
                ));
            }
            BoundaryKind::Symmetry => {
                errors.push(issue(
                    "boundary_unsupported",
                    "Symmetry boundaries are not mapped by the solver",
                    Some(&format!("{field}.kind")),
                    Some("use SlipWall, or case.quarter_symmetry for a 3D quarter domain"),
                ));
            }
            BoundaryKind::Farfield { .. } => {
                errors.push(issue(
                    "boundary_unsupported",
                    "Farfield boundaries are supported only by the RANS solver",
                    Some(&format!("{field}.kind")),
                    Some("use PressureOutlet or VelocityInlet for LBM/compressible cases"),
                ));
            }
        }
    }
    if moving_count > 1 {
        errors.push(issue(
            "boundary_unsupported",
            format!("{moving_count} moving walls declared; only one lid is implemented"),
            Some("case.boundaries"),
            Some("keep a single MovingWall boundary"),
        ));
    }
}

/// Human-readable mapping of the declared boundaries recorded in conventions.
pub fn boundary_mapping_summary(case: &CaseDocument) -> String {
    if case.boundaries.is_empty() {
        return "none declared (solver defaults apply)".to_string();
    }
    let mut parts = Vec::new();
    for bc in &case.boundaries {
        let detail = match &bc.kind {
            BoundaryKind::VelocityInlet { velocity } => {
                format!("inlet(u={:.4})", velocity[0])
            }
            BoundaryKind::PressureOutlet { p_gauge } => {
                format!("pressure_outlet(p={:.4})", p_gauge)
            }
            BoundaryKind::NoSlipWall => "no_slip".to_string(),
            BoundaryKind::SlipWall => "slip".to_string(),
            BoundaryKind::Symmetry => "symmetry".to_string(),
            BoundaryKind::MovingWall { velocity } => {
                format!("moving_wall(u={:.4})", velocity[0])
            }
            BoundaryKind::HeatFlux { q_w_m2 } => format!("heat_flux(q={:.4})", q_w_m2),
            BoundaryKind::Farfield { velocity, p_gauge } => {
                format!("farfield(u={:.4},p={:.4})", velocity[0], p_gauge)
            }
        };
        parts.push(format!("{}={}", bc.target_patch, detail));
    }
    parts.join(", ")
}

fn validate_geometry(input: &Input, errors: &mut Vec<ValidationIssue>) {
    let case = &input.case;
    let dim = case.dimension;
    let compressible =
        case.backend == SolverBackend::CompressibleFvm && input.analysis != "thermal";
    let is_rans = input.analysis == "rans" || case.backend == SolverBackend::RansFvm;
    let is_3d_solver = dim == Dimension::D3;
    let base_dir = input
        .input_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    for (i, ent) in case.geometry.iter().enumerate() {
        if !ent.visible {
            continue;
        }
        let field = format!("case.geometry[{i}]");
        match &ent.kind {
            GeometryKind::Sphere { center, radius } => {
                if !is_3d_solver {
                    errors.push(issue(
                        "unsupported_geometry_kind",
                        "Sphere geometry is not supported in 2D",
                        Some(&format!("{field}.kind")),
                        Some("use Circle in 2D or switch the case to 3D"),
                    ));
                }
                if !(center.x.is_finite() && center.y.is_finite() && center.z.is_finite())
                    || !radius.is_finite()
                    || *radius <= 0.0
                {
                    errors.push(issue(
                        "invalid_geometry",
                        "Sphere needs finite center coordinates and a positive radius",
                        Some(&format!("{field}.kind")),
                        None,
                    ));
                }
            }
            GeometryKind::Box3D { min, max } => {
                if !is_3d_solver {
                    errors.push(issue(
                        "unsupported_geometry_kind",
                        "Box3D geometry is not supported in 2D",
                        Some(&format!("{field}.kind")),
                        None,
                    ));
                }
                if !finite_vec3([min.x, min.y, min.z])
                    || !finite_vec3([max.x, max.y, max.z])
                    || min.x >= max.x
                    || min.y >= max.y
                    || min.z >= max.z
                {
                    errors.push(issue(
                        "invalid_geometry",
                        "Box3D needs finite min and max corners with min below max on every axis",
                        Some(&format!("{field}.kind")),
                        None,
                    ));
                }
            }
            GeometryKind::Circle { center, radius } => {
                if is_3d_solver {
                    errors.push(issue(
                        "unsupported_geometry_kind",
                        "Circle geometry is not supported by the 3D solver",
                        Some(&format!("{field}.kind")),
                        Some("use Sphere or Box3D in 3D"),
                    ));
                }
                if !center.x.is_finite()
                    || !center.y.is_finite()
                    || !radius.is_finite()
                    || *radius <= 0.0
                {
                    errors.push(issue(
                        "invalid_geometry",
                        "Circle needs a finite center and a positive radius",
                        Some(&format!("{field}.kind")),
                        None,
                    ));
                }
            }
            GeometryKind::Rectangle {
                origin,
                width,
                height,
            } => {
                if is_3d_solver {
                    errors.push(issue(
                        "unsupported_geometry_kind",
                        "Rectangle geometry is not supported by the 3D solver",
                        Some(&format!("{field}.kind")),
                        None,
                    ));
                }
                if !origin.x.is_finite()
                    || !origin.y.is_finite()
                    || !width.is_finite()
                    || !height.is_finite()
                    || *width <= 0.0
                    || *height <= 0.0
                {
                    errors.push(issue(
                        "invalid_geometry",
                        "Rectangle needs finite origin and positive width and height",
                        Some(&format!("{field}.kind")),
                        None,
                    ));
                }
            }
            GeometryKind::Polygon { points } => {
                if is_3d_solver {
                    errors.push(issue(
                        "unsupported_geometry_kind",
                        "Polygon geometry is not supported by the 3D solver",
                        Some(&format!("{field}.kind")),
                        None,
                    ));
                }
                if points.len() < 3 || points.iter().any(|p| !p.x.is_finite() || !p.y.is_finite()) {
                    errors.push(issue(
                        "invalid_geometry",
                        "Polygon needs at least 3 finite points",
                        Some(&format!("{field}.kind")),
                        None,
                    ));
                }
            }
            GeometryKind::NacaAirfoil {
                digits,
                chord,
                aoa_deg,
                center,
            } => {
                if is_3d_solver {
                    errors.push(issue(
                        "unsupported_geometry_kind",
                        "NacaAirfoil geometry is not supported by the 3D solver",
                        Some(&format!("{field}.kind")),
                        None,
                    ));
                }
                if !(digits.len() == 4 && digits.chars().all(|c| c.is_ascii_digit()))
                    || !chord.is_finite()
                    || *chord <= 0.0
                    || !aoa_deg.is_finite()
                    || !center.x.is_finite()
                    || !center.y.is_finite()
                {
                    errors.push(issue(
                        "invalid_geometry",
                        "NacaAirfoil needs 4 digits, positive chord, finite angle and center",
                        Some(&format!("{field}.kind")),
                        None,
                    ));
                }
            }
            GeometryKind::MeshFile {
                path,
                format,
                scale,
                rotate_z_to_x: _,
                offset,
                invert_mask: _,
            } => {
                if is_rans {
                    if is_3d_solver {
                        errors.push(issue(
                            "invalid_rans_config",
                            "vortex-rans currently supports 2D meshes only",
                            Some(&format!("{field}.kind")),
                            Some("provide a 2D .msh or .su2 mesh with Dimension::D2"),
                        ));
                        continue;
                    }
                    if !matches!(format, MeshFormat::Msh | MeshFormat::Su2) {
                        errors.push(issue(
                            "unsupported_geometry_format",
                            format!("RANS requires Msh or Su2 mesh format, got {:?}", format),
                            Some(&format!("{field}.kind.format")),
                            Some("use MeshFormat::Msh or MeshFormat::Su2"),
                        ));
                        continue;
                    }
                    match vortex_rans::RansSolver2D::load_mesh_from_case(case, Some(base_dir)) {
                        Err(e) => {
                            errors.push(issue(
                                "invalid_mesh",
                                e,
                                Some(&format!("{field}.kind.path")),
                                Some("check the mesh path and ensure all boundary edges belong to named physical groups"),
                            ));
                        }
                        Ok(mut mesh) => {
                            if let Err(e) =
                                vortex_rans::RansSolver2D::config_from_case(case, 100, 1e-3)
                            {
                                errors.push(issue(
                                    "invalid_rans_config",
                                    e,
                                    Some("case.rans"),
                                    Some("check turbulence_model, convection_scheme, rho, and mu"),
                                ));
                            }
                            if let Err(e) =
                                vortex_rans::RansSolver2D::bind_bcs(&mut mesh, &case.boundaries)
                            {
                                errors.push(issue(
                                    "unmapped_patch",
                                    e,
                                    Some("case.boundaries"),
                                    Some("map every mesh physical group to a unique BoundaryCondition"),
                                ));
                            }
                        }
                    }
                    continue;
                }
                if !is_3d_solver {
                    errors.push(issue(
                        "unsupported_geometry_kind",
                        "mesh files are not implemented in 2D",
                        Some(&format!("{field}.kind")),
                        Some("use Circle, Rectangle, Polygon, or NacaAirfoil in 2D"),
                    ));
                    continue;
                }
                if *format != MeshFormat::Stl {
                    errors.push(issue(
                        "unsupported_geometry_format",
                        format!(
                            "mesh format {:?} is not supported; only STL is implemented",
                            format
                        ),
                        Some(&format!("{field}.kind.format")),
                        Some("export the geometry as STL (binary or ASCII)"),
                    ));
                    continue;
                }
                if let Some(scale) = scale {
                    if !scale.is_finite() || *scale <= 0.0 {
                        errors.push(issue(
                            "invalid_geometry",
                            "mesh scale must be finite and positive",
                            Some(&format!("{field}.kind.scale")),
                            None,
                        ));
                    }
                }
                if let Some(offset) = offset {
                    if !finite_vec3(*offset) {
                        errors.push(issue(
                            "invalid_geometry",
                            "mesh offset must be finite",
                            Some(&format!("{field}.kind.offset")),
                            None,
                        ));
                    }
                }
                // The solver reads the mesh path relative to the process
                // working directory. Validate exactly that path so a missing
                // or unreadable STL cannot be silently ignored.
                let process_path = Path::new(path);
                if !process_path.exists() {
                    let relative = base_dir.join(path);
                    if relative.exists() {
                        errors.push(issue(
                            "mesh_path_relative_to_input",
                            format!(
                                "mesh '{}' exists relative to the input file but the solver reads paths from the working directory",
                                path
                            ),
                            Some(&format!("{field}.kind.path")),
                            Some("use an absolute path or run from the directory containing the mesh path"),
                        ));
                    } else {
                        errors.push(issue(
                            "missing_mesh",
                            format!("mesh file '{}' not found from the working directory", path),
                            Some(&format!("{field}.kind.path")),
                            Some("use an absolute path or run from the directory containing the mesh"),
                        ));
                    }
                    continue;
                }
                match fs::read(process_path) {
                    Err(e) => errors.push(issue(
                        "unreadable_mesh",
                        format!("failed to read mesh '{}': {e}", path),
                        Some(&format!("{field}.kind.path")),
                        Some("check file permissions and path"),
                    )),
                    Ok(bytes) => match vortex_geom::analyze_stl(path, &bytes) {
                        Err(e) => errors.push(issue(
                            "invalid_mesh",
                            format!("failed to parse STL '{}': {e}", path),
                            Some(&format!("{field}.kind.path")),
                            Some("export a valid binary or ASCII STL with at least one triangle"),
                        )),
                        Ok(q) if !q.watertight => {
                            let mut reasons = Vec::new();
                            if q.boundary_edges > 0 {
                                reasons.push(format!("{} open boundary edges", q.boundary_edges));
                            }
                            if q.non_manifold_edges > 0 {
                                reasons
                                    .push(format!("{} non-manifold edges", q.non_manifold_edges));
                            }
                            if q.orientation_mismatch_edges > 0 {
                                reasons.push(format!(
                                    "{} edges with inconsistent face orientation",
                                    q.orientation_mismatch_edges
                                ));
                            }
                            if q.degenerate_triangles > 0 {
                                reasons.push(format!(
                                    "{} degenerate triangles",
                                    q.degenerate_triangles
                                ));
                            }
                            if q.duplicate_faces > 0 {
                                reasons.push(format!("{} duplicate faces", q.duplicate_faces));
                            }
                            if reasons.is_empty() {
                                reasons.push("mesh is not a closed oriented manifold".to_string());
                            }
                            errors.push(issue(
                                "mesh_not_watertight",
                                format!("STL '{}' is not watertight: {}", path, reasons.join(", ")),
                                Some(&format!("{field}.kind.path")),
                                Some("export a closed, consistently oriented manifold surface; check holes, duplicate faces and degenerate triangles"),
                            ));
                        }
                        Ok(q) if !q.outward => {
                            errors.push(issue(
                                "mesh_inverted_orientation",
                                format!(
                                    "STL '{}' has inward-facing normals (signed volume {:.6e})",
                                    path, q.signed_volume
                                ),
                                Some(&format!("{field}.kind.path")),
                                Some("reverse the triangle winding so normals point outward"),
                            ));
                        }
                        Ok(_) => {}
                    },
                }
            }
        }
    }
    if compressible && case.geometry.is_empty() {
        // Root-finding and external flow cases still work without a body;
        // no error here, just noting the branch is intentional.
    }
}

fn validate_thermal_and_options(input: &Input, errors: &mut Vec<ValidationIssue>) {
    let case = &input.case;
    let dim = case.dimension;
    let compressible =
        case.backend == SolverBackend::CompressibleFvm && input.analysis != "thermal";
    if dim == Dimension::D2 {
        if case.trt {
            errors.push(issue(
                "trt_requires_3d",
                "case.trt is implemented only by the 3D LBM solver",
                Some("case.trt"),
                Some("set trt to false or use a 3D case"),
            ));
        }
        if case.quarter_symmetry {
            errors.push(issue(
                "quarter_symmetry_requires_3d",
                "case.quarter_symmetry is implemented only by the 3D LBM solver",
                Some("case.quarter_symmetry"),
                Some("set quarter_symmetry to false or use a 3D case"),
            ));
        }
    }
    if compressible {
        for (flag, name) in [
            (case.trt, "trt"),
            (case.quarter_symmetry, "quarter_symmetry"),
            (case.internal_flow, "internal_flow"),
        ] {
            if flag {
                errors.push(issue(
                    "option_unsupported_for_solver",
                    format!("case.{name} is not implemented by the compressible FVM solver"),
                    Some(&format!("case.{name}")),
                    Some("remove the option or use the LBM solver"),
                ));
            }
        }
    }
    if let Some(t) = &case.thermal {
        if compressible {
            errors.push(issue(
                "thermal_unsupported_backend",
                "case.thermal is not implemented by the compressible FVM solver",
                Some("case.thermal"),
                Some("remove the thermal block or use the LBM solver"),
            ));
        }
        if input.analysis == "lbm" && dim == Dimension::D2 {
            errors.push(issue(
                "thermal_requires_thermal_analysis",
                "a 2D case with case.thermal requires analysis \"thermal\"",
                Some("analysis"),
                Some("set analysis to \"thermal\""),
            ));
        }
        let nx = if dim == Dimension::D2 {
            case.grid.nx.max(32) as f64
        } else {
            case.grid.nx.max(16) as f64
        };
        let ny = if dim == Dimension::D2 {
            case.grid.ny.max(32) as f64
        } else {
            case.grid.ny.max(16) as f64
        };
        let nz = if dim == Dimension::D3 {
            case.grid.nz.max(16) as f64
        } else {
            1.0
        };
        let dx = case.grid.lx / nx;
        let dy = case.grid.ly / ny;
        let dz = if dim == Dimension::D3 {
            case.grid.lz / nz
        } else {
            dx
        };
        let cubic = approx(dx, dy) && (dim != Dimension::D3 || approx(dx, dz));
        if !cubic {
            errors.push(issue(
                "thermal_requires_cubic_cells",
                format!(
                    "thermal physics requires cubic cells, got dx={dx:.6}, dy={dy:.6}, dz={dz:.6}"
                ),
                Some("case.thermal"),
                Some("adjust grid spacing or domain lengths so dx, dy and dz match"),
            ));
        }
        if !(t.prandtl.is_finite() && t.prandtl > 0.0) {
            errors.push(issue(
                "invalid_thermal_params",
                "thermal.prandtl must be finite and positive",
                Some("case.thermal.prandtl"),
                None,
            ));
        }
        if !(t.delta_t_ref.is_finite() && t.delta_t_ref > 0.0) {
            errors.push(issue(
                "invalid_thermal_params",
                "thermal.delta_t_ref must be finite and positive",
                Some("case.thermal.delta_t_ref"),
                None,
            ));
        }
        if !(t.u_phys.is_finite() && t.u_phys > 0.0) {
            errors.push(issue(
                "invalid_thermal_params",
                "thermal.u_phys must be finite and positive",
                Some("case.thermal.u_phys"),
                None,
            ));
        }
        if !finite_vec3(t.gravity) || !t.beta.is_finite() {
            errors.push(issue(
                "invalid_thermal_params",
                "thermal.gravity and thermal.beta must be finite",
                Some("case.thermal"),
                None,
            ));
        }
        if let Some(bc) = &t.wall_bc {
            if bc != "fixed" && bc != "adiabatic" {
                errors.push(issue(
                    "invalid_thermal_params",
                    format!("thermal.wall_bc '{bc}' is not supported"),
                    Some("case.thermal.wall_bc"),
                    Some("use \"fixed\" or \"adiabatic\""),
                ));
            }
        }
    }
    if !(case.fluid.reynolds.is_finite() && case.fluid.reynolds > 0.0) {
        errors.push(issue(
            "invalid_fluid_params",
            "fluid.reynolds must be finite and positive",
            Some("case.fluid.reynolds"),
            None,
        ));
    }
    if !(case.fluid.u_inflow.is_finite() && case.fluid.u_inflow > 0.0) {
        errors.push(issue(
            "invalid_fluid_params",
            "fluid.u_inflow must be finite and positive",
            Some("case.fluid.u_inflow"),
            None,
        ));
    }
    if !(case.fluid.mach.is_finite() && case.fluid.mach > 0.0) {
        errors.push(issue(
            "invalid_fluid_params",
            "fluid.mach must be finite and positive",
            Some("case.fluid.mach"),
            None,
        ));
    }
    if !(case.fluid.gamma.is_finite() && case.fluid.gamma > 1.0) {
        errors.push(issue(
            "invalid_fluid_params",
            "fluid.gamma must be finite and greater than 1",
            Some("case.fluid.gamma"),
            None,
        ));
    }
}

/// Validate schema and references without allocating solver buffers.
pub fn validate_input(input: &Input) -> ValidationReport {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    let case = &input.case;

    if case.id.trim().is_empty() {
        errors.push(issue(
            "missing_id",
            "case id is empty",
            Some("case.id"),
            Some("set a non-empty id"),
        ));
    }
    if !matches!(
        input.analysis.as_str(),
        "lbm" | "thermal" | "rans" | "steady" | "cht" | "fsi_export"
    ) {
        errors.push(issue(
            "unsupported_analysis",
            format!("unsupported analysis '{}'", input.analysis),
            Some("analysis"),
            Some("use \"lbm\", \"thermal\", \"rans\", \"steady\", \"cht\" or \"fsi_export\""),
        ));
    }
    if input.analysis == "rans" && case.dimension == Dimension::D3 {
        errors.push(issue(
            "invalid_rans_config",
            "analysis \"rans\" currently supports 2D cases only",
            Some("case.dimension"),
            Some("set dimension to D2 for 2D body-fitted RANS"),
        ));
    }
    if input.analysis == "fsi_export" {
        errors.push(issue(
            "fsi_export_unavailable",
            "FSI export is declared at the contract boundary but not executable in vortex-cli v3.0.0-alpha.1",
            Some("analysis"),
            Some("required inputs: surface mesh plus SI node fields u,v,w,p,cp; outputs: surface load mapping, force/moment balance; use scripts/map_fsi_to_crucible.py"),
        ));
    }
    if input.analysis == "thermal" && case.dimension == Dimension::D3 {
        errors.push(issue(
            "thermal_requires_2d",
            "analysis \"thermal\" supports 2D cases only",
            Some("analysis"),
            Some("for 3D thermal use analysis \"lbm\" with case.thermal"),
        ));
    }
    if !matches!(
        case.backend,
        SolverBackend::GpuLbm | SolverBackend::CompressibleFvm | SolverBackend::RansFvm
    ) {
        warnings.push(issue(
            "backend_mapped_to_lbm",
            format!(
                "case backend {} has no dedicated CLI solver; running the LBM path from the case dimension",
                case.backend.label()
            ),
            Some("case.backend"),
            Some("set backend to GpuLbm to make the intent explicit"),
        ));
    }
    if case.backend == SolverBackend::CompressibleFvm && input.analysis == "thermal" {
        errors.push(issue(
            "thermal_requires_lbm",
            "analysis \"thermal\" is not supported with CompressibleFvm",
            Some("analysis"),
            Some("use analysis \"lbm\" or backend GpuLbm"),
        ));
    }

    let grid = &case.grid;
    let dim = case.dimension;
    if grid.nx == 0 || grid.ny == 0 || (dim == Dimension::D3 && grid.nz == 0) {
        errors.push(issue(
            "invalid_grid",
            format!(
                "grid {}x{}x{} has a zero dimension",
                grid.nx, grid.ny, grid.nz
            ),
            Some("case.grid"),
            None,
        ));
    }
    if grid.nx > 4096 || grid.ny > 4096 || grid.nz > 4096 {
        errors.push(issue(
            "grid_too_large",
            format!(
                "grid {}x{}x{} exceeds the 4096 per axis limit",
                grid.nx, grid.ny, grid.nz
            ),
            Some("case.grid"),
            Some("reduce the grid"),
        ));
    }
    let cells = (grid.nx as u64)
        * (grid.ny as u64)
        * if dim == Dimension::D3 {
            grid.nz as u64
        } else {
            1
        };
    if cells == 0 {
        errors.push(issue(
            "empty_grid",
            "grid has zero cells",
            Some("case.grid"),
            None,
        ));
    }
    if !(1..=1_000_000).contains(&input.steps.unwrap_or(1000)) {
        errors.push(issue(
            "steps_out_of_range",
            format!(
                "steps {} out of range [1, 1000000]",
                input.steps.unwrap_or(1000)
            ),
            Some("steps"),
            None,
        ));
    }
    if grid.nx < 32 || grid.ny < 32 {
        warnings.push(issue(
            "grid_below_minimum",
            "solver clamps dimensions to a minimum of 32 (2D) or 16 (3D)",
            Some("case.grid"),
            None,
        ));
    }

    validate_geometry(input, &mut errors);
    validate_boundaries(input, &mut errors);
    validate_thermal_and_options(input, &mut errors);
    if case.boundaries.is_empty() {
        warnings.push(issue(
            "no_boundaries",
            "case has no boundary conditions; solver applies its default walls",
            Some("case.boundaries"),
            None,
        ));
    }

    // Validate job budget overrides against default budget.
    if let Some(jb) = &input.job_budget {
        let mut probe = RunBudget::default();
        if let Err(err) = apply_job_budget(&mut probe, jb) {
            errors.push(issue(
                err.code(),
                err.message().to_string(),
                err.field(),
                err.hint(),
            ));
        }
    }

    ValidationReport {
        valid: errors.is_empty(),
        errors,
        warnings,
    }
}

/// Bounded inspection report with counts, names and ranges only.
#[derive(Debug, Clone, Serialize)]
pub struct InspectReport {
    pub kind: String,
    pub id: String,
    pub name: String,
    pub dimension: String,
    pub backend: String,
    pub grid: [u32; 3],
    pub cells: u64,
    pub geometry_count: usize,
    pub geometry_kinds: BTreeMap<String, usize>,
    pub boundary_count: usize,
    pub boundary_kinds: BTreeMap<String, usize>,
    pub thermal: bool,
    pub trt: bool,
    pub fp16_storage: bool,
    pub analysis: String,
    pub steps: u32,
    pub input: String,
}

pub fn inspect_input(input: &Input, steps: u32) -> InspectReport {
    let case = &input.case;
    let mut geometry_kinds = BTreeMap::new();
    for ent in &case.geometry {
        if ent.visible {
            *geometry_kinds
                .entry(ent.kind_label().to_string())
                .or_insert(0) += 1;
        }
    }
    let mut boundary_kinds = BTreeMap::new();
    for bc in &case.boundaries {
        *boundary_kinds
            .entry(bc.kind.short_badge().to_string())
            .or_insert(0) += 1;
    }
    let nz = if case.dimension == Dimension::D3 {
        case.grid.nz.max(1)
    } else {
        1
    };
    InspectReport {
        kind: input.kind.clone(),
        id: input.job_id.clone().unwrap_or_else(|| case.id.clone()),
        name: case.name.clone(),
        dimension: match case.dimension {
            Dimension::D2 => "2d".to_string(),
            Dimension::D3 => "3d".to_string(),
        },
        backend: case.backend.label().to_string(),
        grid: [case.grid.nx, case.grid.ny, nz],
        cells: (case.grid.nx as u64) * (case.grid.ny as u64) * (nz as u64),
        geometry_count: case.geometry.iter().filter(|g| g.visible).count(),
        geometry_kinds,
        boundary_count: case.boundaries.len(),
        boundary_kinds,
        thermal: case.thermal.is_some(),
        trt: case.trt,
        fp16_storage: case.fp16_storage,
        analysis: if input.analysis == "rans" || case.backend == SolverBackend::RansFvm {
            "rans".to_string()
        } else if matches!(input.analysis.as_str(), "thermal" | "steady" | "cht") {
            input.analysis.clone()
        } else if case.backend == SolverBackend::CompressibleFvm {
            "compressible".to_string()
        } else {
            "lbm".to_string()
        },
        steps,
        input: input.input_path.display().to_string(),
    }
}

/// Resolved job document written into each run directory.
pub fn resolved_job(
    run_id: &str,
    input: &Input,
    steps: u32,
    timeout_secs: Option<u64>,
    budget: &RunBudget,
    avg_from: u32,
) -> JobDocument {
    JobDocument {
        schema_version: JOB_SCHEMA_VERSION.to_string(),
        id: run_id.to_string(),
        name: Some(input.case.name.clone()),
        case: CaseRef::Inline(Box::new(input.case.clone())),
        analysis: Some(input.analysis.clone()),
        steps: Some(steps),
        timeout_secs,
        avg_from: if avg_from > 0 { Some(avg_from) } else { None },
        budget: Some(JobBudget::from_run_budget(budget)),
        objective: input.objective.clone(),
        deliverables: input.deliverables.clone(),
        checks: input.checks.clone(),
        acceptance_criteria: input.acceptance_criteria.clone(),
        allow_outside_envelope: input.allow_outside_envelope,
    }
}

/// Emit `assumptions` and `confirmations_needed` for `check` and `plan` (sim-contract-v2).
pub fn collect_assumptions_and_confirmations(
    input: &Input,
) -> (Vec<AssumptionRecord>, Vec<ConfirmationNeeded>) {
    let mut assumptions = Vec::new();
    let mut confirmations = Vec::new();
    let case = &input.case;
    let is_rans = input.analysis == "rans" || case.backend == SolverBackend::RansFvm;

    if is_rans {
        let rp = case.rans.clone().unwrap_or_default();
        if case.rans.is_none() {
            assumptions.push(AssumptionRecord {
                id: "rans_model".to_string(),
                field: "case.rans".to_string(),
                value: serde_json::json!(rp.turbulence_model),
                basis: "default".to_string(),
            });
            confirmations.push(ConfirmationNeeded {
                id: "turbulence_model".to_string(),
                severity: "warning".to_string(),
                question: "Confirm turbulence model?".to_string(),
                options: vec![
                    "k_omega_sst".to_string(),
                    "spalart_allmaras".to_string(),
                    "laminar".to_string(),
                ],
                default_if_unanswered: "k_omega_sst".to_string(),
            });
        } else {
            assumptions.push(AssumptionRecord {
                id: "rans_model".to_string(),
                field: "case.rans.turbulence_model".to_string(),
                value: serde_json::json!(rp.turbulence_model),
                basis: "declared".to_string(),
            });
        }
        if rp.mu.is_none() {
            let l_ref = case.ref_length.unwrap_or(1.0);
            let mu_eff = rp.rho * case.fluid.u_inflow * l_ref / case.fluid.reynolds.max(1.0);
            assumptions.push(AssumptionRecord {
                id: "mu".to_string(),
                field: "case.rans.mu".to_string(),
                value: serde_json::json!(mu_eff),
                basis: "from Re".to_string(),
            });
        }
    }

    (assumptions, confirmations)
}

/// Batch manifest: a list of job files and optional shared budget overrides.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchManifest {
    pub schema_version: String,
    pub jobs: Vec<BatchJob>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<JobBudget>,
    /// Plan hashes approved by the engineer for the exact jobs in this batch.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub approvals: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum BatchJob {
    Path(String),
    Inline(Box<JobDocument>),
}

pub fn load_batch(path: &Path) -> Result<(BatchManifest, Vec<PathBuf>), CliError> {
    let raw = fs::read_to_string(path).map_err(|e| {
        CliError::invalid_with(
            "unreadable_input",
            format!("failed to read {}: {e}", path.display()),
            None,
            None,
        )
    })?;
    let manifest: BatchManifest =
        parse_json(&raw, &format!("batch {}", path.display())).map_err(|e| match e {
            CliError::Invalid {
                code,
                message,
                hint,
                ..
            } => CliError::invalid_with(&code, message, None, hint),
            other => other,
        })?;
    if manifest.schema_version != JOB_SCHEMA_VERSION {
        return Err(CliError::invalid_with(
            "unsupported_schema",
            format!(
                "unsupported batch schema_version '{}'",
                manifest.schema_version
            ),
            Some("schema_version"),
            Some("set schema_version to \"1\"".to_string()),
        ));
    }
    if manifest.jobs.is_empty() {
        return Err(CliError::invalid_with(
            "empty_batch",
            "batch has no jobs",
            Some("jobs"),
            None,
        ));
    }
    let base_dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut resolved_paths = Vec::new();
    for job in &manifest.jobs {
        match job {
            BatchJob::Path(rel) => match resolve_path(base_dir, rel) {
                Some(p) => resolved_paths.push(p),
                None => {
                    return Err(CliError::invalid_with(
                        "missing_job",
                        format!("batch job '{rel}' not found"),
                        Some("jobs"),
                        Some("paths are relative to the batch file directory".to_string()),
                    ));
                }
            },
            BatchJob::Inline(doc) => {
                // Write inline jobs to a stable temp file next to the batch.
                let dir = base_dir.join(".vortex-batch");
                std::fs::create_dir_all(&dir).map_err(|e| {
                    CliError::Other(format!("failed to create {}: {e}", dir.display()))
                })?;
                let safe = vortex_ir::safe_case_token(&doc.id);
                let out = dir.join(format!("{safe}.json"));
                let text = serde_json::to_string_pretty(doc)
                    .map_err(|e| CliError::Other(format!("failed to serialize job: {e}")))?;
                std::fs::write(&out, format!("{text}\n")).map_err(|e| {
                    CliError::Other(format!("failed to write {}: {e}", out.display()))
                })?;
                resolved_paths.push(out);
            }
        }
    }
    Ok((manifest, resolved_paths))
}

/// Resolve a batch job path. Returns the path when it exists, else looks in
/// the current directory as a fallback for inline-generated paths.
fn resolve_path(base_dir: &Path, candidate: &str) -> Option<PathBuf> {
    let p = resolve_relative(base_dir, candidate);
    if p.exists() {
        Some(p)
    } else if Path::new(candidate).exists() {
        Some(PathBuf::from(candidate))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_job_field_names_the_field() {
        let raw = r#"{"schema_version":"1","id":"x","case":"missing.json","bogus":1}"#;
        let err = parse_json::<JobDocument>(raw, "job").unwrap_err();
        assert_eq!(err.code(), "parse_error");
        assert_eq!(err.field(), Some("bogus"));
    }

    #[test]
    fn budget_overrides_apply_and_validate() {
        let mut budget = RunBudget::default();
        let jb = JobBudget {
            backend: Some("cpu".to_string()),
            gpu_duty: Some(0.4),
            max_threads: Some(5),
            unthrottled: Some(false),
            ..Default::default()
        };
        apply_job_budget(&mut budget, &jb).unwrap();
        assert_eq!(budget.backend, RunBackend::Cpu);
        assert!((budget.duty() - 0.4).abs() < 1e-6);
        assert_eq!(budget.max_threads, 5);

        let bad = JobBudget {
            gpu_duty: Some(2.0),
            ..Default::default()
        };
        let err = apply_job_budget(&mut budget, &bad).unwrap_err();
        assert_eq!(err.exit_code(), 2);
        assert_eq!(err.field(), Some("budget.gpu_duty"));
    }
}
