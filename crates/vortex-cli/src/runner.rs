//! Run execution: admission checks, GPU lock, pacing-aware solver loop,
//! clean stop, artifact writing and the result document.

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use vortex_compressible::{CompressibleConfig3D, CompressibleSolver3D};
use vortex_ir::grid::{
    estimate_resources, fit_grid_to_budget, format_bytes, max_nx_with_shape, EstimateBackend,
    ResourceEstimate,
};
use vortex_ir::{
    safe_case_token, CaseDocument, Dimension, FieldSnapshot3D, SolverBackend, SolverTelemetry,
};
use vortex_lbm::thermal::{
    CpuThermalSolver2D, GpuThermalSolver2D, ThermalConfig2D, ThermalSnapshot2D,
};
use vortex_lbm::{
    build_cpu_pool, estimate_case_resources, extract_surface_3d, GpuLock, LbmEngine, LbmEngine3D,
    LockError, ProgressCallback, RunBackend, RunBudget, RunSummary,
};

use crate::checks::{
    build_plan_spec, case_hash, evaluate_deliverables, evaluate_verification, history_to_jsonl,
    plan_hash, resolve_envelope, write_history_plots, VerificationInputs,
};
use crate::contract::{
    atomic_write, compact_json, is_safe_run_id, now_unix, ApprovalRecord, ArtifactRecord, CliError,
    ConfidenceReport, Conventions, Diagnostic, HistoryRow, Manifest, Provenance, ResultDocument,
    EXIT_CANCELLED, EXIT_DIVERGED, EXIT_OK,
};
use crate::job::{apply_job_budget, load_input, resolved_job, validate_input, Input};
use crate::read_result_file;
use crate::resources::{peak_rss_bytes, probe_system, process_alive, SystemResources};
use crate::{
    format_surface_vtk_3d, format_vtk_structured_points, format_vtk_structured_points_3d,
    write_f32_bin, write_snapshot_3d_bin, write_temperature_3d_bin, write_thermal_2d_bin, RunArgs,
    RunMeta,
};

type AvgAcc = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

pub(crate) fn sha256_file(path: &Path) -> Result<String, std::io::Error> {
    use sha2::{Digest, Sha256};
    use std::io::Read as _;
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>())
}

pub(crate) fn artifact_kind(path: &str) -> &'static str {
    if path.ends_with(".vtk") {
        "vtk"
    } else if path.ends_with(".svg") || path.ends_with(".png") {
        "plot"
    } else if path.ends_with(".html") {
        "html"
    } else if path.ends_with(".bin") {
        "binary"
    } else if path.ends_with(".jsonl") {
        "jsonl"
    } else if path.ends_with(".json") {
        "json"
    } else if path.ends_with(".log") {
        "log"
    } else {
        "file"
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverKind {
    Lbm,
    Thermal,
    Compressible,
    Rans,
    Steady,
    Cht,
}

pub fn solver_kind(input: &Input) -> SolverKind {
    if input.analysis == "rans" || input.case.backend == SolverBackend::RansFvm {
        SolverKind::Rans
    } else if input.analysis == "steady" {
        SolverKind::Steady
    } else if input.analysis == "cht" {
        SolverKind::Cht
    } else if input.analysis == "thermal" {
        SolverKind::Thermal
    } else if input.case.backend == SolverBackend::CompressibleFvm {
        SolverKind::Compressible
    } else {
        SolverKind::Lbm
    }
}

pub fn prefers_gpu_for(kind: SolverKind, case: &CaseDocument, backend: RunBackend) -> bool {
    match kind {
        SolverKind::Thermal => backend != RunBackend::Cpu,
        SolverKind::Compressible | SolverKind::Rans | SolverKind::Steady | SolverKind::Cht => false,
        SolverKind::Lbm => match backend {
            RunBackend::Cpu => false,
            RunBackend::Gpu | RunBackend::LowPower => true,
            RunBackend::Auto => case.dimension == Dimension::D3,
        },
    }
}

pub fn gpu_lock_needed(kind: SolverKind, case: &CaseDocument, backend: RunBackend) -> bool {
    match kind {
        SolverKind::Thermal => backend != RunBackend::Cpu,
        SolverKind::Compressible | SolverKind::Rans | SolverKind::Steady | SolverKind::Cht => false,
        SolverKind::Lbm => case.dimension == Dimension::D3 && backend != RunBackend::Cpu,
    }
}

/// Resolve the budget: defaults, vortex.toml, env, job file, CLI flags.
pub fn resolve_budget(input: &Input, flags: &crate::BudgetFlags) -> Result<RunBudget, CliError> {
    let mut budget = RunBudget::from_env().map_err(|e| {
        CliError::invalid_with(
            "invalid_budget",
            e,
            None,
            Some("check vortex.toml and VORTEX_* environment variables".to_string()),
        )
    })?;
    if let Some(jb) = &input.job_budget {
        apply_job_budget(&mut budget, jb)?;
    }
    if let Some(profile) = flags.profile {
        budget.profile = profile;
    }
    if let Some(backend) = flags.backend {
        budget.backend = backend;
    }
    if let Some(duty) = flags.gpu_duty {
        budget.gpu_duty = duty;
    }
    if let Some(ms) = flags.batch_target_ms {
        budget.batch_target_ms = ms;
    }
    if let Some(threads) = flags.threads {
        budget.max_threads = threads;
    }
    if flags.unthrottled {
        budget.unthrottled = true;
    }
    if let Some(bytes) = flags.max_mem_bytes {
        budget.max_memory_bytes = Some(bytes);
    }
    if let Some(fraction) = flags.max_mem_fraction {
        budget.max_memory_fraction = fraction;
        budget.max_memory_bytes = None;
    }
    Ok(budget)
}

/// Estimate peak memory for the solver this input and policy select.
///
/// When time averaging is requested for 3D LBM, the runner keeps six scalar
/// accumulators of f32 per cell (24 bytes per node); include them so admission
/// covers the real peak instead of the solver-only footprint.
pub fn estimate_for_input(
    input: &Input,
    kind: SolverKind,
    budget: &RunBudget,
    avg_from: u32,
) -> ResourceEstimate {
    let g = &input.case.grid;
    let mut est = match kind {
        SolverKind::Lbm => estimate_case_resources(&input.case, budget.backend),
        SolverKind::Compressible => estimate_resources(
            g.nx,
            g.ny,
            g.nz.max(1),
            Dimension::D3,
            input.case.thermal.is_some(),
            EstimateBackend::CompressibleFvm,
        ),
        SolverKind::Thermal => {
            let backend = if budget.backend == RunBackend::Cpu {
                EstimateBackend::CpuThermal
            } else {
                EstimateBackend::GpuThermal
            };
            estimate_resources(g.nx, g.ny, 1, Dimension::D2, true, backend)
        }
        SolverKind::Rans | SolverKind::Steady | SolverKind::Cht => {
            let mut e = estimate_resources(
                g.nx.max(1),
                g.ny.max(1),
                1,
                Dimension::D2,
                false,
                EstimateBackend::CompressibleFvm,
            );
            e.bytes_per_node = 512;
            e.fixed_overhead_bytes = 8 * 1024 * 1024;
            e.estimated_bytes = e
                .cells
                .saturating_mul(e.bytes_per_node)
                .saturating_add(e.fixed_overhead_bytes);
            e
        }
    };
    if avg_from > 0 && kind == SolverKind::Lbm && input.case.dimension == Dimension::D3 {
        const AVERAGING_BYTES_PER_NODE: u64 = 6 * 4;
        let extra = g.total_cells().saturating_mul(AVERAGING_BYTES_PER_NODE);
        est.estimated_bytes = est.estimated_bytes.saturating_add(extra);
        est.bytes_per_node = est.bytes_per_node.saturating_add(AVERAGING_BYTES_PER_NODE);
    }
    est
}

/// Reject solver/backend combinations that would otherwise be silently
/// ignored by the selected backend.
pub fn validate_backend_capabilities(
    input: &Input,
    kind: SolverKind,
    budget: &RunBudget,
) -> Result<(), CliError> {
    let case = &input.case;
    if kind == SolverKind::Lbm && case.dimension == Dimension::D3 {
        if case.trt && budget.backend == RunBackend::Cpu {
            return Err(CliError::invalid_with(
                "trt_requires_gpu",
                "case.trt requires the 3D GPU LBM solver; the CPU 3D solver does not implement TRT",
                Some("case.trt"),
                Some("use backend gpu or auto, or set trt to false".to_string()),
            ));
        }
        if case.thermal.is_some() && budget.backend == RunBackend::Cpu {
            return Err(CliError::invalid_with(
                "thermal_3d_requires_gpu",
                "3D thermal requires the GPU LBM backend; the CPU 3D solver does not implement thermal",
                Some("case.thermal"),
                Some("use backend gpu or auto, or remove case.thermal".to_string()),
            ));
        }
    }
    Ok(())
}

/// Refuse a run whose estimated peak exceeds the memory cap, with a hint that
/// names the largest grid that fits.
pub fn memory_check(
    est: &ResourceEstimate,
    budget: &RunBudget,
    system: &SystemResources,
) -> Result<u64, CliError> {
    let cap = budget.memory_cap(system.available_ram_bytes);
    if est.estimated_bytes <= cap {
        return Ok(cap);
    }
    let mut hints: Vec<String> = Vec::new();
    if let Some((nx, ny, nz)) = fit_grid_to_budget(est, cap) {
        let cells = u64::from(nx) * u64::from(ny) * u64::from(nz);
        let fits = est
            .bytes_per_node
            .saturating_mul(cells)
            .saturating_add(est.fixed_overhead_bytes);
        hints.push(format!(
            "reduce grid to {nx}x{ny}x{nz} (estimate {})",
            format_bytes(fits)
        ));
    }
    if let Some(nx) = max_nx_with_shape(est, cap) {
        if nx >= 16 {
            hints.push(format!("or keep {}x{} and set nx <= {nx}", est.ny, est.nz));
        }
    }
    hints.push("or raise --max-mem".to_string());
    let hint = hints.join("; ");
    Err(CliError::resource(
        "over_budget",
        format!(
            "estimated peak {} exceeds memory cap {} (available {}, cap {:.0}% of available)",
            format_bytes(est.estimated_bytes),
            format_bytes(cap),
            format_bytes(system.available_ram_bytes),
            budget.max_memory_fraction * 100.0
        ),
        Some(hint),
    ))
}

/// Refuse to reuse an output directory owned by a live job, or a completed
/// run unless --force was passed.
pub fn prepare_output_dir(target: &Path, force: bool) -> Result<(), CliError> {
    if !target.exists() {
        return Ok(());
    }
    let manifest_path = target.join("manifest.json");
    if let Ok(text) = fs::read_to_string(&manifest_path) {
        if let Ok(m) = serde_json::from_str::<Manifest>(&text) {
            if m.status == "running" && m.pid != process::id() && process_alive(m.pid) {
                return Err(CliError::resource(
                    "output_busy",
                    format!(
                        "output directory {} is owned by live job {} (PID {})",
                        target.display(),
                        m.job_id,
                        m.pid
                    ),
                    Some("choose a new --out or wait for that PID to finish".to_string()),
                ));
            }
        }
    }
    let prior = target.join("result.json").exists()
        || manifest_path.exists()
        || target.join("meta.json").exists();
    if prior && !force {
        return Err(CliError::invalid_with(
            "output_exists",
            format!(
                "output directory {} already contains a previous run",
                target.display()
            ),
            Some("out"),
            Some("pass --force to overwrite or choose a new --out".to_string()),
        ));
    }
    Ok(())
}

/// Thread-safe logger writing `logs/solver.log`, optionally echoing to stderr.
pub struct Logger {
    file: Arc<std::sync::Mutex<fs::File>>,
    echo: bool,
}

impl Logger {
    pub fn new(path: &Path, echo: bool) -> Result<Self, CliError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                CliError::Other(format!("failed to create {}: {e}", parent.display()))
            })?;
        }
        let file = fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
            .map_err(|e| CliError::Other(format!("failed to open {}: {e}", path.display())))?;
        Ok(Self {
            file: Arc::new(std::sync::Mutex::new(file)),
            echo,
        })
    }

    pub fn log(&self, line: impl AsRef<str>) {
        let text = line.as_ref();
        if let Ok(mut f) = self.file.lock() {
            let _ = writeln!(f, "{text}");
            let _ = f.flush();
        }
        if self.echo {
            eprintln!("{text}");
        }
    }

    /// File only, used for per-batch progress.
    pub fn log_quiet(&self, line: impl AsRef<str>) {
        let text = line.as_ref();
        if let Ok(mut f) = self.file.lock() {
            let _ = writeln!(f, "{text}");
            let _ = f.flush();
        }
    }

    pub fn progress_callback(&self) -> ProgressCallback {
        let file = self.file.clone();
        Arc::new(move |step: u64| {
            if let Ok(mut f) = file.lock() {
                let _ = writeln!(f, "progress step={step}");
                let _ = f.flush();
            }
        })
    }
}

struct ExecOutcome {
    backend: String,
    steps_completed: u64,
    max_speed: f32,
    residual: f32,
    cd: f32,
    cl: f32,
    diverged: bool,
    cancelled: bool,
    outputs: Vec<String>,
    flux_history: Vec<serde_json::Value>,
    force_history: Vec<serde_json::Value>,
    history: Vec<HistoryRow>,
    conventions: Conventions,
}

fn grid_for_summary(case: &CaseDocument) -> [u32; 3] {
    let nz = if case.dimension == Dimension::D3 {
        case.grid.nz.max(1)
    } else {
        1
    };
    [case.grid.nx, case.grid.ny, nz]
}

fn write_run_meta(
    target_dir: &Path,
    case: &CaseDocument,
    outcome: &ExecOutcome,
    steps: u32,
    elapsed_ms: u128,
    outputs: &mut Vec<String>,
) -> Result<(), CliError> {
    let meta = RunMeta {
        case_id: case.id.clone(),
        case_name: case.name.clone(),
        backend: outcome.backend.clone(),
        nx: case.grid.nx,
        ny: case.grid.ny,
        nz: case.grid.nz,
        reynolds: case.fluid.reynolds,
        steps_requested: steps,
        steps_completed: outcome.steps_completed,
        max_speed: outcome.max_speed,
        residual: outcome.residual,
        cd: outcome.cd,
        cl: outcome.cl,
        diverged: outcome.diverged,
        elapsed_ms,
        flux_history: outcome.flux_history.clone(),
        force_history: outcome.force_history.clone(),
    };
    let json = serde_json::to_string_pretty(&meta)
        .map_err(|e| CliError::Other(format!("failed to serialize meta.json: {e}")))?;
    atomic_write(
        &target_dir.join("meta.json"),
        format!("{json}\n").as_bytes(),
    )?;
    outputs.push("meta.json".to_string());
    Ok(())
}

#[allow(dead_code)]
fn exec_lbm_2d(
    case: &CaseDocument,
    steps: u32,
    prefer_gpu: bool,
    budget: &RunBudget,
    pool: &rayon::ThreadPool,
    logger: &Logger,
    target_dir: &Path,
) -> Result<ExecOutcome, CliError> {
    exec_lbm_2d_with_ckpt(
        case, steps, prefer_gpu, budget, pool, logger, target_dir, "", None,
    )
}

#[allow(clippy::too_many_arguments)]
fn exec_lbm_2d_with_ckpt(
    case: &CaseDocument,
    steps: u32,
    prefer_gpu: bool,
    budget: &RunBudget,
    pool: &rayon::ThreadPool,
    logger: &Logger,
    target_dir: &Path,
    plan_hash: &str,
    initial_ckpt: Option<&vortex_lbm::CheckpointState2D>,
) -> Result<ExecOutcome, CliError> {
    let mut engine = LbmEngine::from_case_with_budget(case, prefer_gpu, budget.clone());
    if let Some(st) = initial_ckpt {
        engine
            .restore_checkpoint(st)
            .map_err(|e| CliError::invalid_with("checkpoint_corrupt", e, None, None))?;
    }
    engine.set_progress(logger.progress_callback());
    let backend = engine.backend_label().to_string();
    let mut conventions = crate::checks::base_conventions(case, "lbm");
    {
        let cfg = engine.config();
        conventions.model = format!("LBM D2Q9 MRT (tau={:.4}, les={})", cfg.tau, cfg.use_les);
        conventions.tau = Some(cfg.tau);
        conventions.les = cfg.use_les;
        conventions.les_cs = Some(cfg.cs_smagorinsky);
        conventions.char_length_lattice = Some(cfg.char_length as f64);
        conventions.u_ref_lattice = cfg.u_inflow as f64;
    }
    let mut history = vec![HistoryRow {
        step: 0,
        residual: 0.0,
        max_speed: 0.0,
        mass: engine.total_mass(),
        cd: 0.0,
        cl: 0.0,
    }];
    logger.log(format!(
        "backend={backend} grid={}x{}",
        case.grid.nx, case.grid.ny
    ));
    let mut remaining = if let Some(st) = initial_ckpt {
        steps.saturating_sub(st.step as u32)
    } else {
        steps
    };
    let mut last_tel = SolverTelemetry::default();
    while remaining > 0 {
        if budget.cancel.load(Ordering::Relaxed) {
            if !plan_hash.is_empty() {
                if let Ok(st) = engine.export_checkpoint() {
                    let _ = crate::checkpoint::write_checkpoint(
                        target_dir,
                        plan_hash,
                        &case.id,
                        steps,
                        0,
                        0,
                        &crate::checkpoint::CheckpointPayload::Lbm2D(st),
                    );
                }
            }
            break;
        }
        let batch = remaining.min(250);
        last_tel = pool.install(|| engine.step(batch));
        remaining -= batch;
        history.push(HistoryRow {
            step: last_tel.step,
            residual: last_tel.residual,
            max_speed: last_tel.max_speed,
            mass: engine.total_mass(),
            cd: last_tel.cd,
            cl: last_tel.cl,
        });
        logger.log_quiet(format!(
            "progress step={} max_speed={:.5}",
            last_tel.step, last_tel.max_speed
        ));
        if !plan_hash.is_empty()
            && !last_tel.diverged
            && (last_tel.step % 250 == 0 || remaining == 0)
        {
            if let Ok(st) = engine.export_checkpoint() {
                let _ = crate::checkpoint::write_checkpoint(
                    target_dir,
                    plan_hash,
                    &case.id,
                    steps,
                    0,
                    0,
                    &crate::checkpoint::CheckpointPayload::Lbm2D(st),
                );
            }
        }
        if last_tel.diverged {
            logger.log(format!(
                "diverged at step {} (max_speed={:.4e})",
                last_tel.step, last_tel.max_speed
            ));
            break;
        }
    }
    let snap = engine.snapshot();
    let snap_json = serde_json::to_string(&snap)
        .map_err(|e| CliError::Other(format!("failed to serialize snapshot.json: {e}")))?;
    atomic_write(&target_dir.join("snapshot.json"), snap_json.as_bytes())?;
    let vtk = format_vtk_structured_points(&snap);
    atomic_write(&target_dir.join("field.vtk"), vtk.as_bytes())?;
    let cancelled = budget.cancel.load(Ordering::Relaxed)
        && last_tel.step < u64::from(steps)
        && !last_tel.diverged;
    Ok(ExecOutcome {
        backend,
        steps_completed: last_tel.step,
        max_speed: last_tel.max_speed,
        residual: last_tel.residual,
        cd: last_tel.cd,
        cl: last_tel.cl,
        diverged: last_tel.diverged,
        cancelled,
        outputs: vec!["snapshot.json".to_string(), "field.vtk".to_string()],
        flux_history: Vec::new(),
        force_history: Vec::new(),
        history,
        conventions,
    })
}

fn exec_compressible_3d(
    case: &CaseDocument,
    steps: u32,
    budget: &RunBudget,
    pool: &rayon::ThreadPool,
    logger: &Logger,
    target_dir: &Path,
) -> Result<ExecOutcome, CliError> {
    let cfg = CompressibleConfig3D::from_case(case);
    let mut solver = CompressibleSolver3D::new(cfg);
    let backend = "Compressible-FVM-3D (HLLC/MUSCL)".to_string();
    let mut conventions = crate::checks::base_conventions(case, "compressible");
    conventions.model = format!(
        "Compressible FVM Euler HLLC/MUSCL (Mach={:.2}, gamma={:.3})",
        case.fluid.mach, case.fluid.gamma
    );
    conventions
        .notes
        .push("mass is integrated conservative density".to_string());
    let mut history = vec![HistoryRow {
        step: 0,
        residual: 0.0,
        max_speed: 0.0,
        mass: solver.total_mass(),
        cd: 0.0,
        cl: 0.0,
    }];
    logger.log(format!(
        "backend={backend} grid={}x{}x{}",
        case.grid.nx, case.grid.ny, case.grid.nz
    ));
    let mut remaining = steps;
    let mut last_tel = SolverTelemetry::default();
    while remaining > 0 {
        if budget.cancel.load(Ordering::Relaxed) {
            break;
        }
        let batch = remaining.min(250);
        last_tel = pool.install(|| solver.step(batch));
        remaining -= batch;
        history.push(HistoryRow {
            step: last_tel.step,
            residual: last_tel.residual,
            max_speed: last_tel.max_speed,
            mass: solver.total_mass(),
            cd: last_tel.cd,
            cl: last_tel.cl,
        });
        logger.log_quiet(format!(
            "progress step={} max_speed={:.5}",
            last_tel.step, last_tel.max_speed
        ));
        if last_tel.diverged {
            logger.log(format!(
                "diverged at step {} (max_speed={:.4e})",
                last_tel.step, last_tel.max_speed
            ));
            break;
        }
    }
    let mut outputs = Vec::new();
    let snap = solver.snapshot_3d();
    let mach_arr = solver.mach_field();
    let n_cells = (snap.nx as usize) * (snap.ny as usize) * (snap.nz as usize);
    write_snapshot_3d_bin(&target_dir.join("snapshot_3d.bin"), &snap)?;
    write_f32_bin(&target_dir.join("mach_3d.bin"), &mach_arr)?;
    outputs.push("snapshot_3d.bin".to_string());
    outputs.push("mach_3d.bin".to_string());
    if n_cells <= 150_000 {
        let snap_json = serde_json::to_string(&snap)
            .map_err(|e| CliError::Other(format!("failed to serialize snapshot_3d.json: {e}")))?;
        atomic_write(&target_dir.join("snapshot_3d.json"), snap_json.as_bytes())?;
        let mach_json = serde_json::to_string(&mach_arr)
            .map_err(|e| CliError::Other(format!("failed to serialize mach_3d.json: {e}")))?;
        atomic_write(&target_dir.join("mach_3d.json"), mach_json.as_bytes())?;
        let mut vtk_text = format_vtk_structured_points_3d(&snap);
        crate::write_vtk_scalar(&mut vtk_text, "mach", &mach_arr, mach_arr.len());
        atomic_write(&target_dir.join("field.vtk"), vtk_text.as_bytes())?;
        outputs.push("snapshot_3d.json".to_string());
        outputs.push("mach_3d.json".to_string());
        outputs.push("field.vtk".to_string());
    }
    if snap.solid.iter().any(|&s| s != 0) {
        let surf = solver.surface_cp();
        last_tel.cd = surf.cd;
        last_tel.cl = surf.cl;
        let surf_json = serde_json::to_string(&surf)
            .map_err(|e| CliError::Other(format!("failed to serialize surface_cp.json: {e}")))?;
        atomic_write(&target_dir.join("surface_cp.json"), surf_json.as_bytes())?;
        let surf_vtk = format_surface_vtk_3d(&surf);
        atomic_write(&target_dir.join("surface_cp.vtk"), surf_vtk.as_bytes())?;
        outputs.push("surface_cp.json".to_string());
        outputs.push("surface_cp.vtk".to_string());
        if let Some(last) = history.last_mut() {
            last.cd = last_tel.cd;
            last.cl = last_tel.cl;
        }
    }
    let cancelled = budget.cancel.load(Ordering::Relaxed)
        && last_tel.step < u64::from(steps)
        && !last_tel.diverged;
    Ok(ExecOutcome {
        backend,
        steps_completed: last_tel.step,
        max_speed: last_tel.max_speed,
        residual: last_tel.residual,
        cd: last_tel.cd,
        cl: last_tel.cl,
        diverged: last_tel.diverged,
        cancelled,
        outputs,
        flux_history: Vec::new(),
        force_history: Vec::new(),
        history,
        conventions,
    })
}

#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
fn exec_lbm_3d(
    case: &CaseDocument,
    steps: u32,
    avg_from: u32,
    prefer_gpu: bool,
    budget: &RunBudget,
    pool: &rayon::ThreadPool,
    logger: &Logger,
    target_dir: &Path,
) -> Result<ExecOutcome, CliError> {
    exec_lbm_3d_with_ckpt(
        case, steps, avg_from, prefer_gpu, budget, pool, logger, target_dir, "", None, 0,
    )
}

#[allow(clippy::too_many_arguments)]
fn exec_lbm_3d_with_ckpt(
    case: &CaseDocument,
    steps: u32,
    avg_from: u32,
    prefer_gpu: bool,
    budget: &RunBudget,
    pool: &rayon::ThreadPool,
    logger: &Logger,
    target_dir: &Path,
    plan_hash: &str,
    initial_ckpt: Option<(&vortex_lbm::CheckpointState3D, Option<&[Vec<f32>; 6]>)>,
    initial_samples: u64,
) -> Result<ExecOutcome, CliError> {
    let mut engine = LbmEngine3D::from_case_with_budget(case, prefer_gpu, budget.clone());
    if let Some((st, _)) = initial_ckpt {
        engine
            .restore_checkpoint(st)
            .map_err(|e| CliError::invalid_with("checkpoint_corrupt", e, None, None))?;
    }
    engine.set_progress(logger.progress_callback());
    let backend = engine.backend_label().to_string();
    if backend.starts_with("CPU") {
        if case.trt {
            return Err(CliError::invalid_with(
                "trt_requires_gpu",
                "case.trt requires a GPU that accepted the case; the CPU fallback does not implement TRT",
                Some("case.trt"),
                Some("remove case.trt, or free the GPU and use --backend gpu".to_string()),
            ));
        }
        if case.thermal.is_some() {
            return Err(CliError::invalid_with(
                "thermal_3d_requires_gpu",
                "3D thermal requires a GPU that accepted the case; the CPU fallback does not implement thermal",
                Some("case.thermal"),
                Some("remove case.thermal, or free the GPU and use --backend gpu".to_string()),
            ));
        }
    }
    let mut conventions = crate::checks::base_conventions(case, "lbm");
    {
        let cfg = engine.config();
        conventions.model = format!(
            "LBM D3Q19 regularized (tau={:.4}, les={}, trt={})",
            cfg.tau, cfg.use_les, cfg.trt
        );
        conventions.tau = Some(cfg.tau);
        conventions.les = cfg.use_les;
        conventions.les_cs = Some(cfg.cs_smagorinsky);
        conventions.char_length_lattice = Some(cfg.char_length as f64);
        conventions.ref_area_lattice = Some(cfg.ref_area as f64);
        conventions.u_ref_lattice = cfg.u_inflow as f64;
    }
    let mut history = vec![HistoryRow {
        step: 0,
        residual: 0.0,
        max_speed: 0.0,
        mass: engine.total_mass(),
        cd: 0.0,
        cl: 0.0,
    }];
    logger.log(format!(
        "backend={backend} grid={}x{}x{}",
        case.grid.nx, case.grid.ny, case.grid.nz
    ));
    let mut remaining = if let Some((st, _)) = initial_ckpt {
        steps.saturating_sub(st.step as u32)
    } else {
        steps
    };
    let mut last_tel = SolverTelemetry::default();
    let mut flux_history: Vec<serde_json::Value> = Vec::new();
    let mut force_history: Vec<serde_json::Value> = Vec::new();
    let mut flux_q_prev: Option<f64> = None;
    let mut acc: Option<AvgAcc> = initial_ckpt.and_then(|(_, avg)| {
        avg.map(|a| {
            (
                a[0].clone(),
                a[1].clone(),
                a[2].clone(),
                a[3].clone(),
                a[4].clone(),
                a[5].clone(),
            )
        })
    });
    let mut acc_ru: Option<Vec<f32>> = None;
    let mut samples: u64 = initial_samples;
    let mut outputs = Vec::new();

    while remaining > 0 {
        if budget.cancel.load(Ordering::Relaxed) {
            if !plan_hash.is_empty() {
                if let Ok(st) = engine.export_checkpoint() {
                    let avg_arr = acc.as_ref().map(|a| {
                        [
                            a.0.clone(),
                            a.1.clone(),
                            a.2.clone(),
                            a.3.clone(),
                            a.4.clone(),
                            a.5.clone(),
                        ]
                    });
                    let _ = crate::checkpoint::write_checkpoint(
                        target_dir,
                        plan_hash,
                        &case.id,
                        steps,
                        avg_from,
                        samples,
                        &crate::checkpoint::CheckpointPayload::Lbm3D {
                            state: st,
                            avg: avg_arr,
                        },
                    );
                }
            }
            break;
        }
        let batch = remaining.min(20);
        remaining -= batch;
        let is_final = remaining == 0;
        let want_cadence = is_final || (steps - remaining).is_multiple_of(100);
        last_tel = pool.install(|| {
            if let Some(tel) = engine.step_compute_only(batch) {
                tel
            } else {
                engine.readback_telemetry(want_cadence)
            }
        });
        if !plan_hash.is_empty() && !last_tel.diverged && (last_tel.step % 250 == 0 || is_final) {
            if let Ok(st) = engine.export_checkpoint() {
                let avg_arr = acc.as_ref().map(|a| {
                    [
                        a.0.clone(),
                        a.1.clone(),
                        a.2.clone(),
                        a.3.clone(),
                        a.4.clone(),
                        a.5.clone(),
                    ]
                });
                let _ = crate::checkpoint::write_checkpoint(
                    target_dir,
                    plan_hash,
                    &case.id,
                    steps,
                    avg_from,
                    samples,
                    &crate::checkpoint::CheckpointPayload::Lbm3D {
                        state: st,
                        avg: avg_arr,
                    },
                );
            }
        }
        history.push(HistoryRow {
            step: last_tel.step,
            residual: last_tel.residual,
            max_speed: last_tel.max_speed,
            mass: engine.total_mass(),
            cd: last_tel.cd,
            cl: last_tel.cl,
        });
        logger.log_quiet(format!(
            "progress step={} max_speed={:.5}",
            last_tel.step, last_tel.max_speed
        ));
        if let Some(tpar) = case.thermal.as_ref().filter(|_| !last_tel.diverged) {
            let d_t_ref = (tpar.wall_temp - tpar.ambient_temp).abs();
            let theta_wall = ((tpar.wall_temp - tpar.ambient_temp) / d_t_ref) as f32;
            let dx_m = {
                let cfg = engine.config();
                case.grid.lx / cfg.nx as f64
            };
            if let Some(th) = engine.snapshot_temperature() {
                let cfg = engine.config();
                let solid = &cfg.solid_mask;
                let nx = cfg.nx as usize;
                let ny = cfg.ny as usize;
                let nz = cfg.nz as usize;
                let mut qsum = 0.0f64;
                for z in 1..nz.saturating_sub(1) {
                    for y in 1..ny.saturating_sub(1) {
                        let row = (z * ny + y) * nx;
                        for x in 1..nx.saturating_sub(1) {
                            let idx = row + x;
                            if solid[idx] != 0 {
                                continue;
                            }
                            let cell = th[idx];
                            if !cell.is_finite() {
                                continue;
                            }
                            let mut nb = 0i32;
                            if solid[idx - 1] != 0 {
                                nb += 1;
                            }
                            if solid[idx + 1] != 0 {
                                nb += 1;
                            }
                            if solid[idx - nx] != 0 {
                                nb += 1;
                            }
                            if solid[idx + nx] != 0 {
                                nb += 1;
                            }
                            if solid[idx - nx * ny] != 0 {
                                nb += 1;
                            }
                            if solid[idx + nx * ny] != 0 {
                                nb += 1;
                            }
                            if nb > 0 {
                                qsum += (theta_wall - cell) as f64 * nb as f64 / (0.5 * dx_m)
                                    * dx_m
                                    * dx_m;
                            }
                        }
                    }
                }
                let q_w = qsum * 0.0261 * d_t_ref;
                flux_history.push(serde_json::json!({
                    "step": last_tel.step,
                    "q_surface_proxy_w": q_w,
                    "drift_pct_vs_prev": flux_q_prev.map(|p| 100.0 * (q_w - p) / p.abs().max(1e-9)).unwrap_or(0.0)
                }));
                flux_q_prev = Some(q_w);
            }
        }
        if avg_from > 0 && last_tel.step >= avg_from as u64 && !last_tel.diverged {
            let s3 = engine.snapshot_3d();
            let ncur = s3.u.len();
            if acc.is_none() {
                acc = Some((
                    vec![0.0f32; ncur],
                    vec![0.0f32; ncur],
                    vec![0.0f32; ncur],
                    vec![0.0f32; ncur],
                    vec![0.0f32; ncur],
                    vec![0.0f32; ncur],
                ));
            }
            let (acc_u, acc_v, acc_w, acc_speed, acc_rho, acc_p) = acc.as_mut().unwrap();
            if acc_ru.is_none() {
                acc_ru = Some(vec![0.0f32; ncur]);
            }
            let aru = acc_ru.as_mut().unwrap();
            for i in 0..ncur {
                acc_u[i] += s3.u[i];
                acc_v[i] += s3.v[i];
                acc_w[i] += s3.w[i];
                acc_speed[i] += s3.speed[i];
                acc_rho[i] += s3.rho[i];
                acc_p[i] += s3.pressure[i];
                aru[i] += s3.rho[i] * s3.u[i];
            }
            samples += 1;
            let cfg3d = engine.config();
            let cell_area_phys =
                (case.grid.ly / case.grid.ny as f64) * (case.grid.lz / case.grid.nz as f64);
            let ref_area_phys = (cfg3d.ref_area as f64 * cell_area_phys) as f32;
            let surf_s = extract_surface_3d(
                &s3,
                case.grid.lx,
                case.grid.ly,
                case.grid.lz,
                cfg3d.u_inflow,
                ref_area_phys,
            );
            force_history.push(serde_json::json!({
                "step": last_tel.step,
                "cd": surf_s.cd,
                "cl": surf_s.cl,
                "cz": surf_s.cz
            }));
        }
        if last_tel.diverged {
            logger.log(format!(
                "diverged at step {} (max_speed={:.4e})",
                last_tel.step, last_tel.max_speed
            ));
            break;
        }
    }

    let snap = engine.snapshot_3d();
    let n_cells = (snap.nx as usize) * (snap.ny as usize) * (snap.nz as usize);
    write_snapshot_3d_bin(&target_dir.join("snapshot_3d.bin"), &snap)?;
    outputs.push("snapshot_3d.bin".to_string());
    if let Some((acc_u, acc_v, acc_w, acc_speed, acc_rho, acc_p)) =
        acc.filter(|_| avg_from > 0 && samples > 0)
    {
        let inv = 1.0 / samples as f32;
        let avg = FieldSnapshot3D {
            nx: snap.nx,
            ny: snap.ny,
            nz: snap.nz,
            step: snap.step,
            u: acc_u.iter().map(|&x| x * inv).collect(),
            v: acc_v.iter().map(|&x| x * inv).collect(),
            w: acc_w.iter().map(|&x| x * inv).collect(),
            speed: acc_speed.iter().map(|&x| x * inv).collect(),
            rho: acc_rho.iter().map(|&x| x * inv).collect(),
            pressure: acc_p.iter().map(|&x| x * inv).collect(),
            solid: snap.solid.clone(),
        };
        write_snapshot_3d_bin(&target_dir.join("snapshot_avg_3d.bin"), &avg)?;
        outputs.push("snapshot_avg_3d.bin".to_string());
        if let Some(aru) = acc_ru.take() {
            let inv = 1.0 / samples as f32;
            let mut buf = Vec::with_capacity(4 + 12 + 8 + 4 * n_cells);
            buf.extend_from_slice(b"V3M1");
            buf.extend_from_slice(&snap.nx.to_le_bytes());
            buf.extend_from_slice(&snap.ny.to_le_bytes());
            buf.extend_from_slice(&snap.nz.to_le_bytes());
            buf.extend_from_slice(&snap.step.to_le_bytes());
            for v in aru {
                buf.extend_from_slice(&(v * inv).to_le_bytes());
            }
            atomic_write(&target_dir.join("momentum_x_avg_3d.bin"), &buf)?;
            outputs.push("momentum_x_avg_3d.bin".to_string());
        }
        let cfg3d = engine.config();
        let cell_area_phys =
            (case.grid.ly / case.grid.ny as f64) * (case.grid.lz / case.grid.nz as f64);
        let ref_area_phys = (cfg3d.ref_area as f64 * cell_area_phys) as f32;
        let surf_avg = extract_surface_3d(
            &avg,
            case.grid.lx,
            case.grid.ly,
            case.grid.lz,
            cfg3d.u_inflow,
            ref_area_phys,
        );
        let surf_json = serde_json::to_string(&surf_avg).map_err(|e| {
            CliError::Other(format!("failed to serialize surface_cp_avg.json: {e}"))
        })?;
        atomic_write(
            &target_dir.join("surface_cp_avg.json"),
            surf_json.as_bytes(),
        )?;
        atomic_write(
            &target_dir.join("surface_cp_avg.vtk"),
            format_surface_vtk_3d(&surf_avg).as_bytes(),
        )?;
        outputs.push("surface_cp_avg.json".to_string());
        outputs.push("surface_cp_avg.vtk".to_string());
        logger.log(format!(
            "Averaged snapshot written from {samples} samples (avg_from={avg_from}); cd={:.5} cl={:.5} cz={:.5}",
            surf_avg.cd, surf_avg.cl, surf_avg.cz
        ));
    }
    if case.thermal.is_some() {
        let theta = engine.snapshot_temperature().ok_or_else(|| {
            CliError::invalid("thermal 3D requires GPU LBM backend; temperature unavailable")
        })?;
        write_temperature_3d_bin(
            &target_dir.join("theta_3d.bin"),
            snap.nx,
            snap.ny,
            snap.nz,
            &theta,
        )?;
        outputs.push("theta_3d.bin".to_string());
    }
    if n_cells <= 150_000 {
        let snap_json = serde_json::to_string(&snap)
            .map_err(|e| CliError::Other(format!("failed to serialize snapshot_3d.json: {e}")))?;
        atomic_write(&target_dir.join("snapshot_3d.json"), snap_json.as_bytes())?;
        let vtk = format_vtk_structured_points_3d(&snap);
        atomic_write(&target_dir.join("field.vtk"), vtk.as_bytes())?;
        outputs.push("snapshot_3d.json".to_string());
        outputs.push("field.vtk".to_string());
    }
    if snap.solid.iter().any(|&s| s != 0) {
        let cfg3d = engine.config();
        let cell_area_phys =
            (case.grid.ly / case.grid.ny as f64) * (case.grid.lz / case.grid.nz as f64);
        let ref_area_phys = (cfg3d.ref_area as f64 * cell_area_phys) as f32;
        let surf = extract_surface_3d(
            &snap,
            case.grid.lx,
            case.grid.ly,
            case.grid.lz,
            cfg3d.u_inflow,
            ref_area_phys,
        );
        last_tel.cd = surf.cd;
        last_tel.cl = surf.cl;
        let surf_json = serde_json::to_string(&surf)
            .map_err(|e| CliError::Other(format!("failed to serialize surface_cp.json: {e}")))?;
        atomic_write(&target_dir.join("surface_cp.json"), surf_json.as_bytes())?;
        let surf_vtk = format_surface_vtk_3d(&surf);
        atomic_write(&target_dir.join("surface_cp.vtk"), surf_vtk.as_bytes())?;
        outputs.push("surface_cp.json".to_string());
        outputs.push("surface_cp.vtk".to_string());
        if let Some(last) = history.last_mut() {
            last.cd = last_tel.cd;
            last.cl = last_tel.cl;
        }
    }
    let cancelled = budget.cancel.load(Ordering::Relaxed)
        && last_tel.step < u64::from(steps)
        && !last_tel.diverged;
    Ok(ExecOutcome {
        backend,
        steps_completed: last_tel.step,
        max_speed: last_tel.max_speed,
        residual: last_tel.residual,
        cd: last_tel.cd,
        cl: last_tel.cl,
        diverged: last_tel.diverged,
        cancelled,
        outputs,
        flux_history,
        force_history,
        history,
        conventions,
    })
}

fn exec_thermal_2d(
    case: &CaseDocument,
    steps: u32,
    prefer_gpu: bool,
    budget: &RunBudget,
    pool: &rayon::ThreadPool,
    logger: &Logger,
    target_dir: &Path,
) -> Result<ExecOutcome, CliError> {
    let cfg = ThermalConfig2D::from_case(case)
        .map_err(|e| CliError::invalid_with("invalid_thermal_config", e, Some("case"), None))?;
    let start = Instant::now();
    let mut conventions = crate::checks::base_conventions(case, "thermal");
    conventions.model = format!(
        "Thermal 2D DDF (tau={:.3}, tau_t={:.3}, Pr={:.2})",
        cfg.tau, cfg.tau_t, cfg.prandtl
    );
    conventions.tau = Some(cfg.tau);
    conventions.dx_m = Some(cfg.dx_m);
    conventions.time_step = Some(cfg.dt_s);
    conventions.u_ref_lattice = cfg.u_inflow as f64;
    conventions
        .notes
        .push("theta = (T - T_ambient) / delta_t_ref".to_string());
    let mut outputs = Vec::new();
    let initial_mass = {
        let c = cfg.clone();
        if prefer_gpu {
            GpuThermalSolver2D::try_new_with_budget(c, budget.clone())
                .map(|s| s.total_mass())
                .unwrap_or(0.0)
        } else {
            CpuThermalSolver2D::new_with_cancel(c, budget.cancel.clone()).total_mass()
        }
    };
    let (snap, backend, cancelled, diverged, completed): (
        ThermalSnapshot2D,
        String,
        bool,
        bool,
        u64,
    ) = if prefer_gpu {
        if let Some(mut gpu) = GpuThermalSolver2D::try_new_with_budget(cfg.clone(), budget.clone())
        {
            gpu.set_progress(logger.progress_callback());
            let backend = gpu.backend_label().to_string();
            logger.log(format!(
                "backend={backend} grid={}x{}",
                case.grid.nx, case.grid.ny
            ));
            let mut remaining = steps;
            let mut last = gpu.snapshot();
            while remaining > 0 {
                if budget.cancel.load(Ordering::Relaxed) {
                    break;
                }
                let batch = remaining.min(250);
                last = gpu.step(batch);
                remaining -= batch;
                logger.log_quiet(format!("progress step={}", last.step));
                if gpu.diverged {
                    break;
                }
            }
            let completed = last.step;
            let cancelled = budget.cancel.load(Ordering::Relaxed)
                && completed < u64::from(steps)
                && !gpu.diverged;
            (last, backend, cancelled, gpu.diverged, completed)
        } else {
            let mut cpu = CpuThermalSolver2D::new_with_cancel(cfg.clone(), budget.cancel.clone());
            let backend = "CPU-THERMAL-2D (rayon, GPU declined)".to_string();
            run_cpu_thermal(&mut cpu, steps, budget, pool, logger).map(
                |(snap, cancelled, diverged)| (snap, backend.clone(), cancelled, diverged, 0),
            )?
        }
    } else {
        let mut cpu = CpuThermalSolver2D::new_with_cancel(cfg.clone(), budget.cancel.clone());
        let backend = "CPU-THERMAL-2D (rayon)".to_string();
        run_cpu_thermal(&mut cpu, steps, budget, pool, logger)
            .map(|(snap, cancelled, diverged)| (snap, backend.clone(), cancelled, diverged, 0))?
    };
    let completed = if completed == 0 { snap.step } else { completed };
    write_thermal_2d_bin(&target_dir.join("thermal_2d.bin"), &snap)?;
    outputs.push("thermal_2d.bin".to_string());
    let meta = serde_json::json!({
        "case_id": case.id,
        "case_name": case.name,
        "backend": backend.clone(),
        "nx": snap.nx,
        "ny": snap.ny,
        "dx_m": cfg.dx_m,
        "dt_s": cfg.dt_s,
        "tau": cfg.tau,
        "tau_t": cfg.tau_t,
        "buoyancy_y_lat": cfg.buoyancy_y,
        "u_inflow_lat": cfg.u_inflow,
        "u_phys": cfg.u_phys,
        "ambient_temp": cfg.ambient_temp,
        "wall_temp": cfg.wall_temp,
        "delta_t_ref": cfg.delta_t_ref,
        "axisymmetric": cfg.axisymmetric,
        "steps": snap.step,
        "max_speed": snap.max_speed,
        "max_theta": snap.max_theta,
        "residual": snap.residual,
        "diverged": diverged,
        "elapsed_ms": start.elapsed().as_millis() as u64
    });
    let meta_text = serde_json::to_string_pretty(&meta)
        .map_err(|e| CliError::Other(format!("failed to serialize meta.json: {e}")))?;
    atomic_write(&target_dir.join("meta.json"), meta_text.as_bytes())?;
    outputs.push("meta.json".to_string());
    let history = vec![
        HistoryRow {
            step: 0,
            residual: 0.0,
            max_speed: 0.0,
            mass: initial_mass,
            cd: 0.0,
            cl: 0.0,
        },
        HistoryRow {
            step: completed,
            residual: snap.residual,
            max_speed: snap.max_speed,
            mass: initial_mass,
            cd: 0.0,
            cl: 0.0,
        },
    ];
    Ok(ExecOutcome {
        backend,
        steps_completed: completed,
        max_speed: snap.max_speed,
        residual: snap.residual,
        cd: 0.0,
        cl: 0.0,
        diverged,
        cancelled,
        outputs,
        flux_history: Vec::new(),
        force_history: Vec::new(),
        history,
        conventions,
    })
}

#[allow(clippy::too_many_arguments)]
fn exec_rans_2d(
    input: &Input,
    case: &CaseDocument,
    steps: u32,
    residual_tol: f64,
    budget: &RunBudget,
    logger: &Logger,
    target_dir: &Path,
    plan_hash: &str,
    initial_ckpt: Option<&vortex_rans::RansCheckpoint>,
) -> Result<ExecOutcome, CliError> {
    let base_dir = input
        .input_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut mesh = vortex_rans::RansSolver2D::load_mesh_from_case(case, Some(base_dir))
        .map_err(|e| CliError::invalid_with("invalid_mesh", e, Some("case.geometry"), None))?;
    let cancel_flag = budget.cancel.clone();
    let cancel_cb = move || cancel_flag.load(Ordering::Relaxed);
    let mut ckpt_cb = |ckpt: &vortex_rans::RansCheckpoint| {
        if !plan_hash.is_empty() {
            let _ = crate::checkpoint::write_checkpoint(
                target_dir,
                plan_hash,
                &case.id,
                steps,
                0,
                0,
                &crate::checkpoint::CheckpointPayload::Rans2D(ckpt.clone()),
            );
        }
    };
    let res = vortex_rans::RansSolver2D::solve_with_checkpoint(
        &mut mesh,
        case,
        steps as usize,
        residual_tol,
        Some(&cancel_cb),
        initial_ckpt,
        Some(&mut ckpt_cb),
        50,
    )
    .map_err(|e| CliError::invalid_with("invalid_rans_config", e, Some("case"), None))?;

    let mut conventions = crate::checks::base_conventions(case, "rans");
    conventions.model = format!(
        "2D steady incompressible RANS ({}, {})",
        res.diagnostics.turbulence_model, res.diagnostics.convection_scheme
    );
    conventions.units = "SI (m, s, kg/m^3, Pa)".to_string();
    conventions.notes.push(format!(
        "y+ min/mean/max: {:.2}/{:.2}/{:.2}; max eddy viscosity ratio: {:.2}",
        res.diagnostics.y_plus_min,
        res.diagnostics.y_plus_mean,
        res.diagnostics.y_plus_max,
        res.diagnostics.eddy_viscosity_ratio_max
    ));

    let mut outputs = Vec::new();
    let diag_text = serde_json::to_string_pretty(&res.diagnostics)
        .map_err(|e| CliError::Other(format!("failed to serialize rans_diagnostics.json: {e}")))?;
    atomic_write(
        &target_dir.join("rans_diagnostics.json"),
        format!("{diag_text}\n").as_bytes(),
    )?;
    outputs.push("rans_diagnostics.json".to_string());

    let wall_text = serde_json::to_string(&res.wall_profile)
        .map_err(|e| CliError::Other(format!("failed to serialize wall_profile.json: {e}")))?;
    atomic_write(&target_dir.join("wall_profile.json"), wall_text.as_bytes())?;
    outputs.push("wall_profile.json".to_string());

    if let Some(plot) = crate::checks::write_wall_profile_plot_png(&res.wall_profile, target_dir) {
        if plot.status == "ok" {
            outputs.push(plot.path);
        }
    }

    let history: Vec<HistoryRow> = res
        .history
        .iter()
        .map(|h| HistoryRow {
            step: h.step,
            residual: h.res_max as f32,
            max_speed: h.max_speed as f32,
            mass: 1.0,
            cd: h.cd as f32,
            cl: h.cl as f32,
        })
        .collect();
    let last_h = res.history.last();
    let max_speed = last_h.map(|h| h.max_speed as f32).unwrap_or(0.0);
    let residual = res.diagnostics.final_res_max as f32;
    let steps_completed = res.diagnostics.iterations as u64;
    let cancelled = budget.cancel.load(Ordering::Relaxed)
        && !res.diagnostics.converged
        && !res.diagnostics.diverged;

    logger.log(format!(
        "rans finished iters={} converged={} diverged={} res_max={:.3e} cd={:.5} cl={:.5}",
        res.diagnostics.iterations,
        res.diagnostics.converged,
        res.diagnostics.diverged,
        res.diagnostics.final_res_max,
        res.diagnostics.cd,
        res.diagnostics.cl
    ));

    Ok(ExecOutcome {
        backend: "RANS-FVM-CPU".to_string(),
        steps_completed,
        max_speed,
        residual,
        cd: res.diagnostics.cd as f32,
        cl: res.diagnostics.cl as f32,
        diverged: res.diagnostics.diverged,
        cancelled,
        outputs,
        flux_history: Vec::new(),
        force_history: Vec::new(),
        history,
        conventions,
    })
}

fn exec_steady(
    case: &CaseDocument,
    steps: u32,
    tol: f64,
    logger: &Logger,
    target_dir: &Path,
) -> Result<ExecOutcome, CliError> {
    let res = vortex_lbm::steady::run_steady_job(case, steps, tol, target_dir)
        .map_err(|e| CliError::invalid_with("invalid_steady_config", e, Some("case"), None))?;
    let mut conventions = crate::checks::base_conventions(case, "steady");
    conventions.model = "Cartesian steady incompressible SIMPLE FVM".to_string();
    conventions.units = "SI (m, s, kg/m^3, Pa)".to_string();
    let history: Vec<HistoryRow> = res
        .history
        .iter()
        .map(|h| HistoryRow {
            step: h.step,
            residual: h.residual,
            max_speed: h.max_speed,
            mass: 1.0,
            cd: h.cd,
            cl: h.cl,
        })
        .collect();
    logger.log(format!(
        "steady finished iters={} converged={} res={:.3e} mass_imb={:.3e}",
        res.iterations, res.converged, res.residual, res.mass_imbalance_rel
    ));
    Ok(ExecOutcome {
        backend: "Steady-FVM-CPU".to_string(),
        steps_completed: u64::from(res.iterations),
        max_speed: res.max_speed as f32,
        residual: res.residual as f32,
        cd: res.cd as f32,
        cl: res.cl as f32,
        diverged: res.diverged,
        cancelled: false,
        outputs: vec![
            "steady_diagnostics.json".to_string(),
            "steady_surface.json".to_string(),
        ],
        flux_history: Vec::new(),
        force_history: Vec::new(),
        history,
        conventions,
    })
}

fn exec_cht(
    case: &CaseDocument,
    steps: u32,
    tol: f64,
    logger: &Logger,
    target_dir: &Path,
) -> Result<ExecOutcome, CliError> {
    let res = vortex_lbm::cht::run_cht_job(case, steps, tol, target_dir)
        .map_err(|e| CliError::invalid_with("invalid_cht_config", e, Some("case"), None))?;
    let mut conventions = crate::checks::base_conventions(case, "cht");
    conventions.model = "Steady Conjugate Heat Transfer FVM".to_string();
    conventions.units = "SI (m, s, kg/m^3, K, W/m^2)".to_string();
    let history: Vec<HistoryRow> = res
        .history
        .iter()
        .map(|h| HistoryRow {
            step: h.step,
            residual: h.residual,
            max_speed: h.max_speed,
            mass: 1.0,
            cd: 0.0,
            cl: 0.0,
        })
        .collect();
    logger.log(format!(
        "cht finished iters={} converged={} res={:.3e} q_tot={:.3} W",
        res.iterations, res.converged, res.residual, res.total_heat_rate_w
    ));
    Ok(ExecOutcome {
        backend: "CHT-FVM-CPU".to_string(),
        steps_completed: u64::from(res.iterations),
        max_speed: history.last().map(|h| h.max_speed).unwrap_or(0.0),
        residual: res.residual as f32,
        cd: 0.0,
        cl: 0.0,
        diverged: res.diverged,
        cancelled: false,
        outputs: vec![
            "cht_diagnostics.json".to_string(),
            "cht_surface.json".to_string(),
        ],
        flux_history: Vec::new(),
        force_history: Vec::new(),
        history,
        conventions,
    })
}

fn run_cpu_thermal(
    cpu: &mut CpuThermalSolver2D,
    steps: u32,
    budget: &RunBudget,
    pool: &rayon::ThreadPool,
    logger: &Logger,
) -> Result<(ThermalSnapshot2D, bool, bool), CliError> {
    let mut remaining = steps;
    let mut last = cpu.snapshot();
    while remaining > 0 {
        if budget.cancel.load(Ordering::Relaxed) {
            break;
        }
        let batch = remaining.min(250);
        last = pool.install(|| cpu.step(batch));
        remaining -= batch;
        logger.log_quiet(format!("progress step={}", last.step));
        if cpu.diverged {
            break;
        }
    }
    let cancelled =
        budget.cancel.load(Ordering::Relaxed) && last.step < u64::from(steps) && !cpu.diverged;
    Ok((last, cancelled, cpu.diverged))
}

fn write_manifest(
    target_dir: &Path,
    run_id: &str,
    case_id: &str,
    status: &str,
    started_unix: u64,
    budget_summary: &vortex_lbm::BudgetSummary,
) -> Result<(), CliError> {
    let manifest = Manifest {
        schema_version: "1".to_string(),
        job_id: run_id.to_string(),
        case_id: case_id.to_string(),
        pid: process::id(),
        status: status.to_string(),
        started_unix,
        updated_unix: now_unix(),
        output_dir: target_dir.display().to_string(),
        log_file: "logs/solver.log".to_string(),
        result_file: "result.json".to_string(),
        budget: budget_summary.clone(),
    };
    let text = serde_json::to_string_pretty(&manifest)
        .map_err(|e| CliError::Other(format!("failed to serialize manifest.json: {e}")))?;
    atomic_write(
        &target_dir.join("manifest.json"),
        format!("{text}\n").as_bytes(),
    )
}

/// Spawn this binary detached, forwarding the run flags, and print the start
/// record. The child owns the output directory and writes result.json.
fn spawn_detached(args: &RunArgs, run_id: &str, target_dir: &Path) -> Result<i32, CliError> {
    let logs = target_dir.join("logs");
    fs::create_dir_all(&logs)
        .map_err(|e| CliError::Other(format!("failed to create {}: {e}", logs.display())))?;
    let exe = std::env::current_exe()
        .map_err(|e| CliError::Other(format!("failed to locate vortex binary: {e}")))?;
    let mut cmd = process::Command::new(exe);
    cmd.arg("run").arg(&args.input);
    if let Some(steps) = args.steps {
        cmd.args(["--steps", &steps.to_string()]);
    }
    if let Some(avg_from) = args.avg_from {
        cmd.args(["--avg-from", &avg_from.to_string()]);
    }
    cmd.args(["--out", &target_dir.to_string_lossy()]);
    cmd.args(["--run-id", run_id, "--json"]);
    if args.force {
        cmd.arg("--force");
    }
    if args.wait_lock {
        cmd.arg("--wait");
    }
    if let Some(approve) = &args.approve {
        cmd.args(["--approve", approve]);
    }
    if args.allow_outside_envelope {
        cmd.arg("--allow-outside-envelope");
    }
    if let Some(secs) = args.timeout_secs {
        cmd.args(["--timeout-secs", &secs.to_string()]);
    }
    if let Some(backend) = args.budget.backend {
        cmd.args(["--backend", backend.label()]);
    }
    if let Some(duty) = args.budget.gpu_duty {
        cmd.args(["--gpu-duty", &duty.to_string()]);
    }
    if let Some(ms) = args.budget.batch_target_ms {
        cmd.args(["--batch-target-ms", &ms.to_string()]);
    }
    if let Some(threads) = args.budget.threads {
        cmd.args(["--threads", &threads.to_string()]);
    }
    if args.budget.unthrottled {
        cmd.arg("--unthrottled");
    }
    if let Some(bytes) = args.budget.max_mem_bytes {
        cmd.args(["--max-mem", &bytes.to_string()]);
    }
    if let Some(fraction) = args.budget.max_mem_fraction {
        cmd.args(["--max-mem", &format!("{}%", (fraction * 100.0).round())]);
    }
    let stdout = fs::File::create(logs.join("stdout.log"))
        .map_err(|e| CliError::Other(format!("failed to create logs/stdout.log: {e}")))?;
    let stderr = fs::File::create(logs.join("stderr.log"))
        .map_err(|e| CliError::Other(format!("failed to create logs/stderr.log: {e}")))?;
    cmd.stdin(process::Stdio::null())
        .stdout(process::Stdio::from(stdout))
        .stderr(process::Stdio::from(stderr));
    let mut child = cmd
        .spawn()
        .map_err(|e| CliError::Other(format!("failed to spawn detached run: {e}")))?;
    let child_pid = child.id();
    // Wait briefly for the child to record its manifest (started) or to exit
    // with an error, so an immediate refusal such as gpu_busy is reported to
    // the caller instead of a false "started" success. A child that is waiting
    // for the GPU lock (--wait) may legitimately take longer; report started
    // once the short probe expires.
    let manifest = target_dir.join("manifest.json");
    let probe_until = Instant::now() + Duration::from_secs(3);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout_text = fs::read_to_string(logs.join("stdout.log")).unwrap_or_default();
                if !status.success() {
                    if let Ok(payload) =
                        serde_json::from_str::<crate::contract::ErrorPayload>(stdout_text.trim())
                    {
                        return Err(cli_error_from_payload(payload));
                    }
                    let stderr_text =
                        fs::read_to_string(logs.join("stderr.log")).unwrap_or_default();
                    return Err(CliError::Other(format!(
                        "detached run failed to start (exit {:?}): {}{}",
                        status.code(),
                        stdout_text.trim(),
                        stderr_text.trim()
                    )));
                }
                break;
            }
            Ok(None) => {
                if manifest.exists() || Instant::now() >= probe_until {
                    break;
                }
            }
            Err(e) => {
                return Err(CliError::Other(format!("failed to poll detached run: {e}")));
            }
        }
        thread::sleep(Duration::from_millis(25));
    }
    let payload = serde_json::json!({
        "run_id": run_id,
        "job_id": run_id,
        "pid": child_pid,
        "status": "started",
        "output_dir": target_dir.display().to_string(),
        "result": target_dir.join("result.json").display().to_string(),
        "log": target_dir.join("logs/solver.log").display().to_string(),
    });
    println!("{}", compact_json(&payload)?);
    Ok(EXIT_OK)
}

fn cli_error_from_payload(payload: crate::contract::ErrorPayload) -> CliError {
    let e = payload.error;
    match e.exit_code {
        2 => CliError::invalid_with(&e.code, e.message, e.field.as_deref(), e.hint),
        4 => CliError::Resource {
            code: e.code,
            message: e.message,
            field: e.field,
            hint: e.hint,
        },
        3 => CliError::Diverged {
            message: e.message,
            hint: e.hint,
        },
        5 => CliError::Cancelled {
            message: e.message,
            hint: e.hint,
        },
        _ => CliError::Other(e.message),
    }
}

fn print_run_payload(
    doc: &ResultDocument,
    reused: bool,
    input: &Path,
    steps: u32,
    target_dir: &Path,
    json: bool,
) -> Result<(), CliError> {
    if json {
        let sat = doc
            .deliverables
            .iter()
            .filter(|d| d.status == "satisfied")
            .count();
        let not_sat = doc
            .deliverables
            .iter()
            .filter(|d| d.status == "not_satisfied")
            .count();
        let blocked = doc
            .deliverables
            .iter()
            .filter(|d| d.status == "blocked")
            .count();
        let checks_passed = doc.verification.checks.iter().filter(|c| c.passed).count();
        let checks_failed = doc.verification.checks.len() - checks_passed;
        let first_failed_check = doc
            .verification
            .checks
            .iter()
            .find(|c| !c.passed)
            .map(|c| c.code.clone());
        let diagnostics: Vec<&str> = doc
            .diagnostics
            .iter()
            .take(8)
            .map(|d| d.code.as_str())
            .collect();
        let mut next: Vec<serde_json::Value> = Vec::new();
        if doc.verification.verdict != "converged" {
            let next_steps = steps
                .saturating_mul(2)
                .max(steps.saturating_add(1))
                .min(1_000_000);
            next.push(serde_json::json!({
                "cmd": format!("vortex plan {} --steps {} --json", input.display(), next_steps),
                "why": "increase the step budget and approve a new plan"
            }));
            next.push(serde_json::json!({
                "cmd": format!("vortex show {} --detail checks --json", target_dir.display()),
                "why": "inspect failing checks and diagnostics"
            }));
        }
        next.push(serde_json::json!({
            "cmd": format!("vortex report {} --json", target_dir.display()),
            "why": "write the deterministic run report"
        }));
        let stdout_summary = serde_json::json!({
            "schema_version": "2",
            "job_id": doc.summary.job_id,
            "case_id": doc.summary.case_id,
            "status": doc.summary.status,
            "execution_outcome": doc.execution_outcome,
            "exit_code": doc.summary.exit_code,
            "backend": doc.summary.backend,
            "steps_requested": doc.summary.steps_requested,
            "steps_completed": doc.summary.steps_completed,
            "elapsed_ms": doc.summary.elapsed_ms,
            "steps_per_sec": doc.summary.steps_per_sec,
            "max_speed": doc.summary.max_speed,
            "residual": doc.summary.residual,
            "cd": doc.summary.cd,
            "cl": doc.summary.cl,
            "verification_verdict": doc.verification.verdict,
            "steady_or_oscillatory": doc.verification.steady_or_oscillatory,
            "checks_passed": checks_passed,
            "checks_failed": checks_failed,
            "first_failed_check": first_failed_check,
            "diagnostics_count": doc.diagnostics.len(),
            "diagnostics": diagnostics,
            "deliverables": {"satisfied": sat, "not_satisfied": not_sat, "blocked": blocked},
            "approved": doc.provenance.as_ref().and_then(|p| p.approval.as_ref()).is_some(),
            "reused": reused,
            "output_dir": doc.summary.output_dir,
            "artifacts": doc.outputs,
            "result_file": "result.json",
            "history_file": "history.jsonl",
            "timed_out": doc.timed_out,
            "next": next,
        });
        println!("{}", compact_json(&stdout_summary)?);
    } else {
        match doc.summary.status.as_str() {
            "ok" => println!(
                "Completed '{}' via {} in {} ms ({} steps, max_speed={:.4}, cd={:.4}, cl={:.4})",
                doc.summary.case_id,
                doc.summary.backend,
                doc.summary.elapsed_ms,
                doc.summary.steps_completed,
                doc.summary.max_speed,
                doc.summary.cd,
                doc.summary.cl
            ),
            "diverged" => println!(
                "Diverged '{}' via {} at step {} after {} ms (max_speed={:.4e})",
                doc.summary.case_id,
                doc.summary.backend,
                doc.summary.steps_completed,
                doc.summary.elapsed_ms,
                doc.summary.max_speed
            ),
            "cancelled" => println!(
                "Cancelled '{}' via {} at step {} after {} ms",
                doc.summary.case_id,
                doc.summary.backend,
                doc.summary.steps_completed,
                doc.summary.elapsed_ms
            ),
            _ => {}
        }
        if reused {
            println!("Reused existing completed run (same approved plan)");
        }
        println!("Outputs written to {}", target_dir.display());
    }
    Ok(())
}

/// Entry point for `vortex run`.
pub fn run(args: &RunArgs) -> Result<i32, CliError> {
    let args = {
        let mut effective = args.clone();
        effective.json = crate::contract::json_output(effective.json);
        effective
    };
    let args = &args;
    let mut input = load_input(&args.input)?;
    if let Some(analysis) = &args.analysis_override {
        input.analysis = analysis.to_ascii_lowercase();
    }
    let report = validate_input(&input);
    if !report.valid {
        let first = &report.errors[0];
        return Err(CliError::invalid_with(
            &first.code,
            first.message.clone(),
            first.field.as_deref(),
            first.hint.clone(),
        ));
    }
    let warnings: Vec<String> = report
        .warnings
        .iter()
        .map(|w| format!("{}: {}", w.code, w.message))
        .collect();
    let case = input.case.clone();
    let steps = args.steps.or(input.steps).unwrap_or(1000);
    if steps == 0 || steps > 1_000_000 {
        return Err(CliError::invalid_with(
            "steps_out_of_range",
            format!("steps {steps} out of range [1, 1000000]"),
            Some("steps"),
            None,
        ));
    }
    let avg_from = args.avg_from.or(input.avg_from).unwrap_or(0);
    let timeout_secs = args.timeout_secs.or(input.timeout_secs);
    let kind = solver_kind(&input);
    let budget = resolve_budget(&input, &args.budget)?;
    validate_backend_capabilities(&input, kind, &budget)?;
    let system = probe_system();
    let budget_summary = budget.summary(system.physical_cpus, system.available_ram_bytes);
    let est = estimate_for_input(&input, kind, &budget, avg_from);
    memory_check(&est, &budget, &system)?;
    let allow_outside = input.allow_outside_envelope || args.allow_outside_envelope;
    let mut envelope = resolve_envelope(&input.analysis, &case);
    envelope.override_used = allow_outside && envelope.status == "outside_validated_envelope";
    if envelope.status == "outside_validated_envelope" && !allow_outside {
        return Err(CliError::resource(
            "outside_validated_envelope",
            envelope.reason.clone(),
            Some(format!(
                "the declared envelope is {}; set allow_outside_envelope true in the job or pass --allow-outside-envelope, then re-run plan and approve the new hash",
                envelope.limits
            )),
        ));
    }
    let plan_spec = build_plan_spec(
        &case,
        &input.analysis,
        steps,
        avg_from,
        timeout_secs,
        args.out_dir.as_deref(),
        &budget,
        allow_outside,
        args.force,
    );
    let expected_hash = plan_hash(&plan_spec)?;
    match args.approve.as_deref() {
        None => {
            return Err(CliError::resource(
                "approval_required",
                "run requires explicit engineer approval tied to the exact resolved plan",
                Some(format!(
                    "run `vortex plan {} --json`, review the plan, then pass --approve <plan_hash>",
                    args.input.display()
                )),
            ));
        }
        Some(given) if given != expected_hash => {
            return Err(CliError::resource(
                "approval_mismatch",
                format!("approval '{given}' does not match the resolved plan hash {expected_hash}"),
                Some("the case, steps, budget, backend, analysis, output path, force flag or envelope override changed; run `vortex plan` again and approve the new hash".to_string()),
            ));
        }
        Some(_) => {}
    }
    let approval = Some(ApprovalRecord {
        plan_hash: expected_hash.clone(),
        case_hash: case_hash(&case),
        approved_at_unix: now_unix(),
        approval_method: "--approve".to_string(),
    });
    let prefer_gpu = prefers_gpu_for(kind, &case, budget.backend);

    let deterministic_id = format!(
        "{}-{}",
        safe_case_token(&case.id),
        &expected_hash[..expected_hash.len().min(12)]
    );
    let run_id = match &args.run_id {
        Some(id) => {
            if !is_safe_run_id(id) {
                return Err(CliError::invalid_with(
                    "invalid_run_id",
                    format!("invalid run id '{id}'"),
                    Some("run_id"),
                    Some("use ASCII letters, digits, '-' and '_'".to_string()),
                ));
            }
            id.clone()
        }
        None => deterministic_id.clone(),
    };
    let target_dir = args
        .out_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from("runs").join(&run_id));

    // Idempotent default run: when no explicit output path or run id was
    // given and the same plan already finished in its deterministic directory,
    // return the existing result instead of recomputing it.
    if !args.detach
        && args.out_dir.is_none()
        && args.run_id.is_none()
        && target_dir.join("result.json").exists()
    {
        let doc = read_result_file(&target_dir.join("result.json"))?;
        let same_plan = doc
            .provenance
            .as_ref()
            .and_then(|p| p.approval.as_ref())
            .map(|a| a.plan_hash == expected_hash)
            .unwrap_or(false);
        if same_plan {
            print_run_payload(&doc, true, &args.input, steps, &target_dir, args.json)?;
            return Ok(doc.summary.exit_code);
        }
    }

    prepare_output_dir(&target_dir, args.force)?;

    if args.detach {
        return spawn_detached(args, &run_id, &target_dir);
    }

    fs::create_dir_all(target_dir.join("logs")).map_err(|e| {
        CliError::Other(format!(
            "failed to create {}: {e}",
            target_dir.join("logs").display()
        ))
    })?;
    let log_path = target_dir.join("logs/solver.log");
    let logger = Logger::new(&log_path, !args.json)?;
    logger.log(format!(
        "vortex run id={run_id} case={} analysis={} steps={steps}",
        case.id, input.analysis
    ));
    logger.log(format!(
        "budget: backend={} gpu_duty={:.2} batch_target_ms={} threads={} max_mem={} unthrottled={}",
        budget.backend.label(),
        budget.duty(),
        budget.batch_target_ms(),
        budget_summary.effective_threads,
        format_bytes(budget_summary.max_memory_bytes),
        budget.unthrottled
    ));
    logger.log(format!(
        "estimate: {} ({} bytes/node, fixed {}) cap {}; verdict fits",
        format_bytes(est.estimated_bytes),
        est.bytes_per_node,
        format_bytes(est.fixed_overhead_bytes),
        format_bytes(budget_summary.max_memory_bytes)
    ));

    // Install cancellation handlers and the timeout thread before waiting for
    // the GPU lock, so a queued --wait run still obeys --timeout-secs and
    // SIGINT while it waits.
    let timeout_start = Instant::now();
    let done = Arc::new(AtomicBool::new(false));
    let timed_out = Arc::new(AtomicBool::new(false));
    #[cfg(unix)]
    {
        for signal in [libc::SIGINT, libc::SIGTERM] {
            let flag = budget.cancel.clone();
            // The handler only stores to an atomic flag, which is
            // async-signal-safe; no allocation or locks run in signal context.
            let _ = unsafe {
                signal_hook_registry::register(signal, move || {
                    flag.store(true, Ordering::Relaxed);
                })
            };
        }
    }
    #[cfg(not(unix))]
    {
        // Portable fallback: no OS signal registration in this build.
    }
    if let Some(secs) = timeout_secs {
        let deadline = timeout_start + Duration::from_secs(secs);
        let cancel = budget.cancel.clone();
        let done = done.clone();
        let timed_out = timed_out.clone();
        thread::spawn(move || {
            while Instant::now() < deadline {
                if done.load(Ordering::Relaxed) || cancel.load(Ordering::Relaxed) {
                    return;
                }
                thread::sleep(Duration::from_millis(50));
            }
            if !done.load(Ordering::Relaxed) {
                timed_out.store(true, Ordering::Relaxed);
                cancel.store(true, Ordering::Relaxed);
            }
        });
    }
    let lock_deadline = timeout_secs.map(|secs| timeout_start + Duration::from_secs(secs));
    let _gpu_lock: Option<GpuLock> = if gpu_lock_needed(kind, &case, budget.backend) {
        let lock_path = GpuLock::default_path();
        let lock = if args.wait_lock {
            logger.log(format!("waiting for GPU lock {}", lock_path.display()));
            GpuLock::acquire_wait_until(&lock_path, &budget.cancel, lock_deadline)
        } else {
            GpuLock::try_acquire(&lock_path)
        };
        match lock {
            Ok(lock) => {
                logger.log(format!("gpu lock acquired {}", lock_path.display()));
                Some(lock)
            }
            Err(err @ LockError::Busy { .. }) => {
                return Err(CliError::resource(
                    "gpu_busy",
                    err.to_string(),
                    Some("rerun with --wait, or wait for the holder to finish".to_string()),
                ));
            }
            Err(LockError::Cancelled) => {
                return Err(CliError::Cancelled {
                    message: "cancelled or timed out while waiting for the GPU lock".to_string(),
                    hint: Some("rerun with a larger --timeout-secs or without --wait".to_string()),
                });
            }
            Err(e) => return Err(CliError::Other(e.to_string())),
        }
    } else {
        None
    };

    let started_unix = now_unix();
    write_manifest(
        &target_dir,
        &run_id,
        &case.id,
        "running",
        started_unix,
        &budget_summary,
    )?;
    let resolved = resolved_job(&run_id, &input, steps, timeout_secs, &budget, avg_from);
    let resolved_text = serde_json::to_string_pretty(&resolved)
        .map_err(|e| CliError::Other(format!("failed to serialize job.json: {e}")))?;
    let job_file = target_dir.join("job.json");
    atomic_write(&job_file, format!("{resolved_text}\n").as_bytes())?;

    let threads = budget_summary.effective_threads;
    let pool = build_cpu_pool(threads).map_err(CliError::Other)?;
    let start = Instant::now();
    let plan_hash_str = approval
        .as_ref()
        .map(|a| a.plan_hash.as_str())
        .unwrap_or("");
    let outcome = match kind {
        SolverKind::Lbm if case.dimension == Dimension::D2 => exec_lbm_2d_with_ckpt(
            &case,
            steps,
            prefer_gpu,
            &budget,
            &pool,
            &logger,
            &target_dir,
            plan_hash_str,
            None,
        )?,
        SolverKind::Lbm => exec_lbm_3d_with_ckpt(
            &case,
            steps,
            avg_from,
            prefer_gpu,
            &budget,
            &pool,
            &logger,
            &target_dir,
            plan_hash_str,
            None,
            0,
        )?,
        SolverKind::Compressible => {
            exec_compressible_3d(&case, steps, &budget, &pool, &logger, &target_dir)?
        }
        SolverKind::Thermal => exec_thermal_2d(
            &case,
            steps,
            prefer_gpu,
            &budget,
            &pool,
            &logger,
            &target_dir,
        )?,
        SolverKind::Rans => {
            let tol = input
                .checks
                .as_ref()
                .and_then(|c| c.residual_tol)
                .or_else(|| case.checks.as_ref().and_then(|c| c.residual_tol))
                .unwrap_or(1e-3);
            exec_rans_2d(
                &input,
                &case,
                steps,
                tol,
                &budget,
                &logger,
                &target_dir,
                plan_hash_str,
                None,
            )?
        }
        SolverKind::Steady => {
            let tol = input
                .checks
                .as_ref()
                .and_then(|c| c.residual_tol)
                .or_else(|| case.checks.as_ref().and_then(|c| c.residual_tol))
                .unwrap_or(1e-3);
            exec_steady(&case, steps, tol, &logger, &target_dir)?
        }
        SolverKind::Cht => {
            let tol = input
                .checks
                .as_ref()
                .and_then(|c| c.residual_tol)
                .or_else(|| case.checks.as_ref().and_then(|c| c.residual_tol))
                .unwrap_or(1e-3);
            exec_cht(&case, steps, tol, &logger, &target_dir)?
        }
    };
    done.store(true, Ordering::Relaxed);
    drop(_gpu_lock);
    let elapsed_ms = start.elapsed().as_millis() as u64;
    let timed_out_flag = timed_out.load(Ordering::Relaxed);
    let cancelled =
        outcome.cancelled || (timed_out_flag && outcome.steps_completed < u64::from(steps));
    let status = if outcome.diverged {
        "diverged"
    } else if cancelled {
        "cancelled"
    } else {
        "ok"
    };
    let exit_code = match status {
        "ok" => EXIT_OK,
        "diverged" => EXIT_DIVERGED,
        "cancelled" => EXIT_CANCELLED,
        _ => crate::contract::EXIT_ERROR,
    };
    let steps_per_sec = if elapsed_ms > 0 {
        outcome.steps_completed as f64 / (elapsed_ms as f64 / 1000.0)
    } else {
        0.0
    };
    let mut outputs = outcome.outputs.clone();
    if kind != SolverKind::Thermal {
        write_run_meta(
            &target_dir,
            &case,
            &outcome,
            steps,
            u128::from(elapsed_ms),
            &mut outputs,
        )?;
    }
    let history_text = history_to_jsonl(&outcome.history)?;
    atomic_write(&target_dir.join("history.jsonl"), history_text.as_bytes())?;
    outputs.push("history.jsonl".to_string());
    let plots = write_history_plots(&outcome.history, &target_dir);
    for plot in &plots {
        if plot.status == "ok" {
            outputs.push(plot.path.clone());
        }
    }
    let policy = crate::checks::resolve_policy(&case, input.checks.as_ref(), &input.analysis);
    let peak_rss = peak_rss_bytes();
    let (mut verification, mut diagnostics) = evaluate_verification(&VerificationInputs {
        steps_requested: steps,
        steps_completed: outcome.steps_completed,
        diverged: outcome.diverged,
        cancelled,
        max_speed: outcome.max_speed,
        residual: outcome.residual,
        history: &outcome.history,
        policy,
        backend_used: &outcome.backend,
        backend_requested: budget.backend.label(),
    });
    // For steady RANS, early convergence before `steps_requested` satisfies step_limit.
    let mut rans_diagnostics_json: Option<serde_json::Value> = None;
    let mut metrics = std::collections::HashMap::new();
    metrics.insert("residual".to_string(), outcome.residual as f64);
    metrics.insert("max_speed".to_string(), outcome.max_speed as f64);
    metrics.insert("cd".to_string(), outcome.cd as f64);
    metrics.insert("cl".to_string(), outcome.cl as f64);
    if kind == SolverKind::Steady {
        if let Ok(raw_diag) = fs::read_to_string(target_dir.join("steady_diagnostics.json")) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw_diag) {
                if val.get("converged").and_then(|v| v.as_bool()) == Some(true) {
                    for chk in &mut verification.checks {
                        if chk.code == "step_limit" || chk.code == "force_convergence" {
                            chk.passed = true;
                        }
                    }
                    if verification.checks.iter().all(|c| c.passed) {
                        verification.verdict = "converged".to_string();
                    }
                }
                if let Some(imb) = val.get("mass_imbalance_rel").and_then(|v| v.as_f64()) {
                    metrics.insert("mass_imbalance_rel".to_string(), imb);
                    for chk in &mut verification.checks {
                        if chk.code == "mass_balance" {
                            chk.value = imb;
                            chk.passed = imb.is_finite() && imb <= chk.threshold;
                            chk.detail = format!("steady inlet/outlet mass imbalance {imb:.3e}");
                        }
                    }
                    if !verification
                        .checks
                        .iter()
                        .all(|c| c.code != "mass_balance" || c.passed)
                    {
                        verification.verdict = "failed_checks".to_string();
                    }
                }
            }
        }
    }
    if kind == SolverKind::Cht {
        if let Ok(raw_diag) = fs::read_to_string(target_dir.join("cht_diagnostics.json")) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw_diag) {
                if val.get("converged").and_then(|v| v.as_bool()) == Some(true) {
                    for chk in &mut verification.checks {
                        if chk.code == "step_limit" || chk.code == "force_convergence" {
                            chk.passed = true;
                        }
                    }
                    if verification.checks.iter().all(|c| c.passed) {
                        verification.verdict = "converged".to_string();
                    }
                }
                for key in [
                    "energy_imbalance_rel",
                    "t_min_k",
                    "t_max_k",
                    "total_heat_rate_w",
                ] {
                    if let Some(num) = val.get(key).and_then(|v| v.as_f64()) {
                        metrics.insert(key.to_string(), num);
                    }
                }
            }
        }
    }
    if kind == SolverKind::Rans {
        if let Ok(raw_diag) = fs::read_to_string(target_dir.join("rans_diagnostics.json")) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw_diag) {
                if val.get("converged").and_then(|v| v.as_bool()) == Some(true) {
                    for chk in &mut verification.checks {
                        if chk.code == "step_limit" {
                            chk.passed = true;
                            chk.detail = "converged early before max iterations".to_string();
                        }
                        if chk.code == "force_convergence"
                            && outcome.cd.is_finite()
                            && outcome.cl.is_finite()
                        {
                            chk.passed = true;
                        }
                    }
                    if (verification.verdict == "not_converged"
                        || verification.verdict == "indeterminate")
                        && verification.checks.iter().all(|c| c.passed)
                    {
                        verification.verdict = "converged".to_string();
                    }
                }
                for key in [
                    "y_plus_min",
                    "y_plus_mean",
                    "y_plus_max",
                    "eddy_viscosity_ratio_mean",
                    "eddy_viscosity_ratio_max",
                    "net_mass_imbalance_rel",
                    "reattachment_x_over_h",
                    "iterations",
                ] {
                    if let Some(num) = val.get(key).and_then(|v| v.as_f64()) {
                        metrics.insert(key.to_string(), num);
                    }
                }
                if let Some(imb) = val.get("net_mass_imbalance_rel").and_then(|v| v.as_f64()) {
                    for chk in &mut verification.checks {
                        if chk.code == "mass_balance" {
                            chk.value = imb;
                            chk.passed = imb.is_finite() && imb <= chk.threshold;
                            chk.detail = format!("boundary net mass imbalance {imb:.3e}");
                        }
                    }
                    if !verification
                        .checks
                        .iter()
                        .all(|c| c.code != "mass_balance" || c.passed)
                    {
                        verification.verdict = "failed_checks".to_string();
                    }
                }
                if let Some(yp_max) = val.get("y_plus_max").and_then(|v| v.as_f64()) {
                    if yp_max > 300.0 {
                        diagnostics.push(Diagnostic {
                            code: "rans_y_plus_warning".to_string(),
                            severity: "warning".to_string(),
                            message: format!(
                                "wall y+ max {:.1} exceeds recommended log-law ceiling (300)",
                                yp_max
                            ),
                            evidence: Vec::new(),
                            suggested_actions: vec![crate::contract::SuggestedAction {
                                action: "refine near-wall mesh spacing".to_string(),
                                rationale: "high y+ reduces wall-function accuracy".to_string(),
                                command: None,
                            }],
                        });
                    }
                }
                rans_diagnostics_json = Some(val);
            }
        }
    }
    let acceptance_results =
        crate::checks::evaluate_acceptance_criteria(&input.acceptance_criteria, &metrics);
    let acceptance_failed = acceptance_results.iter().any(|a| a.status == "fail");
    if acceptance_failed {
        diagnostics.push(Diagnostic {
            code: "acceptance_failed".to_string(),
            severity: "error".to_string(),
            message: "one or more acceptance_criteria failed".to_string(),
            evidence: Vec::new(),
            suggested_actions: vec![crate::contract::SuggestedAction {
                action: "inspect acceptance_results in result.json".to_string(),
                rationale: "computed metric fell outside declared acceptance bounds".to_string(),
                command: None,
            }],
        });
    }
    let mut exit_code = exit_code;
    if status == "ok" && (verification.verdict == "failed_checks" || acceptance_failed) {
        exit_code = crate::contract::EXIT_VERIFICATION_FAILED;
        diagnostics.push(Diagnostic {
            code: "verification_failed".to_string(),
            severity: "error".to_string(),
            message: "mandatory verification or acceptance check failed (exit 8)".to_string(),
            evidence: Vec::new(),
            suggested_actions: vec![crate::contract::SuggestedAction {
                action: "run vortex show <run_id> --detail checks --json".to_string(),
                rationale: "inspect failed checks before trusting outputs".to_string(),
                command: None,
            }],
        });
    }
    if envelope.override_used {
        diagnostics.push(Diagnostic {
            code: "outside_envelope_override".to_string(),
            severity: "warning".to_string(),
            message: format!(
                "run executed outside the declared validated envelope with recorded override: {}",
                envelope.reason
            ),
            evidence: Vec::new(),
            suggested_actions: vec![crate::contract::SuggestedAction {
                action: "treat the result as outside the validated envelope".to_string(),
                rationale: "allow_outside_envelope was set".to_string(),
                command: None,
            }],
        });
    }
    if outcome.backend.to_ascii_lowercase().contains("declined") {
        diagnostics.push(Diagnostic {
            code: "backend_declined".to_string(),
            severity: "warning".to_string(),
            message: format!("GPU backend was requested but declined; ran on {}", outcome.backend),
            evidence: Vec::new(),
            suggested_actions: vec![crate::contract::SuggestedAction {
                action: "use --backend cpu explicitly or adjust the case (LES or channel flow on 2D is CPU only)".to_string(),
                rationale: "WGSL kernel declines LES and channel-flow outlet cases".to_string(),
                command: None,
            }],
        });
    }
    let mut conventions = outcome.conventions.clone();
    conventions.notes.push(format!(
        "boundary mapping: {}",
        crate::job::boundary_mapping_summary(&case)
    ));
    conventions.notes.push(format!(
        "verification criterion: {}",
        verification.criterion
    ));
    if let Some(win) = verification.averaging_window {
        conventions.notes.push(format!(
            "force averaging window: steps {} to {}",
            win[0], win[1]
        ));
    }
    if outputs.iter().any(|o| o == "snapshot_3d.bin") && !outputs.iter().any(|o| o == "fields.json")
    {
        let nx = u64::from(case.grid.nx.max(1));
        let ny = u64::from(case.grid.ny.max(1));
        let nz = u64::from(case.grid.nz.max(1));
        let points = nx * ny * nz;
        let header_bytes = 24u64;
        let field_bytes = points * 4;
        let expected_bytes = header_bytes + 6 * field_bytes + points;
        let fields_meta = serde_json::json!({
            "schema_version": "2",
            "files": [{
                "path": "snapshot_3d.bin",
                "format": "V3D1",
                "dtype": "f32le",
                "endianness": "little",
                "shape": [nx, ny, nz],
                "index_order": "x_fastest",
                "header_bytes": header_bytes,
                "fields": ["u", "v", "w", "speed", "rho", "pressure"],
                "field_bytes": field_bytes,
                "solid_offset": header_bytes + 6 * field_bytes,
                "solid_dtype": "u8",
                "points": points,
                "bytes": expected_bytes,
                "units": conventions.units.clone()
            }]
        });
        let meta_text = serde_json::to_string_pretty(&fields_meta)
            .map_err(|e| CliError::Other(format!("failed to serialize fields.json: {e}")))?;
        atomic_write(
            &target_dir.join("fields.json"),
            format!("{meta_text}\n").as_bytes(),
        )?;
        outputs.push("fields.json".to_string());
    }
    let deliverables = evaluate_deliverables(
        &input.deliverables,
        input.objective.as_deref(),
        &outputs,
        &verification,
        &plots,
        &outcome.history,
    );
    let mut artifact_paths: Vec<String> = outputs.clone();
    artifact_paths.push("job.json".to_string());
    artifact_paths.sort();
    artifact_paths.dedup();
    let mut artifacts: Vec<ArtifactRecord> = Vec::new();
    for rel in artifact_paths {
        let path = target_dir.join(&rel);
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let Ok(sha256) = sha256_file(&path) else {
            continue;
        };
        artifacts.push(ArtifactRecord {
            path: rel.clone(),
            bytes: meta.len(),
            sha256,
            kind: artifact_kind(&rel).to_string(),
        });
    }
    let job_hash = crate::checks::sha256_hex(resolved_text.as_bytes());
    let provenance = Provenance {
        cli_version: env!("CARGO_PKG_VERSION").to_string(),
        schema_version: "1".to_string(),
        source_revision: crate::checks::source_revision(),
        case_hash: case_hash(&case),
        job_hash,
        analysis: input.analysis.clone(),
        backend_requested: budget.backend.label().to_string(),
        backend_used: outcome.backend.clone(),
        approval: approval.clone(),
        started_unix,
        finished_unix: now_unix(),
        elapsed_ms,
        peak_rss_bytes: peak_rss,
        duty_cycle: budget.duty(),
        unthrottled: budget.unthrottled,
        budget: budget_summary.clone(),
        history_file: "history.jsonl".to_string(),
        determinism:
            "pacing inserts idle time only; snapshots are byte-identical across duty cycles"
                .to_string(),
        envelope: envelope.clone(),
    };
    let execution_outcome = match status {
        "ok" => "completed",
        other => other,
    }
    .to_string();
    let summary = RunSummary {
        job_id: run_id.clone(),
        case_id: case.id.clone(),
        status: status.to_string(),
        exit_code,
        backend: outcome.backend.clone(),
        dimension: match case.dimension {
            Dimension::D2 => 2,
            Dimension::D3 => 3,
        },
        grid: grid_for_summary(&case),
        steps_requested: steps,
        steps_completed: outcome.steps_completed,
        elapsed_ms,
        steps_per_sec,
        max_speed: outcome.max_speed,
        residual: outcome.residual,
        cd: outcome.cd,
        cl: outcome.cl,
        diverged: outcome.diverged,
        cancelled,
        output_dir: target_dir.display().to_string(),
        budget: budget_summary.clone(),
    };
    let confidence = ConfidenceReport {
        verdict: verification.verdict.clone(),
        limiting_checks: verification
            .checks
            .iter()
            .filter(|c| !c.passed)
            .map(|c| c.code.clone())
            .collect(),
        unresolved_warnings: diagnostics
            .iter()
            .filter(|d| d.severity == "warning")
            .map(|d| d.code.clone())
            .collect(),
        grid_convergence: "not_assessed".to_string(),
        benchmark_status: "not_assessed".to_string(),
        envelope_status: envelope.status.clone(),
        model_limits: envelope.limits.clone(),
        recorded_overrides: verification.policy.overrides.clone(),
    };
    let doc = ResultDocument {
        schema_version: "2".to_string(),
        summary,
        peak_rss_bytes: peak_rss,
        warnings: warnings.clone(),
        outputs,
        artifacts,
        log_file: Some("logs/solver.log".to_string()),
        timed_out: timed_out_flag,
        job_file: Some(job_file.display().to_string()),
        started_unix,
        execution_outcome,
        verification,
        confidence: Some(confidence),
        history_file: Some("history.jsonl".to_string()),
        conventions: Some(conventions),
        deliverables,
        diagnostics,
        provenance: Some(provenance),
        plots,
        objective: input.objective.clone(),
        envelope: envelope.clone(),
        acceptance_results,
        rans_diagnostics: rans_diagnostics_json,
    };
    let result_text = serde_json::to_string_pretty(&doc)
        .map_err(|e| CliError::Other(format!("failed to serialize result.json: {e}")))?;
    atomic_write(
        &target_dir.join("result.json"),
        format!("{result_text}\n").as_bytes(),
    )?;
    write_manifest(
        &target_dir,
        &run_id,
        &case.id,
        status,
        started_unix,
        &budget_summary,
    )?;
    logger.log(format!(
        "finished status={status} steps={} elapsed_ms={elapsed_ms} backend={}",
        outcome.steps_completed, outcome.backend
    ));

    print_run_payload(&doc, false, &args.input, steps, &target_dir, args.json)?;
    Ok(exit_code)
}

pub fn resume_run(target: &str, approve: Option<&str>, json: bool) -> Result<i32, CliError> {
    let target_dir = crate::find_run_dir(target)?;
    let (meta, payload) = crate::checkpoint::load_checkpoint(&target_dir)?;

    let provided = approve.ok_or_else(|| {
        CliError::resource(
            "approval_required",
            "resuming from checkpoint requires --approve <plan_hash>",
            Some(format!(
                "run `vortex resume {target} --approve {} --json`",
                meta.plan_hash
            )),
        )
    })?;
    if provided != meta.plan_hash {
        return Err(CliError::resource(
            "approval_mismatch",
            format!(
                "approval hash '{provided}' does not match checkpoint plan_hash '{}'",
                meta.plan_hash
            ),
            Some(format!(
                "run `vortex resume {target} --approve {} --json`",
                meta.plan_hash
            )),
        ));
    }

    let job_file = target_dir.join("job.json");
    let input = load_input(&job_file)?;
    let case = input.case.clone();
    let kind = solver_kind(&input);
    let budget = resolve_budget(&input, &crate::BudgetFlags::default())?;
    let system = probe_system();
    let budget_summary = budget.summary(system.physical_cpus, system.available_ram_bytes);
    let pool = build_cpu_pool(budget_summary.effective_threads).map_err(CliError::Other)?;
    let prefer_gpu = prefers_gpu_for(kind, &case, budget.backend);
    let logger = Logger::new(&target_dir.join("logs/solver.log"), false)?;
    logger.log(format!(
        "resuming from checkpoint step={} target_steps={}",
        meta.step, meta.steps_requested
    ));

    let started_unix = now_unix();
    let start = Instant::now();
    let prior_history = crate::checks::parse_history_file(&target_dir.join("history.jsonl"));
    let steps = meta.steps_requested;
    let avg_from = meta.avg_from;

    let mut outcome = match &payload {
        crate::checkpoint::CheckpointPayload::Lbm2D(st) => exec_lbm_2d_with_ckpt(
            &case,
            steps,
            prefer_gpu,
            &budget,
            &pool,
            &logger,
            &target_dir,
            &meta.plan_hash,
            Some(st),
        )?,
        crate::checkpoint::CheckpointPayload::Lbm3D { state, avg } => exec_lbm_3d_with_ckpt(
            &case,
            steps,
            avg_from,
            prefer_gpu,
            &budget,
            &pool,
            &logger,
            &target_dir,
            &meta.plan_hash,
            Some((state, avg.as_ref())),
            meta.avg_count,
        )?,
        crate::checkpoint::CheckpointPayload::Rans2D(st) => {
            let tol = input
                .checks
                .as_ref()
                .and_then(|c| c.residual_tol)
                .or_else(|| case.checks.as_ref().and_then(|c| c.residual_tol))
                .unwrap_or(1e-3);
            exec_rans_2d(
                &input,
                &case,
                steps,
                tol,
                &budget,
                &logger,
                &target_dir,
                &meta.plan_hash,
                Some(st),
            )?
        }
    };

    // Merge prior history rows with newly appended rows, deduplicated by step
    if !prior_history.is_empty() {
        let mut merged = Vec::new();
        for row in prior_history {
            if row.step <= meta.step {
                merged.push(row);
            }
        }
        for row in outcome.history {
            if row.step > meta.step || merged.is_empty() {
                merged.push(row);
            }
        }
        outcome.history = merged;
    }

    let elapsed_ms = start.elapsed().as_millis() as u64;
    let status = if outcome.diverged {
        "diverged"
    } else if outcome.cancelled {
        "cancelled"
    } else {
        "ok"
    };
    let mut exit_code = match status {
        "ok" => EXIT_OK,
        "diverged" => EXIT_DIVERGED,
        "cancelled" => EXIT_CANCELLED,
        _ => crate::contract::EXIT_ERROR,
    };

    let mut outputs = outcome.outputs.clone();
    let history_text = history_to_jsonl(&outcome.history)?;
    atomic_write(&target_dir.join("history.jsonl"), history_text.as_bytes())?;
    outputs.push("history.jsonl".to_string());
    let plots = write_history_plots(&outcome.history, &target_dir);
    for plot in &plots {
        if plot.status == "ok" {
            outputs.push(plot.path.clone());
        }
    }

    let policy = crate::checks::resolve_policy(&case, input.checks.as_ref(), &input.analysis);
    let (mut verification, diagnostics) = evaluate_verification(&VerificationInputs {
        steps_requested: steps,
        steps_completed: outcome.steps_completed,
        diverged: outcome.diverged,
        cancelled: outcome.cancelled,
        max_speed: outcome.max_speed,
        residual: outcome.residual,
        history: &outcome.history,
        policy,
        backend_used: &outcome.backend,
        backend_requested: budget.backend.label(),
    });
    let mut rans_diagnostics_json: Option<serde_json::Value> = None;
    let mut metrics = std::collections::HashMap::new();
    metrics.insert("residual".to_string(), outcome.residual as f64);
    metrics.insert("max_speed".to_string(), outcome.max_speed as f64);
    metrics.insert("cd".to_string(), outcome.cd as f64);
    metrics.insert("cl".to_string(), outcome.cl as f64);
    if kind == SolverKind::Steady {
        if let Ok(raw_diag) = fs::read_to_string(target_dir.join("steady_diagnostics.json")) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw_diag) {
                if val.get("converged").and_then(|v| v.as_bool()) == Some(true) {
                    for chk in &mut verification.checks {
                        if chk.code == "step_limit" || chk.code == "force_convergence" {
                            chk.passed = true;
                        }
                    }
                    if verification.checks.iter().all(|c| c.passed) {
                        verification.verdict = "converged".to_string();
                    }
                }
                if let Some(imb) = val.get("mass_imbalance_rel").and_then(|v| v.as_f64()) {
                    metrics.insert("mass_imbalance_rel".to_string(), imb);
                    for chk in &mut verification.checks {
                        if chk.code == "mass_balance" {
                            chk.value = imb;
                            chk.passed = imb.is_finite() && imb <= chk.threshold;
                            chk.detail = format!("steady inlet/outlet mass imbalance {imb:.3e}");
                        }
                    }
                    if !verification
                        .checks
                        .iter()
                        .all(|c| c.code != "mass_balance" || c.passed)
                    {
                        verification.verdict = "failed_checks".to_string();
                    }
                }
            }
        }
    }
    if kind == SolverKind::Cht {
        if let Ok(raw_diag) = fs::read_to_string(target_dir.join("cht_diagnostics.json")) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw_diag) {
                if val.get("converged").and_then(|v| v.as_bool()) == Some(true) {
                    for chk in &mut verification.checks {
                        if chk.code == "step_limit" || chk.code == "force_convergence" {
                            chk.passed = true;
                        }
                    }
                    if verification.checks.iter().all(|c| c.passed) {
                        verification.verdict = "converged".to_string();
                    }
                }
                for key in [
                    "energy_imbalance_rel",
                    "t_min_k",
                    "t_max_k",
                    "total_heat_rate_w",
                ] {
                    if let Some(num) = val.get(key).and_then(|v| v.as_f64()) {
                        metrics.insert(key.to_string(), num);
                    }
                }
            }
        }
    }
    if kind == SolverKind::Rans {
        if let Ok(raw_diag) = fs::read_to_string(target_dir.join("rans_diagnostics.json")) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw_diag) {
                if val.get("converged").and_then(|v| v.as_bool()) == Some(true) {
                    for chk in &mut verification.checks {
                        if chk.code == "step_limit" || chk.code == "force_convergence" {
                            chk.passed = true;
                        }
                    }
                    if verification.checks.iter().all(|c| c.passed) {
                        verification.verdict = "converged".to_string();
                    }
                }
                if let Some(imb) = val.get("net_mass_imbalance_rel").and_then(|v| v.as_f64()) {
                    for chk in &mut verification.checks {
                        if chk.code == "mass_balance" {
                            chk.value = imb;
                            chk.passed = imb.is_finite() && imb <= chk.threshold;
                        }
                    }
                }
                rans_diagnostics_json = Some(val);
            }
        }
    }
    let acceptance_results =
        crate::checks::evaluate_acceptance_criteria(&input.acceptance_criteria, &metrics);
    if status == "ok"
        && (verification.verdict == "failed_checks"
            || acceptance_results.iter().any(|a| a.status == "fail"))
    {
        exit_code = crate::contract::EXIT_VERIFICATION_FAILED;
    }

    let run_id = input
        .job_id
        .clone()
        .unwrap_or_else(|| safe_case_token(&case.id));
    let envelope = resolve_envelope(&input.analysis, &case);
    let summary = RunSummary {
        job_id: run_id.clone(),
        case_id: case.id.clone(),
        status: status.to_string(),
        exit_code,
        backend: outcome.backend.clone(),
        dimension: match case.dimension {
            Dimension::D2 => 2,
            Dimension::D3 => 3,
        },
        grid: grid_for_summary(&case),
        steps_requested: steps,
        steps_completed: outcome.steps_completed,
        elapsed_ms,
        steps_per_sec: if elapsed_ms > 0 {
            outcome.steps_completed as f64 / (elapsed_ms as f64 / 1000.0)
        } else {
            0.0
        },
        max_speed: outcome.max_speed,
        residual: outcome.residual,
        cd: outcome.cd,
        cl: outcome.cl,
        diverged: outcome.diverged,
        cancelled: outcome.cancelled,
        output_dir: target_dir.display().to_string(),
        budget: budget_summary.clone(),
    };
    let doc = ResultDocument {
        schema_version: "2".to_string(),
        summary,
        peak_rss_bytes: peak_rss_bytes(),
        warnings: Vec::new(),
        outputs,
        artifacts: Vec::new(),
        log_file: Some("logs/solver.log".to_string()),
        timed_out: false,
        job_file: Some(job_file.display().to_string()),
        started_unix,
        execution_outcome: if status == "ok" {
            "completed".to_string()
        } else {
            status.to_string()
        },
        verification,
        confidence: None,
        history_file: Some("history.jsonl".to_string()),
        conventions: Some(outcome.conventions),
        deliverables: Vec::new(),
        diagnostics,
        provenance: None,
        plots,
        objective: input.objective.clone(),
        envelope,
        acceptance_results,
        rans_diagnostics: rans_diagnostics_json,
    };
    let result_text = serde_json::to_string_pretty(&doc)
        .map_err(|e| CliError::Other(format!("failed to serialize result.json: {e}")))?;
    atomic_write(
        &target_dir.join("result.json"),
        format!("{result_text}\n").as_bytes(),
    )?;
    write_manifest(
        &target_dir,
        &run_id,
        &case.id,
        status,
        started_unix,
        &budget_summary,
    )?;
    print_run_payload(&doc, false, &job_file, steps, &target_dir, json)?;
    Ok(exit_code)
}
