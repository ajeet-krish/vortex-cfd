#![allow(clippy::large_enum_variant)]
pub mod adapter;
pub mod budget;
pub mod cht;
pub mod config;
pub mod config3d;
pub mod cpu_solver;
pub mod cpu_solver_3d;
pub mod gpu_solver;
pub mod gpu_solver_3d;
pub mod lattice;
pub mod lattice3d;
pub mod lock;
pub mod steady;
pub mod surface3d;
pub mod voxelizer;

use vortex_ir::{CaseDocument, FieldSnapshot, FieldSnapshot3D, SolverTelemetry};

pub use adapter::{probe_adapter, AdapterProbe};
pub use budget::{
    build_cpu_pool, duty_sleep, effective_threads, ensure_safe_global_thread_pool,
    estimate_case_resources, resolve_estimate_backend, safe_default_threads, BudgetSummary,
    PacingState, ProgressCallback, RunBackend, RunBudget, RunProfile, RunSummary,
};
pub use config::{CaseMode, LbmConfig};
pub use config3d::{CaseMode3D, LbmConfig3D};
pub use cpu_solver::{CheckpointState2D, CpuLbmSolver};
pub use cpu_solver_3d::{CheckpointState3D, CpuLbmSolver3D};
pub use gpu_solver::GpuLbmSolver;
pub use gpu_solver_3d::GpuLbmSolver3D;
pub use lock::{GpuLock, LockError};
pub use surface3d::extract_surface_3d;

fn default_budget() -> RunBudget {
    RunBudget::from_env().unwrap_or_else(|e| {
        eprintln!("vortex-lbm: ignoring invalid budget configuration: {e}");
        RunBudget::default()
    })
}

pub enum LbmEngine3D {
    Gpu(GpuLbmSolver3D),
    Cpu {
        solver: CpuLbmSolver3D,
        gpu_declined: bool,
    },
}

impl LbmEngine3D {
    /// Build a 3D engine with the default (environment-resolved) budget.
    pub fn from_case(case: &CaseDocument, prefer_gpu: bool) -> Self {
        Self::from_case_with_budget(case, prefer_gpu, default_budget())
    }

    /// Build a 3D engine with an explicit budget. The budget's cancel token is
    /// shared with the solver, so a caller can cancel from a signal handler.
    pub fn from_case_with_budget(case: &CaseDocument, prefer_gpu: bool, budget: RunBudget) -> Self {
        let cfg = LbmConfig3D::from_case(case);
        if prefer_gpu {
            if let Some(gpu) = GpuLbmSolver3D::try_new_with_budget(cfg.clone(), budget.clone()) {
                return Self::Gpu(gpu);
            }
            return Self::Cpu {
                solver: CpuLbmSolver3D::new_with_cancel(cfg, budget.cancel.clone()),
                gpu_declined: true,
            };
        }
        Self::Cpu {
            solver: CpuLbmSolver3D::new_with_cancel(cfg, budget.cancel.clone()),
            gpu_declined: false,
        }
    }

    pub fn step(&mut self, n_steps: u32) -> SolverTelemetry {
        match self {
            LbmEngine3D::Gpu(s) => s.step(n_steps),
            LbmEngine3D::Cpu { solver, .. } => solver.step(n_steps),
        }
    }

    pub fn snapshot_3d(&self) -> FieldSnapshot3D {
        match self {
            LbmEngine3D::Gpu(s) => s.snapshot_3d(),
            LbmEngine3D::Cpu { solver, .. } => solver.snapshot_3d(),
        }
    }

    pub fn snapshot_temperature(&mut self) -> Option<Vec<f32>> {
        match self {
            LbmEngine3D::Gpu(s) => s.read_temperature(),
            LbmEngine3D::Cpu { .. } => None,
        }
    }

    pub fn config(&self) -> &LbmConfig3D {
        match self {
            LbmEngine3D::Gpu(s) => &s.config,
            LbmEngine3D::Cpu { solver, .. } => &solver.config,
        }
    }

    pub fn backend_label(&self) -> &str {
        match self {
            LbmEngine3D::Gpu(s) => s.backend_label(),
            LbmEngine3D::Cpu {
                gpu_declined: false,
                ..
            } => "CPU-LBM-3D (rayon)",
            LbmEngine3D::Cpu {
                gpu_declined: true, ..
            } => "CPU-LBM-3D (rayon, GPU declined)",
        }
    }

    pub fn total_mass(&self) -> f64 {
        match self {
            LbmEngine3D::Gpu(s) => s.total_mass(),
            LbmEngine3D::Cpu { solver, .. } => solver.total_mass(),
        }
    }

    pub fn request_cancel(&self) {
        match self {
            LbmEngine3D::Gpu(s) => s.request_cancel(),
            LbmEngine3D::Cpu { solver, .. } => solver.request_cancel(),
        }
    }

    pub fn clear_cancel(&self) {
        match self {
            LbmEngine3D::Gpu(s) => s.clear_cancel(),
            LbmEngine3D::Cpu { solver, .. } => solver.clear_cancel(),
        }
    }

    pub fn cancelled(&self) -> bool {
        match self {
            LbmEngine3D::Gpu(s) => s.cancelled(),
            LbmEngine3D::Cpu { solver, .. } => solver.cancelled(),
        }
    }

    /// Progress callback for GPU batching (ignored by the CPU solver).
    pub fn set_progress(&mut self, callback: ProgressCallback) {
        if let LbmEngine3D::Gpu(s) = self {
            s.set_progress(callback);
        }
    }

    pub fn step_compute_only(&mut self, n_steps: u32) -> Option<SolverTelemetry> {
        match self {
            LbmEngine3D::Gpu(s) => {
                s.step_compute_only(n_steps);
                None
            }
            LbmEngine3D::Cpu { solver, .. } => Some(solver.step(n_steps)),
        }
    }

    pub fn readback_telemetry(&mut self, extract_forces: bool) -> SolverTelemetry {
        match self {
            LbmEngine3D::Gpu(s) => s.readback_telemetry(extract_forces),
            LbmEngine3D::Cpu { solver, .. } => solver.step(0),
        }
    }

    pub fn export_checkpoint(&mut self) -> Result<CheckpointState3D, String> {
        match self {
            LbmEngine3D::Gpu(s) => s.export_checkpoint(),
            LbmEngine3D::Cpu { solver, .. } => Ok(solver.export_checkpoint()),
        }
    }

    pub fn restore_checkpoint(&mut self, state: &CheckpointState3D) -> Result<(), String> {
        match self {
            LbmEngine3D::Gpu(s) => s.restore_checkpoint(state),
            LbmEngine3D::Cpu { solver, .. } => solver.restore_checkpoint(state),
        }
    }
}

pub enum LbmEngine {
    Gpu(GpuLbmSolver),
    Cpu {
        solver: CpuLbmSolver,
        /// Set when the caller asked for GPU and the kernel declined.
        gpu_declined: bool,
    },
}

impl LbmEngine {
    /// Build a 2D engine with the default (environment-resolved) budget.
    pub fn from_case(case: &CaseDocument, prefer_gpu: bool) -> Self {
        Self::from_case_with_budget(case, prefer_gpu, default_budget())
    }

    /// Build a 2D engine with an explicit budget. The budget's cancel token is
    /// shared with the solver.
    pub fn from_case_with_budget(case: &CaseDocument, prefer_gpu: bool, budget: RunBudget) -> Self {
        let cfg = LbmConfig::from_case(case);
        if prefer_gpu {
            if let Some(gpu) = GpuLbmSolver::try_new_with_budget(cfg.clone(), budget.clone()) {
                return Self::Gpu(gpu);
            }
            return Self::Cpu {
                solver: CpuLbmSolver::new_with_cancel(cfg, budget.cancel.clone()),
                gpu_declined: true,
            };
        }
        Self::Cpu {
            solver: CpuLbmSolver::new_with_cancel(cfg, budget.cancel.clone()),
            gpu_declined: false,
        }
    }

    pub fn step(&mut self, n_steps: u32) -> SolverTelemetry {
        match self {
            LbmEngine::Gpu(s) => s.step(n_steps),
            LbmEngine::Cpu { solver, .. } => solver.step(n_steps),
        }
    }

    pub fn snapshot(&self) -> FieldSnapshot {
        match self {
            LbmEngine::Gpu(s) => s.snapshot(),
            LbmEngine::Cpu { solver, .. } => solver.snapshot(),
        }
    }

    pub fn config(&self) -> &LbmConfig {
        match self {
            LbmEngine::Gpu(s) => &s.config,
            LbmEngine::Cpu { solver, .. } => &solver.config,
        }
    }

    pub fn backend_label(&self) -> &str {
        match self {
            LbmEngine::Gpu(s) => s.backend_label(),
            LbmEngine::Cpu {
                gpu_declined: false,
                ..
            } => "CPU-LBM (rayon)",
            LbmEngine::Cpu {
                gpu_declined: true, ..
            } => "CPU-LBM (rayon, GPU declined)",
        }
    }

    pub fn total_mass(&self) -> f64 {
        match self {
            LbmEngine::Gpu(s) => s.total_mass(),
            LbmEngine::Cpu { solver, .. } => solver.total_mass(),
        }
    }

    pub fn request_cancel(&self) {
        match self {
            LbmEngine::Gpu(s) => s.request_cancel(),
            LbmEngine::Cpu { solver, .. } => solver.request_cancel(),
        }
    }

    pub fn clear_cancel(&self) {
        match self {
            LbmEngine::Gpu(s) => s.clear_cancel(),
            LbmEngine::Cpu { solver, .. } => solver.clear_cancel(),
        }
    }

    pub fn cancelled(&self) -> bool {
        match self {
            LbmEngine::Gpu(s) => s.cancelled(),
            LbmEngine::Cpu { solver, .. } => solver.cancelled(),
        }
    }

    /// Progress callback for GPU batching (ignored by the CPU solver).
    pub fn set_progress(&mut self, callback: ProgressCallback) {
        if let LbmEngine::Gpu(s) = self {
            s.set_progress(callback);
        }
    }

    pub fn export_checkpoint(&self) -> Result<CheckpointState2D, String> {
        match self {
            LbmEngine::Cpu { solver, .. } => Ok(solver.export_checkpoint()),
            LbmEngine::Gpu(_) => Err(
                "2D GPU checkpoint export not implemented; use CPU backend for 2D checkpointing"
                    .to_string(),
            ),
        }
    }

    pub fn restore_checkpoint(&mut self, state: &CheckpointState2D) -> Result<(), String> {
        match self {
            LbmEngine::Cpu { solver, .. } => solver.restore_checkpoint(state),
            LbmEngine::Gpu(_) => Err("2D GPU checkpoint restore not implemented".to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cavity_mass_conservation() {
        let mut case = CaseDocument::cavity_re400();
        case.grid.nx = 48;
        case.grid.ny = 48;
        case.fluid.reynolds = 100.0;
        let cfg = LbmConfig::from_case(&case);
        let mut solver = CpuLbmSolver::new(cfg);

        let initial_mass = solver.total_mass();
        let tel = solver.step(200);
        let final_mass = solver.total_mass();

        assert!(!tel.diverged);
        let drift = (final_mass - initial_mass).abs() / initial_mass;
        assert!(drift < 1e-2, "mass drift too large: {drift}");
    }

    #[test]
    fn cavity_re100_vortex_formation() {
        let mut case = CaseDocument::cavity_re400();
        case.grid.nx = 64;
        case.grid.ny = 64;
        case.fluid.reynolds = 100.0;
        let cfg = LbmConfig::from_case(&case);
        let mut solver = CpuLbmSolver::new(cfg);

        let tel = solver.step(300);
        assert!(!tel.diverged);
        let snap = solver.snapshot();
        let nx = snap.nx as usize;
        let ny = snap.ny as usize;
        let upper_u = snap.u[(ny - 3) * nx + nx / 2];
        let lower_u = snap.u[(ny / 3) * nx + nx / 2];
        assert!(
            upper_u > 0.0,
            "expected positive upper lid-driven flow, got {upper_u}"
        );
        assert!(
            lower_u < 0.0,
            "expected negative lower return vortex, got {lower_u}"
        );
    }

    #[test]
    fn cylinder_re100_positive_drag() {
        let mut case = CaseDocument::cylinder_re100();
        case.grid.nx = 128;
        case.grid.ny = 64;
        let cfg = LbmConfig::from_case(&case);
        let mut solver = CpuLbmSolver::new(cfg);

        let tel = solver.step(150);
        assert!(!tel.diverged);
        assert!(tel.max_speed > 0.01);
        assert!(tel.cd > 0.0, "expected positive drag, got {}", tel.cd);
    }

    #[test]
    fn gpu_wgsl_shader_initializes_and_steps() {
        let mut case = CaseDocument::cavity_re400();
        case.grid.nx = 64;
        case.grid.ny = 64;
        let cfg = LbmConfig::from_case(&case);
        if let Some(mut gpu) = GpuLbmSolver::try_new(cfg) {
            let tel = gpu.step(20);
            assert!(!tel.diverged);
            assert!(tel.max_speed > 0.0);
        }
    }

    #[test]
    fn gpu_decline_is_surfaced_in_backend_label() {
        // ChannelFlow maps to the CPU solver because the WGSL channel outlet
        // does not yet match the CPU formulation; prefer_gpu falls back with
        // the reason surfaced in the label.
        let case = CaseDocument::cylinder_re100();
        let declined = LbmEngine::from_case(&case, true);
        assert_eq!(declined.backend_label(), "CPU-LBM (rayon, GPU declined)");
        let cpu_only = LbmEngine::from_case(&case, false);
        assert_eq!(cpu_only.backend_label(), "CPU-LBM (rayon)");
        // An LES config is declined too, independent of channel mode.
        let mut les_case = CaseDocument::cavity_re400();
        les_case.fluid.reynolds = 5000.0;
        assert!(LbmConfig::from_case(&les_case).use_les);
        assert_eq!(
            LbmEngine::from_case(&les_case, true).backend_label(),
            "CPU-LBM (rayon, GPU declined)"
        );
    }

    #[test]
    fn gpu_cpu_parity_for_laminar_cavity() {
        let mut case = CaseDocument::cavity_re400();
        case.grid.nx = 48;
        case.grid.ny = 48;
        case.fluid.reynolds = 100.0;
        let cfg = LbmConfig::from_case(&case);
        if cfg.use_les {
            return;
        }

        let mut cpu = CpuLbmSolver::new(cfg.clone());
        let cpu_tel = cpu.step(120);
        let cpu_snap = cpu.snapshot();

        let Some(mut gpu) = GpuLbmSolver::try_new(cfg) else {
            eprintln!("skipping GPU parity test: no compatible adapter");
            return;
        };
        let gpu_tel = gpu.step(120);
        let gpu_snap = gpu.snapshot();
        assert!(!cpu_tel.diverged && !gpu_tel.diverged);
        let n = (cpu_snap.nx * cpu_snap.ny) as usize;
        let mut sq_diff = 0.0f64;
        for i in 0..n {
            let d = cpu_snap.speed[i] - gpu_snap.speed[i];
            sq_diff += (d * d) as f64;
        }
        let rms = (sq_diff / n as f64).sqrt();
        assert!(rms < 0.01, "GPU and CPU speed fields diverge, RMS={rms}");
    }

    #[test]
    fn gpu_cpu_parity_for_3d_lid_cavity() {
        let mut case = CaseDocument::cavity_3d_re100();
        case.grid.nx = 24;
        case.grid.ny = 24;
        case.grid.nz = 24;
        let cfg = LbmConfig3D::from_case(&case);
        let Some(mut gpu) = GpuLbmSolver3D::try_new(cfg.clone()) else {
            eprintln!("skipping 3D GPU parity test: no compatible adapter");
            return;
        };
        let mut cpu = CpuLbmSolver3D::new(cfg);
        let gpu_tel = gpu.step(20);
        let cpu_tel = cpu.step(20);
        assert!(!gpu_tel.diverged && !cpu_tel.diverged);
        let gs = gpu.snapshot_3d();
        let cs = cpu.snapshot_3d();
        let n = gs.speed.len();
        let mut sq_diff = 0.0f64;
        for i in 0..n {
            let d = gs.speed[i] - cs.speed[i];
            sq_diff += (d * d) as f64;
        }
        let rms = (sq_diff / n as f64).sqrt();
        assert!(rms < 0.02, "3D GPU and CPU speed fields diverge, RMS={rms}");
    }

    #[test]
    fn gpu_fp16_storage_parity_for_3d_lid_cavity() {
        let mut case = CaseDocument::cavity_3d_re100();
        case.grid.nx = 24;
        case.grid.ny = 24;
        case.grid.nz = 24;
        let cfg32 = LbmConfig3D::from_case(&case);
        case.fp16_storage = true;
        let cfg16 = LbmConfig3D::from_case(&case);
        let Some(mut gpu32) = GpuLbmSolver3D::try_new(cfg32) else {
            eprintln!("skipping 3D GPU FP16 parity test: no compatible adapter");
            return;
        };
        let mut gpu16 = GpuLbmSolver3D::try_new(cfg16).expect("create FP16 3D GPU solver");
        assert!(gpu16.backend_label().contains("fp16-storage"));

        let tel32 = gpu32.step(20);
        let tel16 = gpu16.step(20);
        assert!(!tel32.diverged && !tel16.diverged);
        let s32 = gpu32.snapshot_3d();
        let s16 = gpu16.snapshot_3d();
        let mut sq_diff = 0.0f64;
        for i in 0..s32.speed.len() {
            let d = s32.speed[i] - s16.speed[i];
            sq_diff += (d * d) as f64;
        }
        let rms = (sq_diff / s32.speed.len() as f64).sqrt();
        assert!(rms < 5e-3, "3D GPU FP16 and FP32 speed fields diverge, RMS={rms}");

        let ckpt = gpu16.export_checkpoint().expect("export FP16 checkpoint");
        gpu16.restore_checkpoint(&ckpt).expect("restore FP16 checkpoint");
        let tel_after = gpu16.step(5);
        assert!(!tel_after.diverged);
    }

    #[test]
    fn cancel_flag_stops_cpu_and_gpu_before_first_pass() {
        let mut case = CaseDocument::cavity_3d_re100();
        case.grid.nx = 24;
        case.grid.ny = 24;
        case.grid.nz = 24;
        let cfg = LbmConfig3D::from_case(&case);

        let budget = RunBudget::unthrottled();
        budget
            .cancel
            .store(true, std::sync::atomic::Ordering::Relaxed);
        let mut cpu = CpuLbmSolver3D::new_with_cancel(cfg.clone(), budget.cancel.clone());
        let tel = cpu.step(100);
        assert_eq!(tel.step, 0, "CPU solver ignored pre-set cancel");

        if let Some(mut gpu) = GpuLbmSolver3D::try_new_with_budget(cfg, budget) {
            let tel = gpu.step(100);
            assert_eq!(tel.step, 0, "GPU solver ignored pre-set cancel");
        }
    }

    #[test]
    fn wmles_3d_ahmed_body_smoke_runs_with_positive_drag() {
        let raw = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../cases/3d_ahmed_25deg.json"
        ))
        .expect("read 3d_ahmed_25deg.json");
        let mut case: CaseDocument = serde_json::from_str(&raw).expect("parse 3d_ahmed_25deg.json");
        case.grid.nx = 32;
        case.grid.ny = 16;
        case.grid.nz = 16;
        let cfg = LbmConfig3D::from_case(&case);
        assert_eq!(cfg.les_model, 2);
        let mut engine = LbmEngine3D::from_case(&case, true);
        let tel = engine.step(40);
        assert!(!tel.diverged, "WMLES 3D Ahmed body diverged: {tel:?}");
        assert!(tel.max_speed.is_finite() && tel.max_speed > 0.0);
        assert!(
            tel.cd > 0.0,
            "expected positive drag on Ahmed body, got {}",
            tel.cd
        );
    }
}
pub mod thermal;
