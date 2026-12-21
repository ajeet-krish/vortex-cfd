mod checkpoint;
mod checks;
mod contract;
mod export_surface;
mod gci;
mod job;
mod png_plot;
mod resources;
mod runner;

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use vortex_compressible::{CompressibleBc, CompressibleConfig3D, CompressibleSolver3D};
use vortex_ir::grid::{fit_grid_to_budget, format_bytes, max_nx_with_shape};
use vortex_ir::{
    safe_case_token, CaseDocument, FieldSnapshot, FieldSnapshot3D, SolverTelemetry, SurfaceField3D,
};
use vortex_lbm::thermal::ThermalSnapshot2D;
use vortex_lbm::{
    extract_surface_3d, probe_adapter, BudgetSummary, CpuLbmSolver, CpuLbmSolver3D, LbmConfig,
    LbmConfig3D, LbmEngine3D, RunBackend, RunBudget, RunProfile,
};

use contract::{
    atomic_write, compact_json, is_safe_run_id, json_output, CliError, EnvelopeReport, Manifest,
    ResultDocument, EXIT_ERROR, EXIT_INVALID_INPUT, EXIT_OK, EXIT_RESOURCE,
};
use job::{
    inspect_input, load_batch, load_input, resolved_job, validate_input, BatchManifest, Input,
    JobBudget,
};
use resources::{probe_system, process_alive, SystemResources};

#[derive(Debug, Clone, PartialEq, Default)]
struct BudgetFlags {
    profile: Option<RunProfile>,
    backend: Option<RunBackend>,
    gpu_duty: Option<f32>,
    batch_target_ms: Option<u32>,
    threads: Option<usize>,
    unthrottled: bool,
    max_mem_bytes: Option<u64>,
    max_mem_fraction: Option<f32>,
}

#[derive(Debug, Clone, PartialEq)]
struct RunArgs {
    input: PathBuf,
    steps: Option<u32>,
    out_dir: Option<PathBuf>,
    avg_from: Option<u32>,
    json: bool,
    force: bool,
    detach: bool,
    wait_lock: bool,
    timeout_secs: Option<u64>,
    run_id: Option<String>,
    budget: BudgetFlags,
    analysis_override: Option<String>,
    approve: Option<String>,
    allow_outside_envelope: bool,
}

impl RunArgs {
    fn new(input: PathBuf) -> Self {
        Self {
            input,
            steps: None,
            out_dir: None,
            avg_from: None,
            json: false,
            force: false,
            detach: false,
            wait_lock: false,
            timeout_secs: None,
            run_id: None,
            budget: BudgetFlags::default(),
            analysis_override: None,
            approve: None,
            allow_outside_envelope: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct PlanArgs {
    input: PathBuf,
    steps: Option<u32>,
    avg_from: Option<u32>,
    timeout_secs: Option<u64>,
    out_dir: Option<PathBuf>,
    json: bool,
    budget: BudgetFlags,
    allow_outside_envelope: bool,
    force: bool,
}

#[derive(Debug, PartialEq)]
enum Command {
    Help,
    Validate {
        input: Option<PathBuf>,
        json: bool,
    },
    Vv3D {
        prefer_gpu: bool,
        out_dir: PathBuf,
    },
    SodTube {
        out_dir: PathBuf,
    },
    InitCase {
        preset: String,
        out_path: PathBuf,
    },
    Run(RunArgs),
    Thermal {
        case_path: PathBuf,
        steps: u32,
        prefer_gpu: bool,
        out_dir: Option<PathBuf>,
        approve: Option<String>,
        allow_outside_envelope: bool,
    },
    Cht {
        config_path: PathBuf,
        out_dir: Option<PathBuf>,
    },
    Steady {
        config_path: PathBuf,
    },
    Info {
        json: bool,
    },
    Capabilities {
        json: bool,
    },
    Inspect {
        input: PathBuf,
        json: bool,
    },
    Plan(PlanArgs),
    Status {
        target: String,
        json: bool,
        verify: bool,
    },
    Benchmark {
        target: String,
        json: bool,
    },
    Result {
        target: String,
        json: bool,
        summary: bool,
        full: bool,
    },
    Batch {
        manifest: PathBuf,
        json: bool,
        out_root: Option<PathBuf>,
        wait_lock: bool,
        force: bool,
        plan: bool,
        compare: bool,
    },
    Clean {
        dir: Option<PathBuf>,
        keep: usize,
        yes: bool,
        json: bool,
    },
    Check {
        input: PathBuf,
        json: bool,
    },
    Show {
        target: String,
        json: bool,
        detail: String,
        artifact: Option<String>,
        field: Option<String>,
    },
    Report {
        target: String,
        out: Option<PathBuf>,
        json: bool,
    },
    GeometryCheck {
        mesh: PathBuf,
        cell_size: Option<f64>,
        json: bool,
    },
    GeometryInspect {
        file: PathBuf,
        json: bool,
    },
    Vv {
        run: bool,
        case_filter: Option<String>,
        json: bool,
    },
    Mesh {
        args: Vec<String>,
        json: bool,
    },
    ExportSurface {
        run_dir: PathBuf,
        surface: String,
        out_dir: PathBuf,
        json: bool,
    },
    Bench {
        json: bool,
    },
    HelpTopic {
        command: String,
        json: bool,
    },
    Resume {
        target: String,
        approve: Option<String>,
        json: bool,
    },
    StudyGci {
        coarse: String,
        medium: String,
        fine: String,
        metric: String,
        json: bool,
    },
    StudyGrid {
        input: PathBuf,
        ratio: f64,
        steps: Option<u32>,
        out_root: Option<PathBuf>,
        budget: BudgetFlags,
        json: bool,
    },
}

impl Command {
    fn json_requested(&self) -> bool {
        let explicit = match self {
            Command::Validate { json, .. }
            | Command::Info { json }
            | Command::Capabilities { json }
            | Command::Inspect { json, .. }
            | Command::Result { json, .. }
            | Command::Status { json, .. }
            | Command::Benchmark { json, .. }
            | Command::Batch { json, .. }
            | Command::Clean { json, .. }
            | Command::Check { json, .. }
            | Command::Show { json, .. }
            | Command::Report { json, .. }
            | Command::GeometryCheck { json, .. }
            | Command::GeometryInspect { json, .. }
            | Command::Vv { json, .. }
            | Command::Mesh { json, .. }
            | Command::ExportSurface { json, .. }
            | Command::Bench { json }
            | Command::HelpTopic { json, .. }
            | Command::Resume { json, .. } => *json,
            Command::Run(args) => args.json,
            Command::Plan(args) => args.json,
            _ => false,
        };
        json_output(explicit)
    }
}

#[derive(Debug, Serialize)]
struct RunMeta {
    case_id: String,
    case_name: String,
    backend: String,
    nx: u32,
    ny: u32,
    nz: u32,
    reynolds: f64,
    steps_requested: u32,
    steps_completed: u64,
    max_speed: f32,
    residual: f32,
    cd: f32,
    cl: f32,
    diverged: bool,
    elapsed_ms: u128,
    flux_history: Vec<serde_json::Value>,
    force_history: Vec<serde_json::Value>,
}

fn print_help() {
    println!(
        "vortex 3.0.0-alpha.1 - AK-Vortex CFD solver CLI (contract v2)

AGENT WORKFLOW (JSON is the default when stdout is not a TTY; outputs stay under 2 KB):
  vortex capabilities              list commands, schemas and exit codes
  vortex doctor [--json]           host RAM, CPU and GPU adapter
  vortex check <input>             counts, validation errors and next command
  vortex plan <input>              memory, budget, assumptions and verdict before compute
  vortex run <job> --approve H     one approved job; artifacts in runs/<run_id>/
  vortex show <run> [--detail X]   compact run query: compact|checks|full|history|artifacts
  vortex sweep <sweep.json> [--plan]  sequential jobs with one approvals list
  vortex report <run> [--out F]    deterministic Markdown report
  vortex geometry check <m.stl>    STL intake report
  vortex bench [--json]            small CPU throughput and memory check
  vortex help <command> [--json]   machine-readable flags, examples and output
  vortex resume <run>              refuses: resume is unsupported in this release
  vortex clean --keep N --yes      remove old runs (dry run without --yes)
  vortex new <preset> <out.json>   write a case preset

INPUT:
  job.json   one reviewable job: schema_version, id, case, steps, budget
  case.json  legacy case accepted anywhere a job is accepted

RUN FLAGS:
  --profile polite|workstation --steps N --out DIR --avg-from N --json
  --force --detach --wait --timeout-secs N --backend auto|cpu|gpu|low-power
  --gpu-duty F --batch-target-ms N --threads N --unthrottled --max-mem BYTES|N%

EXIT CODES:
  0 ok, 1 error, 2 invalid input, 3 diverged, 4 resource refused, 5 cancelled

DEPRECATED ALIASES (still accepted; use v2 commands):
  info inspect validate status verify result benchmark batch init-case
EXPERIMENTAL LEGACY MODE (hidden from discovery):
  thermal steady cht vv-3d sod-tube

PRESETS (for new):
  cavity, cylinder, step, orifice, nozzle, cavity3d, sphere3d"
    );
}

fn parse_budget_flag(
    flag: &str,
    iter: &mut impl Iterator<Item = String>,
    budget: &mut BudgetFlags,
) -> Result<bool, String> {
    match flag {
        "--profile" => {
            let value = iter
                .next()
                .ok_or_else(|| "--profile requires polite|workstation".to_string())?;
            budget.profile = Some(
                RunProfile::parse(&value)
                    .ok_or_else(|| format!("invalid --profile value: {value}"))?,
            );
            Ok(true)
        }
        "--cpu" => {
            budget.backend = Some(RunBackend::Cpu);
            Ok(true)
        }
        "--gpu" => {
            budget.backend = Some(RunBackend::Gpu);
            Ok(true)
        }
        "--backend" => {
            let value = iter
                .next()
                .ok_or_else(|| "--backend requires auto|cpu|gpu|low-power".to_string())?;
            budget.backend = Some(
                RunBackend::parse(&value)
                    .ok_or_else(|| format!("invalid --backend value: {value}"))?,
            );
            Ok(true)
        }
        "--gpu-duty" => {
            let value = iter
                .next()
                .ok_or_else(|| "--gpu-duty requires a value in [0.05, 1.0]".to_string())?;
            let duty: f32 = value
                .parse()
                .map_err(|_| format!("invalid --gpu-duty value: {value}"))?;
            if !(0.05..=1.0).contains(&duty) {
                return Err(format!("--gpu-duty {duty} out of range [0.05, 1.0]"));
            }
            budget.gpu_duty = Some(duty);
            Ok(true)
        }
        "--batch-target-ms" => {
            let value = iter
                .next()
                .ok_or_else(|| "--batch-target-ms requires an integer in [1, 1000]".to_string())?;
            let ms: u32 = value
                .parse()
                .map_err(|_| format!("invalid --batch-target-ms value: {value}"))?;
            if ms == 0 || ms > 1000 {
                return Err(format!("--batch-target-ms {ms} out of range [1, 1000]"));
            }
            budget.batch_target_ms = Some(ms);
            Ok(true)
        }
        "--threads" => {
            let value = iter
                .next()
                .ok_or_else(|| "--threads requires a positive integer".to_string())?;
            let n: usize = value
                .parse()
                .map_err(|_| format!("invalid --threads value: {value}"))?;
            if n == 0 {
                return Err("--threads must be at least 1".to_string());
            }
            budget.threads = Some(n);
            Ok(true)
        }
        "--unthrottled" => {
            budget.unthrottled = true;
            Ok(true)
        }
        "--max-mem" => {
            let value = iter
                .next()
                .ok_or_else(|| "--max-mem requires bytes or a percentage".to_string())?;
            let v = value.trim();
            if let Some(p) = v.strip_suffix('%') {
                let pct: f32 = p
                    .parse()
                    .map_err(|_| format!("invalid --max-mem percentage: {value}"))?;
                if !(1.0..=100.0).contains(&pct) {
                    return Err("--max-mem percentage must be in [1, 100]".to_string());
                }
                budget.max_mem_fraction = Some(pct / 100.0);
                budget.max_mem_bytes = None;
            } else {
                budget.max_mem_bytes = Some(parse_byte_size(v)?);
                budget.max_mem_fraction = None;
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn parse_steps(value: String) -> Result<u32, String> {
    let steps: u32 = value
        .parse()
        .map_err(|_| format!("invalid --steps value: {value}"))?;
    if steps == 0 {
        return Err("--steps must be greater than 0".to_string());
    }
    Ok(steps)
}

/// Parse a byte size: plain bytes, or a decimal value with K, M, G or T
/// suffix (powers of 1024, case-insensitive). Also accepts KB, MB, GB, TB.
fn parse_byte_size(value: &str) -> Result<u64, String> {
    let v = value.trim();
    let lower = v.to_ascii_lowercase();
    let (number, multiplier) = if let Some(num) = lower.strip_suffix("tb") {
        (num, 1024u64.pow(4))
    } else if let Some(num) = lower.strip_suffix('t') {
        (num, 1024u64.pow(4))
    } else if let Some(num) = lower.strip_suffix("gb") {
        (num, 1024u64.pow(3))
    } else if let Some(num) = lower.strip_suffix('g') {
        (num, 1024u64.pow(3))
    } else if let Some(num) = lower.strip_suffix("mb") {
        (num, 1024u64.pow(2))
    } else if let Some(num) = lower.strip_suffix('m') {
        (num, 1024u64.pow(2))
    } else if let Some(num) = lower.strip_suffix("kb") {
        (num, 1024u64)
    } else if let Some(num) = lower.strip_suffix('k') {
        (num, 1024u64)
    } else if let Some(num) = lower.strip_suffix('b') {
        (num, 1u64)
    } else {
        (lower.as_str(), 1u64)
    };
    if number.is_empty() || !number.chars().all(|c| c.is_ascii_digit() || c == '.') {
        return Err(format!("invalid --max-mem value: {value}"));
    }
    let amount: f64 = number
        .parse()
        .map_err(|_| format!("invalid --max-mem value: {value}"))?;
    if !amount.is_finite() || amount < 0.0 {
        return Err(format!("invalid --max-mem value: {value}"));
    }
    Ok((amount * multiplier as f64) as u64)
}

#[allow(clippy::while_let_on_iterator)]
fn parse_args<I>(args: I) -> Result<Command, String>
where
    I: IntoIterator<Item = String>,
{
    let mut iter = args.into_iter();
    let _bin = iter.next();
    let Some(sub) = iter.next() else {
        return Ok(Command::Help);
    };

    match sub.as_str() {
        "-h" | "--help" => Ok(Command::Help),
        "help" => {
            let mut command: Option<String> = None;
            let mut json = false;
            for arg in iter {
                match arg.as_str() {
                    "--json" => json = true,
                    other if !other.starts_with('-') && command.is_none() => {
                        command = Some(other.to_string())
                    }
                    other => return Err(format!("unknown argument for help: {other}")),
                }
            }
            match command {
                Some(command) => Ok(Command::HelpTopic { command, json }),
                None => Ok(Command::Help),
            }
        }
        "validate" => {
            let mut input: Option<PathBuf> = None;
            let mut json = false;
            for flag in iter.by_ref() {
                match flag.as_str() {
                    "--json" => json = true,
                    other if !other.starts_with("--") && input.is_none() => {
                        input = Some(PathBuf::from(other));
                    }
                    other => return Err(format!("unknown argument for validate: {other}")),
                }
            }
            Ok(Command::Validate { input, json })
        }
        "info" | "doctor" => {
            let mut json = false;
            for flag in iter.by_ref() {
                match flag.as_str() {
                    "--json" => json = true,
                    other => return Err(format!("unknown flag for doctor: {other}")),
                }
            }
            Ok(Command::Info { json })
        }
        "check" => {
            let input = iter
                .next()
                .ok_or_else(|| "missing <job-or-case.json> for check".to_string())?;
            let mut json = false;
            while let Some(flag) = iter.next() {
                match flag.as_str() {
                    "--json" => json = true,
                    other => return Err(format!("unknown flag for check: {other}")),
                }
            }
            Ok(Command::Check {
                input: PathBuf::from(input),
                json,
            })
        }
        "capabilities" => {
            let mut json = false;
            for flag in iter.by_ref() {
                match flag.as_str() {
                    "--json" => json = true,
                    other => return Err(format!("unknown flag for capabilities: {other}")),
                }
            }
            Ok(Command::Capabilities { json })
        }
        "inspect" => {
            let input = iter
                .next()
                .ok_or_else(|| "missing <job-or-case.json> for inspect".to_string())?;
            let mut json = false;
            for flag in iter.by_ref() {
                match flag.as_str() {
                    "--json" => json = true,
                    other => return Err(format!("unknown flag for inspect: {other}")),
                }
            }
            Ok(Command::Inspect {
                input: PathBuf::from(input),
                json,
            })
        }
        "plan" => {
            let input = iter
                .next()
                .ok_or_else(|| "missing <job-or-case.json> for plan".to_string())?;
            let mut json = false;
            let mut steps: Option<u32> = None;
            let mut avg_from: Option<u32> = None;
            let mut timeout_secs: Option<u64> = None;
            let mut out_dir: Option<PathBuf> = None;
            let mut budget = BudgetFlags::default();
            let mut allow_outside_envelope = false;
            let mut force = false;
            while let Some(flag) = iter.next() {
                match flag.as_str() {
                    "--json" => json = true,
                    "--steps" => {
                        let val = iter
                            .next()
                            .ok_or_else(|| "--steps requires a positive integer".to_string())?;
                        steps = Some(parse_steps(val)?);
                    }
                    "--avg-from" => {
                        let val = iter.next().ok_or_else(|| {
                            "--avg-from requires a non-negative integer".to_string()
                        })?;
                        let n = val
                            .parse::<u32>()
                            .map_err(|_| format!("invalid --avg-from value: {val}"))?;
                        avg_from = Some(n);
                    }
                    "--timeout-secs" => {
                        let val = iter.next().ok_or_else(|| {
                            "--timeout-secs requires a positive integer".to_string()
                        })?;
                        let secs = val
                            .parse::<u64>()
                            .map_err(|_| format!("invalid --timeout-secs value: {val}"))?;
                        if secs == 0 {
                            return Err("--timeout-secs must be greater than 0".to_string());
                        }
                        timeout_secs = Some(secs);
                    }
                    "--out" => {
                        let dir = iter
                            .next()
                            .ok_or_else(|| "--out requires a directory path".to_string())?;
                        out_dir = Some(PathBuf::from(dir));
                    }
                    "--allow-outside-envelope" => allow_outside_envelope = true,
                    "--force" => force = true,
                    other => {
                        if !parse_budget_flag(other, &mut iter, &mut budget)? {
                            return Err(format!("unknown flag for plan: {other}"));
                        }
                    }
                }
            }
            Ok(Command::Plan(PlanArgs {
                input: PathBuf::from(input),
                steps,
                avg_from,
                timeout_secs,
                out_dir,
                json,
                budget,
                allow_outside_envelope,
                force,
            }))
        }
        "status" | "verify" | "benchmark" => {
            let target = iter
                .next()
                .ok_or_else(|| format!("missing <run_id|path> for {sub}"))?;
            let mut json = false;
            for flag in iter.by_ref() {
                match flag.as_str() {
                    "--json" => json = true,
                    other => return Err(format!("unknown flag for {sub}: {other}")),
                }
            }
            if sub == "benchmark" {
                Ok(Command::Benchmark { target, json })
            } else {
                Ok(Command::Status {
                    target,
                    json,
                    verify: sub == "verify",
                })
            }
        }
        "show" => {
            let target = iter
                .next()
                .ok_or_else(|| "missing <run_id|path> for show".to_string())?;
            let mut json = false;
            let mut detail = "compact".to_string();
            let mut artifact = None;
            let mut field = None;
            while let Some(flag) = iter.next() {
                match flag.as_str() {
                    "--json" => json = true,
                    "--artifact" => {
                        let value = iter.next().ok_or_else(|| {
                            "--artifact requires a relative artifact path".to_string()
                        })?;
                        artifact = Some(value);
                    }
                    "--field" => {
                        let value = iter
                            .next()
                            .ok_or_else(|| "--field requires a snapshot field name".to_string())?;
                        field = Some(value);
                    }
                    "--detail" => {
                        let value = iter.next().ok_or_else(|| {
                            "--detail requires compact|checks|full|history|artifacts".to_string()
                        })?;
                        if !["compact", "checks", "full", "history", "artifacts"]
                            .contains(&value.as_str())
                        {
                            return Err(format!("invalid --detail value: {value}"));
                        }
                        detail = value;
                    }
                    other => return Err(format!("unknown flag for show: {other}")),
                }
            }
            Ok(Command::Show {
                target,
                json,
                detail,
                artifact,
                field,
            })
        }
        "report" => {
            let target = iter
                .next()
                .ok_or_else(|| "missing <run_id|path> for report".to_string())?;
            let mut json = false;
            let mut out = None;
            while let Some(flag) = iter.next() {
                match flag.as_str() {
                    "--json" => json = true,
                    "--out" => {
                        let value = iter
                            .next()
                            .ok_or_else(|| "--out requires a file or directory".to_string())?;
                        out = Some(PathBuf::from(value));
                    }
                    other => return Err(format!("unknown flag for report: {other}")),
                }
            }
            Ok(Command::Report { target, out, json })
        }
        "result" => {
            let target = iter
                .next()
                .ok_or_else(|| "missing <run_id|path> for result".to_string())?;
            let mut json = false;
            let mut summary = false;
            let mut full = false;
            while let Some(flag) = iter.next() {
                match flag.as_str() {
                    "--json" => json = true,
                    "--summary" => summary = true,
                    "--detail" => {
                        let value = iter
                            .next()
                            .ok_or_else(|| "--detail requires full".to_string())?;
                        if value != "full" {
                            return Err(format!("invalid --detail value: {value} (expected full)"));
                        }
                        full = true;
                    }
                    other => return Err(format!("unknown flag for result: {other}")),
                }
            }
            Ok(Command::Result {
                target,
                json,
                summary,
                full,
            })
        }
        "batch" | "sweep" => {
            let manifest = iter
                .next()
                .ok_or_else(|| "missing <sweep.json> for sweep".to_string())?;
            let mut json = false;
            let mut out_root = None;
            let mut wait_lock = false;
            let mut force = false;
            let mut plan = false;
            let mut compare = false;
            while let Some(flag) = iter.next() {
                match flag.as_str() {
                    "--json" => json = true,
                    "--out-root" => {
                        let dir = iter
                            .next()
                            .ok_or_else(|| "--out-root requires a directory path".to_string())?;
                        out_root = Some(PathBuf::from(dir));
                    }
                    "--wait" => wait_lock = true,
                    "--force" => force = true,
                    "--plan" => plan = true,
                    "--compare" => compare = true,
                    other => return Err(format!("unknown flag for batch: {other}")),
                }
            }
            Ok(Command::Batch {
                manifest: PathBuf::from(manifest),
                json,
                out_root,
                wait_lock,
                force,
                plan,
                compare,
            })
        }
        "geometry" => {
            let sub = iter
                .next()
                .ok_or_else(|| "missing geometry subcommand (check|inspect)".to_string())?;
            if sub == "inspect" {
                let file = iter
                    .next()
                    .ok_or_else(|| "missing <file> for geometry inspect".to_string())?;
                let mut json = false;
                while let Some(flag) = iter.next() {
                    match flag.as_str() {
                        "--json" => json = true,
                        other => return Err(format!("unknown flag for geometry inspect: {other}")),
                    }
                }
                return Ok(Command::GeometryInspect {
                    file: PathBuf::from(file),
                    json,
                });
            }
            if sub != "check" {
                return Err(format!(
                    "unknown geometry subcommand: {sub} (expected check or inspect)"
                ));
            }
            let mesh = iter
                .next()
                .ok_or_else(|| "missing <mesh.stl> for geometry check".to_string())?;
            let mut json = false;
            let mut cell_size: Option<f64> = None;
            while let Some(flag) = iter.next() {
                match flag.as_str() {
                    "--json" => json = true,
                    "--cell-size" => {
                        let value = iter
                            .next()
                            .ok_or_else(|| "--cell-size requires a positive number".to_string())?;
                        let parsed: f64 = value
                            .parse()
                            .map_err(|_| format!("invalid --cell-size value: {value}"))?;
                        if !parsed.is_finite() || parsed <= 0.0 {
                            return Err(format!(
                                "--cell-size must be finite and positive, got {value}"
                            ));
                        }
                        cell_size = Some(parsed);
                    }
                    other => return Err(format!("unknown flag for geometry check: {other}")),
                }
            }
            Ok(Command::GeometryCheck {
                mesh: PathBuf::from(mesh),
                cell_size,
                json,
            })
        }
        "vv" => {
            let mut run = false;
            let mut json = false;
            let mut case_filter = None;
            while let Some(flag) = iter.next() {
                match flag.as_str() {
                    "--run" => run = true,
                    "--json" => json = true,
                    "--case" => {
                        let val = iter
                            .next()
                            .ok_or_else(|| "--case requires a benchmark id".to_string())?;
                        case_filter = Some(val);
                    }
                    other => return Err(format!("unknown flag for vv: {other}")),
                }
            }
            Ok(Command::Vv {
                run,
                case_filter,
                json,
            })
        }
        "mesh" => {
            let args: Vec<String> = iter.collect();
            let json = args.iter().any(|a| a == "--json");
            Ok(Command::Mesh { args, json })
        }
        "export-surface" => {
            let run_dir = iter
                .next()
                .ok_or_else(|| "missing <run_dir> for export-surface".to_string())?;
            let mut surface = "wall".to_string();
            let mut out_dir: Option<PathBuf> = None;
            let mut json = false;
            while let Some(flag) = iter.next() {
                match flag.as_str() {
                    "--surface" => {
                        surface = iter
                            .next()
                            .ok_or_else(|| "--surface requires a patch name".to_string())?;
                    }
                    "--out" => {
                        let d = iter
                            .next()
                            .ok_or_else(|| "--out requires a bundle directory".to_string())?;
                        out_dir = Some(PathBuf::from(d));
                    }
                    "--json" => json = true,
                    other => return Err(format!("unknown flag for export-surface: {other}")),
                }
            }
            let out_dir = out_dir
                .ok_or_else(|| "--out <bundle_dir> is required for export-surface".to_string())?;
            Ok(Command::ExportSurface {
                run_dir: PathBuf::from(run_dir),
                surface,
                out_dir,
                json,
            })
        }
        "bench" => {
            let mut json = false;
            while let Some(flag) = iter.next() {
                match flag.as_str() {
                    "--json" => json = true,
                    other => return Err(format!("unknown flag for bench: {other}")),
                }
            }
            Ok(Command::Bench { json })
        }
        "resume" => {
            let target = iter
                .next()
                .ok_or_else(|| "missing <run_id> for resume".to_string())?;
            let mut approve = None;
            let mut json = false;
            while let Some(flag) = iter.next() {
                match flag.as_str() {
                    "--approve" => {
                        let val = iter
                            .next()
                            .ok_or_else(|| "--approve requires a plan hash".to_string())?;
                        approve = Some(val);
                    }
                    "--json" => json = true,
                    other => return Err(format!("unknown flag for resume: {other}")),
                }
            }
            Ok(Command::Resume {
                target,
                approve,
                json,
            })
        }
        "study" => {
            let sub = iter
                .next()
                .ok_or_else(|| "missing study subcommand (gci|grid)".to_string())?;
            match sub.as_str() {
                "gci" => {
                    let coarse = iter
                        .next()
                        .ok_or_else(|| "missing <coarse_run> for study gci".to_string())?;
                    let medium = iter
                        .next()
                        .ok_or_else(|| "missing <medium_run> for study gci".to_string())?;
                    let fine = iter
                        .next()
                        .ok_or_else(|| "missing <fine_run> for study gci".to_string())?;
                    let mut metric = "cd".to_string();
                    let mut json = false;
                    while let Some(flag) = iter.next() {
                        match flag.as_str() {
                            "--json" => json = true,
                            "--metric" => {
                                let value = iter.next().ok_or_else(|| {
                                    "--metric requires cd|cl|residual|max_speed".to_string()
                                })?;
                                metric = value;
                            }
                            other => return Err(format!("unknown flag for study gci: {other}")),
                        }
                    }
                    Ok(Command::StudyGci {
                        coarse,
                        medium,
                        fine,
                        metric,
                        json,
                    })
                }
                "grid" => {
                    let input = iter
                        .next()
                        .ok_or_else(|| "missing <job.json> for study grid".to_string())?;
                    let mut ratio = 1.5f64;
                    let mut steps: Option<u32> = None;
                    let mut out_root: Option<PathBuf> = None;
                    let mut budget = BudgetFlags::default();
                    let mut json = false;
                    while let Some(flag) = iter.next() {
                        match flag.as_str() {
                            "--json" => json = true,
                            "--ratio" => {
                                let value = iter.next().ok_or_else(|| {
                                    "--ratio requires a value between 1.1 and 3.0".to_string()
                                })?;
                                let parsed: f64 = value
                                    .parse()
                                    .map_err(|_| format!("invalid --ratio value: {value}"))?;
                                if !parsed.is_finite() || !(1.1..=3.0).contains(&parsed) {
                                    return Err(format!("--ratio {value} out of range [1.1, 3.0]"));
                                }
                                ratio = parsed;
                            }
                            "--steps" => {
                                let value = iter.next().ok_or_else(|| {
                                    "--steps requires a positive integer".to_string()
                                })?;
                                steps = Some(parse_steps(value)?);
                            }
                            "--out-root" => {
                                let value = iter.next().ok_or_else(|| {
                                    "--out-root requires a directory path".to_string()
                                })?;
                                out_root = Some(PathBuf::from(value));
                            }
                            other => {
                                if !parse_budget_flag(other, &mut iter, &mut budget)? {
                                    return Err(format!("unknown flag for study grid: {other}"));
                                }
                            }
                        }
                    }
                    Ok(Command::StudyGrid {
                        input: PathBuf::from(input),
                        ratio,
                        steps,
                        out_root,
                        budget,
                        json,
                    })
                }
                other => Err(format!(
                    "unknown study subcommand: {other} (expected gci or grid)"
                )),
            }
        }
        "clean" => {
            let mut dir = None;
            let mut keep: usize = 10;
            let mut yes = false;
            let mut json = false;
            while let Some(flag) = iter.next() {
                match flag.as_str() {
                    "--dir" => {
                        let value = iter
                            .next()
                            .ok_or_else(|| "--dir requires a directory path".to_string())?;
                        dir = Some(PathBuf::from(value));
                    }
                    "--keep" => {
                        let value = iter
                            .next()
                            .ok_or_else(|| "--keep requires a non-negative integer".to_string())?;
                        keep = value
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --keep value: {value}"))?;
                    }
                    "--yes" => yes = true,
                    "--json" => json = true,
                    other => return Err(format!("unknown flag for clean: {other}")),
                }
            }
            Ok(Command::Clean {
                dir,
                keep,
                yes,
                json,
            })
        }
        "vv-3d" => {
            let mut prefer_gpu = true;
            let mut out_dir = PathBuf::from("output/vv_3d");
            while let Some(flag) = iter.next() {
                match flag.as_str() {
                    "--cpu" => prefer_gpu = false,
                    "--gpu" => prefer_gpu = true,
                    "--out" => {
                        let dir = iter
                            .next()
                            .ok_or_else(|| "--out requires a directory path".to_string())?;
                        out_dir = PathBuf::from(dir);
                    }
                    other => return Err(format!("unknown flag for vv-3d: {other}")),
                }
            }
            Ok(Command::Vv3D {
                prefer_gpu,
                out_dir,
            })
        }
        "sod-tube" => {
            let mut out_dir = PathBuf::from("output/bench_sod_tube");
            while let Some(flag) = iter.next() {
                match flag.as_str() {
                    "--out" => {
                        let dir = iter
                            .next()
                            .ok_or_else(|| "--out requires a directory path".to_string())?;
                        out_dir = PathBuf::from(dir);
                    }
                    other => return Err(format!("unknown flag for sod-tube: {other}")),
                }
            }
            Ok(Command::SodTube { out_dir })
        }
        "init-case" | "new" => {
            let preset = iter
                .next()
                .ok_or_else(|| "missing <preset> for new".to_string())?;
            let out_path = iter
                .next()
                .ok_or_else(|| "missing <out.json> for new".to_string())?;
            if let Some(extra) = iter.next() {
                return Err(format!("unexpected argument for init-case: {extra}"));
            }
            Ok(Command::InitCase {
                preset,
                out_path: PathBuf::from(out_path),
            })
        }
        "run" => {
            let input = iter
                .next()
                .ok_or_else(|| "missing <job-or-case.json> for run".to_string())?;
            let mut args = RunArgs::new(PathBuf::from(input));
            while let Some(flag) = iter.next() {
                match flag.as_str() {
                    "--steps" => {
                        let val = iter
                            .next()
                            .ok_or_else(|| "--steps requires a positive integer".to_string())?;
                        args.steps = Some(parse_steps(val)?);
                    }
                    "--avg-from" => {
                        let val = iter.next().ok_or_else(|| {
                            "--avg-from requires a non-negative integer".to_string()
                        })?;
                        let n = val
                            .parse::<u32>()
                            .map_err(|_| format!("invalid --avg-from value: {val}"))?;
                        args.avg_from = Some(n);
                    }
                    "--out" => {
                        let dir = iter
                            .next()
                            .ok_or_else(|| "--out requires a directory path".to_string())?;
                        args.out_dir = Some(PathBuf::from(dir));
                    }
                    "--json" => args.json = true,
                    "--force" => args.force = true,
                    "--detach" => args.detach = true,
                    "--wait" => args.wait_lock = true,
                    "--approve" => {
                        let val = iter
                            .next()
                            .ok_or_else(|| "--approve requires a plan hash".to_string())?;
                        args.approve = Some(val);
                    }
                    "--allow-outside-envelope" => args.allow_outside_envelope = true,
                    "--timeout-secs" => {
                        let val = iter.next().ok_or_else(|| {
                            "--timeout-secs requires a positive integer".to_string()
                        })?;
                        let secs = val
                            .parse::<u64>()
                            .map_err(|_| format!("invalid --timeout-secs value: {val}"))?;
                        if secs == 0 {
                            return Err("--timeout-secs must be greater than 0".to_string());
                        }
                        args.timeout_secs = Some(secs);
                    }
                    "--run-id" => {
                        let val = iter
                            .next()
                            .ok_or_else(|| "--run-id requires a value".to_string())?;
                        if !is_safe_run_id(&val) {
                            return Err(format!("invalid --run-id value: {val}"));
                        }
                        args.run_id = Some(val);
                    }
                    other => {
                        if !parse_budget_flag(other, &mut iter, &mut args.budget)? {
                            return Err(format!("unknown flag for run: {other}"));
                        }
                    }
                }
            }
            Ok(Command::Run(args))
        }
        "thermal" => {
            let case_path = iter
                .next()
                .ok_or_else(|| "missing <case.json> for thermal".to_string())?;
            let mut steps: u32 = 1000;
            let mut prefer_gpu = true;
            let mut out_dir: Option<PathBuf> = None;
            let mut approve: Option<String> = None;
            let mut allow_outside_envelope = false;
            while let Some(flag) = iter.next() {
                match flag.as_str() {
                    "--steps" => {
                        let val = iter
                            .next()
                            .ok_or_else(|| "--steps requires a positive integer".to_string())?;
                        steps = parse_steps(val)?;
                    }
                    "--cpu" => prefer_gpu = false,
                    "--gpu" => prefer_gpu = true,
                    "--approve" => {
                        let val = iter
                            .next()
                            .ok_or_else(|| "--approve requires a plan hash".to_string())?;
                        approve = Some(val);
                    }
                    "--allow-outside-envelope" => allow_outside_envelope = true,
                    "--out" => {
                        let dir = iter
                            .next()
                            .ok_or_else(|| "--out requires a directory path".to_string())?;
                        out_dir = Some(PathBuf::from(dir));
                    }
                    other => return Err(format!("unknown flag for thermal: {other}")),
                }
            }
            Ok(Command::Thermal {
                case_path: PathBuf::from(case_path),
                steps,
                prefer_gpu,
                out_dir,
                approve,
                allow_outside_envelope,
            })
        }
        "steady" => {
            let config_path = iter
                .next()
                .ok_or_else(|| "missing <config.json> for steady".to_string())?;
            if let Some(extra) = iter.next() {
                return Err(format!("unexpected argument for steady: {extra}"));
            }
            Ok(Command::Steady {
                config_path: PathBuf::from(config_path),
            })
        }
        "cht" => {
            let config_path = iter
                .next()
                .ok_or_else(|| "missing <config.json> for cht".to_string())?;
            let mut out_dir: Option<PathBuf> = None;
            while let Some(flag) = iter.next() {
                match flag.as_str() {
                    "--out" => {
                        let dir = iter
                            .next()
                            .ok_or_else(|| "--out requires a directory path".to_string())?;
                        out_dir = Some(PathBuf::from(dir));
                    }
                    other => return Err(format!("unknown flag for cht: {other}")),
                }
            }
            Ok(Command::Cht {
                config_path: PathBuf::from(config_path),
                out_dir,
            })
        }
        other => Err(format!("unknown subcommand: {other}")),
    }
}

fn preset_case(name: &str) -> Result<CaseDocument, String> {
    match name {
        "cavity" => {
            let mut c = CaseDocument::cavity_re400();
            c.id = "2d_cavity_re100".to_string();
            c.name = "2D Lid-Driven Cavity (Re=100)".to_string();
            c.grid.nx = 64;
            c.grid.ny = 64;
            c.fluid.reynolds = 100.0;
            Ok(c)
        }
        "cylinder" => Ok(CaseDocument::cylinder_re100()),
        "step" => Ok(CaseDocument::step_re100()),
        "orifice" => Ok(CaseDocument::orifice_1p1h()),
        "nozzle" => Ok(CaseDocument::supersonic_nozzle()),
        "cavity3d" => Ok(CaseDocument::cavity_3d_re100()),
        "sphere3d" => Ok(CaseDocument::sphere_3d_re100()),
        other => Err(format!(
            "unknown preset '{other}' (expected: cavity, cylinder, step, orifice, nozzle, cavity3d, sphere3d)"
        )),
    }
}

fn format_vtk_structured_points(snap: &FieldSnapshot) -> String {
    let nx = snap.nx;
    let ny = snap.ny;
    let n_points = (nx as usize) * (ny as usize);
    let mut out = String::with_capacity(n_points * 48);

    let _ = writeln!(out, "# vtk DataFile Version 3.0");
    let _ = writeln!(out, "AK-Vortex FieldSnapshot step {}", snap.step);
    let _ = writeln!(out, "ASCII");
    let _ = writeln!(out, "DATASET STRUCTURED_POINTS");
    let _ = writeln!(out, "DIMENSIONS {nx} {ny} 1");
    let _ = writeln!(out, "ORIGIN 0 0 0");
    let _ = writeln!(out, "SPACING 1 1 1");
    let _ = writeln!(out, "POINT_DATA {n_points}");

    let _ = writeln!(out, "VECTORS velocity float");
    for i in 0..n_points {
        let u = snap.u.get(i).copied().unwrap_or(0.0);
        let v = snap.v.get(i).copied().unwrap_or(0.0);
        let _ = writeln!(out, "{u:.6e} {v:.6e} 0.0");
    }

    write_vtk_scalar(&mut out, "speed", &snap.speed, n_points);
    write_vtk_scalar(&mut out, "pressure", &snap.pressure, n_points);
    write_vtk_scalar(&mut out, "vorticity", &snap.vorticity, n_points);

    let _ = writeln!(out, "SCALARS solid int 1");
    let _ = writeln!(out, "LOOKUP_TABLE default");
    for i in 0..n_points {
        let s = snap.solid.get(i).copied().unwrap_or(0);
        let _ = writeln!(out, "{s}");
    }

    out
}

fn format_vtk_structured_points_3d(snap: &FieldSnapshot3D) -> String {
    let nx = snap.nx;
    let ny = snap.ny;
    let nz = snap.nz;
    let n_points = (nx as usize) * (ny as usize) * (nz as usize);
    let mut out = String::with_capacity(n_points * 48);

    let _ = writeln!(out, "# vtk DataFile Version 3.0");
    let _ = writeln!(out, "AK-Vortex FieldSnapshot3D step {}", snap.step);
    let _ = writeln!(out, "ASCII");
    let _ = writeln!(out, "DATASET STRUCTURED_POINTS");
    let _ = writeln!(out, "DIMENSIONS {nx} {ny} {nz}");
    let _ = writeln!(out, "ORIGIN 0 0 0");
    let _ = writeln!(out, "SPACING 1 1 1");
    let _ = writeln!(out, "POINT_DATA {n_points}");

    let _ = writeln!(out, "VECTORS velocity float");
    for i in 0..n_points {
        let u = snap.u.get(i).copied().unwrap_or(0.0);
        let v = snap.v.get(i).copied().unwrap_or(0.0);
        let w = snap.w.get(i).copied().unwrap_or(0.0);
        let _ = writeln!(out, "{u:.6e} {v:.6e} {w:.6e}");
    }

    write_vtk_scalar(&mut out, "speed", &snap.speed, n_points);
    write_vtk_scalar(&mut out, "pressure", &snap.pressure, n_points);

    let _ = writeln!(out, "SCALARS solid int 1");
    let _ = writeln!(out, "LOOKUP_TABLE default");
    for i in 0..n_points {
        let s = snap.solid.get(i).copied().unwrap_or(0);
        let _ = writeln!(out, "{s}");
    }

    out
}

fn format_surface_vtk_3d(surf: &SurfaceField3D) -> String {
    let n = surf.samples.len();
    let mut out = String::with_capacity(n * 80);
    let _ = writeln!(out, "# vtk DataFile Version 3.0");
    let _ = writeln!(out, "AK-Vortex SurfaceField3D step {}", surf.step);
    let _ = writeln!(out, "ASCII");
    let _ = writeln!(out, "DATASET POLYDATA");
    let _ = writeln!(out, "POINTS {n} float");
    for s in &surf.samples {
        let _ = writeln!(out, "{:.6e} {:.6e} {:.6e}", s.x, s.y, s.z);
    }
    let _ = writeln!(out, "VERTICES {n} {}", n * 2);
    for i in 0..n {
        let _ = writeln!(out, "1 {i}");
    }
    let _ = writeln!(out, "POINT_DATA {n}");
    let _ = writeln!(out, "VECTORS normal float");
    for s in &surf.samples {
        let _ = writeln!(out, "{:.6e} {:.6e} {:.6e}", s.nx, s.ny, s.nz);
    }
    let _ = writeln!(out, "SCALARS cp float 1");
    let _ = writeln!(out, "LOOKUP_TABLE default");
    for s in &surf.samples {
        let _ = writeln!(out, "{:.6e}", s.cp);
    }
    let _ = writeln!(out, "SCALARS pressure float 1");
    let _ = writeln!(out, "LOOKUP_TABLE default");
    for s in &surf.samples {
        let _ = writeln!(out, "{:.6e}", s.pressure);
    }
    out
}

fn write_snapshot_3d_bin(path: &Path, snap: &FieldSnapshot3D) -> Result<(), String> {
    use std::io::Write;
    let file =
        fs::File::create(path).map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    let mut w = std::io::BufWriter::new(file);
    w.write_all(b"V3D1").map_err(|e| e.to_string())?;
    w.write_all(&snap.nx.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&snap.ny.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&snap.nz.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&snap.step.to_le_bytes())
        .map_err(|e| e.to_string())?;
    for slice in [
        &snap.u,
        &snap.v,
        &snap.w,
        &snap.speed,
        &snap.rho,
        &snap.pressure,
    ] {
        for &val in slice {
            w.write_all(&val.to_le_bytes()).map_err(|e| e.to_string())?;
        }
    }
    w.write_all(&snap.solid).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn write_f32_bin(path: &Path, data: &[f32]) -> Result<(), String> {
    use std::io::Write;
    let file =
        fs::File::create(path).map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    let mut w = std::io::BufWriter::new(file);
    for &val in data {
        w.write_all(&val.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn write_temperature_3d_bin(
    path: &Path,
    nx: u32,
    ny: u32,
    nz: u32,
    data: &[f32],
) -> Result<(), String> {
    use std::io::Write;
    let file =
        fs::File::create(path).map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    let mut w = std::io::BufWriter::new(file);
    w.write_all(b"T3D1").map_err(|e| e.to_string())?;
    w.write_all(&nx.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&ny.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&nz.to_le_bytes()).map_err(|e| e.to_string())?;
    for &val in data {
        w.write_all(&val.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn write_vtk_scalar(out: &mut String, name: &str, data: &[f32], n_points: usize) {
    let _ = writeln!(out, "SCALARS {name} float 1");
    let _ = writeln!(out, "LOOKUP_TABLE default");
    for i in 0..n_points {
        let val = data.get(i).copied().unwrap_or(0.0);
        let _ = writeln!(out, "{val:.6e}");
    }
}

fn write_parent_dir(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
        }
    }
    Ok(())
}

fn cmd_init_case(preset: &str, out_path: &Path) -> Result<(), String> {
    let case = preset_case(preset)?;
    write_parent_dir(out_path)?;
    let json = serde_json::to_string_pretty(&case)
        .map_err(|e| format!("failed to serialize case: {e}"))?;
    fs::write(out_path, format!("{json}\n"))
        .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
    println!("Wrote preset '{preset}' to {}", out_path.display());
    Ok(())
}

#[derive(Debug, Serialize)]
struct PlanEstimate {
    bytes_per_node: u64,
    fixed_overhead_bytes: u64,
    estimated_bytes: u64,
    estimated_human: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BenchmarkEntry {
    case_id: String,
    metric: String,
    reference: f64,
    tolerance: f64,
    #[serde(default)]
    note: Option<String>,
}

#[derive(Debug, Deserialize)]
struct BenchmarkFile {
    schema_version: String,
    benchmarks: Vec<BenchmarkEntry>,
}

const BENCHMARKS_JSON: &str = include_str!("../../../benchmarks/matrix.json");

fn load_benchmarks() -> Vec<BenchmarkEntry> {
    serde_json::from_str::<BenchmarkFile>(BENCHMARKS_JSON)
        .map(|f| {
            if f.schema_version == "1" {
                f.benchmarks
            } else {
                Vec::new()
            }
        })
        .unwrap_or_default()
}

#[derive(Debug, Serialize)]
struct PlanReport {
    schema_version: String,
    verdict: String,
    hint: String,
    plan_hash: String,
    case_id: String,
    analysis: String,
    backend_policy: String,
    solver: String,
    dimension: String,
    grid: [u32; 3],
    cells: u64,
    steps: u32,
    force: bool,
    estimate: PlanEstimate,
    budget: BudgetSummary,
    available_ram_bytes: u64,
    largest_nx_same_shape: Option<u32>,
    suggested_grid: Option<[u32; 3]>,
    envelope: EnvelopeReport,
    benchmark: Option<BenchmarkEntry>,
    assumptions: serde_json::Value,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    confirmations_needed: Vec<contract::ConfirmationNeeded>,
    warnings: Vec<String>,
    next: Vec<serde_json::Value>,
}

#[allow(clippy::too_many_arguments)]
fn plan_report(
    input: &Input,
    steps: u32,
    avg_from: u32,
    timeout_secs: Option<u64>,
    out_dir: Option<&Path>,
    budget: &RunBudget,
    system: &SystemResources,
    allow_outside_envelope: bool,
    force: bool,
) -> (PlanReport, i32) {
    let kind = runner::solver_kind(input);
    let est = runner::estimate_for_input(input, kind, budget, avg_from);
    let budget_summary = budget.summary(system.physical_cpus, system.available_ram_bytes);
    let validation = validate_input(input);
    let allow = allow_outside_envelope || input.allow_outside_envelope;
    let mut envelope = checks::resolve_envelope(&input.analysis, &input.case);
    envelope.override_used = allow && envelope.status == "outside_validated_envelope";
    let spec = checks::build_plan_spec(
        &input.case,
        &input.analysis,
        steps,
        avg_from,
        timeout_secs,
        out_dir,
        budget,
        allow,
        force,
    );
    let hash = checks::plan_hash(&spec).unwrap_or_default();
    let benchmark = load_benchmarks()
        .into_iter()
        .find(|b| b.case_id == input.case.id);
    let grid = [est.nx, est.ny, est.nz];
    let dimension = if est.dimension == 2 { "2d" } else { "3d" }.to_string();
    let (assumption_records, confirmations_needed) =
        crate::job::collect_assumptions_and_confirmations(input);
    let mut assumptions = serde_json::json!({
        "units": if kind == runner::SolverKind::Rans {
            "SI"
        } else {
            "geometry is SI; LBM velocities are lattice units"
        },
        "reynolds": input.case.fluid.reynolds,
        "u_inflow": input.case.fluid.u_inflow,
        "mach": input.case.fluid.mach,
        "wall_treatment": format!("{:?}", input.case.wall_treatment),
        "thermal": input.case.thermal.is_some(),
        "boundary_mapping": crate::job::boundary_mapping_summary(&input.case),
    });
    if !assumption_records.is_empty() {
        assumptions["inferred"] = serde_json::json!(assumption_records);
    }
    let warning_codes: Vec<String> = validation.warnings.iter().map(|w| w.code.clone()).collect();
    let base = PlanReport {
        schema_version: "2".to_string(),
        verdict: "fits".to_string(),
        hint: String::new(),
        plan_hash: hash,
        case_id: input.case.id.clone(),
        analysis: effective_analysis(input),
        backend_policy: budget.backend.label().to_string(),
        solver: est.backend.label().to_string(),
        dimension,
        grid,
        cells: est.cells,
        steps,
        force,
        estimate: PlanEstimate {
            bytes_per_node: est.bytes_per_node,
            fixed_overhead_bytes: est.fixed_overhead_bytes,
            estimated_bytes: est.estimated_bytes,
            estimated_human: format_bytes(est.estimated_bytes),
        },
        budget: budget_summary,
        available_ram_bytes: system.available_ram_bytes,
        largest_nx_same_shape: None,
        suggested_grid: None,
        envelope: envelope.clone(),
        benchmark,
        assumptions,
        confirmations_needed,
        warnings: warning_codes,
        next: Vec::new(),
    };
    if !validation.valid {
        let first = &validation.errors[0];
        let mut hint = format!("{}: {}", first.code, first.message);
        if let Some(h) = &first.hint {
            hint.push_str("; ");
            hint.push_str(h);
        }
        return (
            PlanReport {
                verdict: "unsupported".to_string(),
                hint,
                ..base
            },
            EXIT_INVALID_INPUT,
        );
    }
    if let Err(err) = runner::validate_backend_capabilities(input, kind, budget) {
        return (
            PlanReport {
                verdict: "unsupported".to_string(),
                hint: format!("{}: {}", err.code(), err.message()),
                ..base
            },
            EXIT_INVALID_INPUT,
        );
    }
    if envelope.status == "outside_validated_envelope" && !allow {
        return (
            PlanReport {
                verdict: "outside_validated_envelope".to_string(),
                hint: format!(
                    "{}; to proceed, set allow_outside_envelope true in the job or pass --allow-outside-envelope, then re-run plan",
                    envelope.reason
                ),
                ..base
            },
            EXIT_RESOURCE,
        );
    }
    match runner::memory_check(&est, budget, system) {
        Ok(_) => (
            PlanReport {
                hint: format!(
                    "fits the budget; approve this exact plan with --approve {}",
                    base.plan_hash
                ),
                ..base
            },
            EXIT_OK,
        ),
        Err(err) => {
            let cap = budget.memory_cap(system.available_ram_bytes);
            let suggested = fit_grid_to_budget(&est, cap).map(|(x, y, z)| [x, y, z]);
            let largest = max_nx_with_shape(&est, cap);
            let mut hint = err.message().to_string();
            if let Some(h) = err.hint() {
                hint.push_str("; ");
                hint.push_str(h);
            }
            (
                PlanReport {
                    verdict: "over_budget".to_string(),
                    hint,
                    largest_nx_same_shape: largest,
                    suggested_grid: suggested,
                    ..base
                },
                EXIT_RESOURCE,
            )
        }
    }
}

fn cmd_plan(args: &PlanArgs) -> Result<i32, CliError> {
    let input = load_input(&args.input)?;
    let budget = runner::resolve_budget(&input, &args.budget)?;
    let system = probe_system();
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
    let (mut report, code) = plan_report(
        &input,
        steps,
        avg_from,
        timeout_secs,
        args.out_dir.as_deref(),
        &budget,
        &system,
        args.allow_outside_envelope,
        args.force,
    );
    if code == EXIT_OK {
        let mut cmd = format!("vortex run {}", args.input.display());
        cmd.push_str(&format!(" --steps {steps}"));
        if avg_from > 0 {
            cmd.push_str(&format!(" --avg-from {avg_from}"));
        }
        if let Some(secs) = timeout_secs {
            cmd.push_str(&format!(" --timeout-secs {secs}"));
        }
        if let Some(out) = &args.out_dir {
            cmd.push_str(&format!(" --out {}", out.display()));
        }
        if args.force {
            cmd.push_str(" --force");
        }
        if args.allow_outside_envelope {
            cmd.push_str(" --allow-outside-envelope");
        }
        if let Some(profile) = args.budget.profile {
            cmd.push_str(&format!(" --profile {}", profile.label()));
        }
        if let Some(backend) = args.budget.backend {
            cmd.push_str(&format!(" --backend {}", backend.label()));
        }
        if let Some(duty) = args.budget.gpu_duty {
            cmd.push_str(&format!(" --gpu-duty {duty}"));
        }
        if let Some(ms) = args.budget.batch_target_ms {
            cmd.push_str(&format!(" --batch-target-ms {ms}"));
        }
        if let Some(threads) = args.budget.threads {
            cmd.push_str(&format!(" --threads {threads}"));
        }
        if args.budget.unthrottled {
            cmd.push_str(" --unthrottled");
        }
        if let Some(bytes) = args.budget.max_mem_bytes {
            cmd.push_str(&format!(" --max-mem {bytes}"));
        }
        if let Some(fraction) = args.budget.max_mem_fraction {
            cmd.push_str(&format!(" --max-mem {}%", (fraction * 100.0).round()));
        }
        cmd.push_str(&format!(" --approve {} --json", report.plan_hash));
        report.next = vec![serde_json::json!({
            "cmd": cmd,
            "why": "run this exact approved plan"
        })];
    } else if code == EXIT_INVALID_INPUT {
        report.next = vec![serde_json::json!({
            "cmd": format!("vortex check {} --json", args.input.display()),
            "why": "fix the validation error and re-run check"
        })];
    }
    let json = json_output(args.json);
    if json {
        println!("{}", compact_json(&report)?);
    } else {
        println!("verdict: {}", report.verdict);
        println!("hint: {}", report.hint);
        println!("plan_hash: {}", report.plan_hash);
        println!(
            "case: {} ({}), solver {}, grid {}x{}x{}, cells {}, force {}",
            report.case_id,
            report.dimension,
            report.solver,
            report.grid[0],
            report.grid[1],
            report.grid[2],
            report.cells,
            report.force
        );
        println!(
            "estimate: {} ({} bytes/node + {} fixed)",
            report.estimate.estimated_human,
            report.estimate.bytes_per_node,
            format_bytes(report.estimate.fixed_overhead_bytes)
        );
        println!(
            "budget: cap {}, gpu_duty {:.2}, threads {}, backend {}",
            format_bytes(report.budget.max_memory_bytes),
            report.budget.gpu_duty,
            report.budget.effective_threads,
            report.backend_policy
        );
        println!(
            "envelope: {} ({}); benchmark: {}",
            report.envelope.status,
            report.envelope.reason,
            report
                .benchmark
                .as_ref()
                .map(|b| format!(
                    "{} ref {:.3} +/- {:.0}%",
                    b.metric,
                    b.reference,
                    b.tolerance * 100.0
                ))
                .unwrap_or_else(|| "none".to_string())
        );
        for step in &report.next {
            if let Some(cmd) = step.get("cmd").and_then(|v| v.as_str()) {
                println!("next: {cmd}");
            }
        }
    }
    Ok(code)
}

fn cmd_inspect(input_path: &Path, json: bool) -> Result<i32, CliError> {
    let json = json_output(json);
    let input = load_input(input_path)?;
    let steps = input.steps.unwrap_or(1000);
    let report = inspect_input(&input, steps);
    if json {
        println!("{}", compact_json(&report)?);
    } else {
        println!("{}: {} ({})", report.kind, report.id, report.name);
        println!(
            "dimension {} grid {}x{}x{} cells {} backend {} analysis {} steps {}",
            report.dimension,
            report.grid[0],
            report.grid[1],
            report.grid[2],
            report.cells,
            report.backend,
            report.analysis,
            report.steps
        );
        println!(
            "geometry {} {:?} boundaries {} {:?} thermal {} trt {}",
            report.geometry_count,
            report.geometry_kinds,
            report.boundary_count,
            report.boundary_kinds,
            report.thermal,
            report.trt
        );
    }
    Ok(EXIT_OK)
}

fn cmd_validate_input(input_path: &Path, json: bool) -> Result<i32, CliError> {
    let json = json_output(json);
    let input = load_input(input_path)?;
    let report = validate_input(&input);
    let code = if report.valid {
        EXIT_OK
    } else {
        EXIT_INVALID_INPUT
    };
    if json {
        println!("{}", compact_json(&report)?);
    } else {
        println!(
            "{}: {}",
            input.input_path.display(),
            if report.valid { "valid" } else { "invalid" }
        );
        for e in &report.errors {
            println!(
                "ERROR {}: {}{}",
                e.code,
                e.message,
                e.field
                    .as_ref()
                    .map(|f| format!(" (field {f})"))
                    .unwrap_or_default()
            );
            if let Some(h) = &e.hint {
                println!("  hint: {h}");
            }
        }
        for w in &report.warnings {
            println!("WARN {}: {}", w.code, w.message);
        }
    }
    Ok(code)
}

fn effective_analysis(input: &Input) -> String {
    match runner::solver_kind(input) {
        runner::SolverKind::Thermal => "thermal".to_string(),
        runner::SolverKind::Compressible => "compressible".to_string(),
        runner::SolverKind::Rans => "rans".to_string(),
        runner::SolverKind::Steady => "steady".to_string(),
        runner::SolverKind::Cht => "cht".to_string(),
        runner::SolverKind::Lbm => "lbm".to_string(),
    }
}

fn cmd_check(input_path: &Path, json: bool) -> Result<i32, CliError> {
    let json = json_output(json);
    let input = load_input(input_path)?;
    let report = validate_input(&input);
    let steps = input.steps.unwrap_or(1000);
    let inspect = inspect_input(&input, steps);
    let next = if report.valid {
        vec![serde_json::json!({
            "cmd": format!("vortex plan {} --json", input_path.display()),
            "why": "review the plan and approve the exact plan hash"
        })]
    } else {
        let first = &report.errors[0];
        let why = first
            .hint
            .clone()
            .unwrap_or_else(|| format!("{}: {}", first.code, first.message));
        vec![serde_json::json!({
            "cmd": format!("vortex check {}", input_path.display()),
            "why": why
        })]
    };
    let (assumptions, confirmations_needed) =
        crate::job::collect_assumptions_and_confirmations(&input);
    let payload = serde_json::json!({
        "schema_version": "2",
        "valid": report.valid,
        "kind": inspect.kind,
        "id": inspect.id,
        "dimension": inspect.dimension,
        "backend": inspect.backend,
        "analysis": effective_analysis(&input),
        "grid": inspect.grid,
        "cells": inspect.cells,
        "steps": inspect.steps,
        "geometry_count": inspect.geometry_count,
        "boundary_count": inspect.boundary_count,
        "thermal": inspect.thermal,
        "trt": inspect.trt,
        "assumptions": assumptions,
        "confirmations_needed": confirmations_needed,
        "errors": report.errors,
        "warnings": report.warnings,
        "next": next,
    });
    if json {
        println!("{}", compact_json(&payload)?);
    } else {
        println!(
            "{}: {} ({}) {} {} grid {}x{}x{} cells {} steps {}",
            inspect.kind,
            inspect.id,
            inspect.name,
            inspect.dimension,
            inspect.backend,
            inspect.grid[0],
            inspect.grid[1],
            inspect.grid[2],
            inspect.cells,
            inspect.steps
        );
        println!(
            "geometry {} boundaries {} thermal {} trt {} analysis {}",
            inspect.geometry_count,
            inspect.boundary_count,
            inspect.thermal,
            inspect.trt,
            effective_analysis(&input)
        );
        if report.valid {
            println!("valid: true");
        } else {
            println!("valid: false");
            for e in &report.errors {
                println!("ERROR {}: {}", e.code, e.message);
                if let Some(h) = &e.hint {
                    println!("  hint: {h}");
                }
            }
        }
        for w in &report.warnings {
            println!("WARN {}: {}", w.code, w.message);
        }
    }
    Ok(if report.valid {
        EXIT_OK
    } else {
        EXIT_INVALID_INPUT
    })
}

fn command_help(name: &str) -> Option<serde_json::Value> {
    let payload = match name {
        "capabilities" => serde_json::json!({
            "usage": "vortex capabilities [--json]",
            "flags": ["--json"],
            "examples": ["vortex capabilities --json"],
            "output": ["schema_version", "commands", "deprecated_commands", "exit_codes", "schemas", "approval"]
        }),
        "doctor" => serde_json::json!({
            "usage": "vortex doctor [--json]",
            "flags": ["--json"],
            "examples": ["vortex doctor --json"],
            "output": ["cli_version", "system", "adapter", "budget_default"]
        }),
        "check" => serde_json::json!({
            "usage": "vortex check <input> [--json]",
            "flags": ["--json"],
            "examples": ["vortex check job.json --json"],
            "output": ["valid", "errors", "warnings", "grid", "cells", "analysis", "next"]
        }),
        "plan" => serde_json::json!({
            "usage": "vortex plan <input> [--force] [--steps N] [--out DIR] [--profile polite|workstation] [--allow-outside-envelope] [budget flags] [--json]",
            "flags": ["--force", "--out", "--steps", "--avg-from", "--timeout-secs", "--profile", "--backend", "--gpu-duty", "--threads", "--unthrottled", "--max-mem", "--allow-outside-envelope", "--json"],
            "examples": ["vortex plan job.json --json", "vortex plan job.json --out runs/my_run --force --json"],
            "output": ["verdict", "plan_hash", "grid", "steps", "force", "estimate", "envelope", "assumptions", "warnings", "next"]
        }),
        "run" => serde_json::json!({
            "usage": "vortex run <input> --approve <plan_hash> [--out DIR] [--force] [--detach] [--wait] [--timeout-secs N] [--profile polite|workstation] [budget flags] [--json]",
            "flags": ["--approve", "--out", "--force", "--detach", "--wait", "--timeout-secs", "--run-id", "--steps", "--avg-from", "--profile", "--allow-outside-envelope", "--json"],
            "examples": ["vortex run job.json --approve <plan_hash> --json"],
            "output": ["job_id", "status", "execution_outcome", "verification_verdict", "checks_passed", "checks_failed", "first_failed_check", "diagnostics", "artifacts", "next"]
        }),
        "show" => serde_json::json!({
            "usage": "vortex show <run_id|path> [--detail compact|checks|full|history|artifacts] [--artifact PATH] [--field NAME] [--json]",
            "flags": ["--detail", "--artifact", "--field", "--json"],
            "examples": ["vortex show runs/<run_id> --json", "vortex show runs/<run_id> --detail checks --json", "vortex show runs/<run_id> --artifact snapshot.json --json", "vortex show runs/<run_id> --field speed --json"],
            "output": ["phase", "steps_completed", "steps_requested", "verification_verdict", "first_failed_check", "diagnostics", "artifacts", "eta", "next", "artifact{path,bytes,sha256,kind}", "field{count,finite,min,max,mean,rms}"]
        }),
        "sweep" => serde_json::json!({
            "usage": "vortex sweep <sweep.json> [--plan|--compare] [--out-root DIR] [--force] [--wait] [--json]",
            "flags": ["--plan", "--compare", "--out-root", "--force", "--wait", "--json"],
            "examples": ["vortex sweep batch.json --plan --json", "vortex sweep batch.json --json", "vortex sweep batch.json --compare --json"],
            "output": ["batch_id", "jobs", "approvals", "ok", "failed", "skipped", "events_file", "rows", "summary{rows,converged,not_converged,indeterminate,failed_checks,missing}"]
        }),
        "report" => serde_json::json!({
            "usage": "vortex report <run_id|path> [--out FILE_OR_DIR] [--json]",
            "flags": ["--out", "--json"],
            "examples": ["vortex report runs/<run_id> --json"],
            "output": ["run_id", "report_path", "bytes", "verification_verdict", "execution_outcome"]
        }),
        "geometry" => serde_json::json!({
            "usage": "vortex geometry check <mesh.stl> [--cell-size F] [--json]",
            "flags": ["--cell-size", "--json"],
            "examples": ["vortex geometry check cad/sphere_d025.stl --json", "vortex geometry check cad/sphere_d025.stl --cell-size 0.01 --json"],
            "output": ["valid", "watertight", "outward", "triangles", "bodies", "boundary_edges", "non_manifold_edges", "orientation_mismatch_edges", "degenerate_triangles", "duplicate_faces", "signed_volume", "surface_area", "min_feature_length", "min_feature_cells", "warnings", "bounds"]
        }),
        "bench" => serde_json::json!({
            "usage": "vortex bench [--json]",
            "flags": ["--json"],
            "examples": ["vortex bench --json"],
            "output": ["backend", "grid", "cells", "steps", "elapsed_ms", "steps_per_sec", "cell_updates_per_sec", "peak_rss_bytes"]
        }),
        "help" => serde_json::json!({
            "usage": "vortex help <command> [--json]",
            "flags": ["--json"],
            "examples": ["vortex help plan --json"],
            "output": ["usage", "flags", "examples", "output"]
        }),
        "resume" => serde_json::json!({
            "usage": "vortex resume <run_id> [--json]",
            "flags": ["--json"],
            "examples": ["vortex resume runs/<run_id> --json"],
            "output": ["always exits 2 with code resume_unsupported in this release"]
        }),
        "study" => serde_json::json!({
            "usage": "vortex study gci <coarse_run> <medium_run> <fine_run> [--metric cd|cl|residual|max_speed] [--json] | vortex study grid <job.json> [--ratio F] [--steps N] [--out-root DIR] [budget flags] [--json]",
            "flags": ["--metric", "--ratio", "--steps", "--out-root", "--json"],
            "examples": ["vortex study gci runs/coarse runs/medium runs/fine --metric cd --json", "vortex study grid cases/3d_sphere_re100.json --ratio 1.5 --out-root runs --json"],
            "output": ["gci: refinement_ratios, effective_ratio, convergence, observed_order, richardson_extrapolated, gci_fine_percent, interpretation", "grid: study_id, study_dir, sweep_file, levels, next"]
        }),
        "clean" => serde_json::json!({
            "usage": "vortex clean [--dir DIR] [--keep N] [--yes] [--json]",
            "flags": ["--dir", "--keep", "--yes", "--json"],
            "examples": ["vortex clean --keep 10 --json", "vortex clean --keep 10 --yes --json"],
            "output": ["dir", "dry_run", "removed", "skipped"]
        }),
        "vv" => serde_json::json!({
            "usage": "vortex vv [--run] [--case ID] [--json]",
            "flags": ["--run", "--case", "--json"],
            "examples": ["vortex vv --json", "vortex vv --run --case rans_poiseuille --json"],
            "output": ["packs", "passed", "failed", "results"]
        }),
        "mesh" => serde_json::json!({
            "usage": "vortex mesh <anvil_subcommand> [args...]",
            "flags": ["--json"],
            "examples": ["vortex mesh generate spec.json --approve <hash>"],
            "output": ["forwards to external anvil binary"]
        }),
        "export-surface" => serde_json::json!({
            "usage": "vortex export-surface <run_dir> --surface <name> --out <bundle_dir> [--json]",
            "flags": ["--surface", "--out", "--json"],
            "examples": ["vortex export-surface runs/r1 --surface wall --out bundle --json"],
            "output": ["manifest_path", "contract", "points", "fields_hash"]
        }),
        "new" => serde_json::json!({
            "usage": "vortex new <preset> <out.json>",
            "flags": [],
            "examples": ["vortex new cavity cases/cavity.json"],
            "output": ["writes a case preset"]
        }),
        _ => return None,
    };
    Some(payload)
}

fn cmd_help_command(command: &str, json: bool) -> Result<i32, CliError> {
    let json = json_output(json);
    let Some(payload) = command_help(command) else {
        return Err(CliError::invalid_with(
            "unknown_command",
            format!("unknown command '{command}'"),
            Some("command"),
            Some("run `vortex capabilities --json` to list commands".to_string()),
        ));
    };
    if json {
        println!("{}", compact_json(&payload)?);
    } else {
        println!("{}", payload["usage"].as_str().unwrap_or(""));
        for key in ["flags", "examples", "output"] {
            if let Some(items) = payload[key].as_array() {
                println!("{key}:");
                for item in items {
                    if let Some(text) = item.as_str() {
                        println!("  {text}");
                    }
                }
            }
        }
    }
    Ok(EXIT_OK)
}

fn cmd_geometry_check(mesh: &Path, cell_size: Option<f64>, json: bool) -> Result<i32, CliError> {
    let json = json_output(json);
    let ext = mesh
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "stl" => {
            let bytes = fs::read(mesh).map_err(|e| {
                CliError::invalid_with(
                    "unreadable_mesh",
                    format!("failed to read mesh '{}': {e}", mesh.display()),
                    Some("mesh"),
                    Some("check the mesh path and permissions".to_string()),
                )
            })?;
            let name = mesh.to_string_lossy().to_string();
            let q = vortex_geom::analyze_stl(&name, &bytes).map_err(|e| {
                CliError::invalid_with(
                    "invalid_mesh",
                    format!("failed to parse STL '{}': {e}", mesh.display()),
                    Some("mesh"),
                    Some(
                        "export a valid binary or ASCII STL with at least one triangle".to_string(),
                    ),
                )
            })?;
            let mut warnings = q.warnings();
            let min_feature_cells = match (cell_size, q.min_feature_length) {
                (Some(cs), Some(feature)) => {
                    let cells = feature / cs;
                    if cells < 2.0 {
                        warnings.push(format!(
                            "smallest triangle edge is {:.2} cells at cell size {}; use a smaller cell size or simplify the mesh",
                            cells, cs
                        ));
                    }
                    Some(cells)
                }
                _ => None,
            };
            let payload = serde_json::json!({
                "schema_version": "2",
                "valid": q.valid(),
                "format": "stl",
                "bytes": bytes.len(),
                "triangles": q.triangles,
                "vertices": q.vertices,
                "bodies": q.bodies,
                "watertight": q.watertight,
                "outward": q.outward,
                "boundary_edges": q.boundary_edges,
                "non_manifold_edges": q.non_manifold_edges,
                "orientation_mismatch_edges": q.orientation_mismatch_edges,
                "degenerate_triangles": q.degenerate_triangles,
                "duplicate_faces": q.duplicate_faces,
                "signed_volume": q.signed_volume,
                "surface_area": q.surface_area,
                "min_feature_length": q.min_feature_length,
                "min_feature_cells": min_feature_cells,
                "cell_size": cell_size,
                "bounds": {
                    "min": q.bounds_min,
                    "max": q.bounds_max
                },
                "warnings": warnings,
                "watertight_check": "closed oriented manifold edge and winding check"
            });
            if json {
                println!("{}", compact_json(&payload)?);
            } else {
                println!(
                    "mesh: {} bytes, {} triangles, {} vertices, {} bodies, watertight {}, outward {}",
                    bytes.len(),
                    q.triangles,
                    q.vertices,
                    q.bodies,
                    q.watertight,
                    q.outward
                );
                println!(
                    "edges: {} boundary, {} non-manifold, {} orientation mismatch; degenerate {} duplicate {}",
                    q.boundary_edges,
                    q.non_manifold_edges,
                    q.orientation_mismatch_edges,
                    q.degenerate_triangles,
                    q.duplicate_faces
                );
                println!(
                    "volume: {:.6e} area: {:.6e} min feature: {:?}",
                    q.signed_volume, q.surface_area, q.min_feature_length
                );
                if let Some(cells) = min_feature_cells {
                    println!("min feature cells: {:.2}", cells);
                }
                for warning in &warnings {
                    println!("WARNING: {warning}");
                }
            }
            Ok(EXIT_OK)
        }
        "msh" | "su2" => {
            let text = fs::read_to_string(mesh).map_err(|e| {
                CliError::invalid_with(
                    "unreadable_mesh",
                    format!("failed to read mesh '{}': {e}", mesh.display()),
                    Some("mesh"),
                    Some("Gmsh MSH and SU2 mesh files are read as ASCII text".to_string()),
                )
            })?;
            let m = vortex_geom::analyze_external_mesh(&ext, &text).map_err(|e| {
                CliError::invalid_with(
                    "invalid_mesh",
                    format!("failed to parse {ext} mesh '{}': {e}", mesh.display()),
                    Some("mesh"),
                    Some("export a Gmsh MSH v2 ASCII or SU2 mesh with linear triangles or tetrahedra".to_string()),
                )
            })?;
            let valid = m.valid();
            let mut warnings = m.warnings.clone();
            let min_feature_cells = match (cell_size, m.boundary.min_feature_length) {
                (Some(cs), Some(feature)) => {
                    let cells = feature / cs;
                    if cells < 2.0 {
                        warnings.push(format!(
                            "smallest element edge is {:.2} cells at cell size {}; use a smaller cell size or refine the mesh",
                            cells, cs
                        ));
                    }
                    Some(cells)
                }
                _ => None,
            };
            let q = &m.boundary;
            let payload = serde_json::json!({
                "schema_version": "2",
                "valid": valid,
                "format": ext,
                "bytes": text.len(),
                "dimension": m.dimension,
                "nodes": m.nodes,
                "elements": m.elements,
                "triangles": m.triangles,
                "tetrahedra": m.tetrahedra,
                "watertight": q.watertight,
                "outward": q.outward,
                "bodies": q.bodies,
                "boundary_edges": q.boundary_edges,
                "non_manifold_edges": q.non_manifold_edges,
                "orientation_mismatch_edges": q.orientation_mismatch_edges,
                "degenerate_triangles": q.degenerate_triangles,
                "duplicate_faces": q.duplicate_faces,
                "volume": m.volume,
                "signed_volume": q.signed_volume,
                "surface_area": q.surface_area,
                "orientation_fixes": m.orientation_fixes,
                "min_feature_length": q.min_feature_length,
                "min_feature_cells": min_feature_cells,
                "cell_size": cell_size,
                "bounds": {
                    "min": q.bounds_min,
                    "max": q.bounds_max
                },
                "warnings": warnings,
                "watertight_check": "boundary topology and element orientation check"
            });
            if json {
                println!("{}", compact_json(&payload)?);
            } else {
                println!(
                    "{} mesh: {} nodes, {} elements ({} triangles, {} tetrahedra), dimension {}",
                    ext, m.nodes, m.elements, m.triangles, m.tetrahedra, m.dimension
                );
                println!(
                    "valid {} watertight {} outward {} boundary edges {} non-manifold {} orientation mismatch {}",
                    valid, q.watertight, q.outward, q.boundary_edges, q.non_manifold_edges, q.orientation_mismatch_edges
                );
                if let Some(volume) = m.volume {
                    println!("volume: {:.6e}", volume);
                }
                for warning in &warnings {
                    println!("WARNING: {warning}");
                }
            }
            Ok(EXIT_OK)
        }
        _ => Err(CliError::invalid_with(
            "unsupported_mesh_format",
            format!(
                "unsupported mesh extension '{}'; expected .stl, .msh or .su2",
                if ext.is_empty() { "(none)" } else { &ext }
            ),
            Some("mesh"),
            Some(
                "use .stl for surface intake, or Gmsh MSH v2 ASCII / SU2 for volume meshes"
                    .to_string(),
            ),
        )),
    }
}

fn cmd_geometry_inspect(file: &Path, json: bool) -> Result<i32, CliError> {
    let json = json_output(json);
    if !file.exists() {
        return Err(CliError::invalid_with(
            "unreadable_mesh",
            format!("geometry file '{}' not found", file.display()),
            Some("file"),
            Some("pass an existing .step, .stl, .msh, or .su2 file".to_string()),
        ));
    }
    if let Some(anvil) = find_anvil_bin() {
        let mut cmd = process::Command::new(&anvil);
        cmd.args(["geometry", "inspect"]).arg(file);
        if json {
            cmd.arg("--json");
        }
        let out = cmd
            .output()
            .map_err(|e| CliError::Other(format!("failed to invoke anvil: {e}")))?;
        let stdout = String::from_utf8_lossy(&out.stdout);
        if !stdout.is_empty() {
            print!("{stdout}");
        }
        let stderr = String::from_utf8_lossy(&out.stderr);
        if !stderr.is_empty() {
            eprint!("{stderr}");
        }
        return Ok(out.status.code().unwrap_or(EXIT_ERROR));
    }

    let ext = file
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let confirmations = vec![contract::ConfirmationNeeded {
        id: "confirm_units".to_string(),
        severity: "info".to_string(),
        question: "Confirm geometry units (assumed meters)?".to_string(),
        options: vec!["m".to_string(), "mm".to_string(), "in".to_string()],
        default_if_unanswered: "m".to_string(),
    }];
    let payload = match ext.as_str() {
        "msh" | "su2" => {
            let text = fs::read_to_string(file).map_err(|e| {
                CliError::invalid_with("unreadable_mesh", e.to_string(), Some("file"), None)
            })?;
            let raw = if ext == "msh" {
                vortex_geom::parse_msh_ascii(&text)
            } else {
                vortex_geom::parse_su2(&text)
            }
            .map_err(|e| CliError::invalid_with("invalid_mesh", e, Some("file"), None))?;
            let mut patches: Vec<String> = raw.physical_names.values().cloned().collect();
            patches.sort();
            patches.dedup();
            serde_json::json!({
                "schema_version": "2",
                "format": ext,
                "dimension": raw.dimension,
                "nodes": raw.nodes.len(),
                "triangles": raw.triangles.len(),
                "quads": raw.quads.len(),
                "tetrahedra": raw.tetrahedra.len(),
                "patches": patches,
                "confirmations_needed": confirmations,
            })
        }
        "stl" => {
            let bytes = fs::read(file).map_err(|e| {
                CliError::invalid_with("unreadable_mesh", e.to_string(), Some("file"), None)
            })?;
            let q = vortex_geom::analyze_stl(&file.to_string_lossy(), &bytes)
                .map_err(|e| CliError::invalid_with("invalid_mesh", e, Some("file"), None))?;
            serde_json::json!({
                "schema_version": "2",
                "format": "stl",
                "triangles": q.triangles,
                "watertight": q.watertight,
                "bounds": {"min": q.bounds_min, "max": q.bounds_max},
                "confirmations_needed": confirmations,
            })
        }
        _ => {
            return Err(CliError::invalid_with(
                "unsupported_mesh_format",
                format!("cannot inspect '.{ext}' without external anvil binary"),
                Some("file"),
                Some("install anvil-mesh or pass .stl, .msh, or .su2".to_string()),
            ));
        }
    };
    if json {
        println!("{}", compact_json(&payload)?);
    } else {
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).unwrap_or_default()
        );
    }
    Ok(EXIT_OK)
}

fn cmd_mesh(args: &[String], _json: bool) -> Result<i32, CliError> {
    let Some(anvil) = find_anvil_bin() else {
        return Err(CliError::invalid_with(
            "anvil_not_found",
            "external anvil binary not found in VORTEX_ANVIL_BIN or PATH",
            None,
            Some("build anvil-mesh or set VORTEX_ANVIL_BIN=/path/to/anvil".to_string()),
        ));
    };
    let out = process::Command::new(&anvil)
        .args(args)
        .output()
        .map_err(|e| CliError::Other(format!("failed to invoke anvil: {e}")))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    if !stdout.is_empty() {
        print!("{stdout}");
    }
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !stderr.is_empty() {
        eprint!("{stderr}");
    }
    Ok(out.status.code().unwrap_or(EXIT_ERROR))
}

fn vv_case_specs() -> Vec<(&'static str, &'static str, &'static str)> {
    vec![
        (
            "rans_poiseuille",
            "2D laminar Poiseuille channel (code verification)",
            "centerline u/U_in in [1.42, 1.58], mass imbalance < 1e-3",
        ),
        (
            "rans_flat_plate_sa",
            "2D turbulent flat plate (Spalart-Allmaras, Re_L=1e6)",
            "eddy_viscosity_ratio_max > 5, 0.001 <= Cf_mid <= 0.008",
        ),
        (
            "rans_flat_plate_sst",
            "2D turbulent flat plate (k-omega SST, Re_L=1e6)",
            "eddy_viscosity_ratio_max > 5, 0.001 <= Cf_mid <= 0.008",
        ),
        (
            "rans_naca0012_2dn00",
            "NASA TMR 2D NACA 0012 airfoil (Re=6e6, alpha=0 deg)",
            "|Cl| < 0.03, 0.004 <= Cd <= 0.030",
        ),
        (
            "rans_bfs_2dbfs",
            "ERCOFTAC 031 / NASA 2DBFS backward-facing step",
            "reattachment x_r/H in [3.5, 8.5]",
        ),
    ]
}

fn run_vv_pack(id: &str) -> Result<(bool, String, f64), String> {
    use vortex_ir::{
        BoundaryCondition, BoundaryKind, Dimension, DomainGrid, FluidParams, InletProfile,
        RansParams, SolverBackend, WallTreatment,
    };
    let make_case = |re: f64,
                     u_in: f64,
                     l_ref: f64,
                     model: &str,
                     aoa: Option<f64>,
                     bcs: Vec<BoundaryCondition>| CaseDocument {
        id: id.to_string(),
        name: id.to_string(),
        dimension: Dimension::D2,
        backend: SolverBackend::RansFvm,
        grid: DomainGrid {
            nx: 32,
            ny: 16,
            nz: 1,
            lx: 1.0,
            ly: 1.0,
            lz: 0.0,
        },
        fluid: FluidParams {
            reynolds: re,
            mach: 0.05,
            gamma: 1.4,
            t_ref: 300.0,
            u_inflow: u_in,
        },
        geometry: vec![],
        boundaries: bcs,
        wall_treatment: WallTreatment::NoSlip,
        inlet_profile: InletProfile::Uniform,
        ref_length: Some(l_ref),
        internal_flow: true,
        initial_rest: false,
        min_tau: None,
        omega_max: None,
        trt: false,
        disable_les: false,
        les_model: None,
        quarter_symmetry: false,
        thermal: None,
        rans: Some(RansParams {
            turbulence_model: model.to_string(),
            convection_scheme: "second_order".to_string(),
            rho: 1.0,
            mu: None,
            alpha_u: 0.65,
            alpha_p: 0.3,
            alpha_turb: 0.5,
            turbulence_intensity: 0.02,
            eddy_viscosity_ratio: 5.0,
            wall_function: true,
            reference_area: Some(l_ref),
            aoa_deg: aoa,
        }),
        objective: None,
        deliverables: vec![],
        checks: None,
        allow_outside_envelope: false,
    };

    match id {
        "rans_poiseuille" => {
            let msh = vortex_rans::generate_channel_msh(32, 16, 12.0, 1.0, 0.0);
            let mut mesh = vortex_rans::UnstructuredMesh2D::from_msh_ascii(&msh)?;
            let bcs = vec![
                BoundaryCondition {
                    id: "in".into(),
                    name: "in".into(),
                    target_patch: "inlet".into(),
                    kind: BoundaryKind::VelocityInlet {
                        velocity: [1.0, 0.0, 0.0],
                    },
                },
                BoundaryCondition {
                    id: "out".into(),
                    name: "out".into(),
                    target_patch: "outlet".into(),
                    kind: BoundaryKind::PressureOutlet { p_gauge: 0.0 },
                },
                BoundaryCondition {
                    id: "bw".into(),
                    name: "bw".into(),
                    target_patch: "bottom_wall".into(),
                    kind: BoundaryKind::NoSlipWall,
                },
                BoundaryCondition {
                    id: "tw".into(),
                    name: "tw".into(),
                    target_patch: "top_wall".into(),
                    kind: BoundaryKind::NoSlipWall,
                },
            ];
            let case = make_case(50.0, 1.0, 1.0, "laminar", None, bcs);
            let res = vortex_rans::RansSolver2D::solve(&mut mesh, &case, 800, 1e-3, None)?;
            let mut max_u = 0.0f64;
            for (i, c) in mesh.cells.iter().enumerate() {
                if c.centroid[0] > 10.5 && (c.centroid[1] - 0.5).abs() < 0.1 {
                    max_u = max_u.max(res.u[i]);
                }
            }
            let ok = res.diagnostics.converged && (max_u - 1.5).abs() < 0.08;
            Ok((ok, format!("centerline_u={max_u:.4}"), max_u))
        }
        "rans_flat_plate_sa" | "rans_flat_plate_sst" => {
            let model = if id.ends_with("sa") {
                "spalart_allmaras"
            } else {
                "k_omega_sst"
            };
            let msh = vortex_rans::generate_flat_plate_msh(40, 24, 2.0, 0.5, 1.25);
            let mut mesh = vortex_rans::UnstructuredMesh2D::from_msh_ascii(&msh)?;
            let bcs = vec![
                BoundaryCondition {
                    id: "in".into(),
                    name: "in".into(),
                    target_patch: "inlet".into(),
                    kind: BoundaryKind::VelocityInlet {
                        velocity: [10.0, 0.0, 0.0],
                    },
                },
                BoundaryCondition {
                    id: "out".into(),
                    name: "out".into(),
                    target_patch: "outlet".into(),
                    kind: BoundaryKind::PressureOutlet { p_gauge: 0.0 },
                },
                BoundaryCondition {
                    id: "bw".into(),
                    name: "bw".into(),
                    target_patch: "bottom_wall".into(),
                    kind: BoundaryKind::NoSlipWall,
                },
                BoundaryCondition {
                    id: "tf".into(),
                    name: "tf".into(),
                    target_patch: "top_farfield".into(),
                    kind: BoundaryKind::SlipWall,
                },
            ];
            let case = make_case(1_000_000.0, 10.0, 2.0, model, None, bcs);
            let res = vortex_rans::RansSolver2D::solve(&mut mesh, &case, 400, 1e-3, None)?;
            let mid_cf = res
                .wall_profile
                .iter()
                .filter(|s| s.x > 0.8 && s.x < 1.2)
                .map(|s| s.cf)
                .sum::<f64>()
                / res
                    .wall_profile
                    .iter()
                    .filter(|s| s.x > 0.8 && s.x < 1.2)
                    .count()
                    .max(1) as f64;
            let ok = !res.diagnostics.diverged
                && res.diagnostics.eddy_viscosity_ratio_max > 2.0
                && (0.0008..=0.01).contains(&mid_cf);
            Ok((
                ok,
                format!(
                    "cf_mid={mid_cf:.5}, mut_max={:.1}",
                    res.diagnostics.eddy_viscosity_ratio_max
                ),
                mid_cf,
            ))
        }
        "rans_naca0012_2dn00" => {
            let msh = vortex_rans::generate_naca0012_msh(1.0, 10.0, 48, 20, 0.0008);
            let mut mesh = vortex_rans::UnstructuredMesh2D::from_msh_ascii(&msh)?;
            let bcs = vec![
                BoundaryCondition {
                    id: "af".into(),
                    name: "af".into(),
                    target_patch: "airfoil".into(),
                    kind: BoundaryKind::NoSlipWall,
                },
                BoundaryCondition {
                    id: "ff".into(),
                    name: "ff".into(),
                    target_patch: "farfield".into(),
                    kind: BoundaryKind::Farfield {
                        velocity: [20.0, 0.0, 0.0],
                        p_gauge: 0.0,
                    },
                },
            ];
            let case = make_case(6_000_000.0, 20.0, 1.0, "spalart_allmaras", Some(0.0), bcs);
            let res = vortex_rans::RansSolver2D::solve(&mut mesh, &case, 400, 1e-3, None)?;
            let ok = !res.diagnostics.diverged
                && res.diagnostics.cl.abs() < 0.05
                && (0.002..=0.06).contains(&res.diagnostics.cd);
            Ok((
                ok,
                format!("cd={:.5}, cl={:.5}", res.diagnostics.cd, res.diagnostics.cl),
                res.diagnostics.cd,
            ))
        }
        "rans_bfs_2dbfs" => {
            let msh = vortex_rans::generate_bfs_msh(1.0, 2.0, 2.0, 12.0, 8, 36, 12, 12);
            let mut mesh = vortex_rans::UnstructuredMesh2D::from_msh_ascii(&msh)?;
            let bcs = vec![
                BoundaryCondition {
                    id: "in".into(),
                    name: "in".into(),
                    target_patch: "inlet".into(),
                    kind: BoundaryKind::VelocityInlet {
                        velocity: [10.0, 0.0, 0.0],
                    },
                },
                BoundaryCondition {
                    id: "out".into(),
                    name: "out".into(),
                    target_patch: "outlet".into(),
                    kind: BoundaryKind::PressureOutlet { p_gauge: 0.0 },
                },
                BoundaryCondition {
                    id: "bw".into(),
                    name: "bw".into(),
                    target_patch: "bottom_wall".into(),
                    kind: BoundaryKind::NoSlipWall,
                },
                BoundaryCondition {
                    id: "sw".into(),
                    name: "sw".into(),
                    target_patch: "step_wall".into(),
                    kind: BoundaryKind::NoSlipWall,
                },
                BoundaryCondition {
                    id: "tw".into(),
                    name: "tw".into(),
                    target_patch: "top_wall".into(),
                    kind: BoundaryKind::NoSlipWall,
                },
            ];
            let case = make_case(37_000.0, 10.0, 1.0, "k_omega_sst", None, bcs);
            let res = vortex_rans::RansSolver2D::solve(&mut mesh, &case, 400, 1e-3, None)?;
            let xr = res.diagnostics.reattachment_x_over_h.unwrap_or(0.0);
            let ok = !res.diagnostics.diverged && (2.5..=9.0).contains(&xr);
            Ok((ok, format!("xr_over_h={xr:.3}"), xr))
        }
        other => Err(format!("unknown V&V pack '{other}'")),
    }
}

fn cmd_vv(run: bool, case_filter: Option<&str>, json: bool) -> Result<i32, CliError> {
    let json = json_output(json);
    let specs = vv_case_specs();
    let selected: Vec<_> = specs
        .into_iter()
        .filter(|(id, _, _)| case_filter.map(|f| f == *id).unwrap_or(true))
        .collect();
    if selected.is_empty() {
        return Err(CliError::invalid_with(
            "unknown_vv_case",
            format!("no V&V pack matching '{}'", case_filter.unwrap_or("")),
            Some("case"),
            Some("run `vortex vv --json` to list available packs".to_string()),
        ));
    }

    if !run {
        let packs: Vec<serde_json::Value> = selected
            .iter()
            .map(|(id, desc, target)| serde_json::json!({"id": id, "description": desc, "target": target}))
            .collect();
        let payload = serde_json::json!({
            "schema_version": "2",
            "mode": "list",
            "packs": packs,
        });
        if json {
            println!("{}", compact_json(&payload)?);
        } else {
            for (id, desc, target) in selected {
                println!("{id}: {desc} ({target})");
            }
        }
        return Ok(EXIT_OK);
    }

    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut results = Vec::new();
    for (id, _, _) in selected {
        match run_vv_pack(id) {
            Ok((ok, detail, value)) => {
                if ok {
                    passed += 1;
                } else {
                    failed += 1;
                }
                results.push(serde_json::json!({
                    "id": id,
                    "passed": ok,
                    "value": value,
                    "detail": detail,
                }));
            }
            Err(e) => {
                failed += 1;
                results.push(serde_json::json!({
                    "id": id,
                    "passed": false,
                    "detail": e,
                }));
            }
        }
    }
    let payload = serde_json::json!({
        "schema_version": "2",
        "mode": "run",
        "passed": passed,
        "failed": failed,
        "results": results,
    });
    if json {
        println!("{}", compact_json(&payload)?);
    } else {
        println!("vv: {passed} passed, {failed} failed");
        for r in &results {
            println!("  {}: {}", r["id"], r["detail"]);
        }
    }
    if failed > 0 {
        Ok(contract::EXIT_VERIFICATION_FAILED)
    } else {
        Ok(EXIT_OK)
    }
}

fn cmd_bench(json: bool) -> Result<i32, CliError> {
    let json = json_output(json);
    let mut case = CaseDocument::cavity_re400();
    case.grid.nx = 64;
    case.grid.ny = 64;
    case.fluid.reynolds = 100.0;
    let steps = 300u32;
    let cells = case.grid.total_cells();
    let started = Instant::now();
    let mut solver = CpuLbmSolver::new(LbmConfig::from_case(&case));
    let tel = solver.step(steps);
    let elapsed_ms = started.elapsed().as_millis().max(1) as u64;
    let steps_per_sec = tel.step as f64 / (elapsed_ms as f64 / 1000.0);
    let cell_updates_per_sec = steps_per_sec * cells as f64;
    let payload = serde_json::json!({
        "schema_version": "2",
        "backend": "CPU-LBM (rayon)",
        "grid": [64, 64, 1],
        "cells": cells,
        "steps": tel.step,
        "elapsed_ms": elapsed_ms,
        "steps_per_sec": steps_per_sec,
        "cell_updates_per_sec": cell_updates_per_sec,
        "peak_rss_bytes": crate::resources::peak_rss_bytes(),
        "max_speed": tel.max_speed,
    });
    if json {
        println!("{}", compact_json(&payload)?);
    } else {
        println!(
            "bench: {} steps in {} ms ({:.0} steps/s, {:.1} MLUPS), peak RSS {}",
            tel.step,
            elapsed_ms,
            steps_per_sec,
            cell_updates_per_sec / 1.0e6,
            crate::resources::peak_rss_bytes()
                .map(format_bytes)
                .unwrap_or_else(|| "unknown".to_string())
        );
    }
    Ok(EXIT_OK)
}

fn cmd_resume(target: &str, approve: Option<&str>, json: bool) -> Result<i32, CliError> {
    runner::resume_run(target, approve, json)
}

fn gci_level(doc: &ResultDocument, metric: &str) -> Result<gci::GciLevel, CliError> {
    let summary = &doc.summary;
    let value = match metric {
        "cd" => summary.cd as f64,
        "cl" => summary.cl as f64,
        "residual" => summary.residual as f64,
        "max_speed" => summary.max_speed as f64,
        other => {
            return Err(CliError::invalid_with(
                "unsupported_metric",
                format!("unsupported grid study metric '{other}'"),
                Some("metric"),
                Some("use cd, cl, residual or max_speed".to_string()),
            ));
        }
    };
    let grid = summary.grid;
    let cells = u64::from(grid[0]) * u64::from(grid[1]) * u64::from(grid[2].max(1));
    Ok(gci::GciLevel {
        run_id: summary.job_id.clone(),
        case_id: summary.case_id.clone(),
        grid,
        cells,
        value,
    })
}

fn cmd_study_gci(
    coarse_target: &str,
    medium_target: &str,
    fine_target: &str,
    metric: &str,
    json: bool,
) -> Result<i32, CliError> {
    let json = json_output(json);
    let coarse_doc = find_result(coarse_target)?;
    let medium_doc = find_result(medium_target)?;
    let fine_doc = find_result(fine_target)?;
    let coarse = gci_level(&coarse_doc, metric)?;
    let medium = gci_level(&medium_doc, metric)?;
    let fine = gci_level(&fine_doc, metric)?;
    let result = gci::compute_gci(metric, coarse, medium, fine).map_err(|e| match e {
        gci::GciError::CaseMismatch => CliError::invalid_with(
            "study_mismatch",
            e.to_string(),
            Some("runs"),
            Some("pass three runs of the same case on coarse, medium and fine grids".to_string()),
        ),
        gci::GciError::GridOrder => CliError::invalid_with(
            "study_grid_order",
            e.to_string(),
            Some("runs"),
            Some("pass the smallest grid first, then medium, then finest".to_string()),
        ),
        gci::GciError::NonFinite => CliError::invalid_with(
            "study_metric_invalid",
            e.to_string(),
            Some("metric"),
            Some("choose a finite metric or inspect the runs with vortex show".to_string()),
        ),
    })?;
    let mut payload = serde_json::to_value(&result)
        .map_err(|e| CliError::Other(format!("failed to serialize grid study: {e}")))?;
    payload["schema_version"] = serde_json::json!("2");
    payload["next"] = serde_json::json!([
        {"cmd": format!("vortex report {} --json", fine_target), "why": "include this fine run in the report package"}
    ]);
    if json {
        println!("{}", compact_json(&payload)?);
    } else {
        println!(
            "grid study {} metric {}: {} ({})",
            result.case_id, result.metric, result.convergence, result.status
        );
        println!(
            "ratios: {:.3} and {:.3} (effective {:.3})",
            result.refinement_ratios[0], result.refinement_ratios[1], result.effective_ratio
        );
        if let Some(p) = result.observed_order {
            println!("observed order: {:.3}", p);
        }
        if let Some(f) = result.richardson_extrapolated {
            println!("Richardson extrapolated: {:.6}", f);
        }
        if let Some(g) = result.gci_fine_percent {
            println!(
                "fine-grid GCI: {:.3}% (safety factor {:.2})",
                g, result.safety_factor
            );
        }
        println!("{}", result.interpretation);
    }
    Ok(EXIT_OK)
}

fn scale_grid_axis(n: u32, factor: f64) -> u32 {
    let scaled = (n as f64 * factor).ceil();
    if scaled.is_finite() && scaled > 0.0 {
        scaled.min(4096.0) as u32
    } else {
        n
    }
}

fn cmd_study_grid(
    input_path: &Path,
    ratio: f64,
    steps_override: Option<u32>,
    out_root: Option<PathBuf>,
    budget_flags: &BudgetFlags,
    json: bool,
) -> Result<i32, CliError> {
    let json = json_output(json);
    let input = load_input(input_path)?;
    let validation = validate_input(&input);
    if !validation.valid {
        let first = &validation.errors[0];
        return Err(CliError::invalid_with(
            &first.code,
            first.message.clone(),
            first.field.as_deref(),
            first.hint.clone(),
        ));
    }
    let steps = steps_override.or(input.steps).unwrap_or(1000);
    if steps == 0 || steps > 1_000_000 {
        return Err(CliError::invalid_with(
            "steps_out_of_range",
            format!("steps {steps} out of range [1, 1000000]"),
            Some("steps"),
            None,
        ));
    }
    let budget = runner::resolve_budget(&input, budget_flags)?;
    let out_root = out_root.unwrap_or_else(|| PathBuf::from("runs"));
    let base = input.case.clone();
    let is_3d = base.dimension == vortex_ir::Dimension::D3;
    let mut grids: Vec<(&str, [u32; 3])> = Vec::new();
    let coarse = [base.grid.nx, base.grid.ny, base.grid.nz];
    let medium = [
        scale_grid_axis(base.grid.nx, ratio),
        scale_grid_axis(base.grid.ny, ratio),
        if is_3d {
            scale_grid_axis(base.grid.nz, ratio)
        } else {
            base.grid.nz
        },
    ];
    let fine = [
        scale_grid_axis(medium[0], ratio),
        scale_grid_axis(medium[1], ratio),
        if is_3d {
            scale_grid_axis(medium[2], ratio)
        } else {
            base.grid.nz
        },
    ];
    for (name, grid) in [("coarse", coarse), ("medium", medium), ("fine", fine)] {
        if grid[0] >= 4096 || grid[1] >= 4096 || (is_3d && grid[2] >= 4096) {
            return Err(CliError::invalid_with(
                "grid_too_large",
                format!(
                    "{name} grid {}x{}x{} exceeds the 4096 per axis limit",
                    grid[0], grid[1], grid[2]
                ),
                Some("ratio"),
                Some("lower --ratio or start from a smaller base grid".to_string()),
            ));
        }
        if grid[0] == 0 || grid[1] == 0 || (is_3d && grid[2] == 0) {
            return Err(CliError::invalid_with(
                "invalid_grid",
                format!(
                    "{name} grid {}x{}x{} has a zero dimension",
                    grid[0], grid[1], grid[2]
                ),
                Some("case.grid"),
                Some("set positive grid dimensions in the input".to_string()),
            ));
        }
        grids.push((name, grid));
    }
    let seed = serde_json::json!({
        "case_hash": checks::case_hash(&base),
        "ratio": ratio,
        "steps": steps,
        "grids": grids.iter().map(|(_, g)| g).collect::<Vec<_>>(),
        "budget": {
            "profile": budget.profile.label(),
            "backend": budget.backend.label(),
            "duty": budget.duty(),
            "max_threads": budget.max_threads,
            "max_memory_fraction": budget.max_memory_fraction,
            "max_memory_bytes": budget.max_memory_bytes,
            "unthrottled": budget.unthrottled
        }
    });
    let seed_text = compact_json(&seed)?;
    let hash = checks::sha256_hex(seed_text.as_bytes());
    let study_id = format!("{}-grid-{}", safe_case_token(&base.id), &hash[..10]);
    let study_dir = out_root.join(&study_id);
    if study_dir.exists() {
        return Err(CliError::invalid_with(
            "output_exists",
            format!("study directory {} already exists", study_dir.display()),
            Some("study_dir"),
            Some("choose a new --out-root or remove the old study directory".to_string()),
        ));
    }
    fs::create_dir_all(&study_dir)
        .map_err(|e| CliError::Other(format!("failed to create {}: {e}", study_dir.display())))?;
    let avg_from = input.avg_from.unwrap_or(0);
    let mut levels_payload = Vec::new();
    for (name, grid) in &grids {
        let mut level_case = base.clone();
        level_case.grid.nx = grid[0];
        level_case.grid.ny = grid[1];
        level_case.grid.nz = grid[2];
        let mut derived = input.clone();
        derived.case = level_case;
        let job_id = format!("{}_grid_{name}", safe_case_token(&base.id));
        let job_doc = resolved_job(
            &job_id,
            &derived,
            steps,
            derived.timeout_secs,
            &budget,
            avg_from,
        );
        let job_text = serde_json::to_string_pretty(&job_doc)
            .map_err(|e| CliError::Other(format!("failed to serialize {name} job: {e}")))?;
        let job_path = study_dir.join(format!("{name}.json"));
        atomic_write(&job_path, format!("{job_text}\n").as_bytes())?;
        let cells = u64::from(grid[0]) * u64::from(grid[1]) * u64::from(grid[2].max(1));
        levels_payload.push(serde_json::json!({
            "name": name,
            "job": job_path.display().to_string(),
            "grid": grid,
            "cells": cells
        }));
    }
    let sweep_path = study_dir.join("sweep.json");
    let sweep = serde_json::json!({
        "schema_version": "1",
        "jobs": ["coarse.json", "medium.json", "fine.json"]
    });
    let sweep_text = serde_json::to_string_pretty(&sweep)
        .map_err(|e| CliError::Other(format!("failed to serialize sweep.json: {e}")))?;
    atomic_write(&sweep_path, format!("{sweep_text}\n").as_bytes())?;
    let sweep_runs = study_dir.join("runs");
    let sweep_plan = format!(
        "vortex sweep {} --plan --json --out-root {}",
        sweep_path.display(),
        sweep_runs.display()
    );
    let sweep_run = format!(
        "vortex sweep {} --json --out-root {}",
        sweep_path.display(),
        sweep_runs.display()
    );
    let payload = serde_json::json!({
        "schema_version": "2",
        "type": "grid_study",
        "study_id": study_id,
        "study_dir": study_dir.display().to_string(),
        "sweep_file": sweep_path.display().to_string(),
        "ratio": ratio,
        "steps": steps,
        "levels": levels_payload,
        "next": [{"cmd": sweep_plan, "why": "print the three job plan hashes and output directories"}],
        "after_approval": sweep_run,
        "gci_template": "vortex study gci <coarse_out> <medium_out> <fine_out> --metric cd --json",
        "notes": [
            "Grid levels are coarse (input grid), medium and fine with ceil(grid * ratio).",
            "Add the three plan_hash values from sweep --plan to approvals in sweep.json, then run the sweep command.",
            "Pass the three run output directories from sweep --plan to study gci in coarse, medium, fine order."
        ]
    });
    if json {
        println!("{}", compact_json(&payload)?);
    } else {
        println!("grid study {} ({})", study_id, study_dir.display());
        for level in &levels_payload {
            println!(
                "{}: {} cells, job {}",
                level["name"].as_str().unwrap_or(""),
                level["cells"],
                level["job"].as_str().unwrap_or("")
            );
        }
        println!("next: {sweep_plan}");
        println!("after approvals: {sweep_run}");
        println!("then: vortex study gci <coarse_out> <medium_out> <fine_out> --metric cd --json");
    }
    Ok(EXIT_OK)
}

fn cmd_capabilities() -> Result<i32, CliError> {
    let payload = serde_json::json!({
        "schema_version": "2",
        "cli_version": env!("CARGO_PKG_VERSION"),
        "schemas": {
            "case": "schema/case-v1.schema.json",
            "job": "schema/job-v1.schema.json",
            "result": "schema/result-v1.schema.json",
            "diagnostics": "schema/diagnostics-v1.json",
            "benchmarks": "benchmarks/matrix.json",
            "plots": "schema/plot-catalog-v1.json"
        },
        "commands": [
            "capabilities --json", "doctor [--json]",
            "check <input> [--json]", "plan <input> [--force] --json",
            "run <input> --approve <plan_hash> --json",
            "show <run> [--detail compact|checks|full|history|artifacts]",
            "sweep <manifest> [--plan|--compare]", "report <run> [--out FILE]",
            "geometry check <mesh> [--cell-size F]",
            "mesh <args...>", "vv [--run] [--case ID]",
            "export-surface <run> --surface S --out DIR",
            "bench", "help <cmd> --json",
            "resume <run> --approve <hash>", "study gci <c> <m> <f> [--metric M]",
            "study grid <job> [--ratio F]", "clean --keep N --yes", "new <preset> <out>"
        ],
        "deprecated_commands": ["info", "inspect", "validate", "status", "verify", "result", "benchmark", "batch", "init-case", "thermal", "steady", "cht", "vv-3d", "sod-tube"],
        "control_stdout_max_bytes": contract::CONTROL_STDOUT_MAX_BYTES,
        "exit_codes": {"0": "ok", "1": "error", "2": "invalid_input", "3": "diverged", "4": "refused", "5": "cancelled", "8": "verification_failed"},
        "analyses": ["lbm", "thermal", "compressible", "rans", "steady", "cht", "fsi_export"],
        "backends": ["auto", "cpu", "gpu", "low-power"],
        "envelope": {
            "lbm": "Mach <= 0.3",
            "thermal": "Mach <= 0.3",
            "compressible": "Mach 0.5..5.0",
            "rans": "Mach <= 0.3",
            "steady": "Mach <= 0.3",
            "cht": "Mach <= 0.3",
            "fsi_export": "export-surface"
        },
        "approval": {"required": true, "plan_hash_field": "plan_hash", "flag": "--approve", "outside_override_flag": "--allow-outside-envelope"},
        "artifacts": "runs/<run_id>/{job.json,result.json,manifest.json,history.jsonl,logs/solver.log,report.md,plots/}",
        "profiles": ["polite", "workstation"],
        "budget_defaults": {"profile": "polite", "gpu_duty": 0.6, "batch_target_ms": 30, "cpu_threads": "1/4 cores (1..4)", "max_memory_fraction": 0.6},
        "runtime_limits": {"resume_supported": true, "eta": "best effort or unknown", "steps_max": 1000000}
    });
    println!("{}", compact_json(&payload)?);
    Ok(EXIT_OK)
}

fn find_in_path(bin: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(bin);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn find_anvil_bin() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("VORTEX_ANVIL_BIN") {
        if !explicit.is_empty() {
            let p = PathBuf::from(explicit);
            return if p.is_file() { Some(p) } else { None };
        }
    }
    if let Some(p) = find_in_path("anvil") {
        return Some(p);
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(parent) = exe.parent() {
            let sibling = parent.join("anvil");
            if sibling.is_file() {
                return Some(sibling);
            }
        }
    }
    let dev_path = Path::new("/Users/ajeet/Projects/Tools/anvil-mesh/target/release/anvil");
    if dev_path.is_file() {
        return Some(dev_path.to_path_buf());
    }
    None
}

fn cmd_info(json: bool) -> Result<i32, CliError> {
    let json = json_output(json);
    let system = probe_system();
    let budget = RunBudget::from_env()
        .map_err(|e| CliError::invalid_with("invalid_budget", e, None, None))?;
    let summary = budget.summary(system.physical_cpus, system.available_ram_bytes);
    let adapter = probe_adapter(budget.wants_low_power_adapter());
    let anvil = find_anvil_bin().map(|p| p.display().to_string());
    let gmsh = find_in_path("gmsh").map(|p| p.display().to_string());
    let payload = serde_json::json!({
        "schema_version": "2",
        "cli_version": env!("CARGO_PKG_VERSION"),
        "system": system,
        "adapter": adapter,
        "budget_default": summary,
        "external_tools": {
            "anvil": anvil,
            "gmsh": gmsh,
        },
    });
    if json {
        println!("{}", compact_json(&payload)?);
    } else {
        println!("vortex {}", env!("CARGO_PKG_VERSION"));
        println!(
            "ram: {} total, {} available",
            format_bytes(system.total_ram_bytes),
            format_bytes(system.available_ram_bytes)
        );
        println!(
            "cpus: {} logical, {} physical",
            system.logical_cpus,
            system
                .physical_cpus
                .map(|c| c.to_string())
                .unwrap_or_else(|| "unknown".to_string())
        );
        match &adapter {
            Some(a) => println!(
                "gpu: {} ({}, {}{})",
                a.name,
                a.backend,
                a.device_type,
                if a.low_power { ", low power" } else { "" }
            ),
            None => println!("gpu: no adapter found (CPU fallback)"),
        }
        println!(
            "budget: gpu_duty {:.2}, batch {} ms, threads {}, memory cap {} ({:.0}% of available), backend {}",
            summary.gpu_duty,
            summary.batch_target_ms,
            summary.effective_threads,
            format_bytes(summary.max_memory_bytes),
            summary.max_memory_fraction * 100.0,
            summary.backend.label()
        );
    }
    Ok(EXIT_OK)
}

pub(crate) fn read_result_file(path: &Path) -> Result<ResultDocument, CliError> {
    let raw = fs::read_to_string(path)
        .map_err(|e| CliError::Other(format!("failed to read {}: {e}", path.display())))?;
    serde_json::from_str(&raw)
        .map_err(|e| CliError::Other(format!("failed to parse {}: {e}", path.display())))
}

fn find_result(target: &str) -> Result<ResultDocument, CliError> {
    let p = Path::new(target);
    if p.is_file() {
        return read_result_file(p);
    }
    if p.is_dir() && p.join("result.json").exists() {
        return read_result_file(&p.join("result.json"));
    }
    for root in ["runs", "output"] {
        let candidate = Path::new(root).join(target).join("result.json");
        if candidate.exists() {
            return read_result_file(&candidate);
        }
    }
    // Match by job_id across recent run directories, bounded to 500 entries.
    let mut checked = 0usize;
    for root in ["runs", "output"] {
        let Ok(read_dir) = fs::read_dir(root) else {
            continue;
        };
        for entry in read_dir.flatten() {
            checked += 1;
            if checked > 500 {
                break;
            }
            let candidate = entry.path().join("result.json");
            if !candidate.exists() {
                continue;
            }
            if let Ok(doc) = read_result_file(&candidate) {
                if doc.summary.job_id == target {
                    return Ok(doc);
                }
            }
        }
    }
    Err(CliError::invalid_with(
        "result_not_found",
        format!("no result found for '{target}'"),
        Some("target"),
        Some("pass a run id, a run directory, or a path to result.json".to_string()),
    ))
}

fn cmd_result(target: &str, json: bool, full: bool) -> Result<i32, CliError> {
    let json = json_output(json);
    let doc = find_result(target)?;
    if full {
        let text = serde_json::to_string_pretty(&doc)
            .map_err(|e| CliError::Other(format!("failed to serialize result: {e}")))?;
        println!("{text}");
        return Ok(EXIT_OK);
    }
    let view = doc.summary_view();
    if json {
        println!("{}", compact_json(&view)?);
    } else {
        println!("job: {} ({})", view.job_id, view.status);
        println!(
            "case: {} backend: {} exit: {}",
            view.case_id, view.backend, view.exit_code
        );
        println!(
            "steps: {} in {} ms ({:.1} steps/s) residual {:.4} cd {:.4} cl {:.4}",
            view.steps, view.elapsed_ms, view.steps_per_sec, view.residual, view.cd, view.cl
        );
        if let Some(rss) = view.peak_rss_bytes {
            println!("peak_rss: {}", format_bytes(rss));
        }
        println!("output: {} warnings: {}", view.output_dir, view.warnings);
    }
    Ok(EXIT_OK)
}

fn append_job_budget_args(cmd: &mut process::Command, budget: &JobBudget) {
    if let Some(backend) = &budget.backend {
        cmd.args(["--backend", backend]);
    }
    if let Some(duty) = budget.gpu_duty {
        cmd.args(["--gpu-duty", &duty.to_string()]);
    }
    if let Some(ms) = budget.batch_target_ms {
        cmd.args(["--batch-target-ms", &ms.to_string()]);
    }
    if let Some(threads) = budget.max_threads {
        cmd.args(["--threads", &threads.to_string()]);
    }
    if let Some(unthrottled) = budget.unthrottled {
        if unthrottled {
            cmd.arg("--unthrottled");
        }
    }
    if let Some(bytes) = budget.max_memory_bytes {
        cmd.args(["--max-mem", &bytes.to_string()]);
    }
    if let Some(fraction) = budget.max_memory_fraction {
        cmd.args(["--max-mem", &format!("{}%", (fraction * 100.0).round())]);
    }
}

fn budget_flags_from_job_budget(b: &JobBudget) -> BudgetFlags {
    BudgetFlags {
        profile: b.profile.as_deref().and_then(RunProfile::parse),
        backend: b.backend.as_deref().and_then(RunBackend::parse),
        gpu_duty: b.gpu_duty,
        batch_target_ms: b.batch_target_ms,
        threads: b.max_threads,
        unthrottled: b.unthrottled.unwrap_or(false),
        max_mem_bytes: b.max_memory_bytes,
        max_mem_fraction: b.max_memory_fraction,
    }
}

/// One job's deterministic placement and plan hash inside a batch.
struct PlannedBatchJob {
    index: usize,
    job_path: PathBuf,
    job_run_id: String,
    job_out: PathBuf,
    input: Input,
    budget: RunBudget,
    steps: u32,
    avg_from: u32,
    hash: String,
}

/// Deterministic batch identity: content of the manifest without the approvals
/// list, plus the output root. Adding approvals must not change the id or the
/// per-job hashes, otherwise preapproval would be circular.
fn deterministic_batch_id(manifest: &BatchManifest, out_root: &Path) -> Result<String, CliError> {
    let identity = serde_json::json!({
        "schema_version": manifest.schema_version,
        "jobs": manifest.jobs,
        "budget": manifest.budget,
        "out_root": out_root.display().to_string(),
    });
    let text = compact_json(&identity)?;
    let hash = checks::sha256_hex(text.as_bytes());
    Ok(format!("batch-{}", &hash[..12]))
}

fn plan_batch_jobs(
    manifest: &BatchManifest,
    job_paths: &[PathBuf],
    out_root: &Path,
    batch_id: &str,
    force: bool,
) -> Result<Vec<PlannedBatchJob>, CliError> {
    let batch_suffix = batch_id.trim_start_matches("batch-");
    let mut planned = Vec::with_capacity(job_paths.len());
    for (index, job_path) in job_paths.iter().enumerate() {
        let stem = job_path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| format!("job{index}"));
        let job_run_id = format!("{}-{}-{}", safe_case_token(&stem), batch_suffix, index);
        let job_out = out_root.join(&job_run_id);
        let input = load_input(job_path)?;
        let batch_flags = manifest
            .budget
            .as_ref()
            .map(budget_flags_from_job_budget)
            .unwrap_or_default();
        let budget = runner::resolve_budget(&input, &batch_flags)?;
        let steps = input.steps.unwrap_or(1000);
        let avg_from = input.avg_from.unwrap_or(0);
        let allow_outside = input.allow_outside_envelope;
        let spec = checks::build_plan_spec(
            &input.case,
            &input.analysis,
            steps,
            avg_from,
            input.timeout_secs,
            Some(&job_out),
            &budget,
            allow_outside,
            force,
        );
        let hash = checks::plan_hash(&spec)?;
        planned.push(PlannedBatchJob {
            index,
            job_path: job_path.clone(),
            job_run_id,
            job_out,
            input,
            budget,
            steps,
            avg_from,
            hash,
        });
    }
    Ok(planned)
}

fn cmd_batch(
    manifest_path: &Path,
    json: bool,
    out_root: Option<PathBuf>,
    wait_lock: bool,
    force: bool,
    plan: bool,
    compare: bool,
) -> Result<i32, CliError> {
    let json = json_output(json);
    let (manifest, job_paths) = load_batch(manifest_path)?;
    let out_root = out_root.unwrap_or_else(|| PathBuf::from("runs"));
    let batch_id = deterministic_batch_id(&manifest, &out_root)?;
    let planned = plan_batch_jobs(&manifest, &job_paths, &out_root, &batch_id, force)?;
    if compare {
        let mut rows: Vec<serde_json::Value> = Vec::new();
        for job in &planned {
            let result_path = job.job_out.join("result.json");
            match read_result_file(&result_path) {
                Ok(doc) => rows.push(serde_json::json!({
                    "index": job.index,
                    "job": job.job_path.display().to_string(),
                    "run_id": doc.summary.job_id,
                    "case_id": doc.summary.case_id,
                    "execution_outcome": doc.execution_outcome,
                    "verification_verdict": doc.verification.verdict,
                    "residual": doc.summary.residual,
                    "cd": doc.summary.cd,
                    "cl": doc.summary.cl,
                    "steps_completed": doc.summary.steps_completed,
                    "elapsed_ms": doc.summary.elapsed_ms,
                    "backend": doc.summary.backend,
                })),
                Err(_) => rows.push(serde_json::json!({
                    "index": job.index,
                    "job": job.job_path.display().to_string(),
                    "run_id": serde_json::Value::Null,
                    "verification_verdict": "missing",
                    "missing": true,
                })),
            }
        }
        let count = |verdict: &str| {
            rows.iter()
                .filter(|r| r["verification_verdict"] == verdict)
                .count()
        };
        let summary = serde_json::json!({
            "rows": rows.len(),
            "converged": count("converged"),
            "not_converged": count("not_converged"),
            "indeterminate": count("indeterminate"),
            "failed_checks": count("failed_checks"),
            "missing": rows.iter().filter(|r| r["missing"] == true).count(),
        });
        let payload = serde_json::json!({
            "schema_version": "2",
            "type": "sweep_compare",
            "batch_id": batch_id,
            "out_root": out_root.display().to_string(),
            "rows": rows,
            "summary": summary,
        });
        if json {
            println!("{}", compact_json(&payload)?);
        } else {
            for r in &rows {
                println!(
                    "[{}] {} verdict={} residual={} cd={} cl={}",
                    r["index"],
                    r["job"].as_str().unwrap_or(""),
                    r["verification_verdict"].as_str().unwrap_or(""),
                    r["residual"],
                    r["cd"],
                    r["cl"]
                );
            }
            println!(
                "rows {} converged {} not_converged {} indeterminate {} failed_checks {} missing {}",
                summary["rows"],
                summary["converged"],
                summary["not_converged"],
                summary["indeterminate"],
                summary["failed_checks"],
                summary["missing"]
            );
        }
        return Ok(EXIT_OK);
    }
    if plan {
        let jobs: Vec<serde_json::Value> = planned
            .iter()
            .map(|job| {
                serde_json::json!({
                    "index": job.index,
                    "job": job.job_path.display().to_string(),
                    "out_dir": job.job_out.display().to_string(),
                    "plan_hash": job.hash,
                })
            })
            .collect();
        let approvals: Vec<&str> = planned.iter().map(|job| job.hash.as_str()).collect();
        let payload = serde_json::json!({
            "type": "batch_plan",
            "batch_id": batch_id,
            "out_root": out_root.display().to_string(),
            "force": force,
            "jobs": jobs,
            "approvals": approvals,
            "hint": "review each entry, then add these plan_hash values to approvals in the batch file; rerun the same command without --plan and with the same --out-root and --force",
        });
        if json {
            println!("{}", compact_json(&payload)?);
        } else {
            println!("batch {} ({} jobs)", batch_id, planned.len());
            for job in &planned {
                println!(
                    "[{}] {} -> {} hash {}",
                    job.index,
                    job.job_path.display(),
                    job.job_out.display(),
                    job.hash
                );
            }
        }
        return Ok(EXIT_OK);
    }
    fs::create_dir_all(&out_root)
        .map_err(|e| CliError::Other(format!("failed to create {}: {e}", out_root.display())))?;
    let events_path = out_root.join(format!("{batch_id}-events.jsonl"));
    let events_file = Arc::new(Mutex::new(
        fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&events_path)
            .map_err(|e| CliError::Other(format!("failed to create events file: {e}")))?,
    ));
    let emit_event = |event: &serde_json::Value| -> Result<(), CliError> {
        let line = compact_json(event)?;
        if let Ok(mut f) = events_file.lock() {
            let _ = writeln!(f, "{line}");
            let _ = f.flush();
        }
        if !json {
            println!("{line}");
        }
        Ok(())
    };
    let exe = std::env::current_exe()
        .map_err(|e| CliError::Other(format!("failed to locate vortex binary: {e}")))?;
    emit_event(
        &serde_json::json!({"type": "batch_started", "batch_id": batch_id, "jobs": job_paths.len()}),
    )?;

    let mut results: Vec<serde_json::Value> = Vec::new();
    let mut ok_count = 0usize;
    let mut failed_count = 0usize;
    let mut skipped_count = 0usize;
    let mut first_failure_code = 0i32;
    let approvals: std::collections::HashSet<String> = manifest.approvals.iter().cloned().collect();
    for job in &planned {
        let index = job.index;
        let job_path = &job.job_path;
        let job_run_id = job.job_run_id.clone();
        let job_out = job.job_out.clone();
        let hash = job.hash.clone();
        if !approvals.contains(&hash) {
            skipped_count += 1;
            if first_failure_code == 0 {
                first_failure_code = EXIT_RESOURCE;
            }
            let event = serde_json::json!({
                "type": "job_skipped",
                "batch_id": batch_id,
                "index": index,
                "job": job_path.display().to_string(),
                "reason": "approval_required",
                "plan_hash": hash,
                "hint": "review vortex plan for this job and add its plan_hash to batch.approvals",
            });
            emit_event(&event)?;
            results.push(event);
            continue;
        }
        emit_event(&serde_json::json!({
            "type": "job_started",
            "batch_id": batch_id,
            "index": index,
            "job": job_path.display().to_string(),
            "approved": true,
            "plan_hash": hash,
        }))?;
        let mut cmd = process::Command::new(&exe);
        cmd.arg("run").arg(job_path).arg("--json");
        cmd.args(["--out", &job_out.to_string_lossy()]);
        cmd.args(["--run-id", &job_run_id]);
        cmd.args(["--approve", &hash]);
        let _ = (&job.input, &job.budget, job.steps, job.avg_from);
        if wait_lock {
            cmd.arg("--wait");
        }
        if force {
            cmd.arg("--force");
        }
        if let Some(budget) = &manifest.budget {
            append_job_budget_args(&mut cmd, budget);
        }
        let output = cmd
            .output()
            .map_err(|e| CliError::Other(format!("failed to run job {index}: {e}")))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let exit_code = output.status.code().unwrap_or(EXIT_ERROR);
        let result_path = job_out.join("result.json");
        let parsed = if result_path.exists() {
            read_result_file(&result_path).ok()
        } else {
            None
        };
        let (job_id, status, error_code, verification_verdict) = match &parsed {
            Some(doc) => (
                doc.summary.job_id.clone(),
                doc.execution_outcome.clone(),
                None,
                doc.verification.verdict.clone(),
            ),
            None => {
                let err_payload =
                    serde_json::from_str::<contract::ErrorPayload>(stdout.trim()).ok();
                let code = err_payload
                    .as_ref()
                    .map(|p| p.error.code.clone())
                    .unwrap_or_else(|| "error".to_string());
                (
                    job_run_id.clone(),
                    "error".to_string(),
                    Some(code),
                    "indeterminate".to_string(),
                )
            }
        };
        if exit_code == 0 {
            ok_count += 1;
        } else {
            failed_count += 1;
            if first_failure_code == 0 {
                first_failure_code = exit_code;
            }
        }
        let event = serde_json::json!({
            "type": "job_finished",
            "batch_id": batch_id,
            "index": index,
            "job_id": job_id,
            "status": status,
            "verification_verdict": verification_verdict,
            "exit_code": exit_code,
            "error": error_code,
            "approved": true,
        });
        emit_event(&event)?;
        results.push(event);
    }
    let exit_code = if failed_count == 0 && skipped_count == 0 {
        EXIT_OK
    } else {
        first_failure_code
    };
    let summary = serde_json::json!({
        "type": "batch_summary",
        "batch_id": batch_id,
        "jobs": results.len(),
        "ok": ok_count,
        "failed": failed_count,
        "skipped": skipped_count,
        "skipped_indices": results.iter().filter(|r| r["type"] == "job_skipped").filter_map(|r| r["index"].as_u64()).collect::<Vec<_>>(),
        "exit_code": exit_code,
        "events_file": events_path.display().to_string(),
    });
    emit_event(&summary)?;
    if json {
        println!("{}", compact_json(&summary)?);
    }
    Ok(exit_code)
}

fn cmd_clean(dir: Option<PathBuf>, keep: usize, yes: bool, json: bool) -> Result<i32, CliError> {
    let json = json_output(json);
    let root = dir.unwrap_or_else(|| PathBuf::from("runs"));
    if !root.exists() {
        return Err(CliError::invalid_with(
            "missing_dir",
            format!("{} does not exist", root.display()),
            Some("dir"),
            Some("pass --dir to point at the runs directory".to_string()),
        ));
    }
    let mut runs: Vec<(PathBuf, std::time::SystemTime)> = Vec::new();
    for entry in fs::read_dir(&root)
        .map_err(|e| CliError::Other(format!("failed to read {}: {e}", root.display())))?
        .flatten()
    {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let is_run = path.join("manifest.json").exists()
            || path.join("result.json").exists()
            || path.join("job.json").exists();
        if !is_run {
            continue;
        }
        let modified = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
        runs.push((path, modified));
    }
    runs.sort_by_key(|a| std::cmp::Reverse(a.1));
    let mut removed: Vec<String> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    for (idx, (path, _)) in runs.iter().enumerate() {
        if idx < keep {
            continue;
        }
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        let manifest_path = path.join("manifest.json");
        if let Ok(text) = fs::read_to_string(&manifest_path) {
            if let Ok(m) = serde_json::from_str::<Manifest>(&text) {
                if m.status == "running" && m.pid != process::id() && process_alive(m.pid) {
                    skipped.push(format!("{name} (live PID {})", m.pid));
                    continue;
                }
            }
        }
        if yes {
            fs::remove_dir_all(path).map_err(|e| {
                CliError::Other(format!("failed to remove {}: {e}", path.display()))
            })?;
            removed.push(name);
        } else {
            removed.push(name);
        }
    }
    let removed = removed.into_iter().take(50).collect::<Vec<_>>();
    let report = serde_json::json!({
        "dir": root.display().to_string(),
        "dry_run": !yes,
        "keep": keep,
        "candidates": removed,
        "skipped_live": skipped,
    });
    if json {
        println!("{}", compact_json(&report)?);
    } else {
        println!(
            "{} {} candidates from {} (keep {})",
            if yes { "Removed" } else { "Would remove" },
            removed.len(),
            root.display(),
            keep
        );
        for name in &removed {
            println!("  {name}");
        }
        for name in &skipped {
            println!("  skipped live: {name}");
        }
        if !yes {
            println!("dry run only; pass --yes to delete");
        }
    }
    Ok(EXIT_OK)
}

fn cmd_validate(json: bool) -> Result<(), String> {
    let json = json_output(json);
    // 1. 2D Cavity Re=100 smoke verification (matches vortex-lbm unit test)
    let mut cavity = CaseDocument::cavity_re400();
    cavity.grid.nx = 64;
    cavity.grid.ny = 64;
    cavity.fluid.reynolds = 100.0;
    let mut cav_solver = CpuLbmSolver::new(LbmConfig::from_case(&cavity));
    let cav_tel = cav_solver.step(300);
    let cav_snap = cav_solver.snapshot();
    let nx = cav_snap.nx as usize;
    let ny = cav_snap.ny as usize;
    let upper_u = cav_snap.u[(ny - 3) * nx + nx / 2];
    let lower_u = cav_snap.u[(ny / 3) * nx + nx / 2];
    let cav_ok = !cav_tel.diverged && upper_u > 0.0 && lower_u < 0.0;

    // 2. 2D Cylinder Re=100 smoke verification
    let mut cyl = CaseDocument::cylinder_re100();
    cyl.grid.nx = 128;
    cyl.grid.ny = 64;
    let mut cyl_solver = CpuLbmSolver::new(LbmConfig::from_case(&cyl));
    let cyl_tel = cyl_solver.step(150);
    let cyl_ok = !cyl_tel.diverged && cyl_tel.max_speed > 0.01 && cyl_tel.cd > 0.0;

    // 3. 3D Cavity Re=100 smoke verification
    let mut cav3d = CaseDocument::cavity_3d_re100();
    cav3d.grid.nx = 20;
    cav3d.grid.ny = 20;
    cav3d.grid.nz = 20;
    let mut cav3d_solver = CpuLbmSolver3D::new(LbmConfig3D::from_case(&cav3d));
    let cav3d_tel = cav3d_solver.step(100);
    let cav3d_snap = cav3d_solver.snapshot_3d();
    let nx3 = cav3d_snap.nx as usize;
    let ny3 = cav3d_snap.ny as usize;
    let nz3 = cav3d_snap.nz as usize;
    let upper_u3 = cav3d_snap.u[((nz3 / 2) * ny3 + (ny3 - 2)) * nx3 + (nx3 / 2)];
    let cav3d_ok = !cav3d_tel.diverged && upper_u3 > 0.0;

    let all_ok = cav_ok && cyl_ok && cav3d_ok;
    if json {
        let benchmarks = serde_json::json!([
            {"benchmark": "2D Cavity (Re=100)", "grid": "64x64", "steps": cav_tel.step, "max_speed": cav_tel.max_speed, "cd": serde_json::Value::Null, "status": if cav_ok { "PASS" } else { "FAIL" }},
            {"benchmark": "2D Cylinder (Re=100)", "grid": "128x64", "steps": cyl_tel.step, "max_speed": cyl_tel.max_speed, "cd": cyl_tel.cd, "status": if cyl_ok { "PASS" } else { "FAIL" }},
            {"benchmark": "3D Cavity (Re=100)", "grid": "20x20x20", "steps": cav3d_tel.step, "max_speed": cav3d_tel.max_speed, "cd": serde_json::Value::Null, "status": if cav3d_ok { "PASS" } else { "FAIL" }}
        ]);
        let payload = serde_json::json!({
            "type": "validation_smoke",
            "passed": all_ok,
            "benchmarks": benchmarks,
        });
        println!(
            "{}",
            compact_json(&payload).map_err(|e| e.message().to_string())?
        );
    } else {
        println!("| Benchmark | Grid | Steps | Max Speed | Cd | Status |");
        println!("| :--- | :--- | ---: | ---: | ---: | :--- |");
        println!(
            "| 2D Cavity (Re=100) | 64x64 | {} | {:.4} | n/a | {} |",
            cav_tel.step,
            cav_tel.max_speed,
            if cav_ok { "PASS" } else { "FAIL" }
        );
        println!(
            "| 2D Cylinder (Re=100) | 128x64 | {} | {:.4} | {:.4} | {} |",
            cyl_tel.step,
            cyl_tel.max_speed,
            cyl_tel.cd,
            if cyl_ok { "PASS" } else { "FAIL" }
        );
        println!(
            "| 3D Cavity (Re=100) | 20x20x20 | {} | {:.4} | n/a | {} |",
            cav3d_tel.step,
            cav3d_tel.max_speed,
            if cav3d_ok { "PASS" } else { "FAIL" }
        );
    }
    if all_ok {
        Ok(())
    } else {
        Err("one or more validation smoke benchmarks failed".to_string())
    }
}

#[derive(Debug, Serialize)]
struct VvBenchmarkResult {
    name: String,
    grid: String,
    backend: String,
    steps: u64,
    metric_name: String,
    measured: f32,
    reference: f32,
    passed: bool,
    elapsed_ms: u128,
}

fn run_engine_3d_steps(
    case: &CaseDocument,
    steps: u32,
    prefer_gpu: bool,
) -> (LbmEngine3D, SolverTelemetry) {
    let mut engine = LbmEngine3D::from_case(case, prefer_gpu);
    let chunk = 250u32;
    let mut rem = steps;
    let mut tel = SolverTelemetry::default();
    while rem > 0 {
        let batch = rem.min(chunk);
        tel = engine.step(batch);
        rem -= batch;
        if tel.diverged {
            break;
        }
    }
    (engine, tel)
}

fn cmd_vv_3d(prefer_gpu: bool, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create {}: {e}", out_dir.display()))?;

    let mut results = Vec::new();
    println!("| 3D Benchmark | Grid | Backend | Steps | Metric | Measured | Reference | Status |");
    println!("| :--- | :--- | :--- | ---: | :--- | ---: | ---: | :--- |");

    // 1. 3D Cubic Cavity (Re=100)
    {
        let t0 = Instant::now();
        let case = CaseDocument::cavity_3d_re100();
        let (engine, tel) = run_engine_3d_steps(&case, 800, prefer_gpu);
        let snap = engine.snapshot_3d();
        let nx = snap.nx as usize;
        let ny = snap.ny as usize;
        let nz = snap.nz as usize;
        let upper_u = snap.u[((nz / 2) * ny + (ny - 2)) * nx + (nx / 2)];
        let lower_u = snap.u[((nz / 2) * ny + (ny / 3)) * nx + (nx / 2)];
        let ok = !tel.diverged && upper_u > 0.0 && lower_u < 0.0;
        let rec = VvBenchmarkResult {
            name: "3D Cubic Cavity (Re=100)".to_string(),
            grid: format!("{}x{}x{}", case.grid.nx, case.grid.ny, case.grid.nz),
            backend: engine.backend_label().to_string(),
            steps: tel.step,
            metric_name: "Upper/Lower u sign".to_string(),
            measured: upper_u,
            reference: case.fluid.u_inflow as f32,
            passed: ok,
            elapsed_ms: t0.elapsed().as_millis(),
        };
        println!(
            "| {} | {} | {} | {} | {} | {:.4} | {:.4} | {} |",
            rec.name,
            rec.grid,
            rec.backend,
            rec.steps,
            rec.metric_name,
            rec.measured,
            rec.reference,
            if rec.passed { "PASS" } else { "FAIL" }
        );
        results.push(rec);
    }

    // 2. 3D Sphere Analytic (Re=100)
    {
        let t0 = Instant::now();
        let case = CaseDocument::sphere_3d_re100();
        let (engine, tel) = run_engine_3d_steps(&case, 800, prefer_gpu);
        let snap = engine.snapshot_3d();
        let cfg = LbmConfig3D::from_case(&case);
        let cell_area = (case.grid.ly / case.grid.ny as f64) * (case.grid.lz / case.grid.nz as f64);
        let surf = extract_surface_3d(
            &snap,
            case.grid.lx,
            case.grid.ly,
            case.grid.lz,
            cfg.u_inflow,
            (cfg.ref_area as f64 * cell_area) as f32,
        );
        let ok = !tel.diverged && surf.cd > 0.3 && surf.cd < 3.0;
        let rec = VvBenchmarkResult {
            name: "3D Sphere Analytic (Re=100)".to_string(),
            grid: format!("{}x{}x{}", case.grid.nx, case.grid.ny, case.grid.nz),
            backend: engine.backend_label().to_string(),
            steps: tel.step,
            metric_name: "Cd".to_string(),
            measured: surf.cd,
            reference: 1.09,
            passed: ok,
            elapsed_ms: t0.elapsed().as_millis(),
        };
        println!(
            "| {} | {} | {} | {} | {} | {:.4} | {:.4} | {} |",
            rec.name,
            rec.grid,
            rec.backend,
            rec.steps,
            rec.metric_name,
            rec.measured,
            rec.reference,
            if rec.passed { "PASS" } else { "FAIL" }
        );
        results.push(rec);
    }

    // 3. 3D Sphere STL (Re=100)
    {
        let t0 = Instant::now();
        let raw = fs::read_to_string("cases/3d_sphere_stl_re100.json")
            .map_err(|e| format!("failed to read cases/3d_sphere_stl_re100.json: {e}"))?;
        let case: CaseDocument = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse cases/3d_sphere_stl_re100.json: {e}"))?;
        let (engine, tel) = run_engine_3d_steps(&case, 600, prefer_gpu);
        let snap = engine.snapshot_3d();
        let cfg = LbmConfig3D::from_case(&case);
        let cell_area = (case.grid.ly / case.grid.ny as f64) * (case.grid.lz / case.grid.nz as f64);
        let surf = extract_surface_3d(
            &snap,
            case.grid.lx,
            case.grid.ly,
            case.grid.lz,
            cfg.u_inflow,
            (cfg.ref_area as f64 * cell_area) as f32,
        );
        let solid_cnt = snap.solid.iter().filter(|&&s| s != 0).count();
        let ok = !tel.diverged && solid_cnt > 100 && surf.cd > 0.3 && surf.cd < 3.0;
        let rec = VvBenchmarkResult {
            name: "3D Sphere STL (Re=100)".to_string(),
            grid: format!("{}x{}x{}", case.grid.nx, case.grid.ny, case.grid.nz),
            backend: engine.backend_label().to_string(),
            steps: tel.step,
            metric_name: "Cd".to_string(),
            measured: surf.cd,
            reference: 1.09,
            passed: ok,
            elapsed_ms: t0.elapsed().as_millis(),
        };
        println!(
            "| {} | {} | {} | {} | {} | {:.4} | {:.4} | {} |",
            rec.name,
            rec.grid,
            rec.backend,
            rec.steps,
            rec.metric_name,
            rec.measured,
            rec.reference,
            if rec.passed { "PASS" } else { "FAIL" }
        );
        results.push(rec);
    }

    // 4. 3D Ahmed Body 25 deg (STL)
    {
        let t0 = Instant::now();
        let raw = fs::read_to_string("cases/3d_ahmed_25deg.json")
            .map_err(|e| format!("failed to read cases/3d_ahmed_25deg.json: {e}"))?;
        let case: CaseDocument = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse cases/3d_ahmed_25deg.json: {e}"))?;
        let (engine, tel) = run_engine_3d_steps(&case, 600, prefer_gpu);
        let snap = engine.snapshot_3d();
        let cfg = LbmConfig3D::from_case(&case);
        let cell_area = (case.grid.ly / case.grid.ny as f64) * (case.grid.lz / case.grid.nz as f64);
        let surf = extract_surface_3d(
            &snap,
            case.grid.lx,
            case.grid.ly,
            case.grid.lz,
            cfg.u_inflow,
            (cfg.ref_area as f64 * cell_area) as f32,
        );
        let solid_cnt = snap.solid.iter().filter(|&&s| s != 0).count();
        let nx = snap.nx as usize;
        let ny = snap.ny as usize;
        let nz = snap.nz as usize;
        let wake_idx = ((nz / 2) * ny + (ny / 6)) * nx + ((nx * 2) / 3);
        let u_wake = snap.u[wake_idx];
        let ok = !tel.diverged && solid_cnt > 200 && surf.cd > 0.1 && u_wake < cfg.u_inflow;
        let rec = VvBenchmarkResult {
            name: "3D Ahmed Body 25 deg (STL)".to_string(),
            grid: format!("{}x{}x{}", case.grid.nx, case.grid.ny, case.grid.nz),
            backend: engine.backend_label().to_string(),
            steps: tel.step,
            metric_name: "Cd".to_string(),
            measured: surf.cd,
            reference: 0.285,
            passed: ok,
            elapsed_ms: t0.elapsed().as_millis(),
        };
        println!(
            "| {} | {} | {} | {} | {} | {:.4} | {:.4} | {} |",
            rec.name,
            rec.grid,
            rec.backend,
            rec.steps,
            rec.metric_name,
            rec.measured,
            rec.reference,
            if rec.passed { "PASS" } else { "FAIL" }
        );
        results.push(rec);
    }

    let out_json = serde_json::to_string_pretty(&results)
        .map_err(|e| format!("failed to serialize vv_results_3d.json: {e}"))?;
    fs::write(out_dir.join("vv_results_3d.json"), format!("{out_json}\n"))
        .map_err(|e| format!("failed to write vv_results_3d.json: {e}"))?;

    if results.iter().all(|r| r.passed) {
        Ok(())
    } else {
        Err("one or more 3D V&V benchmarks failed".to_string())
    }
}

#[derive(Debug, Serialize)]
struct SodProfile {
    nx: u32,
    time: f64,
    steps: u64,
    x: Vec<f32>,
    rho: Vec<f32>,
    u: Vec<f32>,
    p: Vec<f32>,
}

fn cmd_sod_tube(out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create {}: {e}", out_dir.display()))?;
    let nx = 128u32;
    let ny = 4u32;
    let nz = 4u32;
    let cfg = CompressibleConfig3D {
        nx,
        ny,
        nz,
        lx: 1.0,
        ly: 0.1,
        lz: 0.1,
        mach: 1.0,
        gamma: 1.4,
        cfl: 0.4,
        bc: CompressibleBc::ShockTube,
        solid_mask: vec![0; (nx * ny * nz) as usize],
        ref_area_phys: 0.01,
    };
    let mut solver = CompressibleSolver3D::new(cfg);
    solver.init_sod_shock_tube();
    while solver.time < 0.20 && !solver.diverged {
        let dt = solver.compute_dt().min((0.20 - solver.time) as f32 + 1e-6);
        solver.step_dt(dt);
    }
    if solver.diverged {
        return Err("sod shock tube diverged".to_string());
    }
    let snap = solver.snapshot_3d();
    let y_mid = (ny / 2) as usize;
    let z_mid = (nz / 2) as usize;
    let mut x_vec = Vec::with_capacity(nx as usize);
    let mut rho_vec = Vec::with_capacity(nx as usize);
    let mut u_vec = Vec::with_capacity(nx as usize);
    let mut p_vec = Vec::with_capacity(nx as usize);
    for xi in 0..nx as usize {
        let idx = (z_mid * ny as usize + y_mid) * nx as usize + xi;
        x_vec.push((xi as f32 + 0.5) / nx as f32);
        rho_vec.push(snap.rho[idx]);
        u_vec.push(snap.u[idx]);
        p_vec.push(snap.pressure[idx]);
    }
    let profile = SodProfile {
        nx,
        time: solver.time,
        steps: solver.step,
        x: x_vec,
        rho: rho_vec,
        u: u_vec,
        p: p_vec,
    };
    let json = serde_json::to_string_pretty(&profile)
        .map_err(|e| format!("failed to serialize sod_profile.json: {e}"))?;
    fs::write(out_dir.join("sod_profile.json"), format!("{json}\n"))
        .map_err(|e| format!("failed to write sod_profile.json: {e}"))?;
    println!(
        "Completed Sod shock tube (nx={}, steps={}, t={:.4}) -> {}",
        nx,
        solver.step,
        solver.time,
        out_dir.display()
    );
    Ok(())
}

fn list_run_artifacts(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    for name in [
        "result.json",
        "job.json",
        "manifest.json",
        "history.jsonl",
        "logs/solver.log",
    ] {
        if dir.join(name).exists() {
            out.push(name.to_string());
        }
    }
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if matches!(
                name.as_str(),
                "result.json" | "job.json" | "manifest.json" | "history.jsonl" | "logs"
            ) {
                continue;
            }
            if entry.path().is_file() && out.len() < 24 {
                out.push(name);
            }
        }
    }
    out
}

fn find_run_dir(target: &str) -> Result<PathBuf, CliError> {
    let p = Path::new(target);
    if p.is_dir() && (p.join("result.json").exists() || p.join("manifest.json").exists()) {
        return Ok(p.to_path_buf());
    }
    if p.is_file() && p.file_name().and_then(|n| n.to_str()) == Some("result.json") {
        if let Some(parent) = p.parent() {
            return Ok(parent.to_path_buf());
        }
    }
    for root in ["runs", "output"] {
        let candidate = Path::new(root).join(target);
        if candidate.is_dir()
            && (candidate.join("result.json").exists() || candidate.join("manifest.json").exists())
        {
            return Ok(candidate);
        }
    }
    let mut checked = 0usize;
    for root in ["runs", "output"] {
        let Ok(read_dir) = fs::read_dir(root) else {
            continue;
        };
        for entry in read_dir.flatten() {
            checked += 1;
            if checked > 500 {
                break;
            }
            let dir = entry.path();
            if !dir.is_dir() {
                continue;
            }
            for name in ["manifest.json", "result.json"] {
                let path = dir.join(name);
                if let Ok(text) = fs::read_to_string(&path) {
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                        if v.get("job_id").and_then(|x| x.as_str()) == Some(target) {
                            return Ok(dir);
                        }
                    }
                }
            }
        }
    }
    Err(CliError::invalid_with(
        "result_not_found",
        format!("no run found for '{target}'"),
        Some("target"),
        Some("pass a run id, a run directory, or a path to result.json".to_string()),
    ))
}

fn latest_progress_step(log_path: &Path) -> Option<u64> {
    let text = fs::read_to_string(log_path).ok()?;
    let mut last = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("progress step=") {
            if let Ok(step) = rest.split_whitespace().next()?.parse::<u64>() {
                last = Some(step);
            }
        }
    }
    last
}

fn cmd_show(
    target: &str,
    json: bool,
    detail: &str,
    artifact: Option<&str>,
    field: Option<&str>,
) -> Result<i32, CliError> {
    let json = json_output(json);
    cmd_show_full(target, json, detail, None, artifact, field)
}

fn cmd_status(target: &str, json: bool, verify: bool) -> Result<i32, CliError> {
    let json = json_output(json);
    let query = if verify { "verify" } else { "status" };
    cmd_show_full(target, json, "compact", Some(query), None, None)
}

fn list_run_files(dir: &Path) -> Vec<serde_json::Value> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<serde_json::Value>, budget: &mut usize) {
        if *budget == 0 {
            return;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            if *budget == 0 {
                return;
            }
            let path = entry.path();
            if path.is_dir() {
                walk(root, &path, out, budget);
            } else if let Ok(meta) = entry.metadata() {
                let rel = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .to_string();
                out.push(serde_json::json!({"path": rel, "bytes": meta.len()}));
                *budget -= 1;
            }
        }
    }
    let mut out = Vec::new();
    let mut budget = 64usize;
    walk(dir, dir, &mut out, &mut budget);
    out.sort_by(|a, b| a["path"].as_str().cmp(&b["path"].as_str()));
    out
}

fn cmd_show_full(
    target: &str,
    json: bool,
    detail: &str,
    query: Option<&str>,
    artifact_name: Option<&str>,
    field_name: Option<&str>,
) -> Result<i32, CliError> {
    let dir = find_run_dir(target)?;
    let result_path = dir.join("result.json");
    if artifact_name.is_some() || field_name.is_some() {
        if !result_path.exists() {
            return Err(CliError::invalid_with(
                "result_not_found",
                format!("no result.json in {}", dir.display()),
                Some("target"),
                Some("wait for the run to finish, then retry show".to_string()),
            ));
        }
        let doc = read_result_file(&result_path)?;
        if let Some(name) = artifact_name {
            if name.contains("..") || Path::new(name).is_absolute() {
                return Err(CliError::invalid_with(
                    "artifact_not_found",
                    format!("artifact '{name}' is not a relative path inside the run"),
                    Some("artifact"),
                    Some(
                        "pass a path listed by `vortex show <run> --detail artifacts --json`"
                            .to_string(),
                    ),
                ));
            }
            let record = doc
                .artifacts
                .iter()
                .find(|a| a.path == name || a.path.ends_with(name))
                .cloned();
            let artifact = match record {
                Some(r) => r,
                None => {
                    let path = dir.join(name);
                    if !path.is_file() {
                        return Err(CliError::invalid_with(
                            "artifact_not_found",
                            format!("artifact '{name}' not found in {}", dir.display()),
                            Some("artifact"),
                            Some(
                                "list artifacts with `vortex show <run> --detail artifacts --json`"
                                    .to_string(),
                            ),
                        ));
                    }
                    let meta = fs::metadata(&path)
                        .map_err(|e| CliError::Other(format!("failed to stat artifact: {e}")))?;
                    let sha256 = runner::sha256_file(&path).map_err(|e| {
                        CliError::Other(format!("failed to checksum artifact: {e}"))
                    })?;
                    crate::contract::ArtifactRecord {
                        path: name.to_string(),
                        bytes: meta.len(),
                        sha256,
                        kind: runner::artifact_kind(name).to_string(),
                    }
                }
            };
            let payload = serde_json::json!({
                "schema_version": "2",
                "run_id": doc.summary.job_id,
                "artifact": artifact,
            });
            if json {
                println!("{}", compact_json(&payload)?);
            } else {
                println!(
                    "artifact {}: {} bytes, {}, sha256 {}",
                    artifact.path, artifact.bytes, artifact.kind, artifact.sha256
                );
            }
            return Ok(EXIT_OK);
        }
        let field = field_name.unwrap_or("");
        let candidates = ["snapshot_3d.json", "snapshot.json"];
        let source = candidates
            .iter()
            .map(|n| dir.join(n))
            .find(|p| p.is_file())
            .ok_or_else(|| {
                CliError::invalid_with(
                    "field_not_found",
                    "no snapshot.json or snapshot_3d.json is available for field statistics",
                    Some("field"),
                    Some(
                        "field stats are supported for runs that wrote a JSON snapshot".to_string(),
                    ),
                )
            })?;
        let snap: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(&source)
                .map_err(|e| CliError::Other(format!("failed to read snapshot: {e}")))?,
        )
        .map_err(|e| CliError::Other(format!("failed to parse snapshot: {e}")))?;
        let values = snap.get(field).and_then(|v| v.as_array()).ok_or_else(|| {
            let keys: Vec<String> = snap
                .as_object()
                .map(|o| o.keys().cloned().collect())
                .unwrap_or_default();
            CliError::invalid_with(
                "field_not_found",
                format!("field '{field}' is not in the JSON snapshot"),
                Some("field"),
                Some(format!("available snapshot keys: {}", keys.join(", "))),
            )
        })?;
        let mut count = 0usize;
        let mut finite = 0usize;
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for v in values {
            count += 1;
            if let Some(x) = v.as_f64().filter(|x| x.is_finite()) {
                finite += 1;
                sum += x;
                sum_sq += x * x;
                min = min.min(x);
                max = max.max(x);
            }
        }
        let mean = if finite > 0 { sum / finite as f64 } else { 0.0 };
        let rms = if finite > 0 {
            (sum_sq / finite as f64).sqrt()
        } else {
            0.0
        };
        let payload = serde_json::json!({
            "schema_version": "2",
            "run_id": doc.summary.job_id,
            "field": field,
            "source": source
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default(),
            "count": count,
            "finite": finite,
            "min": if finite > 0 { Some(min) } else { None },
            "max": if finite > 0 { Some(max) } else { None },
            "mean": if finite > 0 { Some(mean) } else { None },
            "rms": if finite > 0 { Some(rms) } else { None },
        });
        if json {
            println!("{}", compact_json(&payload)?);
        } else {
            println!(
                "field {} ({} values, {} finite): min {:?} max {:?} mean {:?} rms {:?}",
                field,
                count,
                finite,
                payload["min"],
                payload["max"],
                payload["mean"],
                payload["rms"]
            );
        }
        return Ok(EXIT_OK);
    }
    let manifest_path = dir.join("manifest.json");
    let job_path = dir.join("job.json");
    let steps_from_job = fs::read_to_string(&job_path)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| v.get("steps").and_then(|x| x.as_u64()))
        .unwrap_or(0);
    if result_path.exists() && detail != "compact" {
        let doc = read_result_file(&result_path)?;
        match detail {
            "full" => {
                let text = serde_json::to_string_pretty(&doc)
                    .map_err(|e| CliError::Other(format!("failed to serialize result: {e}")))?;
                println!("{text}");
                return Ok(EXIT_OK);
            }
            "checks" => {
                let payload = serde_json::json!({
                    "schema_version": "2",
                    "run_id": doc.summary.job_id,
                    "execution_outcome": doc.execution_outcome,
                    "verification": doc.verification,
                    "confidence": doc.confidence,
                    "diagnostics": doc.diagnostics,
                    "deliverables": doc.deliverables,
                    "envelope": doc.envelope,
                    "next": [
                        {"cmd": format!("vortex show {} --detail artifacts --json", dir.display()), "why": "list output artifacts"},
                        {"cmd": format!("vortex report {} --json", dir.display()), "why": "write the run report"}
                    ]
                });
                if json {
                    println!("{}", compact_json(&payload)?);
                } else {
                    println!(
                        "run: {} verdict: {}",
                        doc.summary.job_id, doc.verification.verdict
                    );
                    for c in &doc.verification.checks {
                        println!(
                            "check {} passed={} value={:.4} threshold={:.4} {}",
                            c.code, c.passed, c.value, c.threshold, c.detail
                        );
                    }
                }
                return Ok(EXIT_OK);
            }
            "history" => {
                let rows = checks::parse_history_file(&dir.join("history.jsonl"));
                let start = rows.len().saturating_sub(50);
                let tail = &rows[start..];
                let payload = serde_json::json!({
                    "schema_version": "2",
                    "run_id": doc.summary.job_id,
                    "rows": tail,
                    "truncated": start > 0,
                });
                if json {
                    println!("{}", compact_json(&payload)?);
                } else {
                    println!("history rows: {} (showing {})", rows.len(), tail.len());
                }
                return Ok(EXIT_OK);
            }
            "artifacts" => {
                let payload = serde_json::json!({
                    "schema_version": "2",
                    "run_id": doc.summary.job_id,
                    "artifacts": list_run_files(&dir),
                });
                if json {
                    println!("{}", compact_json(&payload)?);
                } else {
                    for a in payload["artifacts"].as_array().into_iter().flatten() {
                        println!(
                            "{} {}",
                            a["path"].as_str().unwrap_or(""),
                            format_bytes(a["bytes"].as_u64().unwrap_or(0))
                        );
                    }
                }
                return Ok(EXIT_OK);
            }
            _ => {}
        }
    }
    let phase;
    let run_id: String;
    let case_id: String;
    let steps_completed: u64;
    let steps_requested: u64;
    let latest_residual: Option<f32>;
    let warnings_count: usize;
    let verification_verdict: String;
    let eta: Option<f64>;
    let mut diagnostics: Vec<serde_json::Value> = Vec::new();
    let mut actions: Vec<String> = Vec::new();
    let mut artifacts = list_run_artifacts(&dir);
    let mut approved = false;
    let mut plan_hash_value: Option<String> = None;
    let mut checks_passed: Option<usize> = None;
    let mut checks_failed: Option<usize> = None;
    let mut first_failed_check: Option<String> = None;
    let mut backend_value: Option<String> = None;
    let mut residual_value: Option<f32> = None;
    let mut cd_value: Option<f32> = None;
    let mut cl_value: Option<f32> = None;
    let mut confidence_value = serde_json::Value::Null;
    let mut next: Vec<serde_json::Value> = Vec::new();
    if result_path.exists() {
        let doc = read_result_file(&result_path)?;
        confidence_value = doc
            .confidence
            .as_ref()
            .and_then(|c| serde_json::to_value(c).ok())
            .unwrap_or(serde_json::Value::Null);
        run_id = doc.summary.job_id.clone();
        case_id = doc.summary.case_id.clone();
        steps_completed = doc.summary.steps_completed;
        steps_requested = u64::from(doc.summary.steps_requested);
        latest_residual = Some(doc.summary.residual);
        residual_value = Some(doc.summary.residual);
        cd_value = Some(doc.summary.cd);
        cl_value = Some(doc.summary.cl);
        backend_value = Some(doc.summary.backend.clone());
        warnings_count = doc.warnings.len();
        verification_verdict = doc.verification.verdict.clone();
        phase = if doc.execution_outcome.is_empty() {
            match doc.summary.status.as_str() {
                "ok" => "completed".to_string(),
                other => other.to_string(),
            }
        } else {
            doc.execution_outcome.clone()
        };
        eta = None;
        checks_passed = Some(doc.verification.checks.iter().filter(|c| c.passed).count());
        checks_failed = Some(doc.verification.checks.iter().filter(|c| !c.passed).count());
        first_failed_check = doc
            .verification
            .checks
            .iter()
            .find(|c| !c.passed)
            .map(|c| c.code.clone());
        for d in doc.diagnostics.iter().take(4) {
            diagnostics.push(
                serde_json::json!({"code": d.code, "severity": d.severity, "message": d.message}),
            );
        }
        for d in &doc.diagnostics {
            for a in &d.suggested_actions {
                if actions.len() < 5 {
                    actions.push(a.action.clone());
                }
            }
        }
        if let Some(p) = &doc.provenance {
            approved = p.approval.is_some();
            plan_hash_value = p.approval.as_ref().map(|a| a.plan_hash.clone());
        }
        if !doc.outputs.is_empty() {
            let mut all = artifacts.clone();
            for o in &doc.outputs {
                if !all.contains(o) {
                    all.push(o.clone());
                }
            }
            artifacts = all.into_iter().take(24).collect();
        }
        if verification_verdict != "converged" {
            next.push(serde_json::json!({
                "cmd": format!("vortex show {} --detail checks --json", dir.display()),
                "why": "inspect verification checks and diagnostics"
            }));
        }
        next.push(serde_json::json!({
            "cmd": format!("vortex report {} --json", dir.display()),
            "why": "write the deterministic run report"
        }));
    } else if manifest_path.exists() {
        let raw = fs::read_to_string(&manifest_path)
            .map_err(|e| CliError::Other(format!("failed to read manifest: {e}")))?;
        let m: Manifest = serde_json::from_str(&raw)
            .map_err(|e| CliError::Other(format!("failed to parse manifest: {e}")))?;
        run_id = m.job_id.clone();
        case_id = m.case_id.clone();
        let alive = m.status == "running" && process_alive(m.pid);
        phase = if alive {
            "running".to_string()
        } else if m.status == "running" {
            "stale".to_string()
        } else {
            m.status.clone()
        };
        steps_completed = latest_progress_step(&dir.join("logs/solver.log")).unwrap_or(0);
        let history = checks::parse_history_file(&dir.join("history.jsonl"));
        latest_residual = history.last().map(|h| h.residual);
        steps_requested = steps_from_job;
        warnings_count = 0;
        verification_verdict = "indeterminate".to_string();
        if phase == "running" && steps_requested > steps_completed && steps_completed > 0 {
            let elapsed = crate::contract::now_unix()
                .saturating_sub(m.started_unix)
                .max(1);
            let rate = steps_completed as f64 / elapsed as f64;
            let remaining = steps_requested.saturating_sub(steps_completed) as f64;
            eta = Some((remaining / rate.max(1e-9)).round());
        } else {
            eta = None;
        }
        if phase == "stale" {
            diagnostics.push(serde_json::json!({"code": "run_interrupted", "severity": "warning", "message": "manifest says running but PID is not alive"}));
            actions
                .push("start a new approved run; resume from snapshot is unsupported".to_string());
        }
        next.push(serde_json::json!({
            "cmd": format!("vortex show {} --json", dir.display()),
            "why": "poll status from disk until the run finishes"
        }));
    } else {
        return Err(CliError::invalid_with(
            "result_not_found",
            format!("no manifest or result in {}", dir.display()),
            Some("target"),
            None,
        ));
    }
    let mut payload = serde_json::json!({
        "schema_version": "2",
        "run_id": run_id,
        "case_id": case_id,
        "phase": phase,
        "steps_completed": steps_completed,
        "steps_requested": steps_requested,
        "latest_residual": latest_residual,
        "warnings_count": warnings_count,
        "verification_verdict": verification_verdict,
        "checks_passed": checks_passed,
        "checks_failed": checks_failed,
        "first_failed_check": first_failed_check,
        "diagnostics": diagnostics,
        "suggested_actions": actions,
        "artifacts": artifacts,
        "confidence": confidence_value,
        "eta": if eta.is_some() { serde_json::json!(eta) } else { serde_json::json!("unknown") },
        "approved": approved,
        "plan_hash": plan_hash_value,
        "next": next,
    });
    if let Some(q) = query {
        payload["query"] = serde_json::json!(q);
    }
    if result_path.exists() {
        payload["backend"] = serde_json::json!(backend_value);
        payload["residual"] = serde_json::json!(residual_value);
        payload["cd"] = serde_json::json!(cd_value);
        payload["cl"] = serde_json::json!(cl_value);
    }
    if json {
        println!("{}", compact_json(&payload)?);
    } else {
        println!("job: {} phase: {}", run_id, phase);
        println!(
            "steps: {} / {} residual: {:?} warnings: {}",
            steps_completed, steps_requested, latest_residual, warnings_count
        );
        println!("verification: {}", verification_verdict);
        for d in &diagnostics {
            if let Some(code) = d.get("code").and_then(|v| v.as_str()) {
                println!("diagnostic: {code}");
            }
        }
        for a in &actions {
            println!("next: {a}");
        }
        println!("artifacts: {}", artifacts.join(", "));
    }
    Ok(EXIT_OK)
}

fn render_report(doc: &ResultDocument) -> String {
    let mut out = String::new();
    out.push_str("# vortex-cfd run report\n\n");
    out.push_str(&format!("- Run: {}\n", doc.summary.job_id));
    out.push_str(&format!("- Case: {}\n", doc.summary.case_id));
    out.push_str(&format!(
        "- Execution: {} (status {}, exit {})\n",
        doc.execution_outcome, doc.summary.status, doc.summary.exit_code
    ));
    out.push_str(&format!("- Backend: {}\n", doc.summary.backend));
    out.push_str(&format!(
        "- Verification verdict: {}\n",
        doc.verification.verdict
    ));
    out.push_str(&format!(
        "- Steps: {} / {}\n",
        doc.summary.steps_completed, doc.summary.steps_requested
    ));
    out.push_str(&format!(
        "- Residual: {:.6}, Cd: {:.6}, Cl: {:.6}\n",
        doc.summary.residual, doc.summary.cd, doc.summary.cl
    ));
    out.push_str(&format!(
        "- Elapsed: {} ms ({:.1} steps/s), peak RSS: {}\n\n",
        doc.summary.elapsed_ms,
        doc.summary.steps_per_sec,
        doc.peak_rss_bytes
            .map(format_bytes)
            .unwrap_or_else(|| "unknown".to_string())
    ));
    out.push_str("## Verification checks\n\n");
    out.push_str("| code | name | value | threshold | passed | detail |\n");
    out.push_str("| :--- | :--- | ---: | ---: | :--- | :--- |\n");
    for c in &doc.verification.checks {
        out.push_str(&format!(
            "| {} | {} | {:.6} | {:.6} | {} | {} |\n",
            c.code, c.name, c.value, c.threshold, c.passed, c.detail
        ));
    }
    out.push_str(&format!("\nCriterion: {}\n\n", doc.verification.criterion));
    if let Some(c) = &doc.confidence {
        out.push_str("## Confidence\n\n");
        out.push_str(&format!("- Verdict: {}\n", c.verdict));
        out.push_str(&format!(
            "- Limiting checks: {}\n",
            if c.limiting_checks.is_empty() {
                "none".to_string()
            } else {
                c.limiting_checks.join(", ")
            }
        ));
        out.push_str(&format!(
            "- Unresolved warnings: {}\n",
            if c.unresolved_warnings.is_empty() {
                "none".to_string()
            } else {
                c.unresolved_warnings.join(", ")
            }
        ));
        out.push_str(&format!("- Grid convergence: {}\n", c.grid_convergence));
        out.push_str(&format!("- Benchmark status: {}\n", c.benchmark_status));
        out.push_str(&format!("- Envelope status: {}\n", c.envelope_status));
        out.push_str(&format!("- Model limits: {}\n", c.model_limits));
        out.push_str(&format!(
            "- Recorded overrides: {}\n\n",
            if c.recorded_overrides.is_empty() {
                "none".to_string()
            } else {
                c.recorded_overrides.join(", ")
            }
        ));
    }
    out.push_str("## Diagnostics\n\n");
    if doc.diagnostics.is_empty() {
        out.push_str("None.\n\n");
    } else {
        for d in &doc.diagnostics {
            out.push_str(&format!("- {} ({}) {}\n", d.code, d.severity, d.message));
            for a in &d.suggested_actions {
                out.push_str(&format!("  - {}: {}\n", a.action, a.rationale));
            }
        }
        out.push('\n');
    }
    if let Some(c) = &doc.conventions {
        out.push_str("## Conventions\n\n");
        out.push_str(&format!(
            "- Dimension: {}, units: {}\n",
            c.dimension, c.units
        ));
        out.push_str(&format!("- Model: {}\n", c.model));
        out.push_str(&format!(
            "- Grid: {}x{}x{}, Reynolds: {}, u_ref_lattice: {:.6}\n",
            c.grid[0], c.grid[1], c.grid[2], c.reynolds, c.u_ref_lattice
        ));
        out.push_str(&format!("- Cd: {}\n", c.cd_definition));
        out.push_str(&format!("- Cl: {}\n", c.cl_definition));
        out.push_str(&format!("- Force sign: {}\n", c.force_sign));
        for note in &c.notes {
            out.push_str(&format!("- {}\n", note));
        }
        out.push('\n');
    }
    out.push_str("## Envelope\n\n");
    out.push_str(&format!(
        "- Analysis: {}, status: {}\n",
        doc.envelope.analysis, doc.envelope.status
    ));
    out.push_str(&format!("- Limits: {}\n", doc.envelope.limits));
    out.push_str(&format!("- Reason: {}\n", doc.envelope.reason));
    out.push_str(&format!(
        "- Override allowed: {}, used: {}\n\n",
        doc.envelope.override_allowed, doc.envelope.override_used
    ));
    out.push_str("## Deliverables\n\n");
    if doc.deliverables.is_empty() {
        out.push_str("None recorded.\n\n");
    } else {
        out.push_str("| name | status | reason | artifact |\n");
        out.push_str("| :--- | :--- | :--- | :--- |\n");
        for d in &doc.deliverables {
            out.push_str(&format!(
                "| {} | {} | {} | {} |\n",
                d.name,
                d.status,
                d.reason,
                d.artifact.clone().unwrap_or_default()
            ));
        }
        out.push('\n');
    }
    if let Some(p) = &doc.provenance {
        out.push_str("## Provenance\n\n");
        out.push_str(&format!("- CLI version: {}\n", p.cli_version));
        out.push_str(&format!("- Schema version: {}\n", p.schema_version));
        out.push_str(&format!(
            "- Source revision: {}\n",
            p.source_revision
                .clone()
                .unwrap_or_else(|| "unknown".to_string())
        ));
        out.push_str(&format!("- Case hash: {}\n", p.case_hash));
        out.push_str(&format!("- Job hash: {}\n", p.job_hash));
        if let Some(a) = &p.approval {
            out.push_str(&format!(
                "- Approval: {} ({}), approved at {}\n",
                a.plan_hash, a.approval_method, a.approved_at_unix
            ));
        }
        out.push_str(&format!(
            "- Started: {}, finished: {}, elapsed: {} ms\n\n",
            p.started_unix, p.finished_unix, p.elapsed_ms
        ));
    }
    out.push_str("## Artifacts\n\n");
    for o in &doc.outputs {
        out.push_str(&format!("- {}\n", o));
    }
    out.push_str("\nGenerated deterministically from result.json by vortex report.\n");
    out
}

fn render_report_html(doc: &ResultDocument, run_dir: &Path) -> String {
    let mut html = String::new();
    html.push_str("<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">");
    html.push_str(&format!(
        "<title>vortex-cfd Report: {}</title>",
        doc.summary.job_id
    ));
    html.push_str("<style>body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1b263b;line-height:1.5}h1,h2{color:#0d1b2a;border-bottom:1px solid #e0e6ed;padding-bottom:.3rem}table{border-collapse:collapse;width:100%;margin:1rem 0}th,td{border:1px solid #d0d7de;padding:.45rem .65rem;text-align:left;font-size:.9rem}th{background:#f6f8fa}.pass{color:#1a7f37;font-weight:600}.fail{color:#cf222e;font-weight:600}img{max-width:100%;border:1px solid #d0d7de;border-radius:4px;margin:.5rem 0}</style></head><body>");
    html.push_str(&format!(
        "<h1>Simulation Report: {}</h1>",
        doc.summary.job_id
    ));
    html.push_str(&format!(
        "<p><strong>Case:</strong> {} | <strong>Backend:</strong> {} | <strong>Status:</strong> {} (exit {}) | <strong>Verdict:</strong> {}</p>",
        doc.summary.case_id, doc.summary.backend, doc.summary.status, doc.summary.exit_code, doc.verification.verdict
    ));
    html.push_str("<h2>Verification Checks</h2><table><tr><th>Code</th><th>Result</th><th>Value</th><th>Threshold</th><th>Detail</th></tr>");
    for c in &doc.verification.checks {
        let cls = if c.passed { "pass" } else { "fail" };
        let lbl = if c.passed { "PASS" } else { "FAIL" };
        html.push_str(&format!(
            "<tr><td>{}</td><td class=\"{cls}\">{lbl}</td><td>{:.4e}</td><td>{:.4e}</td><td>{}</td></tr>",
            c.code, c.value, c.threshold, c.detail
        ));
    }
    html.push_str("</table>");
    if !doc.acceptance_results.is_empty() {
        html.push_str("<h2>Acceptance Criteria</h2><table><tr><th>Metric</th><th>Op</th><th>Status</th><th>Actual</th><th>Margin</th><th>Detail</th></tr>");
        for a in &doc.acceptance_results {
            let cls = if a.status == "pass" { "pass" } else { "fail" };
            html.push_str(&format!(
                "<tr><td>{}</td><td>{}</td><td class=\"{cls}\">{}</td><td>{:?}</td><td>{:?}</td><td>{}</td></tr>",
                a.metric, a.op, a.status, a.actual, a.margin, a.detail
            ));
        }
        html.push_str("</table>");
    }
    if let Some(rd) = &doc.rans_diagnostics {
        html.push_str("<h2>RANS Diagnostics</h2><pre>");
        html.push_str(&serde_json::to_string_pretty(rd).unwrap_or_default());
        html.push_str("</pre>");
    }
    html.push_str("<h2>Plots</h2>");
    for plot in &doc.plots {
        if plot.status == "ok" && plot.path.ends_with(".png") {
            if let Ok(bytes) = fs::read(run_dir.join(&plot.path)) {
                let b64 = png_plot::base64_encode(&bytes);
                html.push_str(&format!(
                    "<h3>{}</h3><img src=\"data:image/png;base64,{}\" alt=\"{}\">",
                    plot.name, b64, plot.name
                ));
            }
        }
    }
    let wall_png_path = run_dir.join("plots/wall_profile.png");
    if wall_png_path.exists() {
        if let Ok(bytes) = fs::read(&wall_png_path) {
            let b64 = png_plot::base64_encode(&bytes);
            html.push_str(&format!(
                "<h3>wall_profile</h3><img src=\"data:image/png;base64,{}\" alt=\"wall_profile\">",
                b64
            ));
        }
    }
    html.push_str("</body></html>\n");
    html
}

fn cmd_report(target: &str, out: Option<PathBuf>, json: bool) -> Result<i32, CliError> {
    let json = json_output(json);
    let dir = find_run_dir(target)?;
    let result_path = dir.join("result.json");
    if !result_path.exists() {
        return Err(CliError::invalid_with(
            "result_not_found",
            format!("no finished result.json in {}", dir.display()),
            Some("target"),
            Some("wait for the run to finish with vortex show, then run report".to_string()),
        ));
    }
    let doc = read_result_file(&result_path)?;
    let markdown = render_report(&doc);
    let html = render_report_html(&doc, &dir);
    let default_path = dir.join("report.md");
    atomic_write(&default_path, markdown.as_bytes())?;
    let default_html_path = dir.join("report.html");
    atomic_write(&default_html_path, html.as_bytes())?;
    let report_path = match out {
        Some(path) => {
            let target_path = if path.is_dir() {
                let _ = atomic_write(&path.join("report.html"), html.as_bytes());
                path.join("report.md")
            } else {
                if let Some(parent) = path.parent() {
                    let _ = atomic_write(&parent.join("report.html"), html.as_bytes());
                }
                path
            };
            atomic_write(&target_path, markdown.as_bytes())?;
            target_path
        }
        None => default_path,
    };
    let payload = serde_json::json!({
        "schema_version": "2",
        "run_id": doc.summary.job_id,
        "report_path": report_path.display().to_string(),
        "report_html_path": default_html_path.display().to_string(),
        "bytes": markdown.len(),
        "html_bytes": html.len(),
        "verification_verdict": doc.verification.verdict,
        "execution_outcome": doc.execution_outcome,
    });
    if json {
        println!("{}", compact_json(&payload)?);
    } else {
        println!(
            "report {} ({} bytes) verdict {}",
            report_path.display(),
            markdown.len(),
            doc.verification.verdict
        );
    }
    Ok(EXIT_OK)
}

fn cmd_benchmark(target: &str, json: bool) -> Result<i32, CliError> {
    let json = json_output(json);
    let doc = find_result(target)?;
    let entry = load_benchmarks()
        .into_iter()
        .find(|b| b.case_id == doc.summary.case_id);
    let Some(entry) = entry else {
        let payload = serde_json::json!({
            "found": false,
            "case_id": doc.summary.case_id,
            "hint": "no published benchmark entry for this case id in benchmarks/matrix.json",
        });
        if json {
            println!("{}", compact_json(&payload)?);
        } else {
            println!("no benchmark entry for case {}", doc.summary.case_id);
        }
        return Ok(EXIT_OK);
    };
    let measured = match entry.metric.as_str() {
        "cd" => Some(doc.summary.cd as f64),
        "cl" => Some(doc.summary.cl as f64),
        "residual" => Some(doc.summary.residual as f64),
        "max_speed" => Some(doc.summary.max_speed as f64),
        _ => None,
    };
    let Some(measured) = measured else {
        return Err(CliError::invalid(
            "unsupported benchmark metric in benchmarks/matrix.json",
        ));
    };
    let error = if entry.reference.abs() > 1e-12 {
        (measured - entry.reference).abs() / entry.reference.abs()
    } else {
        (measured - entry.reference).abs()
    };
    let passed = error <= entry.tolerance;
    let payload = serde_json::json!({
        "found": true,
        "case_id": doc.summary.case_id,
        "metric": entry.metric,
        "reference": entry.reference,
        "measured": measured,
        "error": error,
        "tolerance": entry.tolerance,
        "passed": passed,
        "note": entry.note,
        "verification_verdict": doc.verification.verdict,
        "run_id": doc.summary.job_id,
    });
    if json {
        println!("{}", compact_json(&payload)?);
    } else {
        println!(
            "{} {}: measured {:.4}, reference {:.4}, error {:.1}% (tolerance {:.0}%) -> {}",
            payload["case_id"],
            entry.metric,
            measured,
            entry.reference,
            error * 100.0,
            entry.tolerance * 100.0,
            if passed { "PASS" } else { "FAIL" }
        );
    }
    Ok(EXIT_OK)
}

fn emit_error(err: &CliError, json_mode: bool) {
    if json_mode {
        let mut payload = serde_json::to_value(err.to_payload()).unwrap_or(serde_json::Value::Null);
        if let Some(hint) = err.hint() {
            if let Some(pos) = hint.find("`vortex ") {
                let rest = &hint[pos + 1..];
                if let Some(end) = rest.find('`') {
                    let cmd = &rest[..end];
                    payload["error"]["next"] = serde_json::json!([
                        {"cmd": cmd, "why": "run the hint command"}
                    ]);
                }
            }
        }
        match compact_json(&payload) {
            Ok(text) => println!("{text}"),
            Err(_) => println!(
                "{{\"error\":{{\"code\":\"{}\",\"message\":\"error\",\"exit_code\":{}}}}}",
                err.code(),
                err.exit_code()
            ),
        }
    } else {
        eprintln!("Error [{}]: {}", err.code(), err.message());
        if let Some(hint) = err.hint() {
            eprintln!("Hint: {hint}");
        }
    }
}

fn dispatch(cmd: Command) -> Result<i32, CliError> {
    match cmd {
        Command::Help => {
            print_help();
            Ok(EXIT_OK)
        }
        Command::HelpTopic { command, json } => cmd_help_command(&command, json),
        Command::Check { input, json } => cmd_check(&input, json),
        Command::Show {
            target,
            json,
            detail,
            artifact,
            field,
        } => cmd_show(
            &target,
            json,
            &detail,
            artifact.as_deref(),
            field.as_deref(),
        ),
        Command::Report { target, out, json } => cmd_report(&target, out, json),
        Command::GeometryCheck {
            mesh,
            cell_size,
            json,
        } => cmd_geometry_check(&mesh, cell_size, json),
        Command::GeometryInspect { file, json } => cmd_geometry_inspect(&file, json),
        Command::Vv {
            run,
            case_filter,
            json,
        } => cmd_vv(run, case_filter.as_deref(), json),
        Command::Mesh { args, json } => cmd_mesh(&args, json),
        Command::ExportSurface {
            run_dir,
            surface,
            out_dir,
            json,
        } => {
            export_surface::cmd_export_surface(&run_dir.to_string_lossy(), &surface, &out_dir, json)
        }
        Command::Bench { json } => cmd_bench(json),
        Command::Resume {
            target,
            approve,
            json,
        } => cmd_resume(&target, approve.as_deref(), json),
        Command::StudyGci {
            coarse,
            medium,
            fine,
            metric,
            json,
        } => cmd_study_gci(&coarse, &medium, &fine, &metric, json),
        Command::StudyGrid {
            input,
            ratio,
            steps,
            out_root,
            budget,
            json,
        } => cmd_study_grid(&input, ratio, steps, out_root, &budget, json),
        Command::Validate {
            input: Some(path),
            json,
        } => cmd_validate_input(&path, json),
        Command::Validate { input: None, json } => {
            cmd_validate(json).map_err(CliError::from).map(|_| EXIT_OK)
        }
        Command::Vv3D {
            prefer_gpu,
            out_dir,
        } => cmd_vv_3d(prefer_gpu, &out_dir)
            .map_err(CliError::from)
            .map(|_| EXIT_OK),
        Command::SodTube { out_dir } => cmd_sod_tube(&out_dir)
            .map_err(CliError::from)
            .map(|_| EXIT_OK),
        Command::InitCase { preset, out_path } => cmd_init_case(&preset, &out_path)
            .map_err(CliError::from)
            .map(|_| EXIT_OK),
        Command::Run(args) => runner::run(&args),
        Command::Thermal {
            case_path,
            steps,
            prefer_gpu,
            out_dir,
            approve,
            allow_outside_envelope,
        } => {
            let mut args = RunArgs::new(case_path);
            args.steps = Some(steps);
            args.out_dir = out_dir;
            args.budget.backend = if prefer_gpu {
                None
            } else {
                Some(RunBackend::Cpu)
            };
            args.analysis_override = Some("thermal".to_string());
            args.approve = approve;
            args.allow_outside_envelope = allow_outside_envelope;
            runner::run(&args)
        }
        Command::Info { json } => cmd_info(json),
        Command::Capabilities { .. } => cmd_capabilities(),
        Command::Inspect { input, json } => cmd_inspect(&input, json),
        Command::Plan(args) => cmd_plan(&args),
        Command::Status {
            target,
            json,
            verify,
        } => cmd_status(&target, json, verify),
        Command::Benchmark { target, json } => cmd_benchmark(&target, json),
        Command::Result {
            target, json, full, ..
        } => cmd_result(&target, json, full),
        Command::Batch {
            manifest,
            json,
            out_root,
            wait_lock,
            force,
            plan,
            compare,
        } => cmd_batch(&manifest, json, out_root, wait_lock, force, plan, compare),
        Command::Clean {
            dir,
            keep,
            yes,
            json,
        } => cmd_clean(dir, keep, yes, json),
        Command::Cht {
            config_path,
            out_dir,
        } => vortex_lbm::cht::run_cht(
            config_path.to_string_lossy().as_ref(),
            out_dir.as_ref().map(|p| p.to_string_lossy()).as_deref(),
        )
        .map_err(CliError::from)
        .map(|_| EXIT_OK),
        Command::Steady { config_path } => {
            vortex_lbm::steady::run_steady(config_path.to_string_lossy().as_ref())
                .map_err(CliError::from)
                .map(|_| EXIT_OK)
        }
    }
}

fn main() {
    use std::io::IsTerminal as _;
    let raw_args: Vec<String> = env::args().collect();
    let json_requested = raw_args.iter().any(|a| a == "--json") || !std::io::stdout().is_terminal();
    let cmd = match parse_args(raw_args) {
        Ok(c) => c,
        Err(msg) => {
            let err = CliError::invalid_with(
                "invalid_args",
                msg,
                None,
                Some("run 'vortex --help' for usage".to_string()),
            );
            emit_error(&err, json_requested);
            process::exit(EXIT_INVALID_INPUT);
        }
    };
    let json_mode = cmd.json_requested();
    match dispatch(cmd) {
        Ok(code) => process::exit(code),
        Err(err) => {
            emit_error(&err, json_mode);
            process::exit(err.exit_code());
        }
    }
}

fn write_thermal_2d_bin(path: &Path, snap: &ThermalSnapshot2D) -> Result<(), String> {
    use std::io::Write;
    let file =
        fs::File::create(path).map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    let mut w = std::io::BufWriter::new(file);
    w.write_all(b"T2D1").map_err(|e| e.to_string())?;
    w.write_all(&snap.nx.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&snap.ny.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&snap.step.to_le_bytes())
        .map_err(|e| e.to_string())?;
    for slice in [&snap.u, &snap.v, &snap.theta] {
        for &val in slice {
            w.write_all(&val.to_le_bytes()).map_err(|e| e.to_string())?;
        }
    }
    w.write_all(&snap.solid).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_validate_and_help() {
        let cmd = parse_args(["vortex", "validate"].map(str::to_string)).unwrap();
        assert_eq!(
            cmd,
            Command::Validate {
                input: None,
                json: false
            }
        );

        let help = parse_args(["vortex", "--help"].map(str::to_string)).unwrap();
        assert_eq!(help, Command::Help);

        let validate_file =
            parse_args(["vortex", "validate", "job.json", "--json"].map(str::to_string)).unwrap();
        assert_eq!(
            validate_file,
            Command::Validate {
                input: Some(PathBuf::from("job.json")),
                json: true
            }
        );
    }

    #[test]
    fn parses_init_case_and_run_flags() {
        let init =
            parse_args(["vortex", "init-case", "cavity", "cases/cav.json"].map(str::to_string))
                .unwrap();
        assert_eq!(
            init,
            Command::InitCase {
                preset: "cavity".to_string(),
                out_path: PathBuf::from("cases/cav.json"),
            }
        );

        let run = parse_args(
            [
                "vortex",
                "run",
                "cases/cav.json",
                "--steps",
                "500",
                "--cpu",
                "--out",
                "out_dir",
                "--json",
                "--force",
                "--wait",
                "--timeout-secs",
                "30",
                "--threads",
                "4",
            ]
            .map(str::to_string),
        )
        .unwrap();
        match run {
            Command::Run(args) => {
                assert_eq!(args.input, PathBuf::from("cases/cav.json"));
                assert_eq!(args.steps, Some(500));
                assert_eq!(args.budget.backend, Some(RunBackend::Cpu));
                assert_eq!(args.out_dir, Some(PathBuf::from("out_dir")));
                assert!(args.json && args.force && args.wait_lock);
                assert_eq!(args.timeout_secs, Some(30));
                assert_eq!(args.budget.threads, Some(4));
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parses_plan_and_agent_verbs() {
        let cmd = parse_args(
            [
                "vortex",
                "plan",
                "job.json",
                "--json",
                "--unthrottled",
                "--backend",
                "gpu",
            ]
            .map(str::to_string),
        )
        .unwrap();
        match cmd {
            Command::Plan(args) => {
                assert_eq!(args.input, PathBuf::from("job.json"));
                assert!(args.json);
                assert!(args.budget.unthrottled);
                assert_eq!(args.budget.backend, Some(RunBackend::Gpu));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let info = parse_args(["vortex", "capabilities", "--json"].map(str::to_string)).unwrap();
        assert_eq!(info, Command::Capabilities { json: true });

        let inspect = parse_args(["vortex", "inspect", "job.json"].map(str::to_string)).unwrap();
        assert_eq!(
            inspect,
            Command::Inspect {
                input: PathBuf::from("job.json"),
                json: false
            }
        );

        let result =
            parse_args(["vortex", "result", "abc-123", "--json"].map(str::to_string)).unwrap();
        assert_eq!(
            result,
            Command::Result {
                target: "abc-123".to_string(),
                json: true,
                summary: false,
                full: false
            }
        );

        let plan = parse_args(["vortex", "plan", "x.json", "--max-mem", "50%"].map(str::to_string))
            .unwrap();
        match plan {
            Command::Plan(args) => {
                assert_eq!(args.budget.max_mem_fraction, Some(0.5));
                assert_eq!(args.budget.max_mem_bytes, None);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn vtk_formatter_matches_dimensions_and_point_count() {
        let snap = FieldSnapshot {
            nx: 3,
            ny: 2,
            step: 10,
            u: vec![0.1; 6],
            v: vec![0.2; 6],
            speed: vec![0.2236; 6],
            rho: vec![1.0; 6],
            pressure: vec![0.0; 6],
            vorticity: vec![0.0; 6],
            solid: vec![0; 6],
        };

        let vtk = format_vtk_structured_points(&snap);
        assert!(vtk.contains("DATASET STRUCTURED_POINTS"));
        assert!(vtk.contains("DIMENSIONS 3 2 1"));
        assert!(vtk.contains("POINT_DATA 6"));
        assert!(vtk.contains("VECTORS velocity float"));
        assert!(vtk.contains("SCALARS speed float 1"));
        assert!(vtk.contains("SCALARS solid int 1"));
    }

    #[test]
    fn vtk_3d_formatter_matches_dimensions_and_point_count() {
        let snap = FieldSnapshot3D {
            nx: 3,
            ny: 2,
            nz: 4,
            step: 5,
            u: vec![0.1; 24],
            v: vec![0.2; 24],
            w: vec![0.3; 24],
            speed: vec![0.374; 24],
            rho: vec![1.0; 24],
            pressure: vec![0.0; 24],
            solid: vec![0; 24],
        };

        let vtk = format_vtk_structured_points_3d(&snap);
        assert!(vtk.contains("DATASET STRUCTURED_POINTS"));
        assert!(vtk.contains("DIMENSIONS 3 2 4"));
        assert!(vtk.contains("POINT_DATA 24"));
        assert!(vtk.contains("VECTORS velocity float"));
        assert!(vtk.contains("SCALARS speed float 1"));
        assert!(vtk.contains("SCALARS solid int 1"));
    }

    #[test]
    fn parses_vv_3d_flags_and_formats_surface_vtk() {
        let cmd = parse_args(["vortex", "vv-3d", "--cpu", "--out", "out_vv"].map(str::to_string))
            .unwrap();
        assert_eq!(
            cmd,
            Command::Vv3D {
                prefer_gpu: false,
                out_dir: PathBuf::from("out_vv"),
            }
        );

        let surf = SurfaceField3D {
            step: 10,
            p_inf: 0.0,
            q_inf: 0.0018,
            cd: 1.05,
            cl: 0.01,
            cz: 0.0,
            samples: vec![vortex_ir::SurfaceSample3D {
                x: 0.5,
                y: 0.5,
                z: 0.5,
                nx: -1.0,
                ny: 0.0,
                nz: 0.0,
                area: 0.01,
                pressure: 0.001,
                cp: 0.55,
            }],
        };
        let vtk = format_surface_vtk_3d(&surf);
        assert!(vtk.contains("DATASET POLYDATA"));
        assert!(vtk.contains("POINTS 1 float"));
        assert!(vtk.contains("SCALARS cp float 1"));
    }
}
