//! Bit-exact checkpoint serialization and verification for LBM and RANS runs.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use vortex_lbm::{CheckpointState2D, CheckpointState3D};
use vortex_rans::RansCheckpoint;

use crate::checks::sha256_hex;
use crate::contract::{atomic_write, CliError};

const MAGIC: &[u8; 8] = b"VXCKPT01";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointMeta {
    pub schema_version: String,
    pub solver_kind: String,
    pub plan_hash: String,
    pub case_id: String,
    pub step: u64,
    pub steps_requested: u32,
    pub avg_from: u32,
    pub avg_count: u64,
    pub bin_sha256: String,
}

#[derive(Debug, Clone)]
pub enum CheckpointPayload {
    Lbm2D(CheckpointState2D),
    Lbm3D {
        state: CheckpointState3D,
        avg: Option<[Vec<f32>; 6]>,
    },
    Rans2D(RansCheckpoint),
}

fn push_f32_slice(out: &mut Vec<u8>, s: &[f32]) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    for &v in s {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_f64_slice(out: &mut Vec<u8>, s: &[f64]) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    for &v in s {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn read_u64(buf: &[u8], cur: &mut usize) -> Result<u64, CliError> {
    if *cur + 8 > buf.len() {
        return Err(CliError::invalid_with(
            "checkpoint_corrupt",
            "truncated checkpoint binary header",
            None,
            None,
        ));
    }
    let arr: [u8; 8] = buf[*cur..*cur + 8].try_into().unwrap();
    *cur += 8;
    Ok(u64::from_le_bytes(arr))
}

fn read_f32_vec(buf: &[u8], cur: &mut usize) -> Result<Vec<f32>, CliError> {
    let n = read_u64(buf, cur)? as usize;
    let bytes = n.saturating_mul(4);
    if *cur + bytes > buf.len() {
        return Err(CliError::invalid_with(
            "checkpoint_corrupt",
            "truncated f32 array in checkpoint.bin",
            None,
            None,
        ));
    }
    let mut out = Vec::with_capacity(n);
    for &chunk in buf[*cur..*cur + bytes].as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    *cur += bytes;
    Ok(out)
}

fn read_f64_vec(buf: &[u8], cur: &mut usize) -> Result<Vec<f64>, CliError> {
    let n = read_u64(buf, cur)? as usize;
    let bytes = n.saturating_mul(8);
    if *cur + bytes > buf.len() {
        return Err(CliError::invalid_with(
            "checkpoint_corrupt",
            "truncated f64 array in checkpoint.bin",
            None,
            None,
        ));
    }
    let mut out = Vec::with_capacity(n);
    for &chunk in buf[*cur..*cur + bytes].as_chunks::<8>().0 {
        out.push(f64::from_le_bytes(chunk));
    }
    *cur += bytes;
    Ok(out)
}

pub fn write_checkpoint(
    run_dir: &Path,
    plan_hash: &str,
    case_id: &str,
    steps_requested: u32,
    avg_from: u32,
    avg_count: u64,
    payload: &CheckpointPayload,
) -> Result<(), CliError> {
    let mut bin = Vec::with_capacity(64 * 1024);
    bin.extend_from_slice(MAGIC);

    let (solver_kind, step) = match payload {
        CheckpointPayload::Lbm2D(st) => {
            bin.push(u8::from(st.diverged));
            push_f32_slice(&mut bin, &st.f);
            push_f32_slice(&mut bin, &st.prev_speed);
            ("lbm_2d".to_string(), st.step)
        }
        CheckpointPayload::Lbm3D { state, avg } => {
            bin.push(u8::from(state.diverged));
            push_f32_slice(&mut bin, &state.f);
            push_f32_slice(&mut bin, &state.prev_speed);
            if let Some(acc) = avg {
                bin.push(1);
                for arr in acc {
                    push_f32_slice(&mut bin, arr);
                }
            } else {
                bin.push(0);
            }
            ("lbm_3d".to_string(), state.step)
        }
        CheckpointPayload::Rans2D(st) => {
            push_f64_slice(&mut bin, &st.u);
            push_f64_slice(&mut bin, &st.v);
            push_f64_slice(&mut bin, &st.p);
            push_f64_slice(&mut bin, &st.mdot_f);
            push_f64_slice(&mut bin, &st.mu_t);
            push_f64_slice(&mut bin, &st.nu_tilde);
            push_f64_slice(&mut bin, &st.k);
            push_f64_slice(&mut bin, &st.omega);
            ("rans_2d".to_string(), st.iter as u64)
        }
    };

    let bin_sha256 = sha256_hex(&bin);
    atomic_write(&run_dir.join("checkpoint.bin"), &bin)?;

    let meta = CheckpointMeta {
        schema_version: "1".to_string(),
        solver_kind,
        plan_hash: plan_hash.to_string(),
        case_id: case_id.to_string(),
        step,
        steps_requested,
        avg_from,
        avg_count,
        bin_sha256,
    };
    let meta_text = serde_json::to_string_pretty(&meta)
        .map_err(|e| CliError::Other(format!("failed to serialize checkpoint.json: {e}")))?;
    atomic_write(
        &run_dir.join("checkpoint.json"),
        format!("{meta_text}\n").as_bytes(),
    )?;
    Ok(())
}

pub fn load_checkpoint(run_dir: &Path) -> Result<(CheckpointMeta, CheckpointPayload), CliError> {
    let meta_path = run_dir.join("checkpoint.json");
    let bin_path = run_dir.join("checkpoint.bin");
    if !meta_path.exists() || !bin_path.exists() {
        return Err(CliError::invalid_with(
            "checkpoint_not_found",
            format!("no checkpoint found in {}", run_dir.display()),
            Some("target"),
            Some("run with --checkpoint-every N or cancel an active run first".to_string()),
        ));
    }
    let meta_raw = fs::read_to_string(&meta_path)
        .map_err(|e| CliError::Other(format!("failed to read {}: {e}", meta_path.display())))?;
    let meta: CheckpointMeta = serde_json::from_str(&meta_raw).map_err(|e| {
        CliError::invalid_with(
            "checkpoint_corrupt",
            format!("invalid checkpoint.json: {e}"),
            None,
            None,
        )
    })?;
    let bin = fs::read(&bin_path)
        .map_err(|e| CliError::Other(format!("failed to read {}: {e}", bin_path.display())))?;
    let actual_sha = sha256_hex(&bin);
    if actual_sha != meta.bin_sha256 {
        return Err(CliError::invalid_with(
            "checkpoint_corrupt",
            format!(
                "checkpoint.bin sha256 mismatch (expected {}, got {actual_sha})",
                meta.bin_sha256
            ),
            None,
            Some("start a fresh run with `vortex plan` and `vortex run`".to_string()),
        ));
    }
    if bin.len() < MAGIC.len() || &bin[..MAGIC.len()] != MAGIC {
        return Err(CliError::invalid_with(
            "checkpoint_corrupt",
            "checkpoint.bin has invalid magic header",
            None,
            None,
        ));
    }
    let mut cur = MAGIC.len();
    let payload = match meta.solver_kind.as_str() {
        "lbm_2d" => {
            if cur >= bin.len() {
                return Err(CliError::invalid_with(
                    "checkpoint_corrupt",
                    "truncated lbm_2d checkpoint",
                    None,
                    None,
                ));
            }
            let diverged = bin[cur] != 0;
            cur += 1;
            let f = read_f32_vec(&bin, &mut cur)?;
            let prev_speed = read_f32_vec(&bin, &mut cur)?;
            CheckpointPayload::Lbm2D(CheckpointState2D {
                step: meta.step,
                f,
                prev_speed,
                diverged,
            })
        }
        "lbm_3d" => {
            if cur >= bin.len() {
                return Err(CliError::invalid_with(
                    "checkpoint_corrupt",
                    "truncated lbm_3d checkpoint",
                    None,
                    None,
                ));
            }
            let diverged = bin[cur] != 0;
            cur += 1;
            let f = read_f32_vec(&bin, &mut cur)?;
            let prev_speed = read_f32_vec(&bin, &mut cur)?;
            if cur >= bin.len() {
                return Err(CliError::invalid_with(
                    "checkpoint_corrupt",
                    "truncated lbm_3d averaging flag",
                    None,
                    None,
                ));
            }
            let has_avg = bin[cur] != 0;
            cur += 1;
            let avg = if has_avg {
                Some([
                    read_f32_vec(&bin, &mut cur)?,
                    read_f32_vec(&bin, &mut cur)?,
                    read_f32_vec(&bin, &mut cur)?,
                    read_f32_vec(&bin, &mut cur)?,
                    read_f32_vec(&bin, &mut cur)?,
                    read_f32_vec(&bin, &mut cur)?,
                ])
            } else {
                None
            };
            CheckpointPayload::Lbm3D {
                state: CheckpointState3D {
                    step: meta.step,
                    f,
                    prev_speed,
                    diverged,
                },
                avg,
            }
        }
        "rans_2d" => {
            let u = read_f64_vec(&bin, &mut cur)?;
            let v = read_f64_vec(&bin, &mut cur)?;
            let p = read_f64_vec(&bin, &mut cur)?;
            let mdot_f = read_f64_vec(&bin, &mut cur)?;
            let mu_t = read_f64_vec(&bin, &mut cur)?;
            let nu_tilde = read_f64_vec(&bin, &mut cur)?;
            let k = read_f64_vec(&bin, &mut cur)?;
            let omega = read_f64_vec(&bin, &mut cur)?;
            CheckpointPayload::Rans2D(RansCheckpoint {
                iter: meta.step as usize,
                u,
                v,
                p,
                mdot_f,
                mu_t,
                nu_tilde,
                k,
                omega,
            })
        }
        other => {
            return Err(CliError::invalid_with(
                "checkpoint_corrupt",
                format!("unknown checkpoint solver_kind '{other}'"),
                None,
                None,
            ));
        }
    };
    Ok((meta, payload))
}
