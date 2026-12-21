# VortexCFD

**Agent-first pure-Rust CFD solver combining GPU-accelerated 3D LBM/WMLES, steady incompressible FVM, conjugate heat transfer (CHT), and unstructured 2D FVM RANS.**

VortexCFD (`vortex`, 4.4 MB stripped LTO release binary) runs cleanly on a 16 GB Apple Silicon laptop or Linux workstation with built-in thermal/memory pacing, bit-exact checkpoint/resume, ASME V&V 20 GCI grid studies, zero-dependency PNG/HTML reports, and neutral `fsi-cht-exchange-v1` surface export for [`crucible-fea`](../crucible-fea).

---

## How the Full Physics Stack Works Together

VortexCFD shares the `sim-contract-v2` CLI contract with [`anvil-mesh`](../anvil-mesh) and [`crucible-fea`](../crucible-fea), enabling one-way CHT and FSI workflows from CAD to structural stress:

```mermaid
flowchart TB
    CAD["CAD Geometry (.step / .brep) or Vortex Box3D / STL"] --> ANVIL["anvil geometry inspect -> mesh generate --approve"]
    ANVIL -->|"MSH 2.2 / .su2 (fluid mesh)"| CHECK["vortex check (schema, cubic-cell check, BCs, confirmations_needed)"]
    CAD -->|"Analytical / STL"| CHECK
    CHECK --> PLAN["vortex plan (VRAM/RAM budget, threads, plan_hash)"]
    PLAN -->|"Human confirms confirmations_needed"| RUN["vortex run --approve <plan_hash>"]
    RUN -->|"lbm / wmles (GPU wgpu/Metal or CPU)"| CKPT["checkpoint.bin (bit-exact vortex resume)"]
    RUN -->|"rans (2D unstructured SIMPLE + BiCGSTAB/PCG)"| OUT["result.json + report.html + PNG plots"]
    RUN -->|"steady / cht (3D FVM + thermal)"| OUT
    OUT --> EXP["vortex export-surface <run_dir> --surface wall --out <bundle>"]
    EXP -->|"fsi-cht-exchange-v1 (manifest.json + fields_hash)"| CRUCIBLE["crucible validate -> plan -> run --approve -> report"]
```

---

## 60-Second Quickstart Demo

### 1. Build from source (macOS Apple Silicon or Linux)

```sh
cargo build --release -p vortex-cli
cargo test --workspace
```

Or install via script / Homebrew:

```sh
curl -fsSL https://raw.githubusercontent.com/ajeet-krish/vortex-cfd/main/packaging/install.sh | sh
```

### 2. Run a verified CFD job (with mandatory approval gate)

```sh
# 1. Check host GPU/CPU resources and safe laptop defaults
./target/release/vortex doctor

# 2. Validate case + job schema and budget
./target/release/vortex check examples/job_3d_sphere_re100.json

# 3. Compute plan_hash and resource estimate
./target/release/vortex plan examples/job_3d_sphere_re100.json

# 4. Execute with the exact plan_hash from step 3
./target/release/vortex run examples/job_3d_sphere_re100.json --approve <plan_hash>

# 5. Export wall pressure/traction or CHT thermal fields for CrucibleFEA
./target/release/vortex export-surface runs/<run_id> --surface wall --out runs/exchange_wall --json

# 6. Generate self-contained report.html and PNG plots
./target/release/vortex report runs/<run_id>
```

---

## Live End-to-End Capstone Demo (CFD/CHT -> FEA)

Together with `anvil-mesh` and `crucible-fea`, VortexCFD drives a live 3D air-cooled heatsink benchmark (`0.16 x 0.08 x 0.08` m channel, `Re = 200`, `T_inlet = 298.15 K`, `T_wall = 353.15 K`):

1. `vortex run` (`cht` analysis) solves 3D flow + conjugate heat transfer and writes `cht_surface.json`.
2. `vortex export-surface --surface wall --json` writes `manifest.json` (`htc_w_m2k`, `t_ref_k`, `temperature_k`, `heat_flux_w_m2`, `fields_hash`).
3. `crucible-fea` imports `manifest.json` onto the T10 solid mesh and verifies thermoelastic displacement (`7.89e-5 m`) and thermal von Mises stress (`180.38 MPa`) with `verdict: "verified"`.
4. Repeating with `vortex run` (`steady` analysis) exports obstacle interface `pressure_pa` and `traction_pa`, mapped onto the solid within `15 mm` and verified in `crucible-fea` (`verdict: "verified"`).

See [`crucible-fea/scripts/run_capstone_cht_fsi.py`](../crucible-fea/scripts/run_capstone_cht_fsi.py) to run both pipelines in one command.

![VortexCFD 3D Heatsink Benchmark](docs/assets/vortex_cfd_demo.png)

![End-to-End CHT and Thermoelasticity Demo](docs/assets/capstone_cht_thermoelastic.png)

---

## Solver Capabilities, Benchmarks & V&V

### Solver Engines
- **3D/2D GPU LBM (`vortex-lbm`):** `wgpu` (Metal/Vulkan/DX12) D3Q19 / D2Q9 with MRT/TRT collision, Boussinesq thermal coupling, WALE/Vreman wall-modeled LES (25-degree Ahmed Body smoke case), batched compute passes, and bit-exact `checkpoint.bin` / `vortex resume`.
- **Unstructured 2D Steady RANS (`vortex-rans`):** Cell-centered SIMPLE FVM on `.msh` (MSH 2.2) and `.su2` meshes with Spalart-Allmaras and k-omega SST turbulence, Jacobi-preconditioned BiCGSTAB momentum/turbulence solves, and PCG pressure correction.
- **3D Steady & CHT FVM (`steady`, `cht`):** Cartesian FVM with obstacle solid-fluid interface extraction for direct FSI/CHT handoff.
- **Compressible 3D FVM (`vortex-compressible`):** Euler/Navier-Stokes solver for high-speed flows.

### Verification Suite (`cargo test --workspace` & `vv`)
- **NASA TMR NACA 0012 (`vv_nasa_tmr_naca0012_2dn00`):** Passing in `vv_matrix` test suite.
- **NASA 2D Backward-Facing Step (`vv_ercoftac_031_nasa_2dbfs_step`):** Passing in `vv_matrix` test suite.
- **Turbulent Flat Plate SA & SST (`vv_turbulent_flat_plate_sa_and_sst`):** Passing in `vv_matrix` test suite.
- **Checkpoint/Resume Equivalence (`checkpoint_resume`):** Bit-exact 2D LBM resume and uninterrupted-matching 2D RANS resume.
- **Surface Exchange (`slice2_export_and_solvers`):** Verified `rans`, `steady`, and `cht` `export-surface` bundles against `schema/fsi-cht-exchange-v1.schema.json`.
- **Contract & Registry Gates:** `scripts/ci.sh --contract-only` passes (`32` parser commands, `6` schemas, zero diagnostics drift).

---

## Agent Contract & Exit Codes (`sim-contract-v2`)

| Exit Code | Code | Meaning |
| :--- | :--- | :--- |
| `0` | `ok` | Completed with `verified` or `converged` |
| `1` | `error` | Unexpected runtime or IO error |
| `2` | `invalid_input` | Invalid arguments, schema, or geometry |
| `3` | `diverged` | Solver numerical divergence |
| `4` | `refused` | Approval missing/mismatch, over memory budget, or GPU lock busy |
| `5` | `cancelled` | Timeout or signal interruption (checkpoint saved for `vortex resume`) |
| `8` | `verification_failed` | Fail-closed mandatory verification or acceptance failure |

See [docs/AGENT_USAGE.md](docs/AGENT_USAGE.md), [docs/sim-contract-v2.md](docs/sim-contract-v2.md), [docs/fsi-cht-exchange-v1.md](docs/fsi-cht-exchange-v1.md), and [skills/vortex-cfd/SKILL.md](skills/vortex-cfd/SKILL.md).
