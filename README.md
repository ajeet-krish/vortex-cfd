# vortex-cfd

[![CI](https://github.com/ajeet-krish/vortex-cfd/actions/workflows/ci.yml/badge.svg)](https://github.com/ajeet-krish/vortex-cfd/actions/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/Rust-2021-orange.svg?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Pure-Rust GPU-accelerated 2D and 3D CFD, built for engineers working through AI agents and for people who want to fork and extend a small, transparent solver.

- **Solvers:** D2Q9 and D3Q19 regularized LBM with MRT collision, Smagorinsky LES, Bouzidi/Mei bounce-back, plus a 3D compressible FVM Euler solver (HLLC/MUSCL).
- **Agent contract:** one `job.json`, bounded JSON on stdout, artifacts in `runs/<run_id>/`, stable exit codes, explicit plan approval before every run, verification verdicts, history, diagnostics and provenance.
- **Politeness first:** GPU duty cycle 0.60, CPU pool capped to a quarter of cores (1 to 4 threads), memory admission before allocation, one GPU job at a time.

The case studies and publication report that use this solver live at [ajeet-krish/AK-Vortex](https://github.com/ajeet-krish/AK-Vortex) and https://ajeet-krish.github.io/AK-Vortex/.

## Quickstart

```bash
cargo build --release -p vortex-cli
cargo test --workspace
cargo run -p vortex-cli -- validate

# Check, review a plan, approve its hash, then run
cargo run -p vortex-cli -- check examples/job_3d_sphere_re100.json --json
cargo run -p vortex-cli -- plan examples/job_3d_sphere_re100.json --json
cargo run -p vortex-cli -- run examples/job_3d_sphere_re100.json --approve <plan_hash> --json
cargo run -p vortex-cli -- show <run_id> --json
cargo run -p vortex-cli -- report <run_id> --json
```

A run writes `runs/<run_id>/`: `job.json`, `result.json` (verification verdict, checks, conventions, deliverables, diagnostics, provenance, approval), `history.jsonl`, `manifest.json`, `logs/solver.log`, `plots/`, and the field snapshot/VTK artifacts.

## What is inside

```text
crates/
  vortex-ir/           solver-agnostic CaseDocument, geometry, BCs, field IR, resource estimator
  vortex-geom/         STL/MSH/SU2 intake: topology, watertight/manifold/orientation checks, bounds, volume, feature size
  vortex-lbm/          wgpu GPU and rayon CPU LBM, thermal, budget/pacing, GPU lock, adapter probe
  vortex-compressible/ 3D compressible FVM Euler solver
  vortex-cli/          headless CLI: capabilities, info, inspect, validate, plan, run, status, verify, result, benchmark, batch, clean
benchmarks/            published benchmark matrix used by plan and benchmark
cases/                 self-contained benchmark cases
examples/              example job.json and batch.json
schema/                job, result, diagnostics registry, plot catalog schemas
docs/                  agent usage, hardware budget, requirements, architecture
skills/vortex-cfd/     agent skill file
scripts/               soak test and diagnostics registry check
```

## Agent workflow

```bash
vortex capabilities --json
vortex doctor --json
vortex check job.json --json
vortex plan job.json --json            # verdict, plan_hash, assumptions, next
vortex run job.json --approve <plan_hash> --json
vortex show <run_id> --json            # add --detail checks|full|history|artifacts
vortex report <run_id> --json          # writes <run>/report.md
vortex sweep batch.json --plan --json  # prints per-job plan_hash for approvals
vortex study grid job.json --ratio 1.5 --json  # generate three levels and sweep.json
vortex study gci <c> <m> <f> --metric cd --json  # grid convergence index
vortex help plan --json
```

Control commands emit compact JSON when stdout is not a TTY; `--json` is
still accepted. Deprecated aliases (`info`, `inspect`, `validate`, `status`,
`verify`, `result`, `benchmark`, `batch`, `init-case`) keep working for one
release; see `docs/RFC-0001-cli-contract-v2.md`.

Exit codes: 0 ok, 1 error, 2 invalid input, 3 diverged, 4 refused (approval, budget, GPU busy, envelope), 5 cancelled. Control stdout is compact and capped at 2 KB; solver logs go to disk only. See [docs/AGENT_USAGE.md](docs/AGENT_USAGE.md), [docs/HARDWARE_BUDGET.md](docs/HARDWARE_BUDGET.md), [docs/REQUIREMENTS_AGENT_FORWARD.md](docs/REQUIREMENTS_AGENT_FORWARD.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Trust model

Every result separates execution outcome from the verification verdict (`converged`, `not_converged`, `indeterminate`, `failed_checks`). Checks cover residual convergence, step limit, mass balance, force convergence with steady versus oscillatory handling, and backend disclosure. Tolerances have documented defaults per case class and can be overridden in `case.checks` or `job.checks`; overrides are recorded. A step-capped run is never reported converged. The validated envelope is declared in `capabilities` and `plan` (incompressible LBM and thermal Mach <= 0.3, compressible FVM Mach 0.5 to 5.0, FSI export contract only). Results outside the envelope require a recorded override.

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [SECURITY.md](SECURITY.md). Please run `cargo test --workspace`, `cargo run -p vortex-cli -- validate` and `python3 scripts/check_diagnostics_registry.py` before opening a PR.

## License

MIT. See [LICENSE](LICENSE).
