# Agent and contributor guide, vortex-cfd

Pure-Rust CFD solver workspace with an agent-forward CLI. Case studies and the report website live in a separate repo (ajeet-krish/AK-Vortex).

## Commands

- Build and test: `cargo build --workspace`, `cargo test --workspace`
- CI mirror: `bash scripts/ci.sh` (fast contract only: `bash scripts/ci.sh --contract-only`)
- CLI smoke: `cargo run -p vortex-cli -- validate`
- Diagnostics registry check: `python3 scripts/check_diagnostics_registry.py`
- Contract drift check: `python3 scripts/check_contract_drift.py`
- Agent eval harness: `python3 scripts/agent_eval.py --out benchmarks/agent_eval/baseline.json`
- Release build: `cargo build --release -p vortex-cli`
- Soak test (GPU lock, timeout, concurrent jobs): `scripts/soak.sh`

## Conventions

- No em dashes or dash equivalents in files or messages.
- C++ style rules are historical; Rust code uses rustfmt defaults, snake_case locals, PascalCase types.
- Keep physics changes separate from scheduling or CLI changes. Pacing and budgets must never change numerical results; snapshots are byte-identical across GPU duty cycles.
- CPU threads default to a quarter of logical cores, clamped 1 to 4. Do not raise defaults without an explicit user request.
- New CLI error, warning, diagnostic or check codes must be added to `schema/diagnostics-v1.json`; the CI check fails otherwise.
- Every run requires explicit approval of the exact resolved plan hash. Do not add paths that bypass approval.
- Generated run artifacts belong in `runs/<run_id>/` and must stay gitignored.

## Agent workflow

Use the CLI, not source reading: `capabilities`, `inspect`, `validate`, `plan`, then `run --approve <plan_hash>`, then `status`, `verify`, `result`, `benchmark`. See `docs/AGENT_USAGE.md`, `docs/HARDWARE_BUDGET.md`, `docs/REQUIREMENTS_AGENT_FORWARD.md` and `skills/vortex-cfd/SKILL.md`.

## Layout

- `crates/vortex-ir`: CaseDocument, geometry, BCs, field IR, resource estimator
- `crates/vortex-geom`: mesh quality and topology checks
- `crates/vortex-lbm`: GPU and CPU LBM, thermal, budget/pacing, GPU lock
- `crates/vortex-compressible`: 3D compressible FVM
- `crates/vortex-cli`: CLI and tests
- `schema/`, `benchmarks/`, `cases/`, `examples/`, `scripts/`, `docs/`, `skills/`
