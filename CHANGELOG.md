# Changelog

## Unreleased (fix-first slice, 2026-12-19)

- Restored CI workflow for macOS and Linux CPU with fmt, clippy, tests, diagnostics registry check, validation smoke and contract drift checks (`scripts/ci.sh`, `scripts/check_contract_drift.py`).
- Plan hash now includes `--force`; `plan --force` produces the overwrite approval hash and reusing a fresh-directory approval with `--force` is refused.
- Deterministic batch identity and `batch --plan --json` print per-job output directories and plan hashes so preapproval works; `examples/batch_demo.json` ships approved.
- Validation is fail-closed: unsupported geometry kinds and formats, unreadable or invalid STL meshes, thermal configuration errors, unsupported boundary kinds/targets/values, wall treatment mismatches, 2D trt and quarter symmetry, and 3D thermal or trt on CPU are rejected with registered diagnostics. Resolved boundary mapping is recorded in conventions.
- CPU 2D thermal residual updates its previous speed; 3D CPU thermal fails before compute instead of after; removed hardcoded GPU parity claim, added a 3D cavity parity test, aligned CPU 3D side boundaries and internal outlet with the WGSL kernel, and added a 2D channel-decline comment correction.
- True peak RSS via `getrusage`; 3D time-averaging buffers included in the admission estimate; GPU lock wait obeys cancel and timeout; detached runs report startup failures instead of false success; live status reports requested steps and ETA from disk.
- Diagnostics registry rewritten with specific messages and actions for all codes (new validation codes added); registry check rejects placeholder templates.
- Published `schema/case-v1.schema.json`, added a 20-fixture validation corpus test, fixed doc drift (skill approval flow, MCP scope, plot catalog, hardware budget threads and over-budget example, changelog version, `validate --json` smoke output).
- Added reference tasks (`benchmarks/reference/`), agent evaluation harness (`scripts/agent_eval.py`), and baseline (`benchmarks/agent_eval/baseline.json`, `docs/AGENT_EVAL.md`).

## 3.0.0-alpha.1 (2026-12-18)

Initial public product snapshot.

- Pure-Rust workspace: vortex-ir, vortex-lbm, vortex-compressible, vortex-cli.
- Agent-forward CLI: capabilities, info, inspect, validate, plan, run, status, verify, result, benchmark, batch, clean.
- Approval gate tied to a resolved plan hash; verification verdicts and checks; history.jsonl; conventions; deliverables; diagnostics with evidence and suggested actions; provenance.
- GPU pacing (duty 0.60, 30 ms batches), CPU thread cap (quarter of cores, 1 to 4), memory admission, per-user GPU lock, clean stop and timeout.
- 2D lid-cavity GPU/CPU parity enabled; channel mass drift fixed with non-equilibrium extrapolation and global mass correction plus regression tests.
- Benchmark matrix, diagnostics registry, plot catalog, schemas and skill file.
