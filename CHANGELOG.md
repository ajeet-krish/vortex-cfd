# Changelog

## v0.1.0 (2026-12-18)

Initial public product snapshot.

- Pure-Rust workspace: vortex-ir, vortex-lbm, vortex-compressible, vortex-cli.
- Agent-forward CLI: capabilities, info, inspect, validate, plan, run, status, verify, result, benchmark, batch, clean.
- Approval gate tied to a resolved plan hash; verification verdicts and checks; history.jsonl; conventions; deliverables; diagnostics with evidence and suggested actions; provenance.
- GPU pacing (duty 0.60, 30 ms batches), CPU thread cap (quarter of cores, 1 to 4), memory admission, per-user GPU lock, clean stop and timeout.
- 2D lid-cavity GPU/CPU parity enabled; channel mass drift fixed with non-equilibrium extrapolation and global mass correction plus regression tests.
- Benchmark matrix, diagnostics registry, plot catalog, schemas and skill file.
