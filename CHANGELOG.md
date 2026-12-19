# Changelog

## Unreleased (contract v2, 2026-12-19)

- Control contract schema_version 2: JSON is the default when stdout is not a TTY; `--json` still accepted.
- New commands: `doctor`, `check`, `show` (compact|checks|full|history|artifacts), `report`, `sweep` (alias of `batch`), `geometry check`, `bench`, `help <command> --json`, and `resume` refusal (`resume_unsupported`). `new` aliases `init-case`; `info`, `inspect`, `validate`, `status`, `verify`, `result`, `benchmark`, `batch`, `init-case` remain as deprecated aliases; experimental legacy commands (`thermal`, `steady`, `cht`, `vv-3d`, `sod-tube`) are hidden aliases.
- `plan` adds schema_version 2, resolved assumptions, warning codes, and a literal `next` run command that reproduces the exact approved hash; invalid plans point to `check`. Errors whose hint contains a quoted vortex command now include `error.next[0].cmd`.
- `run` compact summary adds schema_version 2, check counts, first failed check, diagnostic codes, artifact names, and next commands; default run ids are deterministic `<case>-<plan_hash12>` and repeat approved runs return `reused: true` without recomputing. `ResultDocument` carries top-level schema_version 2.
- `report` writes deterministic `<run>/report.md` (Markdown with checks, diagnostics, conventions, envelope, deliverables, provenance, artifacts) and copies to `--out`; `geometry check` reports STL bounds/triangles and fails closed on invalid meshes; `bench` reports CPU steps/s, cell updates/s and peak RSS.
- Skill rewritten to one screen for contract v2; README and usage loop updated; drift checks cover canonical plus deprecated commands, help metadata, schema fields and file references.
- Agent evaluation harness updated to v2 loops: 8 calls, 10,194 stdout bytes (~2,547 tokens), zero failures vs pre-v2 scripted baseline of 10 calls; contract v2 baseline in `benchmarks/agent_eval/contract_v2.json`.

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
