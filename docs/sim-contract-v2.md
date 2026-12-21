# Shared Agentic Solver Contract (`sim-contract-v2`)

Status: active specification for `crucible-fea`, `vortex-cfd`, and `anvil-mesh`.  
Goal: give coding agents and engineers one uniform, fail-closed, token-efficient simulation workflow across meshing, FEA, CFD, and future FSI/CHT coupling.

## 1. Standardized Verb Set

| Verb | Purpose |
| :--- | :--- |
| `capabilities` | Compact machine-readable registry of analyses, limits, V&V packs, exit codes, and schemas |
| `doctor` | Host hardware, RAM, CPU threads, GPU adapters, external tools (`gmsh`), and resolved budget defaults |
| `geometry inspect <file>` | Inspect CAD/mesh (`.step`, `.stp`, `.brep`, `.iges`, `.stl`, `.msh`, `.su2`): topology, units, faces/volumes, areas, normals, centroids, `confirmations_needed` |
| `mesh generate <spec.json>` | Deterministic CAD-to-mesh via `anvil-mesh` (named physical groups, quality gates, starter `job.json`) |
| `check <job.json>` | Preflight schema, geometry, BC, unit, and envelope validation with `error.next` hints and `confirmations_needed` |
| `plan <job.json>` | Cost, memory, solver policy, resolved `assumptions`, `confirmations_needed`, and SHA-256 `plan_hash` |
| `run <job.json> --approve <plan_hash>` | Mandatory approval gate on every run; idempotent deterministic run reuse (`reused: true`); compact evidence JSON on stdout |
| `show <run>` | Live status or completed run query (`--detail compact\|checks\|full\|history\|artifacts`, `--artifact`, `--field`) |
| `sweep <manifest.json>` | Batch/parameter sweep with `--plan` preapproval, shared resource caps, and `--compare` summary table |
| `study grid\|gci` | Automated 3-level mesh refinement generation and ASME V&V 20 GCI convergence analysis |
| `report <run>` | Deterministic `report.md` plus self-contained `report.html` and built-in zero-dep PNG plots |
| `vv [--run]` | List validated scope packs and execute built-in code-verification benchmarks |
| `help <command> --json` | Machine-readable flags, examples, and output fields |
| `mcp` | Thin generated stdio MCP server exposing the exact same contract |
| `clean` | Prune old run directories with dry run by default and live PID protection |
| `new <preset> <out.json>` | Authoring helper for starter specs and cases |

## 2. Unified Exit Code Taxonomy

| Exit | Code | Meaning |
| :--- | :--- | :--- |
| `0` | `ok` | Completed with `verified`, `converged`, or `usable_with_caveats` |
| `1` | `error` | Internal or unexpected runtime error |
| `2` | `invalid_input` | Usage, schema, validation, geometry, or unsupported feature error |
| `3` | `diverged` | Numerical divergence or singular system failure |
| `4` | `refused` | `approval_required`, `approval_mismatch`, `over_budget`, `gpu_busy`, `output_busy`, or outside envelope |
| `5` | `cancelled` | Timeout or signal interruption (partial artifacts/checkpoint written) |
| `8` | `verification_failed` | Fail-closed mandatory verification check failure (distinct from exit 0; no verified claim) |

## 3. Approval Gate & Idempotency

- Every mutating compute command (`run`, `mesh generate`) requires `--approve <plan_hash>`.
- `plan_hash` is the SHA-256 of canonical resolved inputs, target output directory, `--force`, and scheduling profile.
- Repeated approved runs with an identical `plan_hash` and terminal verified/converged output return `reused: true` without recomputing.

## 4. Control Plane Output & Errors

- Control commands emit compact JSON by default when stdout is not a TTY (`--json` accepted; `--pretty` for human formatting).
- Default control responses stay compact (target under 2048 bytes for `capabilities`, `doctor`, `check`, `plan`, `run` summary, `show` compact).
- Solver and mesher logs go to `<run_dir>/logs/` on disk, never stdout.
- Structured errors follow:
  `{"error":{"code","message","field","hint","exit_code","next":[{"cmd","why"}]}}`

## 5. Human-in-the-Loop Confirmation Protocol

Whenever `geometry inspect`, `check`, or `plan` detects inferred or ambiguous physical inputs (units, material, BC face targets, turbulence regime, acceptance limits, or overrides), it emits:
- `assumptions`: array of `{id, field, value, basis}`
- `confirmations_needed`: array of `{id, severity, question, options, default_if_unanswered}`

Agents pause and ask the user to confirm `confirmations_needed` items before running `--approve <plan_hash>`.

## 6. Shared `mesh-spec-v1` Contract

`anvil-mesh` consumes `mesh-spec-v1` JSON (`schema_version`, `id`, `geometry`, `units`, `target`, `dimension`, `element_order`, `output_format`, `element_size`, `groups`, optional `boundary_layer`, optional `quality_gates`) and writes `<out_dir>/mesh.<ext>`, `<out_dir>/recipe.geo`, `<out_dir>/result.json`, `<out_dir>/starter_job.json`, and `<out_dir>/logs/gmsh.log`.

## 7. Neutral FSI/CHT Surface Exchange Contract (`fsi-cht-exchange-v1`)

Reserved for Phase 2 cross-solver coupling. Exchange bundles live in a directory containing `manifest.json` (SI units, `source_run_id`, `fields_hash`, timestamp), `interface_mesh` (surface triangulation/nodes), and optional field arrays (`pressure_pa`, `traction_pa`, `temperature_k`, `heat_flux_w_m2`).
