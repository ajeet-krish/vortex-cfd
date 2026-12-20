# Changelog

## Unreleased (Phase 1 slices A-F, 2026-12-19)

- Result artifacts now list path, bytes, SHA-256 and kind (json, vtk, binary, plot, jsonl, log) in `result.json`; 3D runs write `fields.json` metadata for `snapshot_3d.bin` (format V3D1, dtype, shape, index order, field list, solid offset, units).
- `show --artifact PATH` returns artifact metadata and checksum (computed on demand for older runs); `show --field NAME` reports snapshot field count, finite count, min, max, mean and rms; missing artifacts and fields return registered `artifact_not_found` and `field_not_found`.
- `sweep <manifest> --compare --json` tabulates completed sweep/job results without rerunning (run id, outcome, verdict, residual, cd, cl, steps, elapsed, backend) plus counts of converged, not_converged, indeterminate, failed_checks and missing rows.
- Explicit `workstation` scheduling profile (`--profile workstation`, `VORTEX_PROFILE`, `vortex.toml profile`, job budget `profile`): duty 1.0, 100 ms default batch target unless explicitly set, all physical CPU cores when `max_threads` is 0, no low-power adapter. Default remains `polite`; profiles change scheduling only and are recorded in plan hash, budget summary, plan next commands and capabilities. Invalid profiles are rejected as invalid budget or args.
- `study grid <job> [--ratio F] [--steps N] [--out-root DIR] [budget flags] --json`: generates deterministic three-level grid study (coarse is the input grid, medium/fine scale each axis by ceil(grid * ratio), ratio in [1.1, 3.0], default 1.5), writes `<study>/coarse.json`, `medium.json`, `fine.json` and `sweep.json`, refuses an existing study directory, and returns the exact `sweep --plan` next command plus the `study gci` template. End-to-end test covers generation, sweep approval, execution and GCI.
- Gmsh MSH v2 ASCII and SU2 mesh intake in `vortex-geom`: linear triangles (2D) and tetrahedra (3D), tetrahedron orientation repair counting, single-face boundary extraction, closed/outward boundary quality metrics, volume, nodes/elements; binary or unsupported formats are refused.
- `geometry check` accepts `.stl`, `.msh` and `.su2`, reporting dimension, nodes, elements, triangles/tetrahedra, volume, orientation fixes and topology; unknown extensions return `unsupported_mesh_format`.
- `study gci <coarse> <medium> <fine> [--metric cd|cl|residual|max_speed] --json`: grid convergence index over three completed runs (effective mesh ratio, observed order, Richardson extrapolation, fine-grid GCI with safety factor 1.25); reports monotonic, oscillatory or indeterminate without inventing a GCI; refuses mixed cases, wrong order and unsupported or non-finite metrics with registered diagnostics.
- New `vortex-geom` crate: welded-vertex triangle topology analysis (closed manifold edges, orientation consistency, degenerate triangles, duplicate faces, connected bodies, signed volume, surface area, bounds, minimum edge length).
- `geometry check <mesh.stl> [--cell-size F]` now reports watertight, outward, edge defect counts, bodies, volume, area, min feature length and min feature cells with warnings; `--cell-size` flags meshes whose smallest feature is under two cells.
- STL validation is fail-closed on watertightness and orientation: `mesh_not_watertight` and `mesh_inverted_orientation` are registered diagnostics; shipped `cad/sphere_d025.stl` validates as closed and outward (1524 triangles, volume 0.008121).
- Result documents add a derived `confidence` block (verdict, limiting checks, unresolved warnings, grid convergence `not_assessed`, benchmark status `not_assessed`, envelope status, model limits, recorded overrides); `show`, `show --detail checks`, and `report` include it in a new Confidence section.
- Tests: 7 mesh topology tests, cube/open-mesh CLI and validation tests, confidence assertions in v2 contract and report tests; 70 diagnostics registered.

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
