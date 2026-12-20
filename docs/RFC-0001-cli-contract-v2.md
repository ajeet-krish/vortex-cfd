# RFC 0001: CLI and skill contract v2

Status: accepted, implementation in progress (fix-first Slice 1 shipped in
10452b3). Breaking changes are allowed; no external consumers depend on the
v1 surface. Target: schema_version 2, same single binary, no daemon, no MCP.

## Goals

- Fewer calls per task: question to trusted verdict in 3 to 4 calls.
- Every command is compact JSON by default when stdout is not a TTY.
- Every error carries a stable code, a field or path, a hint, and literal
  `next` commands with an explanation.
- One run query (`show`) with detail levels replaces `status`, `verify`,
  `result` and `benchmark` for normal use.
- Approval covers the whole resolved plan, including destructive and
  performance flags, and repeated approved work is deterministic.
- One preflight command (`check`) replaces `inspect` plus `validate`.
- A deterministic `report` command turns a run into a client-facing document.
- The skill stays one screen with generated references.

## Command surface

| v2 command | Replaces | Notes |
| :--- | :--- | :--- |
| `capabilities` | `capabilities` | schema_version 2, new command list, limits, aliases |
| `doctor` | `info` | host, adapters, resolved budget and config sources |
| `check <input>` | `inspect`, `validate` | counts, ranges, validation errors with fixes, resolved summary; no allocation |
| `plan <input>` | `plan` | approval card: verdict, solver, adapter policy, memory, runtime estimate if known, resolved assumptions, warnings, outputs, plan hash, next |
| `run <input> --approve <hash>` | `run` | idempotent default run id, compact complete result, next actions |
| `show <run>` | `status`, `verify`, `result`, `benchmark` | default compact; `--detail checks|full|history|artifacts`; artifact and field projections |
| `sweep <sweep.json>` | `batch` | deterministic id, `--plan` for preapproval, per-point verdicts, continue on failure |
| `report <run>` | new | deterministic Markdown report from a finished run |
| `geometry check <mesh>` | new | STL intake report: bytes, triangles, bounds, parse validity |
| `bench` | new | small CPU solver throughput check with steps/s and peak memory |
| `help <command> --json` | new | machine-readable flags, examples, output fields |
| `resume <run>` | new | placeholder refusal with registered `resume_unsupported` code |
| `clean` | `clean` | dry run by default, live PID protection |
| `new <preset> <out.json>` | `init-case` | authoring helper |

Deprecated aliases remain in the parser for one release and are listed under
`deprecated_commands` in capabilities: `info`, `inspect`, `validate` (input),
`status`, `verify`, `result`, `benchmark`, `batch`, `init-case`. Legacy
experimental commands (`thermal`, `steady`, `cht`, `vv-3d`, `sod-tube`) are
removed from the public surface; the library entry points remain.

## Schemas

- Job and case documents stay schema_version 1; case schema is
  `schema/case-v1.schema.json`.
- Control payloads carry `schema_version: 2`.
- Result document adds top-level `schema_version` and stays JSON-compatible
  with existing readers; new fields are additive where possible.

## Payload conventions

- JSON is the default for control commands when stdout is not a TTY; `--json`
  remains accepted. Human text remains for TTY use.
- Errors use `{"error":{"code","message","field","hint","exit_code","next":[{"cmd","why"}]}}`.
  Exit codes stay 0 to 5.
- Success payloads keep only fields that carry information; do not add a
  uniform envelope of null fields.
- `plan` includes `assumptions` (units, effective inlet velocity, tau or CFL,
  LES state, geometry resolution, boundary mapping), `outputs`, `warnings`
  with codes, and `next`.
- `run` compact output includes execution status, verification verdict, check
  counts, first failed check, primary metrics, diagnostic codes, artifact
  names and next actions, so `show` is optional after a run.
- `show` default is bounded; `--detail checks` returns all checks and
  diagnostics evidence; `--detail full` prints the full result document;
  `--detail history` returns recent history rows; `--detail artifacts` lists
  artifacts with sizes.
- `report` always writes `<run>/report.md`, copies it to `--out FILE` when
  given, and prints a bounded JSON summary; deterministic from the run
  directory alone, non-blocking.
- `sweep` expands a manifest, keeps deterministic per-point output directories,
  prints all hashes with `--plan`, and compares verdicts in its summary.
- `run` with no `--out` uses deterministic id `<case_token>-<plan_hash_first12>`
  and returns the existing terminal result with `reused: true` when the same
  plan is approved again; a live output returns `output_busy`; a different
  plan requires `--force`.

## Token budgets for reference tasks

| Task | Calls | Stdout bytes |
| :--- | ---: | ---: |
| RT-A run example | 2 | 4500 |
| RT-B authoring check | 1 | 1500 |
| RT-C sweep | 2 | 8000 |
| RT-D diagnose failure (checks detail) | 3 | 6500 |
| RT-E resume (placeholder refuses in 1 call) | 1 | 2000 |
| RT-F report | 1 | 2000 |

## Skill and drift tests

- `skills/vortex-cfd/SKILL.md` uses only v2 commands, includes `--approve` in
  the run recipe, and points to `vortex help <cmd> --json` before guessing.
- `scripts/check_contract_drift.py` checks capabilities against parser
  commands including deprecated aliases, skill commands, schema fields, file
  references, and shipped examples.
- Output cap tests keep every control payload under 2048 bytes.

## Migration notes

- Existing run directories stay readable by `show`.
- `result.json` remains readable; new fields are additive. `ResultDocument`
  now carries a top-level `schema_version` of 2; legacy docs serialize with
  the default.
- Scripts using deprecated aliases continue to work for this release; new
  documentation and skills use v2 names only.

## Implementation status (2026-12-19)

Implemented in the contract v2 slice:

- capabilities schema_version 2 with canonical commands and deprecated list;
  parser commands and `deprecated_commands` are checked against capabilities
  by `scripts/check_contract_drift.py`.
- doctor, check, show (compact, checks, full, history, artifacts), report,
  sweep alias, geometry check, bench, help `<command> --json`, and the resume
  refusal (`resume_unsupported`).
- Plan report schema_version 2 with resolved assumptions, warnings, and a
  literal `next` run command that hashes correctly; errors with a
  backtick-quoted command in the hint carry `error.next[0].cmd`.
- Run summary schema_version 2 with check counts, first failed check,
  diagnostic codes, artifacts and next commands; deterministic default run id
  and idempotent reuse (`reused: true`).
- Removed the legacy run-id generator; control output remains under 2 KB.
- 20-fixture validation corpus and v2 contract tests pass; CI green.

Deferred from this RFC to later slices:

- `show` artifact-by-name and field statistics projections (currently
  `--detail artifacts` lists every artifact with sizes).
- Sweep compare table; grid study generation and GCI analysis shipped in Phase 1 slices B and D.
- Full structured `next` derivation for every error code (currently derived
  from the hint when it contains a quoted vortex command).
- Removing deprecated aliases after the one-release transition.
- Body-fitted mesh import and RANS/WMLES work remain Phase 1 roadmap items.
