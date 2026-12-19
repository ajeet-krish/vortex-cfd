---
name: vortex-cfd
description: Run vortex-cfd CFD simulations safely from an agent via the vortex CLI. Use when asked to run, plan, check, sweep, or read results of a CFD case, especially on a laptop where GPU and RAM must stay bounded.
---

# vortex-cfd CLI for agents

One input (`job.json`), compact JSON on stdout when not a TTY (or with
`--json`), artifacts in `runs/<run_id>/`, stable exit codes 0 to 5.
Do not read solver source or long docs for facts the CLI can answer.

## Discovery

```bash
vortex capabilities --json        # commands, schemas, exit codes, limits
vortex doctor --json              # RAM, CPU, GPU adapter, resolved budget
vortex help <command> --json      # flags, examples, output fields
```

Call `vortex help <command> --json` before guessing a flag.

## Standard flow

```bash
vortex check job.json --json       # valid, errors with hints, grid, next command
vortex plan job.json --json        # verdict, plan_hash, assumptions, next command
vortex run job.json --approve <plan_hash> --json   # run only with this exact approval
vortex show <run_id|path> --json   # compact phase, verdict, checks, diagnostics, eta
```

`run` returns everything needed to judge the result: execution outcome,
verification verdict, check counts, first failed check, metrics, diagnostic
codes, artifacts and next commands. `show` is optional after `run`.
Use `--detail checks|full|history|artifacts` only when needed.

Minimal job:

```json
{
  "schema_version": "1",
  "id": "my_job",
  "case": "cases/3d_sphere_re100.json",
  "steps": 500,
  "budget": {"backend": "auto", "gpu_duty": 0.6}
}
```

## Recipes

- Run an example: `check` -> `plan` -> `run --approve <hash>` -> read JSON.
- Need a report: `vortex report <run> --json` writes `<run>/report.md`.
- Overwrite an existing run: plan with `--force`; the flag is in the hash.
- Review or rerun a run: `show <run> --json` (add `--detail checks` for all
  checks and diagnostics evidence).
- Sweep or batch several jobs: write `batch.json`, run
  `vortex sweep batch.json --plan --json` to print each job's `plan_hash` and
  output directory, add them to `approvals`, rerun the same command without
  `--plan` and with the same `--out-root` and `--force`.
- Author a case from a preset: `vortex new cavity my_case.json`.
- Check a mesh before using it: `vortex geometry check mesh.stl --json`.
- Clean old runs: `vortex clean --keep 10 --json` (dry run), then `--yes`.
- Resume is not supported: `vortex resume <run> --json` refuses explicitly.

Never compose many flags for a run: put job settings in `job.json`, then add
only flags that must change for this approval.

## Recovery rules

- Exit 0: read `verification_verdict`; trust it only when checks pass (`next`
  names the follow-up when it does not converge).
- Exit 2: bad input, `output_exists`, unsupported option or geometry. Read
  `error.code`, `error.field`, `error.hint`, `error.next`, fix, and rerun
  `check` or `plan`.
- Exit 3: `diverged`. Reduce steps or resolution; partial snapshot is kept.
- Exit 4: `over_budget` (use `suggested_grid` or `--max-mem`), `gpu_busy`
  (add `--wait`), `output_busy` (choose a new `--out`), `approval_required`
  or `approval_mismatch` (run `plan` again and approve the new hash).
- Exit 5: `cancelled` (timeout or signal). Partial snapshot and `result.json`
  are written.

Speed vs politeness: default duty 0.60 keeps the GPU idle 40 percent of wall
time; use `--unthrottled` only when the user accepts the machine getting
hot or busy. Snapshots are byte-identical either way.
