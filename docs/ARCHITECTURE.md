# Architecture

vortex-cfd is a five-crate Cargo workspace plus a headless CLI and an agent-facing contract.

```text
crates/vortex-ir -> CaseDocument, Grid, geometry, BCs, field snapshots, SolverTelemetry, resource estimator
crates/vortex-geom -> triangle mesh topology: watertight/manifold/orientation checks, bounds, volume, area, feature size
crates/vortex-lbm -> D2Q9/D3Q19 LBM (wgpu GPU + rayon CPU), MRT, Smagorinsky LES, thermal, budget/pacing, GPU lock, adapter probe
crates/vortex-compressible -> 3D compressible FVM Euler solver (HLLC/MUSCL)
crates/vortex-cli -> commands, schemas, approval, verification, diagnostics, provenance, benchmarks, history plots
```

## Data flow

```text
job.json or case.json
  -> load and validate (no allocation)
  -> resolve budget (defaults, vortex.toml, VORTEX_* env, job budget, CLI flags)
  -> resource estimate and memory admission
  -> envelope check
  -> plan hash = sha256(resolved case, analysis, steps, timing, output path, budget, envelope override)
  -> engineer approves plan hash
  -> run: GPU lock if needed, solver loop, history every 250 steps, clean stop
  -> verification verdict, conventions, deliverables, diagnostics, plots, provenance
  -> runs/<run_id>/{job.json,result.json,manifest.json,history.jsonl,logs,plots,snapshots}
```

## Key decisions

- Pacing batches GPU passes by measured per-pass time toward 30 ms and sleeps the duty gap; it inserts idle time only, so numerical results are independent of duty.
- CPU work is capped to a quarter of the logical cores (1 to 4 threads) and the process-wide rayon pool is capped the same way unless configured.
- Memory admission uses per-backend peak estimates with fixed driver overhead and refuses before allocating, naming the largest grid that fits.
- The 2D GPU parity gate is enabled for lid cavities; channel flow stays on CPU because the WGSL channel outlet does not match the CPU formulation.
- Known trust blockers are gated rather than hidden: channel mass drift is fixed and regression-tested; declared envelope and backend declines are surfaced in plan, result and status.
- The CLI has no daemon. A per-user advisory lock serializes GPU jobs; `--wait` queues. Resume from snapshot is explicitly unsupported.

## Boundaries

Case studies, CAD assets, the report website and historical v2/C++ material live in the sibling studies repository. This workspace contains only solver code, its schemas, benchmark subset, examples, and product documentation.
