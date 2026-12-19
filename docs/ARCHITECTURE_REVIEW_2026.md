# vortex-cfd architecture review and long-term roadmap

Date: 2026-12-19
Status: review and roadmap. No code changes in this document's task.
Inputs: owner interview, three specialist reviews (planner, tech lead, product
manager), direct code inspection, CLI measurements on this workstation, and
external research on agent tooling, V&V, turbulence, meshing, and checkpointing.

## 1. Executive summary

vortex-cfd has the most valuable asset in this category: a real agent contract
instead of a solver with a command line bolted on. Bounded JSON stdout,
plan-before-compute, an approval hash, stable exit codes, verification verdicts
separate from execution, a diagnostics registry, and politeness budgets are not
common in CFD. As a solo MIT project it is unusually disciplined.

The review found three things that change the priority order.

1. **Several promises are stronger than the implementation, and some defects are
   silent.** Batch and sweep preapproval cannot work as designed because the
   batch id (time plus PID) enters the hashed output path, so a prewritten
   approvals list never matches. The approval hash omits `--force`, so a fresh
   directory approval can be reused to overwrite an existing run. CPU 2D thermal
   residual never updates its previous field, so convergence is unreachable. 3D
   CPU thermal runs the whole simulation and then fails when the temperature is
   written. The CPU 3D backend silently ignores options the GPU applies. Most
   case boundary conditions are not connected to the solvers. Unsupported
   geometry formats fall through a catch-all arm without error. These are the
   worst class of failure for an agent: a confident wrong answer.
2. **Token cost is dominated by call count and contract drift, not payload
   size.** Default outputs are already small: a full measured loop is about
   4.1 KB of stdout (roughly 1k tokens), and the skill is about 570 tokens.
   Agent turn overhead, retries, and reading long docs dominate. The current
   skill omits `--approve` and fails on first use; `capabilities` contradicts
   validation and schemas; `status` and `verify` are the same payload; docs
   reference files that do not exist. The route to lower token use is fewer
   calls per task, zero retries, and machine-readable truth.
3. **Solver performance is limited by host work and resource policy before it
   is limited by the GPU language.** The GPU 3D solver does a full macro
   readback plus surface extraction inside the step path; CPU 3D allocates two
   full-size buffers per step and scatters serially; the 2D GPU kernel uses an
   array-of-structures layout; shader caching is off; and the polite defaults
   select a low-power adapter and a quarter of cores. For industrial use on a
   16 GB laptop, the right model is a polite default plus an explicit
   workstation profile, not abandoning politeness.

The product opportunity is real: the most trustworthy, cheapest-to-drive local
CFD tool for engineers working through coding agents. Reaching it on one
workstation, one maintainer, and MIT licensing requires fixing trust before
adding physics, redesigning the CLI around fewer and stronger commands, making
validation and uncertainty first-class, and treating body-fitted meshing and a
data-gated turbulence route as the industrial foundation.

The ten actions that matter most in the next 90 days are in section 8.1. The
highest payoff sequence is: restore CI, fix the silent correctness and approval
defects, ship contract v2 and a rewritten skill with an agent evaluation
harness, publish a case schema and a diagnostics quality pass, start the V&V
matrix, instrument the solver for throughput and audit metrics, start the
geometry and body-fitted mesh foundation, and add checkpoint and a report
command.

## 2. Owner decisions from the interview

| Topic | Decision |
| :--- | :--- |
| Goal | Maximize solver performance, validity, and result quality while minimizing agent token use; industrial capacity on one workstation; lean engineering practice using agents heavily |
| Deliverable | Written review plus long-term roadmap in `docs/`; no code changes yet |
| Deployment | Single workstation |
| Workstation class | 16 GB Apple Silicon laptop (reference machine: M5, 10 cores, Metal) |
| Platform | Apple Silicon first; Linux and NVIDIA deferred until demand, keeping the code portable and claims honest |
| Application priority | External aerodynamics, then internal flow and heat, turbomachinery, acoustics, electronics and CHT, compressible flows |
| Validity bar | Engineering-grade trust (no formal certification) |
| Physics scope | Harden current physics, turbulence at high Reynolds numbers, geometry and meshing, more physics, resume and checkpoint |
| Meshing | Body-fitted mesh early, with the substantial effort accepted; external mesher dependency accepted (Gmsh 4.15.2 available locally, invoked as an external executable, never linked) |
| Turbulence route | Body-fitted RANS primary (k-omega SST default, Spalart-Allmaras option); LBM wall-modeled LES focused secondary track for transient, acoustics, and moving geometries; the data gate sets envelope and fallback rather than the lead |
| Agent interface | CLI plus skill only; no MCP server, no Python SDK, no HTTP service; strongest possible CFD CLI |
| Agent hosts | Claude Code, Codex CLI, OpenCode, generic shell agents; initial evaluation harness uses scripted budgets plus OpenCode, with Claude Code and Codex added when installed |
| Reporting | Add a deterministic `report` command as a first-class output |
| CI | Restore GitHub Actions; pushing to origin for this repository is allowed |
| First implementation slice | Fix-first on the current contract (approval and correctness defects, CI, diagnostics, case schema, tests), then contract v2 and skill rewrite |
| Reference tasks | Fresh minimal wing polar and duct loss cases authored in this repository; no dependency on the sibling studies repository |
| Change appetite | Open to redesign; breaking the CLI contract is allowed; no external consumers to preserve |
| Business | Solo open source, MIT |
| Horizon | Long-term vision |
| Success outcomes | Real industrial cases, trustworthy results, adoption and maintainability, cheaper agent runs |

## 3. Current state and measured evidence

### 3.1 Architecture snapshot

Four crates, one headless binary, no daemon:

```text
vortex-ir            CaseDocument, geometry, boundary types, field snapshots, resource estimate
vortex-lbm           D2Q9 and D3Q19 LBM, CPU and wgpu, MRT, Smagorinsky, thermal, steady, CHT, pacing, lock
vortex-compressible  3D Euler FVM, HLLC/MUSCL
vortex-cli           parse, validate, plan, approval, run, status, verify, result, benchmark, batch, clean
```

The data flow is documented in `docs/ARCHITECTURE.md:14-25`: load and validate,
resolve budget, estimate memory, check envelope, hash a resolved plan, require
approval, run, verify, write artifacts, emit a bounded summary. The artefact
layout in `runs/<run_id>/` and the provenance fields are a sound base.

Current size: about 19,100 lines of Rust in crates (about 6,900 in the CLI),
58 tests across five test binaries, no CI workflow in the tree.

### 3.2 Measured agent contract

Measured on this machine with the release binary. Token estimates are
characters divided by four.

| Command | Exit | Stdout bytes | Approx tokens | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `capabilities --json` | 0 | 1479 | 370 | Lists 13 commands; parser accepts 18 |
| `info --json` | 0 | 454 | 114 | Host, adapter, defaults |
| `inspect job` | 0 | 353 | 88 | Counts and names only |
| `validate job` | 0 | 41 | 10 | Valid case |
| `plan job` | 0 | 1117 | 279 | No time estimate, adapter, or resolved assumptions |
| `run` (2D cavity, 500 steps) | 0 | 696 | 174 | Verdict `not_converged`, residual 2.4e-3 |
| `status` | 0 | 712 | 178 | Identical to `verify` except `query` |
| `verify` | 0 | 712 | 178 | Duplicate of `status` |
| `result` | 0 | 444 | 111 | No checks, diagnostics, or next actions |
| `benchmark` | 0 | 125 | 31 | `found:false` for a non-matrix case; always exit 0 |
| Skill (`SKILL.md`) | n/a | 2279 | 570 | Standard flow omits `--approve` |
| `docs/AGENT_USAGE.md` | n/a | 10963 | 2740 | More than the full compact loop |
| `docs/REQUIREMENTS_AGENT_FORWARD.md` | n/a | 11383 | 2845 | Requirement history |
| `docs/HARDWARE_BUDGET.md` | n/a | 7921 | 1980 | Budget and measurements |

Observed agent loop costs:

- Minimum correct loop from a question to a trusted verdict is `plan`, `run`,
  then a read of the result: 3 calls and about 2.3 KB of stdout. Adding
  discovery, inspect, validate, status, and benchmark gives 8 to 9 calls, as
  the current skill and docs imply.
- The documented skill flow fails once: `skills/vortex-cfd/SKILL.md:26` shows
  `vortex run job.json --json` without `--approve`. Measured result is exit 4
  `approval_required` with a useful hint, so the agent recovers on the next
  call, but it pays an extra turn.
- `status` and `verify` were byte-identical except for the `query` field in the
  measured run, so calling both is pure waste.
- Reading one long doc costs more tokens than the entire compact loop.

### 3.3 Measured solver baseline

Measured run on this machine (release build, default polite budget, CPU, 2
threads):

| Case | Grid | Steps | Backend | Time | Steps/s | Residual | Verdict |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :--- |
| 2D cavity Re=100 | 64x64 | 500 | CPU-LBM | 35 ms | 14,286 | 2.44e-3 | not_converged |

That is about 58.5 million cell updates per second on two threads for a small
cache-friendly grid. Published M5 numbers in `docs/HARDWARE_BUDGET.md:71-87`
for 3D cases are about 118 to 126 MLUPS unthrottled and about 70 to 80 MLUPS at
the default duty of 0.60. These numbers predate the current two-thread default
and need to be regenerated with a proper benchmark command.

### 3.4 Test and CI state

- `cargo test --workspace` passed in this session: 58 tests (11 CLI unit, 6
  control-output integration, 3 compressible, 16 IR, 22 LBM).
- No workflow file exists under `.github/workflows`, although `README.md:3`
  links a CI badge and `AGENTS.md` says the diagnostics registry check fails in
  CI. The last commit removed the workflows.
- There are no fixtures for the 20-case validation corpus named in the
  requirements, no tests for batch approvals, force checks on short runs, 3D
  CPU and GPU parity, CPU thermal residual, geometry failure disclosure,
  checkpointing, compressible grid convergence, steady, or CHT.

## 4. Strengths to protect

1. **One reviewable input.** Job wraps a case path or inline case; unknown keys
   are rejected with the field named (`crates/vortex-cli/src/job.rs:19-135`).
2. **Stateless approval gate.** The plan hash binds the resolved case, analysis,
   steps, averaging start, timeout, output path, budget, backend, and envelope
   override (`crates/vortex-cli/src/checks.rs:806-857`). This is a strong
   pattern for shell agents, and it survives fresh sessions.
3. **Bounded control plane.** Control stdout is capped at 2 KB and tested
   (`crates/vortex-cli/tests/control_output.rs:34-41`), in a category where most
   tools dump logs to stdout.
4. **Stable exit taxonomy and structured errors.** 0 ok, 1 error, 2 invalid
   input, 3 diverged, 4 refused, 5 cancelled; errors carry code, message, field,
   hint, and exit code (`crates/vortex-cli/src/contract.rs:11-23`, `162-177`).
5. **Verification is separate from execution.** Result separates
   `execution_outcome` from `verification.verdict`, with per-check value,
   threshold, pass or fail, criterion text, and recorded tolerance overrides
   (`crates/vortex-cli/src/checks.rs:195-535`).
6. **Envelope and backend disclosure.** Mach envelopes are declared and enforced
   (`crates/vortex-cli/src/checks.rs:51-104`), and backend declines surface as
   diagnostics.
7. **Admission before allocation.** Memory is checked before solver buffers or
   adapter requests and refuses with the largest fitting grid
   (`crates/vortex-cli/src/runner.rs:145-186`, `1168-1169`).
8. **Politeness and determinism mechanics.** Pacing inserts idle time only, so
   duty cycle does not change results (`crates/vortex-lbm/src/budget.rs:366-473`);
   the GPU lock is advisory and records a holder PID
   (`crates/vortex-lbm/src/lock.rs:55-167`).
9. **Clean stop and provenance.** Signals and timeout set a cancel flag, write
   partial artifacts and a cancelled result, and record case hash, job hash,
   approval, CLI version, source revision, budget, and envelope.
10. **Diagnostics registry and tests.** Codes are registered in
    `schema/diagnostics-v1.json` and checked by
    `scripts/check_diagnostics_registry.py`.
11. **A concise skill already exists.** `skills/vortex-cfd/SKILL.md` is 63 lines,
    close to the right shape for progressive disclosure.
12. **Clear documentation of intent.** `docs/REQUIREMENTS_AGENT_FORWARD.md` is an
    unusually good requirements document, including explicit non-goals.

## 5. Weaknesses and gaps

Severity scale: Critical (silent wrong result, broken approval, or guaranteed
agent failure), High (trust or token cost damage in normal use), Medium
(friction, scale, or maintainability). In this section, bare filenames such as
`checks.rs` refer to `crates/<crate>/src/<file>`; the crate follows from the
module name and the first mention in each table.

### 5.1 Critical correctness and trust defects

These were verified by reading the code and, where possible, by running the
binary. They should be fixed before any new physics.

| # | Severity | Defect | Evidence | Consequence |
| ---: | :--- | :--- | :--- | :--- |
| 1 | Critical | Batch and sweep preapproval cannot work as designed | Batch id includes time and PID (`crates/vortex-cli/src/main.rs:1605-1607`); output path includes the batch id (`1643-1667`); output path is in the plan hash (`crates/vortex-cli/src/checks.rs:813`) | Any prewritten `approvals` list never matches. Measured: `vortex batch examples/batch_demo.json --json` skipped 1 of 1 and exited 4. Sweeps are the core industrial workflow |
| 2 | Critical | Approval hash omits `--force` | `PlanSpec` has no force field (`checks.rs:806-822`); `prepare_output_dir` applies force (`runner.rs:1241`); docs claim destructive flags are part of the approved plan (`docs/AGENT_USAGE.md:93-95`) | A fresh-directory approval can be reused with force to overwrite an existing run |
| 3 | Critical | CPU 2D thermal residual never converges | `prev_speed` is read (`crates/vortex-lbm/src/thermal.rs:265`) but never updated in the CPU step (compare GPU update at `thermal.rs:960`) | Any nonzero flow reports residual near 1.0 forever and can never show `converged` |
| 4 | Critical | 3D CPU thermal fails after compute | Temperature snapshot returns `None` for CPU (`crates/vortex-lbm/src/lib.rs:89-94`); runner errors on write (`crates/vortex-cli/src/runner.rs:784-787`) | Full simulation is spent, then the run fails without a completed result |
| 5 | Critical | Parity is asserted, not proven | `gpu_parity_verified()` returns `true` and cites a channel parity test that does not exist (`crates/vortex-lbm/src/gpu_solver.rs:50-55`); only one cavity parity test exists (`crates/vortex-lbm/src/lib.rs:352`); no 3D parity tests; 2D channel is actually declined (`gpu_solver.rs:68-75`) | Backend fallback can change physics without proof; documented claim contradicts tests |
| 6 | Critical | CPU 3D ignores options the GPU applies | CPU 3D uses `free_slip_sides` only (`crates/vortex-lbm/src/cpu_solver_3d.rs:144-156`); `trt`, `quarter_symmetry`, `open_sides` are configured (`crates/vortex-lbm/src/config3d.rs:31-38`, `353-366`) but unused on CPU | GPU decline falls back to CPU with different boundary and collision behavior and no disclosure |
| 7 | Critical | Case boundary conditions are largely disconnected | Boundary list is used only to detect a moving wall (`crates/vortex-lbm/src/config.rs:30-40`, `config3d.rs:119-128`); inlet velocity, pressure value, heat flux, symmetry, and patches are not mapped; compressible solver ignores case boundaries | A user's declared BCs can silently differ from what runs; fatal for industrial trust |
| 8 | Critical | Unsupported geometry is silently ignored | 3D ingestion handles STL and drops other mesh formats and kinds through `_ => {}` (`config3d.rs:198-287`); STEP parser extracts Cartesian points and a convex hull, not a CAD kernel (`crates/vortex-ir/src/cad_import.rs:356-400`); 2D ignores mesh files (`config.rs:50-113`) | Wrong or empty geometry produces plausible wrong forces instead of a validation error |
| 9 | Critical | Memory admission undercounts peak; peak RSS is not a peak | Estimator excludes time-average accumulators, surface samples, JSON and VTK (`crates/vortex-ir/src/grid.rs:295-378`; accumulators at `crates/vortex-cli/src/runner.rs:681-722`); `peak_rss_bytes` reads current RSS after the solver returns (`runner.rs:1451`; `crates/vortex-cli/src/resources.rs:82-95`) | A job can pass admission and then exceed cap; reported memory cannot be trusted for budgeting |
| 10 | Critical | Thermal configuration errors are swallowed | `.ok()` on `ThermalConfig3D::from_case` (`config3d.rs:334-338`) | Thermal physics is silently removed and discovered only when output is requested |
| 11 | High | Residual is not a consistent PDE residual | Residual is change in speed between samples with different norms and cadences per backend (`checks.rs:202-218`; `cpu_solver.rs:111-113`, `323-327`; `cpu_solver_3d.rs:124-137`; `gpu_solver_3d.rs:668-690`; `vortex-compressible/src/solver.rs:292-319`), all compared to the same 1e-3 default | Convergence verdicts are not comparable across solvers or with other tools |
| 12 | High | Force sampling is too sparse for short runs | History is written every 250 steps (`runner.rs:386`, `470`, `603`); the force window needs at least 4 samples (`checks.rs:257-330`) | A 500-step force case has only two samples and fails the check, producing an ambiguous verdict for a steady result |
| 13 | High | Force definitions are mixed and incomplete | 3D surface extractor integrates pressure only, no viscous or momentum-exchange term (`crates/vortex-lbm/src/surface3d.rs:75-86`); CPU 3D telemetry uses momentum exchange (`cpu_solver_3d.rs:422-471`); GPU 3D uses the surface extractor (`gpu_solver_3d.rs:692-706`); final history row overwritten with surface result (`runner.rs:828-831`) | Drag is not total drag; time series can change definition mid-run; no skin friction |
| 14 | High | Mass balance is weak; momentum balance is absent | Mass check is total fluid mass change (`checks.rs:237-255`); CPU thermal copies initial mass so the check is trivially true (`runner.rs:876-885`, `964-981`); open flows have a 10 percent tolerance and no boundary flux balance; requirements AC-18 promise momentum balance (`docs/REQUIREMENTS_AGENT_FORWARD.md:42`, `128`) | A key trust claim is not implemented; conservation failures could hide |
| 15 | High | Compressible solver is inviscid Euler only | No viscous flux, no turbulence, no wall heat transfer, two BC variants (`vortex-compressible/src/solver.rs:14-18`, `54-136`); density and pressure clamped at `1e-5` (`solver.rs:132`; `hllc.rs:71-86`); validation is two checks (`vortex-compressible/src/lib.rs:29-100`) | Cannot model skin friction, heating, or real high-Re compressible flow; clamps can hide negative states |
| 16 | High | Turbulence is implicit and unvalidated at scale | Smagorinsky turns on when tau drops below 0.55 (`config.rs:144-146`, `config3d.rs:324-332`); inlet speed clamped to 0.005 to 0.12 and tau floored (`config.rs:137`, `145`; `config3d.rs:325-332`); no wall model, y-plus, or model choice; no grid refinement or AMR; uniform voxel grid with 4096 per-axis limit (`job.rs:444-454`) | Requested Reynolds number can silently become a lower effective Reynolds number; industrial boundary layers cannot be resolved |
| 17 | High | `capabilities` contradicts validation and schema | `capabilities` lists `compressible` as an analysis (`main.rs:1407-1414`), validation rejects it (`job.rs:384-391`), job schema allows only `lbm` and `thermal` (`schema/job-v1.schema.json:36-43`); compressible is selected by case backend (`runner.rs:53-60`). Measured: `inspect` and `plan` report `"analysis":"lbm"` for the compressible sphere case while the envelope reports `compressible` | An agent following discovery cannot set up a compressible case and gets a misleading label |
| 18 | High | Geometry unit and boundary validation is incomplete | Validation is schema-level only (`job.rs:371-539`); no STL parseability, watertightness, boundary target, thermal config, all-solid domain, or resolution adequacy checks; interface claims SI while LBM uses lattice velocity clamped silently (`checks.rs:648-657`) | Failures surface late or as plausible wrong results |

### 5.2 Agent contract and token efficiency gaps

| # | Severity | Gap | Evidence |
| ---: | :--- | :--- | :--- |
| 1 | High | Skill shows a run flow without approval | `skills/vortex-cfd/SKILL.md:26`; measured exit 4 `approval_required` |
| 2 | High | `capabilities` omits 5 of 18 dispatched commands: `thermal`, `steady`, `cht`, `vv-3d`, `sod-tube` | `main.rs:1398-1404` versus parser at `main.rs:640-870`; help lists them at `main.rs:252-263` |
| 3 | High | `status` and `verify` are the same payload; both omit exact next commands | `main.rs:2334-2439`; measured payloads identical except `query` |
| 4 | High | Live `status` always reports `steps_requested` as 0 and ETA as `unknown` even when history exists | `main.rs:2410`, `2435` |
| 5 | High | `run` stdout carries only a diagnostics count; `result` summary omits checks, diagnostics, actions, and next commands; the only other option is the 7.2 KB `result.json` | `runner.rs:1595-1624`; `contract.rs:405-448`; measured result.json 7243 bytes for a 500-step 2D run |
| 6 | High | `plan` does not state what will actually run: no wall-time estimate, adapter, backend-decline prediction, effective Re, tau, LES state, BC mapping, or geometry resolution | `main.rs:1107-1248`; measured plan output |
| 7 | High | Diagnostics are generic: 29 of 46 registry codes use the same "read the hint field, fix the input or flags, and retry" action; 29 messages say "see message"; 15 codes have no evidence fields | `schema/diagnostics-v1.json`; measured counts |
| 8 | High | `validate --json` with no input prints a Markdown table, not JSON | Measured: 285 bytes of pipe table despite `--json` |
| 9 | High | Legacy commands bypass the contract and write outside `runs/` defaults: `vv-3d`, `sod-tube`, `steady`, `cht` print human text; `vv-3d` reads a missing `cases/3d_ahmed_25deg.json` | `main.rs:1975-2182`, `2111-2114`, `2610-2620`; only 8 case files exist |
| 10 | High | `benchmark` exits 0 whether pass or fail, and does not distinguish advisory from gating | `main.rs:2498-2520` |
| 11 | Medium | No top-level `schema_version` in `result.json` | Measured result keys; version only inside provenance (`contract.rs:332-353`) |
| 12 | Medium | `examples/batch_demo.json` has no approvals and cannot run as shipped | Measured skipped 1 of 1 |
| 13 | Medium | No `case-v1` JSON schema; the agent must infer case fields from eight Re=100 fixtures | `schema/` contains only job, result, diagnostics, plot catalog |
| 14 | Medium | Budget resolution reads `./vortex.toml` relative to the current directory, so `plan` and `run` from different directories can hash differently | `crates/vortex-lbm/src/budget.rs:155-165`; source revision also shells out to git (`checks.rs:35-48`) |
| 15 | Medium | Plot catalog names `scripts/postprocess.py` and `scripts/postprocess_3d.py` that do not exist | `schema/plot-catalog-v1.json:19-37`; `scripts/` has only two files |
| 16 | Medium | Doc drift: CI badge targets a missing workflow; thread default stated as 2 and 9 threads; `AGENT_USAGE` and `HARDWARE_BUDGET` reference a missing wing case; CHANGELOG says v0.1.0 while Cargo says 3.0.0-alpha.1; REQUIREMENTS keeps MCP as optional P2 despite the CLI-only decision | `README.md:3`; `docs/HARDWARE_BUDGET.md:13`, `87`; `docs/AGENT_USAGE.md:75`; `docs/HARDWARE_BUDGET.md:146`; `CHANGELOG.md:3` versus `Cargo.toml:12`; `docs/REQUIREMENTS_AGENT_FORWARD.md:70`, `176` |
| 17 | Medium | Docs claim destructive flags are part of the approved plan; hash disagrees | `docs/AGENT_USAGE.md:93-95` versus `checks.rs:806-822` |
| 18 | Medium | No agent evaluation harness and no token or call regression tests beyond the 2 KB cap | `crates/vortex-cli/tests/control_output.rs` |
| 19 | Medium | No machine-readable `help <command>` or schema introspection; agents must read long docs for flags and shapes | `--help` is prose only |

### 5.3 Solver and runtime performance limitations

These are static observations from code. Bottleneck attribution requires the
instrumentation recommended in section 7.4 before optimization.

1. **Per-step host work in the 3D GPU solver.**
   `GpuLbmSolver3D::step` performs a full macro readback, a host loop over all
   cells, and for external flow without thermal a full `snapshot_3d` allocation
   plus `extract_surface_3d`
   (`crates/vortex-lbm/src/gpu_solver_3d.rs:645-706`). The runner also extracts
   the surface again in the averaging path (`runner.rs:681-722`). For large
   grids this serial host work can dominate GPU time.
2. **High data movement per cell.** D3Q19 reads and writes 19 planes per step
   plus solid, Bouzidi fraction, and a 16-byte macro vector; the macro vector is
   written every step even when telemetry is not needed
   (`crates/vortex-lbm/src/shaders/d3q19_reg.wgsl:137`, `180`, `356-365`).
3. **2D GPU layout is array-of-structures.** Nine contiguous floats per cell
   produce stride-36 neighbor reads
   (`crates/vortex-lbm/src/shaders/d2q9_mrt.wgsl:79`, `99`, `214-216`), unlike
   the D3Q19 plane layout.
4. **Separate thermal pass.** Thermal re-reads the macro buffer written every
   step by the flow pass (`gpu_solver_3d.rs:602-630`).
5. **Blocking batch completion and no timestamps.** Each batch ends with a
   blocking poll (`gpu_solver_3d.rs:632-633`), which is good for pacing and
   cancellation but limits throughput at full speed; no per-phase timings.
6. **Startup cost repeats every run.** Adapter request, device creation, WGSL
   compilation, and buffer construction happen per invocation, and the shader
   cache is disabled (`cache: None` at `gpu_solver.rs:259`,
   `gpu_solver_3d.rs:287`). For short cases this can be a large share of wall
   time.
7. **2D GPU uses default limits** and has no buffer limit check
   (`gpu_solver.rs:93-101`), while 3D checks adapter limits
   (`gpu_solver_3d.rs:88-100`).
8. **CPU 3D allocates two full-size buffers per step** (`macro_out` and a 19-wide
   AoS buffer) and scatters into SoA serially
   (`crates/vortex-lbm/src/cpu_solver_3d.rs:164-172`, `406-417`).
9. **CPU 2D does two extra serial full-domain passes per step** for force and
   divergence/residual (`cpu_solver.rs:251`, `259-277`, `498-523`).
10. **CPU thermal allocates a per-cell tuple vector every step** and scatters
    serially (`thermal.rs:307-450`).
11. **Compressible RHS allocates primitive arrays twice per step**, computes dt
    serially, and parallelizes over z slices only
    (`vortex-compressible/src/solver.rs:239-278`, `359`, `397-399`).
12. **Politeness defaults conflict with full-throughput use.** Duty 0.60,
    quarter of cores clamped to 1 to 4 threads, and low-power adapter selection
    when duty is below 1 (`budget.rs:22-29`, `132-135`, `475-485`). The right
    answer is an explicit workstation profile, not changing polite defaults.
13. **Admission is not atomic with the lock** (`runner.rs:1168-1169`, `1290`),
    and on Apple Silicon unified memory, GPU and CPU jobs share the same memory
    pool while the lock serializes only GPU jobs.
14. **Lock wait cannot time out or cancel.** `acquire_wait` loops without a
    cancel check (`lock.rs:128-152`), and the timeout thread starts only after
    the lock is acquired (`runner.rs:1290-1367`).
15. **Detached runs race and report early success.** The parent checks and
    releases the lock, spawns a child that reacquires it, and returns before the
    child's outcome (`runner.rs:1056-1128`, `1243-1258`).
16. **No throughput benchmark command, no profiling hooks, no regression
    thresholds.** `benchmark` compares physics metrics only and exits 0.

### 5.4 Physics, geometry, and industrial capability gaps

- **Turbulence:** implicit Smagorinsky only; no wall model, WALE/Vreman,
  dynamic model, y-plus, model selection, effective-Re disclosure, or boundary
  layer resolution. Validation at Re=100 only.
- **Validation:** three matrix rows (`benchmarks/matrix.json`), one with 35
  percent tolerance on sphere drag; no high-Re, thermal, compressible viscous,
  or geometry cases; no method of manufactured solutions; no grid convergence
  computation.
- **Geometry and meshing:** STL voxelization with ray parity and no watertight,
  normal, self-intersection, or thin-wall checks
  (`crates/vortex-lbm/src/voxelizer.rs:13-131`); STEP is a point convex hull;
  SVG/DXF are 2D; Bouzidi fractions exist only for 3D STL
  (`voxelizer.rs:234-425`); no body-fitted mesh, no block refinement, no AMR.
- **Thermal and CHT:** 2D thermal command plus 3D GPU-only passive scalar; the
  CHT solver is a separate config-driven path not connected to jobs, approvals,
  or verification (`vortex-lbm/src/cht.rs`, `main.rs:2610-2618`), and it
  duplicates linear algebra with `steady.rs`.
- **Steady and CHT are hidden capacity:** real solvers used in studies, but not
  reachable through `capabilities`, job, plan, or verification.
- **Compressible flows:** inviscid Euler only, two boundary variants, no
  turbulence or heating; listed last in application priority by the owner, so
  keep its envelope honest and extend later.
- **Resume and checkpoint:** explicitly unsupported
  (`docs/ARCHITECTURE.md:34`); only macro field snapshots are saved, not
  distribution functions, thermal state, or checksums
  (`crates/vortex-ir/src/field.rs:68-80`). Long runs cannot survive timeout or
  interruption.
- **Post-processing:** plot catalog points to missing scripts; no section,
  probe, or field-statistics command; full field arrays only as files.
- **Binary snapshots** have hand-written magic and field order but no schema,
  index order, units, dtype, endianness, or checksum sidecar
  (`main.rs:980-1043`); VTK is ASCII and only below 150k cells in 3D
  (`runner.rs:797-805`); surface JSON and VTK are written without size caps
  (`runner.rs:806-832`).

### 5.5 Platform, docs, and maintainability

- **No CI.** Tests, registry check, registry-drift, docs links, and output caps
  are not enforced on push. Restoring CI is the single cheapest reliability
  improvement.
- **Linux and NVIDIA are claims:** Linux is "best effort" in the requirements,
  and no NVIDIA measurement exists. The owner deferred this until demand; the
  code should stay portable, but no unmeasured performance claim should remain.
- **Monolithic files.** `crates/vortex-cli/src/main.rs` is about 2,900 lines
  (arguments, plan, batch, benchmark, VTK writing, legacy commands, tests);
  `runner.rs` is about 1,650 lines mixing orchestration with solver loops.
  `vortex-lbm` owns LBM, steady SIMPLE, CHT, the GPU lock, and resource
  estimation.
- **Duplicate linear algebra** in `steady.rs:205-360` and `cht.rs:369-645`.
- **Thread default contradiction** in docs must be settled from code: the
  default is a quarter of cores clamped to 1 to 4, which is 2 on a 10-core M5;
  the "9 threads" line is stale.
- **Documentation drift** listed in section 5.2.

## 6. External research: what current practice says

### 6.1 How coding agents use CLIs, skills, and tools

- **CLI wins for shell-capable coding agents.** Measured comparisons show MCP
  using roughly 2 to 7 times the tokens of a CLI for the same small task,
  driven by tool definitions sent every request and verbose default payloads.
  A shell tool definition is about 325 tokens, and models already know `bash`,
  `jq`, and JSON. CLI guidance is consistent across sources: non-interactive
  by default, JSON when not a TTY, stable exit codes mapped to failure classes,
  structured errors with code, hint, and literal next commands, dry-run on
  mutations, idempotent operations, `--schema` or machine-readable help, and
  stdout separated from diagnostics. These match the owner's CLI-only decision
  and the existing contract direction.
- **MCP remains justified for shell-less clients, per-user OAuth, typed tool
  schemas, persistent sessions, and centralized governance.** It is not
  justified here now; the decision to stay CLI plus skill is consistent with
  the evidence.
- **Tool output should be compact by default with an explicit detail knob.**
  Anthropic's tool-writing guide recommends meaningful, human-readable signals,
  configurable verbosity, pagination and filtering, truncation with guidance,
  and error messages that tell the agent how to recover. The measured pattern
  is that heavy defaults are paid on every call, while a well-chosen field or
  parameter cut payloads by an order of magnitude.
- **Progressive disclosure is the core skill design principle.** Level 1 is
  metadata (about 100 tokens), level 2 is `SKILL.md` (keep under 500 lines,
  ideally a few hundred tokens to a few kilobytes), level 3 is reference files
  loaded on demand. Ungated references are the biggest token sink. One 2026
  playbook recommends a compact `AGENTS.md` plus on-demand skills and targeted
  reads instead of monolithic instruction files.
- **Tool reliability and recovery dominate agent cost.** A production trace
  study of GitHub Copilot reports tool failures in about 9 percent of turns
  that trigger retry loops with growing context, amplifying compute by up to
  4 times. Coding agents need to recover, not be perfect. This raises the value
  of specific diagnostics, `next_commands`, and idempotent retry safety.
- **Evaluate tools with tasks and tokens, not opinions.** Anthropic's tool
  guide recommends running evaluations and collecting accuracy, tool calls,
  token consumption, runtime, and errors. Terminal-Bench is the public
  reference for CLI agent evaluation and reports both success and cost. The
  same idea works at project scale with six reference tasks.
- **Code execution and programmatic tool calling** cut intermediate-result
  tokens by large factors when agents write code against tools. For a local
  CLI whose artifacts are already on disk, the cheapest version is the CLI
  itself: write large data to disk, return summaries and paths. Code mode as a
  separate MCP surface is not needed.

### 6.2 How scientific and CFD agent tools are designed

- A CFD post-processing agent architecture separates intent (LLM), execution
  (deterministic domain tools), and explanation (LLM), grounded by an ontology
  of valid analysis chains. Tools return quantitative data, not renders, and
  the ontology's scoped retrieval raised interpretation accuracy from 0.41 to
  0.91.
- Foam-Agent exposes MCP only as a deployment surface and layers a skill for
  conventions. A single-agent harness with good tools matched or beat a
  multi-agent specialist system on FoamBench (96.4 versus 88.2), and a
  structured I/O and reviewer loop is what raised reliability.
- An MCP study for reservoir simulation evaluated four designs and found
  explicit typed API exposure and a deterministic finite-state workflow most
  reliable, with deterministic logic owning routing, validation, retries, and
  rollback while the LLM interprets and diagnoses. Deterministic orchestration
  had the lowest token use. This supports your existing "agent plans, solver
  decides" split, extended to more workflows.
- PyFluent-MCP best practices include reuse of sessions, discover, validate,
  execute, verify loops, targeted reads, and named-object tools instead of
  guessing state paths. Your approval and verification model already matches
  the safe half of this pattern; the missing half is machine-readable state
  and next actions.

Implications for vortex-cfd: keep deterministic control of validation,
approval, retries, and verification; make the CLI self-describing; make the
skill short and generated references; reduce command count per task; and test
with real reference tasks and budgets.

### 6.3 Verification, validation, and uncertainty

- ASME V&V 20 is the standard reference for CFD credibility: code verification
  and validation, numerical uncertainty from grid refinement with Richardson
  extrapolation and the Grid Convergence Index (GCI, safety factor 1.25 for
  three levels), and validation uncertainty combining numerical and input
  uncertainties. NASA's Turbulence Modeling Resource (TMR), ERCOFTAC, and
  public suites like cfd-vv-suite (51 built-in and 35 external cases, with
  NASA TMR, ERCOFTAC, JHTDB, CFDBench, MMS sources) provide reference cases
  and methodology.
- NASA's CFD Vision 2030 findings still name the same bottlenecks: turbulent
  separated flows, mesh generation and adaptivity, uncertainty management,
  and autonomous reliable simulation. Hybrid RANS-LES and wall-modeled LES are
  named the best prospects for separated turbulent flows.
- Engineering-grade trust therefore needs: method of manufactured solutions or
  equivalent code verification for each solver class, at least one validated
  entry per physics class with a justified tolerance, grid convergence as a
  computed study, explicit error and uncertainty disclosure, and confidence
  statements derived only from computed values.

### 6.4 Turbulence and meshing practice

- **High-Re LBM needs wall modeling.** Wall-modeled LES in immersed-boundary
  LBM has been demonstrated for channel flow at Re_tau up to 20,000 with an
  order of magnitude fewer nodes, and for rotors and high-Re external flows.
  Recursive regularized LBM is reported more stable and less noisy than MRT at
  high Re; WALE outperformed Smagorinsky for wall-bounded turbulence at high
  Re. Your current MRT plus implicit Smagorinsky has stability and accuracy
  limitations that wall modeling must address.
- **RANS practice for industrial external flow:** k-omega SST is the default
  balance of accuracy, robustness, and cost, especially with separation and
  adverse pressure gradients; Spalart-Allmaras is attractive for attached
  external aerodynamics and fast design iteration; y-plus requirements are
  roughly 1 for SST, 1 to 5 for SA, and wall functions for coarser layers.
  Mesh convergence matters more than model choice; a converged SA solution is
  better than an under-resolved SST solution.
- **Body-fitted meshes buy boundary-layer efficiency.** A body-fitted mesh with
  anisotropic near-wall cells resolves the boundary layer with far fewer cells
  than a uniform Cartesian voxel grid. That is directly relevant on a 16 GB
  laptop and aligns with the owner's choice of body-fitted mesh early.
- **Do not write a CAD kernel or mesher from scratch.** Industry practice is
  CAD tessellation plus an external mesher and a neutral mesh interchange.
  Gmsh is GPLv2 or later with linking exceptions; a MIT project should avoid
  linking Gmsh code and instead read mesh formats (CGNS, Gmsh `.msh`, SU2 mesh)
  or invoke a separately installed Gmsh binary as an optional external tool.
  CGNS is the neutral standard supported by SU2 and many tools.
- **Geometry validation must fail closed.** Non-watertight or non-manifold STL
  makes inside/outside classification undefined; signed distance fields need a
  closed, consistent surface or a robust sign inference method. Check
  watertightness, normals, duplicate or degenerate triangles, self
  intersections, minimum feature size, and units before compute.

### 6.5 Checkpoint and reproducibility practice

Checkpoint-restart is the standard resilience method for explicit time-stepping
solvers such as LBM. A resumable checkpoint must store the exact solver state,
step and time counters, configuration and code version, and checksums; the
industry pattern separates long-term checkpoint state from post-processing
snapshots and validates restart equivalence (resumed run equals uninterrupted
run). Determinism requires fixed reduction order; cross-backend resume is
approximate and must be labelled so.

## 7. Target architecture and design proposal

### 7.1 Design principles

1. **One command per user intent**, not one per implementation layer.
2. **Machine truth over prose.** Capabilities, help, schemas, diagnostics, docs,
   and skill are generated from or checked against one source.
3. **Every result is an argument with evidence.** Verdict plus confidence plus
   limits, never a silent ok.
4. **Fewest calls and zero retries.** Every error carries the exact next
   command; every command returns what the next step needs.
5. **Deterministic code owns validation, retries, state, and verification.**
   The LLM plans and interprets.
6. **Fail closed on anything unsupported**, especially geometry, thermal
   configuration, boundary mapping, and backend capability mismatches.
7. **Approval covers the whole resolved execution**, including destructive and
   performance flags, and repeated approved runs are idempotent.
8. **Measure before optimizing.** Token budgets, throughput, and accuracy are
   regression-tested.

### 7.2 Agent contract v2 (CLI and skill)

Treat this as one breaking change with `schema_version: 2`; the owner authorized
breaking changes and there are no external consumers.

**Command surface**

| Old | New | Purpose |
| :--- | :--- | :--- |
| `capabilities`, `info` | `vortex capabilities`, `vortex doctor` | Self-describing capability and host/adapter/default report |
| `inspect`, `validate` | `vortex check <input>` | Preflight: counts, ranges, geometry and physics validation, fixes, resolved summary, no allocation |
| `plan` | `vortex plan <input-or-sweep>` | Approval card: verdict, solver, adapter, memory, runtime, resolved assumptions, outputs, warnings, plan hash, next commands |
| `run` | `vortex run <input> --approve <hash>` | Idempotent approved execution, detach, wait, timeout, resume, bounded result |
| `status`, `verify`, `result`, `benchmark` | `vortex show <run>` | Live and completed run query with detail levels and artifact projections; keep `status` as a hidden alias during transition |
| `batch` | `vortex sweep <sweep.json>` | Matrix expansion, one sweep approval, sequential execution, per-point verdicts, resume, compare |
| `thermal`, `steady`, `cht`, `vv-3d`, `sod-tube` | Removed from the public surface or moved to an explicit internal namespace | New physics must enter through the job contract, or it repeats the hidden-solver problem |
| `init-case` | `vortex new <preset> <out.json>` | Authoring helper |
| `clean` | `vortex clean` | Keep, with dry run and live protection |
| New | `vortex report <run>` | Deterministic client-facing Markdown report from a finished run |
| New | `vortex geometry check <mesh>` | Geometry intake report: bounds, units, watertightness, solid volume, feature-to-cell ratio, cell estimate |
| New | `vortex bench` | Solver throughput and memory benchmark per backend and grid |
| New | `vortex help <command> --json` | Machine-readable flags, examples, fields, and exit codes |
| New | `vortex resume <run>` | Resume from checkpoint under a new approved plan hash |

**Result and error shapes**

- Default JSON when stdout is not a TTY; `--json` remains explicit for clarity.
- Use a small common header (`schema_version`, `ok`, `exit_code`, `command`)
  and keep the payload fields specific to the command. Do not add boilerplate
  that carries no information.
- Errors: `code`, `message`, JSON-pointer `path`, `hint`, `retryable`,
  `details`, and `next: [{cmd, why}]` with the literal next command. Keep the
  existing exit taxonomy 0 to 5.
- `plan` includes: solver, analysis, backend and adapter, decline reason if
  any, grid, steps, memory estimate and cap, estimated wall time and its basis,
  resolved assumptions (units, Reynolds number as requested and as effective,
  tau or CFL, LES or RANS model, wall treatment, BC mapping, geometry
  resolution), expected outputs, warnings, plan hash, and one next command.
- `run` stdout is the complete compact result: execution status, verification
  verdict and counts, first failed check, primary metrics, diagnostic codes
  with one-line messages, artifact names and sizes, and next commands. No
  second call is needed to learn whether the answer is trustworthy.
- `show` default is compact: identity, phase, execution, verification summary,
  limiting check, diagnostics, artifact list, next commands. Detail levels:
  `--detail checks`, `--detail full`, `--detail history`, `--detail artifacts`.
  Artifact projections: `show <run> artifact <name>`, `field <name> stats`,
  `history last N`. Full arrays remain in files.
- `report` writes Markdown or HTML with the question, resolved setup, verdict,
  check table with values and thresholds, conventions, envelope, overrides,
  plots, artifacts, and caveats. It is deterministic from the run directory and
  non-blocking.
- Idempotent run ids: default `<case_token>-<plan_hash_prefix>`. If the target
  exists with the same plan hash and terminal state, return it with
  `reused: true` and exit 0. If live, return `output_busy` with PID. If a
  different plan, require `--force` or a new output directory. `--force` and
  every execution-changing flag are in the plan hash.
- Sweeps: `plan sweep.json` resolves every point and returns one sweep hash;
  `run sweep.json --approve <sweep_hash>` verifies all points. Deterministic
  point ids and output directories. Per-point verdicts, JSON summary, NDJSON
  events, skip completed points on resume, and a compare table with grid
  convergence trend when levels are present. Agent call budget for a 5-point
  sweep: 4 calls.
- Remove contradictions: `capabilities` lists every dispatched command and
  analysis selection rule; validation, schema, inspect, and plan agree on the
  analysis label (use `analysis`: `compressible` where the solver is
  compressible, even if selection is by case backend; or make analysis
  explicitly selector-only).
- Publish `schema/case-v1.schema.json`, `schema/sweep-v1.schema.json`, and a
  `fields.json` sidecar for binary snapshots (magic, version, dtype,
  endianness, shape, index order, units, checksum, field list).

**Skill design**

`SKILL.md` stays one screen (target 80 to 120 lines, about 500 tokens):

- Discovery: call `capabilities`, then `help <cmd> --json` before guessing.
- Standard loop: `check`, `plan`, `run --approve`, then read the `run` result;
  `show` only for a live or foreign run.
- Exit codes and recovery one-liners.
- Five recipes: run an example, author a case, run a sweep, diagnose a failed
  verdict, produce a report.
- Rules: never invent physics, never override the envelope without recorded
  approval, never read source for facts the CLI can answer.

References (`references/contract.md`, `errors.md`, `physics.md`) are generated
from command metadata and the diagnostics registry, and loaded only when
needed.

**Diagnostics quality**

Replace every generic registry entry with a specific message and recovery
action. A test rejects templates containing "see message" or "read the hint
field". Every command, error, schema field, and next command in the skill and
docs is covered by a drift test against the parser and registry.

**Token budget tests for reference tasks**

| Task | Definition | Target calls | Target stdout bytes |
| :--- | :--- | ---: | ---: |
| RT-A | Run the shipped 3D sphere example and report verdict and Cd | 3 | 4.5 KB |
| RT-B | Author a new external case from an STL and validate it | 4 | 6 KB |
| RT-C | Plan, approve, and run a 5-point grid refinement sweep and compare | 4 | 8 KB |
| RT-D | Diagnose a `not_converged` run and propose the next approved run | 3 | 4 KB |
| RT-E | Resume an interrupted run and finish | 2 | 2 KB |
| RT-F | Produce a client report from a finished run | 1 | 2 KB |

Measure with real agents on the four target hosts in a fixed sandbox. Record
tokens in and out, calls, wall time, source files read, and outcome. Fail CI
on the scripted contract budget; report agent numbers at each release.

### 7.3 Solver and runtime contract

Introduce a small engine interface shared by LBM, compressible, FVM, steady,
CHT, and thermal. This is what closes the consistency gaps.

- `capabilities`: dimensions, analyses, models, precision, thermal, checkpoint,
  refinement, per-backend limits, and a structured reason for every unsupported
  item. No silent fallback: the plan records what will run, and the run rejects
  a mismatch.
- `prepare(resolved_plan)` and `advance(steps, cancel)` with bounded steps.
- `metrics`: step, physical time, residual components with exact definitions
  (normalized per equation, not speed change), boundary mass and momentum
  fluxes, force split into pressure and viscous or momentum exchange, energy
  balance, max speed, CFL or Mach extrema, clipping counts, effective Re, tau,
  LES or RANS state, y-plus or resolution diagnostics, throughput, and memory.
- `checkpoint`, `restore`, and `snapshot(requested fields)` only.
- Verification consumes solver-authored audit metrics, not rescans of the same
  fields the solver just produced.
- History cadence is a verification policy: at least four force samples must
  exist for any force-bearing run, or the check reports a specific insufficient
  sample diagnostic rather than an ambiguous verdict.
- Mass balance adds boundary flux balance; momentum balance is implemented or
  removed from the requirements and README with a recorded decision.

### 7.4 Performance architecture

Order of work, instrument first:

1. **Instrumentation and benchmark command.** Add per-phase timings (adapter
   and shader setup, dispatch, readback, host analysis, surface extraction,
   artifact writing), GPU memory, true peak RSS, cell updates per second, and a
   JSON baseline. Nightly performance gate on a small fixed set of cases.
2. **Remove host work from the 3D GPU step path.** Eliminate the full snapshot
   and surface extraction inside `step`; compute forces and reductions on the
   GPU or from a cached boundary-link list; read back only at verification
   cadence.
3. **Fix CPU allocation churn and serial bottlenecks.** Reuse buffers in CPU
   3D, remove the AoS staging scatter, parallelize or cache force, residual,
   and thermal reductions. This is likely the largest low-risk CPU gain.
4. **GPU layout and pass work.** Drop macro writes when telemetry is not
   needed, consider a coalesced plane layout for D2Q9, fuse or trim thermal
   passes, evaluate boundary-only force kernels, and enable shader caching
   where wgpu supports it.
5. **Profiles and adapter policy.** Keep polite defaults and add a
   `workstation` profile in `vortex.toml` (duty 1.0, available cores, explicit
   adapter preference, high-performance adapter). Do not silently choose a
   low-power adapter when full performance is requested. Enumerate adapters and
   report them in `doctor` and `plan`.
6. **Resource model.** Include average accumulators, surface buffers, VTK, and
   checkpoint buffers in admission; re-probe after taking the lock; report true
   peak RSS and GPU memory. On unified memory, account for CPU and GPU memory
   together.
7. **Lifecycle fixes.** Make lock wait cancellable and bounded by the run
   timeout; make detach return only after the child records its start and
   verify the child outcome through `show`.
8. **wGPU Vulkan path for Linux** only as portable default, with a Linux CI
   test job; no CUDA work until demand and measured gap say so.

Targets for the 16 GB laptop: re-measure and publish MLUPS per backend; aim for
a 2 to 3 times unthrottled gain on 3D GPU through host-work removal, layout,
and startup work before any backend change; validate steady cases of 1 to 5
million cells within the 60 percent memory cap and transient cases sized to
available memory (321 bytes per node before averaging buffers).

### 7.5 Validity and trust architecture

1. **V&V matrix v1.** One entry per physics class, each self-contained with
   reference, tolerance justification, grid and steps, expected verdict, and
   runtime. Start with: lid cavity Re=100 and 1000 (Ghia), channel/duct mass
   and pressure loss, cylinder Re=100, sphere Re=100 and 1000, backward-facing
   step, Sod tube, supersonic wedge or bow shock, natural convection cavity,
   forced convection, CHT, STL sphere, and one turbulent case per chosen route.
   Tighten tolerances only with convergence study evidence.
2. **Code verification.** Add method of manufactured solutions or an
   equivalent order-of-accuracy check for LBM flow, thermal, and compressible
   classes; publish observed order of accuracy.
3. **Grid convergence study command.** `sweep` of three levels with per-point
   approvals, observed order, Richardson extrapolation, GCI with safety factor
   1.25, and monotonic or oscillatory classification. Report indeterminate when
   levels are too close.
4. **Confidence block.** In every result, derived only from computed values:
   verification verdict, limiting checks, unresolved warnings, grid convergence
   status, benchmark status, envelope status, model assumptions, and known
   limitations. No agent narration required.
5. **Envelope with Reynolds bounds.** Declare validated Reynolds ranges per
   solver and model in addition to Mach; refuse or require recorded override
   outside. Disclose inviscid compressible, 2D-only thermal, implicit LES, and
   stair-stepped walls until they are fixed.
6. **`vortex validation`.** Local run of the matrix with bounded JSON and
   non-zero exit on failure; one negative fixture must fail. `scripts/validate.sh`
   plus a generated `docs/VALIDATION.md`.
7. **Benchmark status semantics.** Distinguish advisory from gating; exit
   non-zero for a gating failure and report pass, fail, or not applicable
   explicitly.
8. **Reproducibility.** Top-level schema versions, artifact checksums, field
   metadata sidecars, environment record (OS, adapter, driver class, CLI
   version, source revision), and a reproduction command that reruns an approved
   plan and reports match or drift.

### 7.6 Geometry and body-fitted meshing (early, per owner decision)

The owner chose body-fitted meshing early and accepted the effort. To make that
tractable for one maintainer on a 16 GB laptop, keep the scope to the parts
that produce industrial value and reuse existing code.

**Roles of the two solver families**

- **Body-fitted FVM path** becomes the industrial workhorse for external
  aerodynamics, internal flow and heat, and eventually compressible viscous
  flow. It gives efficient boundary-layer cells and the standard route to
  RANS. Consolidate the existing compressible FVM, `steady.rs` SIMPLE, and
  `cht.rs` linear algebra into a shared FVM crate with one mesh, field, BC, and
  linear-solver model.
- **Cartesian LBM path** stays for fast transient low-Mach flows, complex
  moving geometries, acoustics, and porous or multiphase work, upgraded with
  wall modeling, wall functions, and local refinement. Do not force RANS into
  LBM; collision and transport discretizations do not fit naturally.

**Phased body-fitted plan**

1. **Geometry crate v1 (months 1 to 3):** STL and OBJ ingest with fail-closed
   validation (bounds, units estimate, degenerate triangles, duplicate
   vertices, normal consistency, watertightness, self-intersection or open
   boundary detection, body count, minimum feature versus cell size); STL
   voxelizer robustness (BVH ray queries, solid volume fraction, material
   tags); geometry provenance hash; `vortex geometry check` bounded JSON.
2. **Mesh interchange (months 2 to 4):** native readers for CGNS and Gmsh
   `.msh` (and SU2 mesh if cheap); optional invocation of a separately
   installed Gmsh binary for users who want in-tool meshing, never linking
   Gmsh code (GPL); mesh quality report (skewness, aspect ratio, non-orthogonality,
   boundary layer count, first-cell height, y-plus estimate, cell count,
   expected memory).
3. **FVM consolidation (months 3 to 6):** new crate boundary, shared mesh and
   field structures, one linear solver, job contract integration for steady
   and CHT, and deletion of duplicate code.
4. **Body-fitted incompressible RANS prototype (months 4 to 9):** RANS with
   k-omega SST (default) and Spalart-Allmaras option, SIMPLE or PISO with
   Rhie-Chow, boundary conditions driven by the case document, y-plus
   diagnostics, wall functions where appropriate, and validation on flat plate,
   turbulent channel, backward-facing step, and an airfoil or bluff body.
5. **Decision gate G3 (month 9 to 12):** compare body-fitted RANS and LBM
   wall-modeled LES on the reference external cases with runtime, accuracy,
   and memory on the 16 GB laptop. Pick the primary external route and the
   fallback, publish the envelope.

**Guardrails:** no CAD kernel, no in-repo unstructured mesher from scratch, no
STEP B-rep claims beyond what is actually supported. A missing or unsupported
geometry fails in `check` before allocation. All geometry and mesh parameters
enter the plan hash and provenance.

### 7.7 Turbulence and physics architecture

Use a small turbulence model interface returning eddy viscosity and optional
transport state, selected by enum and recorded in conventions and the plan
hash.

- **Track A, LBM wall-modeled LES:** WALE or Vreman subgrid, van Driest
  damping, log-law or Reichardt wall model for under-resolved near-wall cells,
  y-plus and resolution diagnostics, clipped omega counts, and validation on
  turbulent channel Re_tau 180 and 395, flat plate, cylinder Re 3900, and a
  bluff body. This addresses the current implicit Smagorinsky and instability
  limits.
- **Track B, body-fitted FVM RANS:** k-omega SST default for general industrial
  flows with separation and adverse pressure gradients; Spalart-Allmaras for
  attached external aerodynamics and fast iteration; y-plus guidance in `plan`;
  validation against NASA TMR and ERCOFTAC style cases. This is the route most
  industrial engineers expect for steady design questions.
- **Owner decision and data gate:** body-fitted RANS is the primary route for
  external aerodynamics and internal flow, and LBM wall-modeled LES is the
  focused secondary track for transient, aeroacoustic, and moving-geometry
  work. At month 9 to 12, the gate compares both on identical external cases
  to set the declared Reynolds envelope, tune confidence and tolerance, and
  confirm the fallback route, not to reopen the lead decision without strong
  counter-evidence.

**Application priority and physics sequence**

| Priority | Application | Physics and features | Notes |
| ---: | :--- | :--- | :--- |
| 1 | External aerodynamics | Body-fitted RANS, force split, wall models, y-plus, STL/OBJ validation, grid convergence | First industrial win; validate against airfoil, cylinder, sphere, bluff body |
| 2 | Internal flow and heat | Duct and pipe loss, thermal 2D hardening, 3D thermal and CHT under contract, wall heat flux, energy balance | Expose CHT and steady through contract before new models |
| 3 | Turbomachinery | Rotating or moving reference frame, wall models, moving boundaries | Requires solid near-wall treatment and validation |
| 4 | Acoustics | LBM transient low-Mach with probes and long time series, acoustic analogy post-processing | LBM is naturally strong here; exploit low dissipation |
| 5 | Electronics and CHT | 3D CHT, materials, conjugate boundaries, compact heat exchanger models | Consolidate existing CHT |
| 6 | Compressible flows | Viscous compressible Navier-Stokes, energy, SA or SST; keep inviscid Euler with honest envelope meanwhile | Listed last by owner; extend after RANS foundation |

Passive scalar species transport, porous media drag models, free-surface LBM,
and two-way FSI follow later by demand. Every new physics feature must enter
`capabilities`, envelope, validation matrix, diagnostics registry, fixtures,
skill, and docs, or it is not done.

### 7.8 Checkpoint and resume

Checkpoint is exact solver state; snapshot is post-processing data. They need
separate schemas.

- **Contents:** magic, checkpoint schema version, endianness, precision, field
  layout, dimensions, case hash, resolved plan hash, solver and backend id,
  steps, physical time, checksum, and state (LBM distributions for all
  directions, thermal populations, compressible conservative variables,
  turbulence transport variables, moving-frame state). Geometry masks can be
  regenerated from the geometry hash; boundary-link data is verified or stored.
- **No pacing state:** duty, sleep debt, and batch timing must not affect the
  numerical state.
- **Semantics:** atomic write on a configurable interval, clean stop, and
  timeout; rotate a small number of checkpoints; `run` resume accepts a run id
  or checkpoint path and requires a new approved plan hash that includes the
  checkpoint digest and final step target; reject on case, physics, solver, or
  CLI physics version mismatch; resume from a different plan refuses.
- **Determinism:** same-backend resume is byte-identical to an uninterrupted
  run; test it. Cross-backend resume is labelled approximate because
  floating-point order differs. CPU thread count must not change results when
  reductions have fixed order.
- **Storage:** D3Q19 state is about 76 bytes per cell; 10 million cells is about
  760 MB per checkpoint. Include disk budget and cadence in the plan. GPU
  resume requires distribution readback and upload, which does not exist today
  and is a required part of this work.

### 7.9 Platform and resource policy

- **Apple Silicon first.** Reference target is the 16 GB M5 class. Publish
  measured throughput, memory, and recommended maximum grids for that class.
- **Linux and NVIDIA deferred until demand.** Keep wgpu and the WGSL kernels
  portable, run Linux CPU tests in CI so the workspace stays portable, report
  adapter capabilities and limits honestly, and remove unmeasured claims. No
  CUDA backend without measured user demand and a measured wgpu/Vulkan gap.
- **16 GB memory targets.** Grid sizes must be validated against the 60 percent
  memory cap with real peak RSS. Prefer body-fitted meshes and solver efficiency
  over large uniform grids. State the largest validated grid per backend in
  capabilities.
- **Profiles:** `polite` remains the default for shared laptops. Add
  `workstation` (duty 1.0, all physical cores or a configured thread count,
  high-performance adapter, larger batch target) as an explicit profile in
  `vortex.toml` and in the plan hash.

### 7.10 Maintainability and tests

**Crate boundaries**

```text
vortex-cli          thin command surface, JSON envelope, help and schema output
vortex-runtime      capabilities, plan, approval, lock, admission, checkpoint, artifacts, verification inputs
vortex-ir           case and job schema, units, validation, plan model, diagnostics, resources
vortex-geom         mesh ingest, validation, BVH, voxel and SDF, materials, boundary links, refinement metadata
vortex-lbm          lattice kernels, CPU and GPU, thermal, LES and wall models, checkpoint state
vortex-fvm          shared finite-volume mesh and fields, Euler and Navier-Stokes, steady and RANS, scalar, CHT, linear solvers
```

**Tests by invariant class**

1. Physics invariants: closed-domain mass, open-domain flux balance, momentum
   balance under a known pressure gradient, energy balance, zero force in
   uniform flow, force split consistency, no NaN or silent clipping, residual
   definition identical across backends.
2. Backend parity: every supported configuration has a CPU/GPU comparison test
   or a structured decline test; include channel, LES, thermal, 3D, TRT,
   quarter symmetry, open sides, and walls. Remove hardcoded parity.
3. Geometry invariants: watertight shapes voxelize to known masks; open,
   degenerate, or unsupported geometry fails in `check`; thin wall below
   resolution is reported; voxel volume error bounded; mesh quality report
   deterministic.
4. Resource invariants: measured peak memory stays under estimate; admission
   refuses before allocation; lock wait honors timeout and cancel; detached
   runs report outcomes; output ownership is race safe.
5. Determinism: same plan across duty cycles and thread counts; checkpoint
   resume equals uninterrupted run; cross-backend resume labelled approximate.
6. Contract tests: every exit path, every error code, 2 KB caps and combined
   byte budgets, approval coverage of every execution flag, sweep preapproval,
   idempotent rerun, close to 20 validation fixtures with expected codes,
   live status fields, artifact metadata, and every `next` command parses and
   reaches the intended stage.
7. Drift tests: capabilities versus parser, help `--json` versus parser, skill
   commands versus parser, docs links and case references versus files, plot
   catalog scripts versus files, registry codes versus diagnostics and schemas.
8. V&V and performance jobs: smoke suite on pull requests; full validation and
   performance baselines nightly or on release.

## 8. Long-term roadmap

Effort scale: S up to 2 person-weeks, M 3 to 6, L 8 to 14, XL above 14, with
agent leverage assumed.

### 8.1 Phase 0: next 3 months. Trust, contract, measurement

Goals: no silent wrong result in the agent loop, CI enforced, contract v2
designed and shipped, token and throughput baselines measured.

| # | Deliverable | Effort | Evidence or acceptance |
| ---: | :--- | :--- | :--- |
| 0.1 | Restore CI on macOS and Linux: fmt, clippy, workspace tests, diagnostics registry check, 2 KB cap tests, CLI smoke | S | Workflow file exists; README badge true; PR template runs |
| 0.2 | Fix critical approval defects: sweep plan hash independent of time and PID; include force and every execution flag in plan hash; idempotent rerun rules | S | Batch demo and a 3-point sweep approve and run; reuse with force mismatches |
| 0.3 | Fix CPU thermal residual; make 3D CPU thermal supported or refused before allocation | S | Tests prove CPU thermal convergence and 3D preflight refusal |
| 0.4 | Remove hardcoded parity; align CPU 3D options or decline with a structured reason; add parity tests for every supported configuration | M | Parity test matrix; no silent fallback |
| 0.5 | Fail closed: geometry format and parse errors, watertightness, thermal config, boundary mapping, unsupported combinations, boundary targets in validation | M | Invalid fixtures fail in `check` with codes; no `_ => {}` silence |
| 0.6 | Fix runtime safety: peak RSS, memory admission including averaging buffers, lock wait cancel and timeout, detach ownership, admission after lock | S | Tests for each |
| 0.7 | Contract v2 implementation: `capabilities`, `doctor`, `check`, `plan`, `run`, `show`, `sweep`, `report`, `help --json`, `geometry check`, `bench`, `resume` placeholder; schema version 2; default JSON off TTY; `next` commands | L | Scripted 6-reference-task harness meets call and byte budgets; contract tests green |
| 0.8 | Diagnostics quality pass: replace 29 generic entries with specific messages and fix commands; drift test rejects boilerplate | S | Registry check passes; no "see message" templates |
| 0.9 | Publish case and sweep schemas, binary field sidecar, 20 validation fixtures, fix all doc drift | M | Schema files exist; drift test passes; examples run as shipped |
| 0.10 | Rewrite skill to one screen with generated references; remove MCP from planned scope in requirements | S | Skill flow passes RT-A with zero retries |
| 0.11 | Agent evaluation harness and baseline on four hosts: calls, tokens, time, source reads, outcomes for RT-A to RT-F | M | Baseline report committed; CI checks scripted budgets |
| 0.12 | Validation matrix v1 scaffolding, `vortex validation`, MMS check for one solver class, first tightened tolerance | M | Command returns bounded JSON and non-zero on failure; negative fixture fails |
| 0.13 | Solver instrumentation and `vortex bench`; re-measure threads and throughput on the reference M5 | M | Baseline JSON; peak RSS and GPU memory reported; thread doc fixed |
| 0.14 | Checkpoint format specification and report command specification | S | Two short RFCs in `docs/` |
| 0.15 | Geometry crate v1 start: STL and OBJ validation, watertightness, feature-to-cell check, provenance hash | M | `geometry check` fails closed on a bad mesh fixture |

Exit criteria for Phase 0: CI green on macOS and Linux CPU; 6 of 6 reference
tasks pass with trusted verdicts and zero retries; diagnostic registry has no
generic templates; approval hash covers every execution flag; sweep approval
works; contract v2 merged; token and throughput baselines published.

### 8.2 Phase 1: 3 to 12 months. Industrial foundation

Goals: trustworthy engineering results, body-fitted path started early, long
runs survivable, performance up, validation real.

| # | Deliverable | Effort | Acceptance |
| ---: | :--- | :--- | :--- |
| 1.1 | V&V matrix to 12 to 20 cases across classes (cavity, channel, cylinder, sphere, step, Sod, wedge, natural and forced convection, CHT, STL) with generated `docs/VALIDATION.md` | L | All entries pass on reference hardware; tolerances justified; suite under 15 minutes |
| 1.2 | Grid convergence study in `sweep`: three levels, observed order, Richardson, GCI 1.25, monotonic or oscillatory, indeterminate when close | M | Fixture reports trend; two levels report uncertainty |
| 1.3 | Confidence block and `report` command: deterministic Markdown or HTML, non-blocking, from run directory alone | M | RT-F passes in 1 call; byte-identical report regeneration |
| 1.4 | Solver audit metrics and verification from metrics: normalized residuals, boundary flux mass balance, momentum balance or recorded removal, pressure and viscous force split | L | Parity of check values across backends; benchmark force validation |
| 1.5 | Performance program: remove host work from GPU step, fix CPU allocations, GPU layout and pass trimming, shader and startup timing, profiles (`polite`, `workstation`), adapter selection | L | 2 to 3 times unthrottled MLUPS on 3D GPU or documented plateau; no regression on polite mode |
| 1.6 | Checkpoint and resume implementation with distribution state, GPU readback, approval on resume, lineage in provenance | L | Resumed run byte-identical on cavity and sphere fixtures; RT-E passes in 2 calls |
| 1.7 | Body-fitted mesh import: CGNS and Gmsh `.msh` readers, mesh quality report, boundary layer and y-plus estimate, optional external Gmsh CLI invocation | L | Mesh fixture suite; invalid mesh fails closed; provenance hash |
| 1.8 | FVM crate consolidation: move compressible, steady SIMPLE, CHT linear algebra into shared crate; remove duplicates | L | One linear solver; steady and CHT reachable through contract or explicitly deferred with decision |
| 1.9 | Body-fitted incompressible RANS prototype: k-omega SST default, SA option, SIMPLE/PISO, Rhie-Chow, case-driven BCs, wall functions, y-plus diagnostics | XL | Flat plate, channel, backward step, and one airfoil or bluff body validated; memory and runtime reported on 16 GB laptop |
| 1.10 | LBM wall-modeled LES track: WALE or Vreman, log-law or Reichardt wall model for under-resolved cells, resolution diagnostics | L | Turbulent channel Re_tau 180 and 395, flat plate; y-plus and clipping disclosed |
| 1.11 | Geometry intake advisor for existing voxel path: bounds, watertightness, cell estimate, solid fraction, min feature warning, all-solid detection | M | RT-B passes in 4 calls or exact refusal |
| 1.12 | Sweeps, studies, and compare: deterministic point ids, one sweep approval, sequential execution, skip completed on resume, grid trend table | M | RT-C passes in 4 calls; unapproved points named |
| 1.13 | Artifact and post-processing: field metadata sidecar, checksum, streaming VTK XML option, `show field stats`, `artifact history last N`, repair or replace plot catalog | M | Missing scripts removed or implemented; catalog test |
| 1.14 | Crate split for CLI and runtime (main.rs and runner.rs under 800 lines), generated docs and help tables | M | File size guidance; drift tests green |
| 1.15 | 3D thermal and CHT contract integration (or explicit refusal) and energy balance | M | CHT case validated; thermal 3D CPU and GPU parity or decline |
| 1.16 | Turbulence decision gate preparation: compare tracks on identical external cases | M | G3 decision record with accuracy, time, memory data |

Exit criteria for Phase 1: 12 or more V&V cases pass; checkpoint resume exact;
body-fitted RANS shows credible flat plate and airfoil results; performance
target met or plateau documented; tokens per reference task down at least 40
percent with zero retries; true peak memory stays under admission estimate;
no case in the suite reports `converged` with error above tolerance.

### 8.3 Phase 2: 1 to 3 years. Industrial physics

Goals: trusted industrial cases at high Reynolds numbers in the priority
application order, on a 16 GB laptop envelope, with an honest declared
envelope.

- **Turbulence decision executed (G3):** pick the primary route for external
  aerodynamics and internal flow based on Phase 1 data; keep the other as a
  specialized option. `plan` refuses outside validated Reynolds ranges unless
  overridden and recorded.
- **External aerodynamics:** body-fitted RANS validated at Re 10^4 to 10^6 on
  airfoil, cylinder, sphere, blunt body, and one automotive or aerospace shape;
  force split validated against published drag and lift; y-plus and grid
  convergence in report.
- **Internal flow and heat:** duct and pipe pressure loss, thermal 2D and 3D,
  CHT for electronics and heat exchangers, energy balance, wall heat flux,
  material regions, validation against published correlations and benchmarks.
- **Turbomachinery:** rotating or moving reference frame, wall models,
  moving walls, validation on a documented rotor or fan case.
- **Acoustics:** transient low-Mach LBM probes, pressure time series artifact,
  spectral post-processing, acoustic analogy option, validation on a simple
  cavity or cylinder tone.
- **Compressible:** viscous compressible Navier-Stokes with energy and SA or
  SST on body-fitted meshes; transonic airfoil and supersonic cases validated;
  meanwhile keep inviscid Euler with a visible envelope limit.
- **Geometry and mesh:** block refinement for LBM, optional octree or adaptive
  refinement for the FVM path, multi-material and multi-body support, mesh
  quality gates, external mesher workflow documented.
- **More physics by demand:** passive scalar and species transport, porous
  media drag, free-surface LBM, acoustic or aeroelastic probes. Two-way FSI
  stays an export contract until core physics is trusted.
- **Product:** studies and sweeps for walls of cases, client report templates,
  reproduction command, public validation page, quickstarts for each agent
  host, good first issues, and external contributors.

Exit criteria: 10 industrial reference cases with trusted verdicts; 40
validation entries by year 3; turbulent flat plate and channel within 5
percent of reference; a turbulent external case completed on the 16 GB laptop
within its stated memory and time budget; 2 to 3 external contributors.

### 8.4 Phase 3: 3 or more years. Agent-native platform

- Study automation inside the approval model: design of experiments, then
  adjoint or gradient where the FVM path allows, with the CLI owning the loop
  and the agent delegating.
- Result passport: hash-chained provenance, cross-hardware reproducibility
  tolerances, auditable verification report per result.
- Physics breadth by demand: real FSI coupling, multiphase, reacting flow,
  full rotating machinery, multi-material CHT.
- Scale only if demand and memory permit: multi-GPU, out-of-core, optional
  multi-node while staying shell-only. Linux and NVIDIA support becomes a
  measured product surface if users require it; otherwise remains portable
  best effort.
- Community: public CFD-agent benchmark leaderboard from the eval harness,
  contributed validation cases, documented extension boundary for external
  solvers through the CLI.

### 8.5 Dependency ordering and critical path

Critical path to an industrial trusted result:

CI -> approval and correctness fixes -> contract v2 plus skill and eval harness
-> geometry validation and mesh import -> V&V matrix and metrics -> performance
instrumentation and host-work removal -> checkpoint -> body-fitted RANS and
wall-modeled LES -> turbulence data gate -> industrial cases.

Side chains:

- Diagnostics and drift tests build on the registry and parser; do them with
  contract v2.
- Grid convergence depends on sweeps and V&V cases.
- Confidence and report depend on metrics and checks.
- Body-fitted RANS depends on FVM consolidation, mesh import, and boundary
  condition mapping.
- Checkpoint depends on resolved state schema and should land before long
  transients in any physics track.
- Performance measurement should start before kernel changes; otherwise gains
  are guesses.

Ordering rules: CI before everything; approval and correctness before physics;
metrics before optimization; validation before turbulence claims; contract
before sweeps and reports; fail-closed geometry before body-fitted meshing.

### 8.6 Decision gates

| Gate | When | Decision | Evidence or trigger |
| :--- | :--- | :--- | :--- |
| G0 | Month 3 | Freeze contract v2 | CI green, 6 reference tasks meet budgets, approval fixes done |
| G1 | Month 4 | Where to invest token effort | Eval shows retries or calls dominate -> contract and diagnostics; runtime dominates -> kernels |
| G2 | Month 6 | Performance timebox | If wgpu path is below 2 times MLUPS gain, stop tuning and move to memory reduction and CPU layout |
| G3 | Month 9 to 12 | Turbulence validation gate | RANS is primary by owner decision; confirm the declared Reynolds envelope, tolerances, and WMLES secondary scope with comparison data on identical external cases |
| G4 | Month 12 | Checkpoint depth | If few reference runs are long or interrupted, keep simple checkpointing; otherwise invest in incremental details |
| G5 | Month 12 | Body-fitted scope | If body-fitted RANS is not within 2 times reference accuracy on flat plate and airfoil, narrow scope to steady external aero before adding compressible |
| G6 | Month 18 | Linux NVIDIA investment | Only if user demand is real; then measure wgpu Vulkan before considering CUDA |
| G7 | Month 24 | Scope reduction | If external contributors are under 2 and adoption is flat, narrow to external aerodynamics and internal flow plus the contract |

### 8.7 Explicit cuts and non-goals

Cut permanently or defer: MCP server, Python SDK, HTTP service, daemon, GUI,
cloud and cluster orchestration, multi-user server, in-repo CAD kernel, full
in-repo unstructured mesher, formal certification, Windows claim, mandatory
Linux or NVIDIA performance work. Remove the P2 MCP mention from the
requirements.

Cut from the public agent surface or move to an internal namespace: `thermal`,
`steady`, `cht`, `vv-3d`, `sod-tube`. They stay only if wrapped into the
contract, otherwise they continue to drift and leak human text.

Do not change: polite default duty 0.60 and thread cap. Add a `workstation`
profile instead.

Rule for new physics: no feature without a reference case, a published error,
a declared envelope, and recorded disclosure.

### 8.8 Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
| :--- | :---: | :---: | :--- |
| Solo scope creep from body-fitted early plus physics | High | High | Phase gates, max two workstreams in flight, explicit cut list, agent-heavy execution, no CAD kernel |
| Silent wrong results ship before validation | Medium | High | Fail-closed validation, V&V before turbulence, honest envelope, confidence block |
| Body-fitted RANS is XL for a solo project | High | High | Reuse compressible FVM and steady linear algebra, external mesher only, G5 scope gate |
| 16 GB laptop cannot hold industrial grids | Medium | High | Body-fitted efficiency, memory admission, published validated grid size, steady cases first |
| Agent metrics are noisy across models and hosts | Medium | Medium | Fixed harness, four hosts, report median, scripted contract budgets |
| wgpu kernel gains below target | Medium | Medium | Timebox 6 weeks, measure first, fallback to stricter memory policy and CPU work |
| Linux or NVIDIA users arrive early | Low | Medium | Keep wgpu portable and Linux CI green; measure on demand |
| Docs and skill drift again | High | Medium | Generate from one source and enforce drift tests in CI |
| Weak adoption as a niche tool | Medium | Medium | Lead with reference tasks, validation report, agent quickstarts, public leaderboard |

## 9. Success metrics tied to the four outcomes

| Outcome | Metric | Baseline today | Target |
| :--- | :--- | :--- | :--- |
| Trustworthy results | Validation entries with automated pass or fail | 3 loose benchmark rows | 12 to 20 by month 12, 40 by year 3 |
| | Silent wrong rate (converged verdict with error above tolerance) | Unknown, not measured | 0 in corpus and reported bugs |
| | Median error versus reference across suite | Unknown | Under 5 percent for validated classes |
| | Results with confidence block and report | None | Every run |
| Real industrial cases | Industrial reference cases with trusted verdicts | RT-1 to RT-3 claimed, not in repo | 10 by month 24, 20 by year 3 |
| | Largest validated grid on 16 GB laptop | About 154k cells in docs | 1 to 5 million cells steady by month 12, 10 million only if memory allows |
| | Turbulent external case completed | None | One body-fitted or WMLES case by month 12 to 18 |
| Cheaper agent runs | Calls per reference task | 8 to 12 expected; skill fails once | 3 to 4 question to trusted verdict, 4 for sweep |
| | Stdout bytes per reference task | About 4 to 6 KB plus retries | Under 4.5 KB simple, 8 KB sweep |
| | Source files read or long docs read | Unknown | 0 source, short skill only |
| | Failed retry loops per task | At least 1 on current skill | Under 0.2 |
| Adoption and maintainability | External contributors | 0 | 2 by month 24, 5 by year 3 |
| | Tests and CI | 58 tests, no CI workflow | CI green on macOS and Linux CPU; tests grow with every fix |
| | Drift failures caught in CI | 0 checks | 100 percent of capabilities, skill, docs, schema, catalog checks |
| | Largest source file | main.rs about 2,900 lines | Under 800 lines after split |
| | Time from clone to first trusted result for an agent | Unknown | Under 10 minutes and under 5k tokens |
| Solver performance | 3D GPU MLUPS unthrottled on M5 | About 120 | 2 to 3 times or documented plateau |
| | Unthrottled overhead versus baseline | 0.90 to 1.13 times in docs | No regression beyond variance |
| | Peak memory under admission estimate | Not measured | 100 percent of test runs |

## 10. Decision log and remaining items

Resolved with the owner on 2026-12-19:

1. **External mesher dependency accepted.** Native import of Gmsh `.msh` and
   SU2 mesh first, CGNS behind an optional system dependency, and an optional
   separately installed Gmsh executable for mesh generation. Gmsh is never
   linked (GPL). Small mesh fixtures are generated by a committed Gmsh script
   rather than committed as large binaries.
2. **Turbulence route resolved.** Body-fitted RANS primary (k-omega SST
   default, Spalart-Allmaras option) for external aerodynamics and internal
   flow; LBM wall-modeled LES secondary for transient, aeroacoustic, and
   moving-geometry work. The month 9 to 12 gate sets envelope and fallback.
3. **Time budget and cadence excluded from planning.** The roadmap is ordered
   by risk and dependency rather than by a weekly hour budget.
4. **CI restored through GitHub Actions**, with pushing to `origin` for this
   repository allowed.
5. **First implementation slice is fix-first.** CI, approval and silent
   correctness fixes, diagnostics quality, case schema, validation fixtures,
   and tests land on the current contract before contract v2 and the skill
   rewrite.
6. **Reference tasks are authored fresh in this repository** as minimal wing
   polar and duct loss cases; no dependency on the sibling studies repository.
7. **Agent evaluation starts with scripted budgets plus OpenCode.** Claude Code
   and Codex hosts are added to the harness when their CLIs are installed.

Technical defaults recorded for implementation: public reference values are
linked and cited rather than copied where licenses are unclear; prompt and docs
content follows the no em dash and no double hyphen prose rule; every fix ships
with a test and doc or schema update in the same change.

Remaining items before code: approval of the Slice 1 implementation plan and
its exact file list. No other decision is blocking.

## Appendix A: measured command outputs on this workstation

All commands used the release binary in this workspace. Run artifacts were
written to a temporary directory outside the repository. The GPU was busy with
a separate long run in progress, so performance measurements used the CPU
backend; this is also a real example of the single-workstation concurrency
policy in action.

| Command | Exit | Bytes | Result |
| :--- | ---: | ---: | :--- |
| `vortex capabilities --json` | 0 | 1479 | 13 commands listed, 18 dispatched |
| `vortex info --json` | 0 | 454 | Apple M5, Metal, available RAM about 3.2 GB |
| `vortex inspect examples/job_3d_sphere_re100.json --json` | 0 | 353 | 64x32x32, 65,536 cells, GPU-LBM |
| `vortex validate examples/job_3d_sphere_re100.json --json` | 0 | 41 | valid |
| `vortex validate cases/bench_3d_sphere_m20.json --json` | 0 | 41 | valid; inspect reports `analysis: lbm` |
| `vortex plan cases/bench_3d_sphere_m20.json --json` | 0 | 985 | `solver: compressible_fvm`, `analysis: lbm`, envelope `compressible` |
| `vortex plan cases/2d_cavity_re100.json --steps 500 --json` | 0 | 974 | fits, CPU-LBM, 8 MB estimate |
| `vortex run cases/2d_cavity_re100.json --steps 500 --out <tmp> --approve <hash> --json` | 0 | 696 | not_converged, residual 2.436e-3, 35 ms, 14,286 steps/s |
| `vortex status <tmp> --json` | 0 | 712 | 1 diagnostic, 1 action |
| `vortex verify <tmp> --json` | 0 | 712 | same payload except `query` |
| `vortex result <tmp> --json` | 0 | 444 | no checks, no diagnostics |
| `vortex benchmark <tmp> --json` | 0 | 125 | `found:false` |
| `vortex run examples/job_3d_sphere_re100.json --json` | 4 | 255 | `approval_required`, hint names plan command |
| `vortex run ... --approve deadbeef --json` | 4 | 332 | `approval_mismatch` |
| `vortex plan cases/3d_sphere_re100.json --json --backend cpu --max-mem 12M` | 4 | 1181 | `over_budget`, suggests 43x21x21 |
| `vortex status nope-123 --json` | 2 | 175 | `result_not_found` |
| `vortex plan cases/3d_sphere_re100.json --bogus --json` | 2 | 130 | `invalid_args` |
| `vortex validate <job with analysis compressible> --json` | 2 | 192 | `unsupported_analysis` |
| `vortex batch examples/batch_demo.json --json --out-root <tmp>` | 4 | 274 | skipped 1 of 1, no approvals |
| `vortex validate --json` (no input) | 0 | 285 | Markdown table, not JSON |

Result sizes for the 500-step 2D run: `result.json` 7,243 bytes,
`history.jsonl` 265 bytes (3 rows), `field.vtk`, `snapshot.json`, `meta.json`,
two plot files listed in status, logs on disk.

## Appendix B: sources

Agent tooling, skills, and context:

- Anthropic, Writing effective tools for agents (with agents): https://www.anthropic.com/engineering/writing-tools-for-agents
- Anthropic, Code execution with MCP: https://www.anthropic.com/research/code-execution-with-mcp
- Model Context Protocol, Client best practices (progressive discovery, programmatic tool calling): https://modelcontextprotocol.io/docs/2025-06-18/develop/clients/client-best-practices
- MCP versus CLI measurements and decision rules: https://verifymcp.io/blog/mcp-vs-cli, https://sanyamwadhwa.tech/blog/mcp-vs-cli-tokens, https://jared.lynskey.co.nz/en/posts/2026/mcp-vs-cli-vs-skills/
- Agent-friendly CLI design: https://github.com/x0c/agent-friendly-cli-skill, https://agentpractices.dev/software-engineering/cli-design/design-clis-for-agents, https://thomasrohde.github.io/readme-pages/notes/2026-01-03-cli-manifest-for-ai-agents
- Skill progressive disclosure and context engineering: https://next.redhat.com/2026-07-28/building-skills-for-ai-agents-pitfalls-and-best-practices, https://sharedbrain.fyi/articles/context-engineering-for-coding-agents
- Failure recovery and cost of retries: https://microsoft.com/en-us/research/wp-content/uploads/2026/08/ghcp_traces-6.pdf, https://snorkel.ai/blog/coding-agents-dont-need-to-be-perfect-they-need-to-recover
- Terminal-Bench and agent evaluation cost: https://arxiv.org/html/2601.11868, https://lizard.build/blog/terminal-bench

Agentic scientific and CFD tools:

- Domain-grounded tool orchestration for LLM-guided scientific analysis: https://arxiv.org/html/2608.30696v1
- Foam-Agent: https://arxiv.org/html/2505.04997v3, https://arxiv.org/html/2509.18178v2
- MCP server for agentic reservoir simulation workflows: https://doi.org/10.3997/2214-4609.202637158
- What CAE simulation agents need beyond a generic harness: https://arxiv.org/abs/2609.03718
- PyFluent-MCP best practices: https://fluent-mcp.docs.pyansys.com/version/stable/user_guide/best_practices.html

Verification, validation, and uncertainty:

- ASME V&V 20 and GCI summaries: https://asmedigitalcollection.asme.org/VVS/proceedings/VVS2020/83594/V001T12A002/1085880, https://www.asme.org/getmedia/c9d712f3-cc5b-4326-b6e4-bd53c50ed9a6/ASME-VVUQ-Standards-Portfolio-Brochure-3-2026_FINAL.pdf
- NASA CFD Vision 2030 findings: https://ntrs.nasa.gov/api/citations/20200006466/downloads/20200006466.pdf
- NASA Turbulence Modeling Resource and benchmark solutions: https://ntrs.nasa.gov/api/citations/20160007531/downloads/20160007531.pdf, https://ntrs.nasa.gov/citations/20140003976
- Open CFD verification and validation suite: https://github.com/vvp-cfd/cfd-vv-suite, https://vvp-cfd.github.io/cfd-vv-suite/external-sources.html

Turbulence and meshing:

- Wall-modeled LES in immersed-boundary LBM: https://pubs.aip.org/aip/pof/article/36/3/035167/3279033/Wall-modeled-large-eddy-simulation-in-the-immersed
- Wall-modeled RR-LBM channel flow and WALE versus Smagorinsky: https://pubs.aip.org/aip/pof/article/38/2/027122/3379099/Wall-modeled-large-eddy-simulation-of-channel-flow
- Wall-modelled LBM LES thesis: https://kluedo.ub.rptu.de/frontdoor/deliver/index/docId/9163/file/Masterarbeit_Gagan_Deep_Prakash.pdf
- RANS model selection guidance: https://www.42cfdlab.com/technical-blogs/practical-guidance-on-rans-turbulence-model-selection-for-bluff-body-aerodynamics-ehpkb, https://www.materialtechlabs.com/en/blog/cfd-turbulence-models
- Gmsh license and CGNS or SU2 mesh interchange: https://gmsh.info/LICENSE.txt, https://su2code.github.io/docs_v7/Mesh-File
- Watertight geometry and signed distance: https://viterbi-web.usc.edu/~jbarbic/signedDistanceField/XuBarbicSignedDistanceField2014.pdf, https://warpx.readthedocs.io/en/25.12/usage/workflows/stl_geometry_preparation.html

Checkpointing:

- Scalable checkpointing for massively parallel simulations, including LBM: https://ar5iv.labs.arxiv.org/html/1708.08286
- Checkpointing, failures, and reproducibility: https://kindatechnical.com/advanced-llm-topics/checkpointing-fault-tolerance-and-reproducibility-at-scale
- Asynchronous multi-level checkpointing and reproducibility: https://par.nsf.gov/servlets/purl/10494892

LBM performance:

- GPU data access patterns for D3Q19 on complex geometries: https://www.ornl.gov/publications/analysis-of-gpu-data-access-patterns-on-complex-geometries-for-the-d3q19-lattice-boltzmann-algorithm
- Memory layout in GPU LBM: https://arxiv.org/html/1611.02445v1
