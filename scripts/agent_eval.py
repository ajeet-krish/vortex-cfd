#!/usr/bin/env python3
"""Agent evaluation harness for vortex-cfd.

Measures the agent-facing cost of reference tasks: number of CLI calls,
stdout bytes, approximate tokens (bytes / 4), failures, retries, and wall
time. The scripted mode runs the exact command sequence an agent would issue
without any model in the loop; `--opencode` runs one task through the local
OpenCode CLI in a temporary working directory.

Usage:
    python3 scripts/agent_eval.py --out benchmarks/agent_eval/baseline.json
    python3 scripts/agent_eval.py --opencode
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def vortex_bin() -> str:
    for candidate in (
        os.environ.get("VORTEX_BIN"),
        str(ROOT / "target" / "release" / "vortex"),
        str(ROOT / "target" / "debug" / "vortex"),
        shutil.which("vortex"),
    ):
        if candidate and Path(candidate).exists():
            return candidate
    raise SystemExit("vortex binary not found; build it or set VORTEX_BIN")


class Task:
    def __init__(
        self, name: str, description: str, target_calls: int, target_bytes: int
    ):
        self.name = name
        self.description = description
        self.target_calls = target_calls
        self.target_bytes = target_bytes
        self.calls: list[dict] = []
        self.failures = 0
        self.retries = 0

    def run(
        self, bin_path: str, args: list[str], cwd: Path | None = None
    ) -> tuple[int, str]:
        t0 = time.time()
        proc = subprocess.run(
            [bin_path] + args,
            cwd=str(cwd or ROOT),
            capture_output=True,
            text=True,
        )
        elapsed_ms = int((time.time() - t0) * 1000)
        self.calls.append(
            {
                "args": args,
                "exit": proc.returncode,
                "stdout_bytes": len(proc.stdout.encode()),
                "stderr_bytes": len(proc.stderr.encode()),
                "elapsed_ms": elapsed_ms,
            }
        )
        if proc.returncode != 0:
            self.failures += 1
        return proc.returncode, proc.stdout

    def summary(self) -> dict:
        stdout_bytes = sum(c["stdout_bytes"] for c in self.calls)
        return {
            "name": self.name,
            "description": self.description,
            "calls": len(self.calls),
            "target_calls": self.target_calls,
            "stdout_bytes": stdout_bytes,
            "target_stdout_bytes": self.target_bytes,
            "approx_tokens": stdout_bytes // 4,
            "failures": self.failures,
            "retries": self.retries,
            "elapsed_ms": sum(c["elapsed_ms"] for c in self.calls),
            "source_reads": 0,
            "command_log": self.calls,
        }


def run_scripted(bin_path: str) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="vortex-agent-eval-"))
    tasks: list[Task] = []
    try:
        # RT-A: run an example end to end and return the verdict and residual.
        task = Task(
            "RT-A run example",
            "Plan, approve and run the sphere example on CPU",
            3,
            4500,
        )
        out = tmp / "rt_a"
        base = [
            "examples/job_3d_sphere_re100.json",
            "--steps",
            "100",
            "--backend",
            "cpu",
            "--out",
            str(out),
            "--json",
        ]
        rc, stdout = task.run(bin_path, ["plan"] + base)
        if rc != 0:
            raise RuntimeError(f"RT-A plan failed: {stdout}")
        plan = json.loads(stdout)
        rc, stdout = task.run(
            bin_path, ["run"] + base + ["--approve", plan["plan_hash"]]
        )
        if rc != 0:
            raise RuntimeError(f"RT-A run failed: {stdout}")
        task.run(bin_path, ["result", str(out), "--json"])
        tasks.append(task)

        # RT-B: inspect and validate an authored reference case.
        task = Task(
            "RT-B authoring check",
            "Inspect and validate the duct reference job",
            2,
            1500,
        )
        job = "benchmarks/reference/duct_loss/job.json"
        task.run(bin_path, ["inspect", job, "--json"])
        task.run(bin_path, ["validate", job, "--json"])
        tasks.append(task)

        # RT-C: plan and run a two-job sweep under one approval list.
        task = Task(
            "RT-C batch sweep", "Plan, approve and run two reference jobs", 2, 8000
        )
        batch_dir = tmp / "batch"
        batch_dir.mkdir(parents=True)
        out_root = tmp / "batch_runs"
        manifest = {
            "schema_version": "1",
            "jobs": [
                str(ROOT / "benchmarks/reference/wing_polar/job.json"),
                str(ROOT / "benchmarks/reference/duct_loss/job.json"),
            ],
            "budget": {"backend": "cpu"},
        }
        manifest_path = batch_dir / "batch.json"
        manifest_path.write_text(json.dumps(manifest, indent=2))
        rc, stdout = task.run(
            bin_path,
            [
                "batch",
                str(manifest_path),
                "--plan",
                "--json",
                "--out-root",
                str(out_root),
            ],
        )
        if rc != 0:
            raise RuntimeError(f"RT-C batch plan failed: {stdout}")
        approvals = json.loads(stdout)["approvals"]
        manifest["approvals"] = approvals
        manifest_path.write_text(json.dumps(manifest, indent=2))
        rc, stdout = task.run(
            bin_path,
            ["batch", str(manifest_path), "--json", "--out-root", str(out_root)],
        )
        if rc != 0:
            raise RuntimeError(f"RT-C batch run failed: {stdout}")
        tasks.append(task)

        # RT-D: diagnose a not-converged short run and read its status.
        task = Task(
            "RT-D diagnose run",
            "Plan, run and inspect a short non-converged cavity run",
            3,
            4500,
        )
        out = tmp / "rt_d"
        base = [
            "cases/2d_cavity_re100.json",
            "--steps",
            "20",
            "--cpu",
            "--out",
            str(out),
            "--json",
        ]
        rc, stdout = task.run(bin_path, ["plan"] + base)
        if rc != 0:
            raise RuntimeError(f"RT-D plan failed: {stdout}")
        hash_value = json.loads(stdout)["plan_hash"]
        task.run(bin_path, ["run"] + base + ["--approve", hash_value])
        task.run(bin_path, ["status", str(out), "--json"])
        tasks.append(task)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    summaries = [t.summary() for t in tasks]
    totals = {
        "calls": sum(s["calls"] for s in summaries),
        "stdout_bytes": sum(s["stdout_bytes"] for s in summaries),
        "approx_tokens": sum(s["approx_tokens"] for s in summaries),
        "failures": sum(s["failures"] for s in summaries),
        "elapsed_ms": sum(s["elapsed_ms"] for s in summaries),
    }
    return {
        "schema_version": "1",
        "generated_at_unix": int(time.time()),
        "commit": subprocess.run(
            ["git", "describe", "--always", "--dirty"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        ).stdout.strip(),
        "contract": "pre-v2 (fix-first slice applied)",
        "mode": "scripted",
        "tasks": summaries,
        "totals": totals,
    }


def run_opencode(bin_path: str, timeout: int = 240) -> dict:
    """One real OpenCode run on a minimal task in a temporary working directory."""
    opencode = shutil.which("opencode")
    if not opencode:
        return {"error": "opencode CLI not found"}
    tmp = Path(tempfile.mkdtemp(prefix="vortex-opencode-eval-"))
    try:
        case = ROOT / "cases" / "2d_cavity_re100.json"
        skill = ROOT / "skills" / "vortex-cfd" / "SKILL.md"
        out = tmp / "run_out"
        prompt = (
            "Use only the vortex CLI executable at "
            f"{bin_path} and the skill file at {skill}. "
            "Do not edit any repository files. Work only inside the current temporary directory. "
            f"Validate, plan, approve and run the case {case} for 20 steps on the CPU backend "
            f"with output directory {out}. Then report the verification_verdict, residual and "
            "steps_completed from the run JSON as one final JSON object. "
            "Do not read any Rust source files; prefer the CLI output."
        )
        t0 = time.time()
        proc = subprocess.run(
            [
                opencode,
                "run",
                "--format",
                "json",
                "--auto",
                prompt,
            ],
            cwd=str(tmp),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        elapsed = int((time.time() - t0) * 1000)
        usage: dict = {}
        tool_calls = 0

        def walk(value, key: str = "") -> None:
            nonlocal tool_calls
            if isinstance(value, dict):
                for k, v in value.items():
                    lk = k.lower()
                    if lk in (
                        "input_tokens",
                        "output_tokens",
                        "total_tokens",
                        "cache_read_input_tokens",
                        "cache_creation_input_tokens",
                    ) and isinstance(v, (int, float)):
                        usage[lk] = usage.get(lk, 0) + int(v)
                    if lk == "cost" and isinstance(v, (int, float)):
                        usage["cost"] = usage.get("cost", 0.0) + float(v)
                    if lk == "tool" and isinstance(v, str):
                        tool_calls += 1
                    walk(v, k)
            elif isinstance(value, list):
                for item in value:
                    walk(item, key)

        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                walk(json.loads(line))
            except json.JSONDecodeError:
                continue
        return {
            "mode": "opencode",
            "exit_code": proc.returncode,
            "elapsed_ms": elapsed,
            "stdout_bytes": len(proc.stdout.encode()),
            "stderr_bytes": len(proc.stderr.encode()),
            "stderr_tail": proc.stderr[-500:],
            "result_written": (out / "result.json").exists(),
            "usage": usage,
            "tool_events": tool_calls,
        }
    except subprocess.TimeoutExpired:
        return {"mode": "opencode", "error": f"timeout after {timeout}s"}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", help="Write scripted results JSON to this path")
    parser.add_argument(
        "--opencode", action="store_true", help="Also run the OpenCode real-agent task"
    )
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    bin_path = vortex_bin()
    result = run_scripted(bin_path)
    if args.opencode:
        result["opencode"] = run_opencode(bin_path, args.timeout)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "tasks"}, indent=2))
    for task in result["tasks"]:
        print(
            f"{task['name']:22s} calls={task['calls']} bytes={task['stdout_bytes']} "
            f"tokens~{task['approx_tokens']} failures={task['failures']} ms={task['elapsed_ms']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
