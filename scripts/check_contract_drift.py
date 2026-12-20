#!/usr/bin/env python3
"""Check that the agent-facing contract, skill, docs and schemas agree.

Checks:
- every command parsed by the CLI is listed in `capabilities --json`;
- every command named in the skill exists, and every `vortex run` recipe
  includes `--approve`;
- file references in active docs, schemas and the skill exist;
- schema files parse and the case schema covers every CaseDocument field;
- the shipped batch example carries approvals for every job;
- CHANGELOG names the current Cargo version.
"""

from __future__ import annotations
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAILS: list[str] = []


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def parse_commands() -> set[str]:
    text = read(ROOT / "crates" / "vortex-cli" / "src" / "main.rs")
    start = text.index("fn parse_args")
    tail = text[start + 10 :]
    m = re.search(r"\nfn [a-z_]", tail)
    block = text[start : start + 10 + m.start()] if m else text[start:]
    names: set[str] = set()
    for line in block.splitlines():
        if "=>" not in line:
            continue
        # Top-level subcommand arms are indented by eight spaces; nested
        # matches inside a command (for example `study gci|grid`) are deeper.
        if len(line) - len(line.lstrip(" ")) != 8:
            continue
        lhs = line.split("=>", 1)[0]
        for name in re.findall(r'"([a-z0-9-]+)"', lhs):
            if not name.startswith("-"):
                names.add(name)
    return names


def run_vortex(args: list[str]) -> subprocess.CompletedProcess[str]:
    binary = ROOT / "target" / "debug" / "vortex"
    cmd = (
        [str(binary)]
        if binary.exists()
        else ["cargo", "run", "-q", "-p", "vortex-cli", "--"]
    )
    return subprocess.run(
        cmd + args, cwd=ROOT, capture_output=True, text=True, check=True
    )


def capabilities_data() -> dict:
    return json.loads(run_vortex(["capabilities", "--json"]).stdout)


def check_capabilities() -> None:
    parsed = parse_commands()
    data = capabilities_data()
    listed = {entry.split()[0] for entry in data["commands"]}
    deprecated = set(data.get("deprecated_commands", []))
    missing = sorted(parsed - listed - deprecated)
    extra = sorted((listed | deprecated) - parsed)
    if missing:
        FAILS.append(f"capabilities missing parser commands: {missing}")
    if extra:
        FAILS.append(f"capabilities lists unknown commands: {extra}")
    if data.get("schema_version") != "2":
        FAILS.append("capabilities schema_version is not 2")
    for name in sorted(listed):
        if name == "help":
            continue
        args = ["help", name, "--json"]
        proc = subprocess.run(
            (
                [str(ROOT / "target" / "debug" / "vortex")]
                if (ROOT / "target" / "debug" / "vortex").exists()
                else ["cargo", "run", "-q", "-p", "vortex-cli", "--"]
            )
            + args,
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            FAILS.append(f"help metadata missing for command {name}")


def check_skill(parsed: set[str]) -> None:
    skill = read(ROOT / "skills" / "vortex-cfd" / "SKILL.md")
    for line in skill.splitlines():
        for cmd in re.findall(r"vortex ([a-z][a-z0-9-]*)", line):
            if cmd not in parsed and cmd != "help":
                FAILS.append(f"skill names unknown command '{cmd}': {line.strip()}")
        if re.search(r"\bvortex run\b", line) and "--approve" not in line:
            FAILS.append(f"skill run recipe lacks --approve: {line.strip()}")


def check_paths() -> None:
    active = [
        ROOT / "README.md",
        ROOT / "docs" / "AGENT_USAGE.md",
        ROOT / "docs" / "ARCHITECTURE.md",
        ROOT / "docs" / "HARDWARE_BUDGET.md",
        ROOT / "docs" / "REQUIREMENTS_AGENT_FORWARD.md",
        ROOT / "skills" / "vortex-cfd" / "SKILL.md",
    ] + sorted((ROOT / "schema").glob("*.json"))
    pat = re.compile(
        r"(?<![A-Za-z0-9_./-])((?:docs|cases|scripts|schema|examples|benchmarks|cad|skills)/[A-Za-z0-9_./-]+\.(?:json|md|py|sh|stl))"
    )
    for path in active:
        text = read(path)
        for m in pat.finditer(text):
            ref = m.group(1)
            if "<" in ref:
                continue
            if not (ROOT / ref).exists():
                FAILS.append(f"{path.relative_to(ROOT)} references missing file {ref}")


def check_schemas() -> None:
    for path in sorted((ROOT / "schema").glob("*.json")):
        try:
            json.loads(read(path))
        except Exception as exc:  # noqa: BLE001
            FAILS.append(f"schema {path.name} does not parse: {exc}")
    case_src = read(ROOT / "crates" / "vortex-ir" / "src" / "case.rs")
    start = case_src.index("pub struct CaseDocument {")
    end = case_src.index("\n}", start)
    body = case_src[start:end]
    fields = set(re.findall(r"pub (\w+):", body))
    schema = json.loads(read(ROOT / "schema" / "case-v1.schema.json"))
    props = set(schema.get("properties", {}).keys())
    if fields != props:
        FAILS.append(
            "case schema fields do not match CaseDocument: "
            f"missing {sorted(fields - props)}, extra {sorted(props - fields)}"
        )


def check_examples() -> None:
    batch = json.loads(read(ROOT / "examples" / "batch_demo.json"))
    approvals = batch.get("approvals", [])
    if len(approvals) < len(batch.get("jobs", [])):
        FAILS.append("examples/batch_demo.json has fewer approvals than jobs")
    cargo = read(ROOT / "Cargo.toml")
    m = re.search(r'^version = "([^"]+)"', cargo, re.M)
    if m:
        version = m.group(1)
        changelog = read(ROOT / "CHANGELOG.md")
        if version not in changelog:
            FAILS.append(f"CHANGELOG does not name current version {version}")


def check_plot_catalog() -> None:
    catalog = json.loads(read(ROOT / "schema" / "plot-catalog-v1.json"))
    for entry in catalog.get("plots", []):
        command = entry.get("command", "")
        for ref in re.findall(r"scripts/[A-Za-z0-9_./-]+", command):
            if not (ROOT / ref).exists():
                FAILS.append(f"plot catalog references missing {ref}")


def main() -> int:
    parsed = parse_commands()
    check_capabilities()
    check_skill(parsed)
    check_paths()
    check_schemas()
    check_examples()
    check_plot_catalog()
    if FAILS:
        for fail in FAILS:
            print(f"FAIL: {fail}")
        return 1
    print(
        f"OK: contract drift checks passed ({len(parsed)} parser commands, "
        f"{len(list((ROOT / 'schema').glob('*.json')))} schemas)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
