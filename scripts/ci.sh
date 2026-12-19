#!/usr/bin/env bash
# Local mirror of the GitHub Actions CI workflow.
# Pass --contract-only to run only the fast contract and drift checks.
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ "${1:-}" != "--contract-only" ]]; then
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets -- -D warnings
    cargo test --workspace
    python3 scripts/check_diagnostics_registry.py
    cargo run -p vortex-cli -- validate
fi

python3 scripts/check_contract_drift.py
