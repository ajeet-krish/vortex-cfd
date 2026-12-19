# Contributing

Thanks for helping improve vortex-cfd.

1. Open an issue describing the bug, case or feature before larger changes.
2. Fork and branch from `main`.
3. Keep changes small and focused. Separate physics changes from CLI contract or scheduling changes.
4. Run before opening a PR:

```bash
cargo test --workspace
cargo run -p vortex-cli -- validate
python3 scripts/check_diagnostics_registry.py
```

5. New error, warning, diagnostic or check codes must be added to `schema/diagnostics-v1.json`.
6. New CLI flags, result fields or schema changes must update `schema/`, `docs/AGENT_USAGE.md` and, where relevant, `skills/vortex-cfd/SKILL.md`.
7. Do not commit generated run artifacts, `target/`, or local datasets.

By contributing you agree that your contributions are licensed under the MIT License and that you follow the Code of Conduct.
