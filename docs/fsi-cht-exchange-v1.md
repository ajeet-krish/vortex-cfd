# Neutral FSI/CHT Surface Exchange (`fsi-cht-exchange-v1`)

`vortex export-surface <run_dir> --surface <name> --out <bundle_dir>` writes `<bundle_dir>/manifest.json` in SI units for downstream structural and thermal ingestion by `crucible-fea`.

## Schema

- `schema_version`: `1`
- `contract`: `"fsi-cht-exchange-v1"`
- `units`: `"SI"`
- `source_solver`: `"vortex-cfd"`
- `source_run_id`: run identifier from `result.json`
- `surface_name`: requested patch or surface name
- `dimension`: `2` or `3`
- `points`: `[[x, y, z], ...]` in meters
- `faces`: `[[i0, i1, ...], ...]` zero-based indices into `points`
- `fields`: object containing only the finite arrays available for the run analysis:
  - `pressure_pa`: scalar pressure `[Pa]` (RANS, Steady, LBM)
  - `traction_pa`: vector traction `[Pa]` (RANS, Steady, LBM)
  - `temperature_k`: scalar temperature `[K]` (CHT)
  - `heat_flux_w_m2`: scalar heat flux `[W/m^2]` (CHT)
  - `htc_w_m2k`: convective heat transfer coefficient `[W/(m^2 K)]` (CHT)
  - `t_ref_k`: fluid reference temperature `[K]` (CHT)
  - `displacement_m`: solid nodal displacement vector `[m]` (solid-to-fluid FSI export)
- `fields_hash`: SHA-256 hex digest of canonical `{"points":...,"fields":...}` JSON
- `metadata`: `{"analysis", "surface_area_m2", "total_force_n", "total_heat_rate_w"}`

For two-way CHT coupling, `vortex-cfd` ingests solid wall temperatures via `case.thermal.wall_exchange_file` (directory or `manifest.json` path).
