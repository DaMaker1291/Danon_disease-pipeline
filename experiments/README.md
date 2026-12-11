# Experiments archive

One-off measurement probes used to produce recorded artifacts live here so the
repository root stays the active engine, not a lab notebook. They are kept for
reproducibility: an archived probe can be re-run by hand, but it is not imported
by the package, not collected by pytest, and not part of CI.

## Archived probes

The `archive/` directory holds the cohort, stream, glass, interval, online,
perfusion, histology, Ki-67, linkage, drug-unit, regulatory-source, grid,
clearance, ablation, fluorescence, and uncertainty probes. They were run once
against recorded inputs and wrote their results under `outputs_real/`; the
checks read those artifacts, not these scripts.

## Operational scripts that stay at the root

These are still the documented way to rebuild a recorded artifact or verify a
check, so they remain in the active tree:

- `_cgga_ood_cohort.py` -- rebuilds `outputs_real/cgga_ood.json`
- `_run_assimilation.py`, `_run_assimilation_holdout.py` -- assimilation records
- `_run_architecture_audit.py` -- rebuilds the architecture audit
- `_run_bench_anchors.py`, `_run_dosing.py`, `_run_midd_dossier.py`,
  `_run_motility_audit.py` -- their named records
- `_rebuild_clinical_twin_report.py`, `_rebuild_mgmt_resistance.py`,
  `_rebuild_multimodal_evidence.py`, `_rebuild_validation_packet.py`
- `_release2_sweep.py`, `_scan_gallery.py`, `_build_emulator_chunk.py`,
  `_build_emulator_holdout.py`, `_train_evosteer_ppo.py`
- `_verify_dosing_claims.py`, `_verify_rl_policy.py`,
  `_verify_scan_surface.py`, `_solver_verify_probe.py`,
  `_seed_sweep_verify.py`, `_walkforward_census.py`

An archived probe is not evidence that a result is current; the claim checks
still read the artifacts, and a stale artifact fails its check.
