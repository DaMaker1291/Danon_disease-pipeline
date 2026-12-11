# Changelog

## 2026-12-03 (phase 1 hygiene and research-only boundary)

### Changed

- Quarantined `danon/cardio/` to `quarantine/cardio/`; it is no longer imported
  by `import danon`, routed by the app, or collected by the active test suite. Its
  tests moved with it.
- Split the 74-claim registry into `claims/*.yaml`; the check library is in
  `danon/audit/checks.py`, the lightweight runner in `danon/audit/runner.py`, and
  `danon/claims.py` is the compatibility facade. The 74 claims are unchanged.
- Re-ran the claims gate and `tier1` against the split: `CLAIMS_INTEGRITY_OK
  claims=74 failed=0` (mirror SHA-256 `97d3e103...`), `tier1` 365 passed,
  boundary and stage inventory pass. The claims pytest first run exposed one
  stale patch seam; after the seam fix the full rerun is **124 passed**
  (487.46 s).
- Archived one-off probes to `experiments/archive/`; the operational rebuild and
  verification scripts remain at the root.
- Added the static no-actuator boundary (`danon/audit/boundary.py`,
  `scripts/check_no_actuator_boundary.py`) and wired it into the publication
  gate and CI.
- Replaced the ad-hoc test partitions with five named stages in
  `scripts/ci_stages.py`, run by `scripts/run_ci_stage.py`, and reconciled the
  release report and known limitations with that split.

## 2026-11-13 (release integrity and scientific trust remediation)

### Fixed

- Declared SciPy in `requirements-api.txt`; added a clean-environment API
  installation verifier and a pinned `requirements-api.lock`.
- Rebuilt the claims artifact from the live 74/74 audit and made publication
  refuse any failed live claim. Both the canonical and frontend mirrors are
  byte-identical and checked in CI.
- Corrected independent-unit terminology: synthetic runs, forecast values and
  clone observations are no longer counted as independent patients. The
  promotion gate reads `n_independent_units`, not `n_forecast_values`.
- Removed stale `claims_orig.py`, `danon/claims.py.bak` and the destructive
  `rebuild_claims.py` one-off; history remains in Git.
- Added local-first API guardrails: loopback default, bearer auth for remote
  requests, CORS allowlist, rate limiting, job semaphore, chunked upload bounds
  and quarantine of legacy clinical/vector-design routes.
- Added `.github/workflows/release-integrity.yml`, `pyproject.toml`,
  `requirements-ci.txt` and `scripts/check_locked_artifacts.py`.

### Status

- Release-hardening baseline; **DO NOT PROMOTE**. `clinical_benefit` remains
  **UNKNOWN**. No public API deployment is certified.

## 2026-11-13 (clone-resolved specification) — formal design only, no implementation

### Added

- `CLONE_RESOLVED_MODEL_SPEC.md`: four-layer clone-resolved architecture
  (genetic lineage, cellular phenotype, spatial population, event history), the
  audit-to-clone mapping, conservation equations, Mode A/Mode B separation, and
  an implementation-dependency matrix.
- `CLONE_EVENT_SCHEMA.md`: canonical JSON Lines event ledger, event types,
  transfer semantics, invariants and validated examples.
- `AGGREGATE_CONSERVATION_PROTOCOL.md`: pre-registered Mode A conservation and
  baseline-equivalence tests, Mode B divergence reporting, audit hazards and
  failure handling.
- `CLONE_VALIDATION_PLAN.md`: H1/H2 templates, prediction lock, blinding,
  staged validation, assays, metrics, external-data requirements and promotion
  gates.

### Status

- Specification only. No clone-resolved simulator, parameter optimisation or
  biological validation was implemented.
- The four documents preserve the `DO NOT PROMOTE` decision and the distinction
  between spatial components and clones.
- The spatial artifact hash was rechecked: the verified value is
  `ebbb2bc81e6eaaa7881d01788d5ee90aebc6457f0b052a0416354b16563c325c`; the
  previously quoted `ebb2bc81...` string was one character short. No baseline
  artifact was edited.

## 2026-11-13 (spatial S/R replication) — one persistent component per run, but no clone identity

### Added

- `danon/spatial_sr_replication.py`: a **separate** 180-run per-voxel S/R
  replication of the locked grid, using the same five scenarios, six strategies,
  six seeds, 365 days, size-16 phantom and original parameters. It records
  connected resistant components every 5 days and labels every component
  `SPATIAL_COMPONENT_NOT_CLONE`. It never writes the locked production artifact.
- `outputs_real/spatial_sr_replication.json`: component snapshots, component
  events, per-run outcomes and strategy summaries. `is_clone_resolved: false`;
  no clone ID, parent genotype, mutation or lineage is invented.
- `outputs_real/spatial_sr_replication_fields.npz`: initial and final per-voxel
  S/R fields for all 180 runs (180 × 16³ × four arrays). Intermediate fields are
  used in memory but recorded as component summaries, not retained daily.
- `SPATIAL_SR_REPLICATION_REPORT.md`: results, thresholds, and the explicit
  distinction between total-disease detection and resistant-component detection.
- `tests/test_spatial_sr_replication.py`: 7 tests for NEW → PERSIST → SPLIT →
  EXTINCT tracking, the no-clone identity contract, the distinction between
  resistant absence and total extinction, field shapes, status counts and
  report non-claims.

### Result

- All 180 runs completed. Total-disease status: **12 true total extinction, 168
  detectable total disease, 0 undetectable total disease**.
- Resistant-population status: **101 detectable resistant populations, 16
  subdetectable resistant populations, 63 no resistant population**.
- **51 of the 63 runs with no resistant population still have detectable total
  disease.** Zero resistant burden is not total extinction; an initial schema
  that called all 63 runs “true extinction” was corrected before this result was
  accepted.
- Durable remission: **12**; eradicated outcome: **12**; progression without
  undetectable disease: **168**; transient regression and recurrence after
  undetectable disease: **0**. Durable remission is a separate continuous-window
  criterion, not inferred from resistant absence or component extinction.
- Resistant-component status: **101 detectable components, 16 subdetectable
  components, 63 no resistant population**. The 16 subdetectable cases have
  detectable total disease but a resistant component below the component
  detection floor; they are not counted as detectable resistant populations.
- Exactly one spatial resistant component was tracked per run in which resistant
  cells appeared. There were **0 splits, 0 merges and 0 component extinctions**;
  every established component persisted to the final snapshot. This is an
  unresolved spatial result, not evidence of clonal homogeneity.
- The 63 runs with no resistant population are 36 no-resistance controls plus 27
  mutation-only runs; the remaining 9 mutation-only runs developed detectable
  resistant components. All 108 seeded-resistance runs retained a resistant
  component.
- No-treatment runs had 6 detectable and 12 subdetectable final resistant
  populations; full-dose MTD had 18 detectable and 0 subdetectable. This is a
  simulator selection pattern, not a clinical recommendation.
- Total extinction, undetectable disease, resistant absence and durable
  remission remain separate; `durable_remission` is carried from
  `classify_trajectory` and is not inferred from component extinction.
- No genetics, resistance mechanism, birth/death/mutation/migration events or
  clone lineage were recorded because the engine does not represent them.
  `clinical_benefit` remains `UNKNOWN`; **DO NOT PROMOTE**.

### Verified

- `python -m pytest tests/test_spatial_sr_replication.py -q` → **7 passed**.
- `outputs_real/eradication_benchmark.json` SHA-256 remains
  `a4ddbe2ca77baf05d82a84b99df7103c7b084e024408397bf0f6ad65b6332815`.
- Spatial artifact SHA-256:
  `ebbb2bc81e6eaaa7881d01788d5ee90aebc6457f0b052a0416354b16563c325c`;
  fields archive SHA-256:
  `2c2850616e95e0068b8665661862ba905a879f50c3b280b0cb57252f46276c83`.
  The fields archive is 3.5 MB and the JSON artifact is 19 MB.

## 2026-11-12 (eradication failure attribution) — no joint success in 180 runs

### Added

- `danon/eradication_failure_attribution.py`: read-only attribution over the
  locked 180-run production artifact; verifies its SHA-256 and refuses to modify
  it.
- `outputs_real/eradication_failure_attribution.json`: per-run recorded fields,
  explicit `NOT_RECORDED` fields, non-exclusive failure flags, strategy summaries,
  paired comparisons against standard 5/28, and global/per-scenario Pareto
  frontiers. No composite score.
- `ERADICATION_FAILURE_REPORT.md`: failure classification and the demonstrated
  versus hypothesis distinction.
- `BIOLOGICAL_VALIDATION_REQUIREMENTS.md`: H1–H8 experiments, prediction lock,
  blinding, negative controls, governance and stop rules.
- `outputs_real/eradication_benchmark.sha256`: immutable artifact lock.
- `tests/test_eradication_failure_attribution.py`: 13 tests for the hash lock,
  read-only behavior, missing-metric refusal, classifications, Pareto logic and
  report generation.

### Result

- **0 of 180 runs** achieved resistant elimination, durable remission and
  acceptable modeled toxicity together.
- Dominant labels: 99 resistant population never eliminated, 39 incomplete
  tumour suppression, 30 no-treatment controls, 12 total eradication with
  toxicity. Non-exclusive flags include 117 resistant-persistent runs, 168 with
  incomplete suppression and 30 toxicity-limited runs (all full-dose MTD).
- Full-dose MTD lowers final total burden in 30/30 paired comparisons but has
  worse modeled damage and more days below the label ANC floor in 30/30; it is a
  toxic control, not a candidate.
- No-treatment has lower final resistant burden than standard 5/28 in 21/30
  pairs but worse final total burden in 30/30; this is a simulator selection
  pattern, not evidence that withholding treatment helps a patient.
- Per-clone abundance, minimum resistant burden, first expansion day, exact
  recurrence day and tumour drug exposure are **not recorded** and are not
  inferred.
- No biological validation was performed; `clinical_benefit` remains `UNKNOWN`
  and the model remains **DO NOT PROMOTE**.

### Verified

- `python -m pytest tests/test_eradication_failure_attribution.py -q` → **13 passed**.
- `outputs_real/eradication_benchmark.json` SHA-256 remains
  `a4ddbe2ca77baf05d82a84b99df7103c7b084e024408397bf0f6ad65b6332815`.

## 2026-11-12 (translational readiness) — no indication selected; the blocker is data

### Added

- `INDICATION_SELECTION.md`: hard-gate framework; no clinical indication selected;
  mCRPC is the provisional external-first candidate and GBM/TMZ is the current
  synthetic bench.
- `CLINICAL_DATA_DICTIONARY.md`, `CLINICAL_DATA_PROTOCOL.md`,
  `DATA_PROVENANCE_REPORT.md`, `MISSING_DATA_ANALYSIS.md`: field-level dataset,
  estimand/confounding/missingness/governance protocol, provenance inventory and
  structural-gap analysis.
- `PHARMACOLOGY_IMPLEMENTATION_PLAN.md`: modular popPK, individual PK, PD,
  exposure–response, spatial penetration, interruption, cumulative toxicity and
  combination plan with data requirements and gates.
- `TRANSLATIONAL_VALIDATION_ROADMAP.md`: seven-stage evidence path, stop rules and
  current blockers.
- `danon/clinical_data_readiness.py` + `tests/test_clinical_data_readiness.py`:
  value-level linkage and temporal-consistency validation, with synthetic
  fixtures and no patient data.
- `danon/pharmacology_registry.py` + `tests/test_pharmacology_registry.py`:
  tiered parameter registry (`OBSERVED`, `TRANSCRIBED`, `ESTIMATED`, `ASSUMED`,
  `SYNTHETIC`) with source enforcement, a separate blocker list, and the ChEMBL
  cell-line potency asset labelled as not in-vivo PD. The registry has two
  blockers: the engine EC50 unit is undeclared, and there is no OBSERVED in-vivo
  PD parameter. The asset
  now also records the molar scale check: 50 glioma-line records (31 exact, 19
  right-censored), exact median 134.97 µM, most potent 6.43 µM, versus the
  assumed PD EC50 5.15 µM and label Cmax 38.63 µM. That is a scale check, not
  calibration.

### Result

- **No indication selected for clinical development.** GBM/TMZ is executable as a
  synthetic bench; mCRPC is provisional and requires a partner and governed data.
- Linkage remains the binding constraint: 551 cohorts audited, 0 link all five,
  treatment + timing in 2/551, 44 with serial sampling + collection anchor, 0 of
  those with treatment start, 493 never measured for serial sampling.
- PK/PD remains **declared, not validated**: label-anchored PK; assumed in-vivo
  PD; equal-toxicity target 0.024639; matched doses 54.8/37.4/97.6/16.4 mg/m2/d;
  sensitivity range 0.833; no measured patient PK, in-vivo PD or clinical
  toxicity. ChEMBL cell-line potency is measured but is not in-vivo PD.
- Eradication benchmark: 18 tests pass; the production artifact now exists. The
  corrected decision is `ERADICATION_ONLY_IN_THE_NO_RESISTANCE_CONTROL`: no
  seeded-resistance scenario eliminated resistant cells. Full-dose MTD's total
  eradication occurs only where no resistant cells exist, and its ANC nadir is
  0.00 for 340 days, so it is a toxic control, not a candidate. Synthetic ground
  truth, not biological validation.
- **Corrected false-positive path:** the first production run counted a final
  resistant burden of zero as “resistant eradication” even when no resistant
  cell ever existed, and included `no treatment` among strategy findings. The
  decision rule now requires resistant cells to have been present and excludes
  the no-treatment control. The raw per-seed outcomes are preserved; the
  corrected artifact is `outputs_real/eradication_benchmark.json`.
- No treatment-effect analysis is runnable; `clinical_benefit` stays `UNKNOWN`;
  promotion remains **DO NOT PROMOTE** with the existing failed gates preserved.

### Verified

- `python -m pytest tests/test_clinical_data_readiness.py tests/test_eradication_benchmark.py -q`
  → **40 passed** (22 readiness + 18 eradication).
- `python -m pytest tests/test_pharmacology_registry.py -q` → **13 passed** for
  tiers, sources, blockers, the cell-line asset label and the scale-check contract.
- The full repository suite was not run; it spans unrelated domains and is slow.
  That remains a stated limitation, not a claim of full coverage.

## 2026-11-10 (causal) — treatment effects are recoverable only when the assumptions hold

### Added

- `danon/causal_benchmark.py`: five data-generating scenarios with both potential
  outcomes retained, four estimators (naive, regression adjustment, IPW, AIPW),
  propensity-overlap diagnostics and a negative control for unmeasured confounding.
- `causal_estimator_validity` promotion gate: requires AIPW to recover the ATE on every
  assumption-valid scenario AND the negative control to detect confounding.
- `tests/test_causal_benchmark.py`: no-leakage, confounding, double-robustness,
  negative-control, positivity and reproducibility contracts.

### Result

- **AIPW_RECOVERS_ATE_UNDER_ASSUMPTIONS** — true ATE −0.15, 200 replicates × 400
  patients per scenario.
- Naive comparison biased +0.560 under confounding and +0.549 on the nonlinear outcome;
  AIPW bias −0.003 and +0.013, coverage 0.95 and 0.93.
- Linear adjustment fails the nonlinear outcome (−0.036) while AIPW survives: double
  robustness measured.
- Negative control passed: with a hidden confounder every estimator is biased (+0.451 to
  +0.902) and interval coverage collapses to 0.00–0.06.
- Positivity stress: IPW bias +0.205, coverage 0.66.
- Promotion remains **DO NOT PROMOTE** (three failing gates unchanged; the new gate
  passes, and it is evidence about the estimator, not the cancer model).

### Verified

- `python -m pytest tests/test_causal_benchmark.py -q` → 12 passed.

## 2026-11-10 (rolling) — no model class passes the rolling-origin benchmark

### Added

- `FORECAST_MODELS`, `_model_forecast` and `rolling_origin_benchmark`: three model classes
  scored at origins of 60, 90 and 120 days and horizons of 30 and 60 days on five growth
  laws, with targets never seen by any model and a pass requiring every origin, horizon
  and scenario.

### Result

- **NO_MODEL_PASSES_ALL_HORIZONS** — logit-linear minimum coverage 0.000, linear-VAF
  0.000, logistic 0.500.
- Incumbent coverage: 1.00 at origin 60; 0.667–1.000 at origin 90; 0.000–1.000 at origin
  120 with a 60-day horizon.
- Mean MAE ranks logistic (0.0557) < linear-VAF (0.0777) < logit (0.0936), while coverage
  ranks in the opposite direction: point accuracy is not calibration.
- Replacing the link function alone does not repair the benchmark.

### Verified

- `python -m pytest tests/test_validation_harness.py -q` → 25 passed.

## 2026-11-10 (density) — no sampling density rescues the forecaster

### Added

- `sampling_density_sweep`: observation window fixed at days 0–90, draws varied from 4 to
  12, every growth scenario at both depths. Success declared as every scenario reaching
  0.70 coverage at some density.

### Result

- **No density passes** (`NO_DENSITY_UP_TO_MAX`).
- Depth 2,000 coverage at 4 → 12 draws: linear 0.875 → 0.193; exponential 0.917 → 0.375;
  logistic 0.542 → 0.000; saturating 1.000 → 0.011; slow linear 1.000 → 0.841.
- Coverage falls as information increases because intervals narrow while the logit-linear
  bias does not: more data makes the model more confidently wrong.
- The original 1.00 coverage is therefore a low-information artefact, not evidence of
  trajectory tracking.
- Diagnosis: the logit link is mismatched to a trajectory that is linear in time on the
  observed VAF scale; more sampling cannot repair a wrong link function.

### Verified

- `python -m pytest tests/test_validation_harness.py -q` → 24 passed.

## 2026-11-10 (mixture) — growth-model averaging rejected

### Added

- `_vaf_linear_fit`, `_forecast_vaf_linear`, `_mixture_forecast` and
  `blind_model_average`: AIC-weighted mixture of logit-linear, logistic and linear-VAF
  growth, with between-model spread added to the predictive variance. Adoption rule fixed
  before the run: coverage ≥ 0.70 in every scenario, width ≤ 1.5× single-model width.

### Result

- **MODEL_AVERAGE_REJECTED** — five of ten scenario/depth rows fail.
- Linear data, depth 2,000: coverage fell from 0.958 to 0.667; AIC weights from four draws
  favoured the wrong components, biasing the mean.
- Exponential data: width rose to 2.38× with no coverage gain.
- Logistic data, depth 2,000: coverage stayed at 0.667.
- Diagnosis: with four draws the model weights are not identifiable; averaging inherits the
  bias of the wrongly favoured model instead of insuring against it.
- Promotion remains **DO NOT PROMOTE**, now failing `biology_stress_coverage`,
  `envelope_abstention` and `model_average_stress`.

### Verified

- `python -m pytest tests/test_validation_harness.py -q` → 23 passed.

## 2026-11-10 (envelope) — abstention check unusable; promotion stays withheld

### Added

- `_loo_zscores`, `envelope_flag` and `blind_envelope_abstention`: a leave-one-out
  residual check on interior draws, with thresholds and in/out scenario lists declared
  before scoring and a separate confirmation seed. Wired into
  `evaluate_promotion_gates` as `envelope_abstention`.

### Result

- No configuration met the gate (appropriate ≥ 0.75, false ≤ 0.10) on seed 0 or seed 100.
- 30-day sampling: appropriate 0.40–0.58, false 0.15–0.39 — too little power.
- 10-day sampling: false 0.97–1.00 — the check flags nearly everything.
- Diagnosis: the check measures goodness of fit, not extrapolation risk. At high depth
  even harmless misspecification is detectable, so it cannot separate "slightly wrong"
  from "unsafe to extrapolate".
- The detector is not adopted. Promotion remains **DO NOT PROMOTE**, now failing both
  `biology_stress_coverage` and `envelope_abstention`.

### Verified

- `python -m pytest tests/test_validation_harness.py -q` → 21 passed.

## 2026-11-10 (stress) — biology stress test fails the promotion gate

### Added

- `BIOLOGY_SCENARIOS` and `blind_stress_biology`: five growth laws (linear, exponential,
  logistic, saturating, slow linear) at two depths, 12 patients each. The per-scenario
  coverage threshold of 0.70 is fixed in the function signature before the run.
- `evaluate_promotion_gates(..., stress=...)`: the stress result is now a gate, so a model
  cannot be promoted on the cohort it was fitted to while failing elsewhere.

### Result

- Passing: linear ramp, exponential, saturating, slow linear.
- **Failing: logistic growth at depth 2,000, coverage 0.667 < 0.70.**
- Coverage is worse at higher depth (0.792 → 0.667) because narrower intervals expose
  unchanged model bias: a better assay made the forecast less honest, not more.
- Promotion verdict changed from PROMOTE to **DO NOT PROMOTE**, failing only
  `biology_stress_coverage`.

### Verified

- `python -m pytest tests/test_validation_harness.py -q` → 19 passed.
- `python -m danon.validation_harness` → `promotion.decision: "DO NOT PROMOTE"`,
  `failed: ["biology_stress_coverage"]`.

## 2026-11-10 (latest) — mechanistic extrapolation tested and not adopted

### Added

- `_logistic_fit`, `_forecast_logistic`, `_r_prior` and `blind_cohort_mechanistic`:
  logistic growth fitted to the aggregate series (grid over the growth rate, exact
  weighted least squares for the reciprocal), with optional pooling of the growth rate.
  Scored blind on the same patient-level split as the hierarchical comparison.

### Result

- linear logit: MAE 0.0605, coverage 0.958, width 0.327
- logistic: MAE 0.1015, coverage 0.750, width 0.426
- logistic, pooled growth rate: MAE 0.1117, coverage 0.750, width 0.416
- Decision `ADOPT_LINEAR_LOGIT` under the rule declared before the run.
- Failure analysis: the simulator's burden ramp is linear, so a saturating growth curve
  is misspecified. The test rejects the model class for this generator, not mechanistic
  forecasting in general.

### Verified

- `python -m pytest tests/test_validation_harness.py -q` → 17 passed.
- `python -m danon.validation_harness` → artifact now includes `mechanistic_comparison`.

## 2026-11-10 (final) — cross-patient pooling tested and rejected

### Added

- `blind_cohort_hierarchical`: patient-level split (even/odd seeds), normal-normal
  empirical-Bayes shrinkage of each patient's aggregate-VAF slope toward a prior
  estimated on the training half only. Both arms are scored on identical held-out
  patients and days.

### Result

- Pooled: MAE 0.0385, coverage **0.042**, width 0.0041.
- Unpooled: MAE 0.0605, coverage 0.958, width 0.327.
- Width ratio 0.0127. The rule declared before the run (accept only if coverage is within
  0.05 of the unpooled model AND width is lower) rejects pooling.
- Failure analysis: the prior slope fitted on days 0–90 is biased at day 150 because
  aggregate VAF is curved on the logit scale, so the shrunken intervals stop containing
  the truth. The MAE gain is variance reduction around a biased centre.
- The unpooled conservative forecaster remains the validated model; the pooled variant is
  not adopted.

### Verified

- `python -m pytest tests/test_observations.py tests/test_validation_harness.py tests/test_validation.py -q`
  → 49 passed.
- `python -m danon.validation_harness` → `outputs_real/evocast_validation.json` now
  contains `hierarchical_comparison` with
  `decision: POOLING_REJECTED_COVERAGE_COLLAPSE`.

## 2026-11-10 (later) — forecast intervals rebuilt

### Changed

- Blind forecasting now targets **total tumour-derived VAF aggregated over sub-clones**.
  Per-clone trends are reported as abstentions: each of 1,000 Dirichlet sub-clones
  contributes less than one expected alternate read per draw, so no per-clone slope is
  identifiable.
- Prediction intervals now come from a quasi-binomial GLM on counts (logit link,
  binomial weights, Pearson dispersion, Student-t multiplier). Clones seen in fewer than
  three draws are excluded as unidentifiable, and clones whose interval exceeds one
  logit unit as uninformative; both counts are reported. This replaces a z-interval on
  clipped logit ratios, which mapped 0/800 reads to −13.8 logit units and produced
  half-widths of 8.3 logit units.
- Blind results pool 12 independent patients, and a `min_forecast_n = 10` gate refuses to
  grade an under-powered result.

### Verified

- `python -m pytest tests/test_observations.py tests/test_validation_harness.py tests/test_validation.py -q`
  → 47 passed.
- `python -m danon.validation_harness` → aggregate MAE 0.0534, RMSE 0.0558, coverage
  1.00, mean interval width 0.278, 18 forecasts from 9 patients; verdict **PROMOTE**
  under the synthetic gates (superseded by the biology-stress result at the top of this
  file; the current verdict is **DO NOT PROMOTE**).
- Caveat carried into the docs: coverage 1.00 on 18 forecasts is not strong evidence, and
  the intervals are about twice the signal, so the pass is partly bought with width.

## 2026-11-10 — validation programme and measurement model

### Added

- `danon/observations.py`: assay measurement model. Purity attenuation, normal-cell
  contamination, depth-dependent binomial noise, log-normal shedding variability,
  sampling-time jitter and dropout. Ground truth (`ground_truth_vaf`) is returned in a
  separate key from observations (`draws`) so a pipeline cannot score itself on the
  exact truth it was generated from.
- `danon/validation_harness.py`: levels 1–3 of the validation protocol.
  - Level 1: six mathematical checks against closed forms and monotonicity.
  - Level 2: clone-proportion recovery against hidden Dirichlet weights (MAE,
    Jensen–Shannon divergence, interval coverage).
  - Level 3: blind forecasting with a serialised lock before reveal, scoped to detected
    clones, plus per-horizon scoring.
  - Adversarial sweep with valid/invalid assay classification, and pre-declared
    promotion gates.
  - `levels_not_implemented()` declares levels 4–7 and their blocking requirements, so
    absence is explicit in every report.
- `tests/test_observations.py` (8 tests) and `tests/test_validation.py` (9 tests).
- `RESEARCH_ROADMAP.md`, `MODEL_ASSUMPTIONS.md`, `VALIDATION_PROTOCOL.md`,
  `KNOWN_LIMITATIONS.md`.
- Experiment tracking: `main()` now writes an experiment ID (hash of the configuration)
  and metrics to `outputs_real/evocast_experiments.jsonl`.

### Changed

- `calibration()` now reports ECE (10 equal-width bins), log loss, calibration
  slope/intercept, and a 1000-draw patient bootstrap interval for the Brier score. A
  top-bin drift above 0.25 forces abstention. The fold assignment generator is untouched,
  so previously reported scores stay reproducible.
- Schedule exposure is now **time-weighted over the horizon** instead of sampled on draw
  days. The old metric reported a 1-day-in-3 pulse as 100% of MTD because every scheduled
  draw fell on an "on" day; the corrected figure is 1/3.
- Promotion gates no longer penalise abstention on out-of-range assays. The old gate used
  overall abstention rate and therefore punished correct refusal; it now scores
  appropriate abstention (invalid inputs) and false abstention (valid inputs) separately.

### Fixed

- Level-1 check formerly named `higher_kill_lowers_burden`. It failed because total
  burden is not monotone in kill: killing S releases R. The check was testing a
  biological assumption, not mathematics, and was split into
  `higher_kill_lowers_sensitive_burden` and `competitive_release_present`.
- `danon/validation.py` import repair. The file was overwritten in error during this
  cycle and restored from HEAD, whose revision imported the pre-refactor module
  `danon.cure`. The import now points at `danon.cardio.cure` and `import danon`
  succeeds (740 names). The overwritten working-tree edit was uncommitted and is not
  recoverable; if it contained more than that import, it must be redone.
- `tests/test_validation.py` import repair. The same mistake hit this tracked test file:
  it was overwritten with the new harness tests. The original file was restored from
  HEAD and the new tests moved to `tests/test_validation_harness.py`. Both files are
  now collected by the runner and pass.

### Verified

- `python -m pytest tests/test_evocast_sim.py -q` → 17 passed (includes the new
  diagnostics and time-weighted exposure contracts).
- `python -m pytest tests/test_observations.py tests/test_validation_harness.py -q` →
  18 passed.
- `python -m pytest tests/test_validation.py -q` → 27 passed (the original tier
  validation tests, restored and import-repaired).
- `python -m danon.evocast_sim` → refreshed `outputs_real/evocast_sim.json` at
  2026-11-10T19:10:35Z. Schedule exposure now reads 1.0 / 0.5 / 0.333 for continuous,
  alternating and 1-in-3 pulse; the pulse's draw-day exposure still reads 1.0, which is
  exactly the artefact the time-weighted metric removes.
- `python -m danon.validation_harness` → `outputs_real/evocast_validation.json`;
  verdict **DO NOT PROMOTE**, failed gate `forecast_coverage` (0.672 overall, 0.586 at
  150 days).

## Earlier work (pre-existing, unchanged this cycle)

- `danon/evocast_sim.py`: SSA engine, replicator twin, selection estimation, nesting
  tree, mean-field DP with bilinear value lookup, trial harness, calibration and the
  two-round optimisation loop.
- `danon/event_timeline.py` and `danon/treatment_linkage_audit.py`: linkage auditing
  (verdict `NO_COHORT_LINKS_ALL_FIVE`) and calibration scaffolding.
