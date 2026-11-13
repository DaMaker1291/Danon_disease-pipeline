# Research roadmap

Status as of 2026-11-10. Every number below is reproducible from the commands named,
and every number is **synthetic**. Nothing in this repository is clinical evidence.

## 1. What the audit found

This repository is much larger than the oncology modelling core: it also contains a
cardiovascular digital twin, an AAV9 vector-design layer, physics and microfluidics
code. `danon/__init__.py` imports 740 names across those domains, so `import danon` is
not a light operation and any change to a shared module can break unrelated suites.

The components this research programme actually rests on:

| Module | Role | State |
| --- | --- | --- |
| `danon/evocast_sim.py` | Gillespie SSA, replicator twin, selection estimation, nesting tree, DP controller, trial, calibration, optimisation loop | Working; 16 tests |
| `danon/observations.py` | Assay measurement model (purity, depth, shedding, dropout, jitter); truth kept separate | Working; 8 tests |
| `danon/validation_harness.py` | Levels 1–3 validation, blind forecast lock, adversarial sweep, promotion gates | Working; 9 tests |
| `danon/validation.py` | Pre-existing four-tier validation (C-index, log-rank, IC50 agreement, wet-lab plan) | Restored; import repaired |
| `danon/event_timeline.py` | Longitudinal linkage and calibration scaffolds | Pre-existing; untouched this cycle |
| `danon/treatment_linkage_audit.py` | Five-point linkage gate; verdict `NO_COHORT_LINKS_ALL_FIVE` | Pre-existing; untouched |
| `danon/causal_benchmark.py` | Known-counterfactual ATE benchmark; naive, regression, IPW, AIPW; unmeasured-confounding negative control | Working; `AIPW_RECOVERS_ATE_UNDER_ASSUMPTIONS` |

## 2. Established baseline (synthetic, seed 0, 100 patients)

| Quantity | Value |
| --- | --- |
| Median TTP, MTD | 180 d (censored at horizon) |
| Median TTP, DP-adaptive | 60 d |
| TTP win rate for adaptive | 0.18 |
| Resistance-velocity ratio (adaptive / MTD) | 0.765 → 23.5% reduction |
| 90% velocity-reduction target | **not met** |
| Mean dose epochs, MTD / adaptive | 18.0 / 2.94 |
| Brier, model / base rate | 0.1382 / 0.1539 |
| Top-bin calibration drift | 0.0188 |
| Abstention | no |

Fixed-schedule comparison on the same engine and seeds: continuous MTD, alternating
10-day and 1-in-3 pulse all reach a median TTP of 180 days, at time-weighted exposures
of 1.0, 0.5 and 0.33 of MTD respectively. **The hand-written alternating schedule
matches MTD with half the drug; the learned controller does not.**

## 3. Milestones

| Milestone | Requirement | Status | Evidence |
| --- | --- | --- | --- |
| 1. Evolution prediction | Predict unseen clonal/VAF trajectories | **Partial** | Aggregate blind forecast MAE 0.053, coverage 1.00, width 0.278 (18 forecasts / 9 patients); per-clone trends not identifiable; cross-patient pooling rejected (coverage collapsed to 0.042); logistic extrapolation rejected (MAE 0.1015 vs 0.0605); biology stress fails at logistic growth, depth 2,000 (coverage 0.667), so promotion is withheld; no usable envelope-abstention check (LOO residual gate fails at 30/15/10-day sampling); growth-model averaging rejected (coverage 0.667 on linear data, width 2.38× on exponential); no sampling density up to 12 draws restores coverage (logistic 0.542 → 0.000), so the 1.00 original figure was a low-information artefact; rolling-origin benchmark: no model class passes (minimum coverage 0.000 logit, 0.000 linear-VAF, 0.500 logistic) |
| 2. Resistance prediction | Predict resistant emergence with calibrated uncertainty | **Not achieved** | No calibrated per-patient resistance model exists |
| 3. Treatment simulation | Reproducible differences between strategies | **Achieved in simulation only** | Schedule differences reproduce; 90% target fails |
| 4. Clinical usefulness | Improved decisions in prospective studies | **Not attempted** | No governed data, no ethics approval, no sponsor |

## 4. Phase status

- **P1 synthetic data: partial.** Cohorts are generated, but the 1,000 sub-clones are a
  Dirichlet *expansion* of three simulated populations, and `data_linkage_verified` is
  `False` on every record because no external linkage exists to verify.
- **P2 evolution engine: partial.** Exact SSA + replicator + selection estimation +
  nesting heuristic. No probabilistic phylogeny; no copy-number or spatial structure.
- **P3 control: built, not validated.** The DP is self-consistent (table 12.97 vs its own
  rollout 12.83) and beats a naive schedule on its own mean-field model, yet loses badly
  on the stochastic engine (60 vs 180 days). The controller optimises the wrong model.
- **P4 calibration: built.** Five equal-count bins with `n`, Brier, base rate, ECE,
  log loss, slope/intercept, bootstrap interval, drift-triggered abstention.
- **P5 self-optimisation: partial.** Held-out λ selection and a pre-declared l2 rule; the
  rule did not fire, and the loop reports `improved: false` rather than manufacturing a win.
- **P6 predictive modelling: not built.** Only a logistic response model on baseline VAF.
- **P7 uncertainty: partial.** Intervals exist for selection coefficients and forecasts;
  the trial's interval is an empirical range of predictions, not a posterior.
- **P8 external validation: not possible.** No reachable cohort links all five components.
- **P9 experiment management: partial.** Experiment IDs and a JSONL log now exist; there
  is no model registry and no automated promotion.
- **P10 delivery: partial.** Tests and artifacts exist; there is no dashboard.

## 5. Priority order

1. **Forecast intervals.** Coverage 0.586 at 150 days is the only failed gate. Widen by
   propagating VAF observation error, not by inflating a constant.
2. **Controller fidelity.** Optimise on stochastic rollouts (particle DP or policy
   improvement with common random numbers), since the mean-field optimum is not the SSA
   optimum. Then re-run the schedule comparison.
3. **A real baseline ladder.** Compare against alternating and pulse schedules in every
   controller report, not only against MTD.
4. **PK/PD and toxicity.** Dosing has no pharmacokinetics and no toxicity term, so
   "optimal" currently means "burden-only optimal".
5. **Data.** Any of levels 4–7 requires governed cohorts; until then no external claim is
   possible.

## 6. Therapeutic-discovery phase: priority status

| Priority | Status | Evidence |
| --- | --- | --- |
| 1. Model-class uncertainty | Attempted; rejected | AIC mixture `MODEL_AVERAGE_REJECTED`; three model classes all fail rolling-origin |
| 2. Rolling-origin benchmark | Complete | `NO_MODEL_PASSES_ALL_HORIZONS`; incumbent minimum coverage 0.000 |
| 3. Real-data readiness | Complete (negative) | 551 cohorts scanned; 2 declare a treatment with a start anchor; 0 link all five; patient upper bound 0 |
| 4. Causal treatment-effect benchmark | Complete | AIPW recovers ATE −0.15 under linear and nonlinear outcome misspecification; every estimator biased (+0.45 to +0.90) under unmeasured confounding |
| 5. PK/PD and toxicity | Partial (declared) | Label-anchored one-compartment PK (Cmax +1.82%, AUC −0.0225%); assumed effect/damage PD; equal-toxicity target 0.024639, matched doses 54.8/37.4/97.6/16.4 mg/m2/d; PD sensitivity range 0.833; efficacy comparison is model-conditional. No measured patient PK, in-vivo PD or clinical toxicity; ChEMBL cell-line potency is not in-vivo PD |
| 6. Translational roadmap | Written | `TRANSLATIONAL_VALIDATION_ROADMAP.md`; `INDICATION_SELECTION.md`; clinical-data readiness dictionary, protocol, provenance and missingness reports; 0/551 linked cohorts, treatment + timing 2/551; no partner or data-use agreement |

Priority 5 now exists as a **declared** PK/PD and equal-toxicity layer, not a validated
one. The measured cell-line exact median (134.97 µM) is ~26× the assumed PD EC50
(5.15 µM), so the PD value is not calibrated to that asset. Priority 6 is written. The next defensible increment is not another algorithm: it is
a governed cohort and a named clinical partner for one indication, starting with mCRPC as
a provisional external-first candidate. Until the hard gates in
`INDICATION_SELECTION.md` and `CLINICAL_DATA_PROTOCOL.md` are met, no treatment-effect
analysis may run. "Adaptive dosing reduced exposure by 50%" still says nothing about
harm, and the equal-toxicity ranking is not a clinical schedule recommendation.

## 7. Translational readiness (2026-11-12)

| Document | What it decides | Status |
| --- | --- | --- |
| `INDICATION_SELECTION.md` | No indication selected; mCRPC provisional; GBM current synthetic bench | Decision recorded; hard gates unmet |
| `CLINICAL_DATA_DICTIONARY.md` | Minimum field-level dataset and temporal rules | Specification complete; no linked cohort |
| `CLINICAL_DATA_PROTOCOL.md` | Estimand, confounding, missingness, governance, readiness gates | Protocol draft; no ethics/DUA |
| `DATA_PROVENANCE_REPORT.md` | What is real, synthetic, transcribed or assumed | Inventory complete; 0 complete linkages |
| `MISSING_DATA_ANALYSIS.md` | Which gaps are fixable statistically and which are structural | Analysis complete; no treatment effect identifiable |
| `PHARMACOLOGY_IMPLEMENTATION_PLAN.md` | Modular popPK/PD/toxicity plan and data needs | Plan complete; no measured patient PK/in-vivo PD |
| `TRANSLATIONAL_VALIDATION_ROADMAP.md` | Seven-stage evidence path and stop rules | Written; stages 2–7 blocked |
| `danon/clinical_data_readiness.py` | Linkage/temporal validation on declared records | Implemented; 22 tests pass |
| `danon/pharmacology_registry.py` | Parameter tiers, sources and blockers | Implemented; 13 tests pass; schema-valid; engine EC50 unit and no in-vivo PD blockers remain |

**Decision:** no clinical treatment-effect claim, no model promotion, and no
treatment recommendation. The binding constraints are data access, treatment + timing,
measured pharmacology, an experimental bridge, and governance — not model architecture.
