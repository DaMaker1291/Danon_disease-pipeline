# Eradication failure report

**Artifact:** `outputs_real/eradication_benchmark.json`  
**SHA-256:** `a4ddbe2ca77baf05d82a84b99df7103c7b084e024408397bf0f6ad65b6332815`  
**Status:** `SYNTHETIC_FAILURE_ATTRIBUTION_NOT_BIOLOGICAL_VALIDATION`  
**Generated:** 2026-11-12T22:47:03Z

## 1. Locked experiment

The production grid is immutable: 365 days, spatial size 16, seeds [0, 1, 2, 3, 4, 5], 5 scenarios, 6 strategies, **180 paired runs**. This analysis reads the artifact; it does not rerun or modify it.

Decision preserved from the artifact: `ERADICATION_ONLY_IN_THE_NO_RESISTANCE_CONTROL`.

## 2. What the experiment establishes

**0 of 180 runs** satisfied the joint criterion of resistant-cell elimination, durable remission and acceptable modeled toxicity.

- `resistant_elimination_strategies`: none
- `durable_remission_strategies`: none

This is a negative simulator result. It does not establish that all possible treatment strategies fail, and it does not establish a biological mechanism.

## 3. Recorded metrics versus absent metrics

Recorded: final total/sensitive/resistant burden, maximum resistant burden, minimum total burden and its day, resistant dominance day, detection-floor days, recurrence flag, modeled cumulative damage, ANC nadir and days below the label floor.

Not recorded, and therefore not inferred:

- **per_clone_resistant_abundance** (`NOT_RECORDED`): the artifact stores aggregate resistant burden; no clone-level field exists
- **minimum_resistant_burden** (`NOT_RECORDED`): the artifact has no resistant-burden time series; min_total_burden is total burden
- **time_to_first_resistant_expansion** (`NOT_RECORDED`): only resistant_dominance_day is recorded; dominance is not first expansion
- **exact_recurrence_day** (`NOT_RECORDED`): recurrence_after_undetectable, first/last below-detection days and pfs_day are recorded, but not the exact recurrence day
- **tumour_drug_exposure** (`NOT_RECORDED`): scheduled mg/m2 and on_fraction are recorded; tumour concentration is not
- **per_clone_survivors** (`NOT_RECORDED`): no clone identity is recorded; only aggregate S/R burden
- **immune_and_stromal_state** (`NOT_RECORDED`): not represented in this engine artifact

## 4. Strategy comparison

No composite score is used. The table reports separate axes; the Pareto frontier is in the JSON artifact. Values are medians across each strategy's 30 runs; PFS excludes runs without a recorded PFS day.

| Strategy | Final total | Final R | Max R | PFS days | Days below detection | Damage | ANC nadir | Days below floor | Joint successes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no treatment | 2,422.830 | 7.871 | 7.871 | 6.0 | 0.0 | 0.0000 | 4.50 | 0.0 | 0 |
| full-dose MTD (continuous A) | 1,658.880 | 1,658.880 | 1,658.880 | 128.5 | 0.0 | 0.5850 | 0.00 | 340.0 | 0 |
| standard 5/28 @ equal toxicity | 1,821.050 | 1,816.857 | 1,816.857 | 140.0 | 0.0 | 0.0246 | 3.40 | 0.0 | 0 |
| dose-dense 5/14 @ equal toxicity | 1,872.312 | 1,872.291 | 1,872.291 | 142.0 | 0.0 | 0.0246 | 3.73 | 0.0 | 0 |
| weekly 1/7 @ equal toxicity | 1,872.209 | 1,872.198 | 1,872.198 | 142.0 | 0.0 | 0.0246 | 3.89 | 0.0 | 0 |
| continuous daily @ equal toxicity | 1,870.853 | 1,870.852 | 1,870.852 | 138.0 | 0.0 | 0.0246 | 3.79 | 0.0 | 0 |

Global Pareto frontier: **continuous daily @ equal toxicity, full-dose MTD (continuous A), no treatment, standard 5/28 @ equal toxicity, weekly 1/7 @ equal toxicity**.
Pareto membership is not a clinical ranking. The frontier includes the no-treatment and toxic-MTD controls because the axes include burden and modeled toxicity; their presence is not a recommendation.

### Paired comparisons against standard 5/28

Counts are better / equal / worse over the 30 scenario-seed pairs. These are separate outcomes, not a composite score.

| Strategy | Final total B/E/W | Final R B/E/W | Damage B/E/W | Days below floor B/E/W | PFS B/E/W (not recorded) |
|---|---:|---:|---:|---:|---:|
| continuous daily @ equal toxicity | 11/0/19 | 1/9/20 | 0/0/30 | 0/30/0 | 2/1/16 (11) |
| dose-dense 5/14 @ equal toxicity | 11/0/19 | 1/9/20 | 0/0/30 | 0/30/0 | 8/1/10 (11) |
| full-dose MTD (continuous A) | 30/0/0 | 21/9/0 | 0/0/30 | 0/0/30 | 0/0/18 (12) |
| no treatment | 0/0/30 | 21/9/0 | 30/0/0 | 0/30/0 | 0/0/20 (10) |
| weekly 1/7 @ equal toxicity | 11/0/19 | 1/9/20 | 30/0/0 | 0/30/0 | 7/1/11 (11) |

The no-treatment control has a lower final resistant burden than standard 5/28 in 21 of 30 pairs, but a worse final total burden in 30 of 30. That is a selection pattern inside the simulator, not evidence that withholding treatment helps a patient. Full-dose MTD has a lower final total burden in 30 of 30 pairs, but worse modeled damage and more days below the label ANC floor in 30 of 30; it is a toxic control.

## 5. Failure mechanisms

Non-exclusive recorded flags: a run can be both resistant-persistent and toxicity-limited. Dominant labels sum to 180; flags do not.

| Flag | Runs |
|---|---:|
| INCOMPLETE_TUMOUR_SUPPRESSION | 168 |
| LOW_SCHEDULED_EXPOSURE_PROXY | 120 |
| NO_RESISTANT_POPULATION_PRESENT | 51 |
| NO_TREATMENT_CONTROL | 30 |
| RESISTANT_POPULATION_NEVER_ELIMINATED | 117 |
| RESISTANT_POPULATION_PRESENT | 117 |
| TOTAL_ERADICATION | 12 |
| TOXICITY_LIMITED | 30 |

Dominant recorded label (one per run):

| Classification | Runs |
|---|---:|
| INCOMPLETE_TUMOUR_SUPPRESSION | 39 |
| NO_TREATMENT_CONTROL | 30 |
| RESISTANT_POPULATION_NEVER_ELIMINATED | 99 |
| TOTAL_ERADICATION_WITH_TOXICITY | 12 |

These are recorded-state classifications, not causal biological explanations. All 180 runs received at least one recorded classification; no run was forced into an `OTHER` category. Dominant labels sum to 180.

The recurrence hypothesis is not supported in this artifact: `RECURRENCE_AFTER_UNDETECTABLE` appears in 0 runs and `SUBDETECTABLE_RESIDUAL` in 0. The failure is earlier: `RESISTANT_POPULATION_NEVER_ELIMINATED` appears in 117 runs and `INCOMPLETE_TUMOUR_SUPPRESSION` in 168. The model is not describing regrowth after a deep response; it is describing failure to clear the resistant population in the first place.

## 6. What is demonstrated versus hypothesized

| ID | Status | Statement |
|---|---|---|
| D1 | DEMONSTRATED_IN_ARTIFACT | No run achieved resistant elimination, durable remission and acceptable modeled toxicity together. |
| D2 | DEMONSTRATED_IN_ARTIFACT | No seeded-resistance scenario produced a resistant-elimination strategy. |
| D3 | DEMONSTRATED_IN_ARTIFACT | Full-dose MTD total eradication occurs only where no resistant cells exist, with unacceptable modeled toxicity. |
| H1 | HYPOTHESIS_REQUIRING_EXPERIMENT | Resistance fitness cost or dominance dynamics explain persistence. |
| H2 | HYPOTHESIS_REQUIRING_EXPERIMENT | A resistance mechanism missing from the engine explains failure. |
| H3 | HYPOTHESIS_REQUIRING_EXPERIMENT | Spatial migration or refuge sites protect resistant cells. |
| H4 | HYPOTHESIS_REQUIRING_EXPERIMENT | Drug penetration limits tumour exposure. |
| H5 | HYPOTHESIS_REQUIRING_EXPERIMENT | The PK/PD representation is inadequate. |
| H6 | HYPOTHESIS_REQUIRING_EXPERIMENT | Biological heterogeneity beyond the two-population abstraction drives failure. |
| H7 | HYPOTHESIS_REQUIRING_EXPERIMENT | Unmodeled immune or stromal interactions change the response. |
| H8 | HYPOTHESIS_REQUIRING_EXPERIMENT | The toxicity assumptions do not represent patient toxicity. |

The hypotheses in the JSON are not conclusions. They are the candidate biological explanations that require independent experiments.

## 7. What this does not establish

- No clinical efficacy, safety or survival benefit.
- No patient-specific prediction or treatment recommendation.
- No claim that the engine's resistance mechanism is the patient's mechanism.
- No claim that a cell-line IC50 is an in-vivo PD estimate.
- No claim that a negative simulation means a treatment cannot work in a patient.

## 8. Promotion status

**DO NOT PROMOTE.** `clinical_benefit` remains `UNKNOWN`; `is_clinical_decision_support` is false. The next step is biological validation, not another parameter search against this artifact.

See `BIOLOGICAL_VALIDATION_REQUIREMENTS.md` for the experiments that would test the hypotheses.
