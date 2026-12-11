# GBM survival validation protocol

**Status:** pre-registration template and validation contract. No survival
benefit has been demonstrated here.
**Scope:** overall survival in adult-type glioblastoma, IDH-wildtype, with newly
diagnosed and recurrent disease analysed separately.

## 1. Endpoint definition

**Primary endpoint:** overall survival from the defined time zero.

| Setting | Time zero | Event | Censoring |
| --- | --- | --- | --- |
| Newly diagnosed | Diagnosis date | Death from any cause | Last follow-up date if alive |
| Recurrent | Date recurrence is documented | Death from any cause | Last follow-up date if alive |

The analysis uses dates, not a typed duration. A death after the administrative
cut-off is censored at the cut-off only if the cut-off is pre-specified.

**Secondary endpoints:** progression-free survival under the RANO 2.0 rule;
objective response and disease control; toxicity by CTCAE term and grade;
quality of life if a validated instrument exists.

## 2. Survival horizons

Report survival at 12, 24, 36, 60 and 84 months. For each horizon, report:

- the Kaplan-Meier estimate and a 95% confidence interval;
- the number at risk at the start of the interval;
- the number of events in the interval;
- the number censored before the horizon and the reason category.

An 84-month estimate is only reportable when enough patients remain at risk.
With fewer than a declared minimum at risk, the estimate is printed as
`NOT_ESTIMABLE` with the count. It is not extrapolated from a short curve.

The 80% seven-year aspiration is not an analysis target. No survival estimate is
tuned, truncated, or reweighted to approach it.

## 3. Estimation

- Kaplan-Meier for the unadjusted curve, with Greenwood variance and a
  log-log transformed interval.
- Cox proportional-hazards model for adjusted comparisons, with the
  proportional-hazards check reported.
- Restricted mean survival time up to 84 months when follow-up supports it, as
  a supplement to the hazard ratio.
- Stratification by MGMT, age band, ECOG, extent of resection, treatment era,
  and institution, as pre-specified.
- No stepwise selection on the survival endpoint. The adjustment set is fixed
  before estimation.

A hazard ratio is a relative measure. It must be reported with the absolute
difference in survival at the pre-specified horizons, because a relative
reduction can hide a small absolute gain.

## 4. Prognosis is not treatment benefit

The repository's TCGA-GBM Cox model (age, sex, glioblastoma indicator) has an
internal C-index of about 0.656. It is a prognostic model. It does not estimate
the effect of a treatment, and it cannot be used to claim that a strategy
improves survival.

Rules:

- A prognostic score is reported as prognosis, not as a treatment effect.
- A treatment-effect estimate needs a randomised contrast or a target-trial
  emulation with the assumptions in `GBM_CLINICAL_DATA_PROTOCOL.md`.
- A model that predicts who survives longer is not a model that makes someone
  survive longer.
- A biomarker association is not a causal effect.

## 5. Validation stages

| Stage | What is locked | What it can establish |
| --- | --- | --- |
| Internal | Seed, folds, and preprocessing | Reproducibility, not generalisation |
| Temporal | A later diagnosis period held out | Transport across time, with era confounding stated |
| External institution | A second site held out | Transport across site, if the cohort exists |
| Prospective silent | Prediction hashed before outcome | Prospective calibration, not benefit |
| Comparative | A randomised or target-trial contrast | A treatment effect under the design assumptions |
| Clinical impact | A prospective comparative study | Whether the intervention improves survival or quality of life |

The repository has completed no stage beyond internal retrospective analysis.
No second-institution GBM cohort and no prospective silent prediction exist.

## 6. Calibration and discrimination

- Discrimination: C-index with a bootstrap interval.
- Calibration: predicted versus observed survival at the horizons, with a
  calibration slope and intercept where the sample allows.
- Overall performance: Brier score against a base-rate comparator.
- Decision value: only if a decision threshold is pre-specified and clinically
  defensible. A net-benefit curve is not a survival benefit.
- Report the calibration on the same patients used for discrimination only as
  apparent performance; report held-out performance separately.

A model with good discrimination and poor calibration is not ready for a
survival claim.

## 7. Sample size and power

The analysis plan states:

- the expected event count, not only the patient count;
- the minimum detectable hazard ratio at the declared power;
- the follow-up needed to reach 84 months;
- the anticipated censoring and loss to follow-up;
- the number of strata and the multiplicity rule.

A seven-year horizon needs seven years of follow-up for the patients at risk.
A cohort with a median follow-up below 84 months cannot estimate 84-month
survival without strong modelling assumptions, which must be stated.

## 8. Missing data and censoring

- Missing baseline covariates are reported by arm and by stratum.
- Multiple imputation is allowed only under a stated missing-at-random
  assumption, with a complete-case sensitivity analysis.
- Informative censoring is examined with a sensitivity analysis; it is not
  assumed away.
- Treatment switching is recorded. A switcher is not silently retained in the
  original arm.
- A patient lost to follow-up before the horizon contributes to the curve up to
  the last contact and is censored there.

## 9. Negative controls and falsification

Include, where the data permit:

- a negative control outcome that the exposure should not affect;
- a negative control exposure that should not affect the outcome;
- a permutation test that destroys the treatment-outcome link;
- a random-assignment benchmark that should recover a null effect;
- a pre-registered prediction that the model is expected to fail.

A method that "finds" an effect in the negative controls has failed the design,
not discovered a signal.

## 10. Reporting template

For every survival analysis, report:

1. Population, setting, and eligibility counts with exclusions.
2. Time zero, follow-up, and censoring rules.
3. Strategy definitions and assignment mechanism.
4. Endpoint definitions and RANO version.
5. Kaplan-Meier curves with at-risk tables.
6. Survival at 12, 24, 36, 60 and 84 months with intervals.
7. Adjusted effect with the adjustment set and diagnostics.
8. Calibration and discrimination, held out where possible.
9. Missingness, censoring, and switching.
10. Negative-control results.
11. What the analysis cannot establish.

## 11. Failure and stop rules

- Stop and report if the proportional-hazards check fails materially.
- Stop and report if positivity fails in a pre-specified stratum.
- Stop and report if the negative controls show an effect.
- Stop and report if the calibration slope is outside the pre-specified range.
- Do not refit after unblinding a validation cohort.
- Do not change the horizon, inclusion rule, or censoring rule to improve the
  result.
- Do not describe a prognostic association as a treatment benefit.

## 12. What would establish a survival benefit

Only a prospective comparative study with a pre-specified design, adequate
follow-up, independent replication, and a safety profile can establish that an
intervention improves overall survival. A simulation cannot. A retrospective
association cannot. A registry entry cannot.

The 80% seven-year figure remains an aspiration until such evidence exists. The
platform's job is to make each step toward it measurable, not to assert it.
